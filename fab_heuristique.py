#!/usr/bin/env python3
"""fab_heuristique.py — heuristique gloutonne d'affectation des FIR aux FAB (section 4 de l'article) et
scénarios de la section 5, sur les données de fab.py (fab/instance_fab.json ; fab-2025/ avec VOLS_JEU=2025).

Article : Zombré, Olanweraju, Krykhtine, Mora-Camino, « Designing extended air traffic control areas » (SBPO).

Algorithme (exactement celui de l'article) :
  initialisation : I = {1..N_FIR}, c_j = 0 ; pour chaque FAB k : z_jk = 1 pour tout j, FAB_k = {j_k} (FIR du
  k-ième hub), I = I − {j_k} ;
  boucle : tant que I ≠ ∅, chercher (k*, j'*) = argmax sur k et sur j' ∈ I tels que z_j'k = 1 et
  Σ_{l ∈ FAB_k} y_lj' ≥ 1 de Σ_{j ∈ FAB_k} D_jj' ; si l'ajout de j'* à FAB_k* respecte (3), (4) et (5), l'ajouter ;
  sinon z_j'*k* = 0, c_j'* = c_j'* + 1, et si c_j'* = N_FAB : pas de solution réalisable, fin.
  Égalités (non précisées dans l'article) : plus grande frontière commune avec le FAB, puis FAB de rang le plus
  petit, puis FIR d'indice le plus petit. Cas non prévus par l'article : une amorce qui dépasse SEULE C_max ou
  A_max (FAB_k = {j_k} est imposé) → arrêt immédiat, « pas de solution réalisable » ; plus aucun candidat (FIR
  restantes rejetées par tous les FAB voisins sans que c_j atteigne N_FAB) → arrêt, « pas de solution réalisable ».

Mesures : NCFIR (11), NCFAB (12), ρ = NCFAB / NCFIR (13), critère (1) ; en complément, les transferts directs
entre FAB (matrice T de fab.py) rapportés aux transferts entre FIR.

Variantes : (a) sans (3) ni (4) ; (b) C_max = 1,5 × km de croisière total / N_FAB et A_max = 1,5 × aire totale /
N_FAB ; (c) si (b) n'a pas de solution, remède de l'article (« les limites sont revues ») : les limites en cause
sont multipliées par 1,1 jusqu'à obtenir une solution — en cause = invoquées par le refus d'une FIR restée sans FAB
à la fin, ou dépassées seules par une amorce (un refus suivi d'une acceptation ailleurs n'est pas une cause) ;
(d) capacité (3) seule, sans (4). Recherche locale (à part) : déplacements d'une FIR vers un FAB voisin qui gardent
les deux FAB connexes et respectent les contraintes.

Jeux de données (jeu.py, variable VOLS_JEU) : par défaut l'instance, les hubs et les scénarios sont ceux du dossier
FAB du jeu (fab/ sans VOLS_JEU, fab-2025/ avec VOLS_JEU=2025) ; --instance, --hubs et --sortie gardent la priorité.
Les textes suivent ce que dit l'instance lue (jeu, période visée, dossiers), pas la variable d'environnement.

Stabilité par mois (à part de l'article) : quand l'instance porte les tables par mois de fab.py (fir.par_mois), ρ et
la part des transferts entre FAB sont recalculés pour l'affectation de la période sur le D de chaque mois et sur le D
« à journées de poids égal » (Σ poids × D_mois), et l'heuristique sans contraintes (variante a) est relancée sur
chacun de ces D : scenarios/rho_par_mois.csv.

    nice -n 10 .venv/bin/python fab_heuristique.py [--instance fab/instance_fab.json] [--sortie fab/scenarios]
    VOLS_JEU=2025 nice -n 10 .venv/bin/python fab_heuristique.py
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

import jeu

ICI = Path(__file__).resolve().parent

# Scénarios de la section 5 : hubs dans l'ordre de l'article → FIR de notre découpage
HUBS_ARTICLE = {
    "HECA": ("Le Caire", "HECC"), "FAOR": ("Johannesburg", "FAJA"), "GMMN": ("Casablanca", "GMMM"),
    "HAAB": ("Addis-Abeba", "HAAA"), "DNMM": ("Lagos", "DNKK"), "DAAG": ("Alger", "DAAA"),
    "HKJK": ("Nairobi", "HKNA"), "GOBD": ("Dakar", "GOOO"), "FZAA": ("Kinshasa", "FZZA"),
}
SCENARIOS_ARTICLE = [
    {"nom": "S1", "hubs": ["HECA", "FAOR", "GMMN"], "L": [],
     "article": {"NCFAB": 1_380_000, "rho": 0.144}},
    {"nom": "S2", "hubs": ["HECA", "FAOR", "GMMN", "HAAB", "DNMM"],
     "L": [("HHAA", "HAAA"), ("DAAA", "GMMM")],   # Érythrée ≠ Éthiopie (explicite), Algérie ≠ Maroc (implicite)
     "article": {"NCFAB": 2_090_000, "rho": 0.218}},
    {"nom": "S3", "hubs": ["HECA", "FAOR", "GMMN", "HAAB", "DAAG", "HKJK", "DNMM"], "L": [],
     "article": {"NCFAB": 3_600_000, "rho": 0.376}},
    {"nom": "S4", "hubs": ["HECA", "FAOR", "GMMN", "HAAB", "DAAG", "HKJK", "DNMM", "GOBD", "FZAA"], "L": [],
     "article": {"NCFAB": 4_200_000, "rho": 0.437}},
]
NCFIR_ARTICLE = 9_600_000
# noms français des villes des hubs (repli : colonne ville de hubs.csv, souvent en anglais)
VILLES_FR = {h: v for h, (v, _) in HUBS_ARTICLE.items()}
VILLES_FR.update({"GCLP": "Gran Canaria", "FACT": "Le Cap", "DTTA": "Tunis", "HECA": "Le Caire", "FALE": "Durban",
                  "GCXO": "Tenerife Nord", "GCTS": "Tenerife Sud", "FAOR": "Johannesburg"})
FACTEUR_LIMITES = 1.5
PAS_REVUE = 1.1
MAX_REVUES = 40
SEUIL_JOURS_MOIS = 7         # stabilité par mois : un mois de moins de 7 journées est « mince » (hors des min-max)
SEUIL_QUASI_COMPLETE = 0.95  # période du jeu couverte à 95 % au moins : annualisation mineure (comme fab.py)
N_FIR_CITEES = 8             # stabilité par mois : FIR déplacées citées dans LISEZMOI (toutes sont dans rho_par_mois.csv)


def journal(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fr(x, d=0):
    """Nombre à la française : espace fine insécable pour les milliers, virgule décimale."""
    return f"{float(x):,.{d}f}".replace(",", "\u202f").replace(".", ",")


def pc(x, d=1):
    return f"{fr(100 * x, d)} %"


def mkm(x, d=1):
    """km → millions de km (ou km² → millions de km²), à la française."""
    return fr(x / 1e6, d)


def jours_effectifs(periode):
    """Journées couvertes moins la durée des trous de la source (periode.trous_source, en minutes)."""
    tr = periode.get("trous_source") or {}
    return periode["n_jours"] - sum(float((x or {}).get("minutes", 0)) for x in tr.values()) / 1440.0


def arrondi3(x):
    """x arrondi à 3 chiffres significatifs (valeurs annualisées : l'extrapolation ne vaut pas mieux)."""
    x = float(x)
    if not math.isfinite(x) or x == 0:
        return x
    return round(x, 2 - int(math.floor(math.log10(abs(x)))))


def approx3(x):
    """« 5,98 M », « 318 000 » : 3 chiffres significatifs, à la française."""
    x = arrondi3(x)
    if abs(x) >= 1e6:
        m = x / 1e6
        return f"{fr(m, max(0, 2 - int(math.floor(math.log10(abs(m))))))} M"
    return fr(x)


# ----------------------------------------------------------------------------------------------------------
class Instance:
    def __init__(self, chemin):
        d = json.loads(Path(chemin).read_text())
        self.brut = d
        f = d["fir"]
        self.codes = f["codes"]
        self.noms = f["noms"]
        self.n = len(self.codes)
        self.pos = {c: i for i, c in enumerate(self.codes)}
        self.D = np.array(f["D"], dtype=np.int64)
        self.Dc = np.array(f["D_croisiere"], dtype=np.int64)
        self.y = np.array(f["y"], dtype=bool)
        self.Lf = np.array(f["frontiere_km"], dtype=float)
        self.A = np.array(f["A_km2"], dtype=float)
        self.C = np.array(f["C_km_croisiere"], dtype=float)
        self.n_vols = np.array(f["n_vols"], dtype=np.int64)
        lab = f["T"]["etiquettes"]
        T = np.array(f["T"]["matrice"], dtype=np.int64)
        self.T = T[:self.n, :self.n].copy()
        np.fill_diagonal(self.T, 0)
        iE = lab.index("EXT")
        self.T_ext = int(T[iE, :self.n].sum() + T[:self.n, iE].sum())
        self.periode = d["periode"]
        self.N_FLT = d["N_FLT"]
        self.croisiere_info = f["totaux"]["croisiere"]
        self.croisiere = self.croisiere_info["methode"]
        # ρ maximal sur ces données : une FIR par FAB (NCFAB = Σ des D sur toutes les paires adjacentes)
        self.rho_max = float(self.D[self.y].sum() / self.D.sum()) if self.D.sum() else float("nan")
        # Jeu de données de l'instance (fab.py) ; instance d'avant les jeux : repli sur jeu.py
        self.jeu = d.get("jeu", jeu.NOM)
        self.libelle = d.get("jeu_libelle", jeu.LIBELLE)
        dossiers = d.get("dossiers") or {}
        self.nom_fab = dossiers.get("fab", f"fab{jeu.SUFFIXE}")
        self.nom_final = dossiers.get("final", f"final{jeu.SUFFIXE}")
        # Tables par mois (fir.par_mois, periode.par_mois) : D et T de chaque mois, poids « journées égales »
        pm = f.get("par_mois") or {}
        self.mois = list(pm.get("mois") or [])
        self.D_mois = self.T_mois = None
        self.lignes_mois = {l["mois"]: l for l in (self.periode.get("par_mois") or [])}
        if self.mois:
            self.D_mois = np.array(pm["D"], dtype=np.int64)
            self.T_mois = np.array(pm["T"]["matrices"], dtype=np.int64)[:, :self.n, :self.n].copy()
            for k in range(len(self.mois)):
                np.fill_diagonal(self.T_mois[k], 0)


# ----------------------------------------------------------------------------------------------------------
def glouton(inst, amorces, L=(), Cmax=None, Amax=None):
    """Heuristique de la section 4. amorces : indices de FIR (une par FAB, dans l'ordre des hubs).
    Une amorce qui dépasse SEULE C_max ou A_max rend le problème infaisable dès l'initialisation (FAB_k = {j_k}
    est imposé par l'article) : rejet enregistré, statut « infaisable », aucune autre FIR affectée."""
    n, K = inst.n, len(amorces)
    D, y = inst.D, inst.y
    interdit = np.zeros((n, n), dtype=bool)
    for a, b in L:
        interdit[a, b] = interdit[b, a] = True
    fab = np.full(n, -1)
    I = set(range(n))
    c = np.zeros(n, dtype=int)
    z = np.ones((n, K), dtype=bool)
    FAB = []
    for k, j in enumerate(amorces):
        if fab[j] >= 0:
            raise ValueError(f"deux hubs dans la même FIR {inst.codes[j]}")
        fab[j] = k
        FAB.append([j])
        I.discard(j)
    Ck = np.array([inst.C[j] for j in amorces], dtype=float)
    Ak = np.array([inst.A[j] for j in amorces], dtype=float)
    etapes, rejets = [], []
    statut, raison = "faisable", ""

    def rejet(j, k, viol, amorce=False):
        n_voisins = sum(1 for kk in range(K) if y[FAB[kk], j].any())
        return {"fir": inst.codes[j], "fab": k + 1, "contraintes": "+".join(viol), "amorce": amorce,
                "taille_fab": len(FAB[k]) - (1 if amorce else 0),
                "C_fab": float(Ck[k] - (inst.C[j] if amorce else 0.0)), "C_fir": float(inst.C[j]),
                "C_max": float(Cmax[k]) if Cmax is not None else np.nan,
                "A_fab": float(Ak[k] - (inst.A[j] if amorce else 0.0)), "A_fir": float(inst.A[j]),
                "A_max": float(Amax[k]) if Amax is not None else np.nan,
                "n_fab_voisins": n_voisins}

    # contrôle des amorces : une FIR qui dépasse seule (3) ou (4) ne peut ouvrir son FAB
    trop = []
    for k, j in enumerate(amorces):
        viol = []
        if Cmax is not None and inst.C[j] > Cmax[k] + 1e-6:
            viol.append("C")
        if Amax is not None and inst.A[j] > Amax[k] + 1e-6:
            viol.append("A")
        if viol:
            rejets.append(rejet(j, k, viol, amorce=True))
            quoi = []
            if "C" in viol:
                quoi.append(f"C_max ({mkm(inst.C[j])} > {mkm(Cmax[k])} M km)")
            if "A" in viol:
                quoi.append(f"A_max ({mkm(inst.A[j])} > {mkm(Amax[k])} M km²)")
            trop.append(f"l'amorce {inst.codes[j]} dépasse seule " + " et ".join(quoi))
    if trop:
        return {"fab": fab, "statut": "infaisable", "raison": " ; ".join(trop), "etapes": etapes, "rejets": rejets,
                "non_affectees": [inst.codes[j] for j in sorted(I)], "amorce_hors_limites": True}

    while I:
        best = None
        for k in range(K):
            S = FAB[k]
            voisins = y[S].any(axis=0)
            for j in I:
                if not z[j, k] or not voisins[j]:
                    continue
                cle = (int(D[S, j].sum()), float(inst.Lf[S, j].sum()), -k, -j)
                if best is None or cle > best[0]:
                    best = (cle, k, j)
        if best is None:
            statut = "infaisable"
            raison = ("plus aucun candidat : " + ", ".join(inst.codes[j] for j in sorted(I))
                      + " rejetée(s) par tous les FAB voisins")
            break
        _, k, j = best
        viol = []
        if Cmax is not None and Ck[k] + inst.C[j] > Cmax[k] + 1e-6:
            viol.append("C")
        if Amax is not None and Ak[k] + inst.A[j] > Amax[k] + 1e-6:
            viol.append("A")
        if interdit[j, FAB[k]].any():
            viol.append("L")
        if not viol:
            FAB[k].append(j)
            fab[j] = k
            I.discard(j)
            Ck[k] += inst.C[j]
            Ak[k] += inst.A[j]
            etapes.append({"etape": len(etapes) + 1, "fir": inst.codes[j], "fab": k + 1, "D_avec_fab": best[0][0]})
        else:
            z[j, k] = False
            c[j] += 1
            rejets.append(rejet(j, k, viol))
            if c[j] == K:
                statut = "infaisable"
                raison = f"{inst.codes[j]} refusée par les {K} FAB (c_j = N_FAB)"
                break
    return {"fab": fab, "statut": statut, "raison": raison, "etapes": etapes, "rejets": rejets,
            "non_affectees": [inst.codes[j] for j in sorted(I)], "amorce_hors_limites": False}


def connexe(inst, membres):
    membres = list(membres)
    if not membres:
        return False
    vus, pile, ens = {membres[0]}, [membres[0]], set(membres)
    while pile:
        u = pile.pop()
        for v in np.where(inst.y[u])[0]:
            if v in ens and v not in vus:
                vus.add(v)
                pile.append(v)
    return len(vus) == len(ens)


def violations(inst, fab, K, L=(), Cmax=None, Amax=None):
    """Contraintes (3) capacité, (4) aire et (5) paires interdites violées par une affectation (FIR affectées)."""
    v = []
    for k in range(K):
        m = fab == k
        if Cmax is not None and inst.C[m].sum() > Cmax[k] + 1e-6:
            v.append(f"(3) FAB {k + 1} : {mkm(inst.C[m].sum())} > {mkm(Cmax[k])} M km")
        if Amax is not None and inst.A[m].sum() > Amax[k] + 1e-6:
            v.append(f"(4) FAB {k + 1} : {mkm(inst.A[m].sum())} > {mkm(Amax[k])} M km²")
    for a, b in L:
        if fab[a] >= 0 and fab[a] == fab[b]:
            v.append(f"(5) {inst.codes[a]} et {inst.codes[b]} dans le FAB {fab[a] + 1}")
    return v


def mesures(inst, fab, K, L=(), Cmax=None, Amax=None):
    """Mesures d'une affectation. Une FIR non affectée (solution incomplète) compte comme un bloc à elle seule :
    ses frontières restent des frontières de bloc. contraintes_respectees : (3), (4) et (5) sur les FIR affectées."""
    D, T, y = inst.D, inst.T, inst.y
    ok = fab >= 0
    eff = np.where(ok, fab, K + np.arange(inst.n))
    diff = eff[:, None] != eff[None, :]
    meme = ~diff
    np.fill_diagonal(meme, False)
    NCFIR = int(D.sum())
    NCFAB = int(D[diff & y].sum())
    obj1 = int(D[meme].sum())
    D_inter_tout = int(D[diff].sum())
    t_fir = int(T.sum())
    t_fab = int(T[diff].sum())
    tailles = [int((fab == k).sum()) for k in range(K)]
    Dc = inst.Dc
    viol = violations(inst, fab, K, L, Cmax, Amax)
    return {
        "NCFIR": NCFIR, "NCFAB": NCFAB, "rho": NCFAB / NCFIR if NCFIR else float("nan"),
        "rho_D_croisiere": float(Dc[diff & y].sum() / Dc.sum()) if Dc.sum() else float("nan"),
        "critere_1": obj1, "D_entre_FAB_toutes_paires": D_inter_tout,
        "rho_toutes_paires": D_inter_tout / NCFIR if NCFIR else float("nan"),
        "transferts_FIR": t_fir, "transferts_FAB": t_fab, "ratio_transferts": t_fab / t_fir if t_fir else float("nan"),
        "ratio_transferts_avec_EXT": (t_fab + inst.T_ext) / (t_fir + inst.T_ext) if t_fir else float("nan"),
        "tailles": tailles,
        "km_croisiere": [float(inst.C[fab == k].sum()) for k in range(K)],
        "aire": [float(inst.A[fab == k].sum()) for k in range(K)],
        "connexes": all(connexe(inst, np.where(fab == k)[0]) for k in range(K)),
        "toutes_affectees_une_fois": bool(ok.all()) and sum(tailles) == inst.n,
        "contraintes_respectees": not viol, "contraintes_violees": " ; ".join(viol),
    }


def mesure_tranche(D, T, y, fab, K):
    """ρ (13), ρ_max et part des transferts directs entre FAB d'une affectation, pour un D et un T donnés (une
    tranche : la période, un mois, ou la somme pondérée « à journées de poids égal »). Mêmes définitions que
    mesures() : une FIR non affectée compte comme un bloc à elle seule."""
    eff = np.where(fab >= 0, fab, K + np.arange(len(fab)))
    diff = eff[:, None] != eff[None, :]
    nc, t_fir = float(D.sum()), float(T.sum())
    ncfab = float(D[diff & y].sum())
    nan = float("nan")
    return {"NCFIR": nc, "NCFAB": ncfab, "rho": ncfab / nc if nc else nan,
            "rho_max": float(D[y].sum()) / nc if nc else nan,
            "ratio_transferts": float(T[diff].sum()) / t_fir if t_fir else nan}


def tranches_mois(inst):
    """[(nom, D, T, ligne de periode.par_mois ou None)] : la période, « jours_egaux » (Σ poids × D_mois : chaque
    journée couverte pèse autant, quel que soit le nombre de vols captés ce mois-là), puis chaque mois."""
    w = np.array([float((inst.lignes_mois.get(m) or {}).get("poids_jours_egaux", 0.0)) for m in inst.mois])
    tr = [("periode", inst.D, inst.T, None),
          ("jours_egaux", np.tensordot(w, inst.D_mois, axes=1), np.tensordot(w, inst.T_mois, axes=1), None)]
    return tr + [(m, inst.D_mois[k], inst.T_mois[k], inst.lignes_mois.get(m)) for k, m in enumerate(inst.mois)]


def stabilite_par_mois(inst, s, v, r, amorces, L, K):
    """Lignes de rho_par_mois.csv pour un scénario × variante : l'affectation de la période (r["fab"]) mesurée sur
    chaque tranche ; pour la variante (a), l'heuristique relancée sur le D de la tranche et le nombre de FIR qui
    changent alors de FAB."""
    lignes = []
    for nom, D, T, lm in tranches_mois(inst):
        m = mesure_tranche(D, T, inst.y, r["fab"], K)
        l = {"scenario": s["nom"], "variante": v, "tranche": nom,
             "n_jours": (lm or {}).get("n_jours", inst.periode["n_jours"]),
             "mince": bool(lm and lm.get("n_jours", 0) < SEUIL_JOURS_MOIS),
             "poids_jours_egaux": (lm or {}).get("poids_jours_egaux", ""),
             "NCFIR": round(m["NCFIR"], 1), "NCFAB": round(m["NCFAB"], 1), "rho": round(m["rho"], 6),
             "rho_max": round(m["rho_max"], 6),
             "rho_relatif": round(m["rho"] / m["rho_max"], 6) if m["rho_max"] else float("nan"),
             "ratio_transferts": round(m["ratio_transferts"], 6),
             "statut_recalcule": "", "n_fir_deplacees": "", "fir_deplacees": "", "rho_recalcule": ""}
        if v == "a" and nom != "periode" and D.sum() > 0:
            # même heuristique, sans (3) ni (4), sur le D de la tranche (arrondi à l'entier pour « jours_egaux »)
            i2 = copy.copy(inst)
            i2.D = np.rint(D).astype(np.int64)
            r2 = glouton(i2, amorces, L, None, None)
            bouge = [inst.codes[j] for j in range(inst.n) if r2["fab"][j] != r["fab"][j]]
            l.update({"statut_recalcule": r2["statut"], "n_fir_deplacees": len(bouge), "fir_deplacees": " ".join(bouge),
                      "rho_recalcule": round(mesure_tranche(D, T, inst.y, r2["fab"], K)["rho"], 6)})
        lignes.append(l)
    return lignes


def reparation(inst, fab0, amorces, L=(), Cmax=None, Amax=None):
    """Hors article : complète une solution bloquée (FIR sans FAB voisin admissible). Pour chaque FIR bloquée s,
    on essaie (i) de la rattacher directement à un FAB voisin admissible, sinon (ii) de déplacer une FIR voisine u
    (pas une amorce) de son FAB k vers un FAB k2 voisin de u — k restant connexe, (3)(4)(5) respectées — puis de
    rattacher s à k2. On retient le geste qui dégrade le moins le critère (1)."""
    fab = fab0.copy()
    K = len(amorces)
    interdit = np.zeros((inst.n, inst.n), dtype=bool)
    for a, b in L:
        interdit[a, b] = interdit[b, a] = True
    fixes = set(amorces)
    deja = violations(inst, fab, K, L, Cmax, Amax)
    if deja:
        # une amorce (ou un FAB) dépasse déjà les limites : aucun geste ne peut rendre la solution réalisable
        return fab, [], False

    def admissible(j, membres, extra=()):
        tous = list(membres) + list(extra)
        k = fab[membres[0]] if len(membres) else -1
        if interdit[j, tous].any():
            return False
        if Cmax is not None and inst.C[tous].sum() + inst.C[j] > Cmax[k] + 1e-6:
            return False
        if Amax is not None and inst.A[tous].sum() + inst.A[j] > Amax[k] + 1e-6:
            return False
        return True

    gestes = []
    while True:
        bloquees = [j for j in range(inst.n) if fab[j] < 0]
        if not bloquees:
            break
        best = None
        for s_ in bloquees:
            vs = np.where(inst.y[s_])[0]
            for k2 in set(fab[vs]) - {-1}:
                m2 = list(np.where(fab == k2)[0])
                if admissible(s_, m2):
                    g = int(inst.D[s_, m2].sum())
                    if best is None or g > best[0]:
                        best = (g, s_, None, None, k2)
            for u in vs:
                k = fab[u]
                if k < 0 or u in fixes:
                    continue
                reste = [l for l in np.where(fab == k)[0] if l != u]
                if not reste or not connexe(inst, reste):
                    continue
                for k2 in set(fab[np.where(inst.y[u])[0]]) - {k, -1}:
                    m2 = list(np.where(fab == k2)[0])
                    if not admissible(u, m2) or not admissible(s_, m2, (u,)):
                        continue
                    g = int(inst.D[u, m2].sum() - inst.D[u, reste].sum() + inst.D[s_, m2 + [u]].sum())
                    if best is None or g > best[0]:
                        best = (g, s_, u, k, k2)
        if best is None:
            break
        g, s_, u, k, k2 = best
        if u is not None:
            fab[u] = k2
            gestes.append(f"{inst.codes[u]} : FAB {k + 1} → FAB {k2 + 1}")
        fab[s_] = k2
        gestes.append(f"{inst.codes[s_]} → FAB {k2 + 1}")
    return fab, gestes, bool((fab >= 0).all())


def recherche_locale(inst, fab0, amorces, L=(), Cmax=None, Amax=None, objectif="critere_1", max_iter=500):
    """Amélioration par déplacements d'une seule FIR (hors FIR des hubs) vers un FAB voisin : les deux FAB
    restent connexes, (3) (4) (5) restent satisfaites. Meilleure amélioration à chaque pas.
    objectif « critere_1 » : maximiser (1) ; « transferts » : minimiser les transferts directs entre FAB."""
    fab = fab0.copy()
    K = len(amorces)
    W = inst.D if objectif == "critere_1" else inst.T + inst.T.T
    interdit = np.zeros((inst.n, inst.n), dtype=bool)
    for a, b in L:
        interdit[a, b] = interdit[b, a] = True
    fixes = set(amorces)
    mouvements = []
    for _ in range(max_iter):
        best = None
        for j in range(inst.n):
            if j in fixes or fab[j] < 0:
                continue
            k = fab[j]
            reste = [l for l in np.where(fab == k)[0] if l != j]
            if not reste or not connexe(inst, reste):
                continue
            for k2 in set(fab[np.where(inst.y[j])[0]]) - {k, -1}:
                cible = np.where(fab == k2)[0]
                if interdit[j, cible].any():
                    continue
                if Cmax is not None and inst.C[cible].sum() + inst.C[j] > Cmax[k2] + 1e-6:
                    continue
                if Amax is not None and inst.A[cible].sum() + inst.A[j] > Amax[k2] + 1e-6:
                    continue
                gain = int(W[j, cible].sum() - W[j, reste].sum())
                if gain > 0 and (best is None or (gain, -j, -k2) > best[0]):
                    best = ((gain, -j, -k2), j, k, k2)
        if best is None:
            break
        (gain, _, _), j, k, k2 = best
        fab[j] = k2
        mouvements.append(f"{inst.codes[j]} : FAB {k + 1} → FAB {k2 + 1} (gain {gain})")
    return fab, mouvements


# ----------------------------------------------------------------------------------------------------------
# Cartes
# ----------------------------------------------------------------------------------------------------------
LON0_PROJ, LAT0_PROJ = 15.0, 0.0
# 8 teintes de la palette de référence (ordre fixe) + une 9e pour le 9e FAB ; chaque FAB porte aussi son nom
# sur la carte (encodage secondaire : l'identité ne repose pas sur la seule couleur).
COULEURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948", "#8a6a3b"]


def laea(lon, lat):
    """Projection azimutale équivalente de Lambert (sphère), centrée sur (LAT0_PROJ, LON0_PROJ)."""
    lam = np.radians(np.asarray(lon) - LON0_PROJ)
    phi = np.radians(np.asarray(lat))
    p0 = math.radians(LAT0_PROJ)
    k = np.sqrt(2.0 / (1.0 + math.sin(p0) * np.sin(phi) + math.cos(p0) * np.cos(phi) * np.cos(lam)))
    x = k * np.cos(phi) * np.sin(lam)
    yv = k * (math.cos(p0) * np.sin(phi) - math.sin(p0) * np.cos(phi) * np.cos(lam))
    return x * 6371.0, yv * 6371.0


class Fond:
    """Géométries projetées des FIR (chevauchements VATSpy résolus comme dans la grille) et des pays."""

    def __init__(self, ref, inst):
        import shapely
        from shapely.geometry import box, shape
        meta = json.loads((ref / "meta.json").read_text())
        G = meta["grille"]
        grille = np.load(ref / "grille_fir.npy", mmap_mode="r")
        idx_meta = {f["id"]: k for k, f in enumerate(meta["firs"])}
        cont = json.loads((ref / "contours.json").read_text())
        geo = {f["id"]: shape(f["geom"]).buffer(0) for f in cont["fir"]}
        # chevauchements : la zone commune va à la FIR qui la possède dans la grille
        codes = [c for c in inst.codes if c in geo]
        for i, a in enumerate(codes):
            for b in codes[i + 1:]:
                if not geo[a].intersects(geo[b]):
                    continue
                inter = geo[a].intersection(geo[b])
                if inter.area < 1e-3:
                    continue
                pt = inter.representative_point()
                r = int((pt.y - G["lat0"]) / G["res"])
                c = int((pt.x - G["lon0"]) / G["res"])
                v = int(grille[r, c]) if 0 <= r < G["nrows"] and 0 <= c < G["ncols"] else -1
                gagnant = a if v == idx_meta.get(a) else b if v == idx_meta.get(b) else a
                perdant = b if gagnant == a else a
                geo[perdant] = geo[perdant].difference(geo[gagnant]).buffer(0)
        cadre = box(-40, -48, 77, 41)
        self.fir = {}
        for cde, g in geo.items():
            g = g.intersection(cadre)
            g = shapely.segmentize(g, 0.5)
            self.fir[cde] = shapely.transform(g, lambda xy: np.column_stack(laea(xy[:, 0], xy[:, 1])))
        self.pays = []
        for p in cont["pays"]:
            g = shape(p["geom"]).buffer(0).intersection(cadre)
            if g.is_empty:
                continue
            g = shapely.segmentize(g, 0.5)
            self.pays.append(shapely.transform(g, lambda xy: np.column_stack(laea(xy[:, 0], xy[:, 1]))))
        # emprise : ce qui est réellement dessiné (FIR découpées au cadre), avec une marge
        xs, ys = [], []
        for g in self.fir.values():
            if not g.is_empty:
                b = g.bounds
                xs += [b[0], b[2]]; ys += [b[1], b[3]]
        self.etendue = (min(xs) - 150, max(xs) + 150, min(ys) - 150, max(ys) + 150)
        # contours des FAB : petits interstices entre polygones VATSpy voisins refermés (± 12 km)
        self.ferme_km = 12.0


def trace_geom(ax, g, **kw):
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath
    polys = [g] if g.geom_type == "Polygon" else [p for p in getattr(g, "geoms", []) if p.geom_type == "Polygon"]
    for p in polys:
        verts, codes = [], []
        for ring in [p.exterior] + list(p.interiors):
            xy = np.asarray(ring.coords)
            if len(xy) < 3:
                continue
            verts.extend(xy.tolist())
            codes.extend([MPath.MOVETO] + [MPath.LINETO] * (len(xy) - 2) + [MPath.CLOSEPOLY])
        if verts:
            ax.add_patch(PathPatch(MPath(verts, codes), **kw))


def coupe(texte, taille, gras, largeur_pt):
    """Coupe un texte en lignes qui tiennent dans largeur_pt (points typographiques), largeur mesurée avec la
    police réellement utilisée par matplotlib (pas d'estimation au nombre de caractères)."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.font_manager import FontProperties
    r = RendererAgg(10, 10, 72)          # à 72 ppp, 1 pixel = 1 point
    prop = FontProperties(size=taille, weight="bold" if gras else "normal")

    def larg(t):
        return r.get_text_width_height_descent(t, prop, ismath=False)[0]

    lignes = []
    for para in texte.split("\n"):
        cur = ""
        for mot in para.split(" "):
            essai = mot if not cur else cur + " " + mot
            if cur and larg(essai) > largeur_pt:
                lignes.append(cur)
                cur = mot
            else:
                cur = essai
        if cur:
            lignes.append(cur)
    return lignes


def carte(fond, inst, fab, amorces, hubs_pts, titre, sous_titre, noms_fab, chemin, ax=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from shapely.ops import unary_union
    fondu = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.72)
    seul = ax is None
    T_TITRE, T_SOUS, INTERL = 12, 10, 1.3
    if seul:
        # mise en page explicite : bandeau de titre (hauteur selon le nombre de lignes du titre ET du sous-titre,
        # coupés à la largeur réelle de la figure), carte, pied
        e = fond.etendue
        larg, marge = 10.5, 0.12
        utile_pt = (larg - 2 * marge) * 72 * 0.98
        l_titre = coupe(titre, T_TITRE, True, utile_pt)
        l_sous = coupe(sous_titre or "", T_SOUS, False, utile_pt)
        h_l_titre, h_l_sous = T_TITRE * INTERL / 72, T_SOUS * INTERL / 72
        h_carte = (larg - 2 * marge) * (e[3] - e[2]) / (e[1] - e[0])
        h_titre = 0.10 + h_l_titre * len(l_titre) + (0.06 + h_l_sous * len(l_sous) if l_sous else 0.0) + 0.10
        h_pied = 0.28
        H = h_titre + h_carte + h_pied
        fig = plt.figure(figsize=(larg, H), dpi=130)
        ax = fig.add_axes([marge / larg, h_pied / H, (larg - 2 * marge) / larg, h_carte / H])
    ax.set_facecolor("#f4f6f8")
    for g in fond.pays:
        trace_geom(ax, g, facecolor="none", edgecolor="#b9b7b0", linewidth=0.35, zorder=1)
    K = len(amorces)
    for j, cde in enumerate(inst.codes):
        if cde not in fond.fir:
            continue
        k = fab[j]
        coul = COULEURS[k % len(COULEURS)] if k >= 0 else "#d9d9d9"
        trace_geom(ax, fond.fir[cde], facecolor=coul, alpha=0.55 if k >= 0 else 0.9, edgecolor="white",
                   linewidth=0.6, zorder=2)
    for k in range(K):
        membres = [fond.fir[inst.codes[j]] for j in np.where(fab == k)[0] if inst.codes[j] in fond.fir]
        if membres:
            u = unary_union([m.buffer(fond.ferme_km) for m in membres]).buffer(-fond.ferme_km)
            trace_geom(ax, u, facecolor="none", edgecolor="#222222", linewidth=1.6, zorder=3)
    for j, cde in enumerate(inst.codes):
        g = fond.fir.get(cde)
        if g is None or g.is_empty:
            continue
        pt = g.representative_point()
        if not (fond.etendue[0] < pt.x < fond.etendue[1] and fond.etendue[2] < pt.y < fond.etendue[3]):
            continue
        px, py = pt.x, pt.y
        for (lon, lat, _) in hubs_pts:          # écarte le code de la FIR de l'étoile du hub
            hx, hy = laea(lon, lat)
            if abs(hx - px) < 450 and abs(hy - py) < 220:
                py = hy - 260 if hy >= py - 50 else py
        pt = type("P", (), {"x": px, "y": py})
        ax.text(pt.x, pt.y, cde, fontsize=6.3 if seul else 4.6, ha="center", va="center", color="#1d1d1b", zorder=5,
                bbox=fondu)
    for (lon, lat, code) in hubs_pts:
        x, yv = laea(lon, lat)
        ax.plot(x, yv, marker="*", markersize=13 if seul else 8, color="#111111", markeredgecolor="white",
                markeredgewidth=0.8, zorder=6)
        ax.text(x + 110, yv - 40, code, fontsize=7.5 if seul else 5.5, fontweight="bold", color="#111111", zorder=6,
                ha="left", va="top", bbox=fondu)
    if not seul:
        bbox = ax.get_position()
        utile_pt = bbox.width * ax.figure.get_size_inches()[0] * 72 * 0.98
        ax.set_title("\n".join(coupe(titre, 7.5, False, utile_pt) + coupe(sous_titre or "", 7.5, False, utile_pt)),
                     fontsize=7.5, loc="left")
    ax.set_xlim(fond.etendue[0], fond.etendue[1])
    ax.set_ylim(fond.etendue[2], fond.etendue[3])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#c8c6bf")
    poignees = [Patch(facecolor=COULEURS[k % len(COULEURS)], alpha=0.55, edgecolor="#222222", label=noms_fab[k])
                for k in range(K)]
    if (fab < 0).any():
        poignees.append(Patch(facecolor="#d9d9d9", edgecolor="#222222", label="FIR non affectée"))
    poignees.append(Line2D([], [], marker="*", color="#111111", linestyle="none", markersize=10, label="hub (amorce)"))
    ax.legend(handles=poignees, loc="lower left", fontsize=7.4 if seul else 5.2, frameon=True, framealpha=0.92,
              title="Blocs (FAB)", title_fontsize=8 if seul else 5.6)
    if seul:
        fig.text(marge / larg, 1 - 0.10 / H, "\n".join(l_titre), fontsize=T_TITRE, fontweight="bold", va="top", ha="left",
                 color="#0b0b0b", linespacing=INTERL)
        if l_sous:
            y_sous = 0.10 + h_l_titre * len(l_titre) + 0.06
            fig.text(marge / larg, 1 - y_sous / H, "\n".join(l_sous), fontsize=T_SOUS, va="top", ha="left", color="#2b2a28",
                     linespacing=INTERL)
        fig.text(marge / larg, 0.08 / H, "Projection azimutale équivalente de Lambert (centre 0°, 15° E). FIR : VATSpy (approximation). "
                 "Trafic : adsb.lol (ODbL), " + f"{inst.periode['premier_jour']} → {inst.periode['dernier_jour']}.",
                 fontsize=6.5, color="#52514e")
        fig.savefig(chemin)
        plt.close(fig)


# ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # défauts : dossier FAB du jeu (fab/ ou fab-2025/ selon VOLS_JEU ; VOLS_FAB prioritaire, voir jeu.py)
    ap.add_argument("--instance", default=str(jeu.FAB / "instance_fab.json"))
    ap.add_argument("--hubs", default=str(jeu.FAB / "hubs.csv"))
    ap.add_argument("--ref", default=str(ICI / "ref"))
    ap.add_argument("--sortie", default=str(jeu.FAB / "scenarios"))
    ap.add_argument("--sans-cartes", action="store_true")
    a = ap.parse_args()
    SORTIE = Path(a.sortie)
    SORTIE.mkdir(parents=True, exist_ok=True)
    inst = Instance(a.instance)
    hubs = pd.read_csv(a.hubs, keep_default_na=False)
    coord = {r.code: (r.lat, r.lon) for r in hubs.itertuples()}
    nom_aero = {r.code: VILLES_FR.get(r.code, r.ville or r.nom) for r in hubs.itertuples()}
    an = 365.0 / jours_effectifs(inst.periode)     # journées effectives : hors trous de la source
    journal(f"instance : {inst.n} FIR, N_FLT = {inst.N_FLT}, NCFIR = {int(inst.D.sum()):,}, croisière : {inst.croisiere}")
    journal(f"jeu « {inst.libelle} » : {inst.periode['n_jours']} journées couvertes"
            + (f" sur {inst.periode['n_jours_periode']}" if inst.periode.get("n_jours_periode") else "")
            + (f", tables par mois : {len(inst.mois)} mois" if inst.mois else ", pas de tables par mois dans l'instance"))
    if inst.jeu != jeu.NOM:
        journal(f"⚠ l'instance est celle du jeu « {inst.jeu} », VOLS_JEU vaut « {jeu.NOM} » : les textes suivent l'instance")

    # scénarios : ceux de l'article puis nos propres hubs (premiers aéroports de FIR distinctes)
    scen = []
    for s in SCENARIOS_ARTICLE:
        scen.append({"nom": s["nom"], "famille": "article", "hubs": s["hubs"],
                     "fir": [HUBS_ARTICLE[h][1] for h in s["hubs"]],
                     "villes": [HUBS_ARTICLE[h][0] for h in s["hubs"]], "L": s["L"], "article": s["article"]})
    nos = hubs[(hubs.fir != "") & (hubs.rang_fir_distincte > 0)].sort_values("rang_fir_distincte")
    for K in (3, 5, 7, 9):
        h = nos.head(K)
        scen.append({"nom": f"N{K}", "famille": "nos_hubs", "hubs": list(h.code), "fir": list(h.fir),
                     "villes": [nom_aero.get(c, c) for c in h.code], "L": [], "article": None})

    lignes, lignes_rl, fond = [], [], None
    lignes_mois = []           # stabilité par mois (rho_par_mois.csv), si l'instance porte les tables par mois
    rejets_par_cle = {}
    t_debut = time.time()
    if not a.sans_cartes:
        journal("préparation du fond de carte")
        fond = Fond(Path(a.ref), inst)
    panneaux = {}
    for s in scen:
        K = len(s["fir"])
        amorces = [inst.pos[c] for c in s["fir"]]
        L = [(inst.pos[x], inst.pos[y]) for x, y in s["L"]]
        Ctot, Atot = inst.C.sum(), inst.A.sum()
        variantes = [("a", None, None)]
        Cb = np.full(K, FACTEUR_LIMITES * Ctot / K)
        Ab = np.full(K, FACTEUR_LIMITES * Atot / K)
        variantes.append(("b", Cb, Ab))
        variantes.append(("d", Cb, None))      # hors consigne : capacité (3) seule, sans limite d'aire (4)
        for var, Cmax, Amax in variantes:
            res = glouton(inst, amorces, L, Cmax, Amax)
            if var == "b" and res["statut"] != "faisable":
                # (c) remède de l'article : revoir les limites en cause (× 1,1) jusqu'à trouver une solution ;
                # une amorce qui dépasse seule une limite est une cause comme une autre (rejet « C » ou « A »)
                Cc, Ac = Cb.copy(), Ab.copy()
                res_c, nC, nA = res, 0, 0
                while res_c["statut"] != "faisable" and nC + nA < MAX_REVUES:
                    # en cause : refus d'une FIR restée sans FAB, ou amorce qui dépasse seule une limite ; un refus
                    # suivi de l'acceptation de la FIR dans un autre FAB n'est pas une cause
                    restantes = set(res_c["non_affectees"])
                    cause = {r["contraintes"] for r in res_c["rejets"] if r["amorce"] or r["fir"] in restantes}
                    touche = False
                    if any("C" in c for c in cause):
                        Cc *= PAS_REVUE; nC += 1; touche = True
                    if any("A" in c for c in cause):
                        Ac *= PAS_REVUE; nA += 1; touche = True
                    if not touche:
                        break
                    res_c = glouton(inst, amorces, L, Cc, Ac)
                variantes_eff = [("b", res, Cmax, Amax, (0, 0)), ("c", res_c, Cc, Ac, (nC, nA))]
            else:
                variantes_eff = [(var, res, Cmax, Amax, (0, 0))]
            for v, r, Cm, Am, (nrC, nrA) in variantes_eff:
                m = mesures(inst, r["fab"], K, L, Cm, Am)
                noms_fab = [f"FAB {k + 1} — {s['villes'][k]} ({s['fir'][k]}) : {m['tailles'][k]} FIR" for k in range(K)]
                cle = f"{s['nom']}{v}"
                aff = pd.DataFrame({
                    "j": np.arange(1, inst.n + 1), "code": inst.codes, "nom": inst.noms,
                    "fab": [int(k) + 1 if k >= 0 else 0 for k in r["fab"]],
                    "fab_hub": [s["hubs"][k] if k >= 0 else "" for k in r["fab"]],
                    "fab_fir_amorce": [s["fir"][k] if k >= 0 else "" for k in r["fab"]],
                    "amorce": [j in amorces for j in range(inst.n)],
                    "A_km2": inst.A, "km_croisiere": inst.C, "n_vols": inst.n_vols})
                ordre = {e["fir"]: e for e in r["etapes"]}
                aff["etape_affectation"] = [ordre[c]["etape"] if c in ordre else 0 for c in inst.codes]
                aff["D_avec_fab_a_l_ajout"] = [ordre[c]["D_avec_fab"] if c in ordre else np.nan for c in inst.codes]
                aff.to_csv(SORTIE / f"{cle}.csv", index=False)
                if r["rejets"]:
                    pd.DataFrame(r["rejets"]).to_csv(SORTIE / f"{cle}_rejets.csv", index=False)
                art = s["article"] or {}
                fl = fr(FACTEUR_LIMITES, 1)
                lib = {"a": "sans (3)(4)", "b": f"C_max, A_max = {fl} × moyenne",
                       "c": (f"limites de (b) revues : C_max × {fr(PAS_REVUE, 1)}^{nrC}, A_max × {fr(PAS_REVUE, 1)}^{nrA}"
                             if v == "c" else ""),
                       "d": f"(3) seule : C_max = {fl} × moyenne, sans (4)"}[v]
                amorce_ko = r.get("amorce_hors_limites", False)
                sans_mesure = amorce_ko   # aucune FIR affectée : NCFAB, ρ… n'ont pas de sens
                lignes.append({
                    "scenario": s["nom"], "variante": v, "contraintes": lib, "famille": s["famille"], "N_FAB": K,
                    "hubs": " ".join(s["hubs"]), "fir_amorces": " ".join(s["fir"]), "villes": " / ".join(s["villes"]),
                    "L": " ".join(f"{x}/{y}" for x, y in s["L"]),
                    "statut": r["statut"], "raison": r["raison"], "amorce_hors_limites": amorce_ko,
                    "non_affectees": " ".join(r["non_affectees"]),
                    "contraintes_respectees": m["contraintes_respectees"], "contraintes_violees": m["contraintes_violees"],
                    "NCFIR": m["NCFIR"], "NCFAB": "" if sans_mesure else m["NCFAB"],
                    "rho": "" if sans_mesure else round(m["rho"], 6),
                    "rho_max": round(inst.rho_max, 6),
                    "rho_relatif": "" if sans_mesure else round(m["rho"] / inst.rho_max, 6),
                    "NCFAB_article": art.get("NCFAB", ""), "rho_article": art.get("rho", ""),
                    "NCFIR_annualise": int(arrondi3(m["NCFIR"] * an)),
                    "NCFAB_annualise": "" if sans_mesure else int(arrondi3(m["NCFAB"] * an)),
                    "critere_1": "" if sans_mesure else m["critere_1"],
                    "rho_toutes_paires": "" if sans_mesure else round(m["rho_toutes_paires"], 6),
                    "rho_D_croisiere": "" if sans_mesure else round(m["rho_D_croisiere"], 6),
                    "transferts_FIR": m["transferts_FIR"], "transferts_FAB": "" if sans_mesure else m["transferts_FAB"],
                    "ratio_transferts": "" if sans_mesure else round(m["ratio_transferts"], 6),
                    "ratio_transferts_avec_EXT": "" if sans_mesure else round(m["ratio_transferts_avec_EXT"], 6),
                    "tailles": "/".join(map(str, m["tailles"])),
                    "Mkm_croisiere_par_FAB": "/".join(f"{x / 1e6:.1f}" for x in m["km_croisiere"]),
                    "Mkm2_par_FAB": "/".join(f"{x / 1e6:.2f}" for x in m["aire"]),
                    "Cmax_Mkm": round(float(Cm[0]) / 1e6, 2) if Cm is not None else "",
                    "Amax_Mkm2": round(float(Am[0]) / 1e6, 2) if Am is not None else "",
                    "revues_C": nrC if v == "c" else "", "revues_A": nrA if v == "c" else "",
                    "n_rejets": len(r["rejets"]), "connexes": m["connexes"],
                    "toutes_affectees_une_fois": m["toutes_affectees_une_fois"],
                })
                rejets_par_cle[cle] = r["rejets"]
                if inst.mois and not sans_mesure:
                    lignes_mois += stabilite_par_mois(inst, s, v, r, amorces, L, K)
                journal(f"{cle:5s} {r['statut']:10s} ρ = {m['rho']:.3f}  NCFAB = {m['NCFAB']:>9,}  transferts entre FAB "
                        f"{m['ratio_transferts']:.3f}  tailles {m['tailles']}  contraintes "
                        f"{'respectées' if m['contraintes_respectees'] else 'VIOLÉES ' + m['contraintes_violees']}  {r['raison']}")
                if r["statut"] == "faisable" and m["contraintes_respectees"] and m["toutes_affectees_une_fois"]:
                    etat = "solution complète"
                elif r["statut"] == "faisable":
                    etat = "solution complète MAIS contrainte violée : " + (m["contraintes_violees"] or "FIR non affectée")
                else:
                    etat = "PAS DE SOLUTION : " + r["raison"] + (" — aucune autre FIR affectée" if amorce_ko else "")
                pts = [(coord[h][1], coord[h][0], h) for h in s["hubs"] if h in coord]
                titre = (f"Scénario {s['nom']} — {K} FAB ({', '.join(s['villes'])})" if s["famille"] == "article"
                         else f"Variante {s['nom']} — {K} FAB amorcés par nos {K} premiers hubs")
                if fond is not None:
                    if sans_mesure:
                        ligne2 = "ρ sans objet (aucune FIR affectée en dehors des amorces)"
                    else:
                        ligne2 = (f"ρ = NCFAB/NCFIR = {fr(m['rho'], 3)}"
                                  + (f" (article : {fr(art['rho'], 3)})" if art else "")
                                  + f" · transferts directs entre FAB : {pc(m['ratio_transferts'])} des transferts entre FIR")
                    carte(fond, inst, r["fab"], amorces, pts, titre, f"Variante ({v}) {lib} · {etat}\n{ligne2}",
                          noms_fab, SORTIE / f"carte_{cle}.png")
                    if s["famille"] == "article" and v == "a":
                        panneaux[s["nom"]] = (r["fab"].copy(), amorces, pts, noms_fab, m, False)
                # hors article, à part : réparation d'une solution bloquée, puis recherche locale
                depart, gestes = r["fab"], []
                if r["statut"] != "faisable":
                    depart, gestes, complet = reparation(inst, r["fab"], amorces, L, Cm, Am)
                    m_r = mesures(inst, depart, K, L, Cm, Am)
                    lignes_rl.append({
                        "scenario": s["nom"], "variante": v, "methode": "reparation", "objectif_recherche_locale": "",
                        "solution_de_depart": "gloutonne",
                        "n_deplacements": len(gestes), "deplacements": " | ".join(gestes),
                        "remarque": ("impossible : " + r["raison"]) if amorce_ko else ("" if complet else "réparation incomplète"),
                        "rho_glouton": "" if sans_mesure else round(m["rho"], 6),
                        "rho_apres": "" if sans_mesure else round(m_r["rho"], 6),
                        "critere_1_glouton": "" if sans_mesure else m["critere_1"],
                        "critere_1_apres": "" if sans_mesure else m_r["critere_1"],
                        "ratio_transferts_glouton": "" if sans_mesure else round(m["ratio_transferts"], 6),
                        "ratio_transferts_apres": "" if sans_mesure else round(m_r["ratio_transferts"], 6),
                        "tailles_apres": "/".join(map(str, m_r["tailles"])), "connexes": m_r["connexes"],
                        "toutes_affectees_une_fois": m_r["toutes_affectees_une_fois"],
                        "contraintes_respectees": m_r["contraintes_respectees"]})
                    journal(f"      réparation : {'complète' if complet else 'impossible'} ρ = {m_r['rho']:.3f} {gestes}")
                    if not complet:
                        continue
                    pd.DataFrame({"code": inst.codes, "fab": depart + 1}).to_csv(SORTIE / f"{cle}_repare.csv", index=False)
                    if fond is not None:
                        nf = [f"FAB {k + 1} — {s['villes'][k]} ({s['fir'][k]}) : {m_r['tailles'][k]} FIR" for k in range(K)]
                        etat_r = ("" if m_r["contraintes_respectees"]
                                  else " · contrainte violée : " + m_r["contraintes_violees"])
                        carte(fond, inst, depart, amorces, pts, titre + " — solution RÉPARÉE (hors article)",
                              f"Variante ({v}) {lib}{etat_r} · gestes : {' ; '.join(gestes)}\nρ = {fr(m_r['rho'], 3)}"
                              + (f" (article : {fr(art['rho'], 3)})" if art else "")
                              + f" · transferts directs entre FAB : {pc(m_r['ratio_transferts'])}",
                              nf, SORTIE / f"carte_{cle}_repare.png")
                        if s["famille"] == "article" and v == "a":
                            panneaux[s["nom"]] = (depart.copy(), amorces, pts, nf, m_r, True)
                m0 = mesures(inst, depart, K, L, Cm, Am)
                for obj in ("critere_1", "transferts"):
                    f2, mv = recherche_locale(inst, depart, amorces, L, Cm, Am, objectif=obj)
                    m2 = mesures(inst, f2, K, L, Cm, Am)
                    lignes_rl.append({
                        "scenario": s["nom"], "variante": v,
                        "methode": "reparation+recherche_locale" if gestes else "recherche_locale",
                        "objectif_recherche_locale": obj,
                        "n_deplacements": len(mv), "deplacements": " | ".join(mv), "remarque": "",
                        "solution_de_depart": "gloutonne réparée" if gestes else "gloutonne",
                        "rho_glouton": round(m0["rho"], 6), "rho_apres": round(m2["rho"], 6),
                        "critere_1_glouton": m0["critere_1"], "critere_1_apres": m2["critere_1"],
                        "ratio_transferts_glouton": round(m0["ratio_transferts"], 6),
                        "ratio_transferts_apres": round(m2["ratio_transferts"], 6),
                        "tailles_apres": "/".join(map(str, m2["tailles"])), "connexes": m2["connexes"],
                        "toutes_affectees_une_fois": m2["toutes_affectees_une_fois"],
                        "contraintes_respectees": m2["contraintes_respectees"]})
                    if mv:
                        pd.DataFrame({"code": inst.codes, "fab": f2 + 1}).to_csv(
                            SORTIE / f"{cle}_recherche_locale_{obj}.csv", index=False)

    res = pd.DataFrame(lignes)
    res.to_csv(SORTIE / "resume.csv", index=False)
    pd.DataFrame(lignes_rl).to_csv(SORTIE / "resume_recherche_locale.csv", index=False)
    stab = pd.DataFrame(lignes_mois)
    if len(stab):
        stab.to_csv(SORTIE / "rho_par_mois.csv", index=False)
    if fond is not None and panneaux:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        e = fond.etendue
        fig, axs = plt.subplots(2, 2, figsize=(14, 14 * (e[3] - e[2]) / (e[1] - e[0]) + 1.6), dpi=130)
        for ax, nom in zip(axs.ravel(), ["S1", "S2", "S3", "S4"]):
            if nom not in panneaux:
                ax.axis("off"); continue
            f, am, pts, nf, m, rep = panneaux[nom]
            art = next(s for s in SCENARIOS_ARTICLE if s["nom"] == nom)["article"]
            carte(fond, inst, f, am, pts, f"Scénario {nom} — {len(am)} FAB" + (" (solution réparée, hors article)" if rep else ""),
                  f"ρ = {fr(m['rho'], 3)} (article : {fr(art['rho'], 3)}) · transferts entre FAB : {pc(m['ratio_transferts'])}",
                  nf, None, ax=ax)
        fig.suptitle("Les quatre scénarios de l'article recalculés sur nos données (variante a : sans contraintes (3)(4))",
                     fontsize=13, x=0.01, ha="left")
        fig.text(0.01, 0.004, f"Trafic adsb.lol (ODbL), {inst.periode['n_jours']} jours du {inst.periode['premier_jour']} "
                 f"au {inst.periode['dernier_jour']} · FIR VATSpy · projection équivalente de Lambert.", fontsize=7.5,
                 color="#52514e")
        fig.tight_layout(rect=(0, 0.01, 1, 0.975))
        fig.savefig(SORTIE / "cartes_scenarios_article.png")
        plt.close(fig)
    ecrire_lisezmoi(SORTIE, inst, res, pd.DataFrame(lignes_rl), rejets_par_cle, stab)
    # fichiers d'une exécution précédente que celle-ci n'a pas réécrits (p. ex. recherche locale d'une variante
    # devenue infaisable) : déplacés dans perimes/<date>/ — jamais effacés — pour ne pas laisser croire qu'ils sont à jour
    import re
    motif = re.compile(r"^(?:[SN]\d+[a-d].*\.csv|carte_.*\.png|cartes_scenarios_article\.png|resume.*\.csv|rho_par_mois\.csv"
                       r"|LISEZMOI_SCENARIOS\.txt)$")
    vieux = [f for f in SORTIE.iterdir() if f.is_file() and motif.match(f.name) and f.stat().st_mtime < t_debut - 1
             and not (a.sans_cartes and f.suffix == ".png")]
    if vieux:
        dest = SORTIE / "perimes" / time.strftime("%Y%m%d-%H%M%S")
        dest.mkdir(parents=True, exist_ok=True)
        for f in vieux:
            f.rename(dest / f.name)
        journal(f"{len(vieux)} fichier(s) d'une exécution précédente non réécrits, déplacés dans {dest} : "
                + ", ".join(sorted(f.name for f in vieux)))
    journal(f"terminé → {SORTIE}")


def nb(x):
    return fr(int(round(float(x))))


def retour(t, retrait="", largeur=116, premier=False):
    """Coupe un paragraphe à ~116 colonnes sans séparer « : », « ; », « % » du mot qui précède (retrait des lignes
    suivantes, et de la première si premier)."""
    import textwrap
    t = t.replace(" :", "\u00a0:").replace(" ;", "\u00a0;").replace(" %", "\u00a0%").replace(" »", "\u00a0»")
    return textwrap.fill(t, largeur, initial_indent=retrait if premier else "", subsequent_indent=retrait,
                         break_long_words=False, break_on_hyphens=False)


def somme_lisible(a, b, lim):
    """« a + b = s > lim » en millions, avec juste assez de décimales pour que s et lim se distinguent."""
    # la somme affichée est la somme des termes arrondis (lecture cohérente) ; assez de décimales pour qu'elle
    # dépasse visiblement la limite arrondie
    for d in (1, 2, 3, 4):
        q = 10 ** d
        ra, rb, rl = round(a / 1e6 * q), round(b / 1e6 * q), round(lim / 1e6 * q)
        if ra + rb > rl:
            break
    return fr(ra / q, d), fr(rb / q, d), fr((ra + rb) / q, d), fr(rl / q, d)


def phrase_croisiere(inst):
    ci = inst.croisiere_info
    j = ci.get("journees") or {}
    if ci["methode"] == "repli_longueur_totale":
        return (f"C_j = km TOTAUX dans la FIR (REPLI : aucune longueur de croisière calculée par la chaîne dans {inst.nom_final}/ ; "
                "relancer fab.py puis ce script après le retraitement v7, elle sera prise automatiquement).")
    po = ci.get("part_observee_croisiere")
    bo = ci.get("part_observee_croisiere_bornes")
    if po is not None and bo:
        t_po = (f" ; ≈ {pc(po, 0)} de ces km reposent sur des positions captées (bornes {fr(100 * bo[0], 0)}-{pc(bo[1], 0)} : "
                "la répartition dans une traversée mixte n'est pas connue), l'altitude est estimée ailleurs")
    elif po is not None:
        t_po = f" ; {pc(po)} de ces km reposent sur des positions captées, l'altitude est estimée ailleurs"
    else:
        t_po = ""
    if ci["methode"] in ("calculee", "mesuree"):   # « mesuree » : nom donné par fab.py jusqu'à sa version 8
        return (f"C_j = km de croisière (au-dessus du FL245) calculés par la chaîne sur les {j.get('n_jours_mesures', '?')} "
                "journées, sans extrapolation" + t_po
                + f" (méthode et conventions dans {inst.nom_fab}/LISEZMOI_FAB.txt) : la contrainte (3) et C_max en dépendent.")
    return (f"C_j = km de croisière calculés (FL245+, version 7 et suivantes) sur {j.get('n_jours_mesures', '?')} journées sur "
            f"{inst.periode['n_jours']} ({pc(ci['part_km_mesures'])} des km, {pc(ci['part_passages_mesures'])} des passages), "
            f"EXTRAPOLÉS ailleurs par FIR (détail dans {inst.nom_fab}/LISEZMOI_FAB.txt) : la contrainte (3) mêle valeurs de la chaîne "
            "et extrapolation.")


def decrit_rejet(rj, villes):
    k = int(rj["fab"])
    parts = []
    if "C" in rj["contraintes"]:
        if rj.get("amorce"):
            parts.append(f"(3) l'amorce seule : {mkm(rj['C_fir'])} > C_max {mkm(rj['C_max'])} M km")
        else:
            x1, x2, x3, x4 = somme_lisible(rj['C_fab'], rj['C_fir'], rj['C_max'])
            parts.append(f"(3) {x1} + {x2} = {x3} > C_max {x4} M km")
    if "A" in rj["contraintes"]:
        if rj.get("amorce"):
            parts.append(f"(4) l'amorce seule : {mkm(rj['A_fir'])} > A_max {mkm(rj['A_max'])} M km²")
        else:
            x1, x2, x3, x4 = somme_lisible(rj['A_fab'], rj['A_fir'], rj['A_max'])
            parts.append(f"(4) {x1} + {x2} = {x3} > A_max {x4} M km²")
    if "L" in rj["contraintes"]:
        parts.append("(5) paire interdite")
    nv = int(rj.get("n_fab_voisins", 0))
    qui = (f"FAB {k} ({villes[k - 1]}" + ("" if rj.get("amorce") else f", déjà {int(rj['taille_fab'])} FIR")
           + (", son seul FAB voisin" if nv == 1 and not rj.get("amorce") else "") + ")")
    return qui + " : " + " ; ".join(parts)


def texte_stabilite(inst, stab):
    """Section STABILITÉ PAR MOIS de LISEZMOI_SCENARIOS : ρ de chaque scénario (variante a) sur la période, mois par
    mois et à journées de poids égal ; FIR qui changent de FAB quand l'heuristique est relancée sur ces D."""
    fab = inst.nom_fab
    l = ["STABILITÉ PAR MOIS (poids inégal des mois dans D ; à part de l'article)", "-" * 70,
         retour(f"D, T et les C_j sont des sommes sur la période : chaque mois y pèse en proportion des vols captés, qui "
                f"dépendent du trafic et de la couverture ADS-B du moment (voir LIMITES et PAR MOIS dans {fab}/LISEZMOI_FAB.txt). "
                "rho_par_mois.csv mesure ce que cela change : pour chaque scénario × variante, l'affectation de la période "
                "est mesurée sur le D et le T de chaque tranche — « periode » (les valeurs de resume.csv), « jours_egaux » "
                "(Σ poids_jours_egaux × D_mois : chaque journée couverte pèse autant, quel que soit le nombre de vols captés "
                "ce mois-là) et chaque mois AAAA-MM — avec ρ, rho_max, rho_relatif et ratio_transferts de la tranche. Pour "
                "la variante (a), l'heuristique est en outre relancée sur le D de la tranche : statut_recalcule, "
                "n_fir_deplacees et fir_deplacees (FIR qui changent de FAB par rapport à l'affectation de la période), "
                f"rho_recalcule (ρ de cette autre affectation sur la tranche). mince = mois de moins de {SEUIL_JOURS_MOIS} "
                "journées couvertes (hors des fourchettes ci-dessous).")]
    if not len(stab):
        return l + ["Aucune affectation à mesurer.", ""]
    mois = stab[~stab.tranche.isin(["periode", "jours_egaux"])]
    pleins = sorted(mois.loc[~mois.mince.astype(bool), "tranche"].unique())
    minces = sorted(mois.loc[mois.mince.astype(bool), "tranche"].unique())
    nj = {m: int((inst.lignes_mois.get(m) or {}).get("n_jours", 0)) for m in pleins + minces}
    if len(pleins) < 2:
        seul = (f"un seul mois non mince ({pleins[0]}, {nj[pleins[0]]} journées)" if pleins
                else "aucun mois d'au moins " + str(SEUIL_JOURS_MOIS) + " journées")
        l.append(retour(f"À ce jour, {seul} : la stabilité d'un mois à l'autre ne peut pas encore être jugée ; "
                        "rho_par_mois.csv est en place et se remplira avec les journées à venir."))
    else:
        l.append(retour(f"Variante (a), {len(pleins)} mois de {min(nj[m] for m in pleins)} à {max(nj[m] for m in pleins)} "
                        "journées" + (f" (mois minces exclus : {', '.join(minces)})" if minces else "")
                        + " — ρ de l'affectation de la période : sur la période, fourchette des mois, à journées de poids "
                        "égal ; puis l'heuristique relancée sur chaque D (FIR qui changent de FAB) :"))
        for sc in stab.scenario.unique():
            g = stab[(stab.scenario == sc) & (stab.variante == "a")].set_index("tranche")
            gm = g.loc[[m for m in pleins if m in g.index]] if "periode" in g.index else g.iloc[:0]
            if len(gm) < 2 or "jours_egaux" not in g.index:
                continue
            rho = gm.rho.astype(float)
            lo, hi = rho.idxmin(), rho.idxmax()
            dep = pd.to_numeric(gm.n_fir_deplacees, errors="coerce").dropna().astype(int)
            n_eg = pd.to_numeric(pd.Series([g.n_fir_deplacees["jours_egaux"]]), errors="coerce").iloc[0]
            t = (f"  {sc}a : ρ = {fr(float(g.rho['periode']), 3)} ; par mois de {fr(rho[lo], 3)} ({lo}) à {fr(rho[hi], 3)} "
                 f"({hi}) ; à journées égales {fr(float(g.rho['jours_egaux']), 3)}. Heuristique relancée : ")
            if pd.notna(n_eg):
                t += ("même affectation" if n_eg == 0 else f"{int(n_eg)} FIR déplacée{'s' if n_eg > 1 else ''}") + " à journées égales"
            if len(dep):
                idem = int((dep == 0).sum())
                autres = dep[dep > 0]
                t += f" ; par mois, même affectation {idem} mois sur {len(dep)}"
                if len(autres):
                    pire = autres.idxmax()
                    codes = str(gm.fir_deplacees[pire]).split()
                    t += (f", sinon de {int(autres.min())} à {int(autres.max())} FIR déplacées (au plus en {pire} : "
                          f"{' '.join(codes[:N_FIR_CITEES])}{'…' if len(codes) > N_FIR_CITEES else ''})")
            l.append(retour(t + ".", " " * 8))
        l.append(retour("Lecture : ρ de l'affectation de la période qui bouge peu d'un mois à l'autre et à journées égales "
                        "= le poids inégal des mois (saison, croissance du réseau de récepteurs) ne pèse pas sur ρ. Quand "
                        "l'heuristique relancée déplace quelques FIR, ce sont des FIR de bordure, souvent peu observées, où "
                        "D repose sur peu de vols ; quand elle en déplace des dizaines d'un coup, ce n'est pas du bruit de "
                        "mesure mais l'effet « boule de neige » (voir LECTURE) qui profite ce mois-là à une autre amorce : "
                        "l'affectation gloutonne est alors fragile, et rho_recalcule dit ce que vaut l'autre découpage."))
    return l + [""]


def ecrire_lisezmoi(SORTIE, inst, res, rl, rejets_par_cle, stab=None):
    n_eff = jours_effectifs(inst.periode)
    an = 365.0 / n_eff
    # Période visée par le jeu (instance d'avant les jeux : clés absentes, textes d'origine)
    per = inst.periode
    fab = inst.nom_fab
    P, manq, civ = per.get("n_jours_periode"), per.get("n_jours_manquants"), per.get("annee_civile")
    complete = bool(per.get("complete")) and (P or 0) >= 365
    quasi = not per.get("complete") and per.get("part_couverte", 0.0) >= SEUIL_QUASI_COMPLETE   # quelques journées absentes
    croissance = bool((per.get("reseau") or {}).get("croissance_connue"))
    corrige = abs(an - 1) >= 0.0005            # période complète : reste-t-il des trous de la source à corriger ?
    if P is None:
        txt_jeu = ""
    elif per.get("complete"):
        txt_jeu = f" : toute la période du jeu « {inst.libelle} »" + (f", l'année civile {civ}" if civ else "")
    else:
        txt_jeu = (f" ; jeu « {inst.libelle} » : {nb(P)} journées visées du {per['debut']} au {per['fin']}, {nb(manq)} non "
                   "couvertes à ce jour")
    if complete:
        txt_ncfir = (f"NCFIR (11) = {nb(inst.D.sum())} sur " + (f"l'année {civ} entière" if civ else "la période, un an entier")
                     + (f", soit ≈ {approx3(inst.D.sum() * an)} après correction des trous de la source (× 365/{fr(n_eff, 2)} "
                        "journées effectives)" if corrige else "") + " ; article : ≈ 9 600 000 en 2023.")
    elif quasi:
        txt_ncfir = (f"NCFIR (11) = {nb(inst.D.sum())} sur la période, soit ≈ {approx3(inst.D.sum() * an)} par an "
                     f"(× 365/{fr(n_eff, 2)} journées effectives : correction mineure, pour les journées non couvertes et "
                     "les trous de la source) ; article : ≈ 9 600 000 en 2023.")
    else:
        txt_ncfir = (f"NCFIR (11) = {nb(inst.D.sum())} sur la période, soit ≈ {approx3(inst.D.sum() * an)} par an "
                     f"(× 365/{fr(n_eff, 2)} journées effectives, trous de la source déduits ; ordre de grandeur seulement, "
                     + ("les vols captés variant d'un mois à l'autre avec la saison et avec la croissance du réseau de "
                        "récepteurs" if croissance else "le trafic étant saisonnier")
                     + f" : voir PÉRIODE dans {fab}/LISEZMOI_FAB.txt) ; article : ≈ 9 600 000 en 2023.")
    if civ:   # un jeu « année civile » a la même fenêtre que l'article
        txt_ncfir += (" L'article porte sur une année de trafic : ce jeu, une année civile, est le plus directement "
                      "comparable" + ("" if per.get("complete") or quasi else f", une fois ses {nb(P)} journées couvertes")
                      + " ; la couverture ADS-B reste partielle" + (" et a grandi pendant l'année" if croissance else "")
                      + f" (LIMITES dans {fab}/LISEZMOI_FAB.txt) : nos totaux sont des minorants.")
    if complete:
        txt_annualise = (f"NCFIR_annualise, NCFAB_annualise = valeurs de la période × 365/{fr(n_eff, 2)} (période du jeu "
                         "entièrement couverte : seuls les trous de la source sont corrigés), arrondies à 3 chiffres "
                         "significatifs ;")
    elif quasi:
        txt_annualise = (f"NCFIR_annualise, NCFAB_annualise = valeurs de la période × 365/{fr(n_eff, 2)} (journées effectives : "
                         f"{inst.periode['n_jours']} journées moins les trous de la source ; correction mineure, la période du "
                         "jeu étant presque entièrement couverte), arrondies à 3 chiffres significatifs ;")
    else:
        txt_annualise = (f"NCFIR_annualise, NCFAB_annualise = valeurs de la période × 365/{fr(n_eff, 2)} (journées effectives : "
                         f"{inst.periode['n_jours']} journées moins les trous de la source), arrondies à 3 chiffres significatifs : "
                         + ("ordres de grandeur, les vols captés variant avec la saison et avec la croissance du réseau ;"
                            if croissance else "ordres de grandeur, le trafic étant saisonnier ;"))
    Ctot, Atot = inst.C.sum(), inst.A.sum()
    Ks = sorted(int(k) for k in res.N_FAB.unique())
    villes_sc = {r.scenario: r.villes.split(" / ") for r in res.itertuples()}

    def valeurs(r):
        """ρ et part des transferts recalculés à partir des comptes bruts (pas des colonnes arrondies)."""
        if r.amorce_hors_limites:
            return None, None
        return float(r.NCFAB) / float(r.NCFIR), float(r.transferts_FAB) / float(r.transferts_FIR)

    l = ["SCÉNARIOS FAB — heuristique gloutonne de l'article (section 4) sur nos données", "=" * 78, "",
         retour(f"Instance : {fab}/instance_fab.json ({inst.n} FIR, N_FLT = {nb(inst.N_FLT)} vols, {inst.periode['n_jours']} "
                f"jours du {inst.periode['premier_jour']} au {inst.periode['dernier_jour']}{txt_jeu})."),
         retour("Longueur de croisière : " + phrase_croisiere(inst)),
         retour(txt_ncfir),
         f"Transferts directs entre FIR (T) : {nb(inst.T.sum())} ; avec l'espace non africain (EXT) : {nb(inst.T.sum() + inst.T_ext)}.",
         retour(f"ρ maximal sur ces données (une FIR par FAB) : ρ_max = {fr(inst.rho_max, 3)} (voir LECTURE)."),
         "",
         "FICHIERS", "--------",
         "resume.csv                    une ligne par scénario × variante : statut, raison, contraintes_respectees (3)(4)(5)",
         "                              et contraintes_violees, NCFIR, NCFAB, ρ (6 décimales), rho_max, rho_relatif = ρ/ρ_max,",
         "                              valeurs de l'article, critère (1), transferts entre FAB / entre FIR, tailles, km de",
         "                              croisière et aire par FAB, C_max/A_max, nombre de révisions (c). Lignes dont l'amorce",
         "                              dépasse seule une limite (amorce_hors_limites) : NCFAB, ρ… laissés vides (aucune",
         "                              affectation). Autres colonnes :",
         "                              rho_D_croisiere = ρ recalculé avec D_fir_croisiere (une traversée n'y compte que si",
         "                              sa longueur de croisière est > 0) ;",
         retour(txt_annualise, " " * 30, premier=True),
         "                              connexes = vrai si chaque FAB est d'un seul tenant (au sens de y) ;",
         "                              rho_toutes_paires, ratio_transferts, ratio_transferts_avec_EXT : voir LECTURE.",
         "<scénario><variante>.csv      affectation FIR → FAB (fab = 0 : non affectée), ordre d'affectation, D au moment de l'ajout.",
         "<scénario><variante>_rejets.csv   refus de l'heuristique : FIR, FAB, contrainte (C = (3), A = (4), L = (5)), amorce,",
         "                              taille du FAB, C et A du FAB et de la FIR, C_max, A_max, nombre de FAB voisins.",
         "carte_<scénario><variante>.png    carte de chaque solution ; cartes_scenarios_article.png : les 4 scénarios (a).",
         "resume_recherche_locale.csv   réparation et amélioration par déplacements d'une FIR (à part de l'article) : une",
         "                              ligne par scénario × variante × méthode (reparation, recherche_locale ou",
         "                              reparation+recherche_locale) × objectif_recherche_locale (critere_1 : maximiser (1) ;",
         "                              transferts : minimiser les transferts directs entre FAB). solution_de_depart =",
         "                              « gloutonne » ou « gloutonne réparée » ; les colonnes *_glouton décrivent cette",
         "                              solution de départ (la réparée le cas échéant), *_apres le résultat ; deplacements,",
         "                              tailles_apres, connexes, toutes_affectees_une_fois, contraintes_respectees.",
         "<scénario><variante>_repare.csv   affectation réparée (code, fab), quand la réparation aboutit.",
         "<scénario><variante>_recherche_locale_<objectif>.csv   affectation (code, fab) après la recherche locale",
         "                              <objectif> = critere_1 ou transferts ; écrit seulement si au moins un déplacement.",
         "rho_par_mois.csv              stabilité par mois (à part de l'article) : voir STABILITÉ PAR MOIS ; écrit seulement si",
         "                              l'instance porte les tables par mois de fab.py.",
         "perimes/<date>/               fichiers d'une exécution précédente qui n'ont pas été réécrits (jamais effacés).", "",
         "SCÉNARIOS", "---------",
         "S1..S4 : hubs de l'article (Le Caire HECA→HECC, Johannesburg FAOR→FAJA, Casablanca GMMN→GMMM, Addis-Abeba",
         "HAAB→HAAA, Lagos DNMM→DNKK (Lagos est un secteur de Kano dans notre découpage), Alger DAAG→DAAA, Nairobi",
         "HKJK→HKNA, Dakar GOBD→GOOO, Kinshasa FZAA→FZZA). S2 : L = {(HHAA, HAAA), (DAAA, GMMM)} (Érythrée/Éthiopie",
         "explicite, Algérie/Maroc implicite) ; S1, S3, S4 : L vide comme dans l'article (en S3/S4 Alger et Casablanca sont",
         "deux amorces distinctes).",
         "N3..N9 : nos propres hubs (hubs.csv, premiers aéroports de FIR distinctes ; biaisés par la couverture ADS-B).",
         retour(f"Variantes : (a) sans (3) ni (4) ; (b) C_max = {fr(FACTEUR_LIMITES, 1)} × (km de croisière total) / N_FAB et "
                f"A_max = {fr(FACTEUR_LIMITES, 1)} × (aire totale) / N_FAB, identiques pour tous les FAB ; (c) seulement si (b) "
                f"échoue : les limites en cause sont multipliées par {fr(PAS_REVUE, 1)} et l'heuristique relancée, jusqu'à "
                "obtenir une solution (le remède que propose l'article : « some limits are reviewed »). Une limite est en "
                "cause si elle a motivé le refus d'une FIR restée sans FAB à la fin de l'essai (C_max pour (3), A_max pour "
                "(4)), ou si une amorce la dépasse seule ; un refus suivi de l'acceptation de la FIR dans un autre FAB ne "
                "compte pas (sinon chaque refus passager relèverait la limite jusqu'à la rendre inopérante, et (c) "
                "retomberait sur (a)). (d) capacité (3) seule (C_max de (b), pas de limite d'aire), sans révision."),
         "Limites de (b) et (d) :"]
    for K in Ks:
        l.append(f"  N_FAB = {K} : C_max = {mkm(FACTEUR_LIMITES * Ctot / K)} M km, A_max = {mkm(FACTEUR_LIMITES * Atot / K)} M km²")
    l.append(retour("Une amorce (FIR du hub) qui dépasse SEULE C_max ou A_max rend le problème infaisable dès "
                    "l'initialisation : l'article impose FAB_k = {j_k}. L'heuristique s'arrête alors (« l'amorce X dépasse "
                    "seule C_max »), aucune autre FIR n'est affectée, et (c) relève la limite en cause."))
    l.append(retour("Réparation (hors article) : quand l'heuristique se bloque sur une FIR sans FAB voisin admissible, une "
                    "FIR voisine change de FAB pour la libérer (fichiers *_repare.csv, carte_*_repare.png, lignes "
                    "« reparation » de resume_recherche_locale.csv) ; impossible quand une amorce dépasse déjà une limite."))
    l.append("")

    # blocages remarquables : amorces hors limites, FIR la plus vaste
    l += ["BLOCAGES", "--------"]
    ko = res[res.amorce_hors_limites.astype(bool)]
    for sc, g in ko.groupby("scenario", sort=False):
        rc = res[(res.scenario == sc) & (res.variante == "c")]
        txt = (f"{sc} ({', '.join(g.variante)}) : {g.iloc[0].raison}.")
        if len(rc) and "b" in set(g.variante):
            x = rc.iloc[0]
            txt += (f" (c) relève les limites (C_max × {fr(PAS_REVUE, 1)}^{int(x.revues_C)}, A_max × {fr(PAS_REVUE, 1)}^"
                    f"{int(x.revues_A)}) : {'solution complète' if x.statut == 'faisable' else 'toujours sans solution'}.")
        if "d" in set(g.variante):
            txt += " (d) n'a pas de révision : reste sans solution."
        l.append(retour(txt, "  "))
    jA = int(np.argmax(inst.A))
    cA, aA = inst.codes[jA], inst.A[jA]
    trop_K = [K for K in Ks if aA > FACTEUR_LIMITES * Atot / K + 1e-6]
    if trop_K:
        k0 = min(trop_K)
        l.append(retour(f"{cA} ({inst.noms[jA]}, {mkm(aA)} M km², la plus vaste FIR) dépasse seule A_max dès N_FAB ≥ {k0} "
                        f"(A_max ≤ {mkm(FACTEUR_LIMITES * Atot / k0)} M km²) : elle ne tient alors dans AUCUN FAB et (b) n'a "
                        "pas de solution complète.", "  "))
    for K in [K for K in Ks if K not in trop_K]:
        for r in res[(res.N_FAB == K) & (res.variante == "b")].itertuples():
            rjs = [x for x in rejets_par_cle.get(f"{r.scenario}b", []) if x["fir"] == cA]
            if rjs:
                fin = [int(t) for t in r.tailles.split("/")]
                l.append(retour(f"Avec N_FAB = {K} (A_max = {mkm(FACTEUR_LIMITES * Atot / K)} M km²), {cA} tiendrait seule ; "
                                f"en {r.scenario}b elle est refusée par " + " ; puis par ".join(
                                    decrit_rejet(x, villes_sc[r.scenario]) + f" — ce FAB compte {fin[int(x['fab']) - 1]} FIR "
                                    "à la fin" for x in rjs) + ".", "  "))
    l.append("")

    l += ["RÉSULTATS", "---------"]
    for r in res.itertuples():
        rho, rt = valeurs(r)
        if rho is None:
            l.append(retour(f"{r.scenario}{r.variante}  {r.statut:10s}  {r.raison} (aucune FIR affectée hors amorces)", " " * 6))
            continue
        art = f" (article {fr(float(r.rho_article), 3)})" if r.rho_article != "" else ""
        cst = "contraintes respectées" if r.contraintes_respectees else "CONTRAINTES VIOLÉES : " + r.contraintes_violees
        l.append(retour(f"{r.scenario}{r.variante}  {r.statut:10s}  ρ = {fr(rho, 3)}{art}  ρ/ρ_max = {fr(rho / inst.rho_max, 3)}  "
                        f"transferts entre FAB = {fr(rt, 3)}  tailles {r.tailles}  {cst}"
                        + (f"  — {r.raison}" if r.raison else ""), " " * 6))
    l.append("")
    l += ["DÉTAIL DES BLOCAGES (FIR non affectées et leurs refus)", "-" * 54]
    for r in res.itertuples():
        if r.statut == "faisable" or r.amorce_hors_limites:
            continue
        cle = f"{r.scenario}{r.variante}"
        for code in r.non_affectees.split():
            rjs = [x for x in rejets_par_cle.get(cle, []) if x["fir"] == code]
            if rjs:
                l.append(retour(f"{cle} {code} : " + " ; ".join(decrit_rejet(x, villes_sc[r.scenario]) for x in rjs) + ".",
                                " " * 6))
            else:
                l.append(f"{cle} {code} : jamais candidate (aucune FIR voisine affectée)")
    l.append("")

    l += ["LECTURE", "-------",
          retour("ρ (13) rapporte NCFAB (12) — somme de D_jj' sur les paires de FIR ADJACENTES de FAB différents — à NCFIR "
                 "(11) — somme de D_jj' sur TOUTES les paires. Les deux comptent des paires de FIR traversées par un même vol, "
                 "pas des franchissements : ρ n'est donc pas la part des passages de main supprimés."),
          retour(f"Plage de ρ : ρ ∈ [0, 1] par construction, mais sur ces données ρ ne peut pas dépasser "
                 f"ρ_max = {fr(inst.rho_max, 3)} : même avec une FIR par FAB, NCFAB = Σ des D_jj' sur les paires adjacentes = "
                 f"{fr(inst.rho_max, 3)} × NCFIR ; les {pc(1 - inst.rho_max)} restants de NCFIR relient des FIR non adjacentes "
                 "et n'entrent jamais dans (12). Cette plage bornée explique en partie pourquoi nos ρ sont plus bas que ceux "
                 "de l'article (dont la borne n'est pas publiée) ; rho_relatif = ρ/ρ_max permet de comparer à plage égale."),
          retour("ratio_transferts = transferts directs entre FIR de FAB différents / transferts directs entre FIR africaines "
                 "(T de fab.py) mesure, lui, la part des passages de main entre centres africains qui subsistent ; "
                 "ratio_transferts_avec_EXT y ajoute, au numérateur et au dénominateur, les entrées et sorties d'Afrique "
                 "(inchangées par le découpage). rho_toutes_paires = (NCFIR − critère (1)) / NCFIR : la part de D entre FAB "
                 "différents, adjacentes ou non."),
          retour("Effet « boule de neige » : l'heuristique ajoute la FIR qui maximise la SOMME des D avec les FIR déjà dans "
                 "le FAB ; le FAB qui grossit le plus vite gagne donc les comparaisons suivantes. Lequel l'emporte dépend "
                 "des amorces ; tailles des FAB en variante (a), lues dans les fichiers d'affectation :")]
    for r in res[res.variante == "a"].itertuples():
        t = [int(x) for x in r.tailles.split("/")]
        v = villes_sc[r.scenario]
        k_max = int(np.argmax(t))
        na = f" ; non affectée(s) : {r.non_affectees}" if r.non_affectees else ""
        l.append(retour(f"  {r.scenario}a : " + " · ".join(f"{v[k]} {t[k]}" for k in range(len(t)))
                        + f" — plus grand FAB : {v[k_max]} ({t[k_max]} FIR sur {inst.n}){na}", " " * 8))
    rl_c1 = rl[(rl.objectif_recherche_locale == "critere_1") & (rl.n_deplacements > 0)] if len(rl) else rl
    rl_tr = rl[(rl.objectif_recherche_locale == "transferts") & (rl.n_deplacements > 0)] if len(rl) else rl
    if len(rl_c1):
        rl_c1 = rl_c1.assign(g=rl_c1.rho_apres.astype(float) - rl_c1.rho_glouton.astype(float)).sort_values("g", ascending=False)
    if len(rl_tr):
        rl_tr = rl_tr.assign(g=rl_tr.ratio_transferts_apres.astype(float) - rl_tr.ratio_transferts_glouton.astype(float)
                             ).sort_values("g")
    rep_ = lambda x: " (après réparation)" if str(x.methode).startswith("reparation") else ""
    ex_rho = lambda d: ", ".join(f"{x.scenario}{x.variante} {fr(float(x.rho_glouton), 3)}{rep_(x)} → "
                                 f"{fr(float(x.rho_apres), 3)}" for x in d.itertuples())
    c1_h = rl_c1[rl_c1.g > 0] if len(rl_c1) else rl_c1
    c1_b = rl_c1[rl_c1.g < 0].sort_values("g") if len(rl_c1) else rl_c1
    ex_tr = ", ".join(f"{x.scenario}{x.variante} {fr(float(x.ratio_transferts_glouton), 3)}{rep_(x)} → "
                      f"{fr(float(x.ratio_transferts_apres), 3)}" for x in rl_tr.head(3).itertuples())
    t_c1 = ("Recherche locale sur le critère (1) (maximiser la somme des D entre FIR d'un même FAB) : sans (3) ni (4), le "
            "maximum de (1) est un FAB unique ; les amorces étant fixes, elle déplace des FIR des petits FAB vers les "
            "gros.")
    if len(c1_h) and len(c1_b):
        t_c1 += (f" Elle fait le plus souvent monter ρ ({len(c1_h)} cas sur {len(rl_c1)} où elle déplace au moins une FIR ; "
                 f"{ex_rho(c1_h.head(3))}), mais pas toujours : ρ baisse dans {len(c1_b)} cas ({ex_rho(c1_b.head(3))}). "
                 "(1) compte toutes les paires de FIR d'un même FAB, adjacentes ou non, ρ seulement les paires ADJACENTES "
                 "de FAB différents : faire monter (1) ne fait pas forcément baisser ρ. Ce n'est donc pas un moyen fiable "
                 "d'améliorer ρ.")
    elif len(c1_h):
        t_c1 += f" Elle fait monter ρ ({ex_rho(c1_h.head(3))}) : ce n'est pas une amélioration utile."
    elif len(c1_b):
        t_c1 += f" Elle fait baisser ρ ({ex_rho(c1_b.head(3))})."
    l += [retour(t_c1 + " La recherche locale « transferts » (minimiser les transferts directs entre FAB) réduit la "
                 "part des transferts qui franchissent une frontière de FAB" + (f" ({ex_tr})" if ex_tr else "")
                 + " : voir resume_recherche_locale.csv."),
          ""]
    if inst.mois:
        l += texte_stabilite(inst, stab if stab is not None else pd.DataFrame())
    l += ["TABLEAU (ρ ; article ; part des transferts directs FIR→FIR qui franchissent une frontière de FAB)", "-" * 78]
    for sc in res.scenario.unique():
        sub = res[res.scenario == sc].set_index("variante")
        cell = []
        for v in ("a", "b", "c", "d"):
            if v in sub.index:
                x = sub.loc[v]
                rho, rt = valeurs(x)
                if rho is None:
                    cell.append(f"({v}) amorce > limite")
                else:
                    cell.append(f"({v}) {fr(rho, 3)}{'' if x.statut == 'faisable' else '*'} / {fr(rt, 3)}")
        art = sub.iloc[0].rho_article
        art = fr(float(art), 3) if art != "" else "  -  "
        l.append(f"{sc:3s} article {art}   " + "   ".join(cell))
    l += ["* = pas de solution complète (FIR non affectées comptées chacune comme un bloc à part).",
          "« amorce > limite » = une amorce dépasse seule C_max ou A_max : pas de solution, aucune affectation (voir BLOCAGES).",
          ""]
    (SORTIE / "LISEZMOI_SCENARIOS.txt").write_text("\n".join(l) + "\n")


if __name__ == "__main__":
    main()
