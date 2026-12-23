#!/usr/bin/env python3
"""fab.py — paquet de données pour la conception de blocs d'espace aérien fonctionnels (FAB).

Fournit, à partir des vols consolidés (final/) et du référentiel (ref/), toutes les données du problème
d'affectation des FIR aux FAB de Zombré, Olanweraju, Krykhtine et Mora-Camino, « Designing extended air
traffic control areas » (SBPO) : N_FLT, N_FIR, NFLI_j, A_j, y_jj', d_ij, D_jj', ainsi que les transferts
directs T_jj' (passages de main d'une FIR à la suivante le long de la trajectoire reconstituée : positions captées
et arcs estimés), au niveau FIR et au niveau secteur.

Lecture seule de final/ et ref/ ; écrit uniquement dans fab/ (ou --sortie). Relançable à volonté :
la chaîne de traitement réécrit final/ (version 7 : longueur de croisière au-dessus du FL245) ; il suffit
alors de relancer ce script.

Jeux de données (jeu.py, variable VOLS_JEU) : sans VOLS_JEU, jeu d'origine (final/ → fab/) ; VOLS_JEU=2025, année
civile 2025 (final-2025/ → fab-2025/). Les options --final et --sortie gardent la priorité sur les dossiers du jeu ;
la période visée (jeu.DEBUT → jeu.FIN) sert aux textes (journées non couvertes, annualisation) et au découpage en
trimestres de la mesure de la croissance du réseau, jamais au choix des vols (c'est consolider.py qui filtre).

Lu aussi, pour les textes seulement (aucun calcul de D, T, C_j ou y n'en dépend) : la taille des archives
quotidiennes adsb.lol (ref/RELEASES_<an>.md, par flux.releases() et flux.choisir() ; importer flux n'exécute rien)
et les seuils de consolider.py et de traiter_jour.py (lus dans le code source, jamais exécuté).

Mémoire : les passages sont lus un niveau à la fois (FIR puis secteurs), en colonnes numériques (le code de zone
devient son indice dans duckdb), triés par vol et par heure : pointe mesurée ≈ 0,3 Go + 2,8 Go par million de vols
(voir le journal : « pointe mémoire »).

    nice -n 10 .venv/bin/python fab.py [--final final] [--ref ref] [--sortie fab]
    VOLS_JEU=2025 nice -n 10 .venv/bin/python fab.py
"""
import argparse
import ast
import gzip
import json
import math
import resource
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import jeu

ICI = Path(__file__).resolve().parent
# Noms des dossiers du jeu dans les textes (final/ et fab/ pour le jeu d'origine, final-2025/ et fab-2025/ pour 2025) :
# ceux du paquet livré, même quand un essai lit ou écrit ailleurs (--final, --sortie, VOLS_FINAL, VOLS_FAB).
NOM_FINAL = f"final{jeu.SUFFIXE}"
NOM_FAB = f"fab{jeu.SUFFIXE}"
R_TERRE = 6371.0088          # rayon moyen de la Terre (km), sphère de référence pour les aires et les longueurs
SEUIL_CONTIGU_S = 60         # deux passages séparés de ≤ 60 s sont considérés comme contigus (transfert direct)
PAS_CHARGE_S = 300           # échantillonnage de la charge simultanée : toutes les 5 minutes
CONTACT_PONCTUEL_KM = 25.0   # frontière plus courte : contact par un coin de la grille (signalé, y reste à 1)
N_AEROPORTS_FICHE = 12       # aéroports listés dans la colonne « aeroports » de fir.csv
# Une journée est retenue (traitée en version 7 ou plus : longueur de croisière calculée par la chaîne pour chaque
# traversée) si au moins cette part de ses passages FIR porte un km_croisiere. Sur une journée antérieure, la consolidation ne remplit km_croisiere
# que sur les arcs de complétion et les passages fusionnés (valeurs partielles, ou 0 issu d'une somme de vides) :
# ces valeurs sont ignorées.
SEUIL_JOUR_CALCULE = 0.95
BOUCLE_COURTE_S = 300        # boucle sur un même aéroport de moins de 5 min : artefact probable
# Tables par mois (niveau FIR) et mesure de la croissance du réseau de récepteurs.
SEUIL_JOURS_TRIMESTRE = 30   # rapport dernier / premier trimestre : au moins 30 journées sans trou dans chacun
SEUIL_JOURS_MOIS = 7         # mois couvert par moins de 7 journées : signalé « mince » (ρ_max, vols par jour fragiles)
N_FIR_RESEAU = 12            # FIR principales (par nombre de vols) suivies du premier au dernier trimestre
SEUIL_QUASI_COMPLETE = 0.95  # période du jeu couverte à 95 % au moins : « presque complète », annualisation mineure
# Taille de l'archive quotidienne adsb.lol (toutes les positions captées dans le monde : elle suit la taille du réseau
# de récepteurs) : médiane de chaque mois de la période du jeu, lue dans ref/RELEASES_<an>.md par archive_par_mois().
# Contexte du texte seulement (LISEZMOI, par_mois.csv, instance_fab.json : periode.reseau) : aucun calcul de D, T ou
# C_j n'en dépend. La croissance du réseau est dite « connue » pour un jeu quand la taille médiane des archives du
# dernier trimestre de sa période atteint SEUIL_CROISSANCE_ARCHIVE fois celle du premier (même seuil que le rapport
# PDF : 1,40 pour l'année 2025, 1,21 pour octobre 2025 – septembre 2026).
SEUIL_CROISSANCE_ARCHIVE = 1.25
PALIER_ARCHIVE = 0.05        # mois « au plus haut » de l'archive : à 5 % au plus du maximum (palier de l'été 2025)
MIO_PAR_GIO = 1024           # RELEASES.md annonce les tailles en Mio
# Seuils de la chaîne cités dans LISEZMOI_FAB (trous de la source, conventions de croisière des arcs) : lus dans le code
# source de consolider.py et de traiter_jour.py par constantes_chaine() ; valeurs ci-dessous si un fichier manque ou
# si un nom a changé (le journal le signale).
CONSTANTES_CHAINE = {
    "consolider.py": {"TROU_SOURCE_SEUIL": 0.5, "TROU_SOURCE_MIN_S": 1200, "TROU_SOURCE_VOISINS_J": 14,
                      "SEUIL_CROISIERE_FT": 24500, "PENTE_FT_KM": 172.0, "MONTEE_KM": 150.0},
    "traiter_jour.py": {"SAUT_DENSIFIE_S": 120, "PAS_DENSIFIE_KM": 25.0},
}
# Un transfert direct relie deux traversées : « observée » si sa part de km sur positions captées dépasse ce seuil,
# « estimée » si elle est nulle (décompte de la part des transferts qui reposent sur des arcs estimés).
SEUIL_TRAVERSEE_OBSERVEE = 0.99
OCTETS_MAXRSS = 1 if sys.platform == "darwin" else 1024   # unité de ru_maxrss : octets sur macOS, Kio sur Linux


def journal(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def pointe_memoire_go():
    """Pointe de mémoire résidente du processus depuis son démarrage (Go)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * OCTETS_MAXRSS / 1e9


def constantes_chaine():
    """Seuils de la chaîne cités dans les textes, lus dans le code source (arbre syntaxique, jamais exécuté) :
    affectations de premier niveau « NOM = nombre » ou « NOM = a * b ». Renvoie (valeurs, noms non relus)."""
    def nombre(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
            return nombre(n.left) * nombre(n.right)
        raise ValueError("pas un nombre")

    out, manquent = {}, []
    for fichier, defauts in CONSTANTES_CHAINE.items():
        lus = {}
        try:
            for n in ast.parse((ICI / fichier).read_text(encoding="utf-8")).body:
                if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                        and n.targets[0].id in defauts:
                    try:
                        lus[n.targets[0].id] = nombre(n.value)
                    except ValueError:
                        pass
        except (OSError, SyntaxError):
            pass
        for nom, defaut in defauts.items():
            out[nom] = lus.get(nom, defaut)
            if nom not in lus:
                manquent.append(f"{fichier}:{nom}")
    return out, manquent


def archive_par_mois():
    """Taille médiane de l'archive quotidienne adsb.lol pour chaque mois de la période du jeu, d'après
    ref/RELEASES_<an>.md : variante retenue par flux.choisir() (la même que la notice LISEZMOI et le rapport), toutes
    les journées publiées du mois, traitées ou non. Renvoie {"par_mois": {AAAA-MM: Gio par jour}, "trimestres":
    {"premier", "dernier" (Gio par jour, médianes des journées des trois premiers et des trois derniers mois de la
    période), "rapport"} ou None, "n_jours": journées publiées}. Dictionnaires vides si flux.py ou RELEASES.md manquent
    (paquet lancé hors du projet) : la croissance du réseau n'est alors pas « connue »."""
    vide = {"par_mois": {}, "trimestres": None, "n_jours": 0}
    try:
        import flux                        # définitions seulement : rien ne s'exécute à l'import
        rel = flux.releases()
        tailles = {j: flux.choisir(rel[j])[1][2] / MIO_PAR_GIO for j in jeu.jours_periode() if j in rel}
    except Exception as ex:
        journal(f"⚠ tailles des archives adsb.lol illisibles (flux.py, ref/RELEASES_<an>.md : {ex}) : "
                "croissance du réseau non signalée")
        return vide
    if not tailles:
        return vide
    mois = sorted({j[:7] for j in jeu.jours_periode()})
    par_mois = {m: round(statistics.median(v), 3) for m in mois if (v := [x for j, x in tailles.items() if j[:7] == m])}
    tri = None
    if len(mois) >= 6:
        t1 = [x for j, x in tailles.items() if j[:7] in mois[:3]]
        t4 = [x for j, x in tailles.items() if j[:7] in mois[-3:]]
        if t1 and t4:
            a, b = statistics.median(t1), statistics.median(t4)
            tri = {"premier": round(a, 3), "dernier": round(b, 3), "rapport": round(b / a, 4)}
    return {"par_mois": par_mois, "trimestres": tri, "n_jours": len(tailles)}


# ----------------------------------------------------------------------------------------------------------
# Géométrie
# ----------------------------------------------------------------------------------------------------------
def aire_anneau_km2(anneau):
    """Aire sphérique exacte d'un anneau dont les côtés sont des segments droits en (longitude, latitude),
    comme dans la grille de build_ref.py. Green : A = R² |∮ −sin φ dλ|, intégrale exacte par côté
    (φ linéaire en λ le long du côté)."""
    p = np.radians(np.asarray(anneau, dtype=float))
    if len(p) < 3:
        return 0.0
    if not np.allclose(p[0], p[-1]):
        p = np.vstack([p, p[:1]])
    l1, f1, l2, f2 = p[:-1, 0], p[:-1, 1], p[1:, 0], p[1:, 1]
    dl, df = l2 - l1, f2 - f1
    plat = np.abs(df) < 1e-12
    terme = np.where(plat, -np.sin(f1) * dl, -dl / np.where(plat, 1.0, df) * (np.cos(f1) - np.cos(f2)))
    return abs(float(terme.sum())) * R_TERRE ** 2


def aire_geom_km2(geom):
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return sum(aire_anneau_km2(p[0]) - sum(aire_anneau_km2(t) for t in p[1:]) for p in polys)


def aire_hors_grille_km2(geom, G):
    """Aire de la partie d'un polygone située hors du domaine de la grille (la grille s'arrête à 72° S)."""
    from shapely.geometry import box, mapping, shape
    dom = box(G["lon0"], G["lat0"], G["lon0"] + G["ncols"] * G["res"], G["lat0"] + G["nrows"] * G["res"])
    reste = shape(geom).buffer(0).difference(dom)
    if reste.is_empty:
        return 0.0
    m = mapping(reste)
    if m["type"] == "GeometryCollection":
        return sum(aire_geom_km2(mapping(g)) for g in reste.geoms if g.geom_type in ("Polygon", "MultiPolygon"))
    return aire_geom_km2(m)


def aires_grille_km2(grille, G, n):
    """Aire de chaque valeur 0..n-1 de la grille : cellule = R² dλ (sin φ2 − sin φ1)."""
    res = math.radians(G["res"])
    phi = np.radians(G["lat0"] + np.arange(G["nrows"] + 1) * G["res"])
    aire_ligne = R_TERRE ** 2 * res * (np.sin(phi[1:]) - np.sin(phi[:-1]))
    tot = np.zeros(n)
    for r0 in range(0, G["nrows"], 400):
        bloc = np.asarray(grille[r0:r0 + 400]).astype(np.int64)
        lignes = np.arange(r0, r0 + bloc.shape[0])
        cnt = np.bincount((bloc + n * (lignes - r0)[:, None]).ravel(), minlength=n * bloc.shape[0]).reshape(-1, n)
        tot += (cnt * aire_ligne[lignes][:, None]).sum(0)
    return tot


def adjacence_grille(grille, G, n):
    """Contacts entre valeurs voisines (8-voisinage) et longueur de frontière commune (côtés partagés).
    Renvoie (y 8-voisinage n×n booléen, longueur km n×n)."""
    g = np.asarray(grille).astype(np.int16)
    res = math.radians(G["res"])
    long_meridien = R_TERRE * res                                                    # côté vertical d'une cellule
    lat_bord = np.radians(G["lat0"] + (np.arange(G["nrows"] - 1) + 1) * G["res"])    # entre la ligne r et r+1
    long_parallele = R_TERRE * res * np.cos(lat_bord)
    L = np.zeros((n, n))
    Y = np.zeros((n, n), dtype=bool)

    def cumule(a, b, poids=None):
        d = a != b
        if not d.any():
            return
        aa, bb = a[d].astype(np.int64), b[d].astype(np.int64)
        lo, hi = np.minimum(aa, bb), np.maximum(aa, bb)
        cle = lo * n + hi
        Y.reshape(-1)[np.unique(cle)] = True
        if poids is not None:
            w = np.broadcast_to(poids, a.shape)[d]
            L[:] += np.bincount(cle, weights=w, minlength=n * n).reshape(n, n)

    cumule(g[:, :-1], g[:, 1:], long_meridien)                                       # voisins est-ouest
    cumule(g[:-1, :], g[1:, :], long_parallele[:, None])                              # voisins nord-sud
    cumule(g[:-1, :-1], g[1:, 1:])                                                   # diagonales
    cumule(g[:-1, 1:], g[1:, :-1])
    Y = Y | Y.T
    L = L + L.T
    np.fill_diagonal(Y, False)
    np.fill_diagonal(L, 0.0)
    return Y, L


def longueur_lignes_km(g):
    """Longueur (km, grand cercle entre sommets) des parties linéaires d'une géométrie shapely."""
    if g.is_empty:
        return 0.0
    if g.geom_type in ("LineString", "LinearRing"):
        c = np.radians(np.asarray(g.coords))
        if len(c) < 2:
            return 0.0
        l1, p1, l2, p2 = c[:-1, 0], c[:-1, 1], c[1:, 0], c[1:, 1]
        a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin((l2 - l1) / 2) ** 2
        return float((2 * R_TERRE * np.arcsin(np.sqrt(np.clip(a, 0, 1)))).sum())
    return sum(longueur_lignes_km(x) for x in getattr(g, "geoms", []))


def rapport_escalier(niv, Y, L, chevauche, seuil_km=100.0, tol_deg=0.03):
    """frontiere_km (somme des côtés de cellules partagés : une longueur « en escalier ») rapportée à la longueur
    de la frontière commune des polygones VATSpy (partie du contour de l'un à moins de tol_deg du contour de
    l'autre), sur les paires adjacentes de plus de seuil_km dont aucun polygone ne chevauche ses voisins."""
    from shapely.geometry import shape
    geo, r = {}, []
    for a in range(niv.n):
        for b in range(a + 1, niv.n):
            ca, cb = niv.codes[a], niv.codes[b]
            if not Y[a, b] or chevauche[a] or chevauche[b] or ca not in niv.geom or cb not in niv.geom:
                continue
            for c in (ca, cb):
                if c not in geo:
                    geo[c] = shape(niv.geom[c]).buffer(0)
            ga, gb = geo[ca], geo[cb]
            lp = longueur_lignes_km(ga.boundary.intersection(gb.buffer(tol_deg)).intersection(gb.boundary.buffer(tol_deg)))
            if lp > seuil_km:
                r.append(L[a, b] / lp)
    if not r:
        return None
    q = np.percentile(r, [25, 50, 75])
    return {"mediane": float(q[1]), "q1": float(q[0]), "q3": float(q[2]), "n_paires": len(r), "seuil_km": seuil_km}


def valeur_grille(grille, G, lat, lon):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    r = np.floor((lat - G["lat0"]) / G["res"])
    c = np.floor((lon - G["lon0"]) / G["res"])
    ok = np.isfinite(r) & np.isfinite(c) & (r >= 0) & (r < G["nrows"]) & (c >= 0) & (c < G["ncols"])
    out = np.zeros(len(lat), dtype=np.int64)
    out[ok] = np.asarray(grille)[r[ok].astype(np.int64), c[ok].astype(np.int64)]
    return out


# ----------------------------------------------------------------------------------------------------------
# Un niveau de découpage (FIR ou secteur)
# ----------------------------------------------------------------------------------------------------------
class Niveau:
    """Liste des zones d'un niveau : codes (dans l'ordre du référentiel, puis zones présentes dans les
    données mais absentes du référentiel courant), index de grille, géométries."""

    def __init__(self, nom, liste_meta, grille, contours, codes_donnees):
        self.nom = nom
        self.grille = grille
        self.codes, self.noms, self.fir_parent, self.k_grille, self.au_ref = [], [], [], [], []
        for k, z in enumerate(liste_meta):
            if not z["id"]:
                continue
            self.codes.append(z["id"]); self.noms.append(z["nom"]); self.fir_parent.append(z.get("fir", z["id"]))
            self.k_grille.append(k); self.au_ref.append(True)
        self.absents_ref = []
        for c in sorted(set(codes_donnees) - set(self.codes)):
            self.codes.append(c); self.noms.append(c); self.fir_parent.append(c.split("-")[0]); self.k_grille.append(-1)
            self.au_ref.append(False); self.absents_ref.append(c)
        self.n = len(self.codes)
        self.pos = {c: i for i, c in enumerate(self.codes)}
        # index de grille → position (−1 = hors niveau)
        self.grille_vers_pos = np.full(len(liste_meta), -1, dtype=np.int64)
        for i, k in enumerate(self.k_grille):
            if k >= 0:
                self.grille_vers_pos[k] = i
        self.geom = {z["id"]: z["geom"] for z in contours}

    def zone_de(self, G, lat, lon):
        """Position de la zone contenant chaque point (−1 = hors zones du niveau)."""
        return self.grille_vers_pos[valeur_grille(self.grille, G, lat, lon)]


# ----------------------------------------------------------------------------------------------------------
# Calculs
# ----------------------------------------------------------------------------------------------------------
def matrice_D(vol_codes, zone_pos, n):
    """D[j, j'] = nombre de vols distincts passant par j et par j' (vol_codes, zone_pos : couples distincts).
    Chaque vol est réduit à l'ensemble de ses zones (masque de bits), puis D = Σ_ensembles w · b bᵀ."""
    if len(vol_codes) == 0:
        return np.zeros((n, n), dtype=np.int64), np.zeros(n, dtype=np.int64)
    assert n <= 62
    masque = pd.Series(np.left_shift(np.int64(1), zone_pos.astype(np.int64))).groupby(vol_codes).sum()
    ens = masque.value_counts()
    bits = ((ens.index.values[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int64)
    w = ens.values.astype(np.int64)
    D = (bits * w[:, None]).T @ bits
    diag = np.diag(D).copy()
    np.fill_diagonal(D, 0)
    return D, diag


def classe_extremite(ante, zone_aero, zone_pas, aero_connu, zone_point):
    """Origine (ou destination) de la séquence de passages d'un vol à un niveau donné :
    EXT : le vol était (ou va) hors des zones du niveau (trace observée avant/après, aéroport hors zones) ;
    SOL : décollage (atterrissage) depuis un aéroport situé dans la zone du premier (dernier) passage ;
    INC : début (fin) de trace dans la zone sans aéroport connu compatible (couverture ADS-B, trace tronquée)."""
    out = np.full(len(ante), "INC", dtype=object)
    sol = (zone_aero == zone_pas) & aero_connu
    ext = ante | (aero_connu & (zone_aero < 0)) | (~aero_connu & (zone_point < 0))
    out[sol] = "SOL"
    out[ext] = "EXT"
    return out


def sequences(p, vols, niv, G, aero_pos, t_ref_debut=None, t_ref_fin=None):
    """Transferts directs. p : passages (vid, pos, entree, sortie[, part_observee]) d'un niveau, km > 0 (vid = ligne du
    vol dans vols). Renvoie (T DataFrame étiqueté, indicateur « début de passage fusionné » par ligne triée de p, p
    trié, décomposition des transferts)."""
    p = p.sort_values(["vid", "entree", "sortie"], kind="mergesort").reset_index(drop=True)
    v = p.vid.values
    meme = np.r_[False, v[1:] == v[:-1]]
    gap = np.r_[np.inf, p.entree.values[1:] - p.sortie.values[:-1]]
    contigu = meme & (gap <= SEUIL_CONTIGU_S)
    pos = p.pos.values
    prec = np.r_[-1, pos[:-1]]
    continuation = contigu & (prec == pos)          # même zone, sans interruption : pas de passage de main
    labels = list(niv.codes) + ["EXT", "SOL", "INC"]
    iEXT, iSOL, iINC = niv.n, niv.n + 1, niv.n + 2
    T = np.zeros((len(labels), len(labels)), dtype=np.int64)
    # transferts directs zone → zone
    m = contigu & ~continuation
    np.add.at(T, (prec[m], pos[m]), 1)
    # sorties puis rentrées : zone → EXT, EXT → zone
    m2 = meme & ~contigu
    np.add.at(T, (prec[m2], np.full(m2.sum(), iEXT)), 1)
    np.add.at(T, (np.full(m2.sum(), iEXT), pos[m2]), 1)
    # extrémités
    premier = ~meme
    dernier = np.r_[~meme[1:], True]
    for quoi, idx in (("debut", premier), ("fin", dernier)):
        ids = v[idx]
        info = vols.iloc[ids]
        if quoi == "debut":
            t_pas = p.entree.values[idx]
            t_ref = info.debut.values if t_ref_debut is None else np.minimum(info.debut.values, t_ref_debut.reindex(ids).fillna(np.inf).values)
            ante = (t_pas - t_ref) > SEUIL_CONTIGU_S
            aero = info.dep_aeroport.values
            lat, lon = info.lat_debut.values, info.lon_debut.values
        else:
            t_pas = p.sortie.values[idx]
            t_ref = info.fin.values if t_ref_fin is None else np.maximum(info.fin.values, t_ref_fin.reindex(ids).fillna(-np.inf).values)
            ante = (t_ref - t_pas) > SEUIL_CONTIGU_S
            aero = info.arr_aeroport.values
            lat, lon = info.lat_fin.values, info.lon_fin.values
        connu = pd.notna(aero) & pd.Series(aero).isin(aero_pos.index).values
        zaero = np.full(len(ids), -1, dtype=np.int64)
        zaero[connu] = aero_pos.reindex(aero[connu]).values
        zpoint = niv.zone_de(G, lat, lon)
        cl = classe_extremite(ante, zaero, pos[idx], connu, zpoint)
        code = np.where(cl == "EXT", iEXT, np.where(cl == "SOL", iSOL, iINC))
        if quoi == "debut":
            np.add.at(T, (code, pos[idx]), 1)
        else:
            np.add.at(T, (pos[idx], code), 1)
    # Décomposition du nombre de transferts zone → zone :
    #   Σ_vols (n_passages − 1) = transferts zone→zone + sorties/rentrées (j→EXT→j')
    #   Σ_vols (n_passages − 1) = Σ_vols (n_zones distinctes − 1) + retraversées (n_passages − n_zones distinctes)
    # où n_passages = nombre de passages après fusion des passages contigus dans la même zone.
    n_pas_moins_1 = int((meme & ~continuation).sum())
    n_trous = int(m2.sum())
    n_dist = pd.Series(pos).groupby(v).nunique()
    somme_dist = int((n_dist - 1).sum())
    rs = np.where(~continuation)[0]
    zr, vr, tr = pos[rs], v[rs], contigu[rs]
    ar = (vr[2:] == vr[:-2]) & (zr[2:] == zr[:-2]) & tr[2:] & tr[1:-1]
    a_, b_ = zr[:-2][ar], zr[1:-1][ar]
    cles = pd.Series(np.minimum(a_, b_) * niv.n + np.maximum(a_, b_)).value_counts()
    vols_trou = int(pd.Series(m2).groupby(v).any().sum())
    decomp = {
        "somme_n_zones_distinctes_moins_1": somme_dist,
        "somme_n_passages_moins_1": n_pas_moins_1,
        "retraversees": n_pas_moins_1 - somme_dist,
        "sorties_rentrees": n_trous, "vols_avec_sortie_rentree": vols_trou,
        "transferts_zone_zone": n_pas_moins_1 - n_trous,
        "allers_retours_directs": int(ar.sum()),
        "allers_retours_principaux": [[niv.codes[int(c) // niv.n], niv.codes[int(c) % niv.n], int(k)]
                                      for c, k in cles.head(5).items()],
    }
    if "part_observee" in p.columns:
        # Ce que valent les transferts zone → zone : un transfert relie le passage qui précède la frontière à celui qui
        # la suit ; la trajectoire y est observée (positions captées) ou estimée (trou comblé, arc complété ou de
        # recollage). « estimé » : part_observee nulle ; « observé » : au-dessus de SEUIL_TRAVERSEE_OBSERVEE.
        po = p.part_observee.fillna(0.0).values
        avant, apres = np.r_[0.0, po[:-1]][m], po[m]
        decomp["transferts_selon_observation"] = {
            "seuil_observee": SEUIL_TRAVERSEE_OBSERVEE,
            "deux_traversees_estimees": int(((avant <= 0) & (apres <= 0)).sum()),
            "une_traversee_estimee_au_moins": int(((avant <= 0) | (apres <= 0)).sum()),
            "deux_traversees_observees": int(((avant > SEUIL_TRAVERSEE_OBSERVEE) & (apres > SEUIL_TRAVERSEE_OBSERVEE)).sum()),
        }
    return pd.DataFrame(T, index=labels, columns=labels), continuation, p, decomp


def masque_trous(jours, trous):
    """Échantillons (journée × instant toutes les PAS_CHARGE_S s) hors des trous de la source
    (final/journees_partielles.json) : les moyennes horaires ne comptent pas une heure où rien n'était capté."""
    par_jour = 86400 // PAS_CHARGE_S
    m = np.ones((len(jours), par_jour), dtype=bool)
    t = PAS_CHARGE_S // 2 + PAS_CHARGE_S * np.arange(par_jour)
    for k, j in enumerate(jours):
        for d, f in (trous.get(j) or {}).get("trous", []):
            m[k, (t >= d) & (t < f)] = False
    return m


def charge_horaire(p, n, jours, valide=None):
    """Nombre de vols simultanément présents dans chaque zone, échantillonné toutes les PAS_CHARGE_S s sur les
    journées couvertes, hors trous de la source (valide) ; renvoie (moyenne n×24, max n×24, moyenne globale n, max
    global n, instant du max n)."""
    t0 = np.array([int(datetime.strptime(j, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()) for j in jours])
    par_jour = 86400 // PAS_CHARGE_S
    S = (t0[:, None] + PAS_CHARGE_S // 2 + PAS_CHARGE_S * np.arange(par_jour)[None, :]).ravel()
    i0 = np.searchsorted(S, p.entree.values, "left")
    i1 = np.searchsorted(S, p.sortie.values, "left")
    ok = i1 > i0
    nS = len(S)
    diff = np.zeros(n * (nS + 1), dtype=np.int64)
    z = p.pos.values[ok]
    np.add.at(diff, z * (nS + 1) + i0[ok], 1)
    np.add.at(diff, z * (nS + 1) + i1[ok], -1)
    occ = np.cumsum(diff.reshape(n, nS + 1), axis=1)[:, :nS]
    if valide is None:
        valide = np.ones((len(jours), par_jour), dtype=bool)
    w = valide.reshape(1, len(jours), 24, par_jour // 24)
    cube = occ.reshape(n, len(jours), 24, par_jour // 24)
    moy_h = (cube * w).sum(axis=(1, 3)) / np.maximum(w.sum(axis=(1, 3)), 1)
    max_h = cube.max(axis=(1, 3))
    imax = occ.argmax(axis=1)
    wv = valide.ravel()
    return moy_h, max_h, (occ * wv).sum(axis=1) / max(wv.sum(), 1), occ.max(axis=1), S[imax]


def entrees_horaires(p_debuts, n, jours, valide=None):
    """Nombre moyen d'entrées (débuts de passage, fusions exclues) par heure du jour et par zone, hors trous de la
    source (valide) : une entrée tombée dans un trou n'est pas comptée, et le nombre de journées de chaque heure ne
    compte que la part de l'heure hors trous."""
    t0 = np.array([int(datetime.strptime(j, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()) // 86400 for j in jours])
    e = p_debuts.entree.values.astype(np.int64)
    k = np.searchsorted(t0, e // 86400)
    ok = (k < len(t0)) & (t0[np.minimum(k, len(t0) - 1)] == e // 86400)
    if valide is not None:                      # entrées tombées dans un trou de la source : exclues comme au dénominateur
        ok[ok] &= valide[k[ok], (e[ok] % 86400) // PAS_CHARGE_S]
    h = (e[ok] % 86400) // 3600
    z = p_debuts.pos.values[ok]
    cnt = np.bincount(z * 24 + h, minlength=n * 24).reshape(n, 24)
    if valide is None:
        return cnt / max(len(jours), 1)
    jours_h = valide.reshape(len(jours), 24, -1).mean(axis=2).sum(axis=0)   # journées « pleines » par heure
    return cnt / np.maximum(jours_h, 1e-9)[None, :]


def ecrire_matrice(M, codes, chemin, entier=True):
    df = pd.DataFrame(M, index=codes, columns=codes)
    df.index.name = "code"
    df.to_csv(chemin, float_format=None if entier else "%.3f")
    return df


# ----------------------------------------------------------------------------------------------------------
def journees_calculees(PF, vols):
    """Journées dont les passages FIR portent une longueur de croisière (version 7). Renvoie (booléen par ligne
    de vols, description de la couverture par journée)."""
    jc = pd.Categorical(vols.jour)
    q = PF if (PF.km.values > 0).all() else PF[PF.km > 0]
    code_j = jc.codes[q.vid.values]
    ok = code_j >= 0
    n_tot = np.bincount(code_j[ok], minlength=len(jc.categories))
    n_nn = np.bincount(code_j[ok], weights=q.km_croisiere.notna().values[ok].astype(float), minlength=len(jc.categories))
    part = np.where(n_tot > 0, n_nn / np.maximum(n_tot, 1), 0.0)
    calcule_j = part >= SEUIL_JOUR_CALCULE
    jours_m = [str(j) for j, m in zip(jc.categories, calcule_j) if m]
    info = {"seuil_part_non_vide": SEUIL_JOUR_CALCULE, "n_jours_calcules": len(jours_m), "jours_calcules": jours_m,
            "part_non_vide_min_jours_calcules": float(part[calcule_j].min()) if calcule_j.any() else None,
            "part_non_vide_max_jours_ecartes": float(part[~calcule_j & (n_tot > 0)].max()) if (~calcule_j & (n_tot > 0)).any() else None}
    par_vol = np.zeros(len(vols), dtype=bool)
    par_vol[jc.codes >= 0] = calcule_j[jc.codes[jc.codes >= 0]]
    return par_vol, info


def tables_par_mois(dij, p4, vols, niv, G, aero_pos, mois):
    """D, T, C_j et couverture MOIS PAR MOIS d'un niveau. dij : une ligne par (vol, zone) ; p4 : passages (vid, pos,
    entree, sortie) ; mois = (code du mois par ligne de vols, liste des mois, booléen « journée sans trou de la
    source » par ligne de vols). Le mois d'un vol est celui de sa date de DÉBUT (UTC), comme la règle d'appartenance
    au jeu : chaque vol est dans un seul mois, donc Σ_mois D = D, Σ_mois T = T et Σ_mois C_j = C_j exactement
    (vérifié par l'appelant : controles.par_mois_sommes_egales_aux_totaux)."""
    code_mois, liste, sans_trou = mois
    n, M = niv.n, len(liste)
    vid, pos = dij.vid.values.astype(np.int64), dij.pos.values.astype(np.int64)
    cm = code_mois[vid]
    D = np.zeros((M, n, n), dtype=np.int64)
    n_vols = np.zeros((M, n), dtype=np.int64)
    for k in range(M):
        s = cm == k
        D[k], n_vols[k] = matrice_D(vid[s], pos[s], n)

    def somme(poids):
        return np.bincount(cm * n + pos, weights=poids, minlength=M * n).reshape(M, n)

    # T du mois : mêmes séquences, restreintes aux vols du mois (un vol entier est dans un seul mois)
    T = np.zeros((M, n + 3, n + 3), dtype=np.int64)
    cm_p = code_mois[p4.vid.values]
    for k in range(M):
        sous = p4[cm_p == k]
        if len(sous):
            T[k] = sequences(sous, vols, niv, G, aero_pos)[0].values
    uniq = np.unique(vid)
    return {"mois": list(liste), "D": D, "T": T, "n_vols": n_vols,
            "n_vols_sans_trou": np.rint(somme(sans_trou[vid].astype(float))).astype(np.int64),
            "km": somme(dij.km.values), "km_croisiere": somme(dij.km_croisiere.values),
            "km_observe": somme(dij.km_observe.values),
            "N_FLT": np.bincount(code_mois[uniq], minlength=M),
            "N_FLT_sans_trou": np.bincount(code_mois[uniq[sans_trou[uniq]]], minlength=M)}


def resume_par_mois(pm, Y, niv, n_vols_zone, jours, trous, archive):
    """Une ligne par mois (journées, vols par jour, part observée, NC (11), ρ_max, poids « journées égales ») et la
    mesure de la croissance du réseau de récepteurs : premier contre dernier trimestre de la période du jeu.
    vols_par_jour : sur les journées sans trou de la source (même définition que periode.saison).
    archive : tailles des archives adsb.lol de la période (archive_par_mois())."""
    n = niv.n
    arch = archive.get("par_mois") or {}
    compte = lambda js: pd.Series([j[:7] for j in js], dtype=object).value_counts()
    cal = compte(jeu.jours_periode())            # journées calendaires de chaque mois DANS la période du jeu
    couv = compte(jours)
    sans = compte([j for j in jours if j not in trous])
    min_mois = {}
    for j, x in trous.items():
        min_mois[j[:7]] = min_mois.get(j[:7], 0.0) + float((x or {}).get("minutes", 0))
    Yb = Y.astype(bool)
    lignes = []
    for k, m in enumerate(pm["mois"]):
        nj, nst = int(couv.get(m, 0)), int(sans.get(m, 0))
        n_eff = nj - min_mois.get(m, 0.0) / 1440.0
        Dm, Tm = pm["D"][k], pm["T"][k]
        nc, km = int(Dm.sum()), float(pm["km"][k].sum())
        lignes.append({
            "mois": m, "n_jours_calendaires": int(cal.get(m, 0)), "n_jours": nj, "n_jours_sans_trou": nst,
            "n_jours_effectifs": round(n_eff, 4), "mince": bool(nj < SEUIL_JOURS_MOIS),
            "N_FLT": int(pm["N_FLT"][k]),
            "vols_par_jour": round(float(pm["N_FLT_sans_trou"][k]) / nst, 1) if nst else None,
            "km_total": round(km, 1), "km_croisiere": round(float(pm["km_croisiere"][k].sum()), 1),
            "part_observee_km": round(float(pm["km_observe"][k].sum()) / km, 4) if km > 0 else None,
            "NC_formule_11": nc, "NC_par_jour": round(nc / n_eff, 1) if n_eff > 0 else None,
            "rho_max": round(float(Dm[Yb].sum()) / nc, 6) if nc else None,
            "transferts_FIR_FIR": int(Tm[:n, :n].sum() - np.trace(Tm[:n, :n])),
            "archive_gio_par_jour": round(arch[m], 2) if m in arch else None})
    # Poids « journées égales » : (part du mois dans les journées effectives) × N_FLT / N_FLT du mois. Σ_mois poids ×
    # D_mois est le D qu'on aurait si chaque journée couverte pesait autant, quel que soit le nombre de vols captés
    # ce mois-là, à nombre total de vols inchangé (Σ_mois poids × N_FLT du mois = N_FLT).
    utiles = [l["N_FLT"] > 0 and l["n_jours_effectifs"] > 0 for l in lignes]
    s_eff = sum(l["n_jours_effectifs"] for l, u in zip(lignes, utiles) if u)
    n_tot = sum(l["N_FLT"] for l, u in zip(lignes, utiles) if u)
    for l, u in zip(lignes, utiles):
        l["poids_jours_egaux"] = round(l["n_jours_effectifs"] / s_eff * n_tot / l["N_FLT"], 6) if u else 0.0

    # Croissance du réseau : premier et dernier trimestre de la période du jeu (pour une année civile, janvier-mars
    # et octobre-décembre : deux trimestres d'hiver, de saison voisine — l'écart tient surtout à la couverture).
    mois_per = sorted(cal.index)
    pos_mois = {m: k for k, m in enumerate(pm["mois"])}
    principales = [int(j) for j in np.argsort(-np.asarray(n_vols_zone), kind="stable")[:N_FIR_RESEAU] if n_vols_zone[j] > 0]

    def trimestre(ms):
        idx = [pos_mois[m] for m in ms if m in pos_mois]
        nst = int(sum(sans.get(m, 0) for m in ms))
        km = float(sum(pm["km"][k].sum() for k in idx))
        return {"mois": list(ms), "n_jours": int(sum(couv.get(m, 0) for m in ms)), "n_jours_sans_trou": nst,
                "vols_par_jour": round(float(sum(pm["N_FLT_sans_trou"][k] for k in idx)) / nst, 1) if nst else None,
                "part_observee_km": round(float(sum(pm["km_observe"][k].sum() for k in idx)) / km, 4) if km > 0 else None}, idx, nst

    reseau = {"seuil_jours_sans_trou": SEUIL_JOURS_TRIMESTRE, "mesurable": False, "rapport_vols_par_jour": None, "fir": []}
    if len(mois_per) >= 6:
        (t1, i1, n1), (t4, i4, n4) = trimestre(mois_per[:3]), trimestre(mois_per[-3:])
        reseau.update({"premier_trimestre": t1, "dernier_trimestre": t4})
        if n1 >= SEUIL_JOURS_TRIMESTRE and n4 >= SEUIL_JOURS_TRIMESTRE and t1["vols_par_jour"]:
            reseau["mesurable"] = True
            reseau["rapport_vols_par_jour"] = round(t4["vols_par_jour"] / t1["vols_par_jour"], 4)
            for j in principales:
                a = float(sum(pm["n_vols_sans_trou"][k][j] for k in i1)) / n1
                b = float(sum(pm["n_vols_sans_trou"][k][j] for k in i4)) / n4
                ka, kb = sum(pm["km"][k][j] for k in i1), sum(pm["km"][k][j] for k in i4)
                reseau["fir"].append({
                    "code": niv.codes[j], "nom": niv.noms[j], "vols_par_jour_premier": round(a, 1),
                    "vols_par_jour_dernier": round(b, 1), "rapport": round(b / a, 4) if a > 0 else None,
                    "part_observee_premier": round(float(sum(pm["km_observe"][k][j] for k in i1) / ka), 4) if ka > 0 else None,
                    "part_observee_dernier": round(float(sum(pm["km_observe"][k][j] for k in i4) / kb), 4) if kb > 0 else None})
    # mois extrêmes (mois « minces » exclus) et taille connue de l'archive
    pleins = [l for l in lignes if not l["mince"] and l["vols_par_jour"]]
    if len(pleins) >= 2:
        lo, hi = min(pleins, key=lambda l: l["vols_par_jour"]), max(pleins, key=lambda l: l["vols_par_jour"])
        reseau["vols_par_jour_mois_min"] = {"mois": lo["mois"], "valeur": lo["vols_par_jour"]}
        reseau["vols_par_jour_mois_max"] = {"mois": hi["mois"], "valeur": hi["vols_par_jour"]}
        reseau["rapport_mois_max_min"] = round(hi["vols_par_jour"] / lo["vols_par_jour"], 4)
    # Taille des archives adsb.lol (réseau de récepteurs) : médiane de chaque mois de la période, premier et dernier
    # trimestre. Croissance « connue » : dernier trimestre / premier ≥ SEUIL_CROISSANCE_ARCHIVE.
    tri = archive.get("trimestres")
    reseau["archive_gio_par_jour"] = {m: arch[m] for m in mois_per if m in arch}
    reseau["archive_trimestres"] = tri
    reseau["archive_source"] = ("ref/RELEASES_<an>.md (flux.releases, flux.choisir) : médiane, par mois de la période du "
                                f"jeu, de la taille de l'archive quotidienne retenue ({archive.get('n_jours', 0)} journées publiées)")
    reseau["seuil_croissance_archive"] = SEUIL_CROISSANCE_ARCHIVE
    reseau["croissance_connue"] = bool(tri and tri["rapport"] >= SEUIL_CROISSANCE_ARCHIVE)
    reseau["poids_jours_egaux"] = ("(journées effectives du mois / journées effectives de la période) × N_FLT / N_FLT "
                                   "du mois ; Σ_mois poids × D_mois = D à journées de poids égal (D_jours_egaux)")
    return lignes, reseau


def ecrire_par_mois(sortie, niv, r, lignes_mois):
    """par_mois.csv, fir_par_mois.csv, D_fir_par_mois.csv et T_fir_par_mois.csv (niveau FIR)."""
    pm = r["par_mois"]
    mois = pm["mois"]
    n, M = niv.n, len(mois)
    pd.DataFrame(lignes_mois).to_csv(sortie / "par_mois.csv", index=False)
    w = np.array([l["poids_jours_egaux"] for l in lignes_mois], dtype=float)
    nst = np.array([l["n_jours_sans_trou"] for l in lignes_mois], dtype=float)
    # une ligne par (mois, FIR) : C_j du mois = km_croisiere
    fm = pd.DataFrame({
        "mois": np.repeat(mois, n), "j": np.tile(np.arange(1, n + 1), M), "code": np.tile(niv.codes, M),
        "nom": np.tile(niv.noms, M), "n_vols": pm["n_vols"].ravel(),
        "vols_par_jour": np.round(np.where(nst[:, None] > 0, pm["n_vols_sans_trou"] / np.maximum(nst[:, None], 1), np.nan), 2).ravel(),
        "km_total": np.round(pm["km"], 1).ravel(), "km_croisiere": np.round(pm["km_croisiere"], 1).ravel(),
        "part_observee_km": np.round(np.where(pm["km"] > 0, pm["km_observe"] / np.where(pm["km"] > 0, pm["km"], 1), np.nan), 4).ravel()})
    fm.to_csv(sortie / "fir_par_mois.csv", index=False)
    # D : une ligne par paire non ordonnée de D > 0 sur la période, une colonne par mois
    D, Y = r["D"], r["Y"]
    Deq = np.tensordot(w, pm["D"], axes=1)
    lig = []
    for a in range(n):
        for b in range(a + 1, n):
            if D[a, b] > 0:
                d = {"j_1": a + 1, "code_1": niv.codes[a], "j_2": b + 1, "code_2": niv.codes[b], "y": int(Y[a, b]),
                     "D": int(D[a, b]), "D_jours_egaux": round(float(Deq[a, b]), 1)}
                d.update({f"D_{m}": int(pm["D"][k][a, b]) for k, m in enumerate(mois)})
                lig.append(d)
    pd.DataFrame(lig).to_csv(sortie / "D_fir_par_mois.csv", index=False)
    # T : une ligne par couple ordonné (de, vers) de T > 0 sur la période, EXT / SOL / INC compris
    T = r["T"].values
    lab = list(r["T"].index)
    Teq = np.tensordot(w, pm["T"], axes=1)
    lig = []
    for a in range(len(lab)):
        for b in range(len(lab)):
            if T[a, b] > 0:
                d = {"de": lab[a], "vers": lab[b], "T": int(T[a, b]), "T_jours_egaux": round(float(Teq[a, b]), 1)}
                d.update({f"T_{m}": int(pm["T"][k][a, b]) for k, m in enumerate(mois)})
                lig.append(d)
    pd.DataFrame(lig).to_csv(sortie / "T_fir_par_mois.csv", index=False)


def traite_niveau(nom, niv, p, vols, G, aeroports, jours, sortie, t_ref=None, jour_calcule=None, info_jours=None,
                  valide=None, mois=None):
    """Toutes les tables d'un niveau. p : passages (vid, pos, entree, sortie, km, km_croisiere, part_observee) du
    niveau, de longueur > 0, triés par vol puis par heure (lire_passages ; pos = position de la zone dans niv).
    jour_calcule : booléen par ligne de vols (journée du vol en version 7).
    mois : voir tables_par_mois (niveau FIR seulement ; None = pas de tables par mois)."""
    p = p.copy()            # copie paresseuse (pandas ≥ 3) : les colonnes ajoutées ici ne touchent pas l'appelant
    p["heures"] = (p.sortie - p.entree) / 3600.0
    non_vide = p.km_croisiere.notna()
    jm = np.zeros(len(p), dtype=bool) if jour_calcule is None else jour_calcule[p.vid.values]
    cr_calculee = non_vide & jm
    n_ignores = int((non_vide & ~jm).sum())
    # croisière : calculée par la chaîne si disponible ; sinon extrapolée par le rapport croisière/total de la zone
    # sur les jours où elle est calculée ; sinon (aucune journée en version 7) repli explicite sur la longueur totale.
    # « calculee » (et non « mesuree ») : la chaîne estime l'altitude hors des positions captées (voir CROISIÈRE).
    # (sous-tables d'une ou trois colonnes, groupements sur des séries : jamais de copie de tout p)
    som = p.loc[cr_calculee, ["pos", "km", "km_croisiere"]].groupby("pos").sum()
    rap = (som.km_croisiere / som.km).reindex(range(niv.n))
    if cr_calculee.any():
        methode = "calculee" if cr_calculee.all() else "calculee_et_extrapolee_par_zone"
        rap_glob = p.loc[cr_calculee, "km_croisiere"].sum() / max(p.loc[cr_calculee, "km"].sum(), 1e-9)
        rap = rap.fillna(rap_glob)
    else:
        methode = "repli_longueur_totale"
        rap = rap.fillna(1.0)
    p["km_cr"] = np.where(cr_calculee, p.km_croisiere, p.km * rap.values[p.pos.values])
    p["h_cr"] = np.where(p.km > 0, p.heures * p.km_cr / p.km, 0.0)
    p["km_obs"] = p.km * p.part_observee.fillna(0.0)
    vols_niv = np.unique(p.vid.values)
    # Part de la croisière qui repose sur des positions captées. La chaîne ne dit pas où se trouve la partie
    # observée d'une traversée par rapport à sa partie en croisière : valeur centrale = part observée appliquée
    # uniformément à la croisière ; bornes = recouvrement minimal obligé max(0, observé + croisière − km) (une
    # traversée entièrement observée compte toute sa croisière) et maximal min(observé, croisière).
    tot_cr = max(p.km_cr.sum(), 1e-9)
    couverture = {"methode": methode,
                  "part_observee_croisiere": float((p.km_cr * p.part_observee.fillna(0.0)).sum() / tot_cr),
                  "part_observee_croisiere_bornes": [float(np.maximum(0.0, p.km_obs + p.km_cr - p.km).sum() / tot_cr),
                                                     float(np.minimum(p.km_obs, p.km_cr).sum() / tot_cr)],
                  "part_passages_calcules": float(cr_calculee.mean()) if len(p) else 0.0,
                  "part_km_calcules": float(p.loc[cr_calculee, "km"].sum() / max(p.km.sum(), 1e-9)),
                  "part_vols_journee_calculee": (float(jour_calcule[vols_niv].mean())
                                                if jour_calcule is not None and len(vols_niv) else 0.0),
                  "rapport_croisiere_total_calcule": (float(p.loc[cr_calculee, "km_croisiere"].sum() / max(p.loc[cr_calculee, "km"].sum(), 1e-9))
                                                     if cr_calculee.any() else None),
                  "passages_non_vides_ignores": n_ignores,
                  "journees": info_jours or {}}
    if cr_calculee.any() and np.isfinite(vols.km_afrique_croisiere.values[np.unique(p.vid.values[cr_calculee.values])]).any():
        # contrôle : Σ_j d_ij croisière (de la chaîne) contre km_afrique_croisiere du vol, sur les vols dont toutes
        # les traversées portent une croisière calculée
        tout_mes = pd.Series(cr_calculee.values).groupby(p.vid.values).all()
        ids = tout_mes.index[tout_mes.values]
        kac = vols.km_afrique_croisiere.values[ids]
        bon = np.isfinite(kac)
        dans = p.vid.isin(ids[bon]).values
        s_cr = p.km_croisiere[dans].sum()
        s_km = p.km[dans].sum()
        couverture["controle_km_afrique_croisiere"] = {
            "n_vols": int(bon.sum()), "n_vols_sans_km_afrique_croisiere": int((~bon).sum()),
            "somme_d_ij_croisiere_sur_km_afrique_croisiere": float(s_cr / max(np.nansum(kac[bon]), 1e-9)),
            "somme_d_ij_km_sur_km_afrique": float(s_km / max(np.nansum(vols.km_afrique.values[ids[bon]]), 1e-9))}

    # d_ij : une ligne par (vol, zone)
    dij = (p.groupby(["vid", "pos"], sort=False)
           .agg(km=("km", "sum"), km_croisiere=("km_cr", "sum"),
                heures=("heures", "sum"), heures_croisiere=("h_cr", "sum"), km_observe=("km_obs", "sum"),
                entree=("entree", "min"), sortie=("sortie", "max"), n_passages=("km", "size"))
           .reset_index())
    extrapolee = methode == "calculee_et_extrapolee_par_zone"
    if extrapolee:   # colonne présente seulement quand une partie de la croisière est extrapolée par fab.py
        dij["croisiere_extrapolee"] = (~cr_calculee).groupby([p.vid, p.pos], sort=False).any().values
    dij["code"] = np.array(niv.codes, dtype=object)[dij.pos.values]
    dij["j"] = dij.pos + 1
    dij["part_observee"] = np.where(dij.km > 0, dij.km_observe / dij.km, np.nan)

    # D (vols distincts dans les deux zones) et D croisière (longueur de croisière > 0 dans les deux)
    vcodes = dij.vid.values.astype(np.int64)
    D, n_vols_zone = matrice_D(vcodes, dij.pos.values, niv.n)
    cr = dij.km_croisiere.values > 0
    Dc, n_vols_cr = matrice_D(vcodes[cr], dij.pos.values[cr], niv.n)

    # T : transferts directs
    aero_pos = aeroports.set_index("code")[f"pos_{nom}"]
    T, continuation, p_tri, decomp = sequences(p[["vid", "pos", "entree", "sortie", "part_observee"]], vols, niv, G,
                                               aero_pos, *(t_ref if t_ref else (None, None)))
    par_mois = tables_par_mois(dij, p[["vid", "pos", "entree", "sortie"]], vols, niv, G, aero_pos, mois) if mois else None

    # adjacence et aires
    journal(f"[{nom}] adjacence et aires")
    ng = int(np.asarray(niv.grille).max()) + 1
    Yg, Lg = adjacence_grille(niv.grille, G, ng)
    ag = aires_grille_km2(niv.grille, G, ng)
    kg = np.array(niv.k_grille)
    Y = np.zeros((niv.n, niv.n), dtype=np.int64)
    Lk = np.zeros((niv.n, niv.n))
    ok = kg >= 0
    Y[np.ix_(ok, ok)] = Yg[np.ix_(kg[ok], kg[ok])]
    Lk[np.ix_(ok, ok)] = Lg[np.ix_(kg[ok], kg[ok])]
    ext_long = np.zeros(niv.n)
    ext_long[ok] = Lg[kg[ok], 0]
    aire_grille = np.full(niv.n, np.nan)
    aire_grille[ok] = ag[kg[ok]]
    aire_poly = np.array([aire_geom_km2(niv.geom[c]) if c in niv.geom else np.nan for c in niv.codes])
    aire_hors = np.array([aire_hors_grille_km2(niv.geom[c], G) if c in niv.geom else 0.0 for c in niv.codes])
    tronquee = aire_hors > 1.0
    # A_j : partition de la grille (chaque cellule dans une seule zone : les polygones VATSpy se chevauchent,
    # p. ex. Khartoum recouvre Juba) + la partie du polygone hors du domaine de la grille (FAJO au sud de 72° S).
    A = np.where(np.isfinite(aire_grille), aire_grille + aire_hors, aire_poly)
    chevauche = np.isfinite(aire_grille) & (aire_grille > 0) & (aire_poly > 1.02 * (aire_grille + aire_hors))
    escalier = rapport_escalier(niv, Y, Lk, chevauche) if nom == "fir" else None

    # charge horaire
    journal(f"[{nom}] charge horaire")
    moy_h, max_h, moy_g, max_g, t_max = charge_horaire(p_tri, niv.n, jours, valide)
    ent_h = entrees_horaires(p_tri[~continuation], niv.n, jours, valide)
    del p_tri, continuation

    # vols internes
    sets = dij.groupby("vid").pos.agg(["nunique", "first"])
    nfli_seq = np.bincount(sets.loc[sets["nunique"] == 1, "first"].values, minlength=niv.n)
    v2 = vols[["vol_id", "dep_aeroport", "arr_aeroport", "debut", "fin", "km_afrique"]].copy()
    v2["zd"] = v2.dep_aeroport.map(aero_pos)
    v2["za"] = v2.arr_aeroport.map(aero_pos)
    meme_zone = v2[(v2.zd == v2.za) & v2.zd.notna() & (v2.zd >= 0)]
    nfli_aero = np.bincount(meme_zone.zd.astype(np.int64).values, minlength=niv.n)
    # boucles : départ et arrivée sur le MÊME aéroport (comptées dans NFLI_aeroports)
    tout_boucle = v2.dep_aeroport.notna() & (v2.dep_aeroport == v2.arr_aeroport)
    bcl = meme_zone[meme_zone.dep_aeroport == meme_zone.arr_aeroport].assign(
        duree_min=lambda x: (x.fin - x.debut) / 60.0)
    nfli_boucles = np.bincount(bcl.zd.astype(np.int64).values, minlength=niv.n)
    top_b = (bcl.groupby(["zd", "dep_aeroport"]).agg(n=("vol_id", "size"), duree_med=("duree_min", "median"),
                                                     km_med=("km_afrique", "median"))
             .reset_index().sort_values("n", ascending=False).head(5))
    boucles = {"n_vols_fichier": int(tout_boucle.sum()), "n_dans_zones": int(len(bcl)),
               "n_moins_5_min": int((bcl.duree_min < BOUCLE_COURTE_S / 60).sum()),
               "principales": [{"code": niv.codes[int(r.zd)], "aeroport": r.dep_aeroport, "n": int(r.n),
                                "duree_mediane_min": round(float(r.duree_med), 2), "km_median": round(float(r.km_med), 1)}
                               for r in top_b.itertuples()]}

    # aéroports de chaque zone et leurs mouvements
    mouv = aeroports[aeroports[f"pos_{nom}"] >= 0].copy()
    mouv = mouv[mouv.mouvements > 0].sort_values("mouvements", ascending=False)
    liste_aero = {i: [] for i in range(niv.n)}
    for r in mouv.itertuples():
        liste_aero[getattr(r, f"pos_{nom}")].append(f"{r.code} ({int(r.mouvements)})")

    agg = p.groupby("pos").agg(km=("km", "sum"), km_cr=("km_cr", "sum"), heures=("heures", "sum"), h_cr=("h_cr", "sum"),
                               km_obs=("km_obs", "sum"), n_pas=("km", "size")).reindex(range(niv.n)).fillna(0)
    cr_par_zone = pd.Series(cr_calculee.values).groupby(p.pos.values).mean().reindex(range(niv.n))
    po_km = np.where(agg.km > 0, agg.km_obs / agg.km.where(agg.km > 0, 1), np.nan)
    fiche = pd.DataFrame({
        "j": np.arange(1, niv.n + 1), "code": niv.codes, "nom": niv.noms,
    })
    if nom == "secteur":
        fiche["fir"] = niv.fir_parent
    fiche = fiche.assign(
        au_referentiel=niv.au_ref,
        A_km2=np.round(A, 0), A_km2_grille=np.round(aire_grille, 0), A_km2_hors_grille=np.round(aire_hors, 0),
        A_km2_polygone=np.round(aire_poly, 0), polygone_chevauche=chevauche,
        n_vols=n_vols_zone, n_passages=agg.n_pas.astype(int).values,
        NFLI_sequence=nfli_seq, NFLI_aeroports=nfli_aero, NFLI_aeroports_boucles=nfli_boucles,
        km_total=np.round(agg.km.values, 1), km_croisiere=np.round(agg.km_cr.values, 1),
        part_passages_croisiere_calculee=np.round(cr_par_zone.values, 4),
        heures_total=np.round(agg.heures.values, 2), heures_croisiere=np.round(agg.h_cr.values, 2),
        part_observee_km=np.round(po_km, 4),
        # km sur positions estimées (trous comblés par grand cercle, arcs complétés ou de recollage) = complément
        part_estimee_km=np.round(np.clip(1.0 - po_km, 0.0, 1.0), 4),
        km_moyen_par_vol=np.round(np.where(n_vols_zone > 0, agg.km.values / np.maximum(n_vols_zone, 1), np.nan), 1),
        n_voisins=Y.sum(1), frontiere_hors_km=np.round(ext_long, 1),
        vols_simultanes_moy=np.round(moy_g, 3), vols_simultanes_max=max_g,
        instant_max_utc=[datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M") for t in t_max],
        heure_pointe_utc=moy_h.argmax(axis=1),
        transferts_entrants=T.iloc[:niv.n + 1, :niv.n].values.sum(0) - np.diag(T.values)[:niv.n],
        transferts_sortants=T.iloc[:niv.n, :niv.n + 1].values.sum(1) - np.diag(T.values)[:niv.n],
        decollages_sol=T.loc["SOL"].values[:niv.n], atterrissages_sol=T["SOL"].values[:niv.n],
        n_aeroports_actifs=[len(liste_aero[i]) for i in range(niv.n)],
        mouvements_aeroports=[int(mouv[mouv[f"pos_{nom}"] == i].mouvements.sum()) for i in range(niv.n)],
        aeroports=[" ; ".join(liste_aero[i][:N_AEROPORTS_FICHE]) for i in range(niv.n)],
    )
    horaire = {}
    for h in range(24):
        horaire[f"charge_moy_h{h:02d}"] = np.round(moy_h[:, h], 3)
    for h in range(24):
        horaire[f"charge_max_h{h:02d}"] = max_h[:, h]
    for h in range(24):
        horaire[f"entrees_moy_h{h:02d}"] = np.round(ent_h[:, h], 3)
    fiche = pd.concat([fiche, pd.DataFrame(horaire)], axis=1)

    pref = "fir" if nom == "fir" else "secteur"
    fiche.to_csv(sortie / f"{pref}.csv", index=False)
    ecrire_matrice(Y, niv.codes, sortie / f"adjacence_{pref}.csv")
    ecrire_matrice(D, niv.codes, sortie / f"D_{pref}.csv")
    ecrire_matrice(Dc, niv.codes, sortie / f"D_{pref}_croisiere.csv")
    T.index.name = "de\\vers"
    T.to_csv(sortie / f"T_{pref}.csv")
    fr = []
    for a in range(niv.n):
        for b in range(a + 1, niv.n):
            if Y[a, b]:
                fr.append({"code_1": niv.codes[a], "code_2": niv.codes[b], "frontiere_km": round(Lk[a, b], 1),
                           "contact_ponctuel": bool(Lk[a, b] < CONTACT_PONCTUEL_KM),
                           "D": int(D[a, b]), "T_1_vers_2": int(T.iat[a, b]), "T_2_vers_1": int(T.iat[b, a])})
    pd.DataFrame(fr).to_csv(sortie / f"{pref}_frontieres.csv", index=False)
    long_h = []
    for i in range(niv.n):
        for h in range(24):
            long_h.append({"code": niv.codes[i], "heure_utc": h, "vols_simultanes_moy": round(moy_h[i, h], 3),
                           "vols_simultanes_max": int(max_h[i, h]), "entrees_moy": round(ent_h[i, h], 3)})
    pd.DataFrame(long_h).to_csv(sortie / f"charge_horaire_{pref}.csv", index=False)
    colonnes = ["vol_id", "j", "code", "km", "km_croisiere", "heures", "heures_croisiere",
                "part_observee", "entree", "sortie", "n_passages"] + (["croisiere_extrapolee"] if extrapolee else [])
    dij["vol_id"] = vols.vol_id.values[dij.vid.values]
    d_out = dij[colonnes].copy()
    nom_dij = "d_ij" if nom == "fir" else "d_ij_secteur"
    d_out.to_parquet(sortie / f"{nom_dij}.parquet", index=False, compression="zstd")
    with gzip.open(sortie / f"{nom_dij}.csv.gz", "wt", compresslevel=6) as fh:
        d_out.to_csv(fh, index=False, float_format="%.3f")

    # contrôles
    nonadj = [(niv.codes[a], niv.codes[b], int(T.iat[a, b])) for a in range(niv.n) for b in range(niv.n)
              if a != b and T.iat[a, b] > 0 and not Y[a, b]]
    hors_ref = set(niv.absents_ref)
    paires = {}
    for a_, b_, k_ in nonadj:
        if a_ in hors_ref or b_ in hors_ref:
            continue
        cle = tuple(sorted((a_, b_)))
        paires[cle] = paires.get(cle, 0) + k_
    controles_nonadj = {
        "n_impliquant_zones_hors_referentiel": int(sum(k_ for a_, b_, k_ in nonadj if a_ in hors_ref or b_ in hors_ref)),
        "zones_hors_referentiel": sorted(hors_ref),
        "paires_referentiel_deux_sens": [[a_, b_, k_] for (a_, b_), k_ in sorted(paires.items(), key=lambda x: -x[1])][:10],
    }
    controles = {
        "D_symetrique": bool((D == D.T).all()), "D_diagonale_nulle": bool((np.diag(D) == 0).all()),
        "y_symetrique": bool((Y == Y.T).all()),
        "transferts_entre_zones_non_adjacentes": sorted(nonadj, key=lambda x: -x[2])[:30],
        "n_transferts_non_adjacents": int(sum(x[2] for x in nonadj)),
        "zones_sans_voisin": [niv.codes[i] for i in range(niv.n) if Y[i].sum() == 0],
        "ecart_aire_polygone_partition_pct": {niv.codes[i]: round(float(aire_poly[i] / A[i] * 100 - 100), 2)
                                              for i in range(niv.n) if np.isfinite(aire_poly[i]) and A[i] > 0
                                              and abs(aire_poly[i] / A[i] - 1) > 0.01},
        "zones_tronquees_par_la_grille": [niv.codes[i] for i in range(niv.n) if tronquee[i]],
        "part_transferts_non_adjacents": 0.0,
        "detail_non_adjacents": controles_nonadj,
    }
    Tm = T.values
    if par_mois is not None:   # chaque vol est dans un seul mois : les tables par mois se somment aux totaux
        controles["par_mois_sommes_egales_aux_totaux"] = bool(
            (par_mois["D"].sum(0) == D).all() and (par_mois["T"].sum(0) == Tm).all()
            and (par_mois["n_vols"].sum(0) == n_vols_zone).all()
            and np.allclose(par_mois["km_croisiere"].sum(0), agg.km_cr.values, rtol=1e-9, atol=1e-3))
    internes = int(Tm[:niv.n, :niv.n].sum() - np.trace(Tm[:niv.n, :niv.n]))
    controles["part_transferts_non_adjacents"] = round(controles["n_transferts_non_adjacents"] / max(internes, 1), 5)
    tot = {
        "N_zones": niv.n, "N_vols": int(dij.vid.nunique()),
        "NC_formule_11": int(D.sum()), "NC_paires_non_ordonnees": int(D.sum() // 2),
        "transferts_internes": internes,
        "transferts_entrees_EXT": int(Tm[niv.n, :niv.n].sum()), "transferts_sorties_EXT": int(Tm[:niv.n, niv.n].sum()),
        "decollages_SOL": int(Tm[niv.n + 1, :niv.n].sum()), "atterrissages_SOL": int(Tm[:niv.n, niv.n + 1].sum()),
        "debuts_INC": int(Tm[niv.n + 2, :niv.n].sum()), "fins_INC": int(Tm[:niv.n, niv.n + 2].sum()),
        "km_total": float(p.km.sum()), "km_croisiere": float(p.km_cr.sum()), "A_total_km2": float(np.nansum(A)),
        "croisiere": couverture,
        "decomposition_transferts": decomp,
        "boucles_meme_aeroport": boucles,
        # ρ (13) maximal : une zone par FAB, NCFAB = Σ des D sur toutes les paires adjacentes
        "rho_max_une_zone_par_FAB": float(D[Y.astype(bool)].sum() / D.sum()) if D.sum() else float("nan"),
        # frontiere_km (escalier de cellules) / longueur des frontières des polygones VATSpy (niveau FIR seulement)
        "frontiere_escalier_sur_polygone": escalier,
    }
    tot["transferts_total_avec_EXT"] = tot["transferts_internes"] + tot["transferts_entrees_EXT"] + tot["transferts_sorties_EXT"]
    journal(f"[{nom}] NC(11) = {tot['NC_formule_11']:,}  transferts internes = {internes:,}  croisière : {methode}")
    return {"fiche": fiche, "Y": Y, "L": Lk, "D": D, "Dc": Dc, "T": T, "A": A, "tot": tot, "controles": controles,
            "moy_h": moy_h, "max_h": max_h, "ext_long": ext_long, "par_mois": par_mois, "n_vols_zone": n_vols_zone}


# ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", default=str(jeu.FINAL), help="dossier consolidé (défaut : celui du jeu, final/ ou final-2025/)")
    ap.add_argument("--ref", default=str(ICI / "ref"))
    ap.add_argument("--sortie", default=str(jeu.FAB), help="dossier du paquet (défaut : celui du jeu, fab/ ou fab-2025/)")
    a = ap.parse_args()
    FINAL, REF, SORTIE = Path(a.final), Path(a.ref), Path(a.sortie)
    SORTIE.mkdir(parents=True, exist_ok=True)
    t_debut = time.time()

    meta = json.loads((REF / "meta.json").read_text())
    G = meta["grille"]
    contours = json.loads((REF / "contours.json").read_text())
    stats = json.loads((FINAL / "stats.json").read_text()) if (FINAL / "stats.json").exists() else {}

    con = duckdb.connect()
    con.execute("PRAGMA threads=2")
    pq_p, pq_v = str(FINAL / "passages.parquet"), str(FINAL / "vols.parquet")
    cols_p = {r[0] for r in con.sql(f"describe select * from '{pq_p}'").fetchall()}
    cols_v = {r[0] for r in con.sql(f"describe select * from '{pq_v}'").fetchall()}
    kc = "p.km_croisiere" if "km_croisiere" in cols_p else "cast(null as double) as km_croisiere"
    journal("lecture des vols")
    kvc = "km_afrique_croisiere" if "km_afrique_croisiere" in cols_v else "cast(null as double) as km_afrique_croisiere"
    pays_ext = ", ".join(c if c in cols_v else f"cast(null as varchar) as {c}" for c in ("dep_pays", "arr_pays"))

    def table(requete):
        """Résultat d'une requête duckdb en DataFrame, en passant par Arrow : les chaînes ne deviennent jamais des
        objets Python (même table qu'avec .df(), pointe de mémoire moindre). Repli sur .df() si duckdb ne l'offre pas."""
        rel = con.sql(requete)
        try:
            return rel.to_arrow_table().to_pandas()
        except AttributeError:
            return rel.df()

    vols = table(f"""select vol_id, jour, categorie, dep_aeroport, arr_aeroport, debut, fin, lat_debut, lon_debut,
                     lat_fin, lon_fin, km_afrique, {kvc}, {pays_ext}, {'pays_survoles' if 'pays_survoles' in cols_v else "'' as pays_survoles"}
                     from '{pq_v}'""")
    vols = vols.drop_duplicates("vol_id").reset_index(drop=True)
    # identifiant entier des vols (ligne de vols) : la jointure se fait dans duckdb, sans chaînes côté pandas
    con.register("ids_vols", pd.DataFrame({"vol_id": vols.vol_id.values, "vid": np.arange(len(vols), dtype=np.int32)}))
    n_orph = con.sql(f"select count(*) from '{pq_p}' p anti join ids_vols i using (vol_id) where p.type_zone in ('fir', 'secteur')").fetchone()[0]
    if n_orph:
        journal(f"⚠ {n_orph} passages sans vol correspondant dans vols.parquet : ignorés")
    # zones présentes dans les passages, par niveau (une zone absente du référentiel courant garde sa ligne)
    zones_lues = con.sql(f"""select type_zone, zone_code, count(*) from '{pq_p}'
                             where type_zone in ('fir', 'secteur') and zone_code is not null group by 1, 2""").fetchall()
    codes_lus = {t: sorted(c for tz, c, _ in zones_lues if tz == t) for t in ("fir", "secteur")}
    jours = sorted(stats.get("jours") or vols.jour.dropna().unique().tolist())
    journal(f"{len(vols)} vols, {sum(k for _, _, k in zones_lues)} passages FIR/secteur, {len(jours)} journées "
            f"({jours[0]} → {jours[-1]})")
    # Période visée par le jeu : les journées couvertes doivent y être (sinon VOLS_JEU et --final sont désaccordés)
    hors_periode = [j for j in jours if not jeu.dans_periode(j)]
    manquants = sorted(set(jeu.jours_periode()) - set(jours))
    journal(f"jeu « {jeu.LIBELLE} » ({jeu.DEBUT} → {jeu.FIN}, {jeu.N_JOURS_PERIODE} journées) : "
            f"{len(jours) - len(hors_periode)} couvertes, {len(manquants)} non couvertes")
    if hors_periode:
        journal(f"⚠ {len(hors_periode)} journée(s) de {FINAL} HORS de la période du jeu ({hors_periode[0]} … "
                f"{hors_periode[-1]}) : VOLS_JEU et --final sont-ils accordés ?")

    gf = np.load(REF / "grille_fir.npy", mmap_mode="r")
    gs = np.load(REF / "grille_secteur.npy", mmap_mode="r")
    nivF = Niveau("fir", meta["firs"], gf, contours["fir"], codes_lus["fir"])
    nivS = Niveau("secteur", meta["secteurs"], gs, contours["secteurs"], codes_lus["secteur"])
    if nivF.absents_ref or nivS.absents_ref:
        journal(f"zones des données absentes du référentiel courant : FIR {nivF.absents_ref} secteurs {nivS.absents_ref}")
    # code de zone → position dans le niveau : la correspondance se fait dans duckdb, les passages arrivent en nombres
    con.register("zones_niveaux", pd.DataFrame(
        [(niv.nom, c, i) for niv in (nivF, nivS) for i, c in enumerate(niv.codes)],
        columns=["type_zone", "zone_code", "pos"]).astype({"pos": np.int16}))

    def lire_passages(niv):
        """Passages d'un niveau en colonnes numériques (vid = ligne de vols, pos = position de la zone dans niv, entree,
        sortie, km, km_croisiere, part_observee), UN NIVEAU À LA FOIS et triés par vol puis par heure : l'ordre des
        lignes — donc celui de d_ij et le dernier chiffre des sommes — ne change plus d'une exécution à l'autre (la
        jointure seule les rendait dans un ordre variable). Renvoie (passages de longueur > 0, vols ayant au moins un
        passage, de longueur nulle compris)."""
        q = con.sql(f"""select i.vid, z.pos, p.entree, p.sortie, p.km, {kc}, p.part_observee
                        from '{pq_p}' p join ids_vols i using (vol_id)
                             join zones_niveaux z on (z.type_zone = p.type_zone and z.zone_code = p.zone_code)
                        where p.type_zone = '{niv.nom}'
                        order by i.vid, p.entree, p.sortie, z.pos, p.km""").df()
        q["pos"] = q.pos.astype(np.int64)
        vus = np.unique(q.vid.values)
        journal(f"[{niv.nom}] {len(q)} passages, {len(vus)} vols")
        if not (q.km.values > 0).all():
            q = q[q.km > 0].reset_index(drop=True)
        return q, vus

    # aéroports : position dans la grille et mouvements
    aer = pd.read_csv(REF / "aeroports.csv", keep_default_na=False, na_values=[""])
    aer = aer.drop_duplicates("code")
    dep = vols.dep_aeroport.value_counts()
    arr = vols.arr_aeroport.value_counts()
    codes_vus = sorted(set(dep.index) | set(arr.index))
    aer = aer[aer.code.isin(codes_vus)].copy()
    aer["departs"] = aer.code.map(dep).fillna(0).astype(int)
    aer["arrivees"] = aer.code.map(arr).fillna(0).astype(int)
    aer["mouvements"] = aer.departs + aer.arrivees
    aer["pos_fir"] = nivF.zone_de(G, aer.lat.values, aer.lon.values)
    aer["pos_secteur"] = nivS.zone_de(G, aer.lat.values, aer.lon.values)
    aer["fir"] = [nivF.codes[i] if i >= 0 else "" for i in aer.pos_fir]
    aer["secteur"] = [nivS.codes[i] if i >= 0 else "" for i in aer.pos_secteur]
    aer = aer.sort_values(["mouvements", "code"], ascending=[False, True]).reset_index(drop=True)
    aer["rang"] = np.arange(1, len(aer) + 1)
    afr = aer.fir != ""
    aer["rang_afrique"] = np.where(afr, afr.cumsum(), 0)
    # rang parmi les aéroports dont la FIR n'a pas encore d'aéroport mieux classé (amorces de l'heuristique)
    vu, rk = set(), []
    for f in aer.fir:
        if f and f not in vu:
            vu.add(f); rk.append(len(vu))
        else:
            rk.append(0)
    aer["rang_fir_distincte"] = rk
    hubs = aer[["rang", "rang_afrique", "rang_fir_distincte", "code", "iata", "nom", "ville", "iso", "lat", "lon", "fir",
                "secteur", "departs", "arrivees", "mouvements"]]
    hubs.to_csv(SORTIE / "hubs.csv", index=False)
    tous_mouv = dep.add(arr, fill_value=0)
    non_trouves = [(c, tous_mouv.get(c, 0)) for c in sorted(set(codes_vus) - set(aer.code))]
    journal(f"{len(aer)} aéroports avec mouvements ({int(afr.sum())} dans une FIR africaine) ; codes inconnus : {non_trouves[:10]}")

    PF, vols_fir = lire_passages(nivF)
    # vols ayant un passage FIR (avec_fir) et une traversée de longueur > 0 (avec_km : ceux de N_FLT)
    avec_fir = np.zeros(len(vols), dtype=bool); avec_fir[vols_fir] = True
    avec_km = np.zeros(len(vols), dtype=bool); avec_km[PF.vid.values] = True
    jour_calcule, info_jours = journees_calculees(PF, vols)
    journal(f"croisière calculée par la chaîne (version 7 et suivantes) sur {info_jours['n_jours_calcules']} journée(s) sur {len(jours)}")
    f_trous = FINAL / "journees_partielles.json"
    trous = json.loads(f_trous.read_text()) if f_trous.exists() else {}
    trous = {j: x for j, x in trous.items() if j in set(jours)}
    valide = masque_trous(jours, trous)
    journal(f"trous de la source : {len(trous)} journée(s), {int((~valide).sum()) * PAS_CHARGE_S // 3600} h exclues des moyennes horaires")
    # Mois de chaque vol et journées sans trou de la source, pour les tables par mois du niveau FIR. Le mois est celui
    # de la journée de rattachement du vol (vols.parquet : jour), qui est la date UTC de son DÉBUT — la règle
    # d'appartenance au jeu — sauf pour un morceau de vol lu dans l'archive du lendemain (compté ci-dessous).
    mois_vol = vols.jour.astype("string").str[:7].fillna("inconnu").astype(object)
    liste_mois = sorted(set(mois_vol.unique()) | {j[:7] for j in jours})
    code_mois = pd.Categorical(mois_vol, categories=liste_mois).codes.astype(np.int64)
    vol_sans_trou = vols.jour.isin(set(jours) - set(trous)).values
    jour_debut = pd.to_datetime(vols.debut, unit="s").dt.strftime("%Y-%m-%d")
    controle_jour = {"vols_jour_different_de_la_date_de_debut": int((jour_debut.values != vols.jour.astype(object).values).sum()),
                     "vols_jour_hors_journees_couvertes": int((~vols.jour.isin(set(jours))).sum())}
    if any(controle_jour.values()):
        journal(f"⚠ journée de rattachement des vols : {controle_jour['vols_jour_different_de_la_date_de_debut']} vol(s) dont "
                f"« jour » n'est pas la date UTC du début, {controle_jour['vols_jour_hors_journees_couvertes']} hors des "
                "journées couvertes (les tables par mois suivent « jour »)")
    # pour les secteurs, « avant » et « après » se jugent aussi par rapport aux passages FIR (longueur > 0) du vol
    t_ref = (PF.groupby("vid").entree.min(), PF.groupby("vid").sortie.max())
    rF = traite_niveau("fir", nivF, PF, vols, G, aer, jours, SORTIE, jour_calcule=jour_calcule, info_jours=info_jours,
                       valide=valide, mois=(code_mois, liste_mois, vol_sans_trou))
    del PF                  # un niveau à la fois en mémoire
    PS, _ = lire_passages(nivS)
    rS = traite_niveau("secteur", nivS, PS, vols, G, aer, jours, SORTIE, t_ref=t_ref, jour_calcule=jour_calcule,
                       info_jours=info_jours, valide=valide)
    del PS

    # instance d'optimisation
    def bloc(niv, r):
        f = r["fiche"]
        d = {"codes": niv.codes, "noms": niv.noms, "j": list(range(1, niv.n + 1)),
             "A_km2": [round(float(x), 1) for x in r["A"]],
             "C_km_croisiere": [round(float(x), 1) for x in f.km_croisiere],
             "C_km_total": [round(float(x), 1) for x in f.km_total],
             "heures_croisiere": [round(float(x), 2) for x in f.heures_croisiere],
             "NFLI_sequence": [int(x) for x in f.NFLI_sequence], "NFLI_aeroports": [int(x) for x in f.NFLI_aeroports],
             "NFLI_aeroports_boucles": [int(x) for x in f.NFLI_aeroports_boucles],
             "n_vols": [int(x) for x in f.n_vols],
             "vols_simultanes_max": [int(x) for x in f.vols_simultanes_max],
             "y": r["Y"].tolist(), "frontiere_km": np.round(r["L"], 1).tolist(),
             "frontiere_hors_km": [round(float(x), 1) for x in r["ext_long"]],
             "D": r["D"].tolist(), "D_croisiere": r["Dc"].tolist(),
             "T": {"etiquettes": list(r["T"].index), "matrice": r["T"].values.tolist()},
             "totaux": r["tot"], "controles": r["controles"]}
        if niv.nom == "secteur":
            d["fir_parent"] = niv.fir_parent
        pm = r.get("par_mois")
        if pm is not None:   # mêmes tables mois par mois (Σ des mois = totaux) ; poids et journées : periode.par_mois
            w = np.array([l["poids_jours_egaux"] for l in lignes_mois], dtype=float)
            d["par_mois"] = {"mois": pm["mois"], "D": pm["D"].tolist(),
                             "T": {"etiquettes": list(r["T"].index), "matrices": pm["T"].tolist()},
                             "C_km_croisiere": np.round(pm["km_croisiere"], 1).tolist(),
                             "C_km_total": np.round(pm["km"], 1).tolist(),
                             "km_observe": np.round(pm["km_observe"], 1).tolist(), "n_vols": pm["n_vols"].tolist(),
                             # lecture « journées égales » proposée (Σ_mois poids_jours_egaux × table du mois)
                             "D_jours_egaux": np.round(np.tensordot(w, pm["D"], axes=1), 1).tolist(),
                             "C_km_croisiere_jours_egaux": np.round(w @ pm["km_croisiere"], 1).tolist()}
        return d

    # Vols du fichier hors N_FLT, par raison (catégories exclusives, de somme N_vols_fichier − N_FLT).
    hors = ~avec_km
    ka = vols.km_afrique.fillna(0).values
    afr_iso = set(meta.get("afrique_iso") or [])
    aer_af = (vols.dep_pays.isin(afr_iso) | vols.arr_pays.isin(afr_iso)).values
    sans_rien = hors & ~avec_fir & (ka <= 0) & ~aer_af
    pays_seuls = vols.loc[hors & ~avec_fir & (ka > 0), "pays_survoles"].fillna("").str.split(" > ").explode()
    pays_seuls = pays_seuls[pays_seuls != ""].value_counts()
    hors_nflt = {"traversees_fir_de_longueur_nulle": int((hors & avec_fir).sum()),
                 # … dont ceux qui partent d'un aéroport africain ou y arrivent (jusqu'à la version 9 de la
                 # consolidation : le dernier point d'un arc complété, souvent seul dans la FIR de l'aéroport d'arrivée,
                 # recevait 0 km)
                 "traversees_fir_de_longueur_nulle_aeroport_africain": int((hors & avec_fir & aer_af).sum()),
                 "sans_espace_africain": int((hors & ~avec_fir & (ka <= 0) & aer_af).sum()),
                 "sans_km_ni_aeroport_africain": int(sans_rien.sum()),
                 "sans_km_ni_aeroport_africain_eu_afrique": int((sans_rien & (vols.categorie == "eu_afrique").values).sum()),
                 "pays_africain_hors_fir": int((hors & ~avec_fir & (ka > 0)).sum()),
                 "n_pays_hors_fir": int(len(pays_seuls)),
                 "pays_hors_fir_principaux": [[k, int(n)] for k, n in pays_seuls.head(3).items()]}
    j0, j1 = datetime.strptime(jours[0], "%Y-%m-%d"), datetime.strptime(jours[-1], "%Y-%m-%d")
    tous = {(j0 + timedelta(days=i)).strftime("%Y-%m-%d") for i in range((j1 - j0).days + 1)}
    absents = sorted(tous - set(jours))
    # Saisonnalité (pour l'incertitude de l'annualisation) : vols de N_FLT par jour, journées sans trou de la source.
    pj = pd.Series(vols.jour.values[avec_km]).value_counts()
    pj = pj[[j for j in pj.index if j in set(jours) and j not in trous]]
    par_mois = pj.groupby(pj.index.str[:7]).mean() if len(pj) else pd.Series(dtype=float)
    saison = {"vols_par_jour_moyen": float(pj.mean()) if len(pj) else None,
              "vols_par_jour_par_mois": {m: round(float(x), 1) for m, x in par_mois.sort_index().items()},
              "mois_couverts": sorted({j[5:7] for j in jours})}
    # Par mois (niveau FIR) : poids de chaque mois dans D, T et C_j, croissance du réseau de récepteurs
    lignes_mois, reseau = resume_par_mois(rF["par_mois"], rF["Y"], nivF, rF["n_vols_zone"], jours, trous, archive_par_mois())
    ecrire_par_mois(SORTIE, nivF, rF, lignes_mois)
    if not rF["controles"]["par_mois_sommes_egales_aux_totaux"]:
        journal("⚠ tables par mois : la somme des mois ne redonne pas les totaux (vols sans date ?)")
    inst = {
        "source": "vols-afrique (adsb.lol, ODbL) — fab.py",
        "article": "Zombré, Olanweraju, Krykhtine, Mora-Camino, « Designing extended air traffic control areas », SBPO",
        "genere_le": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        # jeu de données (jeu.py) : "" = jeu d'origine, "2025" = année civile 2025 ; dossiers = noms dans les textes
        "jeu": jeu.NOM, "jeu_libelle": jeu.LIBELLE, "dossiers": {"final": NOM_FINAL, "fab": NOM_FAB},
        "periode": {"n_jours": len(jours), "premier_jour": jours[0], "dernier_jour": jours[-1], "jours_absents": absents,
                    "trous_source": trous, "n_jours_effectifs": round(jours_effectifs(len(jours), trous), 4),
                    "saison": saison,
                    # période VISÉE par le jeu (bornes comprises) et ce qui n'en est pas couvert à ce jour ;
                    # n_jours, premier_jour, dernier_jour et jours_absents décrivent les journées réellement couvertes
                    "debut": jeu.DEBUT, "fin": jeu.FIN, "n_jours_periode": jeu.N_JOURS_PERIODE,
                    "annee_civile": (jeu.DEBUT[:4] if jeu.DEBUT[:4] == jeu.FIN[:4] and jeu.DEBUT[4:] == "-01-01"
                                     and jeu.FIN[4:] == "-12-31" else None),
                    "n_jours_manquants": len(manquants), "jours_manquants": manquants, "complete": not manquants,
                    "part_couverte": round((len(jours) - len(hors_periode)) / jeu.N_JOURS_PERIODE, 4),
                    "jours_hors_periode": hors_periode,
                    # journée de rattachement des vols (jour) : écarts à la date UTC du début (0 attendu)
                    "controle_jour": controle_jour,
                    "par_mois": lignes_mois, "reseau": reseau},
        "N_FLT": rF["tot"]["N_vols"], "N_vols_fichier": int(len(vols)), "N_FIR": nivF.n, "hors_N_FLT": hors_nflt,
        "seuil_contigu_s": SEUIL_CONTIGU_S,
        "fir": bloc(nivF, rF),
        "secteurs": bloc(nivS, rS),
        "hubs": hubs[hubs.fir != ""].head(60)[["rang_afrique", "rang_fir_distincte", "code", "nom", "ville", "iso", "fir",
                                                "mouvements"]].to_dict(orient="records"),
    }
    # la limite « poids des mois / croissance du réseau » en clair dans l'instance aussi (même texte que LISEZMOI_FAB)
    inst["periode"]["reseau"]["avertissement"] = texte_reseau(inst)[0]
    (SORTIE / "instance_fab.json").write_text(json.dumps(inst, ensure_ascii=False))
    ecrire_lisezmoi(SORTIE, inst, nivF, nivS, rF, rS, vols, non_trouves)
    journal(f"terminé en {time.time() - t_debut:.0f} s, pointe mémoire {pointe_memoire_go():.2f} Go → {SORTIE}")


def fr(x, d=0):
    """Nombre à la française : espace fine insécable pour les milliers, virgule décimale."""
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def pc(x, d=1):
    return f"{fr(100 * x, d)} %"


def heures(h):
    """« 88,5 h » : durée en heures à une décimale (les trous de la source se comptent en dizaines de minutes)."""
    return f"{fr(h, 1)} h"


def jours_effectifs(n_jours, trous):
    """Journées couvertes moins la durée des trous de la source (journees_partielles.json, en minutes)."""
    return n_jours - sum(float((x or {}).get("minutes", 0)) for x in (trous or {}).values()) / 1440.0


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


MOIS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
           "novembre", "décembre"]


def nom_mois(m, annee=True):
    """« 2025-01 » → « janvier 2025 » (ou « janvier »)."""
    return MOIS_FR[int(m[5:7]) - 1] + (f" {m[:4]}" if annee else "")


def de_mois(m, annee=False):
    """« de janvier », « d'août » (élision devant voyelle)."""
    t = nom_mois(m, annee)
    return ("d'" if t[0] in "aeiouéâ" else "de ") + t


def plages_jours(js):
    """Journées consécutives regroupées : [(première, dernière, nombre)]."""
    out = []
    for j in sorted(js):
        d = datetime.strptime(j, "%Y-%m-%d")
        if out and (d - out[-1][1]).days == 1:
            out[-1][1] = d
            out[-1][2] += 1
        else:
            out.append([d, d, 1])
    return [(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"), k) for a, b, k in out]


def texte_plages(js, maxi=8, compte=True):
    """« 2025-10-01 → 2025-12-30 (91), 2026-05-05 » : plages de journées consécutives, les maxi premières
    (compte=False : sans le nombre de journées de chaque plage)."""
    pl = plages_jours(js)
    t = ", ".join(a if k == 1 else f"{a} → {b}" + (f" ({fr(k)})" if compte else "") for a, b, k in pl[:maxi])
    return t + ("…" if len(pl) > maxi else "")


def texte_annualisation(per):
    """Facteur d'annualisation (journées effectives, hors trous de la source) et son incertitude : saison du trafic
    et, quand elle est connue (periode.reseau.croissance_connue), croissance du réseau de récepteurs."""
    n = per["n_jours"]
    tr = per.get("trous_source") or {}
    n_eff = jours_effectifs(n, tr)
    h_trous = (n - n_eff) * 24
    t = (f"multiplier par 365/{fr(n_eff, 2)} = {fr(365 / n_eff, 3)} ({n} journée{'s' if n > 1 else ''}"
         + (f" moins {heures(h_trous)} de trous de la source" if h_trous > 0 else "") + ")")
    sa = per.get("saison") or {}
    pm = sa.get("vols_par_jour_par_mois") or {}
    moy = sa.get("vols_par_jour_moyen")
    croissance = bool((per.get("reseau") or {}).get("croissance_connue"))
    # Mois de l'année couverts : par au moins SEUIL_JOURS_MOIS journées (un mois réduit à une ou deux journées ne dit
    # rien de sa saison, et ses vols par jour ne valent pas ceux d'un mois plein) ; paquet sans tables par mois : tout
    # mois ayant une journée.
    lm = per.get("par_mois") or []
    if lm:
        nj_mois = {}
        for l in lm:
            nj_mois[int(l["mois"][5:7]) - 1] = nj_mois.get(int(l["mois"][5:7]) - 1, 0) + int(l.get("n_jours", 0))
        couverts = {i for i, k in nj_mois.items() if k >= SEUIL_JOURS_MOIS}
        minces = any(0 < k < SEUIL_JOURS_MOIS for k in nj_mois.values())
        pleins = {m: v for m, v in pm.items() if int(m[5:7]) - 1 in couverts}
    else:
        couverts, minces, pleins = {int(m) - 1 for m in (sa.get("mois_couverts") or [])}, False, pm
    if croissance:
        inc = ("Extrapolation grossière : le nombre de vols captés change d'un mois à l'autre, par la saison du trafic ET "
               "par la croissance du réseau de récepteurs")
    else:
        inc = "Extrapolation grossière : le trafic est saisonnier"
    sauf = f", mois de moins de {SEUIL_JOURS_MOIS} journées exclus" if len(pleins) < len(pm) else ""
    if len(pm) == 1 and moy:
        (m1, v1), = pm.items()
        inc += f" (vols de N_FLT par jour, journées sans trou de la source : {fr(v1)} en {nom_mois(m1)}, seul mois couvert)"
    elif len(pleins) == 1 and moy:
        (m1, v1), = pleins.items()
        inc += (f" (vols de N_FLT par jour, journées sans trou de la source : {fr(v1)} en {nom_mois(m1)}, seul mois couvert "
                f"par au moins {SEUIL_JOURS_MOIS} journées)")
    elif pleins and moy:
        lo, hi = min(pleins, key=pleins.get), max(pleins, key=pleins.get)
        inc += (f" (vols de N_FLT par jour, journées sans trou de la source{sauf} : {fr(pleins[lo])} en {nom_mois(lo)}, "
                f"{fr(pleins[hi])} en {nom_mois(hi)}, soit {fr(100 * (pleins[lo] / moy - 1), 0).replace('-', '−')} % à "
                f"+{fr(100 * (pleins[hi] / moy - 1), 0)} % autour de la moyenne de la période)")
    manq = [i for i in range(12) if i not in couverts]
    if manq and couverts:
        # bloc contigu (circulaire) : « d'octobre à février » ; sinon la liste
        debut = next((i for i in manq if (i - 1) % 12 in couverts), manq[0])
        bloc = [(debut + k) % 12 for k in range(len(manq))]
        de = lambda m: ("d'" if MOIS_FR[m][0] in "aeiouéâ" else "de ") + MOIS_FR[m]
        quand = (f"{de(bloc[0])} à {MOIS_FR[bloc[-1]]}" if len(manq) > 1 and set(bloc) == set(manq)
                 else ", ".join(MOIS_FR[i] for i in manq))
        inc += (f" et {len(manq)} mois de l'année " + ("ne sont pas couverts" if len(manq) > 1 else "n'est pas couvert")
                + (f", ou {'le sont' if len(manq) > 1 else 'l’est'} par moins de {SEUIL_JOURS_MOIS} journées" if minces else "")
                + f" ({quand})")
    elif manq:
        inc += f" et aucun mois de l'année n'est couvert par au moins {SEUIL_JOURS_MOIS} journées"
    inc += (" : les valeurs annualisées sont données à 3 chiffres significatifs, comme ordres de grandeur"
            + (" (croissance du réseau : voir LIMITES)." if croissance else "."))
    return t, inc


def etat_periode(per):
    """« complete » : toute la période du jeu est couverte ; « quasi » : au moins SEUIL_QUASI_COMPLETE de ses
    journées (quelques journées absentes de la source ne font pas une extrapolation) ; « partielle » sinon."""
    if not (per.get("jours_manquants") or []):
        return "complete"
    return "quasi" if per.get("part_couverte", 0.0) >= SEUIL_QUASI_COMPLETE else "partielle"


def texte_periode(inst):
    """(paragraphe PÉRIODE COUVERTE, rappel court pour LIMITES). Période du jeu entièrement couverte : pas
    d'annualisation, les totaux sont ceux de la période (annuels pour une année) ; presque entièrement : correction
    mineure ; sinon : journées non couvertes, facteur d'annualisation et son incertitude."""
    per = inst["periode"]
    ab = per.get("jours_absents") or []
    manq = per.get("jours_manquants") or []
    # journées absentes entre la première et la dernière couvertes : dites ici seulement si la liste des journées non
    # couvertes de la période du jeu (qui les contient) ne suit pas
    txt_per = (f"{per['n_jours']} journée{'s' if per['n_jours'] > 1 else ''} UTC, du {per['premier_jour']} au {per['dernier_jour']}"
               + (f" ({fr(len(ab))} absente{'s' if len(ab) > 1 else ''} : {', '.join(ab[:12])}{'…' if len(ab) > 12 else ''})"
                  if ab and not manq else ""))
    n_eff = jours_effectifs(per["n_jours"], per.get("trous_source"))
    h_trous = (per["n_jours"] - n_eff) * 24
    P, civ, lib = per["n_jours_periode"], per.get("annee_civile"), inst.get("jeu_libelle") or ""
    croissance = bool((per.get("reseau") or {}).get("croissance_connue"))
    hors = per.get("jours_hors_periode") or []
    etat = etat_periode(per)
    vise = f"période visée par le jeu « {lib} » : {per['debut']} → {per['fin']} ({fr(P)} journées)"
    non_couv = (f"{fr(len(manq))} ne {'sont' if len(manq) > 1 else 'est'} pas couverte{'s' if len(manq) > 1 else ''} à ce "
                f"jour : {texte_plages(manq)}")
    if etat == "partielle":
        t_an, inc_an = texte_annualisation(per)
        t = (txt_per + f" ; {vise}, dont {non_couv} ; pas une année : pour comparer aux "
             f"chiffres annuels de l'article, {t_an}. {inc_an}")
        if civ:
            t += (f" L'article porte sur une année de trafic : une fois ses {fr(P)} journées couvertes, ce jeu (année "
                  f"civile {civ}) sera le plus directement comparable, sans annualisation.")
        court = (txt_per + f", pas une année complète : {fr(len(manq))} des {fr(P)} journées de la période du jeu ne sont "
                 "pas couvertes à ce jour")
    else:
        if etat == "quasi":
            t = (txt_per + f" ; {vise}, couverte à {pc(per['part_couverte'])} ({fr(len(manq))} journée"
                 f"{'s' if len(manq) > 1 else ''} non couverte{'s' if len(manq) > 1 else ''} à ce jour : "
                 f"{texte_plages(manq, compte=False)}). Presque toute la période : "
                 f"pour comparer aux chiffres annuels de l'article, {texte_annualisation(per)[0]} — correction mineure, "
                 "pour les journées non couvertes" + (" et les trous de la source" if h_trous > 0 else "") + ".")
            court = (txt_per + f" : {pc(per['part_couverte'])} de la période du jeu ({fr(len(manq))} journée"
                     f"{'s' if len(manq) > 1 else ''} non couverte{'s' if len(manq) > 1 else ''} à ce jour)")
        else:
            t = (txt_per + f" : toute la période du jeu « {lib} », "
                 + (f"l'année civile {civ} entière." if civ else f"{fr(P)} journées consécutives ({per['debut']} → {per['fin']})."))
            if P >= 365:
                t += (" Les totaux du paquet sont des totaux ANNUELS : aucune annualisation pour les comparer aux chiffres "
                      "annuels de l'article")
                if abs(365 / n_eff - 1) >= 0.0005:
                    t += (f" (seule correction, appliquée aux valeurs « par an » : × 365/{fr(n_eff, 2)} = {fr(365 / n_eff, 3)}"
                          + (f", pour les {heures(h_trous)} de trous de la source" if h_trous > 0 else "") + ")")
                t += "."
            else:
                t_an, inc_an = texte_annualisation(per)
                t += f" Pas une année : pour comparer aux chiffres annuels de l'article, {t_an}. {inc_an}"
            court = txt_per + " : toute la période du jeu"
        if civ:
            t += (" L'article porte sur une année de trafic : ce jeu, une année civile, est le plus directement comparable. "
                  "La couverture ADS-B reste partielle" + (" et le réseau de récepteurs a grossi pendant l'année" if croissance else "")
                  + " (voir LIMITES) : ces totaux sont des minorants du trafic réel.")
        pm = (per.get("saison") or {}).get("vols_par_jour_par_mois") or {}
        if len(pm) >= 2:
            lo, hi = min(pm, key=pm.get), max(pm, key=pm.get)
            t += (f" Vols de N_FLT par jour (journées sans trou de la source) : de {fr(pm[lo])} en {nom_mois(lo)} à "
                  f"{fr(pm[hi])} en {nom_mois(hi)}"
                  + (" — saison du trafic et croissance du réseau mêlées, voir PAR MOIS." if croissance
                     else " (saisonnalité : voir PAR MOIS)."))
    if hors:
        t += (f" ⚠ {fr(len(hors))} journée{'s' if len(hors) > 1 else ''} couverte{'s' if len(hors) > 1 else ''} HORS de la "
              f"période du jeu : {texte_plages(hors, 3)} ; paquet produit avec un jeu qui n'est pas celui du dossier lu.")
    return t, court


def tableau_fixe(entetes, lignes, retrait="  "):
    """Tableau à largeur fixe. entetes : [(titre, '<' ou '>')] ; lignes : listes de chaînes."""
    larg = [max([len(e[0])] + [len(l[i]) for l in lignes]) for i, e in enumerate(entetes)]
    ligne = lambda c: (retrait + "  ".join(f"{x:{e[1]}{w}}" for x, e, w in zip(c, entetes, larg))).rstrip()
    return "\n".join([ligne([e[0] for e in entetes])] + [ligne(l) for l in lignes])


def nom_trimestre(ms):
    """['2025-01', '2025-02', '2025-03'] → « janvier-mars 2025 »."""
    a, b = ms[0], ms[-1]
    return f"{nom_mois(a, a[:4] != b[:4])}-{nom_mois(b)}"


def texte_archive(arch):
    """« 2,0 Gio par jour en janvier 2025, 2,2 en février, …, 3,3 de juillet à septembre, 3,0 en novembre et décembre » :
    médianes mensuelles à une décimale, mois consécutifs de même valeur réunis (par_mois.csv les donne à deux)."""
    ms = sorted(arch)
    rang = lambda x: int(x[:4]) * 12 + int(x[5:7])
    v1 = {m: round(arch[m], 1) for m in ms}
    groupes = []
    for m in ms:
        if groupes and v1[groupes[-1][-1]] == v1[m] and rang(m) - rang(groupes[-1][-1]) == 1:
            groupes[-1].append(m)
        else:
            groupes.append([m])
    termes = []
    for k, g in enumerate(groupes):
        val = fr(v1[g[0]], 1) + (" Gio par jour" if k == 0 else "")
        an = k == 0 or g[0][:4] != groupes[k - 1][-1][:4]          # l'année : au premier terme, puis quand elle change
        chg = g[0][:4] != g[-1][:4]                                # groupe à cheval sur deux années
        if len(g) == 1:
            termes.append(f"{val} en {nom_mois(g[0], an)}")
        elif len(g) == 2:
            termes.append(f"{val} en {nom_mois(g[0], an and chg)} et {nom_mois(g[1], an or chg)}")
        else:
            termes.append(f"{val} {de_mois(g[0], an and chg)} à {nom_mois(g[-1], an or chg)}")
    return ", ".join(termes)


def palier_archive(arch):
    """(mois le plus bas, mois du palier haut) de la taille mensuelle des archives : le palier est la suite de mois
    consécutifs, autour du maximum, à PALIER_ARCHIVE au plus sous ce maximum."""
    ms = sorted(arch)
    a_lo, a_hi = min(ms, key=arch.get), max(ms, key=arch.get)
    haut = lambda m: arch[m] >= (1 - PALIER_ARCHIVE) * arch[a_hi]
    k0 = k1 = ms.index(a_hi)
    while k0 > 0 and haut(ms[k0 - 1]):
        k0 -= 1
    while k1 < len(ms) - 1 and haut(ms[k1 + 1]):
        k1 += 1
    return a_lo, ms[k0:k1 + 1]


def texte_reseau(inst):
    """(puce de LIMITES, section PAR MOIS) : poids inégal des mois dans D, T et C_j, croissance du réseau de
    récepteurs mesurée dans le paquet, fichiers par mois et lecture « journées égales » proposée. La puce est aussi
    écrite dans instance_fab.json (periode.reseau.avertissement)."""
    per = inst["periode"]
    lignes, rs = per["par_mois"], per["reseau"]
    arch = rs.get("archive_gio_par_jour") or {}
    croissance = bool(rs.get("croissance_connue"))
    t1, t4 = rs.get("premier_trimestre"), rs.get("dernier_trimestre")
    seuil = rs.get("seuil_jours_sans_trou", SEUIL_JOURS_TRIMESTRE)
    if rs.get("mesurable"):
        mesure = (f"Mesuré dans ce paquet, sur les journées sans trou de la source : {fr(t1['vols_par_jour'])} vols de N_FLT "
                  f"par jour au premier trimestre de la période ({nom_trimestre(t1['mois'])}), {fr(t4['vols_par_jour'])} au "
                  f"dernier ({nom_trimestre(t4['mois'])}), soit un rapport de {fr(rs['rapport_vols_par_jour'], 2)} ; part "
                  f"des km sur positions captées : {pc(t1['part_observee_km'])} puis {pc(t4['part_observee_km'])}.")
    elif t1 and t4:
        mesure = ("Mesure dans ce paquet (vols de N_FLT par jour du dernier trimestre de la période rapportés à ceux du "
                  f"premier) : pas encore possible, il faut au moins {seuil} journées sans trou de la source dans chacun "
                  f"({nom_trimestre(t1['mois'])} : {t1['n_jours_sans_trou']} ; {nom_trimestre(t4['mois'])} : "
                  f"{t4['n_jours_sans_trou']}).")
    else:
        mesure = ""
    lo, hi = rs.get("vols_par_jour_mois_min"), rs.get("vols_par_jour_mois_max")
    extremes = (f"Vols de N_FLT par jour : de {fr(lo['valeur'])} ({nom_mois(lo['mois'])}) à {fr(hi['valeur'])} "
                f"({nom_mois(hi['mois'])})"
                + (f", mois de moins de {SEUIL_JOURS_MOIS} journées exclus." if any(l["mince"] for l in lignes) else ".")
                if lo and hi else "")
    ou = f"section PAR MOIS, {NOM_FAB}/scenarios/rho_par_mois.csv"
    if croissance:
        a_lo, hauts = palier_archive(arch)                                    # « juillet-octobre 2025 » si plusieurs mois
        a_hi = max(hauts, key=arch.get)
        moins = 5 * round(100 * (1 - arch[a_lo] / arch[a_hi]) / 5)
        t_hi = nom_mois(a_hi) if len(hauts) == 1 else nom_trimestre(hauts)
        tri = rs.get("archive_trimestres") or {}
        # où se fait la hausse : du mois le plus bas au début du palier haut (le réseau ne grossit pas toute la période)
        forme = (f" (× {fr(tri['rapport'], 2)} du premier au dernier trimestre de la période"
                 + (f" ; l'essentiel de la hausse a lieu {de_mois(a_lo)} à {nom_mois(hauts[0])}" if a_lo < hauts[0] else "") + ")")
        puce = ("Réseau de récepteurs EN CROISSANCE pendant la période : l'archive quotidienne adsb.lol (toutes les "
                f"positions captées dans le monde) a une taille médiane de {texte_archive(arch)}{forme}. Le nombre de vols captés "
                "par mois reflète donc la COUVERTURE du moment, pas seulement le trafic, et D, T et les C_j, qui sont des "
                "SOMMES sur la période, donnent à chaque mois un poids proportionnel aux vols captés. Ordre de grandeur "
                "possible : si les vols captés au-dessus de l'Afrique ont suivi la taille de l'archive, "
                f"{nom_mois(a_lo)} pèse environ {moins} % de moins que {t_hi} à trafic égal. L'effet réel se MESURE dans ce "
                "paquet et peut être plus faible : un vol capté une seule fois, même hors d'Afrique, compte déjà dans N_FLT "
                "(sa trajectoire africaine est alors estimée), si bien que la croissance du réseau joue aussi, et parfois "
                "surtout, sur la part des km observés. "
                + (extremes + " " if extremes else "") + mesure
                + " Conséquences : les volumes (N_FLT, NCFIR, C_j, charges horaires) sont des minorants, surtout au début "
                "de la période, et la courbe mensuelle des vols captés ne se lit pas comme une saisonnalité ; ρ, rapport "
                "de deux sommes de D, n'est faussé que si la STRUCTURE des flux diffère entre mois bien et mal couverts, "
                f"ce que les tables par mois permettent de vérifier ({ou}).")
    else:
        puce = ("Poids des mois : D, T et les C_j sont des SOMMES sur la période ; chaque mois y pèse en proportion des "
                "vols CAPTÉS, qui dépendent du trafic et de la couverture ADS-B du moment (le réseau de récepteurs "
                "évolue). " + (extremes + " " if extremes else "") + mesure
                + " ρ, rapport de deux sommes de D, n'en dépend que si la STRUCTURE des flux change d'un mois à l'autre, "
                f"ce que les tables par mois permettent de vérifier ({ou}).")
    # tableau des mois
    avec_arch = sum(l.get("archive_gio_par_jour") is not None for l in lignes) >= 2   # une colonne presque vide n'aide pas
    ent = [("mois", "<"), ("journées", ">"), ("sans trou", ">"), ("N_FLT", ">"), ("vols/jour", ">"), ("km observés", ">"),
           ("NC (11)/jour", ">"), ("ρ_max", ">"), ("poids", ">")] + ([("archive Gio/j", ">")] if avec_arch else [])
    corps = []
    for l in lignes:
        a = l.get("archive_gio_par_jour")
        corps.append([l["mois"] + ("*" if l["mince"] else ""), f"{l['n_jours']}/{l['n_jours_calendaires']}",
                      str(l["n_jours_sans_trou"]), fr(l["N_FLT"]),
                      fr(l["vols_par_jour"]) if l["vols_par_jour"] is not None else "-",
                      pc(l["part_observee_km"]) if l["part_observee_km"] is not None else "-",
                      fr(l["NC_par_jour"]) if l["NC_par_jour"] is not None else "-",
                      fr(l["rho_max"], 3) if l["rho_max"] is not None else "-", fr(l["poids_jours_egaux"], 3)]
                     + ([fr(a, 2) if a is not None else "-"] if avec_arch else []))
    sec = [retour("D, T et les C_j des fichiers principaux sont des SOMMES sur la période : chaque mois y pèse en proportion "
                  "des vols captés ce mois-là. Mois = mois de la date de DÉBUT du vol (UTC, la règle d'appartenance au "
                  "jeu) ; journées = couvertes / dans la période du jeu ; vols/jour = vols de N_FLT par jour sur les "
                  "journées sans trou de la source ; km observés = part des km sur positions captées ; NC (11)/jour sur "
                  "les journées effectives (trous déduits) ; ρ_max = part de NC (11) portée par les paires de FIR "
                  "adjacentes, ce mois-là ; poids = poids_jours_egaux (plus bas)"
                  + (" ; archive = taille médiane de l'archive quotidienne adsb.lol ce mois-là (Gio par jour, toutes les "
                     "journées publiées, traitées ou non)." if avec_arch else ".")),
           "", tableau_fixe(ent, corps)]
    if any(l["mince"] for l in lignes):
        sec.append(f"  * mois couvert par moins de {SEUIL_JOURS_MOIS} journées : valeurs fragiles.")
    sec.append("")
    if mesure:
        sec.append(retour(mesure))
    if rs.get("fir"):
        sec.append(retour(f"Les {len(rs['fir'])} FIR les plus fréquentées, vols par jour du premier au dernier trimestre "
                          "(rapport ; part des km observée) : "
                          + " ; ".join(f"{x['code']} {fr(x['vols_par_jour_premier'])} → {fr(x['vols_par_jour_dernier'])} "
                                       f"(× {fr(x['rapport'], 2) if x['rapport'] is not None else '-'} ; "
                                       f"{pc(x['part_observee_premier'], 0) if x['part_observee_premier'] is not None else '-'} → "
                                       f"{pc(x['part_observee_dernier'], 0) if x['part_observee_dernier'] is not None else '-'})"
                                       for x in rs["fir"]) + "."))
    ctl = inst["fir"]["controles"].get("par_mois_sommes_egales_aux_totaux")
    sec += [
        f"Fichiers par mois (niveau FIR ; la somme des mois redonne exactement D, T, n_vols et C_j : {ouinon(ctl)}) :",
        "  par_mois.csv        ce tableau, plus n_jours_effectifs, km_total, km_croisiere, transferts_FIR_FIR et",
        "                      archive_gio_par_jour (vide si inconnue) ;",
        "  fir_par_mois.csv    une ligne par (mois, FIR) : n_vols, vols_par_jour, km_total, km_croisiere (C_j du mois),",
        "                      part_observee_km ;",
        "  D_fir_par_mois.csv  une ligne par paire de FIR de D > 0 : y, D, D_jours_egaux, puis D_AAAA-MM pour chaque mois ;",
        "  T_fir_par_mois.csv  une ligne par couple (de, vers) de T > 0, EXT / SOL / INC compris : T, T_jours_egaux, T_AAAA-MM.",
        "Les mêmes tables sont dans instance_fab.json : periode.par_mois (ce tableau), periode.reseau (trimestres, FIR",
        "principales, avertissement), fir.par_mois (D, T, C_j et n_vols de chaque mois, D_jours_egaux, C_km_croisiere_jours_egaux).",
        retour("Lecture « journées égales », PROPOSÉE et non appliquée (D_fir.csv, T_fir.csv, fir.csv et les matrices "
               "principales d'instance_fab.json restent les sommes brutes) : poids_jours_egaux = (journées effectives du "
               "mois / journées effectives de la période) × N_FLT / N_FLT du mois. D_jours_egaux = Σ_mois poids × D_mois est "
               "le D qu'on aurait si chaque journée couverte pesait autant, quel que soit le nombre de vols captés ce "
               "mois-là, à nombre total de vols inchangé (Σ_mois poids × N_FLT du mois = N_FLT). Elle efface l'inégalité de "
               "couverture ENTRE mois et, avec elle, la saisonnalité réelle (les deux ne se séparent pas dans ces "
               "données) ; elle ne corrige pas la couverture inégale ENTRE FIR. Les deux lectures encadrent la réalité : "
               "si ρ et les affectations changent peu de l'une à l'autre, et d'un mois à l'autre, le poids inégal des "
               f"mois ne pèse pas sur les conclusions. fab_heuristique.py fait ce calcul pour chaque scénario "
               f"({NOM_FAB}/scenarios/rho_par_mois.csv, section STABILITÉ PAR MOIS de LISEZMOI_SCENARIOS.txt)."),
    ]
    return puce, "\n".join(sec)


def majuscule(t):
    return t[:1].upper() + t[1:]


def retour(t, retrait="", premier=False, largeur=116):
    """Coupe un paragraphe généré à ~116 colonnes ; retrait des lignes suivantes (et de la première si premier)."""
    import textwrap
    t = t.replace(" :", "\u00a0:").replace(" ;", "\u00a0;").replace(" %", "\u00a0%").replace(" »", "\u00a0»")
    return textwrap.fill(t, largeur, initial_indent=retrait if premier else "", subsequent_indent=retrait,
                         break_long_words=False, break_on_hyphens=False)


def ouinon(b):
    return "oui" if b else "non"


def texte_croisiere(cr, n_jours):
    j = cr.get("journees") or {}
    nj = j.get("n_jours_calcules", 0)
    ign = cr.get("passages_non_vides_ignores", 0)
    if cr["methode"] == "repli_longueur_totale":
        t = (f"AUCUNE longueur de croisière calculée par la chaîne dans {NOM_FINAL}/ (colonne km_croisiere absente, ou remplie "
             "seulement sur des journées antérieures à la version 7"
             + (f" : {fr(ign)} valeurs partielles ignorées, venues des arcs de complétion et des passages fusionnés"
                if ign else "") + ").\n"
             "REPLI EXPLICITE : d_ij croisière = longueur totale dans la FIR, C_j = km totaux, heures de croisière = "
             "heures totales, D_fir_croisiere = D_fir.\nRelancer fab.py puis fab_heuristique.py après le retraitement v7 : "
             "la longueur calculée par la chaîne sera alors prise automatiquement.")
        return t
    ctl = cr.get("controle_km_afrique_croisiere")
    ctl_t = ""
    if ctl:
        sans = ctl.get("n_vols_sans_km_afrique_croisiere", 0)
        ctl_t = (f"\nContrôle sur {fr(ctl['n_vols'])} vols dont toutes les traversées portent une croisière"
                 + (f" ({fr(sans)} autres exclus : km_afrique_croisiere vide dans vols.parquet)" if sans else
                    " (aucun vol sans km_afrique_croisiere dans vols.parquet)")
                 + " : Σ_j d_ij croisière / km_afrique_croisiere "
                 f"(vols.parquet) = {fr(ctl['somme_d_ij_croisiere_sur_km_afrique_croisiere'], 3)} ; référence : Σ_j d_ij km / "
                 f"km_afrique = {fr(ctl['somme_d_ij_km_sur_km_afrique'], 3)}. Un écart entre ces deux rapports signalerait une "
                 "incohérence entre les passages et les vols de la chaîne.")
    rap = cr.get("rapport_croisiere_total_calcule")
    rap_t = f" Part de croisière dans la longueur totale : {pc(rap)}." if rap is not None else ""
    po = cr.get("part_observee_croisiere")
    bo = cr.get("part_observee_croisiere_bornes")
    if po is not None and bo:
        obs_t = (f"≈ {pc(po, 0)} de ces km de croisière reposent sur des positions captées (bornes "
                 f"{fr(100 * bo[0], 0)}-{pc(bo[1], 0)} : la répartition dans une traversée mixte n'est pas connue). La chaîne "
                 "donne pour chaque traversée ses km, ses km de croisière et la part de ses km couverte par des positions "
                 "captées, mais pas où la partie observée se place par rapport à la partie en croisière. Valeur centrale "
                 f"({pc(po)}) : part observée de chaque traversée appliquée uniformément à sa croisière ; borne basse "
                 f"({pc(bo[0])}) : seul le recouvrement obligé, max(0, km observés + km de croisière − km) par traversée "
                 "(toute la croisière d'une traversée entièrement observée, rien quand les deux parties peuvent être "
                 f"disjointes) ; borne haute ({pc(bo[1])}) : toute la partie observée de chaque traversée supposée en "
                 "croisière, plafonnée à sa croisière, min(km observés, km de croisière). ")
    elif po is not None:
        obs_t = (f"{pc(po)} de ces km de croisière reposent sur des positions captées (part observée de chaque traversée "
                 "appliquée uniformément à sa croisière). ")
    else:
        obs_t = ""
    conv = ("Ce n'est pas une mesure directe partout : " + obs_t
            + "Ailleurs l'altitude est estimée (conventions de la version 9 de la chaîne) : dans un trou de couverture "
            "comblé par un arc de grand cercle (plus de 120\u00a0s et au moins 25\u00a0km), elle est interpolée dans le temps entre les deux "
            "bords, puis relevée au besoin jusqu'à un profil de montée / descente à 3° (172\u00a0ft/km) depuis chaque bord, "
            "plafonné à l'altitude maximale observée du vol ; sur un arc complété jusqu'à l'aéroport de départ "
            "(d'arrivée), tout l'arc est hors croisière si le premier (dernier) point vu est sous le FL245 — l'avion monte "
            "encore (descend déjà) —, sinon les 150\u00a0km côté aéroport le sont ; un arc de recollage (deux morceaux d'un "
            "même vol réunis à travers un trou de plus de 120\u00a0s, à minuit ou dans la même journée) est hors croisière sur "
            "(24\u00a0500 − altitude du bord) / 172\u00a0km depuis chaque bord vu sous le FL245 (rien si l'altitude du bord est "
            "inconnue), en croisière ailleurs. Jusqu'à la version 8, le profil à 3° ne s'appliquait qu'aux trous de plus "
            "de 30\u00a0min et 600\u00a0km, un arc complété excluait toujours ses 150\u00a0km côté aéroport et un arc de recollage "
            "comptait entièrement en croisière.")
    if cr["methode"] in ("calculee", "mesuree"):   # « mesuree » : nom de la version 8 de fab.py
        return ("Longueur de croisière (au-dessus du FL245) calculée par la chaîne vols-afrique sur les "
                f"{nj} journées et 100 % des passages ; fab.py ne l'extrapole pas. " + conv + "\nd_ij (km_croisiere), "
                "C_j = Σ_i d_ij (fir.csv:km_croisiere, membre de gauche de (3), C_km_croisiere dans instance_fab.json), "
                "heures_croisiere et D_fir_croisiere.csv (une traversée n'y compte que si sa longueur de croisière est > 0) "
                "en dépendent." + rap_t + ctl_t
                + (f"\n{fr(ign)} valeurs de journées antérieures à la version 7 ignorées." if ign else ""))
    jm = j.get("jours_calcules") or []
    return (f"Longueur de croisière calculée par la chaîne (au-dessus du FL245, version 7 et suivantes) sur {nj} journées sur {n_jours}"
            + (f" (du {jm[0]} au {jm[-1]})" if jm else "")
            + f", soit {pc(cr['part_passages_calcules'])} des passages FIR, {pc(cr['part_km_calcules'])} des km et "
            f"{pc(cr['part_vols_journee_calculee'])} des vols. Une journée est retenue si au moins "
            f"{pc(j.get('seuil_part_non_vide', SEUIL_JOUR_CALCULE), 0)} de ses passages FIR portent un km_croisiere.\n"
            "Ailleurs, la croisière est EXTRAPOLÉE : km total × rapport croisière/total de la même FIR calculé sur les "
            "journées disponibles. " + conv + rap_t + " C_j (km_croisiere, C_km_croisiere) et D_fir_croisiere mêlent donc "
            "valeurs de la chaîne et extrapolation (pour une traversée extrapolée, D croisière compte toute traversée de "
            "longueur > 0, comme D). Colonne croisiere_extrapolee de d_ij (présente dans ce cas seulement) : vrai si la "
            "croisière de la ligne est extrapolée ; fir.csv:part_passages_croisiere_calculee = part des passages de la FIR "
            "dont la croisière vient de la chaîne."
            + (f"\n{fr(ign)} valeurs partielles des journées antérieures à la version 7 (arcs de complétion, passages "
               "fusionnés) sont ignorées." if ign else "") + ctl_t)


def texte_non_adjacents(c, niveau, unite):
    d = c.get("detail_non_adjacents", {})
    n = c["n_transferts_non_adjacents"]
    if n == 0:
        return f"transferts directs entre {niveau} : 0."
    paires = d.get("paires_referentiel_deux_sens", [])
    hors = d.get("n_impliquant_zones_hors_referentiel", 0)
    t = (f"transferts directs entre {niveau} : {fr(n)} ({pc(c['part_transferts_non_adjacents'], 2)} des "
         f"transferts {unite}→{unite}). Ce sont des franchissements par un coin ou par une bande étroite "
         f"{'d’une FIR' if unite == 'FIR' else 'd’un ' + unite} intermédiaire : le segment entre deux points consécutifs de "
         "la trace (positions captées ou points des arcs estimés) coupe cette zone sans y avoir de point, et aucun "
         "passage n'y est enregistré. Paires principales (deux "
         "sens) : " + ", ".join(f"{a}↔{b}\u00a0{fr(k)}" for a, b, k in paires[:6]) + ".")
    if hors:
        z = d.get("zones_hors_referentiel", [])
        t += (f" Seuls {fr(hors)} transferts impliquent {' et '.join(z) if len(z) <= 2 else ', '.join(z)}, présents "
              f"dans {NOM_FINAL}/ mais absents du référentiel courant (donc sans adjacence) ; ils disparaîtront quand "
              f"{NOM_FINAL}/ sera refait avec ce référentiel.")
    return t


def ecrire_lisezmoi(SORTIE, inst, nivF, nivS, rF, rS, vols, non_trouves):
    tF, tS = rF["tot"], rS["tot"]
    per = inst["periode"]
    cr_txt = texte_croisiere(tF["croisiere"], per["n_jours"])
    nT = tF["transferts_internes"]
    dc = tF["decomposition_transferts"]
    ar = dc["allers_retours_principaux"]
    rho_max = tF["rho_max_une_zone_par_FAB"]
    bl = tF["boucles_meme_aeroport"]
    ff = rF["fiche"]
    peu_obs = list(ff.loc[ff.part_observee_km.fillna(0) < 0.01, "code"])
    # FIR bien couvertes par les récepteurs ADS-B, d'après part_observee_km (pas une liste écrite à la main)
    po_f = ff.assign(po=ff.part_observee_km.fillna(0)).sort_values(["po", "j"], ascending=[False, True])
    bien = [f"{r.nom} {pc(r.po, 0)}" for r in po_f.itertuples() if r.po >= 0.10]
    moyen = [f"{r.nom} {pc(r.po, 0)}" for r in po_f.itertuples() if 0.01 <= r.po < 0.10]
    txt_couv = (f"Couverture ADS-B (part_observee_km = part des km sur positions captées) : {len(bien)} FIR sur {nivF.n} "
                "sont observées à 10 % des km ou plus" + (f" ({', '.join(bien)})" if bien else "")
                + (f", {len(moyen)} entre 1 et 10 % ({', '.join(moyen)})" if moyen else "")
                + " ; ailleurs les trajectoires sont ESTIMÉES (arc de grand cercle entre positions captées, ou complétées "
                "jusqu'à l'aéroport connu).")
    if bl["principales"]:
        ex_b = " ; ".join(f"{b['code']}\u00a0{fr(b['n'])} {b['aeroport']}→{b['aeroport']} (médiane {fr(b['duree_mediane_min'], 1)} min, "
                          f"{fr(b['km_median'], 1)} km)" for b in bl["principales"][:3])
    else:
        ex_b = "aucune"
    if bl["n_moins_5_min"]:
        txt_b5 = (f"{fr(bl['n_moins_5_min'])} durent moins de 5 min : probablement des artefacts (avion au sol ou tour de piste "
                  "capté comme un vol). Jusqu'à sa version 8, la consolidation n'écartait que les boucles de moins de "
                  "5 min dont le départ ou l'arrivée est observé : celles-ci ont leurs deux extrémités déduites (rotation, "
                  "base de routes, aéroport le plus proche) ; la version 9 les écarte toutes")
    else:
        txt_b5 = "aucune ne dure moins de 5 min (ces boucles-artefacts sont écartées par la consolidation)"
    ctrl = rF["controles"]
    h = inst["hors_N_FLT"]
    ph = h.get("pays_hors_fir_principaux") or []
    if len(ph) == 1 and h.get("n_pays_hors_fir", 1) == 1:
        txt_ph = f" (uniquement {ph[0][0]})"
    elif ph:
        txt_ph = " (surtout " + ", ".join(f"{k} {fr(n)}" for k, n in ph) + ")"
    else:
        txt_ph = ""
    n_rien, n_rien_eu = h.get("sans_km_ni_aeroport_africain", 0), h.get("sans_km_ni_aeroport_africain_eu_afrique", 0)
    n_eff = jours_effectifs(per["n_jours"], per.get("trous_source"))
    txt_hors = (f"(le fichier {NOM_FINAL}/vols.parquet compte {fr(inst['N_vols_fichier'])} vols. Les "
                f"{fr(inst['N_vols_fichier'] - inst['N_FLT'])} autres : "
                f"{fr(h['traversees_fir_de_longueur_nulle'])} qui n'ont que des traversées de FIR de longueur nulle, "
                f"{fr(h['sans_espace_africain'])} départs ou arrivées d'un aéroport africain sans aucun km dans l'espace "
                "africain (gardés pour leur aéroport, km_afrique = 0), "
                f"{fr(h['pays_africain_hors_fir'])} qui ne touchent qu'un territoire africain hors des {nivF.n} FIR{txt_ph}, "
                f"{fr(n_rien)} sans km dans l'espace africain ni aéroport africain"
                + (f", dont {fr(n_rien_eu)} de la catégorie eu_afrique : Canaries, Madère, Ceuta, Melilla" if n_rien_eu else "")
                + ").")
    etat = etat_periode(per)
    complete = etat == "complete" and per.get("n_jours_periode", 0) >= 365
    civ = per.get("annee_civile")
    if complete:   # période d'un an entièrement couverte : seuls les trous de la source restent à corriger
        txt_an_nc = (f", soit ≈ {approx3(tF['NC_formule_11'] * 365 / n_eff)} après correction des trous de la source "
                     f"(× 365/{fr(n_eff, 2)})" if abs(365 / n_eff - 1) >= 0.0005 else "")
    elif etat == "quasi":
        txt_an_nc = (f", soit ≈ {approx3(tF['NC_formule_11'] * 365 / n_eff)} par an (× 365/{fr(n_eff, 2)} : journées non "
                     "couvertes et trous de la source, correction mineure)")
    else:
        txt_an_nc = (f", soit ≈ {approx3(tF['NC_formule_11'] * 365 / n_eff)} par an (× 365/{fr(n_eff, 2)}, ordre de grandeur : "
                     "voir PÉRIODE)" if n_eff < 365 else "")
    txt_nc = (f"NCFIR (11) = Σ_j Σ_(j'≠j) D_jj' = {fr(tF['NC_formule_11'])} (paires ordonnées ; "
              f"{fr(tF['NC_paires_non_ordonnees'])} paires non ordonnées)"
              + (f" sur l'année {civ} entière" if complete and civ else "") + txt_an_nc + ".")
    # Comparaison aux chiffres annuels de l'article : un jeu « année civile » a la même fenêtre que lui
    if civ:
        txt_art = ("Comparaison : l'article porte sur une année de trafic (2023) ; ce jeu porte lui aussi sur une année "
                   f"civile ({civ}) : c'est le plus directement comparable"
                   + ("" if etat != "partielle" else
                      f", une fois ses {fr(per['n_jours_periode'])} journées couvertes ({fr(per['n_jours'])} le sont : la "
                      "valeur « par an » ci-dessus est une extrapolation)")
                   + ". Restent trois écarts : l'année ; le périmètre (tous les vols captés ici, les 30 principales routes "
                   f"dans l'article) et le découpage ({nivF.n} FIR contre 45) ; la couverture ADS-B, partielle"
                   + (" et croissante pendant l'année" if (per.get("reseau") or {}).get("croissance_connue") else "")
                   + " (voir LIMITES), qui fait de nos totaux des minorants du trafic réel.")
    else:
        txt_art = ""
    puce_reseau, section_mois = texte_reseau(inst)
    pref_jeu = f"VOLS_JEU={inst['jeu']} " if inst.get("jeu") else ""
    esc = tF.get("frontiere_escalier_sur_polygone")
    txt_esc = (f" ≈ {fr(esc['mediane'], 2)} fois la longueur de la frontière commune des polygones VATSpy (médiane sur "
               f"{esc['n_paires']} paires de plus de {fr(esc['seuil_km'])} km dont aucun polygone ne chevauche un voisin ; "
               f"quartiles {fr(esc['q1'], 2)} et {fr(esc['q3'], 2)})" if esc else "")
    txt_periode, txt_per_court = texte_periode(inst)
    hm = lambda x: f"{x // 3600:02d}:{x % 3600 // 60:02d}"
    tr = per.get("trous_source") or {}
    txt_trous = ("Moyennes et entrées horaires calculées HORS trous de la source (archive adsb.lol incomplète : avions "
                 "en vol sous la moitié de leur médiane à la même heure, 20 min au moins) : "
                 + "; ".join(f"{j} " + ", ".join(f"{hm(d)}-{hm(f)}" for d, f in x["trous"]) for j, x in sorted(tr.items()))
                 + " (UTC)." if tr else "Aucun trou de la source détecté : moyennes horaires sur toutes les journées.")
    txt = f"""PAQUET DE DONNÉES « FAB » — affectation des FIR africaines à des blocs fonctionnels d'espace aérien
=====================================================================================================

Article : Zombré, Olanweraju, Krykhtine, Mora-Camino, « Designing extended air traffic control areas » (SBPO).
Données : vols-afrique (positions ADS-B adsb.lol, licence ODbL 1.0), produit par fab.py le {inst['genere_le']}.

{retour("PÉRIODE COUVERTE : " + txt_periode, ' ' * 18)}

CORRESPONDANCE AVEC LES NOTATIONS DE L'ARTICLE
----------------------------------------------
N_FLT   = {fr(inst['N_FLT'])} vols ayant au moins une traversée (longueur > 0) d'une FIR africaine
{retour(txt_hors, ' ' * 10, premier=True)}
N_FIR   = {nivF.n} FIR (article : 45). Les 40 FIR « AFI » de VATSpy regroupées par build_ref.py ; cinq découpages
          VATSpy y sont des SECTEURS de leur FIR : Lagos DNMM (dans Kano DNKK), Agadir GMAC (dans Casablanca GMMM),
          Maputo FQMA (dans Beira FQBE), Accra Océanique DGAO (dans Accra DGAC), Canarias Océanique GCCO (dans GCCC).
j       = colonne « j » (1..{nivF.n}) dans l'ordre de ref/meta.json ; toutes les matrices sont dans cet ordre,
          avec les codes OACI en en-têtes de lignes et de colonnes.
A_j     = fir.csv:A_km2 — aire sur la sphère (R = {fr(R_TERRE, 4)} km) de la partition de la grille 0,025° de build_ref.py
          (chaque cellule dans une seule FIR ; cellule = R² dλ (sin φ2 − sin φ1)), plus la partie du polygone située
          hors du domaine de la grille (A_km2_hors_grille : FAJO, Johannesburg Océanique, descend jusqu'au pôle Sud
          alors que la grille s'arrête à 72° S). A_km2_polygone = aire exacte du polygone VATSpy (ref/contours.json,
          côtés droits en longitude/latitude) : plus grande quand les polygones VATSpy se chevauchent
          (polygone_chevauche = vrai ; Khartoum recouvre Juba, Dar es Salaam recouvre Bujumbura et Kigali).
y_jj'   = adjacence_fir.csv (0/1) : 1 si deux cellules de la grille des FIR se touchent (8-voisinage, coins
          compris). fir_frontieres.csv donne pour chaque paire adjacente frontiere_km, la somme des côtés de cellules
{retour("de la grille partagés (km) : une longueur « en escalier »" + txt_esc + ", à prendre pour comparer les paires "
        "entre elles, pas comme longueur géographique (même construction pour frontiere_hors_km et le niveau secteur) ; "
        f"contact_ponctuel = vrai si < {fr(CONTACT_PONCTUEL_KM)} km (contact par un coin : y = 1 quand même).", ' ' * 10, premier=True)}
d_ij    = d_ij.parquet / d_ij.csv.gz : une ligne par (vol i, FIR j) — vol_id, j, code, km (longueur totale dans la FIR,
          observée + estimée), km_croisiere (longueur de croisière d_ij, voir CROISIÈRE), heures, heures_croisiere (au
          prorata des km), part_observee (part des km couverte par des positions réelles), entree / sortie (epoch UTC,
          première entrée et dernière sortie), n_passages = nombre de lignes de passages de la chaîne pour ce vol et
          cette FIR, FRAGMENTS CONTIGUS COMPRIS (une traversée coupée par une interruption de ≤ {SEUIL_CONTIGU_S} s compte
          deux fois ; une FIR peut aussi être retraversée) : ce n'est pas n_traversées de la décomposition des
          transferts ci-dessous, où ces fragments sont fusionnés. La colonne km_croisiere_mesure des versions
          précédentes (identique à km_croisiere) est supprimée.
Σ_i d_ij = fir.csv:km_croisiere — membre de gauche de la contrainte de capacité (3). km_total = longueur totale.
D_jj'   = D_fir.csv : nombre de vols DISTINCTS ayant traversé la FIR j ET la FIR j' (j ≠ j', adjacentes ou non),
          symétrique, diagonale nulle (le nombre de vols de chaque FIR est fir.csv:n_vols).
          D_fir_croisiere.csv : idem en ne comptant une traversée que si sa longueur de croisière est > 0.
NFLI_j  = deux définitions (l'article ne précise pas) :
          NFLI_sequence  : vols dont la séquence de FIR africaines ne contient QUE la FIR j ;
          NFLI_aeroports : vols dont l'aéroport de départ ET l'aéroport d'arrivée sont dans la FIR j.
          ⚠ NFLI_aeroports compte aussi les BOUCLES sur un même aéroport (départ = arrivée) : {fr(bl['n_dans_zones'])} vols
          dans les FIR africaines ({fr(bl['n_vols_fichier'])} dans tout vols.parquet), colonne NFLI_aeroports_boucles.
{retour('Principales : ' + ex_b + '.', ' ' * 10, premier=True)}
{retour(majuscule(txt_b5) + '.', ' ' * 10, premier=True)}
          NFLI_aeroports − NFLI_aeroports_boucles = vols entre deux aéroports DISTINCTS de la même FIR.
L       = paires interdites : non fournies ici (choix de scénario, voir fab_heuristique.py).
C_k^max, A_k^max : non donnés par l'article (choix de scénario, voir fab_heuristique.py).

FORMULE (11) ET TRANSFERTS RÉELS (T)
------------------------------------
{retour(txt_nc)}
Article : ≈ 9 600 000 en 2023 (sur un an et sur les 30 principales routes seulement).{chr(10) + retour(txt_art) if txt_art else ''}

T_fir.csv = transferts DIRECTS : nombre de fois où un vol passe de la FIR j (ligne) à la FIR j' (colonne)
immédiatement (passages consécutifs triés par heure, interruption ≤ {SEUIL_CONTIGU_S} s). Lignes/colonnes supplémentaires :
  EXT = espace aérien non africain (le vol en vient ou y va ; une sortie puis une rentrée compte j→EXT puis EXT→j') ;
  SOL = décollage depuis / atterrissage sur un aéroport situé dans la FIR (pas un passage de main en route) ;
  INC = début ou fin de trace dans la FIR sans aéroport connu compatible (couverture ADS-B lacunaire).
Deux passages consécutifs dans la même FIR séparés de ≤ {SEUIL_CONTIGU_S} s sont fusionnés (diagonale de T = 0).
  Transferts FIR→FIR (passages de main entre centres africains) : {fr(nT)}
  Entrées depuis EXT : {fr(tF['transferts_entrees_EXT'])}   Sorties vers EXT : {fr(tF['transferts_sorties_EXT'])}
  Décollages SOL : {fr(tF['decollages_SOL'])}   Atterrissages SOL : {fr(tF['atterrissages_SOL'])}
  Débuts INC : {fr(tF['debuts_INC'])}   Fins INC : {fr(tF['fins_INC'])}

Passages de main d'un vol : si sa séquence compte n_traversées traversées de FIR africaines (fragments contigus dans
une même FIR fusionnés : ce n'est pas la colonne n_passages de d_ij), il subit n_traversées − 1 passages de main,
sorties d'Afrique exclues (une sortie de l'espace africain suivie d'une rentrée compte j→EXT puis EXT→j', pas j→j').
Ce n'est pas « n − 1 » avec n = nombre de FIR DISTINCTES traversées :
  Σ_vols (n_FIR distinctes − 1)                                   = {fr(dc['somme_n_zones_distinctes_moins_1'])}
  + FIR retraversées (n_traversées > n_FIR distinctes)            = {fr(dc['retraversees'])}
      dont allers-retours directs j→j'→j : {fr(dc['allers_retours_directs'])} ({', '.join(f'{a}↔{b} {fr(k)}' for a, b, k in ar[:4])})
  − sorties d'Afrique suivies d'une rentrée (sur {fr(dc['vols_avec_sortie_rentree'])} vols) = {fr(dc['sorties_rentrees'])}
  = transferts FIR→FIR                                            = {fr(dc['transferts_zone_zone'])}

Différence avec (11) : un vol qui traverse n FIR africaines DISTINCTES contribue n(n − 1) termes à (11) (toutes les
paires ordonnées de FIR traversées, adjacentes ou non). (11) croît donc comme le carré de la longueur des routes et
ne compte pas des franchissements de frontière ; T, lui, compte exactement les franchissements. De même, NCFAB (12)
additionne D_jj' sur les paires de FIR ADJACENTES situées dans deux FAB différents : un vol qui traverse j puis k
puis j' (avec j et j' adjacentes) y compte même s'il ne passe jamais directement de j à j'. Le pendant physique de
(12) est Σ T_jj' sur les paires de FIR de FAB différents.

Plage de ρ (13) = NCFAB / NCFIR : ρ ∈ [0, 1] par construction, mais sur ces données ρ ne peut pas dépasser
{fr(rho_max, 3)} : même avec une FIR par FAB, NCFAB = Σ des D_jj' sur les paires ADJACENTES = {fr(rho_max, 3)} × NCFIR ;
les {pc(1 - rho_max)} restants de NCFIR relient des FIR non adjacentes et n'entrent jamais dans (12). Cette plage
bornée explique en partie pourquoi nos ρ sont plus bas que ceux de l'article (dont la borne n'est pas publiée).

CROISIÈRE
---------
{chr(10).join(retour(x) for x in cr_txt.split(chr(10)))}

PAR MOIS : POIDS DES MOIS DANS D, T ET C_j
------------------------------------------
{section_mois}

AUTRES FICHIERS
---------------
fir.csv          une ligne par FIR : j, code, nom, au_referentiel, A_km2, A_km2_grille, A_km2_hors_grille,
                 A_km2_polygone, polygone_chevauche, n_vols (vols distincts), n_passages (lignes de passages, fragments
                 contigus compris, comme dans d_ij), NFLI_sequence, NFLI_aeroports, NFLI_aeroports_boucles, km_total,
                 km_croisiere, part_passages_croisiere_calculee (part des passages dont la croisière vient de la chaîne ;
                 1 = rien d'extrapolé par fab.py ; ex-part_croisiere_mesuree), heures_total, heures_croisiere,
                 part_observee_km (part des km sur positions captées), part_estimee_km (= 1 − part_observee_km : km sur
                 positions estimées, trous comblés par grand cercle, arcs complétés ou de recollage), km_moyen_par_vol,
                 n_voisins, frontiere_hors_km (frontière en escalier avec l'espace non africain), vols_simultanes_moy
                 (moyenne sur la période HORS trous de la source) / vols_simultanes_max (maximum sur toute la période),
                 échantillonnés toutes les {PAS_CHARGE_S // 60} min, instant_max_utc, heure_pointe_utc,
                 transferts_entrants / _sortants (T, EXT compris, SOL et INC exclus), decollages_sol, atterrissages_sol,
                 n_aeroports_actifs, mouvements_aeroports, aeroports (les {N_AEROPORTS_FICHE} premiers « code (mouvements) »),
                 charge_moy_hHH / charge_max_hHH : vols simultanément présents, moyenne et maximum par heure UTC,
                 entrees_moy_hHH : entrées moyennes par heure UTC (débuts de passage, fusions exclues).
charge_horaire_fir.csv   le même profil horaire en format long (code, heure_utc, moyenne, max, entrées).
{retour(txt_trous, ' ' * 25, premier=True)}
hubs.csv         aéroports classés par mouvements (départs + arrivées dans {NOM_FINAL}/vols.parquet, aéroports identifiés
                 seulement) avec leur FIR et leur secteur (position de l'aéroport dans la grille) ; rang_afrique =
                 rang parmi les aéroports situés dans une FIR africaine ; rang_fir_distincte = rang de l'aéroport
                 s'il est le premier de sa FIR (amorces de l'heuristique), 0 sinon.
instance_fab.json  tout ce qu'il faut à l'optimisation : listes, A, C (km de croisière et totaux), y, longueurs de
                 frontière, D, D croisière, T, NFLI, hubs, totaux et contrôles (dont la couverture de la croisière, la
                 décomposition des transferts et ρ maximal), pour les FIR et pour les secteurs.
                 jeu, jeu_libelle = jeu de données du paquet ; periode = journées couvertes (n_jours, premier_jour,
                 dernier_jour, jours_absents, trous_source) ET période visée par le jeu (debut, fin, n_jours_periode,
                 annee_civile, jours_manquants, complete, part_couverte) ; periode.par_mois, periode.reseau et
                 fir.par_mois : voir PAR MOIS.
par_mois.csv, fir_par_mois.csv, D_fir_par_mois.csv, T_fir_par_mois.csv   voir PAR MOIS.

NIVEAU SECTEUR (secteur.csv, adjacence_secteur.csv, secteur_frontieres.csv, D_secteur.csv, D_secteur_croisiere.csv,
T_secteur.csv, charge_horaire_secteur.csv, d_ij_secteur.parquet/.csv.gz) : mêmes définitions, pour {nivS.n} secteurs.
  ⚠ Les secteurs ne couvrent QUE les 10 FIR subdivisées (DAAA, DGAC, DNKK, DTTC, FACA, FAJA, FQBE, GCCC, GMMM, HECC),
  et pas entièrement DGAC, DNKK et FQBE. Dans T_secteur, EXT = hors secteurs (FIR non subdivisée OU espace non
  africain). NC(11) secteurs = {fr(tS['NC_formule_11'])} ; transferts secteur→secteur = {fr(tS['transferts_internes'])}.
{('  Secteurs présents dans les données mais absents du référentiel courant (ni aire ni adjacence) : '
  + ', '.join(nivS.absents_ref) + ".") if nivS.absents_ref else ''}

LIMITES
-------
* {retour(txt_couv, '  ')}
  {len(peu_obs)} FIR sur {nivF.n} sont observées à moins de 1 % des km (part_observee_km) : leurs D et T
  reposent presque entièrement sur des arcs estimés ({', '.join(peu_obs)}).
  Les vols jamais captés et sans route connue manquent : le trafic du centre de l'Afrique est sous-estimé et les hubs
  bien couverts sont favorisés.
* Arcs estimés : un arc de grand cercle n'est pas la route ATS réelle ; les D et T entre FIR voisines peuvent en
  être déplacés (part_estimee_km = 1 − part_observee_km donne la part des km sur positions estimées).
* FIR VATSpy : approximation communautaire des limites OACI ; 40 FIR ici contre 45 dans l'article.
* Aéroports : départ/arrivée connus pour une partie des vols seulement (voir *_source dans vols.parquet) ; NFLI_aeroports
  et les mouvements des hubs sont donc des minorants. Codes d'aéroport des vols absents de ref/aeroports.csv (donc sans
  FIR ni rang dans hubs.csv) : {', '.join(f"{c} ({fr(n)} mouvements)" for c, n in non_trouves) or 'aucun'}.
* {retour('Période : ' + txt_per_court + '.', '  ')}
* {retour(puce_reseau, '  ')}
* {retour(majuscule(texte_non_adjacents(ctrl, 'FIR non adjacentes', 'FIR')), '  ')}
* Une trace qui longe une frontière avec l'espace non africain peut y sortir et rentrer plusieurs fois (j→EXT→j).

CONTRÔLES
---------
Niveau FIR : D symétrique : {ouinon(ctrl['D_symetrique'])} ; diagonale nulle : {ouinon(ctrl['D_diagonale_nulle'])} ;
y symétrique : {ouinon(ctrl['y_symetrique'])} ; FIR sans voisin : {', '.join(ctrl['zones_sans_voisin']) or 'aucune'} ;
écarts aire du polygone / A_j > 1 % : {', '.join(f'{k} {"+" if v >= 0 else "−"}{fr(abs(v), 1)} %' for k, v in ctrl['ecart_aire_polygone_partition_pct'].items()) or 'aucun'}.
{retour('Niveau secteur : ' + texte_non_adjacents(rS['controles'], 'secteurs non adjacents', 'secteur'))}
Secteurs sans voisin : {', '.join(rS['controles']['zones_sans_voisin']) or 'aucun'}.

RÉGÉNÉRER
---------
  cd ~/Claude\\ Clode/vols-afrique
  {pref_jeu}nice -n 10 .venv/bin/python fab.py              # ce paquet (lecture seule de {NOM_FINAL}/ et ref/)
  {pref_jeu}nice -n 10 .venv/bin/python fab_heuristique.py  # scénarios de l'article, cartes, {NOM_FAB}/scenarios/
"""
    (SORTIE / "LISEZMOI_FAB.txt").write_text(txt)


if __name__ == "__main__":
    main()
