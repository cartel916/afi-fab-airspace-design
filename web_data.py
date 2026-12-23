"""Prépare les données de la page interactive du jeu choisi par VOLS_JEU (voir jeu.py) : web/data/ pour le jeu
d'origine, web-2025/data/ pour l'année civile 2025. La page elle-même (web/index.html) est la même pour tous les jeux :
son titre, sa période et sa note de lecture viennent de l'index.

  index.txt         jeu, titre, période, jours disponibles, dictionnaires (FIR, pays, aéroports, compagnies),
                    contours, statistiques, scénarios FAB
  j-<date>.txt      trajectoires d'une journée + attributs des vols
  densite.txt       densité de passages sur la période (3 couches : tous, observés, survols purs)

Journées publiées : celles du jeu, c'est-à-dire les journées consolidées dans final/stats.json (clé « jours »), toutes
dans la période. Les journées de marge (veille et lendemain de la période, lues par consolider.py pour le recollage de
minuit) et celles d'un autre jeu présentes dans sortie/ ne sont pas publiées : un vol parti le dernier jour et posé le
lendemain est compté en entier, mais tracé jusqu'à minuit seulement.

À côté de data/ (donc hors publication) : lots.json, le découpage des fichiers en lots de publication.

Chaque fichier est compressé (gzip) puis encodé en base64.
Format d'une journée (après décodage), petit-boutiste :
  "VAF3" | uint32 longueur JSON | JSON {date, t0, n, np, a:{colonnes}}
  uint16 longueurs[n] | x[np] | y[np] | t[np], chaque tableau uint16 écrit en deux plans d'octets (tous les
  octets de poids faible, puis tous ceux de poids fort : gzip compresse mieux les plans de poids fort, surtout nuls)
  x, y : lon/lat quantifiées sur le monde (int16), codées en écarts successifs (le premier point de chaque vol en
         absolu), arithmétique modulo 2^16 ; t : (secondes depuis minuit UTC // 4) << 1 | estimé, aussi en écarts.
  Colonne v : identifiant du vol consolidé, seulement pour un vol recollé (coupé à minuit ou dans la journée ;
         sinon 0) : la page s'en sert pour suivre le même vol d'un jour au suivant.

UNE entrée par vol consolidé et par journée : n est le nombre de vols DISTINCTS tracés ce jour-là. Un vol que la
consolidation a recollé à l'intérieur d'une même journée (trace coupée par un trou, un saut de position…) a plusieurs
morceaux dans carte.bin ; ils sont mis bout à bout et leur raccord est tracé en estimé (voir assembler()). Jusqu'à la
v9, chaque morceau faisait une entrée : compteurs du jour, barres par FIR, compagnies et recherche comptaient ces
vols deux ou trois fois (+2,6 % sur octobre 2025 – septembre 2026, +4,4 % sur la fin décembre 2025).
"""
import calendar
import base64
import gzip
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import pandas as pd

import jeu
import lisezmoi

ICI = Path(__file__).resolve().parent
SORTIE = Path(os.environ.get("VOLS_SORTIE", ICI / "sortie"))
FINAL = jeu.FINAL                                     # final/ ou final-2025/ selon VOLS_JEU (VOLS_FINAL prioritaire)
FAB = jeu.FAB                                         # paquet FAB du même jeu (scénarios affichés sur la page)
REF = Path(os.environ.get("VOLS_REF", ICI / "ref"))  # VOLS_REF : référentiel de test
PAGE = jeu.WEB                                        # web/ ou web-2025/ (VOLS_WEB prioritaire) : la page et ses données
WEB = PAGE / "data"
META = json.loads((REF / "meta.json").read_text())
CATS = ["interieur", "intra", "depart", "arrivee", "survol", "eu_afrique", "indetermine"]
SRC = {"observe": 0, "base_routes": 1, "rotation": 3, "proche": 4, "bas-sans-aeroport": 5}  # 2 = inconnu
SOURCES_COMPLETION = ("rotation", "base_routes", "proche")
VITESSE_ESTIMEE_KMH = 800.0


def txt(x):
    return x if isinstance(x, str) else ""


# Seconde simplification spatio-temporelle (~4 km) : l'année tient dans la page publiée. À 0,05° une journée pèse
# 0,45 à 0,7 Mo (≈ 105 octets et 13,5 points par vol), une année ≈ 190 à 210 Mo pour 256 Mo permis.
# Levier FAIBLE si une période venait à déborder (mesuré le 05/10/2026 sur 6 journées de janvier 2025 à août 2026) :
# 0,06° → −3 % ; 0,07° → −5 % ; 0,08° → −7 % ; 0,10° → −10 % (un quart du fichier est l'en-tête des attributs, que
# la tolérance ne touche pas). 0,07° est le réglage le moins destructeur qui rende quelque chose (~10 Mo par an).
# ATTENTION : rapport.py lit cette constante dans le texte de ce fichier (arbre syntaxique, littéral seulement) :
# elle doit rester un nombre écrit en clair. La variable de mise au point passe donc par TOL_PAGE, à part.
TOL_PAGE_DEG = 0.05
TOL_PAGE = float(os.environ.get("VOLS_TOL_PAGE") or TOL_PAGE_DEG)   # VOLS_TOL_PAGE : mesure du volume seulement
# Limites de publication de la page : 256 Mo et 511 fichiers en tout, 64 Mo et 255 fichiers par envoi. Les lots
# proposés (lots.json) gardent une marge : 55 Mo et 250 fichiers.
PAGE_MAX_MO, PAGE_MAX_FICHIERS = 256.0, 511
LOT_MAX_MO, LOT_MAX_FICHIERS = 55.0, 250


def rdp_st(x, y, t, tol):
    """Douglas-Peucker spatio-temporel (écart au point interpolé dans le temps)."""
    n = len(x)
    garde = np.zeros(n, dtype=bool)
    if n <= 2:
        garde[:] = True
        return garde
    garde[0] = garde[-1] = True
    pile = [(0, n - 1)]
    while pile:
        a, b = pile.pop()
        if b - a < 2:
            continue
        u = (t[a + 1:b] - t[a]) / max(t[b] - t[a], 1e-9)
        d = np.hypot(x[a + 1:b] - (x[a] + u * (x[b] - x[a])), y[a + 1:b] - (y[a] + u * (y[b] - y[a])))
        k = int(np.argmax(d))
        if d[k] > tol:
            m = a + 1 + k
            garde[m] = True
            pile.append((a, m)); pile.append((m, b))
    return garde


def arc(la1, lo1, la2, lo2, pas_km=300.0):
    """Points du grand cercle entre deux positions (extrémités comprises)."""
    p1, l1, p2, l2 = np.radians([la1, lo1, la2, lo2])
    v1 = np.array([np.cos(p1) * np.cos(l1), np.cos(p1) * np.sin(l1), np.sin(p1)])
    v2 = np.array([np.cos(p2) * np.cos(l2), np.cos(p2) * np.sin(l2), np.sin(p2)])
    om = np.arccos(np.clip(v1 @ v2, -1, 1))
    n = max(2, int(om * 6371 / pas_km) + 2)
    f = np.linspace(0, 1, n)
    V = np.outer(1 - f, v1) + np.outer(f, v2) if om < 1e-9 else \
        (np.sin((1 - f) * om) / np.sin(om))[:, None] * v1 + (np.sin(f * om) / np.sin(om))[:, None] * v2
    return np.degrees(np.arcsin(np.clip(V[:, 2], -1, 1))), np.degrees(np.arctan2(V[:, 1], V[:, 0])), om * 6371


def assembler(lon, lat, tabs, est, morceaux):
    """Trajectoire d'un vol dans une journée, à partir de ses morceaux [(début, longueur)] dans les tableaux de
    carte.bin : mis bout à bout dans l'ordre du temps. Le raccord entre deux morceaux (le trou que la consolidation
    a recollé) suit l'arc de grand cercle, en points ESTIMÉS répartis régulièrement dans le temps. Ses deux bouts
    répètent le dernier point d'un morceau et le premier du suivant : les segments observés qui bordent le raccord
    restent ainsi observés (pour la page, un segment est estimé dès que l'un de ses deux points l'est).
    Rend (lon, lat, temps, estimé) ; un seul morceau : ses points, inchangés."""
    morceaux = sorted(morceaux, key=lambda m: (tabs[m[0]], m[0]))
    P_lo, P_la, P_t, P_e = [], [], [], []
    for n_m, (s, k) in enumerate(morceaux):
        if n_m:
            t_avant = P_t[-1][-1]
            ala, alo, _ = arc(P_la[-1][-1], P_lo[-1][-1], lat[s], lon[s])
            P_lo.append(alo); P_la.append(ala); P_e.append(np.ones(len(ala), bool))
            P_t.append(np.linspace(t_avant, max(t_avant, tabs[s]), len(ala)))
        sl = slice(s, s + k)
        P_lo.append(lon[sl]); P_la.append(lat[sl]); P_t.append(tabs[sl]); P_e.append(est[sl])
    if len(morceaux) == 1:
        return P_lo[0], P_la[0], P_t[0], P_e[0]
    lo_v, la_v, t_v, e_v = (np.concatenate(x) for x in (P_lo, P_la, P_t, P_e))
    # Deux morceaux qui se recouvriraient dans le temps (jamais vu sur 40 journées de 2025) : le temps ne recule pas.
    return lo_v, la_v, np.maximum.accumulate(t_v), e_v


D_RES = 0.1
# Positions de la page quantifiées sur le monde entier (les trajectoires sortent de l'Afrique).
QLON0, QLAT0, QLON1, QLAT1 = -180.0, -85.0, 180.0, 85.0


def ecrire_b64(chemin, octets, niveau=9, toujours=False):
    """gzip puis base64 : les pages publiées ne servent que des types texte/image, pas de binaire brut.
    La date du gzip est figée (mtime=0) : mêmes données, mêmes octets. Un fichier inchangé n'est donc pas réécrit
    (sa date reste, rclone ne le renvoie pas sur le Drive) ; rend vrai si le fichier a été écrit."""
    nouveau = base64.b64encode(gzip.compress(octets, niveau, mtime=0))
    if not toujours and chemin.exists() and chemin.read_bytes() == nouveau:
        return False
    chemin.write_bytes(nouveau)
    return True


def lire_carte(f):
    b = f.read_bytes()
    n = struct.unpack_from("<I", b, 0)[0]
    h = json.loads(b[4:4 + n])
    if h.get("version", 1) < 2:
        return None
    off = 4 + n
    off += (4 - off % 4) % 4
    np_ = sum(v[2] for v in h["vols"])
    x = np.frombuffer(b, dtype="<i2", count=np_, offset=off)
    y = np.frombuffer(b, dtype="<i2", count=np_, offset=off + 2 * np_)
    t = np.frombuffer(b, dtype="<u2", count=np_, offset=off + 4 * np_)
    lon0, lat0, lon1, lat1 = h["cadre"]
    lon = lon0 + (x.astype(np.float64) + 32768) / 65535 * (lon1 - lon0)
    lat = lat0 + (y.astype(np.float64) + 32768) / 65535 * (lat1 - lat0)
    if h.get("version", 1) >= 3:   # temps = (secondes depuis minuit UTC // 4) << 1 | estimé
        tabs = h["jour0"] + 4 * (t.astype(np.int64) >> 1)
    else:                            # versions 1-2 : pas de 2 s, bit de poids faible écrasé par le drapeau
        tabs = h["jour0"] + 2 * (t.astype(np.int64) & ~1)
    est = (t & 1).astype(bool)
    return h, lon, lat, tabs, est


def delta16(a, debuts):
    a = a.astype(np.int64)
    d = np.empty_like(a)
    d[0] = a[0]
    d[1:] = a[1:] - a[:-1]
    d[debuts[:-1][debuts[:-1] < len(a)]] = a[debuts[:-1][debuts[:-1] < len(a)]]
    return (d & 0xFFFF).astype(np.uint16)


def scenarios_fab():
    """Scénarios FAB (papier SBPO) pour la page : affectation FIR -> FAB, hubs, ρ et part des transferts entre
    FAB, recalculés ici à partir des matrices D, y et T du paquet FAB du jeu (fab/ ou fab-2025/ ; même définition
    que fab_heuristique.py)."""
    dossier = FAB / "scenarios"
    if not (dossier / "resume.csv").exists():
        return []
    lire = lambda f: pd.read_csv(FAB / f, index_col=0)
    D, Y, Tm = lire("D_fir.csv"), lire("adjacence_fir.csv"), lire("T_fir.csv")
    codes = list(D.columns)
    Dm, Ym = D.loc[codes, codes].values, Y.loc[codes, codes].values
    Tc = Tm.loc[codes, codes].values
    res = pd.read_csv(dossier / "resume.csv", dtype=str, keep_default_na=False)
    out = []
    for sc in ("S1", "S2", "S3", "S4", "N3", "N5", "N7", "N9"):
        lig = res[(res.scenario == sc) & (res.variante == "a")]
        if lig.empty:
            continue
        lig = lig.iloc[0]
        for suffixe, lib in (("a", "heuristique gloutonne"), ("a_repare", "gloutonne réparée"),
                             ("a_recherche_locale_transferts", "gloutonne + recherche locale (transferts)")):
            f = dossier / f"{sc}{suffixe}.csv"
            if not f.exists():
                continue
            aff = pd.read_csv(f, dtype={"code": str})
            if aff.fab.isna().any() or (aff.fab < 0).any():
                continue   # solution incomplète : pas affichée
            fab = dict(zip(aff.code, aff.fab.astype(int) - 1))   # FAB numérotés à partir de 1 dans fab/, de 0 ici
            k = np.array([fab.get(c, -1) for c in codes])
            if (k < 0).any() or (suffixe == "a" and lig.statut != "faisable"):
                continue   # une FIR au moins n'est affectée à aucun FAB
            diff = k[:, None] != k[None, :]
            ncfir = Dm.sum()
            ncfab = (Dm * Ym * diff).sum()
            out.append({"id": f"{sc}{suffixe}", "scenario": sc, "methode": lib, "n_fab": int(lig.N_FAB),
                        "famille": lig.famille, "villes": lig.villes, "hubs": lig.hubs.split(), "amorces": lig.fir_amorces.split(),
                        "rho": float(ncfab / ncfir), "rho_article": float(lig.rho_article) if lig.rho_article else None,
                        "rho_max": float(lig.rho_max) if lig.rho_max else None,
                        "transferts": float((Tc * diff).sum() / Tc.sum()), "affectation": fab})
    return out


def journees_du_jeu(stats):
    """Journées publiées : celles que consolider.py a retenues pour le jeu (clé « jours » de stats.json), bornées à
    la période. Ni les marges, ni les journées d'un autre jeu, ni une journée arrivée dans sortie/ après la
    consolidation (ses vols ne sont pas encore dans vols.parquet). Sans la clé (vieux stats.json) : sortie/."""
    jours = stats.get("jours")
    if jours is None:
        jours = [x.name for x in SORTIE.iterdir() if (x / "carte.bin").exists()]
    return sorted(d for d in jours if jeu.dans_periode(d))


def lots_publication(fichiers):
    """Découpe [(nom, octets)] en lots successifs d'au plus LOT_MAX_MO et LOT_MAX_FICHIERS (ordre conservé)."""
    lots, cumul = [[]], 0
    for nom, octets in fichiers:
        if lots[-1] and (cumul + octets > LOT_MAX_MO * 1e6 or len(lots[-1]) >= LOT_MAX_FICHIERS):
            lots.append([])
            cumul = 0
        lots[-1].append(nom)
        cumul += octets
    return lots


def bilan_volume(jours, reecrits):
    """Volume de la page face aux limites de publication, projection sur la période entière, lots (lots.json).
    « reecrits » : fichiers écrits par cette génération, les autres étant identiques à la génération précédente du
    même dossier (ce n'est pas un état de ce qui est publié : dans le doute, republier tous les lots)."""
    tailles = {x.name: x.stat().st_size for x in WEB.iterdir() if x.is_file()}
    publies = ["index.txt", "densite.txt"] + [j["f"] for j in jours]
    hors_index = sorted(set(tailles) - set(publies))
    tot = sum(tailles[n] for n in publies)
    octets_jours = sum(tailles[j["f"]] for j in jours)
    fixe = tot - octets_jours
    print(f"{WEB} = {tot / 1e6:.1f} Mo en {len(publies)} fichiers "
          f"({octets_jours / max(1, len(jours)) / 1e6:.3f} Mo par journée, tolérance {TOL_PAGE}°)")
    if hors_index:
        print(f"ATTENTION : {len(hors_index)} fichier(s) de {WEB} hors de l'index, à ne pas publier : "
              f"{', '.join(hors_index[:6])}{'…' if len(hors_index) > 6 else ''}")
    # Projection : la période entière au poids moyen des journées présentes. C'est un majorant tant que les journées
    # qui manquent sont plus anciennes (le réseau de récepteurs grossit : elles pèsent moins).
    projection = fixe + octets_jours / max(1, len(jours)) * jeu.N_JOURS_PERIODE
    if len(jours) < jeu.N_JOURS_PERIODE:
        print(f"projection sur les {jeu.N_JOURS_PERIODE} jours de la période : {projection / 1e6:.0f} Mo "
              f"(limite de publication : {PAGE_MAX_MO:.0f} Mo, {PAGE_MAX_FICHIERS} fichiers)")
    if max(tot, projection) > PAGE_MAX_MO * 1e6:
        print(f"ATTENTION : la page {'dépasse' if tot > PAGE_MAX_MO * 1e6 else 'dépasserait'} les {PAGE_MAX_MO:.0f} Mo "
              f"publiables. Réglage le moins destructeur : TOL_PAGE_DEG à 0,07 (−5 %) ou 0,10 (−10 %), voir l'en-tête.")
    if len(publies) + 1 > PAGE_MAX_FICHIERS:
        print(f"ATTENTION : {len(publies) + 1} fichiers avec la page, pour {PAGE_MAX_FICHIERS} publiables.")
    lots = lots_publication([(n, tailles[n]) for n in publies])
    plan = {"jeu": jeu.NOM, "titre": jeu.TITRE_PAGE, "page": str(PAGE / "index.html"), "total_mo": round(tot / 1e6, 1),
            "reecrits": sorted(reecrits),
            "projection_periode_mo": round(projection / 1e6, 1), "limites": {"page_mo": PAGE_MAX_MO,
            "page_fichiers": PAGE_MAX_FICHIERS, "lot_mo": LOT_MAX_MO, "lot_fichiers": LOT_MAX_FICHIERS},
            "lots": [{"mo": round(sum(tailles[n] for n in lot) / 1e6, 1), "n": len(lot),
                      "fichiers": {f"data/{n}": str(WEB / n) for n in lot}} for lot in lots]}
    (PAGE / "lots.json").write_text(json.dumps(plan, indent=1, ensure_ascii=False))
    print(f"publication : {len(lots)} lot(s) de {LOT_MAX_MO:.0f} Mo au plus ("
          + ", ".join(f"{x['n']} fichiers {x['mo']:.1f} Mo" for x in plan["lots"]) + f") → {PAGE / 'lots.json'}")


def main():
    WEB.mkdir(parents=True, exist_ok=True)
    v = pd.read_parquet(FINAL / "vols.parquet")
    fusions = json.loads((FINAL / "fusions.json").read_text())
    p = pd.read_parquet(FINAL / "passages.parquet", columns=["vol_id", "type_zone", "zone", "entree", "zone_africaine"])
    p = p[p.zone_africaine].sort_values(["vol_id", "entree"])
    zf = p[p.type_zone == "fir"].groupby("vol_id")["zone"].agg(lambda s: list(dict.fromkeys(int(z) for z in s)))
    zp = p[p.type_zone == "pays"].groupby("vol_id")["zone"].agg(lambda s: list(dict.fromkeys(int(z) for z in s)))
    zs = p[p.type_zone == "secteur"].groupby("vol_id")["zone"].agg(lambda s: list(dict.fromkeys(int(z) for z in s)))
    v = v.set_index("vol_id")
    # Garde-fou : un vol_id en double dans vols.parquet (l'archive du jour J reprend parfois une trace de J-1, et
    # consolider.py garde alors le vol dans ses deux journées : 2 cas sur 173 941 vols dans 34 journées de 2025)
    # ferait rendre un tableau à v.loc[] au lieu d'une ligne. On garde la première occurrence et on le dit.
    doubles = int(v.index.duplicated().sum())
    if doubles:
        print(f"ATTENTION : {doubles} vol_id en double dans {FINAL / 'vols.parquet'} (première occurrence gardée)")
        v = v[~v.index.duplicated(keep="first")]
    import consolider as C
    aero_c = C.charger_aeroports()
    recolles = set(fusions.values())
    lon0, lat0, lon1, lat1 = META["grille"]["lon0"], META["grille"]["lat0"], \
        META["grille"]["lon0"] + META["grille"]["ncols"] * META["grille"]["res"], \
        META["grille"]["lat0"] + META["grille"]["nrows"] * META["grille"]["res"]
    W, H = int(round((lon1 - lon0) / D_RES)), int(round((lat1 - lat0) / D_RES))
    dens = np.zeros((3, H, W), dtype=np.uint32)
    aeroports_vus, compagnies_vues = set(), set()
    jours = []
    stats = json.loads((FINAL / "stats.json").read_text())
    sans_carte, reecrits, n_morceaux = [], [], 0
    for d in journees_du_jeu(stats):
        if not (SORTIE / d / "carte.bin").exists():
            sans_carte.append(d)
            continue
        lu = lire_carte(SORTIE / d / "carte.bin")
        if lu is None:
            print(f"{d} : carte.bin d'ancienne version (bords écrasés), journée non publiée")
            continue
        h, lon, lat, tabs, est = lu
        t0 = calendar.timegm(time.strptime(d, "%Y-%m-%d"))
        cols = {k: [] for k in ("id", "v", "cs", "im", "ty", "op", "d", "a", "ds", "as", "c", "f", "s", "p", "m", "km", "ob")}
        debuts = [0]
        X, Y, T = [], [], []
        # Une entrée par vol consolidé : ses morceaux de la journée sont réunis (ordre des vols = ordre du premier
        # morceau dans carte.bin, donc stable d'une génération à l'autre).
        groupes = {}
        for vid, s, k in h["vols"]:
            mid = fusions.get(vid, vid)
            if mid in v.index:
                groupes.setdefault(mid, []).append((s, k))
        n_morceaux += sum(len(m_) for m_ in groupes.values())
        for mid, morceaux in groupes.items():
            r = v.loc[mid]
            cols["id"].append(txt(r["icao"])); cols["v"].append(mid if mid in recolles else 0); cols["cs"].append(txt(r["indicatif"]))
            cols["im"].append(txt(r["immat"])); cols["ty"].append(txt(r["type"])); cols["op"].append(txt(r["compagnie_code"]))
            cols["d"].append(txt(r["dep_aeroport"])); cols["a"].append(txt(r["arr_aeroport"]))
            cols["ds"].append(SRC.get(r["dep_source"], 2)); cols["as"].append(SRC.get(r["arr_source"], 2))
            cols["c"].append(CATS.index(r["categorie"])); cols["f"].append(zf.get(mid, [])); cols["s"].append(zs.get(mid, [])); cols["p"].append(zp.get(mid, []))
            cols["m"].append(int(bool(r["militaire"]))); cols["km"].append(int(round(r["km_afrique"])))
            cols["ob"].append(int(round(100 * r["part_observee"])))
            aeroports_vus.update(x for x in (cols["d"][-1], cols["a"][-1]) if x)
            if cols["op"][-1]:
                compagnies_vues.add(cols["op"][-1])
            lo_v, la_v, t_v, e_v = assembler(lon, lat, tabs, est, morceaux)
            # Trajectoire complétée jusqu'à l'aéroport connu non atteint par les observations (estimée) :
            # seulement si la partie du vol tracée ce jour-là porte le début (ou la fin) du vol consolidé.
            for cote in ("dep", "arr"):
                # Seulement les arcs retenus par consolider (cap cohérent, distance ≥ 50 km).
                km_arc = r.get(f"km_arc_{cote}", 0) if hasattr(r, "get") else 0
                AP = aero_c.get(txt(r[f"{cote}_aeroport"])) if (km_arc or 0) > 0 else None
                if not AP:
                    continue
                if cote == "dep" and abs(t_v[0] - r["debut"]) < 5:
                    ala, alo, km = arc(AP[0], AP[1], la_v[0], lo_v[0])
                    if km >= 50:
                        tt = t_v[0] - (km - np.linspace(0, km, len(ala))) / VITESSE_ESTIMEE_KMH * 3600
                        m_ = tt >= t0
                        la_v = np.concatenate((ala[:-1][m_[:-1]], la_v)); lo_v = np.concatenate((alo[:-1][m_[:-1]], lo_v))
                        t_v = np.concatenate((tt[:-1][m_[:-1]], t_v)); e_v = np.concatenate((np.ones(int(m_[:-1].sum()), bool), e_v))
                if cote == "arr" and abs(t_v[-1] - r["fin"]) < 5:
                    ala, alo, km = arc(la_v[-1], lo_v[-1], AP[0], AP[1])
                    if km >= 50:
                        tt = t_v[-1] + np.linspace(0, km, len(ala)) / VITESSE_ESTIMEE_KMH * 3600
                        m_ = tt < t0 + 86400
                        la_v = np.concatenate((la_v, ala[1:][m_[1:]])); lo_v = np.concatenate((lo_v, alo[1:][m_[1:]]))
                        t_v = np.concatenate((t_v, tt[1:][m_[1:]])); e_v = np.concatenate((e_v, np.ones(int(m_[1:].sum()), bool)))
            # Seconde simplification, en gardant les bascules observé / estimé.
            g = rdp_st(lo_v, la_v, t_v, TOL_PAGE)
            g[1:] |= e_v[1:] != e_v[:-1]; g[:-1] |= e_v[1:] != e_v[:-1]
            lo_v, la_v, t_v, e_v = lo_v[g], la_v[g], t_v[g], e_v[g]
            k = len(t_v)
            qx = np.round((lo_v - QLON0) / (QLON1 - QLON0) * 65535 - 32768).clip(-32768, 32767).astype(np.int64)
            qy = np.round((la_v - QLAT0) / (QLAT1 - QLAT0) * 65535 - 32768).clip(-32768, 32767).astype(np.int64)
            sec = np.clip(t_v - t0, 0, 86399).astype(np.int64)
            qt = ((sec // 4) << 1) | e_v.astype(np.int64)
            X.append(qx); Y.append(qy); T.append(qt)
            debuts.append(debuts[-1] + k)
            # Densité : cellules distinctes traversées par ce vol (segments densifiés au pas de la cellule).
            la, lo, est_sl = la_v, lo_v, e_v
            if k >= 2:
                seg = np.maximum(1, np.ceil(np.maximum(np.abs(np.diff(la)), np.abs(np.diff(lo))) / (D_RES / 2)).astype(int))
                fr = np.concatenate([np.arange(m_) / m_ for m_ in seg])
                idx = np.repeat(np.arange(k - 1), seg)
                LA = la[idx] + (la[idx + 1] - la[idx]) * fr
                LO = lo[idx] + (lo[idx + 1] - lo[idx]) * fr
                ES = est_sl[idx] | est_sl[idx + 1]   # segment estimé si l'un de ses bouts l'est
            else:
                LA, LO, ES = la, lo, est_sl
            # Densité sur le cadre africain seulement : les points hors cadre sont écartés (pas ramenés au bord).
            dedans = (LA >= lat0) & (LA < lat1) & (LO >= lon0) & (LO < lon1)
            LA, LO, ES = LA[dedans], LO[dedans], ES[dedans]
            ci = ((LA - lat0) / D_RES).astype(int).clip(0, H - 1) * W + ((LO - lon0) / D_RES).astype(int).clip(0, W - 1)
            u = np.unique(ci)
            dens[0].flat[u] += 1
            uo = np.unique(ci[~ES])
            dens[1].flat[uo] += 1
            if r["categorie"] == "survol":
                dens[2].flat[u] += 1
        n = len(cols["id"])
        if n == 0:
            continue
        deb = np.array(debuts, dtype=np.int64)
        X, Y, T = np.concatenate(X), np.concatenate(Y), np.concatenate(T)
        entete = json.dumps({"date": d, "t0": t0, "n": n, "np": int(deb[-1]), "a": cols},
                            separators=(",", ":"), ensure_ascii=False).encode()
        def plans(a):
            o = a.astype("<u2").view(np.uint8).reshape(-1, 2)
            return o[:, 0].tobytes() + o[:, 1].tobytes()
        assert np.diff(deb).max() < 65536
        corps = bytearray(b"VAF3" + struct.pack("<I", len(entete)) + entete)
        corps += np.diff(deb).astype("<u2").tobytes()
        corps += plans(delta16(X, deb)) + plans(delta16(Y, deb)) + plans(delta16(T, deb))
        nom = f"j-{d}.txt"
        if ecrire_b64(WEB / nom, bytes(corps)):
            reecrits.append(nom)
        jours.append({"date": d, "n": n, "np": int(deb[-1]), "f": nom,
                      "c": [cols["c"].count(i) for i in range(len(CATS))]})

    if ecrire_b64(WEB / "densite.txt", struct.pack("<4sIII", b"VAD1", W, H, 3) + struct.pack("<4d", lon0, lat0, lon1, lat1)
                  + dens.astype("<u4").tobytes(), 6):
        reecrits.append("densite.txt")

    # Même table que consolider (aéroports fermés exclus, priorité code OACI > GPS > identifiant).
    aero = {k: [x[3], x[4], x[2], round(x[0], 3), round(x[1], 3)] for k, x in aero_c.items() if k in aeroports_vus}
    import csv
    comp = {}
    for r in csv.DictReader(open(REF / "standing-data/airlines/schema-01/airlines.csv", encoding="utf-8-sig")):
        if r["ICAO"] in compagnies_vues:
            comp.setdefault(r["ICAO"], r["Name"])
    contours = json.loads((REF / "contours.json").read_text())

    def arrondir(g):
        def r(c):
            return [r(x) for x in c] if isinstance(c[0], list) else [round(c[0], 2), round(c[1], 2)]
        return {"type": g["type"], "coordinates": r(g["coordinates"])}
    for k in ("pays", "fir", "secteurs"):
        for f in contours.get(k, []):
            f["geom"] = arrondir(f["geom"])
    index = {
        "genere": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "jours": jours, "categories": CATS,
        "cadre": [QLON0, QLAT0, QLON1, QLAT1], "cadre_densite": [lon0, lat0, lon1, lat1],
        "firs": META["firs"], "secteurs": META.get("secteurs", []), "pays": [{"iso": x["iso"], "nom": x["nom"], "af": x["afrique"], "r": x["region"]} for x in META["pays"]],
        "noms_pays": META["noms_pays"], "aeroports": aero, "compagnies": comp, "contours": contours,
        "stats": {k: stats.get(k) for k in ("n_vols", "n_jours", "categories", "fir", "secteurs", "pays_survoles", "regions", "paires_pays",
                                        "routes", "compagnies", "types", "couverture", "sources", "militaires", "par_jour")},
    }
    index["fab"] = scenarios_fab()
    # Identité du jeu : la page (la même pour tous les jeux) y lit son titre, sa période et sa note de lecture.
    index["jeu"] = jeu.NOM
    index["titre"] = jeu.TITRE_PAGE
    index["periode"] = {"debut": jeu.DEBUT, "fin": jeu.FIN, "libelle": jeu.LIBELLE, "n_jours": jeu.N_JOURS_PERIODE}
    index["note_periode"] = lisezmoi.note_page()
    # L'index porte l'heure de génération : toujours réécrit (livrer.sh y reconnaît une génération aboutie).
    ecrire_b64(WEB / "index.txt", json.dumps(index, separators=(",", ":"), ensure_ascii=False).encode(), toujours=True)
    reecrits.append("index.txt")
    for vieux in WEB.glob("*.gz"):
        vieux.unlink()
    if sans_carte:
        print(f"{len(sans_carte)} journée(s) du jeu sans carte.bin dans {SORTIE}, non publiée(s) : "
              f"{', '.join(sans_carte[:8])}{'…' if len(sans_carte) > 8 else ''}")
    n_entrees = sum(j["n"] for j in jours)
    print(f"{len(jours)} jours ({jeu.LIBELLE}), {n_entrees} vols-jours (une entrée par vol et par journée ; "
          f"{n_morceaux} morceaux de trajectoire, dont {n_morceaux - n_entrees} réunis à un autre du même vol), "
          f"{len(reecrits)} fichier(s) écrit(s), {len(jours) + 2 - len(reecrits)} inchangé(s)")
    bilan_volume(jours, reecrits)


if __name__ == "__main__":
    main()
