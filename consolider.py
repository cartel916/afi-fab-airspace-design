"""Consolide les journées traitées (sortie/<date>/) en un jeu final + statistiques.

1. recolle les vols coupés à minuit UTC (même avion en vol à 23:59 puis à 00:00, ou même vol dont le
   passage de minuit tombe dans un trou de couverture : le trou est alors comblé par un arc estimé) ;
2. chaîne les rotations (un avion repart de l'aéroport où il s'est posé, moins de 3 h avant, cap cohérent) ;
3. complète départ/arrivée manquants par la base de routes VRS (indicatif -> aéroports), seulement si
   la trajectoire observée longe la route annoncée (écart < 300 km, dans le bon sens, sans la dépasser) ;
4. extrémité basse restée inconnue : aéroport compatible avec une pente d'approche de 3° et le cap ;
5. complète la trajectoire jusqu'à l'aéroport connu mais non atteint par les observations (arc de grand
   cercle estimé) : FIR et pays traversés hors couverture sont comptés, marqués « estimés » ;
6. classe chaque vol : intérieur, intra-africain, départ, arrivée, survol pur, Canaries/Madère/Ceuta/Melilla,
   indéterminé ;
7. écrit final/vols.parquet, final/passages.parquet, final/csv/vols_AAAA-MM.csv (Excel FR), final/stats.json.
Seules les journées complètes (bilan.json présent, sans erreur) sont lues.

Version 10 (sixième relecture) :
- la période est traitée PAR TRANCHES (un mois civil, lu avec la veille et le lendemain du mois) : deux périodes
  adjacentes donnent des ensembles de vols disjoints dont la réunion est exactement la période entière, chaque tranche
  écrit donc ses tables dans un dossier de travail et l'ensemble n'est assemblé qu'à la fin, sans jamais tenir l'année
  en mémoire (VOLS_TRANCHE=tout : une seule tranche, pour vérifier l'égalité) ;
- morceaux datés de la veille (archives du 29/04 au 03/12/2025 : le fichier du jour J contient des traces dont la base
  de temps est J-1) : écartés s'ils sont entièrement antérieurs à minuit, coupés à la fin du morceau de la veille puis
  recollés s'ils sont à cheval ; un vol appartient à la journée de son DÉBUT (colonne jour) ;
- route annoncée : tolérance élargie quand une extrémité est vue sur un aéroport du tronçon ; croisière des arcs
  complétés selon le profil à 3° (et non plus nulle dès que le bord vu est bas) ; fragments de moins de 5 min en montée
  ou en descente nette gardés comme départs ou arrivées ; recollages manquants (lendemain d'un recollage de minuit,
  trou de 45 min à 4 h le même jour) ; règle du grand aéroport resserrée ; alt_max et sens vertical reportés au
  recollage ; arcs symétriques (chaque point porte la moitié des deux segments qui l'encadrent) ;
- stats.json reproductible (ex æquo départagés, un seul fil pour les sommes) et clé version_consolidation.

Jeux (jeu.py, variable VOLS_JEU) : la consolidation porte sur la période du jeu et écrit dans son dossier (final/,
final-2025/…). Elle lit aussi, quand elles existent, la veille et le lendemain de la période (marges) : un vol
appartient au jeu si son début (UTC) est dans la période ; parti le dernier jour et posé le lendemain, il est entier et
compté une fois ; parti la veille du premier jour, il n'y est pas. Tout ce qui est écrit (vols, traversées, recollages
de fusions.json, compteurs de stats.json, journées partielles) porte sur les seuls vols et les seules journées du jeu.
"""
import csv
import json
import calendar
import datetime as dt
import math
import os
import re
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import jeu

ICI = Path(__file__).resolve().parent
REF = Path(os.environ.get("VOLS_REF", ICI / "ref"))  # VOLS_REF : référentiel de test
SORTIE = Path(os.environ.get("VOLS_SORTIE", ICI / "sortie"))
FINAL = jeu.FINAL                                     # final/ ou final-2025/ selon VOLS_JEU (VOLS_FINAL prioritaire)
VERSION_CONSOLIDATION = 10    # écrite dans stats.json (clé version_consolidation)
TRANCHE = os.environ.get("VOLS_TRANCHE", "mois")      # « mois » : une tranche par mois civil ; « tout » : une seule tranche
TRAVAIL = Path(os.environ.get("VOLS_TRAVAIL") or FINAL / "_tranches")   # tables des tranches, effacées après l'assemblage
MEMOIRE_DUCKDB = os.environ.get("VOLS_MEMOIRE_DUCKDB", "3GB")           # plafond de duckdb (lecture, assemblage, statistiques)
META = json.loads((REF / "meta.json").read_text())
AFRIQUE_ISO = set(META["afrique_iso"])
G = META["grille"]
R = 6371.0
ECART_MAX_KM = 300.0
ECART_ROUTE_PART = 0.35       # … ou 35 % de la longueur du tronçon quand une extrémité est vue sur un de ses aéroports
ROTATION_MIN_S = 900          # escale d'au moins 15 min
ROTATION_MAX_S = 3 * 3600     # au plus 3 h : au-delà, un vol intermédiaire invisible est trop probable
ROTATION_CAP_DEG = 60         # le cap doit pointer vers l'aéroport d'arrivée (ou s'éloigner de celui de départ)
VITESSE_MAX_KMH = 950.0
PROCHE_ALT_FT = 15000         # extrémité sous cette altitude (au-dessus de la mer) : chercher un aéroport
PROCHE_HAUTEUR_FT = 5000      # hauteur maximale au-dessus de l'aéroport
PENTE_FT_PAR_NM = 318.0       # pente d'approche de 3°
MINUIT_TROU_S = 4 * 3600      # recollage à travers un trou de couverture : jusqu'à 4 h sans condition d'indicatif
MINUIT_LONG_S = 12 * 3600     # jusqu'à 12 h si même indicatif et vitesse implicite de croisière (long-courriers)
RECOLLE_COURT_S = 600         # morceaux du même vol séparés par un saut de position (même journée) : < 10 min
RECOLLE_TROU_S = 2700         # … ou par un trou de couverture de moins de 45 min à vitesse de croisière
TROU_LONG_VMIN_KMH = 460      # … ou de 45 min à 4 h (MINUIT_TROU_S) à 460 km/h au moins, dans l'axe, sans indice d'escale
VZ_NET_FT_MIN = 300           # sens vertical net (ft/min) au bord d'un trou : descente avant, montée après = escale possible
SUITE_VEILLE_S = 900          # morceau daté de la veille : suite du morceau de la veille s'il le recouvre ou le suit à < 15 min
FRAGMENT_DENIVELE_FT = 300    # fragment de moins de BOUCLE_MIN_S : montée ou descente nette d'au moins 300 ft = vrai vol
PROCHE_GRAND_KM = 15.0        # « proche » : grand aéroport (rang 0) à 15 km au plus du terrain retenu (vols de ligne)…
PROCHE_GRAND_CAP_DEG = 110    # … et à moins de 110° du cap
TYPE_BAS_MIN_VOLS = 30        # type d'avion à plafond bas : au moins 30 morceaux lus…
TYPE_BAS_PART_MAX = 0.05      # … dont 5 % au plus montent au FL245 (ATR, Dash 8-300, hélicoptères, aviation légère)
SEUIL_CROISIERE_FT = 24500    # FL245 (même seuil que traiter_jour.py)
PENTE_FT_KM = 172.0           # pente de 3°
CAP_ROUTE_DEG = 90            # base de routes : le cap observé doit pointer vers l'aéroport déduit (±90°)
CAP_ARC_DEG = 120             # complétion : pas d'arc qui repart à plus de 120° du cap observé
BOUCLE_MIN_S = 300            # boucle même aéroport plus courte : pas un vol
TROU_SOURCE_PAS_S = 600       # trous de la source : tranches de 10 min…
TROU_SOURCE_SEUIL = 0.5       # … où les avions en vol tombent sous la moitié de leur référence LOCALE à la même heure
TROU_SOURCE_MIN_MED = 20      # (tranches où cette référence, une médiane, atteint au moins 20 avions)
TROU_SOURCE_MIN_S = 1200      # trou retenu à partir de 20 min
TROU_SOURCE_VOISINS_J = 14    # référence locale : médiane des journées situées à ±14 jours, la journée elle-même exclue…
TROU_SOURCE_MIN_VOISINS = 7   # … sur au moins 7 journées voisines, sinon la fenêtre s'élargit…
TROU_SOURCE_ELARGIT_J = 7     # … de 7 jours en 7 jours (jeu court, journée isolée, longue panne)
TROU_SOURCE_LONG_J = 45       # tranche sous la moitié de sa médiane à ±45 jours : hors référence (panne de plusieurs semaines)
TROU_SOURCE_BORD_S = 7200     # creux de moins de 2 h contre une journée voisine non lue : effet de bord…
TROU_SOURCE_BORD_PART = 0.25  # … s'il reste au-dessus de 25 % de la référence contre minuit (plancher qui remonte jusqu'au seuil à 2 h)
VOISIN_ROUTE_KM = 25.0        # aéroport observé remplacé par celui de la route annoncée s'il en est à moins de 25 km
MONTEE_KM = 150.0             # arc complété : les 150 premiers / derniers km côté aéroport ne sont pas de la croisière
COMPLETION_MIN_KM = 50.0      # complétion de trajectoire au-delà de cette distance à l'aéroport
VITESSE_ESTIMEE_KMH = 800.0   # pour dater les points des arcs estimés
PAS_ARC_KM = 25.0
SOURCES_COMPLETION = ("rotation", "base_routes", "proche")
# Territoires espagnols et portugais situés en Afrique (plaque africaine) : comptés à part.
MACARONESIE_EU = ("GC", "LPMA", "LPPS", "GECE", "GEML")
LIGNE = re.compile(r"^[A-Z]{3}\d")    # indicatif de vol de ligne (code OACI de compagnie + numéro)

CATEGORIES = {
    "interieur": "Vol intérieur (même pays africain)",
    "intra": "Intra-africain (deux pays africains)",
    "depart": "Départ d'Afrique vers l'extérieur",
    "arrivee": "Arrivée en Afrique depuis l'extérieur",
    "survol": "Survol pur (ni départ ni arrivée en Afrique)",
    "eu_afrique": "Canaries, Madère, Ceuta, Melilla (Espagne, Portugal)",
    "indetermine": "Indéterminé (départ ou arrivée inconnu)",
}
REGIONS = ["", "Afrique du Nord", "Afrique de l'Ouest", "Afrique centrale", "Afrique de l'Est", "Afrique australe"]

_GRILLES = None


def grilles():
    global _GRILLES
    if _GRILLES is None:
        pays = META["pays"]
        _GRILLES = {"pays": np.load(REF / "grille_pays.npy", mmap_mode="r"), "fir": np.load(REF / "grille_fir.npy", mmap_mode="r"),
                    "afr": np.load(REF / "grille_afrique.npy", mmap_mode="r"),
                    "sec": np.load(REF / "grille_secteur.npy", mmap_mode="r"),
                    "region": np.array([REGIONS.index(p["region"]) if p["region"] in REGIONS else 0 for p in pays], dtype=np.uint8),
                    "pays_af": np.array([p["afrique"] for p in pays], dtype=bool)}
    return _GRILLES


def lookup(grille, lat, lon):
    r = ((lat - G["lat0"]) / G["res"]).astype(np.int64)
    c = ((lon - G["lon0"]) / G["res"]).astype(np.int64)
    ok = (r >= 0) & (r < G["nrows"]) & (c >= 0) & (c < G["ncols"])
    out = np.zeros(lat.shape, dtype=np.uint8)
    out[ok] = grille[r[ok], c[ok]]
    return out


def charger_aeroports():
    """code -> (lat, lon, iso, nom, ville, iata). Aéroports fermés exclus ; ordre de priorité des clés :
    code OACI, puis code GPS, puis identifiant (sinon « FAHS » désigne une fiche fermée au lieu de Hoedspruit)."""
    lignes = [r for r in csv.DictReader(open(REF / "airports.csv", encoding="utf-8")) if r["type"] != "closed"]
    # Une seule fiche (même objet) par aéroport, quelle que soit la clé : codes_canoniques() s'en sert.
    fiches = [(float(r["latitude_deg"]), float(r["longitude_deg"]), r["iso_country"], r["name"], r["municipality"],
               r["iata_code"], float(r["elevation_ft"] or 0)) for r in lignes]
    a = {}
    for champ in ("icao_code", "gps_code", "ident"):
        for r, f in zip(lignes, fiches):
            k = r[champ]
            if k and k not in a:
                a[k] = f
    return a


def codes_canoniques(aero):
    """code -> code principal de la même fiche (OACI, sinon GPS, sinon identifiant) : la base de routes écrit HEBA
    (identifiant OurAirports de Borg El Arab) ce que le référentiel appelle HEAX (son code OACI)."""
    premier = {}
    for k, f in aero.items():   # ordre d'insertion : codes OACI d'abord
        premier.setdefault(id(f), k)
    return {k: premier[id(f)] for k, f in aero.items()}


def charger_routes(canon=None):
    """indicatif -> aéroports de la route (codes ramenés au code principal de leur fiche si canon est donné)."""
    canon = canon or {}
    routes = {}
    for f in (REF / "standing-data/routes/schema-01").glob("*/*.csv"):
        with open(f, encoding="utf-8-sig") as fo:
            for r in csv.DictReader(fo):
                routes[r["Callsign"]] = [canon.get(c, c) for c in r["AirportCodes"].split("-")]
    return routes


def charger_compagnies():
    c = {}
    f = REF / "standing-data/airlines/schema-01/airlines.csv"
    for r in csv.DictReader(open(f, encoding="utf-8-sig")):
        if r["ICAO"]:
            c.setdefault(r["ICAO"], r["Name"])
    return c


def rad(x):
    return math.radians(x)


def dist(la1, lo1, la2, lo2):
    p1, p2 = rad(la1), rad(la2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(rad(lo2 - lo1) / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(a)))


def cap(la1, lo1, la2, lo2):
    p1, p2, dl = rad(la1), rad(la2), rad(lo2 - lo1)
    return math.atan2(math.sin(dl) * math.cos(p2), math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))


def ecart_angle(a_deg, b_deg):
    return abs((a_deg - b_deg + 180) % 360 - 180)


def fini(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def ecart_route(a, b, p):
    """(écart latéral km, distance le long de la route km, NÉGATIVE si p est derrière a) de p / grand cercle a->b."""
    d_ap = dist(a[0], a[1], p[0], p[1]) / R
    dth = cap(a[0], a[1], p[0], p[1]) - cap(a[0], a[1], b[0], b[1])
    xt = math.asin(max(-1, min(1, math.sin(d_ap) * math.sin(dth))))
    at = math.acos(max(-1, min(1, math.cos(d_ap) / max(1e-12, math.cos(xt)))))
    return abs(xt) * R, math.copysign(at * R, math.cos(dth))


def choisir_troncon(codes, aero, p0, p1, dep, arr, dep_bas=False, arr_bas=False, cap0=None, cap1=None):
    """Tronçon (A, B) de la route qui explique la trajectoire vue de p0 à p1 : les deux points près de
    la route (ECART_MAX_KM, ou ECART_ROUTE_PART de sa longueur si une extrémité est vue sur A ou sur B), dans le sens A->B, sans commencer avant A ni finir au-delà de B (200 km de tolérance) ;
    si l'arrivée est inconnue la trace ne doit pas être entièrement au-delà de B (et symétriquement).
    dep/arr : extrémités déjà connues ; dep_bas/arr_bas : vu bas sans aéroport -> A (B) à moins de 50 km."""
    meilleur = None
    for a_code, b_code in zip(codes[:-1], codes[1:]):
        A, B = aero.get(a_code), aero.get(b_code)
        if not A or not B:
            continue
        if dep:
            D = aero.get(dep)
            if D is None or (dep != a_code and dist(A[0], A[1], D[0], D[1]) > 50):
                continue
        if arr:
            D = aero.get(arr)
            if D is None or (arr != b_code and dist(B[0], B[1], D[0], D[1]) > 50):
                continue
        if dep_bas and dist(A[0], A[1], *p0) > 50:
            continue
        if arr_bas and dist(B[0], B[1], *p1) > 50:
            continue
        x0, s0 = ecart_route(A, B, p0)
        x1, s1 = ecart_route(A, B, p1)
        longueur = dist(A[0], A[1], B[0], B[1])
        # Une extrémité VUE sur un aéroport du tronçon confirme la route : l'autre bout de la trace peut s'écarter du
        # grand cercle (routes océaniques, contournements : ETH700 Addis→Londres rejeté à 301 km, AFR934 Paris→
        # Antananarivo), dans la limite de 35 % de la longueur (indicatif réutilisé : EXS42F Corfou→Glasgow vu aux Canaries).
        tol = ECART_MAX_KM
        if (dep and dep == a_code) or (arr and arr == b_code):
            tol = max(ECART_MAX_KM, ECART_ROUTE_PART * longueur)
        if max(x0, x1) > tol or s1 + 20 < s0 or s0 < (-200 if dep else -50) or s1 > longueur + 200:
            continue
        # Cap : en fin de trace l'avion se dirige vers B, en début de trace il s'éloigne de A.
        if not arr and fini(cap1) and dist(p1[0], p1[1], B[0], B[1]) > 150 and \
                ecart_angle(cap1, math.degrees(cap(p1[0], p1[1], B[0], B[1])) % 360) > CAP_ROUTE_DEG:
            continue
        if not dep and fini(cap0) and dist(A[0], A[1], p0[0], p0[1]) > 150 and \
                ecart_angle(cap0, math.degrees(cap(A[0], A[1], p0[0], p0[1])) % 360) > CAP_ROUTE_DEG:
            continue
        if not arr and s0 > longueur + 20:
            continue
        if not dep and s1 < -20:
            continue
        score = max(x0, x1)
        if meilleur is None or score < meilleur[0]:
            meilleur = (score, a_code, b_code)
    return meilleur


def zone_aeroport(code, iso):
    if not isinstance(code, str) or not code:
        return None
    if iso in ("ES", "PT") and (code.startswith(MACARONESIE_EU) or code in MACARONESIE_EU):
        return "eu_afrique"
    return "afrique" if iso in AFRIQUE_ISO else "hors"


def categorie(zd, za, iso_d, iso_a):
    if not isinstance(zd, str) or not isinstance(za, str):
        return "indetermine"
    if "eu_afrique" in (zd, za):
        return "eu_afrique"
    if zd == "afrique" and za == "afrique":
        return "interieur" if iso_d == iso_a else "intra"
    if zd == "afrique":
        return "depart"
    if za == "afrique":
        return "arrivee"
    return "survol"


def portee_km(ecart_s):
    """Distance maximale parcourue depuis l'aéroport, escale minimale de 20 min déduite."""
    return max(0.0, ecart_s / 3600 - 1 / 3) * VITESSE_MAX_KMH + 100


def arc_zones(vid, la1, lo1, t1, la2, lo2, t2, hors_croisiere_debut=0.0, hors_croisiere_fin=0.0):
    """Arc de grand cercle ESTIMÉ entre deux points datés : (km en Afrique, km sur terre africaine,
    secondes en Afrique, traversées, km de croisière en Afrique) — traversées avec part_observee = 0.
    hors_croisiere_debut / _fin : km de montée ou de descente aux bouts de l'arc (150 km côté aéroport, pente de 3°
    jusqu'au FL245 côté bord vu). Chaque point porte la moitié des deux segments qui l'encadrent : le dernier point
    d'un arc d'arrivée (l'aéroport) n'a plus une longueur nulle, sa FIR et son pays reçoivent leurs km comme au départ
    (jusqu'à la version 9, chaque segment allait à la zone de son point de départ : 0 km dans la FIR de Tanger pour
    1 620 arrivées, 19,3 km pour les mêmes arcs pris au départ)."""
    km = dist(la1, lo1, la2, lo2)
    if km < 1:
        return 0.0, 0.0, 0.0, [], 0.0
    n = int(km // PAS_ARC_KM) + 2
    p1, l1, p2, l2 = map(rad, (la1, lo1, la2, lo2))
    v1 = np.array([math.cos(p1) * math.cos(l1), math.cos(p1) * math.sin(l1), math.sin(p1)])
    v2 = np.array([math.cos(p2) * math.cos(l2), math.cos(p2) * math.sin(l2), math.sin(p2)])
    om = math.acos(max(-1.0, min(1.0, float(v1 @ v2))))
    f = np.linspace(0, 1, n)
    if om < 1e-9:
        V = np.outer(np.ones(n), v1)
    else:
        V = (np.sin((1 - f) * om) / math.sin(om))[:, None] * v1 + (np.sin(f * om) / math.sin(om))[:, None] * v2
    la = np.degrees(np.arcsin(np.clip(V[:, 2], -1, 1)))
    lo = np.degrees(np.arctan2(V[:, 1], V[:, 0]))
    tt = t1 + (t2 - t1) * f
    g = grilles()
    dans = lookup(g["afr"], la, lo).astype(bool)
    if not dans.any():
        return 0.0, 0.0, 0.0, [], 0.0
    seg = np.full(n, km / (n - 1)); seg[0] = seg[-1] = km / (n - 1) / 2
    s_ = f * km
    crois = (s_ >= hors_croisiere_debut) & (s_ <= km - hors_croisiere_fin)
    pas = np.full(n, (t2 - t1) / (n - 1)); pas[0] = pas[-1] = (t2 - t1) / (n - 1) / 2
    cp = lookup(g["pays"], la, lo)
    lignes = []
    for typ, code in (("pays", cp), ("fir", lookup(g["fir"], la, lo)), ("region", g["region"][cp]),
                      ("secteur", lookup(g["sec"], la, lo))):
        ch = np.flatnonzero(np.diff(code.astype(np.int16)) != 0) + 1
        for a, b in zip(np.concatenate(([0], ch)), np.concatenate((ch, [n]))):
            if code[a] == 0:
                continue
            lignes.append({"vol_id": vid, "type_zone": typ, "zone": int(code[a]), "entree": int(tt[a]),
                           "sortie": int(tt[min(b, n - 1)]), "km": float(seg[a:b].sum()), "part_observee": 0.0,
                           "km_croisiere": float(seg[a:b][crois[a:b]].sum())})
    return float(seg[dans].sum()), float(seg[g["pays_af"][cp]].sum()), float(pas[dans].sum()), lignes, float(seg[dans & crois].sum())


def hors_croisiere(alt):
    """Longueur (km) d'un arc estimé, depuis un bord vu à l'altitude alt, sous le FL245 avec une pente de 3°."""
    return max(0.0, (SEUIL_CROISIERE_FT - alt) / PENTE_FT_KM) if fini(alt) else 0.0


def fusionner_passages(p, ids):
    """Pour les vols listés : deux traversées CONSÉCUTIVES (même vol, même type de zone) de la même zone,
    séparées de moins de 15 min, ne font qu'une. Version vectorisée (millions de lignes)."""
    if not ids:
        return p
    sel = p.vol_id.isin(ids)
    if not sel.any():
        return p
    q = p[sel].sort_values(["vol_id", "type_zone", "entree", "sortie"], kind="mergesort").reset_index(drop=True)
    ecart = q.entree - q.sortie.shift()
    meme = ((q.vol_id == q.vol_id.shift()) & (q.type_zone == q.type_zone.shift()) & (q.zone == q.zone.shift())
            & (ecart < 900) & ((q.type_zone != "secteur") | (ecart <= 60)))
    groupe = (~meme).cumsum()
    q["km_obs"] = q.km * q.part_observee
    if "km_croisiere" not in q.columns:
        q["km_croisiere"] = np.nan
    agg = q.groupby(groupe, sort=False).agg(vol_id=("vol_id", "first"), type_zone=("type_zone", "first"),
                                             zone=("zone", "first"), entree=("entree", "min"), sortie=("sortie", "max"),
                                             km=("km", "sum"), km_obs=("km_obs", "sum"), part_premiere=("part_observee", "first"),
                                             km_croisiere=("km_croisiere", "sum"))
    agg["part_observee"] = np.where(agg.km > 0, agg.km_obs / agg.km.where(agg.km > 0, 1), agg.part_premiere)
    agg = agg[[c for c in p.columns if c in agg.columns]]
    return pd.concat([p[~sel], agg], ignore_index=True)[p.columns]


def mediane_voisines(occ, rang, demi_fenetre, valide=None):
    """Référence de chaque journée = médiane, tranche par tranche, des AUTRES journées situées à demi_fenetre jours au
    plus (rang : numéro calendaire de chaque ligne de occ ; valide, même forme que occ : valeurs qui comptent).
    Médiane BASSE : avec un nombre pair de valeurs, la plus petite des deux du milieu. La veille d'un changement
    durable de niveau (récepteurs ajoutés) a autant de voisines à l'ancien niveau qu'au nouveau ; la moyenne des deux
    valeurs du milieu la ferait passer pour un trou dès que le niveau fait plus que doubler.
    Une tranche qui n'a pas TROU_SOURCE_MIN_VOISINS valeurs voisines élargit sa fenêtre de TROU_SOURCE_ELARGIT_J jours
    à la fois, jusqu'à tout le jeu s'il le faut (jeu court, journée isolée par des journées absentes, longue panne) ;
    elle se contente alors de ce qui existe. NaN quand aucune autre journée n'a de valeur."""
    x = occ.astype(np.float64)
    if valide is not None:
        x = np.where(valide, x, np.nan)
    n, par_j = x.shape
    ref = np.full((n, par_j), np.nan)
    portee = int(rang.max() - rang.min())
    for i in range(n):
        ecart = np.abs(rang - rang[i])
        reste = np.ones(par_j, dtype=bool)                       # tranches encore sans référence
        w = demi_fenetre
        while True:
            vois = (ecart >= 1) & (ecart <= w)                   # écart ≥ 1 : la journée elle-même est exclue
            if vois.any():
                bloc = np.sort(x[vois][:, reste], axis=0)        # les valeurs absentes (NaN) vont à la fin
                n_val = np.isfinite(bloc).sum(axis=0)
                assez = (n_val >= TROU_SOURCE_MIN_VOISINS) | ((w >= portee) & (n_val > 0))
                k = np.flatnonzero(reste)[assez]
                ref[i, k] = bloc[(n_val[assez] - 1) // 2, np.flatnonzero(assez)]
                reste[k] = False
            if w >= portee or not reste.any():
                break
            w += TROU_SOURCE_ELARGIT_J
    return ref


def trous_source(v, jours, lus=None):
    """Journées partielles à la source (archive adsb.lol tronquée) : tranches de 10 min où le nombre d'avions en vol
    (entre le début et la fin observés des vols retenus) tombe sous la moitié de sa référence à la même heure.
    v : vols retenus, journées de marge COMPRISES (un vol parti la veille du premier jour est en vol au début de
    celui-ci) ; jours : journées jugées ; lus : journées lues (jours + marges), pour savoir si la veille et le lendemain
    d'une journée ont pu lui donner ses vols de minuit. Renvoie {jour: {"trous": [[début, fin], …] en secondes depuis
    minuit UTC, "minutes": n}}.

    Référence LOCALE, et non la médiane de toutes les journées : le réseau de récepteurs grossit (archive médiane de
    2,0 Gio par jour en janvier 2025, 3,3 à l'été), une journée normale du début de l'année passerait sous la moitié de
    la médiane d'ensemble. Deux temps :
    1. sont mises hors référence les tranches déjà sous la moitié de leur médiane à ±TROU_SOURCE_LONG_J jours : une
       panne de plusieurs semaines (jusqu'à six au milieu du jeu, trois à ses bouts) ne devient pas sa propre référence
       (une médiane à ±14 jours seule lâche dès que la moitié des voisines sont elles-mêmes en panne) ;
    2. la référence est la médiane des tranches restantes des journées situées à ±TROU_SOURCE_VOISINS_J jours, la
       journée elle-même exclue (mediane_voisines : fenêtre élargie quand les voisines manquent).
    Un changement durable de niveau (récepteurs ajoutés ou perdus) n'est pas un trou : la journée qui le précède ou le
    suit garde une moitié de voisines à son niveau, et la médiane est prise basse (mediane_voisines).
    Le résultat dépend des journées du jeu (ce sont elles, la référence) : il n'est pas additif d'une période à
    l'autre, une borne de trou peut bouger de 10 min et un creux posé sur le seuil (19/08/2026, 14:30-15:30, 0,50 de la
    référence) entrer ou sortir."""
    if not jours:
        return {}
    lus = set(jours) if lus is None else set(lus)
    j0 = pd.Timestamp(jours[0], tz="UTC")
    rang = np.array([(pd.Timestamp(j) - pd.Timestamp(jours[0])).days for j in jours])
    n_j = int(rang[-1]) + 1
    t0, par_j = int(j0.timestamp()), 86400 // TROU_SOURCE_PAS_S
    nb = n_j * par_j
    a = np.clip((v.debut.values.astype(np.int64) - t0) // TROU_SOURCE_PAS_S, 0, nb)
    b = np.clip((v.fin.values.astype(np.int64) - t0) // TROU_SOURCE_PAS_S + 1, 0, nb)
    diff = np.zeros(nb + 1, dtype=np.int64)
    np.add.at(diff, a, 1)
    np.add.at(diff, b, -1)
    occ = np.cumsum(diff)[:nb].reshape(n_j, par_j)[rang]
    with np.errstate(invalid="ignore"):                          # référence absente (NaN) : comparaison fausse
        sain = ~(occ < TROU_SOURCE_SEUIL * mediane_voisines(occ, rang, TROU_SOURCE_LONG_J))
        ref = mediane_voisines(occ, rang, TROU_SOURCE_VOISINS_J, sain)
        bas = (occ < TROU_SOURCE_SEUIL * ref) & (ref >= TROU_SOURCE_MIN_MED)
        # Plancher de l'effet de bord (voir plus bas) : TROU_SOURCE_BORD_PART de la référence contre minuit, remontant
        # en ligne droite jusqu'à TROU_SOURCE_SEUIL à TROU_SOURCE_BORD_S de minuit.
        plancher = TROU_SOURCE_BORD_PART + (TROU_SOURCE_SEUIL - TROU_SOURCE_BORD_PART) * np.minimum(
            1.0, np.arange(par_j) * TROU_SOURCE_PAS_S / TROU_SOURCE_BORD_S)
        profond_debut, profond_fin = occ < plancher * ref, occ < plancher[::-1] * ref
    un_jour = pd.Timedelta(days=1)
    res = {}
    for j, ligne, prof_d, prof_f in zip(jours, bas, profond_debut, profond_fin):
        trous, k = [], 0
        while k < par_j:
            if ligne[k]:
                k1 = k
                while k1 < par_j and ligne[k1]:
                    k1 += 1
                if (k1 - k) * TROU_SOURCE_PAS_S >= TROU_SOURCE_MIN_S:
                    trous.append([k * TROU_SOURCE_PAS_S, k1 * TROU_SOURCE_PAS_S])
                k = k1
            else:
                k += 1
        # Effet de bord : contre une journée voisine NON LUE (bout du jeu sans marge, journée absente de la source),
        # les vols dont la partie africaine est sur cette voisine ne sont pas retenus ; le nombre d'avions en vol
        # s'affaisse dans la dernière (première) heure sans que la source soit en cause. Ce creux est court et d'autant
        # moins profond qu'on s'éloigne de minuit (191 journées du jeu d'origine prises isolément : jamais plus d'une
        # heure sous la moitié de la référence, jamais sous 0,32 contre minuit, 0,42 à 20 min, 0,52 à 1 h) : un creux
        # de bord n'est écarté que s'il reste partout au-dessus du plancher ; plus bas, la source est bien tronquée
        # (04/05/2026 : 0,28 de la référence 80 min avant minuit, lendemain absent).
        def peu_profond(t, prof):
            return not prof[t[0] // TROU_SOURCE_PAS_S:t[1] // TROU_SOURCE_PAS_S].any()
        if (pd.Timestamp(j) - un_jour).strftime("%Y-%m-%d") not in lus:
            trous = [t for t in trous if not (t[0] == 0 and t[1] <= TROU_SOURCE_BORD_S and peu_profond(t, prof_d))]
        if (pd.Timestamp(j) + un_jour).strftime("%Y-%m-%d") not in lus:
            trous = [t for t in trous if not (t[1] == 86400 and t[0] >= 86400 - TROU_SOURCE_BORD_S and peu_profond(t, prof_f))]
        if trous:
            res[j] = {"trous": trous, "minutes": int(sum(f - d for d, f in trous) // 60)}
    return res


def journee_complete(d):
    try:
        b = json.loads((d / "bilan.json").read_text())
    except Exception:
        return False
    if "erreur_tar" in b or b.get("code_telechargement", 0) != 0 or not (d / "vols.parquet").exists():
        return False
    # Journée sans aucun vol (archive quasi vide à la source, ex. 05/05/2026) : fichier sans colonnes, ignoré.
    import pyarrow.parquet as pq
    try:
        return pq.read_metadata(d / "vols.parquet").num_rows > 0
    except Exception:
        return False


def escale_possible(avant, apres):
    """Indice d'escale dans un trou de couverture : avion vu en descente nette sous le FL245 juste avant le trou, ou en
    montée nette sous le FL245 juste après (approche puis redécollage non captés)."""
    a, va, b, vb = avant["alt_fin"], avant["vz_fin"], apres["alt_debut"], apres["vz_debut"]
    return ((fini(a) and a < SEUIL_CROISIERE_FT and fini(va) and va < -VZ_NET_FT_MIN)
            or (fini(b) and b < SEUIL_CROISIERE_FT and fini(vb) and vb > VZ_NET_FT_MIN))


def types_plafond_bas(con, lus):
    """Types d'avion à plafond bas, d'après les journées lues : au moins TYPE_BAS_MIN_VOLS morceaux dont
    TYPE_BAS_PART_MAX au plus atteignent le FL245 (ATR 42/72, Dash 8-300, Beech 1900, hélicoptères, aviation légère).
    Leur arc complété à partir d'un bord vu bas n'a pas de croisière. Calculé une fois sur TOUTES les journées lues,
    avant le découpage en tranches (la liste dépend donc du jeu, comme les trous de la source)."""
    liste = ",".join(f"'{SORTIE / j / 'vols.parquet'}'" for j in lus)
    try:
        df = con.sql(f"""select type from read_parquet([{liste}], union_by_name=true) where type <> '' and alt_max is not null
                         group by type having count(*) >= {TYPE_BAS_MIN_VOLS}
                                          and avg((alt_max >= {SEUIL_CROISIERE_FT})::int) <= {TYPE_BAS_PART_MAX}
                         order by type""").df()
    except duckdb.Error:          # sorties antérieures à la version 7 : pas de colonne alt_max
        return []
    return df["type"].tolist()


def charger_reference(con, lus):
    """Tables de référence communes à toutes les tranches (chargées une fois)."""
    aero = charger_aeroports()
    canon = codes_canoniques(aero)
    ga = pd.read_csv(REF / "aeroports.csv", keep_default_na=False)
    ga = ga[ga.rang <= 1].reset_index(drop=True)
    return {"aero": aero, "routes": charger_routes(canon), "comp": charger_compagnies(), "ga": ga,
            "types_bas": types_plafond_bas(con, lus)}


def veille(j):
    return (dt.date.fromisoformat(j) - dt.timedelta(days=1)).isoformat()


def lendemain(j):
    return (dt.date.fromisoformat(j) + dt.timedelta(days=1)).isoformat()


def decouper(jours):
    """Tranches de la période : [(clé, premier jour, dernier jour)], bornes comprises et dans la période du jeu. Une
    tranche par mois civil où il y a des journées (VOLS_TRANCHE=tout : une seule tranche, toute la période)."""
    if TRANCHE == "tout":
        return [("tout", jeu.DEBUT, jeu.FIN)]
    res = []
    for m in sorted({j[:7] for j in jours}):
        dernier = calendar.monthrange(int(m[:4]), int(m[5:]))[1]
        res.append((m, max(f"{m}-01", jeu.DEBUT), min(f"{m}-{dernier:02d}", jeu.FIN)))
    return res


def consolider_tranche(con, lus_t, d0, d1, ref):
    """Consolide les journées lus_t (celles d'une tranche d0 → d1 de la période, plus la veille et le lendemain de la
    tranche quand ils existent) et rend les vols dont le DÉBUT tombe dans la tranche : (vols, traversées, recollages,
    compteurs, débuts et fins des vols retenus partis avant la période du jeu — pour les trous de la source)."""
    aero, routes, comp, types_bas = ref["aero"], ref["routes"], ref["comp"], set(ref["types_bas"])
    lus_set = set(lus_t)
    liste = ",".join(f"'{SORTIE / j / 'vols.parquet'}'" for j in lus_t)
    v = con.sql(f"select * from read_parquet([{liste}], filename=true, union_by_name=true)").df()
    for col, defaut in (("touche_afrique", True), ("route_afrique", False), ("cap_debut", np.nan), ("cap_fin", np.nan), ("alt_max", np.nan),
                        ("vz_debut", 0.0), ("vz_fin", 0.0), ("n_aberrants", 0), ("km_afrique_croisiere", np.nan)):
        if col not in v.columns:
            v[col] = defaut
    v["touche_afrique"] = v["touche_afrique"].fillna(True).astype(bool)
    v["route_afrique"] = v["route_afrique"].fillna(False).astype(bool)
    v["n_aberrants"] = v["n_aberrants"].fillna(0).astype(int)
    v["jour"] = v["filename"].str.extract(r"/(\d{4}-\d{2}-\d{2})/")[0]
    v = v.drop(columns=["filename"])
    # Traces de la veille restées dans l'archive du jour (archives adsb.lol du 29/04 au 03/12/2025) : le fichier de la
    # journée J contient des morceaux dont la base de temps est J-1 (ou plus ancienne). Entièrement antérieurs à J
    # 00:00 : ce sont des copies ou des fragments de vols que le fichier de leur vraie journée contient déjà (UAE752 du
    # 28/04, 144 s relues le 29, devenait un second vol de 3 646 km une fois complété) — écartés ici, avec leurs
    # traversées. À cheval sur minuit (début avant J 00:00, fin après) : voir la passe 0, avant le recollage.
    t0 = {j: calendar.timegm(time.strptime(j, "%Y-%m-%d")) for j in v["jour"].unique()}
    v["t0_jour"] = v["jour"].map(t0).astype("int64")
    perime = v.fin < v.t0_jour
    dans_tranche = (v.jour >= d0) & (v.jour <= d1)            # morceaux des fichiers de la tranche (compteurs additifs)
    ecartes = set(zip((v.t0_jour[perime] // 86400).tolist(), v.vol_id[perime]))
    veille_cpt = {"ecartes": int((perime & dans_tranche).sum()), "a_cheval": int(((v.debut < v.t0_jour) & ~perime & dans_tranche).sum()),
                  "contenus": 0, "coupes_recolles": 0}
    v = v[~perime].reset_index(drop=True)
    # Moitiés de vol hors Afrique : seules celles d'un avion qui a un vol lié à l'Afrique le même jour ou un jour
    # voisin peuvent servir (recollage, rotations) ; les autres sont écartées tout de suite (mémoire).
    lie = v.touche_afrique | v.route_afrique
    jn = pd.to_datetime(v["jour"]).dt.normalize()
    cles = set(zip(v.icao[lie], jn[lie]))
    un_jour = pd.Timedelta(days=1)
    utile = lie | pd.Series([(i, d) in cles or (i, d - un_jour) in cles or (i, d + un_jour) in cles
                             for i, d in zip(v.icao, jn)], index=v.index)
    # Moitiés hors Afrique reprises d'une sortie antérieure à la v6 (vz_debut vide : ni escales cachées ni plafond
    # de 16 h) : si elles cachent un long trou ou un changement d'indicatif, elles colleraient plusieurs étapes
    # (ALK605 Melbourne→Paris en 24,9 h) ; pas de recollage ni de rotation avec elles.
    if "vz_debut" in v.columns:
        douteuse = (~lie & v.vz_debut.isna()
                    & ((v.trou_max_s.fillna(0) > MINUIT_TROU_S) | (v.autres_indicatifs.fillna("") != "")))
        utile &= ~douteuse
    # Tri stable : la journée du fichier départage deux morceaux de même début (même morceau lu dans deux fichiers).
    v = v[utile].sort_values(["icao", "debut", "jour"], kind="mergesort").reset_index(drop=True)
    v["km_complete"] = 0.0
    # Traversées lues avec la journée de leur fichier (jour_p, en jours depuis 1970) : un même vol_id peut figurer dans
    # deux fichiers (morceau de la veille recopié), ses traversées se distinguent par le fichier.
    listep = ",".join(f"'{SORTIE / j / 'passages.parquet'}'" for j in lus_t)
    p = con.sql("select * exclude (filename), cast(datediff('day', date '1970-01-01', cast(regexp_extract(filename, "
                r"'/(\d{4}-\d{2}-\d{2})/', 1) as date)) as integer) as jour_p "
                f"from read_parquet([{listep}], filename=true, union_by_name=true)").df()
    if "km_croisiere" not in p.columns:
        p.insert(len(p.columns) - 1, "km_croisiere", np.nan)
    ajouts = []
    # Les boucles travaillent sur une liste de dictionnaires (un accès cellule par cellule de pandas coûte
    # ~20 µs : des minutes sur un an de vols).
    V = v.to_dict("records")

    # 0. Morceau S du fichier de J commencé avant J 00:00 : s'il recouvre (ou suit à moins de 15 min) un morceau E du
    #    même avion issu d'un fichier antérieur, c'est la suite du même vol (BAW2065 Gatwick→Maurice du 07/08/2025 :
    #    20:20 → 23:55 dans le fichier du 7, 23:13 → 00:20 dans celui du 8, chacun complété jusqu'à Maurice). S
    #    entièrement dans E : écarté. Sinon S est coupé à la fin de E (traversées coupées au prorata du temps, sommes
    #    du vol au prorata des km de FIR restants) et les deux morceaux sont marqués « suite » : le recollage de minuit
    #    ordinaire les réunit. Sans morceau de la veille (journée non traitée, fragment propre au fichier de J), S
    #    reste entier ; il appartient à la journée de son début si elle est lue, à celle de son fichier sinon.
    doublons, coupes = set(), {}
    k0 = 0
    while k0 < len(V):
        k1 = k0
        while k1 < len(V) and V[k1]["icao"] == V[k0]["icao"]:
            k1 += 1
        for S in V[k0:k1]:
            if not (S["debut"] < S["t0_jour"] <= S["fin"]):
                continue
            Es = [E for E in V[k0:k1] if E["jour"] < S["jour"] and E["debut"] < S["fin"] and E["fin"] >= S["debut"] - SUITE_VEILLE_S
                  and (E["t0_jour"] // 86400, E["vol_id"]) not in doublons]
            if not Es:
                continue
            E = max(Es, key=lambda x: x["fin"])
            if S["fin"] <= E["fin"]:
                doublons.add((S["t0_jour"] // 86400, S["vol_id"]))
                veille_cpt["contenus"] += d0 <= S["jour"] <= d1
            else:
                coupes[(S["t0_jour"] // 86400, S["vol_id"])] = (S, E, max(E["fin"], S["debut"]))
                veille_cpt["coupes_recolles"] += d0 <= S["jour"] <= d1
        k0 = k1
    V = [r for r in V if (r["t0_jour"] // 86400, r["vol_id"]) not in doublons]
    a_retirer = ecartes | doublons
    if a_retirer or coupes:
        ids = {vid for _, vid in a_retirer} | {vid for _, vid in coupes}
        cand = np.flatnonzero(p.vol_id.isin(ids).values)
        jp, vp, tz = p.jour_p.values, p.vol_id.values, p.type_zone.values
        km, kc, ent, sor = (p[c].values.astype(np.float64).copy() for c in ("km", "km_croisiere", "entree", "sortie"))
        retire = np.zeros(len(p), dtype=bool)
        par_morceau = {}
        for k in cand:
            c = (int(jp[k]), vp[k])
            if c in a_retirer:
                retire[k] = True
            elif c in coupes:
                par_morceau.setdefault(c, []).append(k)
        for c, (S, E, coupe) in coupes.items():
            ks = np.array(par_morceau.get(c, []), dtype=np.int64)
            fir = ks[tz[ks] == "fir"] if len(ks) else ks
            avant = km[fir].sum() if len(fir) else 0.0
            for k in ks:
                if sor[k] <= coupe:
                    retire[k] = True
                elif ent[k] < coupe:
                    f = (sor[k] - coupe) / max(1.0, sor[k] - ent[k])
                    km[k] *= f; kc[k] *= f; ent[k] = coupe
            apres = km[fir][~retire[fir]].sum() if len(fir) else 0.0
            f_t = (S["fin"] - coupe) / max(1, S["fin"] - S["debut"])
            f = apres / avant if avant > 0 else f_t
            for col in ("km_afrique", "s_afrique", "km_afrique_observe", "km_terre_afrique", "km_afrique_croisiere"):
                if fini(S[col]):
                    S[col] = S[col] * f
            S["n_points"] = int(round(S["n_points"] * f_t))
            S["debut"] = coupe; S["duree_s"] = S["fin"] - coupe
            S["suite_veille"] = True; E["suite_lendemain"] = True
        p["km"], p["km_croisiere"], p["entree"] = km, kc, ent.astype(np.int64)
        p = p[~retire].reset_index(drop=True)
        V.sort(key=lambda r: (r["icao"], r["debut"], r["jour"]))
    p = p.drop(columns=["jour_p"])

    # 1. Recollage à minuit : en vol de part et d'autre de minuit (écart < 15 min), ou même vol dont le
    #    passage de minuit tombe dans un trou de couverture (même indicatif, vitesse implicite de croisière,
    #    cohérente avec la règle d'escale cachée de traiter_jour) ; le trou est comblé par un arc estimé.
    fusion, fusion_minuit = {}, set()
    prec = None
    garde = [True] * len(V)
    for i, r in enumerate(V):
        ok = trou = minuit = False
        if prec is not None and r["icao"] == prec["icao"]:
            ecart = r["debut"] - prec["fin"]
            # Jonction vue : atterrissage ou décollage observé, ou avion vu AU SOL au bord (hélicoptère posé 21 min).
            jonction_vue = (prec["arr_source"] == "observe" or r["dep_source"] == "observe"
                            or prec["alt_fin"] == 0 or r["alt_debut"] == 0)
            meme_cs = bool(r["indicatif"]) and r["indicatif"] == prec["indicatif"]
            cs_ok = not r["indicatif"] or not prec["indicatif"] or r["indicatif"] == prec["indicatif"]
            vit = dist(prec["lat_fin"], prec["lon_fin"], r["lat_debut"], r["lon_debut"]) / max(ecart, 1) * 3600 if ecart > 0 else 0
            # Journée du DERNIER morceau déjà recollé, et non du premier : après un recollage de minuit, les coupures
            # du lendemain sont des coupures du même jour (KLM595 recoupé le 17/04/2026 à 03:27 restait en deux vols).
            minuit = r["jour"] != prec.get("jour_fin", prec["jour"])
            if minuit:
                if r["suite_veille"] and prec["suite_lendemain"] and 0 <= ecart < 900:
                    ok = True
                elif (0 < ecart < MINUIT_TROU_S and not jonction_vue and cs_ok
                      and prec["fin"] % 86400 > 86400 - MINUIT_TROU_S and r["debut"] % 86400 < MINUIT_TROU_S):
                    ok = trou = (250 < vit < 1100 and (ecart <= 2700 or vit >= 460)) or (ecart < RECOLLE_COURT_S and vit < 1300)
                elif (MINUIT_TROU_S <= ecart < MINUIT_LONG_S and not jonction_vue and meme_cs
                      and prec["fin"] % 86400 > 86400 - MINUIT_LONG_S and r["debut"] % 86400 < MINUIT_LONG_S):
                    ok = trou = 700 <= vit < 1100      # long-courrier dont le passage de minuit tombe dans un long trou
            elif not jonction_vue and (
                    (0 <= ecart < RECOLLE_COURT_S and meme_cs)
                    or (0 <= ecart < RECOLLE_COURT_S and cs_ok and (vit < 1300 or vit * ecart / 3600 < 100))
                    or (RECOLLE_COURT_S <= ecart < RECOLLE_TROU_S and cs_ok and 250 < vit < 1100
                        and (not fini(r["cap_debut"]) or ecart_angle(r["cap_debut"], math.degrees(
                            cap(prec["lat_fin"], prec["lon_fin"], r["lat_debut"], r["lon_debut"])) % 360) <= 90))
                    or (RECOLLE_TROU_S <= ecart < MINUIT_TROU_S and cs_ok and TROU_LONG_VMIN_KMH <= vit < 1100
                        and not escale_possible(prec, r)
                        and (not fini(r["cap_debut"]) or ecart_angle(r["cap_debut"], math.degrees(
                            cap(prec["lat_fin"], prec["lon_fin"], r["lat_debut"], r["lon_debut"])) % 360) <= 90))):
                # Même journée, rien vu au sol entre les deux morceaux : même indicatif à moins de 10 min (saut de
                # position, brouillage GPS : traiter_jour coupe au-delà de 1 300 km/h), indicatif absent d'un côté
                # et écart plausible, trou de moins de 45 min traversé à vitesse de croisière dans l'axe, ou trou de
                # 45 min à 4 h traversé à 460 km/h au moins dans l'axe, sans indice d'escale (EZS24KU du 12/03/2026,
                # 922 km en 62 min ; ni descente nette avant le trou ni montée nette après, sous le FL245).
                ok = trou = True
        if ok:
            mid = prec["vol_id"]
            if r["vol_id"] != mid:      # même identifiant : le même morceau lu dans deux fichiers, rien à noter
                fusion[r["vol_id"]] = mid
                if minuit:
                    fusion_minuit.add(r["vol_id"])
            d1_, d2_ = prec["duree_s"], r["duree_s"]
            if trou and ecart > 120:
                ka, kt, sa, lignes, kc = arc_zones(mid, prec["lat_fin"], prec["lon_fin"], prec["fin"], r["lat_debut"], r["lon_debut"], r["debut"],
                                                   hors_croisiere_debut=hors_croisiere(prec["alt_fin"]),
                                                   hors_croisiere_fin=hors_croisiere(r["alt_debut"]))
                prec["km_afrique"] += ka; prec["km_terre_afrique"] += kt; prec["s_afrique"] += sa
                prec["km_afrique_croisiere"] = (prec["km_afrique_croisiere"] if fini(prec["km_afrique_croisiere"]) else 0.0) + kc
                ajouts.extend(lignes)
            # vz_fin : le sens vertical de la fin du vol est celui du dernier morceau (étape 4, « proche »).
            for col in ("arr_aeroport", "arr_pays", "arr_source", "lat_fin", "lon_fin", "alt_fin", "cap_fin", "vz_fin", "fin", "suite_lendemain"):
                prec[col] = r[col]
            for col in ("n_points", "km_afrique", "s_afrique", "km_afrique_observe", "km_terre_afrique", "n_aberrants", "km_afrique_croisiere"):
                x = r[col]
                prec[col] = (0 if pd.isna(prec[col]) else prec[col]) + (0 if pd.isna(x) else x)
            # alt_max : la plus haute des morceaux (jusqu'à la version 9, celle du premier morceau : AFR871 à 17 675 ft).
            if fini(r["alt_max"]) and not (fini(prec["alt_max"]) and prec["alt_max"] >= r["alt_max"]):
                prec["alt_max"] = r["alt_max"]
            prec["duree_s"] = prec["fin"] - prec["debut"]
            prec["part_observee"] = (prec["part_observee"] * d1_ + r["part_observee"] * d2_) / max(1, prec["duree_s"])
            prec["trou_max_s"] = max(prec["trou_max_s"], r["trou_max_s"], ecart)
            prec["touche_afrique"] = bool(prec["touche_afrique"] or r["touche_afrique"])
            prec["route_afrique"] = bool(prec["route_afrique"] or r["route_afrique"])
            if not prec["indicatif"]:
                prec["indicatif"] = r["indicatif"]
            prec["jour_fin"] = r["jour"]
            garde[i] = False
            continue
        prec = r
    V = [r for r, g in zip(V, garde) if g]
    p["vol_id"] = p["vol_id"].map(lambda x: fusion.get(x, x))
    if ajouts:
        p = pd.concat([p, pd.DataFrame(ajouts, columns=p.columns)], ignore_index=True)
    p = fusionner_passages(p, set(fusion.values()))

    # 1 bis. Aéroport observé voisin de celui de la route annoncée : vu bas au-dessus d'Almaza en finale vers
    #    la piste 05 du Caire, au-dessus de Safdarjung en finale vers Delhi… Si la route de l'indicatif ne
    #    passe pas par l'aéroport observé mais par un aéroport à moins de 25 km, c'est ce dernier.
    for r in V:
        codes = routes.get(r["indicatif"]) if r["indicatif"] else None
        if not codes:
            continue
        for cote in ("dep", "arr"):
            o = r[f"{cote}_aeroport"]
            if r[f"{cote}_source"] != "observe" or not isinstance(o, str) or o in codes or o not in aero:
                continue
            O = aero[o]
            voisins = sorted((dist(O[0], O[1], aero[c][0], aero[c][1]), c) for c in codes if c in aero and aero[c] is not O)
            if voisins and voisins[0][0] <= VOISIN_ROUTE_KM:
                c = voisins[0][1]
                N = aero[c]
                la, lo, al = ((r["lat_fin"], r["lon_fin"], r["alt_fin"]) if cote == "arr"
                              else (r["lat_debut"], r["lon_debut"], r["alt_debut"]))
                d_o, d_n = dist(la, lo, O[0], O[1]), dist(la, lo, N[0], N[1])
                # Avion vu au sol plus près de l'aéroport observé, ou à moins de 3 km de lui et 1 000 ft au-dessus :
                # il y est bien (déroutement, avion d'État à Doha-Intl), la route annoncée a tort.
                if fini(al) and ((al == 0 and d_o < d_n) or (d_o < 3 and al - O[6] < 1000)):
                    continue
                r[f"{cote}_aeroport"] = c; r[f"{cote}_pays"] = N[2]
                r["n_rectifies"] = r.get("n_rectifies", 0) + 1      # compté plus bas, sur les seuls vols du jeu

    # 1 ter. Fragments de moins de 5 min vus avec le même aéroport aux deux bouts (finale à Mahé de SEY3093, 1 050 →
    #    225 ft ; montée de SEY3124 vers Praslin, 525 → 2 100 ft) : jusqu'à la version 9 ils étaient écartés comme
    #    « boucles » (4 815 fragments, dont 4 090 en montée ou en descente nette). Le bout contredit par le sens
    #    vertical redevient inconnu : une descente nette est une arrivée, son « départ » n'en est pas un, et l'inverse.
    #    La rotation et l'aéroport le plus proche ne peuvent pas lui rendre le même aéroport (marque _fragment).
    for r in V:
        if (r["dep_source"] == "observe" and r["arr_source"] == "observe" and r["dep_aeroport"] == r["arr_aeroport"]
                and r["duree_s"] < BOUCLE_MIN_S and fini(r["alt_debut"]) and fini(r["alt_fin"])):
            if r["alt_fin"] <= r["alt_debut"] - FRAGMENT_DENIVELE_FT:
                r["dep_aeroport"] = None; r["dep_pays"] = None; r["dep_source"] = "inconnu"; r["_fragment"] = True
            elif r["alt_fin"] >= r["alt_debut"] + FRAGMENT_DENIVELE_FT:
                r["arr_aeroport"] = None; r["arr_pays"] = None; r["arr_source"] = "inconnu"; r["_fragment"] = True

    # 2. Chaînage des rotations : l'avion repart de l'aéroport où il vient de se poser (moins de 3 h), le
    #    délai laisse le temps de couvrir la distance, et le cap est cohérent (il s'éloigne de l'aéroport de
    #    départ, se dirige vers celui d'arrivée). Une extrémité vue basse sans aéroport doit être à < 50 km.
    #    Les décisions portent sur les sources d'AVANT le chaînage (jamais une extrémité elle-même déduite).
    V.sort(key=lambda r: (r["icao"], r["debut"]))
    src_dep = [r["dep_source"] for r in V]
    src_arr = [r["arr_source"] for r in V]
    for i, r in enumerate(V):
        if src_dep[i] != "observe" and i > 0 and V[i - 1]["icao"] == r["icao"] and src_arr[i - 1] == "observe":
            A = aero.get(V[i - 1]["arr_aeroport"]); ecart = r["debut"] - V[i - 1]["fin"]
            if A and ROTATION_MIN_S <= ecart <= ROTATION_MAX_S:
                la, lo = r["lat_debut"], r["lon_debut"]
                d0_ = dist(A[0], A[1], la, lo)
                c = r["cap_debut"]
                # Près de l'aéroport le cap n'est pas jugé, sauf s'il ferait une boucle (départ = arrivée) :
                # un avion parti vers le nord et perdu à 3 000 ft n'est pas revenu se poser.
                cap_ok = (not fini(c) or (d0_ <= 50 and V[i - 1]["arr_aeroport"] != r["arr_aeroport"])
                          or ecart_angle(c, math.degrees(cap(A[0], A[1], la, lo)) % 360) <= ROTATION_CAP_DEG)
                bas_ok = src_dep[i] != "bas-sans-aeroport" or d0_ <= 50
                fragment = r.get("_fragment") and V[i - 1]["arr_aeroport"] == r["arr_aeroport"]
                if d0_ <= portee_km(ecart) and cap_ok and bas_ok and not fragment:
                    r["dep_aeroport"] = V[i - 1]["arr_aeroport"]; r["dep_pays"] = V[i - 1]["arr_pays"]
                    r["dep_source"] = "rotation"; r["t_rotation"] = V[i - 1]["fin"]
        if src_arr[i] != "observe" and i + 1 < len(V) and V[i + 1]["icao"] == r["icao"] and src_dep[i + 1] == "observe":
            B = aero.get(V[i + 1]["dep_aeroport"]); ecart = V[i + 1]["debut"] - r["fin"]
            if B and ROTATION_MIN_S <= ecart <= ROTATION_MAX_S:
                la, lo = r["lat_fin"], r["lon_fin"]
                d1_ = dist(B[0], B[1], la, lo)
                c = r["cap_fin"]
                cap_ok = (not fini(c) or (d1_ <= 50 and V[i + 1]["dep_aeroport"] != r["dep_aeroport"])
                          or ecart_angle(c, math.degrees(cap(la, lo, B[0], B[1])) % 360) <= ROTATION_CAP_DEG)
                bas_ok = src_arr[i] != "bas-sans-aeroport" or d1_ <= 50
                fragment = r.get("_fragment") and V[i + 1]["dep_aeroport"] == r["dep_aeroport"]
                if d1_ <= portee_km(ecart) and cap_ok and bas_ok and not fragment:
                    r["arr_aeroport"] = V[i + 1]["dep_aeroport"]; r["arr_pays"] = V[i + 1]["dep_pays"]
                    r["arr_source"] = "rotation"; r["t_rotation_arr"] = V[i + 1]["debut"]

    # Les moitiés de vol hors Afrique ne servaient qu'au recollage et aux rotations (les vols dont la
    # route annoncée mène en Afrique restent : la complétion décidera).
    V = [r for r in V if r["touche_afrique"] or r["route_afrique"]]

    # 3. Complément par la base de routes.
    CONNU = ("observe", "rotation")
    for i, r in enumerate(V):
        if r["dep_source"] in CONNU and r["arr_source"] in CONNU:
            continue
        # Morceau qui suit (moins de 12 h) un morceau du même vol resté sans arrivée vue : son départ n'est pas
        # le départ annoncé par la route (sinon le même vol serait complété et compté deux fois).
        suite_meme_vol = (i > 0 and V[i - 1]["icao"] == r["icao"] and r["indicatif"] and V[i - 1]["indicatif"] == r["indicatif"]
                          and V[i - 1]["arr_source"] != "observe" and 0 < r["debut"] - V[i - 1]["fin"] < MINUIT_LONG_S)
        codes = routes.get(r["indicatif"])
        if not codes or len(codes) < 2:
            continue
        dep = r["dep_aeroport"] if r["dep_source"] in CONNU else None
        arr = r["arr_aeroport"] if r["arr_source"] in CONNU else None
        m = choisir_troncon(codes, aero, (r["lat_debut"], r["lon_debut"]), (r["lat_fin"], r["lon_fin"]), dep, arr,
                            r["dep_source"] == "bas-sans-aeroport", r["arr_source"] == "bas-sans-aeroport",
                            r["cap_debut"], r["cap_fin"])
        if not m:
            continue
        _, a_code, b_code = m
        if r["dep_source"] not in CONNU and not suite_meme_vol:
            r["dep_aeroport"] = a_code; r["dep_pays"] = aero[a_code][2]; r["dep_source"] = "base_routes"
        if r["arr_source"] not in CONNU:
            r["arr_aeroport"] = b_code; r["arr_pays"] = aero[b_code][2]; r["arr_source"] = "base_routes"

    # 4. Extrémité encore inconnue mais basse : l'avion est en montée initiale ou en approche. On retient
    #    le grand ou moyen aéroport dont il est assez proche pour sa HAUTEUR au-dessus de la piste (pente de
    #    3°, marge de 30 % + 8 km), devant lui à l'arrivée, derrière lui au départ (±70°). Sans cap connu,
    #    rien n'est déduit. Source « proche », moins sûre qu'une observation.
    ga = ref["ga"]
    gla, glo, grang = np.radians(ga.lat.values), np.radians(ga.lon.values), ga.rang.values
    gelev = pd.to_numeric(ga["elev"], errors="coerce").fillna(0).values if "elev" in ga.columns else np.zeros(len(ga))
    gcode, giso = ga.code.tolist(), ga.iso.tolist()
    for cote, cl, co, ca, cc in (("dep", "lat_debut", "lon_debut", "alt_debut", "cap_debut"),
                                 ("arr", "lat_fin", "lon_fin", "alt_fin", "cap_fin")):
        for r in V:
            if r[f"{cote}_source"] in ("observe", "rotation", "base_routes"):
                continue
            al, c = r[ca], r[cc]
            if not fini(al) or al >= PROCHE_ALT_FT or not fini(c):
                continue
            # Sens vertical : pas de départ déduit pour un avion qui descend, ni d'arrivée pour un avion qui monte.
            vz = r["vz_debut"] if cote == "dep" else r["vz_fin"]
            if fini(vz) and ((cote == "dep" and vz < -300) or (cote == "arr" and vz > 300)):
                continue
            la, lo = np.radians(r[cl]), np.radians(r[co])
            a = np.sin((gla - la) / 2) ** 2 + np.cos(la) * np.cos(gla) * np.sin((glo - lo) / 2) ** 2
            d = 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
            h = al - gelev
            pente = (h > -500) & (h < PROCHE_HAUTEUR_FT) & (d <= np.clip(h, 0, None) / PENTE_FT_PAR_NM * 1.852 * 1.3 + 8)
            if not pente.any():
                continue
            brg = np.degrees(np.arctan2(np.sin(glo - lo) * np.cos(gla),
                                        np.cos(la) * np.sin(gla) - np.sin(la) * np.cos(gla) * np.cos(glo - lo)))
            vise = c if cote == "arr" else (c + 180) % 360
            ecart_cap = np.abs((brg - vise + 180) % 360 - 180)
            ok = pente & ((ecart_cap <= 70) | (d < 8))
            if not ok.any():
                continue
            k = int(np.argmin(np.where(ok, d + grang * 10, np.inf)))
            # Grand aéroport (rang 0) à 15 km au plus du terrain retenu, lui aussi sur la pente et à moins de 110° du
            # cap : il l'emporte pour un vol de ligne non militaire (finale du Caire en base au-dessus d'Almaza,
            # Istanbul-Sabiha contre Samandıra). La règle de la version 9 (rang 0 à moins de 25 km de l'AVION, pour tout
            # vol) déplaçait des avions légers et militaires vers le grand aéroport voisin (Rand → O.R. Tambo, Pratica
            # di Mare → Ciampino, Wilson → Jomo Kenyatta) et inventait une extrémité là où rien n'était retenu.
            if grang[k] != 0 and not r["militaire"] and LIGNE.match(r["indicatif"] or ""):
                a = np.sin((gla - gla[k]) / 2) ** 2 + np.cos(gla[k]) * np.cos(gla) * np.sin((glo - glo[k]) / 2) ** 2
                grand = (pente & (grang == 0) & (2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1))) <= PROCHE_GRAND_KM)
                         & (ecart_cap <= PROCHE_GRAND_CAP_DEG))
                if grand.any():
                    k = int(np.argmin(np.where(grand, d, np.inf)))
            if r.get("_fragment") and gcode[k] == r["arr_aeroport" if cote == "dep" else "dep_aeroport"]:
                continue   # fragment de moins de 5 min : pas le même aéroport aux deux bouts
            r[f"{cote}_aeroport"] = gcode[k]; r[f"{cote}_pays"] = giso[k]
            r[f"{cote}_source"] = "proche"

    # 5. Complétion des trajectoires : de l'aéroport de départ connu (non observé) au premier point vu, et du
    #    dernier point vu à l'aéroport d'arrivée connu. Arc de grand cercle estimé, daté à 800 km/h.
    #    Croisière de l'arc : hors des 150 km de montée ou de descente côté aéroport et, côté bord vu, hors de la
    #    pente de 3° qui le sépare du FL245 (rien si le bord est au-dessus). Un arc court vu bas reste sans croisière ;
    #    un arc long garde la sienne au milieu (DAL201 Johannesburg→Atlanta, dernier point vu à 12 325 ft en montée :
    #    8 369 km de croisière sur 8 503 km africains, 0 en version 9 qui annulait la croisière de tout arc dont le
    #    bord vu était sous le FL245). Aucune croisière pour un type à plafond bas ou un bord vu en palier sous le
    #    FL245 par un avion jamais monté au-dessus (il ne croise pas plus haut).
    completes = set()
    lignes_completion = []
    for r in V:
        r["km_arc_dep"] = r["km_arc_arr"] = 0.0
        t_arcs = 0.0
        for cote in ("dep", "arr"):
            X = aero.get(r[f"{cote}_aeroport"])
            if not X:
                continue
            # Aéroport AFRICAIN observé mais aucun km africain (décollage vu à Tanger, positions au-dessus du détroit) :
            # l'arc jusqu'à l'aéroport, même court, donne au vol ses FIR et son pays. Hors d'Afrique un tel arc
            # n'apporte rien (jusqu'à la version 9, 14 422 départs observés à Orly, Roissy… en recevaient un de 4,5 km).
            africain = zone_aeroport(r[f"{cote}_aeroport"], X[2]) in ("afrique", "eu_afrique")
            sans_km = not r["km_afrique"] > 0
            if r[f"{cote}_source"] not in SOURCES_COMPLETION and not (r[f"{cote}_source"] == "observe" and sans_km and africain):
                continue
            min_km = 1.0 if not r["km_afrique"] > 0 and africain else COMPLETION_MIN_KM
            vz, al = (r["vz_debut"], r["alt_debut"]) if cote == "dep" else (r["vz_fin"], r["alt_fin"])
            bas = fini(al) and al < SEUIL_CROISIERE_FT
            jamais = bas and (r["type"] in types_bas or (fini(vz) and abs(vz) < VZ_NET_FT_MIN
                                                         and not (fini(r["alt_max"]) and r["alt_max"] >= SEUIL_CROISIERE_FT)))
            if cote == "dep":
                d = dist(X[0], X[1], r["lat_debut"], r["lon_debut"])
                c = r["cap_debut"]
                # Arc court d'un vol sans km africain : le cap n'est pas jugé (décollage de Tanger vent arrière).
                court = sans_km and africain and d < COMPLETION_MIN_KM
                if d < min_km or (not court and fini(c) and ecart_angle(c, math.degrees(cap(X[0], X[1], r["lat_debut"], r["lon_debut"])) % 360) > CAP_ARC_DEG):
                    continue
                t_a = r["debut"] - d / VITESSE_ESTIMEE_KMH * 3600
                if fini(r.get("t_rotation")):   # l'arc ne commence pas avant l'atterrissage précédent (+ 20 min)
                    t_a = min(max(t_a, r["t_rotation"] + 1200), r["debut"] - 60)
                ka, kt, sa, lignes, kc = arc_zones(r["vol_id"], X[0], X[1], t_a, r["lat_debut"], r["lon_debut"], r["debut"],
                                                   hors_croisiere_debut=d + 1 if jamais else MONTEE_KM,
                                                   hors_croisiere_fin=hors_croisiere(al))
                r["km_arc_dep"] = d; t_arcs += r["debut"] - t_a
            else:
                d = dist(r["lat_fin"], r["lon_fin"], X[0], X[1])
                c = r["cap_fin"]
                court = sans_km and africain and d < COMPLETION_MIN_KM
                if d < min_km or (not court and fini(c) and ecart_angle(c, math.degrees(cap(r["lat_fin"], r["lon_fin"], X[0], X[1])) % 360) > CAP_ARC_DEG):
                    continue
                t_b = r["fin"] + d / VITESSE_ESTIMEE_KMH * 3600
                if fini(r.get("t_rotation_arr")):
                    t_b = min(t_b, r["t_rotation_arr"] - 1200)
                ka, kt, sa, lignes, kc = arc_zones(r["vol_id"], r["lat_fin"], r["lon_fin"], r["fin"], X[0], X[1], max(t_b, r["fin"] + 60),
                                                   hors_croisiere_debut=hors_croisiere(al),
                                                   hors_croisiere_fin=d + 1 if jamais else MONTEE_KM)
                r["km_arc_arr"] = d; t_arcs += max(t_b, r["fin"] + 60) - r["fin"]
            if lignes:
                r["km_afrique"] += ka; r["km_terre_afrique"] += kt; r["s_afrique"] += sa
                r["km_complete"] += ka
                r["km_afrique_croisiere"] = (r["km_afrique_croisiere"] if fini(r["km_afrique_croisiere"]) else 0.0) + kc
                lignes_completion.extend(lignes)
                completes.add(r["vol_id"])
        if t_arcs > 0:   # la part observée porte sur toute la durée tracée, arcs complétés compris
            r["part_observee"] = r["part_observee"] * r["duree_s"] / max(1.0, r["duree_s"] + t_arcs)
    if lignes_completion:
        p = pd.concat([p, pd.DataFrame(lignes_completion, columns=p.columns)], ignore_index=True)
    p = fusionner_passages(p, completes)
    v = pd.DataFrame(V, columns=list(v.columns) + ["km_arc_dep", "km_arc_arr", "n_rectifies"])
    del V

    # Vols retenus : passés par l'espace africain (observé ou estimé) ou partis / arrivés en Afrique.
    v["dep_zone"] = [zone_aeroport(c, i) for c, i in zip(v.dep_aeroport, v.dep_pays)]
    v["arr_zone"] = [zone_aeroport(c, i) for c, i in zip(v.arr_aeroport, v.arr_pays)]
    retenu = v.touche_afrique | (v.km_afrique > 0) | v.dep_zone.isin(["afrique", "eu_afrique"]) | v.arr_zone.isin(["afrique", "eu_afrique"])
    # Boucles sur place de moins de 5 min (même aéroport aux deux bouts, quelle que soit la source) : émetteurs au
    # sol, essais de transpondeur, rotations déduites à tort, pas des vols (2 053 « vols » FSIA→FSIA de 3 min). Les
    # fragments en montée ou en descente nette n'en sont plus (étape 1 ter).
    boucle = v.dep_aeroport.notna() & (v.dep_aeroport == v.arr_aeroport) & (v.duree_s < BOUCLE_MIN_S)
    v = v[retenu & ~boucle].reset_index(drop=True)
    # Journée d'un vol = celle de son DÉBUT (UTC), et non celle du fichier où son premier morceau a été lu (un morceau
    # à cheval sur minuit, resté sans morceau de la veille, est lu dans le fichier du lendemain) ; à défaut, si cette
    # journée n'est pas lue, celle du fichier : tout vol écrit appartient à une journée lue.
    jd = pd.to_datetime(v.debut.astype("int64"), unit="s", utc=True).dt.strftime("%Y-%m-%d")
    v["jour"] = np.where(jd.isin(lus_set), jd, v.jour)
    # Vols partis avant la période du jeu (journée de marge) : ils ne servent plus qu'au décompte des avions en vol
    # au début du premier jour (trous de la source).
    avant = v.loc[v.jour < jeu.DEBUT, ["debut", "fin"]].astype("int64")
    # Vols de la tranche : partis pendant la tranche. Ceux des journées de marge ne servaient qu'au recollage et aux
    # rotations ; un vol parti la veille du premier jour et recollé à son morceau du premier jour porte la date de la
    # veille et sort avec elle (il est dans la tranche d'avant). Leurs traversées et leurs recollages sortent aussi.
    v = v[(v.jour >= d0) & (v.jour <= d1)].reset_index(drop=True)
    assert not v.vol_id.duplicated().any(), f"vol_id en double dans la tranche {d0} → {d1} : {v.vol_id[v.vol_id.duplicated()].tolist()[:5]}"
    retenus = set(v.vol_id)
    p = p[p.vol_id.isin(retenus)].reset_index(drop=True)
    fusion = {k: m for k, m in fusion.items() if m in retenus}   # recollages des seuls vols retenus
    # Compteurs : sur les seuls vols écrits (jusqu'à la version 9, les rotations, la base de routes, l'aéroport le
    # plus proche et les rectifications étaient comptés au fil des boucles, vols écartés ensuite compris).
    sources = pd.concat([v.dep_source, v.arr_source])
    n_minuit = sum(1 for k in fusion if k in fusion_minuit)
    compteurs = {"remplis": int(((v.dep_source == "base_routes") | (v.arr_source == "base_routes")).sum()),
                 "rotations": int((sources == "rotation").sum()), "proches": int((sources == "proche").sum()),
                 "rectifies": int(v.n_rectifies.fillna(0).sum()), "completes": len(completes & retenus),
                 "recolles_minuit": n_minuit, "recolles_jour": len(fusion) - n_minuit,
                 **{f"veille_{k}": n for k, n in veille_cpt.items()}}
    return v, p, fusion, compteurs, avant


COLONNES_VOLS = ["vol_id", "jour", "icao", "immat", "type", "desc", "militaire", "indicatif", "compagnie_code", "compagnie", "categorie",
                 "categorie_libelle", "dep_aeroport", "dep_aeroport_nom", "dep_ville", "dep_pays", "dep_pays_nom", "dep_zone", "dep_source",
                 "arr_aeroport", "arr_aeroport_nom", "arr_ville", "arr_pays", "arr_pays_nom", "arr_zone", "arr_source",
                 "debut", "fin", "duree_s", "pays_survoles", "fir_traversees", "secteurs_traverses", "regions_traversees",
                 "km_afrique", "km_afrique_observe", "km_complete", "km_afrique_croisiere", "km_arc_dep", "km_arc_arr", "km_terre_afrique", "s_afrique", "survol_terre",
                 "observe_en_afrique", "part_observee", "trou_max_s", "n_points", "n_aberrants",
                 "lat_debut", "lon_debut", "alt_debut", "cap_debut", "lat_fin", "lon_fin", "alt_fin", "cap_fin", "alt_max", "mois"]
# Types imposés aux tables des tranches : une colonne entièrement vide dans une tranche (ou entière dans l'une, à
# virgule dans l'autre) ne doit pas changer de type d'une tranche à l'autre.
ENTIERS = ("debut", "fin", "duree_s", "n_points", "n_aberrants", "zone", "entree", "sortie")
BOOLEENS = ("militaire", "survol_terre", "observe_en_afrique", "zone_africaine", "estime")


def enrichir(v, p, aero, comp):
    """Colonnes de présentation des vols (catégorie, noms, zones traversées) et des traversées (nom, code, FIR du
    secteur, estimée) : rend les deux tables telles qu'elles sont écrites."""
    noms = META["noms_pays"]
    v["categorie"] = [categorie(a, b, c, d) for a, b, c, d in zip(v.dep_zone, v.arr_zone, v.dep_pays, v.arr_pays)]
    v["categorie_libelle"] = v["categorie"].map(CATEGORIES)
    v["dep_pays_nom"] = v["dep_pays"].map(lambda x: noms.get(x, x) if isinstance(x, str) else None)
    v["arr_pays_nom"] = v["arr_pays"].map(lambda x: noms.get(x, x) if isinstance(x, str) else None)
    v["dep_aeroport_nom"] = v["dep_aeroport"].map(lambda x: aero[x][3] if x in aero else None)
    v["arr_aeroport_nom"] = v["arr_aeroport"].map(lambda x: aero[x][3] if x in aero else None)
    v["dep_ville"] = v["dep_aeroport"].map(lambda x: aero[x][4] if x in aero else None)
    v["arr_ville"] = v["arr_aeroport"].map(lambda x: aero[x][4] if x in aero else None)
    v["compagnie_code"] = v["indicatif"].fillna("").str.extract(r"^([A-Z]{3})\d")[0]
    v["compagnie"] = v["compagnie_code"].map(lambda x: comp.get(x) if isinstance(x, str) else None)
    v["survol_terre"] = v["km_terre_afrique"] > 0
    v["observe_en_afrique"] = v["touche_afrique"]
    v["mois"] = v["jour"].str[:7]

    pays = META["pays"]; firs = META["firs"]; secteurs = META.get("secteurs", [{"id": "", "nom": "", "fir": ""}])

    def nom_zone(t, z):
        if t == "pays":
            return pays[z]["nom"]
        if t == "fir":
            return f"{firs[z]['nom']} ({firs[z]['id']})"
        if t == "secteur":
            return f"{secteurs[z]['nom']} ({secteurs[z]['id']})"
        return REGIONS[z]

    def code_zone(t, z):
        return {"pays": lambda: pays[z]["iso"], "fir": lambda: firs[z]["id"],
                "secteur": lambda: secteurs[z]["id"]}.get(t, lambda: str(z))()
    p["zone_nom"] = [nom_zone(t, z) for t, z in zip(p.type_zone, p.zone)]
    p["zone_code"] = [code_zone(t, z) for t, z in zip(p.type_zone, p.zone)]
    p["fir_du_secteur"] = [secteurs[z]["fir"] if t == "secteur" else None for t, z in zip(p.type_zone, p.zone)]
    p["zone_africaine"] = [(t != "pays") or pays[z]["afrique"] for t, z in zip(p.type_zone, p.zone)]
    p["estime"] = p["part_observee"] < 0.5
    for t, col in (("pays", "pays_survoles"), ("fir", "fir_traversees"), ("secteur", "secteurs_traverses"),
                   ("region", "regions_traversees")):
        sub = p[(p.type_zone == t) & p.zone_africaine].sort_values(["vol_id", "entree"])
        sub = sub.drop_duplicates(["vol_id", "zone_nom"])
        ordre = sub.groupby("vol_id", sort=False)["zone_nom"].agg(" > ".join)
        v[col] = v["vol_id"].map(ordre).fillna("")
    return v[COLONNES_VOLS], p


def ecrire_tranche(df, fichier):
    """Écrit la table d'une tranche (parquet) avec des types fixes : chaînes pour les colonnes entièrement vides,
    entiers et booléens imposés."""
    t = pa.Table.from_pandas(df, preserve_index=False)
    for k, champ in enumerate(t.schema):
        cible = (pa.int64() if champ.name in ENTIERS else pa.bool_() if champ.name in BOOLEENS
                 else pa.string() if pa.types.is_null(champ.type) else pa.float64() if pa.types.is_integer(champ.type) else None)
        if cible is not None and champ.type != cible:
            t = t.set_column(k, champ.name, t.column(k).cast(cible))
    pq.write_table(t.replace_schema_metadata(None), fichier, compression="zstd")


def assembler(con, morceaux, cible, ordre=""):
    """Réunit les tables des tranches en un seul fichier parquet, sans les charger en mémoire (duckdb, plafonné)."""
    liste = ",".join(f"'{m}'" for m in morceaux)
    provisoire = cible.with_name(cible.name + ".partiel")
    con.execute(f"copy (select * from read_parquet([{liste}], union_by_name=true){ordre}) to '{provisoire}' (format parquet, compression zstd)")
    os.replace(provisoire, cible)


def main():
    t_depart = time.time()
    # Journées LUES : celles de la période du jeu, plus la veille et le lendemain de la période quand ils existent
    # (marges : recollage de minuit et rotations aux bords). Journées du JEU (jours) : celles de la période ; un vol
    # appartient au jeu si sa date de début (UTC) est dans la période.
    lus = sorted(p.name for p in SORTIE.iterdir() if jeu.dans_periode_ou_marge(p.name) and journee_complete(p))
    jours = [j for j in lus if jeu.dans_periode(j)]
    marges = [j for j in lus if not jeu.dans_periode(j)]      # 0, 1 ou 2 journées : la marge absente n'est pas lue
    if not jours:
        print(f"aucune journée dans la période {jeu.DEBUT} → {jeu.FIN}")
        return
    FINAL.mkdir(exist_ok=True)
    (FINAL / "csv").mkdir(exist_ok=True)
    TRAVAIL.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    con.execute(f"SET memory_limit='{MEMOIRE_DUCKDB}'")
    con.execute(f"SET temp_directory='{TRAVAIL / 'duckdb'}'")
    ref = charger_reference(con, lus)

    # Tranche par tranche : chaque tranche lit ses journées, la veille et le lendemain, et écrit ses deux tables dans
    # le dossier de travail ; ne restent en mémoire que les recollages, les compteurs et les bornes des vols.
    tranches = decouper(jours)
    morceaux_v, morceaux_p, fusion, compteurs, bornes = [], [], {}, {}, []
    for cle, d0, d1 in tranches:
        lus_t = [j for j in lus if veille(d0) <= j <= lendemain(d1)]
        v, p, fusion_t, cpt, avant = consolider_tranche(con, lus_t, d0, d1, ref)
        bornes.append(avant)
        bornes.append(v[["debut", "fin"]].astype("int64"))
        communs = fusion.keys() & fusion_t.keys()
        assert not communs, f"recollage en double entre tranches : {sorted(communs)[:5]}"
        fusion.update(fusion_t)
        for k, n in cpt.items():
            compteurs[k] = compteurs.get(k, 0) + n
        if len(v):
            v, p = enrichir(v, p, ref["aero"], ref["comp"])
            ecrire_tranche(v, TRAVAIL / f"vols-{cle}.parquet")
            ecrire_tranche(p, TRAVAIL / f"passages-{cle}.parquet")
            morceaux_v.append(TRAVAIL / f"vols-{cle}.parquet")
            morceaux_p.append(TRAVAIL / f"passages-{cle}.parquet")
        print(f"tranche {cle} ({d0} → {d1}, {len(lus_t)} journées lues) : {len(v)} vols, {len(p)} traversées, "
              f"{time.time() - t_depart:.0f} s", file=sys.stderr, flush=True)
        del v, p, fusion_t, avant
    if not morceaux_v:
        print(f"aucun vol dans la période {jeu.DEBUT} → {jeu.FIN}")
        return
    # Trous de la source : jugés sur les journées du jeu, mais avec les vols partis avant la période (un vol parti la
    # veille du premier jour est en vol au début de celui-ci ; sans lui, chaque jeu commencerait par un faux trou).
    partielles = trous_source(pd.concat(bornes, ignore_index=True), jours, lus)
    del bornes
    ecrire_final(con, morceaux_v, morceaux_p, jours, fusion, compteurs, partielles, marges, ref["types_bas"], [t[0] for t in tranches])
    for f in morceaux_v + morceaux_p:
        f.unlink()
    for d in (TRAVAIL / "duckdb", TRAVAIL):
        try:
            d.rmdir()
        except OSError:
            pass                  # dossier absent ou non vide (autre contenu) : laissé


def ecrire_final(con, morceaux_v, morceaux_p, jours, fusion, compteurs, partielles, marges, types_bas, tranches):
    """Écrit le jeu (jeu.FINAL) à partir des tables des tranches. morceaux_v, morceaux_p : fichiers des tranches (vols
    du jeu seulement) ; fusion et compteurs : réunion et somme de ceux des tranches ; jours : journées du jeu lues ;
    partielles : trous de la source (trous_source) ; marges : journées lues hors période."""
    fv, fp = FINAL / "vols.parquet", FINAL / "passages.parquet"
    # Vols dans l'ordre (avion, début), comme les versions précédentes ; traversées dans l'ordre des tranches.
    assembler(con, morceaux_v, fv, " order by icao, debut, vol_id")
    assembler(con, morceaux_p, fp)
    (FINAL / "journees_partielles.json").write_text(json.dumps(partielles, indent=1))
    (FINAL / "fusions.json").write_text(json.dumps(fusion))
    con.execute(f"create or replace view v as select * from read_parquet('{fv}')")
    con.execute(f"create or replace view p as select * from read_parquet('{fp}')")
    n_vols, n_distincts = con.sql("select count(*), count(distinct vol_id) from v").fetchone()
    assert n_vols == n_distincts, f"vol_id en double dans {fv} : {n_vols - n_distincts}"
    for (mois,) in con.sql("select distinct mois from v order by mois").fetchall():
        g2 = con.execute("select * exclude (mois) from v where mois = ? order by icao, debut, vol_id", [mois]).df()
        g2["debut"] = pd.to_datetime(g2["debut"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
        g2["fin"] = pd.to_datetime(g2["fin"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
        g2.to_csv(FINAL / "csv" / f"vols_{mois}.csv", sep=";", decimal=",", index=False, encoding="utf-8-sig")
        del g2

    # Statistiques : un seul fil (les sommes de duckdb en parallèle changent au dernier chiffre d'un passage à
    # l'autre), ex æquo départagés par une clé, max() au lieu de any_value() : stats.json est reproductible.
    con.execute("SET threads=1")
    q = lambda s: con.sql(s).df().to_dict(orient="records")
    n_non_observes = con.sql("select count(*) from v where not observe_en_afrique").fetchone()[0]
    stats = {
        "jeu": jeu.NOM, "periode": {"debut": jeu.DEBUT, "fin": jeu.FIN, "n_jours_periode": jeu.N_JOURS_PERIODE},
        "marges_lues": list(marges), "version_consolidation": VERSION_CONSOLIDATION, "tranches": list(tranches),
        "jours": jours, "n_jours": len(jours), "n_vols": int(n_vols), "remplis_par_routes": compteurs["remplis"],
        "remplis_par_rotation": compteurs["rotations"], "remplis_par_proximite": compteurs["proches"],
        "trajectoires_completees": compteurs["completes"],
        "aeroports_rectifies_par_routes": compteurs["rectifies"],
        "journees_partielles_source": {j: x["minutes"] for j, x in partielles.items()},
        # recolles_minuit : TOUS les recollages (nom d'origine, gardé pour les lecteurs existants) = fusions.json ;
        # recollages_de_minuit : d'un fichier journalier au suivant ; recollages_meme_jour : coupures d'une même journée.
        "recolles_minuit": len(fusion), "recollages_de_minuit": compteurs["recolles_minuit"],
        "recollages_meme_jour": compteurs["recolles_jour"],
        # Morceaux des fichiers du jeu datés de la veille (base de temps J-1 dans l'archive de J) : écartés (entièrement
        # avant minuit), à cheval sur minuit dont contenus dans le morceau de la veille (écartés) et coupés puis recollés.
        "morceaux_de_la_veille": {k[7:]: n for k, n in compteurs.items() if k.startswith("veille_")},
        "types_plafond_bas": list(types_bas),
        "vols_non_observes_en_afrique": int(n_non_observes),
        "categories": q("select categorie, categorie_libelle, count(*) n, sum(km_afrique) km, sum(s_afrique)/3600 heures from v group by all order by n desc, categorie"),
        "par_mois": q("select mois, categorie, count(*) n from v group by all order by mois, categorie"),
        "par_jour": q("select jour, count(*) n, count(*) filter (where survol_terre) n_terre from v group by all order by jour"),
        "sources": q("select dep_source, arr_source, count(*) n from v group by all order by n desc, dep_source, arr_source"),
        "fir": q("""select zone_nom, zone_code, count(distinct vol_id) vols, sum(km) km, sum(km_croisiere) km_croisiere, sum(sortie-entree)/3600 heures,
                    sum(km*part_observee)/nullif(sum(km),0) part_observee from p where type_zone='fir' group by all order by vols desc, zone_code"""),
        "secteurs": q("""select zone_nom, zone_code, max(fir_du_secteur) fir, count(distinct vol_id) vols, sum(km) km,
                    sum(sortie-entree)/3600 heures, sum(km*part_observee)/nullif(sum(km),0) part_observee
                    from p where type_zone='secteur' group by all order by vols desc, zone_code"""),
        "pays_survoles": q("""select zone_nom, zone_code, count(distinct vol_id) vols, sum(km) km, sum(sortie-entree)/3600 heures,
                    sum(km*part_observee)/nullif(sum(km),0) part_observee from p where type_zone='pays' and zone_africaine group by all order by vols desc, zone_code"""),
        "regions": q("""select zone_nom, count(distinct vol_id) vols, sum(km) km, sum(sortie-entree)/3600 heures,
                    sum(km*part_observee)/nullif(sum(km),0) part_observee from p where type_zone='region' group by all order by vols desc, zone_nom"""),
        "paires_pays": q("""select dep_pays_nom, arr_pays_nom, categorie, count(*) n from v where dep_pays is not null and arr_pays is not null
                    group by all order by n desc, dep_pays_nom, arr_pays_nom, categorie limit 200"""),
        "routes": q("""select dep_aeroport, dep_ville, arr_aeroport, arr_ville, count(*) n from v where dep_aeroport is not null and arr_aeroport is not null
                    group by all order by n desc, dep_aeroport, arr_aeroport limit 100"""),
        "compagnies": q("select compagnie_code, max(compagnie) compagnie, count(*) n from v where compagnie_code is not null group by all order by n desc, compagnie_code limit 60"),
        "types": q("select type, max(\"desc\") modele, count(*) n from v where type<>'' group by all order by n desc, type limit 40"),
        "heures": q("select extract(hour from to_timestamp(debut)) h, count(*) n from v group by all order by h"),
        "militaires": int(con.sql("select count(*) from v where militaire").fetchone()[0]),
        "couverture": q("select avg(part_observee) part_temps, sum(km_afrique_observe)/sum(km_afrique) part_km, sum(km_complete)/sum(km_afrique) part_km_completee from v"),
    }
    af = sorted(AFRIQUE_ISO)
    stats["aeroports_afrique"] = con.execute("""select code, max(nom) nom, max(pays) pays, sum(n) mouvements from (
            select dep_aeroport code, dep_aeroport_nom nom, dep_pays_nom pays, count(*) n from v where list_contains(?, dep_pays) group by all
            union all select arr_aeroport, arr_aeroport_nom, arr_pays_nom, count(*) from v where list_contains(?, arr_pays) group by all)
            group by code order by mouvements desc, code limit 60""", [af, af]).df().to_dict(orient="records")
    (FINAL / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, default=float, indent=1))
    print(f"jeu « {jeu.NOM or 'origine'} » ({jeu.DEBUT} → {jeu.FIN}, {len(jours)} journées lues sur {jeu.N_JOURS_PERIODE}, "
          f"marges lues : {', '.join(marges) or 'aucune'}) : "
          f"{len(jours)} jours, {n_vols} vols ({len(fusion)} recollés, dont {compteurs['recolles_minuit']} à minuit, "
          f"{compteurs['rotations']} extrémités par rotation, "
          f"{compteurs['remplis']} vols complétés par la base de routes, {compteurs['proches']} extrémités par l'aéroport le plus proche, "
          f"{compteurs['completes']} trajectoires complétées, {n_non_observes} vols jamais captés en Afrique ; "
          f"consolidation version {VERSION_CONSOLIDATION}, {len(tranches)} tranche(s))")
    print("\n".join(f"{c['categorie']:<12} {c['n']}" for c in stats["categories"]))


if __name__ == "__main__":
    main()
