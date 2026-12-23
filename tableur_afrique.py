#!/usr/bin/env python3
"""tableur_afrique.py — les données de trafic « vols au-dessus de l'Afrique, année 2025 » en classeurs Excel (.xlsx).

Excel plafonne à 1 048 576 lignes par feuille et l'année compte 1 782 663 vols : les vols sont livrés UN CLASSEUR PAR MOIS
(≈ 125 000 à 164 000 lignes chacun, une feuille « vols » + une feuille « Lisez-moi » avec le dictionnaire des colonnes), et
un classeur de SYNTHÈSE réunit toutes les tables agrégées (catégories, mois, journées, FIR, secteurs, pays, régions, paires
de pays, liaisons, aéroports, compagnies, types, heures, sources des aéroports, tables FAB par FIR et par mois, charges
horaires, hubs, frontières, transferts). Les traversées de zones (passages.parquet, 16,9 millions de lignes) n'entrent pas
dans Excel : elles restent en Parquet / CSV ; les matrices D_jj′ sont déjà dans Vols-Afrique-2025-secteurs-et-D.xlsx.

Toutes les valeurs sont lues dans final-2025/ (vols.parquet, stats.json, journees_partielles.json) et fab-2025/ ; les heures
Unix (debut, fin) sont conservées et doublées de colonnes debut_utc / fin_utc en date-heure Excel (UTC). Lecture seule
sur les données ; écrit dans --sortie (défaut : tableaux-xlsx-2025/).

    VOLS_JEU=2025 nice -n 10 .venv/bin/python tableur_afrique.py [--sortie tableaux-xlsx-2025] [--mois 2025-03] [--synthese-seule]
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("VOLS_JEU", "2025")
ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
import duckdb                      # noqa: E402
import pandas as pd                # noqa: E402
import jeu                         # noqa: E402
from rapport import DICO_VOLS, dico_ordonne  # noqa: E402

FINAL, FAB = jeu.FINAL, jeu.FAB
LIMITE_EXCEL = 1_048_576
LARGEURS = {"vol_id": 22, "jour": 11, "icao": 8, "immat": 9, "type": 6, "desc": 22, "indicatif": 10, "compagnie_code": 8, "compagnie": 24,
            "categorie": 12, "categorie_libelle": 34, "dep_aeroport": 9, "dep_aeroport_nom": 30, "dep_ville": 16, "dep_pays": 7, "dep_pays_nom": 16,
            "dep_zone": 10, "dep_source": 12, "arr_aeroport": 9, "arr_aeroport_nom": 30, "arr_ville": 16, "arr_pays": 7, "arr_pays_nom": 16,
            "arr_zone": 10, "arr_source": 12, "debut": 11, "fin": 11, "debut_utc": 19, "fin_utc": 19, "duree_s": 8, "pays_survoles": 36,
            "fir_traversees": 40, "secteurs_traverses": 30, "regions_traversees": 30}


def fr(n):
    """1782663 → 1 782 663 (espace fine insécable)."""
    return f"{n:,}".replace(",", "\u202f")


def sans_renvois(texte):
    """Le dictionnaire du rapport renvoie à des sections (« § @@cle@@ ») : ici, « (voir le rapport) »."""
    t = re.sub(r",\s*§ @@[a-z0-9_]+@@\)", ", voir le rapport PDF)", texte)
    t = re.sub(r"\s*\(§ @@[a-z0-9_]+@@\)", " (voir le rapport PDF)", t)
    return re.sub(r"§ @@[a-z0-9_]+@@", "voir le rapport PDF", t)


def feuille_lisezmoi(writer, colonnes, mois=None, n=None):
    dico = [(a, sans_renvois(b), c) for a, b, c in dico_ordonne(DICO_VOLS, [c for c in colonnes if c not in ("debut_utc", "fin_utc")])]
    dico.insert(0, ("debut_utc, fin_utc", "Les mêmes instants que debut et fin, en date-heure Excel (UTC)", "date-heure UTC"))
    lignes = [["Vols au-dessus de l’Afrique — année 2025" + (f" — mois {mois}" if mois else ""), "", ""],
              [("Un vol par ligne ; " + (f"{n:,}".replace(",", " ") + " vols du mois " if n else "") + "(date UTC du début du vol). Heures en UTC. "
                "Données : adsb.lol globe_history (ODbL 1.0), consolidation version 10 (05/10/2026). Ce sont les vols CAPTÉS par les récepteurs "
                "ADS-B bénévoles, pas tout le trafic : ~29 % des km reposent sur des positions reçues, le reste est estimé le long de la route ; "
                "les vols jamais captés manquent (voir le rapport Vols-Afrique-2025-rapport.pdf, chapitre 3)."), "", ""],
              ["", "", ""], ["Colonne", "Signification", "Unité"]] + [list(x) for x in dico]
    df = pd.DataFrame(lignes)
    df.to_excel(writer, sheet_name="Lisez-moi", index=False, header=False)
    ws = writer.sheets["Lisez-moi"]
    ws.set_column(0, 0, 30)
    ws.set_column(1, 1, 110)
    ws.set_column(2, 2, 16)


def dictionnaire_excel(colonnes):
    """Dictionnaire des colonnes du classeur : celui du rapport (DICO_VOLS), adapté à Excel — debut et fin sont des secondes Unix
    (les dates sont dans debut_utc / fin_utc, placées juste après), chaînes vides = cellules blanches, réels à 16 chiffres."""
    base = [(a, sans_renvois(b), c) for a, b, c in dico_ordonne(DICO_VOLS, [c for c in colonnes if c not in ("debut_utc", "fin_utc")])]
    out = []
    for a, b, c in base:
        if a == "debut":
            a, b, c = "debut", "Heure de la première position du vol, en secondes Unix UTC (la même en date-heure dans debut_utc)", "s"
        elif a == "fin":
            a, b, c = "fin", "Heure de la dernière position du vol, en secondes Unix UTC (la même en date-heure dans fin_utc)", "s"
        out.append((a, b, c))
        if a == "fin":
            out.append(("debut_utc, fin_utc", "Les mêmes instants que debut et fin, en date-heure Excel (UTC ; Excel ne porte pas de fuseau)", "date-heure UTC"))
    out.append(("(toutes)", "Cellule blanche = valeur absente ou vide dans le Parquet ; nombres décimaux écrits à 16 chiffres significatifs "
                            "(écart au Parquet < 1e-11, invisible dans Excel qui en affiche 15) ; booléens VRAI/FAUX ; textes tels quels", "—"))
    return out


COLONNES_LEGERES = ["vol_id", "jour", "icao", "immat", "type", "militaire", "indicatif", "compagnie_code", "compagnie", "categorie",
                    "dep_aeroport", "dep_ville", "dep_pays", "dep_source", "arr_aeroport", "arr_ville", "arr_pays", "arr_source",
                    "debut_utc", "fin_utc", "duree_s", "fir_traversees", "km_afrique", "km_afrique_observe", "km_afrique_croisiere",
                    "part_observee", "observe_en_afrique", "alt_max"]


def classeur_leger(con, mois, moitie, sortie):
    """Version LÉGÈRE : {len(COLONNES_LEGERES)} colonnes essentielles, un classeur par demi-mois (≈ 60-85 000 lignes, ≈ 2 millions de
    cellules, 8-12 Mo) : s'ouvre dans Google Sheets (limite 10 millions de cellules), dans Excel sur téléphone et dans Numbers,
    là où les classeurs complets (58 colonnes, 55-73 Mo) ne passent pas. Mêmes valeurs que le classeur complet du mois."""
    import xlsxwriter
    t0 = time.time()
    cond = "cast(substr(jour, 9, 2) as int) <= 15" if moitie == 1 else "cast(substr(jour, 9, 2) as int) > 15"
    df = con.execute(f"select * from read_parquet('{FINAL / 'vols.parquet'}') where mois = ? and {cond} order by debut, vol_id", [mois]).df()
    n = len(df)
    df["debut_utc"] = pd.to_datetime(df["debut"], unit="s", utc=True).dt.tz_localize(None)
    df["fin_utc"] = pd.to_datetime(df["fin"], unit="s", utc=True).dt.tz_localize(None)
    df = df[COLONNES_LEGERES]
    colonnes = list(df.columns)
    i_dates = [colonnes.index("debut_utc"), colonnes.index("fin_utc")]
    jours = f"{mois}-01 au {mois}-15" if moitie == 1 else f"{mois}-16 au {mois}-{df['jour'].max()[8:10] if n else '31'}"
    chemin = sortie / f"Vols-Afrique-2025-leger-{mois}-{'a' if moitie == 1 else 'b'}.xlsx"
    wb = xlsxwriter.Workbook(str(chemin), {"constant_memory": True})
    gras = wb.add_format({"bold": True, "bg_color": "#efeee9", "border": 1, "border_color": "#c9c8c2"})
    fmt_date = wb.add_format({"num_format": "yyyy-mm-dd hh:mm:ss"})
    ws = wb.add_worksheet("vols")
    ws.write_row(0, 0, colonnes, gras)
    for i, c in enumerate(colonnes):
        ws.set_column(i, i, LARGEURS.get(c, 10))
    obj = df.astype(object).where(pd.notna(df), None)
    for k, ligne in enumerate(obj.itertuples(index=False, name=None), start=1):
        for j, v in enumerate(ligne):
            if v is None or v == "":
                continue
            if j in i_dates:
                ws.write_datetime(k, j, v.to_pydatetime() if hasattr(v, "to_pydatetime") else v, fmt_date)
            elif isinstance(v, bool):
                ws.write_boolean(k, j, v)
            elif isinstance(v, (int, float)):
                ws.write_number(k, j, v)
            else:
                ws.write_string(k, j, str(v))
    ws.autofilter(0, 0, n, len(colonnes) - 1)
    ws.freeze_panes(1, 0)
    dico = [x for x in dictionnaire_excel(colonnes + ["debut", "fin"]) if x[0].split(",")[0] in colonnes or x[0] == "(toutes)"]
    lm = wb.add_worksheet("Lisez-moi")
    lm.set_column(0, 0, 30); lm.set_column(1, 1, 110); lm.set_column(2, 2, 16)
    lm.write_row(0, 0, [f"Vols au-dessus de l’Afrique — année 2025 — version légère, vols du {jours}"], gras)
    lm.write_row(1, 0, [f"Un vol par ligne ; {fr(n)} vols (date UTC du début). {len(colonnes)} colonnes essentielles sur les 58 du classeur complet "
                        f"Vols-Afrique-2025-vols-{mois}.xlsx (mêmes valeurs ; les colonnes manquantes — pays survolés, secteurs, positions, km de terre… — y sont). "
                        "Heures en UTC. Données : adsb.lol globe_history (ODbL 1.0), consolidation version 10 (05/10/2026). Vols CAPTÉS par les récepteurs ADS-B "
                        "bénévoles, pas tout le trafic : ~29 % des km sur positions reçues, le reste estimé le long de la route ; les vols jamais captés manquent "
                        "(rapport Vols-Afrique-2025-rapport.pdf, chapitre 3)."])
    lm.write_row(3, 0, ["Colonne", "Signification", "Unité"], gras)
    for k, (a, b, c) in enumerate(dico, start=4):
        lm.write_row(k, 0, [a, b, c])
    wb.close()
    print(f"  {chemin.name} : {n} vols, {chemin.stat().st_size / 1e6:.1f} Mo, {time.time() - t0:.0f} s", flush=True)
    return n


def classeur_mois(con, mois, sortie):
    """Un classeur par mois, écrit ligne par ligne en mode « constant_memory » de xlsxwriter (pandas.to_excel écrit colonne par
    colonne, ce que ce mode n'accepte pas : l'essai du 13/10 n'avait gardé que la première colonne)."""
    import xlsxwriter
    t0 = time.time()
    df = con.execute(f"select * from read_parquet('{FINAL / 'vols.parquet'}') where mois = ? order by debut, vol_id", [mois]).df()
    n = len(df)
    assert n < LIMITE_EXCEL, f"{mois} : {n} lignes, au-dessus de la limite d'Excel"
    df = df.drop(columns=["mois"])
    pos = list(df.columns).index("fin") + 1
    df.insert(pos, "debut_utc", pd.to_datetime(df["debut"], unit="s", utc=True).dt.tz_localize(None))
    df.insert(pos + 1, "fin_utc", pd.to_datetime(df["fin"], unit="s", utc=True).dt.tz_localize(None))
    colonnes = list(df.columns)
    i_dates = [colonnes.index("debut_utc"), colonnes.index("fin_utc")]
    chemin = sortie / f"Vols-Afrique-2025-vols-{mois}.xlsx"
    wb = xlsxwriter.Workbook(str(chemin), {"constant_memory": True, "nan_inf_to_errors": False})
    gras = wb.add_format({"bold": True, "bg_color": "#efeee9", "border": 1, "border_color": "#c9c8c2"})
    fmt_date = wb.add_format({"num_format": "yyyy-mm-dd hh:mm:ss"})
    ws = wb.add_worksheet("vols")
    ws.write_row(0, 0, colonnes, gras)
    for i, c in enumerate(colonnes):
        ws.set_column(i, i, LARGEURS.get(c, 10))
    # valeurs Python : NaN → cellule vide ; entiers numpy → int ; dates → datetime
    obj = df.astype(object).where(pd.notna(df), None)
    for k, ligne in enumerate(obj.itertuples(index=False, name=None), start=1):
        ligne = list(ligne)
        for j in i_dates:
            d = ligne[j]
            ligne[j] = None
            if d is not None:
                ws.write_datetime(k, j, d.to_pydatetime() if hasattr(d, "to_pydatetime") else d, fmt_date)
        for j, v in enumerate(ligne):
            if v is None or v == "" or j in i_dates:      # NULL et chaîne vide : cellule blanche
                continue
            if isinstance(v, bool):
                ws.write_boolean(k, j, v)
            elif isinstance(v, (int, float)):
                ws.write_number(k, j, v)
            else:
                ws.write_string(k, j, str(v))
    ws.autofilter(0, 0, n, len(colonnes) - 1)
    ws.freeze_panes(1, 0)
    # feuille Lisez-moi (petite : écrite ligne par ligne aussi)
    dico = dictionnaire_excel(colonnes)
    lm = wb.add_worksheet("Lisez-moi")
    lm.set_column(0, 0, 30); lm.set_column(1, 1, 110); lm.set_column(2, 2, 16)
    lm.write_row(0, 0, [f"Vols au-dessus de l’Afrique — année 2025 — mois {mois}"], gras)
    lm.write_row(1, 0, [f"Un vol par ligne ; {fr(n)} vols du mois (date UTC du début du vol). Heures en UTC. Données : adsb.lol globe_history (ODbL 1.0), "
                        "consolidation version 10 (05/10/2026). Ce sont les vols CAPTÉS par les récepteurs ADS-B bénévoles, pas tout le trafic : ~29 % des km "
                        "reposent sur des positions reçues, le reste est estimé le long de la route ; les vols jamais captés manquent (voir le rapport "
                        "Vols-Afrique-2025-rapport.pdf, chapitre 3)."])
    lm.write_row(3, 0, ["Colonne", "Signification", "Unité"], gras)
    for k, (a, b, c) in enumerate(dico, start=4):
        lm.write_row(k, 0, [a, b, c])
    wb.close()
    print(f"  {chemin.name} : {n} vols, {chemin.stat().st_size / 1e6:.1f} Mo, {time.time() - t0:.0f} s", flush=True)
    return n


def lire_csv(p):
    """CSV du paquet FAB sans conversion des chaînes « NA » (Namibie) en valeur manquante : seule la cellule vide est manquante."""
    return pd.read_csv(p, keep_default_na=False, na_values=[""])


def ecrire(w, nom, df, largeurs=None, note=None):
    """Une feuille de synthèse : en-tête gras, volets figés, filtre, largeurs."""
    df.to_excel(w, sheet_name=nom, index=False, freeze_panes=(1, 0), startrow=0)
    ws = w.sheets[nom]
    if len(df):
        ws.autofilter(0, 0, len(df), max(0, len(df.columns) - 1))
    for i, c in enumerate(df.columns):
        larg = (largeurs or {}).get(c)
        if larg is None:
            maxi = max([len(str(c))] + [len(str(x)) for x in df[c].head(200).tolist()])
            larg = min(60, max(8, int(maxi * 1.05) + 2))
        ws.set_column(i, i, larg)


def classeur_synthese(con, sortie, n_par_mois):
    s = json.loads((FINAL / "stats.json").read_text(encoding="utf-8"))
    part = json.loads((FINAL / "journees_partielles.json").read_text(encoding="utf-8"))
    I = json.loads((FAB / "instance_fab.json").read_text(encoding="utf-8"))
    chemin = sortie / "Vols-Afrique-2025-tableaux.xlsx"
    couv = s["couverture"][0]
    cat = {c["categorie"]: c for c in s["categories"]}
    N = s["n_vols"]
    resume = [
        ("Période", f"{jeu.DEBUT} → {jeu.FIN} (UTC), {s['n_jours']} journées ; marges lues : {', '.join(s.get('marges_lues', []))}"),
        ("Vols liés à l’Afrique", N), ("Vols par jour", round(N / s["n_jours"], 1)),
        ("Vols dans N_FLT (traversée d’une FIR africaine, longueur > 0)", I["N_FLT"]),
        ("Km au-dessus de l’Afrique", round(sum(c["km"] for c in s["categories"]))),
        ("Heures au-dessus de l’Afrique", round(sum(c["heures"] for c in s["categories"]))),
        ("Part des km sur positions reçues", round(couv["part_km"], 4)), ("Part des km complétés jusqu’à l’aéroport", round(couv["part_km_completee"], 4)),
        ("Part de la durée tracée couverte par des positions reçues", round(couv["part_temps"], 4)),
        ("Vols intérieurs (même pays)", cat.get("interieur", {}).get("n")), ("Vols intra-africains (deux pays)", cat.get("intra", {}).get("n")),
        ("Départs vers l’extérieur", cat.get("depart", {}).get("n")), ("Arrivées depuis l’extérieur", cat.get("arrivee", {}).get("n")),
        ("Survols purs", cat.get("survol", {}).get("n")), ("Canaries, Madère, Ceuta, Melilla", cat.get("eu_afrique", {}).get("n")),
        ("Indéterminés (un bout inconnu)", cat.get("indetermine", {}).get("n")),
        ("Vols militaires signalés", s["militaires"]), ("Vols jamais captés au-dessus de l’Afrique (route annoncée)", s["vols_non_observes_en_afrique"]),
        ("Vols complétés par la base de routes", s["remplis_par_routes"]), ("Extrémités par rotation", s["remplis_par_rotation"]),
        ("Extrémités par aéroport le plus proche", s["remplis_par_proximite"]), ("Trajectoires complétées (arc jusqu’à l’aéroport)", s["trajectoires_completees"]),
        ("Vols recollés (fusions)", s["recolles_minuit"]), ("… dont à minuit", s.get("recollages_de_minuit")), ("… dont même journée", s.get("recollages_meme_jour")),
        ("Journées partielles à la source", len(part)), ("Version de la consolidation", s["version_consolidation"]),
        ("Source", "adsb.lol globe_history 2025 (ODbL 1.0) ; limites VATSpy ; aéroports OurAirports ; routes VRS"),
        ("Rapport complet", "Vols-Afrique-2025-rapport.pdf (Drive Vols-Afrique/annee-2025/)"),
    ]
    with pd.ExcelWriter(chemin, engine="xlsxwriter", datetime_format="yyyy-mm-dd hh:mm:ss") as w:
        w.book.add_worksheet("Lisez-moi")          # créée en premier : première position, noms définis des filtres alignés
        feuilles = []
        lisez = [["Vols au-dessus de l’Afrique — année 2025 — tables de synthèse", ""],
                 ["Toutes les valeurs viennent de final-2025/stats.json, journees_partielles.json et du paquet fab-2025/ (livraison du 05/10/2026, consolidation version 10). "
                  "Les vols eux-mêmes sont dans les classeurs mensuels Vols-Afrique-2025-vols-AAAA-MM.xlsx ; les traversées de zones (16,9 millions de lignes) "
                  "restent en Parquet (tableaux/passages.parquet) ; les matrices D_jj′ sont dans Vols-Afrique-2025-secteurs-et-D.xlsx. "
                  "Réserve de lecture : vols CAPTÉS (minorants), ~29 % des km sur positions reçues, réseau de récepteurs × 1,39 dans l’année.", ""],
                 ["", ""], ["Feuille", "Contenu"]]

        def ajoute(nom, df, contenu, largeurs=None):
            ecrire(w, nom, df, largeurs)
            lisez.append([nom, contenu])

        ajoute("Résumé", pd.DataFrame(resume, columns=["Grandeur", "Valeur"]), "chiffres clés de l’année", {"Grandeur": 62, "Valeur": 70})
        ajoute("Catégories", pd.DataFrame(s["categories"]).rename(columns={"n": "vols", "km": "km_afrique", "heures": "heures_afrique"}),
               "vols, km et heures par catégorie")
        pm = pd.DataFrame(s["par_mois"]).pivot_table(index="mois", columns="categorie", values="n", aggfunc="sum", fill_value=0).reset_index()
        pm["total"] = pm.drop(columns="mois").sum(axis=1)
        import calendar
        pm["jours_calendaires"] = pm["mois"].map(lambda m: calendar.monthrange(int(m[:4]), int(m[5:7]))[1])
        pm["vols_par_jour"] = (pm["total"] / pm["jours_calendaires"]).round(1)
        ajoute("Par mois (catégories)", pm, "vols par mois et par catégorie (date UTC du début)")
        fpm = lire_csv(FAB / "par_mois.csv")
        ajoute("Par mois (FAB)", fpm, "par mois : journées, N_FLT, vols par jour, km, croisière, part observée, N_C (11), ρ_max, transferts (fab-2025/par_mois.csv)")
        pj = pd.DataFrame(s["par_jour"]).rename(columns={"n": "vols", "n_terre": "vols_survolant_une_terre"})
        pj["journee_partielle_min"] = pj["jour"].map(lambda j: part.get(j, {}).get("minutes", 0) if part else 0)
        JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
        pj["jour_semaine"] = pd.to_datetime(pj["jour"]).dt.weekday.map(lambda i: JOURS[i])
        ajoute("Par jour", pj, "vols commencés chaque journée UTC, minutes de trous de la source")
        fir = pd.DataFrame(s["fir"]).rename(columns={"vols": "vols_distincts", "km": "km_total", "heures": "heures_total", "part_observee": "part_km_observee"})
        ajoute("FIR (trafic)", fir, "par FIR : vols distincts, km, km de croisière, heures, part observée (stats.json)")
        ajoute("FIR (paquet FAB)", lire_csv(FAB / "fir.csv"), "fir.csv : j, aire, NFLI, C_j, charges horaires, aéroports… (toutes les colonnes)")
        sec = pd.DataFrame(s["secteurs"]).rename(columns={"vols": "vols_distincts", "km": "km_total", "heures": "heures_total", "part_observee": "part_km_observee"})
        ajoute("Secteurs (trafic)", sec, "par secteur VATSpy : vols distincts, km, heures, part observée")
        ajoute("Secteurs (paquet FAB)", lire_csv(FAB / "secteur.csv"), "secteur.csv : toutes les colonnes")
        ajoute("FIR par mois", lire_csv(FAB / "fir_par_mois.csv"), "par mois et par FIR : vols, vols par jour, km, croisière, part observée")
        ajoute("Pays survolés", pd.DataFrame(s["pays_survoles"]).rename(columns={"vols": "vols_distincts", "km": "km_total", "heures": "heures_total", "part_observee": "part_km_observee"}),
               "par pays africain survolé : vols distincts, km, heures, part observée")
        ajoute("Régions", pd.DataFrame(s["regions"]).rename(columns={"vols": "vols_distincts", "km": "km_total", "heures": "heures_total", "part_observee": "part_km_observee"}),
               "par région ONU")
        ajoute("Paires de pays", pd.DataFrame(s["paires_pays"]).rename(columns={"n": "vols"}), "200 premières paires (pays de départ, pays d’arrivée, catégorie)")
        ajoute("Liaisons", pd.DataFrame(s["routes"]).rename(columns={"n": "vols"}), "100 premières liaisons entre aéroports connus aux deux bouts")
        ajoute("Aéroports africains", pd.DataFrame(s["aeroports_afrique"]), "60 premiers aéroports africains par mouvements (départs + arrivées identifiés)")
        ajoute("Compagnies", pd.DataFrame(s["compagnies"]).rename(columns={"n": "vols"}), "60 premières compagnies (code OACI de l’indicatif)")
        ajoute("Types d’avions", pd.DataFrame(s["types"]).rename(columns={"n": "vols"}), "40 premiers types OACI")
        ajoute("Heures", pd.DataFrame(s["heures"]).rename(columns={"h": "heure_utc_debut", "n": "vols"}), "vols par heure UTC de début")
        ajoute("Sources des aéroports", pd.DataFrame(s["sources"]).rename(columns={"n": "vols"}), "origine des aéroports de départ et d’arrivée (observe, rotation, base_routes, proche, bas-sans-aeroport, inconnu)")
        if part:
            ajoute("Journées partielles", pd.DataFrame([{"jour": j, "minutes": x.get("minutes"), "trous_s_depuis_minuit": json.dumps(x.get("trous"))} for j, x in sorted(part.items())]),
                   "journées où l’archive de la source est incomplète")
        for f, nom, contenu in [("hubs.csv", "Hubs", "aéroports classés par mouvements, avec FIR et secteur (amorces de l’heuristique)"),
                                ("charge_horaire_fir.csv", "Charges horaires FIR", "vols simultanés moyens et maximaux, entrées, par FIR et heure UTC"),
                                ("charge_horaire_secteur.csv", "Charges horaires secteurs", "idem par secteur"),
                                ("fir_frontieres.csv", "Frontières FIR", "paires de FIR adjacentes : frontière en escalier (km), contact ponctuel, D, transferts"),
                                ("secteur_frontieres.csv", "Frontières secteurs", "idem pour les secteurs"),
                                ("T_fir.csv", "Transferts FIR (T)", "transferts directs FIR → FIR (lignes = de, colonnes = vers ; EXT, SOL, INC)"),
                                ("T_secteur.csv", "Transferts secteurs (T)", "idem pour les secteurs"),
                                ("D_fir_par_mois.csv", "D FIR par mois", "paires de FIR : D de chaque mois"),
                                ("T_fir_par_mois.csv", "T FIR par mois", "transferts directs de chaque mois")]:
            p = FAB / f
            if p.exists():
                ajoute(nom, lire_csv(p), contenu + f" ({f})")
        lisez += [["", ""],
                  ["Unités", "km = kilomètres ; heures = heures décimales ; part_* et « Part des km… » = fractions de 0 à 1 (0,2932 = 29,32 %) ; D et T = vols sur l’année ; "
                             "charges = vols simultanés (moyenne ou maximum par heure UTC) ; entrees_moy = entrées par heure UTC ; A_km2 = km² ; frontiere_km = longueur en escalier sur la grille (km)."],
                  ["Deux comptes par FIR", "vols_distincts (feuilles « trafic », stats.json) = tous les vols liés à l’Afrique ayant touché la zone ; n_vols (feuilles « paquet FAB ») = vols de N_FLT "
                                           "(traversée de longueur > 0 d’une FIR) : d’où de petits écarts (ex. GMMM 566 017 contre 565 925)."],
                  ["Colonnes FAB", "La signification des colonnes des feuilles « paquet FAB », « Par mois (FAB) », charges, hubs, frontières et transferts est dans fab/LISEZMOI_FAB.txt (dossier Drive)."],
                  ["Clé des vols", "vol_id (classeurs mensuels) = clé de tableaux/vols.parquet et de tableaux/passages.parquet ; adresse OACI de l’avion + « - » + heure Unix de la première position."],
                  ["Ordre des zones", "Les feuilles FAB gardent l’ordre de l’instance (colonne j) ; les feuilles « trafic » sont triées par vols décroissants."],
                  ["Dictionnaire", "La signification des colonnes des vols est dans la feuille Lisez-moi de chaque classeur mensuel et dans le rapport PDF (annexe A)."],
                  ["Réserves", "Vols CAPTÉS par des récepteurs bénévoles (minorants) ; ~29 % des km sur positions reçues, le reste estimé le long de la route ; "
                               "réseau de récepteurs × 1,39 entre le premier et le dernier trimestre : une hausse dans l’année est d’abord un effet de couverture (rapport, chapitre 3)."]]
        pd.DataFrame(lisez).to_excel(w, sheet_name="Lisez-moi", index=False, header=False)
        ws = w.sheets["Lisez-moi"]
        ws.set_column(0, 0, 28)
        ws.set_column(1, 1, 120)
        ws.activate()
    print(f"  {chemin.name} : {chemin.stat().st_size / 1e6:.1f} Mo", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sortie", default=str(ICI / "tableaux-xlsx-2025"))
    ap.add_argument("--mois", action="append", help="limiter aux mois donnés (AAAA-MM), répétable")
    ap.add_argument("--synthese-seule", action="store_true")
    ap.add_argument("--leger", action="store_true", help="version légère seulement : colonnes essentielles, un classeur par demi-mois, dans <sortie>/leger/")
    a = ap.parse_args()
    sortie = Path(a.sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET threads=2")
    mois = [m for (m,) in con.execute(f"select distinct mois from read_parquet('{FINAL / 'vols.parquet'}') order by 1").fetchall()]
    n_par_mois = {m: n for m, n in con.execute(f"select mois, count(*) from read_parquet('{FINAL / 'vols.parquet'}') group by 1").fetchall()}
    print(f"{sum(n_par_mois.values())} vols, {len(mois)} mois → {sortie}", flush=True)
    if a.leger:
        leg = sortie / "leger"
        leg.mkdir(parents=True, exist_ok=True)
        tot = 0
        for m in mois:
            if a.mois and m not in a.mois:
                continue
            tot += classeur_leger(con, m, 1, leg) + classeur_leger(con, m, 2, leg)
        (leg / "LISEZMOI-version-legere.txt").write_text(
            f"""Version LÉGÈRE des classeurs de vols (produite le {dt.date.today().strftime('%d/%m/%Y')}) : {fr(tot)} vols, {len(COLONNES_LEGERES)} colonnes essentielles
(identifiant, avion, indicatif, compagnie, catégorie, aéroports et pays de départ et d'arrivée, heures UTC, durée, FIR traversées,
km au-dessus de l'Afrique observés et de croisière, part observée, altitude maximale), UN CLASSEUR PAR DEMI-MOIS
(Vols-Afrique-2025-leger-AAAA-MM-a.xlsx : du 1er au 15 ; -b.xlsx : du 16 à la fin du mois ; 8 à 12 Mo, ≈ 2 millions de cellules).
Pourquoi : les classeurs complets Vols-Afrique-2025-vols-AAAA-MM.xlsx (58 colonnes, 55 à 73 Mo, 8 à 9 millions de cellules) ne
s'ouvrent ni dans l'aperçu de Google Drive, ni dans Google Sheets, ni dans Excel sur téléphone ; ils s'ouvrent dans Excel ou Numbers
sur un ordinateur, après téléchargement. Les deux versions portent exactement les mêmes vols et les mêmes valeurs ; les colonnes
absentes de la version légère (pays survolés, secteurs, régions, positions, km de terre, arcs, points reçus…) sont dans la version
complète et dans tableaux/vols.parquet. Feuille « Lisez-moi » dans chaque classeur.
""", encoding="utf-8")
        print(f"version légère : {tot} vols, {time.time() - t0:.0f} s", flush=True)
        return
    if not a.synthese_seule:
        for m in mois:
            if a.mois and m not in a.mois:
                continue
            classeur_mois(con, m, sortie)
    classeur_synthese(con, sortie, n_par_mois)
    mini, maxi = min(n_par_mois.values()), max(n_par_mois.values())
    (sortie / "LISEZMOI-tableaux-excel.txt").write_text(
        f"""Vols au-dessus de l'Afrique — année 2025 — classeurs Excel (produits le {dt.date.today().strftime('%d/%m/%Y')} par tableur_afrique.py)

Vols-Afrique-2025-vols-AAAA-MM.xlsx   un classeur par mois (Excel plafonne à 1 048 576 lignes par feuille ; l'année compte
                                      {fr(sum(n_par_mois.values()))} vols) : feuille « vols » (une ligne par vol, {len(n_par_mois)} mois de {fr(mini)} à {fr(maxi)}
                                      lignes, heures Unix et date-heure UTC, filtre automatique, volets figés ; cellule blanche =
                                      valeur absente) + feuille « Lisez-moi » (dictionnaire des colonnes et conventions).
Vols-Afrique-2025-tableaux.xlsx       les tables de synthèse : résumé, catégories, par mois, par jour, FIR, secteurs, pays, régions,
                                      paires de pays, liaisons, aéroports, compagnies, types, heures, sources, tables FAB (par mois,
                                      charges horaires, hubs, frontières, transferts). Feuille « Lisez-moi » en tête.
Vols-Afrique-2025-secteurs-et-D.xlsx  (dossier parent) les matrices D_jj', D croisière et l'adjacence, par FIR et par secteur.
Non convertibles en Excel : tableaux/passages.parquet (16,9 millions de traversées de zones) — lire avec DuckDB, pandas ou R.
Mêmes données que tableaux/vols.parquet et tableaux/csv/vols_AAAA-MM.csv (consolidation version 10, 05/10/2026).
""", encoding="utf-8")
    print(f"terminé en {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
