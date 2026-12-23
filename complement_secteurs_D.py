#!/usr/bin/env python3
"""complement_secteurs_D.py — complément aux rapports 2025 : la carte des secteurs de contrôle identifiés par leur code
et les matrices D_jj' de l'article (Zombré, Olanweraju, Krykhtine, Mora-Camino, « Designing extended air traffic
control areas », SBPO), imprimées dans un PDF et livrées dans un tableur.

Demande du 08/10/2026 (père de Juliette, à la lecture du rapport Brésil 2025) : « il n'y a pas la carte avec les
secteurs de contrôle identifiés par code et les D_jj' sont absents ». Le rapport Afrique 2025 a la carte des FIR
codées mais pas celle des secteurs, et décrit D_jj' sans l'imprimer : le complément est produit pour les deux jeux.

Aucun calcul nouveau : tout vient du paquet FAB livré (fab-2025/ ou vols-bresil/fab-br-2025/) et du référentiel
(ref/contours.json, ref/meta.json). Lecture seule sur ces dossiers ; écrit uniquement dans le dossier de sortie.

    .venv/bin/python complement_secteurs_D.py --jeu bresil-2025 [--html] [--sans-pdf]
    .venv/bin/python complement_secteurs_D.py --jeu afrique-2025
"""
import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("VOLS_JEU", "2025")   # rapport.py lit jeu.py à l'import ; seuls ses outils de style sont utilisés
ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import rapport as R                     # noqa: E402  (palette, Doc, svg, CSS, impression Chrome, formats français)
import matplotlib.pyplot as plt         # noqa: E402
import matplotlib.patheffects as pe     # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
import shapely                          # noqa: E402
from shapely.geometry import box, shape  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402

BR = ICI.parent / "vols-bresil"
FINE, INSEC = R.FINE, R.INSEC
nb, e = R.nb, R.e
LARGEUR = R.LARGEUR

JEUX = {
    "afrique-2025": dict(
        ref=ICI / "ref", fab=ICI / "fab-2025", sortie=ICI / "rapport-2025",
        pdf="Vols-Afrique-2025-complement-secteurs-D.pdf", xlsx="Vols-Afrique-2025-secteurs-et-D.xlsx",
        titre="Le trafic aérien au-dessus de l’Afrique", region="Afrique", flag="afrique", nom_fab="fab-2025/",
        rapport_principal="Vols-Afrique-2025-rapport.pdf", fenetre=(-38.0, -49.0, 78.0, 42.5), centre=(17.0, 0.0),
        courant="Vols au-dessus de l’Afrique · année 2025 · complément",
        source_fir="limites VATSpy (approximation communautaire des FIR OACI)",
        source_secteurs="subdivisions VATSpy de certaines FIR (42 secteurs dans 10 FIR)",
        note_secteurs=("Les 42 secteurs sont les subdivisions que VATSpy donne pour dix FIR (Alger, Accra, Kano, Tunis, "
                       "Le Cap, Johannesburg, Beira, Canarias, Casablanca, Le Caire). Ce sont des approximations "
                       "communautaires des secteurs publiés, pas les secteurs opérationnels officiels. Cinq découpages "
                       "OACI (Lagos, Agadir, Maputo, Accra océanique, Canarias océanique) sont ici des secteurs de leur FIR, "
                       "d’où 40 FIR au lieu de 45 (rapport principal, § 9.5)."),
    ),
    "bresil-2025": dict(
        ref=BR / "ref", fab=BR / "fab-br-2025", sortie=BR / "complement",
        pdf="Vols-Bresil-2025-complement-secteurs-D.pdf", xlsx="Vols-Bresil-2025-secteurs-et-D.xlsx",
        titre="Le trafic aérien au-dessus du Brésil", region="Brésil", flag="bresil", nom_fab="fab-br-2025/",
        rapport_principal="Vols-Bresil-2025-rapport.pdf", fenetre=(-76.0, -37.5, -8.0, 9.5), centre=(-45.0, -14.0),
        courant="Vols au-dessus du Brésil · année 2025 · complément",
        source_fir="DECEA, couche WFS ICA:fir (geoaisweb.decea.mil.br)",
        source_secteurs="DECEA, couche WFS ICA:SETOR_FIR collectée en octobre 2026 (84 zones en projection au sol)",
        note_secteurs=("Les 84 zones sont la projection au sol des secteurs DECEA (couche WFS ICA:SETOR_FIR, collectée en "
                       "octobre 2026) : 90 polygones, dont quatre paires de tranches verticales L/U fusionnées et deux "
                       "secteurs parents remplacés par leurs subdivisions (SBAZ_15 par 15A et 15B, SBBS_07 par 07A et 07B). "
                       "Deux secteurs, SBCW_06F et SBCW_18F, sont des volumes emboîtés dans SBCW_06 et SBCW_18 : la partition "
                       "les retranche de leur parent. La subdivision 15A/15B n’est attestée que sur les cartes L6 d’octobre et de "
                       "décembre 2025 ; la configuration réellement ouverte chaque jour de 2025 n’est pas certifiée. Les codes "
                       "sont ceux de la couche DECEA (SBxx_nn, suffixes A/B/C/F)."),
    ),
}

R_TERRE = 6371.0088
# Textes des cartes et des tableaux de matrices : français par défaut ; langue("en") pour la version anglaise du rapport brésilien.
TXT = {"fr": {"projection": "Projection azimutale équivalente de Lambert ({lon:g}°, {lat:g}°)", "km": "km",
              "legende_fir_sans": "FIR sans secteur dans le référentiel", "legende_fir_titre": "FIR découpées en secteurs",
              "legende_secteurs_titre": "FIR (nombre de secteurs)", "colorbar": "vols communs D_jj′ (échelle logarithmique)",
              "somme_toutes": "Σ toutes zones", "tableau": "Tableau"},
       "en": {"projection": "Lambert azimuthal equal-area projection ({lon:g}°, {lat:g}°)", "km": "km",
              "legende_fir_sans": "FIR without sectors in the reference", "legende_fir_titre": "FIRs split into sectors",
              "legende_secteurs_titre": "FIR (number of sectors)", "colorbar": "shared flights D_jj′ (log scale)",
              "somme_toutes": "Σ all zones", "tableau": "Table"}}
LANGUE = "fr"


def langue(code):
    """Choix de la langue des textes des cartes et des tableaux de matrices (« fr » ou « en »)."""
    global LANGUE
    LANGUE = code if code in TXT else "fr"


def T(cle, **kw):
    return TXT[LANGUE][cle].format(**kw)


MAX_COL_PAGE = 46      # au-delà, la matrice est découpée par blocs de FIR
COULEURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#c05ba6", "#6f5bc0", "#e34948", "#8d6e4a", "#3fb0c9", "#7a9a2e"]


def teinte(c, part=0.62):
    """Mélange d'une couleur de la palette avec le blanc (zones colorées sans assombrir les étiquettes)."""
    return tuple(part * np.array(to_rgb(c)) + (1 - part))


def cle_nat(code):
    """Tri naturel des codes : SBBS_01A, SBBS_02, …, SBBS_10A, SBBS_10B ; DAAA-NC, DAAA-NE…"""
    return tuple(int(x) if x.isdigit() else x for x in re.split(r"(\d+)", code))


def suffixe(code, fir):
    """Partie du code propre au secteur : SBBS_10A -> 10A, DAAA-SW -> SW ; code entier si la FIR n'y figure pas."""
    for sep in ("_", "-"):
        if code.startswith(fir + sep):
            return code[len(fir) + 1:]
    return code


# --------------------------------------------------------------------------------------------
# Données du paquet FAB
# --------------------------------------------------------------------------------------------
class Donnees:
    def __init__(self, J):
        self.J = J
        fab, ref = J["fab"], J["ref"]
        self.inst = json.loads((fab / "instance_fab.json").read_text(encoding="utf-8"))
        self.meta = json.loads((ref / "meta.json").read_text(encoding="utf-8"))
        self.contours = json.loads((ref / "contours.json").read_text(encoding="utf-8"))
        self.fir = pd.read_csv(fab / "fir.csv", dtype={"code": str})
        self.sec = pd.read_csv(fab / "secteur.csv", dtype={"code": str, "fir": str})
        self.fir = self.fir.sort_values("code", key=lambda s: s.map(cle_nat)).reset_index(drop=True)
        self.sec = self.sec.sort_values(["fir", "code"], key=lambda s: s.map(cle_nat)).reset_index(drop=True)
        self.codes_fir = list(self.fir.code)
        self.codes_sec = list(self.sec.code)
        self.firs_avec_secteurs = [f for f in self.codes_fir if f in set(self.sec.fir)]
        self.D_fir = self._matrice(fab / "D_fir.csv", self.codes_fir)
        self.D_fir_cr = self._matrice(fab / "D_fir_croisiere.csv", self.codes_fir)
        self.D_sec = self._matrice(fab / "D_secteur.csv", self.codes_sec)
        self.D_sec_cr = self._matrice(fab / "D_secteur_croisiere.csv", self.codes_sec)
        self.y_fir = self._matrice(fab / "adjacence_fir.csv", self.codes_fir)
        self.y_sec = self._matrice(fab / "adjacence_secteur.csv", self.codes_sec)
        self.voisines = {c: [c2 for c2 in self.codes_sec if self.y_sec.loc[c, c2] > 0] for c in self.codes_sec}
        self.voisines_fir = {c: [c2 for c2 in self.codes_fir if self.y_fir.loc[c, c2] > 0] for c in self.codes_fir}
        self.N_FLT = int(self.inst["N_FLT"])
        per = self.inst["periode"]
        self.premier, self.dernier, self.n_jours = per["premier_jour"], per["dernier_jour"], int(per["n_jours"])
        # Contrôles : symétrie, diagonale nulle, et cohérence avec l'instance (ordre de l'instance ≠ ordre d'impression)
        for nom, M in (("D_fir", self.D_fir), ("D_secteur", self.D_sec)):
            A = M.values
            assert np.array_equal(A, A.T), f"{nom} n'est pas symétrique"
            assert np.all(np.diag(A) == 0), f"{nom} : diagonale non nulle"
        for niveau, M, codes in (("fir", self.D_fir, self.codes_fir), ("secteurs", self.D_sec, self.codes_sec)):
            I = self.inst[niveau]
            ordre = [I["codes"].index(c) for c in codes]
            Di = np.array(I["D"])[np.ix_(ordre, ordre)]
            assert np.array_equal(Di, M.values), f"D {niveau} : CSV ≠ instance_fab.json"
        self.NC_fir = int(self.D_fir.values.sum())
        self.NC_sec = int(self.D_sec.values.sum())

    @staticmethod
    def _matrice(f, codes):
        M = pd.read_csv(f, index_col=0, dtype={"code": str})
        M.index = M.index.astype(str)
        M.columns = M.columns.astype(str)
        manque = [c for c in codes if c not in M.index or c not in M.columns]
        assert not manque, f"{f.name} : codes absents {manque[:5]}"
        return M.loc[codes, codes].astype(np.int64)

    def paires(self, M, y):
        """Nombre de paires non ordonnées à D > 0, dont non adjacentes."""
        A, Y = M.values, y.values
        iu = np.triu_indices(len(A), 1)
        pos = A[iu] > 0
        return int(pos.sum()), int((pos & (Y[iu] == 0)).sum())


# --------------------------------------------------------------------------------------------
# Cartes : projection azimutale équivalente de Lambert centrée sur la région
# --------------------------------------------------------------------------------------------
class Carte:
    def __init__(self, J, D):
        self.J = J
        lon_c, lat_c = J["centre"]
        self.lon_c, self.lat_c = lon_c, lat_c
        lon0, lat0, lon1, lat1 = J["fenetre"]
        cadre = box(lon0 - 20, max(-89.0, lat0 - 25), lon1 + 20, min(89.0, lat1 + 20))
        self.cadre = cadre
        c = D.contours
        flag = J["flag"]
        self.pays = []
        for f in c["pays"]:
            pth = self.chemin(shape(f["geom"]))
            if pth is not None:
                self.pays.append((f["iso"], bool(f.get(flag)), pth))
        self.fir, self.fir_geom, self.fir_point, self.fir_aire = {}, {}, {}, {}
        for f in c["fir"]:
            g = shape(f["geom"])
            g = g if g.is_valid else g.buffer(0)
            pth = self.chemin(g)
            if pth is None:
                continue
            self.fir[f["id"]] = pth
            self.fir_geom[f["id"]] = g
            self.fir_point[f["id"]] = self.point_etiquette(g)
            self.fir_aire[f["id"]] = g.area
        self.sec, self.sec_geom, self.sec_point, self.sec_fir = {}, {}, {}, {}
        for f in c["secteurs"]:
            g = shape(f["geom"])
            g = g if g.is_valid else g.buffer(0)
            pth = self.chemin(g)
            if pth is None:
                continue
            self.sec[f["id"]] = pth
            self.sec_geom[f["id"]] = g
            self.sec_point[f["id"]] = self.point_etiquette(g)
            self.sec_fir[f["id"]] = f.get("fir", "")
        # Fenêtre de la vue d'ensemble : bords de la fenêtre lon/lat projetés
        bord = shapely.segmentize(box(lon0, lat0, lon1, lat1).exterior, 0.5)
        xy = np.asarray(bord.coords)
        x, y = self.proj(xy[:, 0], xy[:, 1])
        self.X0, self.X1, self.Y0, self.Y1 = float(x.min()), float(x.max()), float(y.min()), float(y.max())

    def proj(self, lon, lat):
        lam = np.radians(np.asarray(lon, dtype=float) - self.lon_c)
        phi = np.radians(np.asarray(lat, dtype=float))
        phi0 = math.radians(self.lat_c)
        c = 1 + math.sin(phi0) * np.sin(phi) + math.cos(phi0) * np.cos(phi) * np.cos(lam)
        k = np.sqrt(2 / np.maximum(c, 1e-9))
        x = R_TERRE * k * np.cos(phi) * np.sin(lam)
        y = R_TERRE * k * (math.cos(phi0) * np.sin(phi) - math.sin(phi0) * np.cos(phi) * np.cos(lam))
        return x, y

    def chemin(self, geom):
        g = geom.intersection(self.cadre)
        if g.is_empty:
            return None
        g = shapely.segmentize(g, 0.5)
        polys = [g] if g.geom_type == "Polygon" else [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon"]
        verts, codes = [], []
        for pg in polys:
            pg = orient(pg, 1.0)
            for ring in [pg.exterior, *pg.interiors]:
                xy = np.asarray(ring.coords)
                if len(xy) < 3:
                    continue
                x, y = self.proj(xy[:, 0], xy[:, 1])
                verts.append(np.column_stack([x, y]))
                cd = np.full(len(xy), MPath.LINETO, dtype=np.uint8)
                cd[0] = MPath.MOVETO
                cd[-1] = MPath.CLOSEPOLY
                codes.append(cd)
        if not verts:
            return None
        return MPath(np.concatenate(verts), np.concatenate(codes))

    def point_etiquette(self, g):
        """Point d'étiquette : pôle d'inaccessibilité du plus grand polygone (toujours à l'intérieur)."""
        gg = g.intersection(self.cadre) if not self.cadre.contains(g) else g
        if gg.is_empty:
            gg = g
        if gg.geom_type != "Polygon":
            parts = [x for x in getattr(gg, "geoms", []) if x.geom_type == "Polygon"]
            gg = max(parts, key=lambda p: p.area) if parts else gg
        try:
            from shapely.algorithms.polylabel import polylabel
            p = polylabel(gg, tolerance=0.02)
        except Exception:
            p = gg.representative_point()
        x, y = self.proj(p.x, p.y)
        return float(x), float(y)

    def emprise(self, geoms, marge=0.07):
        """Rectangle projeté (x0, x1, y0, y1) couvrant les géométries, avec une marge relative."""
        xs, ys = [], []
        for g in geoms:
            b = shapely.segmentize(g.boundary, 0.5)
            parts = [b] if b.geom_type == "LineString" else list(getattr(b, "geoms", []))
            for ln in parts:
                xy = np.asarray(ln.coords)
                x, y = self.proj(xy[:, 0], xy[:, 1])
                xs.append(x)
                ys.append(y)
        x, y = np.concatenate(xs), np.concatenate(ys)
        dx, dy = x.max() - x.min(), y.max() - y.min()
        m = marge * max(dx, dy)
        return x.min() - m, x.max() + m, y.min() - m, y.max() + m

    @staticmethod
    def cadrer(emp, largeur, hmax):
        """Ajuste l'emprise au rapport largeur/hauteur de la figure (hauteur ≤ hmax pouces)."""
        x0, x1, y0, y1 = emp
        dx, dy = x1 - x0, y1 - y0
        h = largeur * dy / dx
        if h > hmax:
            h = hmax
            ndx = dy * largeur / h
            cx = (x0 + x1) / 2
            x0, x1 = cx - ndx / 2, cx + ndx / 2
        else:
            ndy = dx * h / largeur
            cy = (y0 + y1) / 2
            y0, y1 = cy - ndy / 2, cy + ndy / 2
        return (x0, x1, y0, y1), h

    def axes(self, emp, largeur=LARGEUR, hauteur=None):
        x0, x1, y0, y1 = emp
        h = hauteur or largeur * (y1 - y0) / (x1 - x0)
        fig = plt.figure(figsize=(largeur, h))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#fbfbfa", edgecolor="none", zorder=0))
        return fig, ax

    def graticule(self, ax, pas=10):
        for lon in range(-180, 181, pas):
            la = np.linspace(-85, 85, 171)
            x, y = self.proj(np.full_like(la, lon, dtype=float), la)
            ax.plot(x, y, color="#ecebe6", lw=0.35, zorder=0.5)
        for lat in range(-80, 81, pas):
            lo = np.linspace(-180, 180, 361)
            x, y = self.proj(lo, np.full_like(lo, lat, dtype=float))
            ax.plot(x, y, color="#ecebe6", lw=0.35 if lat else 0.6, zorder=0.5)

    def terres(self, ax, region="#f1f0ec", autres="#f5f4f1"):
        for iso, drap, pth in self.pays:
            ax.add_patch(PathPatch(pth, facecolor=region if drap else autres, edgecolor="none", zorder=1))

    def frontieres(self, ax, couleur="#6f6e69", lw=0.25, alpha=0.6):
        for iso, drap, pth in self.pays:
            ax.add_patch(PathPatch(pth, facecolor="none", edgecolor=couleur, lw=lw, zorder=3, alpha=alpha))

    def cadre_echelle(self, ax, emp):
        x0, x1, y0, y1 = emp
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="none", edgecolor="#c9c8c2", lw=0.6, zorder=10))
        larg = x1 - x0
        L = 1000 if larg > 4000 else 500 if larg > 1800 else 200 if larg > 700 else 100
        x, y = x0 + 0.05 * larg, y0 + 0.06 * (y1 - y0)
        ax.plot([x, x + L], [y, y], color=R.ENCRE2, lw=1.2, zorder=11, solid_capstyle="butt")
        for xx in (x, x + L / 2, x + L):
            ax.plot([xx, xx], [y - 0.006 * larg, y + 0.006 * larg], color=R.ENCRE2, lw=0.8, zorder=11)
        fond_txt = dict(boxstyle="square,pad=0.18", facecolor="#fbfbfa", edgecolor="none", alpha=0.88)
        ax.text(x + L / 2, y + 0.012 * larg, f"{nb(L)}{INSEC}{T('km')}", ha="center", va="bottom", fontsize=6.2, color=R.ENCRE2,
                zorder=11, bbox=fond_txt)
        ax.text(x, y - 0.014 * larg, T("projection", lon=self.lon_c, lat=self.lat_c),
                ha="left", va="top", fontsize=5.4, color=R.ENCRE2, zorder=11, bbox=fond_txt)


HALO = [pe.withStroke(linewidth=1.6, foreground="white", alpha=0.9)]


def etiquette(ax, x, y, texte, taille, couleur=R.ENCRE, gras=True, z=6):
    ax.text(x, y, texte, ha="center", va="center", fontsize=taille, color=couleur, zorder=z,
            fontweight="demibold" if gras else "normal", path_effects=HALO)


def carte_fir_codes(carte, D):
    """Vue d'ensemble : toutes les FIR, étiquetées par leur code OACI ; celles qui ont des secteurs sont colorées."""
    emp = (carte.X0, carte.X1, carte.Y0, carte.Y1)
    fig, ax = carte.axes(emp)
    carte.graticule(ax)
    carte.terres(ax)
    coul = {f: teinte(COULEURS[i % len(COULEURS)], 0.5) for i, f in enumerate(D.firs_avec_secteurs)}
    for fid, pth in sorted(carte.fir.items(), key=lambda kv: -carte.fir_aire.get(kv[0], 0)):
        ax.add_patch(PathPatch(pth, facecolor=coul.get(fid, "#ffffff"), edgecolor="#4f4e4a", lw=0.5, zorder=2, alpha=0.95))
    carte.frontieres(ax)
    n_fir = len(carte.fir)
    for fid, (x, y) in carte.fir_point.items():
        if not (emp[0] < x < emp[1] and emp[2] < y < emp[3]):
            continue
        a = carte.fir_aire.get(fid, 0)
        taille = 7.5 if n_fir <= 8 else (6.0 if a >= 8 else 4.6 if a >= 1.5 else 3.8)
        etiquette(ax, x, y, fid, taille)
    carte.cadre_echelle(ax, emp)
    if coul:
        hs = [Rectangle((0, 0), 1, 1, facecolor=coul[f], edgecolor="#4f4e4a", lw=0.4) for f in D.firs_avec_secteurs]
        hs.append(Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#4f4e4a", lw=0.4))
        labs = [f"{f} — {D.fir.set_index('code').nom[f]}" for f in D.firs_avec_secteurs] + [T("legende_fir_sans")]
        if len(D.firs_avec_secteurs) < n_fir:
            ax.legend(hs, labs, loc="lower right", fontsize=5.4, handlelength=1.0, handleheight=0.8, frameon=True,
                      framealpha=0.92, edgecolor="#e3e2dd", title=T("legende_fir_titre"), title_fontsize=5.8,
                      ncol=1 if len(hs) <= 7 else 2)
    return R.svg(fig)


def carte_secteurs_ensemble(carte, D, etiquettes=True):
    """Vue d'ensemble des secteurs : couleur de la FIR, limites de secteur, étiquette = partie propre du code."""
    firs = D.firs_avec_secteurs
    geoms = [carte.fir_geom[f] for f in firs if f in carte.fir_geom]
    emp, h = Carte.cadrer(carte.emprise(geoms, 0.05), LARGEUR, 7.6)
    fig, ax = carte.axes(emp, hauteur=h)
    carte.graticule(ax, 5 if len(firs) <= 8 else 10)
    carte.terres(ax)
    coul = {f: teinte(COULEURS[i % len(COULEURS)], 0.5) for i, f in enumerate(firs)}
    for fid, pth in carte.fir.items():
        if fid not in coul:
            ax.add_patch(PathPatch(pth, facecolor="#ffffff", edgecolor="#9a9993", lw=0.35, zorder=2, alpha=0.9))
    for sid, pth in sorted(carte.sec.items(), key=lambda kv: -carte.sec_geom[kv[0]].area):
        f = carte.sec_fir.get(sid, "")
        ax.add_patch(PathPatch(pth, facecolor=coul.get(f, "#dddddd"), edgecolor="white", lw=0.5, zorder=2.5))
    for sid, pth in carte.sec.items():
        ax.add_patch(PathPatch(pth, facecolor="none", edgecolor="#1d1d1b", lw=0.3, zorder=4, alpha=0.8))
    for fid, pth in carte.fir.items():
        if fid in coul:
            ax.add_patch(PathPatch(pth, facecolor="none", edgecolor="#1d1d1b", lw=0.8, zorder=4.5))
    carte.frontieres(ax, alpha=0.5)
    if etiquettes:
        larg = emp[1] - emp[0]
        for sid, (x, y) in carte.sec_point.items():
            if not (emp[0] < x < emp[1] and emp[2] < y < emp[3]):
                continue
            a = carte.sec_geom[sid].area
            etiquette(ax, x, y, suffixe(sid, carte.sec_fir.get(sid, "")), 5.4 if a >= 0.02 * larg / 100 else 4.4)
    carte.cadre_echelle(ax, emp)
    hs = [Rectangle((0, 0), 1, 1, facecolor=coul[f], edgecolor="#1d1d1b", lw=0.4) for f in firs]
    labs = [f"{f} — {D.fir.set_index('code').nom[f]} ({int((D.sec.fir == f).sum())})" for f in firs]
    ax.legend(hs, labs, loc="lower right", fontsize=5.4, handlelength=1.0, handleheight=0.8, frameon=True, framealpha=0.92,
              edgecolor="#e3e2dd", title=T("legende_secteurs_titre"), title_fontsize=5.8, ncol=1 if len(hs) <= 6 else 2)
    return R.svg(fig)


def carte_fir_zoom(carte, D, fir, largeur=LARGEUR, hmax=4.9, taille_etq=5.6, titre=None):
    """Une FIR et ses secteurs, codes complets ; les secteurs voisins d'autres FIR en gris clair."""
    secs = [s for s in D.codes_sec if D.sec.set_index("code").fir[s] == fir and s in carte.sec_geom]
    geoms = [carte.sec_geom[s] for s in secs] + ([carte.fir_geom[fir]] if fir in carte.fir_geom else [])
    emp, h = Carte.cadrer(carte.emprise(geoms, 0.06), largeur, hmax)
    fig, ax = carte.axes(emp, largeur=largeur, hauteur=h)
    carte.graticule(ax, 5 if (emp[1] - emp[0]) < 3500 else 10)
    carte.terres(ax)
    for sid, pth in carte.sec.items():
        if sid not in secs:
            ax.add_patch(PathPatch(pth, facecolor="#f3f2ee", edgecolor="#b3b2ac", lw=0.35, zorder=2, alpha=0.9))
    for fid, pth in carte.fir.items():
        if fid != fir:
            ax.add_patch(PathPatch(pth, facecolor="none", edgecolor="#9a9993", lw=0.45, zorder=2.2))
    for i, sid in enumerate(sorted(secs, key=lambda s: -carte.sec_geom[s].area)):
        k = secs.index(sid)
        ax.add_patch(PathPatch(carte.sec[sid], facecolor=teinte(COULEURS[k % len(COULEURS)], 0.45), edgecolor="white",
                               lw=0.6, zorder=2.5))
    for sid in secs:
        ax.add_patch(PathPatch(carte.sec[sid], facecolor="none", edgecolor="#1d1d1b", lw=0.45, zorder=4))
    if fir in carte.fir:
        ax.add_patch(PathPatch(carte.fir[fir], facecolor="none", edgecolor="#1d1d1b", lw=1.0, zorder=4.5))
    carte.frontieres(ax, alpha=0.55)
    larg = emp[1] - emp[0]
    for sid in secs:
        x, y = carte.sec_point[sid]
        if not (emp[0] < x < emp[1] and emp[2] < y < emp[3]):
            continue
        a_km2 = float(D.sec.set_index("code").A_km2[sid]) if sid in set(D.sec.code) else 0
        petit = math.sqrt(max(a_km2, 1)) < 0.03 * larg
        etiquette(ax, x, y, sid, taille_etq * (0.8 if petit else 1.0))
    # Codes des FIR voisines, en gris, pour s'orienter
    for fid, (x, y) in carte.fir_point.items():
        if fid != fir and emp[0] < x < emp[1] and emp[2] < y < emp[3]:
            ax.text(x, y, fid, ha="center", va="center", fontsize=5.2, color="#8a8984", zorder=5, path_effects=HALO)
    carte.cadre_echelle(ax, emp)
    if titre:
        ax.text(emp[0] + 0.015 * larg, emp[3] - 0.012 * (emp[3] - emp[2]), titre, ha="left", va="top", fontsize=7.2,
                fontweight="demibold", color=R.ENCRE, zorder=12,
                bbox=dict(boxstyle="square,pad=0.25", facecolor="#fbfbfa", edgecolor="none", alpha=0.9))
    return R.svg(fig)


def cartes_zoom_grille(carte, D, firs, ncol=2):
    """Petits multiples : une carte zoomée par FIR (Afrique : dix FIR découpées)."""
    panneaux = []
    for f in firs:
        panneaux.append(carte_fir_zoom(carte, D, f, largeur=LARGEUR / ncol - 0.08, hmax=2.75, taille_etq=4.6,
                                       titre=f"{f} — {D.fir.set_index('code').nom[f]}"))
    return panneaux


def fig_heatmap_D(D, codes, M, firs_de):
    """Carte de chaleur de la matrice D (échelle logarithmique), traits entre FIR."""
    n = len(codes)
    A = M.values.astype(float)
    fig, ax = plt.subplots(figsize=(LARGEUR, LARGEUR * 0.98))
    vmax = max(1.0, A.max())
    cmap = LinearSegmentedColormap.from_list("b", R.RAMPE_BLEUE)
    Az = np.where(A > 0, A, np.nan)
    im = ax.imshow(Az, cmap=cmap, norm=LogNorm(vmin=1, vmax=vmax), aspect="equal", interpolation="nearest")
    taille = 4.0 if n > 60 else 5.2 if n > 30 else 6.4
    ax.set_xticks(range(n), codes, rotation=90, fontsize=taille)
    ax.set_yticks(range(n), codes, fontsize=taille)
    ax.xaxis.tick_top()
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=1.5)
    # séparations entre FIR
    bornes = [i for i in range(1, n) if firs_de[codes[i]] != firs_de[codes[i - 1]]]
    for b in bornes:
        ax.axhline(b - 0.5, color="#1d1d1b", lw=0.6)
        ax.axvline(b - 0.5, color="#1d1d1b", lw=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.ax.tick_params(labelsize=5.5, length=0)
    cb.set_label(T("colorbar"), fontsize=6)
    cb.outline.set_visible(False)
    return R.svg(fig)


# --------------------------------------------------------------------------------------------
# Tableaux HTML des matrices
# --------------------------------------------------------------------------------------------
def classe_valeur(v, vmax):
    if v <= 0:
        return "z"
    r = math.log(v) / math.log(vmax) if vmax > 1 else 0
    return "n5" if r > 0.88 else "n4" if r > 0.74 else "n3" if r > 0.58 else "n2" if r > 0.4 else "n1"


def table_matrice(lignes, colonnes, M, vmax, coin="", somme=None, lib_lignes=None):
    """M : DataFrame (lignes × colonnes). somme : Series des totaux de ligne (colonne Σ) ou None."""
    ncol = len(colonnes) + (1 if somme is not None else 0)
    taille = 7.0 if ncol <= 10 else 6.4 if ncol <= 18 else 5.8 if ncol <= 26 else 5.2 if ncol <= 36 else 4.8
    rot = max(len(c) for c in colonnes) > 5 or ncol > 30
    th = [f'<th class="coin">{e(coin)}</th>']
    for c in colonnes:
        th.append(f'<th class="rot"><div>{e(c)}</div></th>' if rot else f"<th>{e(c)}</th>")
    if somme is not None:
        th.append(f'<th class="rot som"><div>{T("somme_toutes")}</div></th>' if rot else '<th class="som">Σ</th>')
    corps = []
    for l in lignes:
        cells = [f'<th class="lig">{e(l)}</th>']
        for c in colonnes:
            if c == l:
                cells.append('<td class="diag"></td>')
                continue
            v = int(M.loc[l, c])
            cells.append(f'<td class="{classe_valeur(v, vmax)}">{nb(v) if v else "·"}</td>')
        if somme is not None:
            cells.append(f'<td class="som">{nb(int(somme[l]))}</td>')
        corps.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<table class="mat" style="font-size:{taille}pt"><thead><tr>{"".join(th)}</tr></thead>'
            f'<tbody>{"".join(corps)}</tbody></table>')


def tableau_brut(doc, html_table, legende, note=None, classe=""):
    doc.ntab += 1
    n = f'<div class="tnote">{note}</div>' if note else ""
    doc.parts.append(f'<div class="tbl matbloc {classe}"><div class="tcap"><b>{T("tableau")} {doc.ntab}</b>{INSEC}— {legende}</div>'
                     f'{html_table}{n}</div>')
    return doc.ntab


CSS_EXTRA = """
@page paysage { size: A4 landscape; margin: 17mm 12mm 16mm 12mm; }
.paysage { page: paysage; break-before: page; }
.tete { background: #0d366b; color: #ffffff; padding: 9mm 8mm 7mm 8mm; margin: 0 0 5mm 0; font-family: "Fleches", "Avenir Next"; }
.tete .sur { font-size: 7.8pt; letter-spacing: 0.14em; text-transform: uppercase; color: #9ec5f4; font-weight: 500; }
.tete .titre { font-size: 21pt; line-height: 1.12; font-weight: 600; margin: 2.5mm 0 2mm 0; }
.tete .stitre { font-size: 10pt; line-height: 1.4; color: #dbe7f7; }
.tete .periode { font-size: 8.4pt; color: #dbe7f7; margin-top: 3mm; }
table.mat { width: auto; margin: 0 auto; border-collapse: collapse; line-height: 1.12; font-variant-numeric: tabular-nums lining-nums; }
table.mat th, table.mat td { padding: 0.32mm 0.55mm; border: 0.2pt solid #e3e2dd; text-align: right; white-space: nowrap; vertical-align: middle; }
table.mat th { background: #efeee9; font-weight: 600; border-bottom: 0.6pt solid #9a9993; }
table.mat th.coin { border: none; background: none; }
table.mat th.rot { vertical-align: bottom; text-align: left; padding: 0.6mm 0.3mm 0.6mm 0.3mm; }
table.mat th.rot div { writing-mode: vertical-rl; transform: rotate(180deg); white-space: nowrap; line-height: 1; margin: 0 auto; }
table.mat th.lig { text-align: left; padding-right: 1.2mm; border-right: 0.6pt solid #9a9993; }
table.mat td.z { color: #c9c8c2; text-align: center; }
table.mat td.diag { background: #e3e2dd; }
table.mat td.n1 { background: #ffffff; } table.mat td.n2 { background: #e9f2fd; } table.mat td.n3 { background: #cde2fb; }
table.mat td.n4 { background: #9ec5f4; } table.mat td.n5 { background: #5598e7; color: #ffffff; }
table.mat td.som, table.mat th.som { font-weight: 600; border-left: 0.8pt solid #9a9993; background: #f4f3ef; }
tbody tr:nth-child(even) td.n1 { background: #ffffff; }
.matbloc { break-inside: avoid; margin: 2.5mm 0 5mm 0; }
.matbloc .tcap { text-align: left; }
.def dl { display: grid; grid-template-columns: 22mm 1fr; gap: 1mm 3mm; margin: 0; font-size: 8.6pt; line-height: 1.42; }
.def dt { font-weight: 600; color: #0d366b; font-family: "Fleches", "Avenir Next"; } .def dd { margin: 0; text-align: left; }
.petits { display: grid; grid-template-columns: 1fr 1fr; gap: 3mm 3mm; }
.petits figure { margin: 0; }
"""


# --------------------------------------------------------------------------------------------
# Rédaction
# --------------------------------------------------------------------------------------------
def construire(J, D, carte):
    doc = R.Doc(bandeau="", bandeau_court="")
    date_gen = dt.date.today()
    periode = f"{R.date_fr(D.premier)} – {R.date_fr(D.dernier)} · {D.n_jours}{INSEC}j"
    nfir, nsec = len(D.codes_fir), len(D.codes_sec)
    p_fir, na_fir = D.paires(D.D_fir, D.y_fir)
    p_sec, na_sec = D.paires(D.D_sec, D.y_sec)
    n_adj_sec = int(np.triu(D.y_sec.values, 1).sum())
    n_adj_fir = int(np.triu(D.y_fir.values, 1).sum())
    region = J["region"]
    nom_fir = D.fir.set_index("code").nom
    nom_sec = D.sec.set_index("code")

    tete = (f'<div class="tete"><div class="sur">Complément au rapport · données ADS-B ouvertes · année 2025</div>'
            f'<div class="titre">{e(J["titre"])}<br>Secteurs de contrôle identifiés par code et matrices D<sub>jj′</sub></div>'
            f'<div class="stitre">Complément au rapport « {e(J["rapport_principal"])} » et au paquet {e(J["nom_fab"])} : la carte '
            f'des {nsec} secteurs de contrôle avec leur code, la carte des {nfir} FIR, et les matrices D<sub>jj′</sub> de l’article '
            f'(vols communs à deux zones), au niveau des FIR et au niveau des secteurs, imprimées ici et livrées dans un tableur.</div>'
            f'<div class="periode">Période : <b>{e(periode)}</b> · N<sub>FLT</sub> = {nb(D.N_FLT)} vols · '
            f'complément produit le {R.date_fr(date_gen.isoformat())} · aucune valeur nouvelle : tout vient du paquet livré.</div></div>')

    # ---- 1. Objet et définitions
    doc.chapitre("Objet du complément et définitions", bandeau=False)
    doc.p(f"Ce complément répond à deux demandes formulées à la lecture du rapport « {e(J['rapport_principal'])} » : "
          f"<b>la carte des secteurs de contrôle identifiés par leur code</b> (chapitre 2) et <b>les matrices D<sub>jj′</sub></b> "
          f"de l’article (chapitre 3). Il n’introduit aucun calcul : toutes les valeurs sont lues dans le paquet {e(J['nom_fab'])} "
          f"livré avec le rapport (fichiers <code>fir.csv</code>, <code>secteur.csv</code>, <code>D_fir.csv</code>, "
          f"<code>D_secteur.csv</code>, <code>adjacence_*.csv</code>, <code>instance_fab.json</code>), dont les six grandeurs "
          f"(N<sub>FLT</sub>, NF<sub>j</sub>, A<sub>j</sub>, d<sub>ij</sub>, D<sub>jj′</sub>, y<sub>jj′</sub>) ont été recalculées "
          f"indépendamment le 8 octobre 2026 sans écart. Le tableur joint ({e(J['xlsx'])}) contient les mêmes matrices, prêtes à "
          f"être lues par un solveur ou un tableur.")
    doc.encadre(
        '<dl>'
        f'<dt>D<sub>jj′</sub></dt><dd>Nombre de vols <b>distincts</b> ayant traversé (longueur non nulle) à la fois la zone j et la zone j′, '
        f'qu’elles soient adjacentes ou non. Matrice symétrique, diagonale nulle par convention. Un vol qui traverse n zones compte dans '
        f'n(n − 1)/2 paires non ordonnées. Fichiers <code>D_fir.csv</code> ({nfir} × {nfir}) et <code>D_secteur.csv</code> ({nsec} × {nsec}).</dd>'
        f'<dt>N<sub>CFIR</sub> (11)</dt><dd>Σ<sub>j</sub> Σ<sub>j′≠j</sub> D<sub>jj′</sub> = <b>{nb(D.NC_fir)}</b> au niveau des FIR (paires ordonnées ; '
        f'{nb(D.NC_fir // 2)} paires non ordonnées) et {nb(D.NC_sec)} au niveau des secteurs, sur les {D.n_jours} journées.</dd>'
        f'<dt>Variante croisière</dt><dd>D<sup>cr</sup><sub>jj′</sub> ne compte que les traversées comportant au moins un kilomètre au-dessus du FL245 '
        f'(fichiers <code>D_*_croisiere.csv</code>) : elle figure dans le tableur, pas dans ce PDF. La matrice imprimée ici est D<sub>jj′</sub> '
        f'toutes altitudes, la définition de l’article.</dd>'
        f'<dt>y<sub>jj′</sub></dt><dd>Adjacence : 1 si les deux zones partagent une frontière sur la grille (contacts par un coin compris) : '
        f'{nb(n_adj_fir)} paires de FIR adjacentes, {nb(n_adj_sec)} paires de secteurs adjacents (<code>adjacence_*.csv</code>). '
        f'Au niveau des secteurs, {nb(p_sec)} paires ont D<sub>jj′</sub> &gt; 0, dont {nb(na_sec)} non adjacentes ; au niveau des FIR, '
        f'{nb(p_fir)} paires, dont {nb(na_fir)} non adjacentes.</dd>'
        f'<dt>Ordre des zones</dt><dd>Dans ce document et dans le tableur, les FIR sont rangées par code alphabétique et les secteurs par FIR puis '
        f'par code (ordre naturel : 01A, 01B, 02…). Les CSV du paquet et <code>instance_fab.json</code> gardent l’ordre de l’instance ; '
        f'l’indice j de l’instance est rappelé dans les tableaux des zones (§ 2.1 et 2.2).</dd>'
        '</dl>', classe="note def", titre="Définitions (notations de l’article)")
    doc.sous("Sources des limites")
    doc.p(f"FIR : {e(J['source_fir'])}. Secteurs : {e(J['source_secteurs'])}. {e(J['note_secteurs'])} "
          f"Les limites sont rasterisées sur la grille de la chaîne (résolution {D.meta['grille']['res']}°) : les aires A<sub>j</sub> et les "
          f"frontières sont celles de la grille.")

    # ---- 2. Cartes
    doc.chapitre("Les secteurs de contrôle identifiés par code", bandeau=False)
    doc.section("Les FIR")
    doc.figure(carte_fir_codes(carte, D),
               f"Les {nfir} FIR de l’instance, identifiées par leur code OACI. "
               + ("Les FIR colorées sont celles que le référentiel découpe en secteurs (chapitre 2.2) ; les autres forment une seule zone."
                  if len(D.firs_avec_secteurs) < nfir else "Chaque FIR est découpée en secteurs (§ 2.2)."),
               classe="carte")
    lignes = []
    for _, r in D.fir.iterrows():
        n_s = int((D.sec.fir == r.code).sum())
        lignes.append([str(int(r.j)), f"<code>{e(r.code)}</code>", e(str(r.nom)), nb(float(r.A_km2) / 1e6, 2), nb(int(r.n_vols)),
                       nb(float(r.km_croisiere) / 1e6, 1), str(n_s) if n_s else "–", e(" ".join(D.voisines_fir[r.code]))])
    doc.tableau([("j", "d"), ("Code", "g"), ("Nom", "g"), ("A<sub>j</sub> (M km²)", "d"), ("Vols 2025", "d"),
                 ("C<sub>j</sub> (M km)", "d"), ("Secteurs", "d"), ("FIR adjacentes (y = 1)", "g")], lignes,
                f"Les {nfir} FIR : indice j de l’instance, aire, vols distincts l’ayant traversée, longueur de croisière C<sub>j</sub> = Σ<sub>i</sub> d<sub>ij</sub>, "
                f"nombre de secteurs et FIR adjacentes (fir.csv, adjacence_fir.csv).", classe="petit")

    doc.section("Les secteurs")
    doc.p(f"{e(J['note_secteurs'])}")
    doc.figure(carte_secteurs_ensemble(carte, D, etiquettes=(len(D.firs_avec_secteurs) <= 6)),
               f"Vue d’ensemble des {nsec} secteurs, colorés par FIR. "
               + ("L’étiquette est la partie propre du code (le code complet est FIR_étiquette : « 10A » dans Brasília = SBBS_10A) ; "
                  "les cartes suivantes donnent les codes complets FIR par FIR." if len(D.firs_avec_secteurs) <= 6
                  else "Les codes complets sont portés sur les cartes FIR par FIR ci-dessous."),
               classe="carte")
    if len(D.firs_avec_secteurs) <= 6:
        for f in D.firs_avec_secteurs:
            secs = D.sec[D.sec.fir == f]
            doc.sous(f"FIR {f} — {nom_fir[f]} : {len(secs)} secteurs")
            doc.figure(carte_fir_zoom(carte, D, f), f"Secteurs de la FIR {f} ({e(nom_fir[f])}) avec leur code complet ; "
                       "en gris, les secteurs des FIR voisines.", classe="carte")
            lignes = [[str(int(r.j)), f"<code>{e(r.code)}</code>", e(str(r.nom)), nb(float(r.A_km2)), nb(int(r.n_vols)),
                       nb(float(r.km_croisiere) / 1e6, 2), e(" ".join(D.voisines[r.code]))] for _, r in secs.iterrows()]
            doc.tableau([("j", "d"), ("Code", "g"), ("Nom", "g"), ("A<sub>j</sub> (km²)", "d"), ("Vols 2025", "d"),
                         ("C<sub>j</sub> (M km)", "d"), ("Secteurs adjacents (y = 1)", "g")], lignes,
                        f"Secteurs de la FIR {f} : indice j de l’instance, aire, vols distincts, longueur de croisière et secteurs adjacents "
                        f"(secteur.csv, adjacence_secteur.csv).", classe="petit")
    else:
        pans = cartes_zoom_grille(carte, D, D.firs_avec_secteurs)
        for k in range(0, len(pans), 2):
            doc.brut('<div class="petits">' + "".join(f"<figure class='carte'>{p}</figure>" for p in pans[k:k + 2]) + "</div>")
        doc.nfig += 1
        doc.brut(f'<figure><figcaption><b>Figure {doc.nfig}</b>{INSEC}— Les {len(D.firs_avec_secteurs)} FIR découpées en secteurs, '
                 f'une carte par FIR, codes complets des secteurs ; en gris, les secteurs des FIR voisines.</figcaption></figure>')
        lignes = [[str(int(r.j)), f"<code>{e(r.code)}</code>", e(str(r.nom)), e(r.fir), nb(float(r.A_km2)), nb(int(r.n_vols)),
                   nb(float(r.km_croisiere) / 1e6, 2), e(" ".join(D.voisines[r.code]))] for _, r in D.sec.iterrows()]
        doc.tableau([("j", "d"), ("Code", "g"), ("Nom", "g"), ("FIR", "g"), ("A<sub>j</sub> (km²)", "d"), ("Vols 2025", "d"),
                     ("C<sub>j</sub> (M km)", "d"), ("Secteurs adjacents (y = 1)", "g")], lignes,
                    f"Les {nsec} secteurs : indice j de l’instance, aire, vols distincts, longueur de croisière et secteurs adjacents "
                    f"(secteur.csv, adjacence_secteur.csv).", classe="petit")

    # ---- 3. Matrices D
    doc.chapitre("Matrices D_jj′ (vols communs à deux zones)", bandeau=False)
    doc.p(f"Les matrices ci-dessous sont celles du paquet (<code>D_fir.csv</code>, <code>D_secteur.csv</code>), symétriques, à diagonale nulle. "
          f"Un point (·) marque une paire sans vol commun ; la teinte bleue suit le logarithme de la valeur. "
          f"La colonne Σ donne, pour chaque zone, la somme de ses D<sub>jj′</sub> sur toutes les autres zones : "
          f"Σ<sub>j</sub> Σ<sub>j′</sub> = N<sub>CFIR</sub> (11) = {nb(D.NC_fir)} au niveau des FIR.")
    doc.section("Au niveau des FIR")
    vmax_f = max(1, int(D.D_fir.values.max()))
    som_f = D.D_fir.sum(axis=1)
    if nfir <= 12:
        tableau_brut(doc, table_matrice(D.codes_fir, D.codes_fir, D.D_fir, vmax_f, somme=som_f),
                     f"D<sub>jj′</sub> au niveau des {nfir} FIR : vols distincts ayant traversé les deux FIR (D_fir.csv).",
                     note=f"Σ = somme de la ligne. N<sub>CFIR</sub> (11) = {nb(D.NC_fir)} (paires ordonnées). "
                          f"{nb(p_fir)} paires à D &gt; 0, dont {nb(na_fir)} non adjacentes.")
    else:
        doc.p(f"La matrice {nfir} × {nfir} tient sur une page en format paysage (page suivante).")
        doc.brut('<div class="paysage">')
        tableau_brut(doc, table_matrice(D.codes_fir, D.codes_fir, D.D_fir, vmax_f, somme=som_f),
                     f"D<sub>jj′</sub> au niveau des {nfir} FIR : vols distincts ayant traversé les deux FIR (D_fir.csv), codes par ordre alphabétique.",
                     note=f"Σ = somme de la ligne. N<sub>CFIR</sub> (11) = {nb(D.NC_fir)} (paires ordonnées). "
                          f"{nb(p_fir)} paires à D &gt; 0, dont {nb(na_fir)} non adjacentes.")
        doc.brut("</div>")

    doc.section("Au niveau des secteurs")
    firs_de = dict(zip(D.sec.code, D.sec.fir))
    if nsec > MAX_COL_PAGE:
        doc.p(f"La matrice {nsec} × {nsec} est imprimée par blocs de FIR en format paysage (pages suivantes) : un bloc par paire de FIR (A, B), "
              f"lignes = secteurs de A, colonnes = secteurs de B. Les blocs diagonaux (A = B) portent la colonne Σ (somme sur toutes les zones). "
              f"Les blocs (B, A) ne sont pas répétés : D est symétrique. La figure ci-dessous en donne la vue d’ensemble.")
    doc.figure(fig_heatmap_D(D, D.codes_sec, D.D_sec, firs_de),
               f"Vue d’ensemble de D<sub>jj′</sub> au niveau des {nsec} secteurs (D_secteur.csv) ; les traits séparent les FIR. "
               f"Les valeurs sont imprimées dans les tableaux suivants.", classe="")
    vmax_s = max(1, int(D.D_sec.values.max()))
    som_s = D.D_sec.sum(axis=1)
    if nsec <= MAX_COL_PAGE:
        doc.brut('<div class="paysage">')
        tableau_brut(doc, table_matrice(D.codes_sec, D.codes_sec, D.D_sec, vmax_s, somme=som_s),
                     f"D<sub>jj′</sub> au niveau des {nsec} secteurs (D_secteur.csv) : vols distincts ayant traversé les deux secteurs ; "
                     f"secteurs rangés par FIR puis par code.",
                     note=f"Σ = somme de la ligne (toutes zones). Σ<sub>j</sub> Σ<sub>j′</sub> = {nb(D.NC_sec)}. "
                          f"{nb(p_sec)} paires à D &gt; 0, dont {nb(na_sec)} non adjacentes.")
        doc.brut("</div>")
    else:
        firs = D.firs_avec_secteurs
        doc.brut('<div class="paysage">')
        for a_i, fa in enumerate(firs):
            la = [c for c in D.codes_sec if firs_de[c] == fa]
            for fb in firs[a_i:]:
                lb = [c for c in D.codes_sec if firs_de[c] == fb]
                sous = D.D_sec.loc[la, lb]
                total = int(sous.values.sum())
                if fa == fb:
                    leg = (f"D<sub>jj′</sub> entre les secteurs de la FIR {fa} ({e(nom_fir[fa])}) ; Σ = somme de la ligne sur les {nsec} zones.")
                    tb = table_matrice(la, lb, D.D_sec, vmax_s, somme=som_s)
                else:
                    leg = (f"D<sub>jj′</sub> entre les secteurs de {fa} ({e(nom_fir[fa])}, lignes) et ceux de {fb} ({e(nom_fir[fb])}, colonnes) ; "
                           f"somme du bloc {nb(total)}.")
                    tb = table_matrice(la, lb, D.D_sec, vmax_s)
                tableau_brut(doc, tb, leg)
        doc.brut("</div>")

    # ---- 4. Fichiers
    doc.chapitre("Fichiers joints et lecture", bandeau=False)
    doc.p(f"<b>{e(J['xlsx'])}</b> (tableur, une feuille par matrice) : <i>Zones</i> (les {nsec} secteurs : j, code, nom, FIR, A<sub>j</sub>, vols, "
          f"C<sub>j</sub>, voisins), <i>FIR</i>, <i>D_FIR</i>, <i>D_FIR_croisiere</i>, <i>D_secteurs</i>, <i>D_secteurs_croisiere</i>, "
          f"<i>y_FIR</i>, <i>y_secteurs</i>. Les matrices y sont dans l’ordre de ce document (codes en ligne et en colonne) ; "
          f"la feuille <i>Lisez-moi</i> rappelle les définitions.")
    doc.p(f"Dans le paquet {e(J['nom_fab'])} livré : <code>D_fir.csv</code>, <code>D_secteur.csv</code>, <code>D_fir_croisiere.csv</code>, "
          f"<code>D_secteur_croisiere.csv</code> (matrices complètes, séparateur virgule, UTF-8, première colonne = code de ligne), "
          f"<code>adjacence_fir.csv</code>, <code>adjacence_secteur.csv</code> (y), <code>fir_frontieres.csv</code>, "
          f"<code>secteur_frontieres.csv</code> (paires adjacentes : longueur de frontière, D, transferts), <code>d_ij.parquet</code> et "
          f"<code>d_ij_secteur.parquet</code> (longueurs d<sub>ij</sub> par vol et par zone), <code>instance_fab.json</code> (toute l’instance, "
          f"listes et matrices dans l’ordre de l’instance, clés <code>fir.D</code>, <code>secteurs.D</code>, <code>fir.y</code>…).")
    doc.p("Python : <code>import pandas as pd ; D = pd.read_csv('D_secteur.csv', index_col=0)</code> donne la matrice indexée par code ; "
          "<code>json.load(open('instance_fab.json'))['secteurs']['D']</code> la liste de listes dans l’ordre des codes "
          "<code>['secteurs']['codes']</code>.")
    doc.p(f"Limites à garder en tête (rapport principal, chapitre sur la couverture) : les positions ADS-B ne couvrent qu’une partie du ciel "
          f"{'africain' if region == 'Afrique' else 'brésilien'} ; les traversées manquantes sont estimées le long de la route (arcs de grand cercle), "
          f"et le réseau de récepteurs a grossi au cours de 2025 : les D<sub>jj′</sub> sont des minorants dont le poids relatif des mois "
          f"suit la couverture plus que le trafic.")
    return tete, doc


def assembler(J, D, tete, doc, pages):
    css = R.CSS % {"entete": f"{R.date_fr(D.premier)} – {R.date_fr(D.dernier)} · {D.n_jours}{INSEC}j",
                   "genere": R.date_fr(dt.date.today().isoformat()),
                   "courant": J["courant"].replace('"', "'"), "jeu": "année 2025"} + CSS_EXTRA
    toc = R.html_toc(doc.toc, pages)
    corps = R.renvois(R.typo("".join(doc.parts)), doc.refs)
    return (f'<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>{e(J["titre"])} — complément : secteurs et D_jj′ (2025)</title>'
            f'<meta name="author" content="complement_secteurs_D.py (vols-afrique)"><style>{css}</style></head><body>'
            f'{R.typo(tete)}<h1 id="sommaire" style="break-before:auto">Sommaire</h1>{R.typo(toc)}{corps}</body></html>')


def signets(pdf, doc, J):
    try:
        import pymupdf
        pages, _ = R.pages_des_ancres(pdf)
        d = pymupdf.open(str(pdf))
        toc = [[1, f"{J['titre']} — complément : secteurs et D_jj′ (2025)", 1], [1, "Sommaire", pages.get("sommaire") or 1]]
        for niv, ident, num, titre in doc.toc:
            pg = pages.get(ident)
            if pg:
                t = re.sub(r"<[^>]+>", "", (f"{num} " if num else "") + titre).replace("'", "’")
                toc.append([niv if toc[-1][0] >= niv - 1 else toc[-1][0] + 1, t, pg])
        d.set_toc(toc)
        tmp = pdf.with_suffix(".signets.pdf")
        d.save(str(tmp), garbage=1, deflate=True)
        d.close()
        tmp.replace(pdf)
    except Exception as ex:
        print(f"  signets non réécrits : {ex}", flush=True)


# --------------------------------------------------------------------------------------------
# Tableur
# --------------------------------------------------------------------------------------------
def tableur(J, D, chemin):
    import xlsxwriter  # noqa: F401
    nfir, nsec = len(D.codes_fir), len(D.codes_sec)
    p_sec, na_sec = D.paires(D.D_sec, D.y_sec)
    p_fir, na_fir = D.paires(D.D_fir, D.y_fir)
    lisez = [
        f"{J['titre']} — année 2025 : secteurs de contrôle et matrices D_jj'",
        f"Complément au rapport « {J['rapport_principal']} » ; valeurs lues dans le paquet {J['nom_fab']} (aucun calcul nouveau).",
        f"Période : {D.premier} → {D.dernier} ({D.n_jours} journées, UTC). N_FLT = {D.N_FLT} vols. Produit le {dt.date.today().isoformat()}.",
        "",
        "D_jj' : nombre de vols distincts ayant traversé (longueur > 0) à la fois la zone j et la zone j', adjacentes ou non ;",
        "        matrice symétrique, diagonale nulle. Un vol qui traverse n zones compte dans n(n-1)/2 paires non ordonnées.",
        f"        N_CFIR (11) = somme sur toutes les paires ordonnées = {D.NC_fir} (FIR) ; {D.NC_sec} (secteurs).",
        "D_*_croisiere : même décompte limité aux traversées comportant au moins 1 km au-dessus du FL245.",
        "y : adjacence (1 si frontière commune sur la grille, contacts par un coin compris).",
        f"Paires à D > 0 : FIR {p_fir} (dont {na_fir} non adjacentes) ; secteurs {p_sec} (dont {na_sec} non adjacentes).",
        "",
        "Ordre : FIR par code alphabétique ; secteurs par FIR puis par code (ordre naturel). Les CSV du paquet et instance_fab.json",
        "        gardent l'ordre de l'instance : la colonne j de la feuille Zones donne l'indice de chaque zone dans l'instance.",
        f"Sources : FIR {J['source_fir']} ; secteurs {J['source_secteurs']}.",
        "Données : adsb.lol globe_history (ODbL 1.0) ; couverture ADS-B partielle, traversées manquantes estimées le long de la route.",
    ]
    zones = D.sec[["j", "code", "nom", "fir", "A_km2", "n_vols", "km_croisiere", "n_voisins"]].copy()
    zones["voisins"] = zones.code.map(lambda c: " ".join(D.voisines[c]))
    zones = zones.rename(columns={"fir": "FIR", "n_vols": "vols_2025", "km_croisiere": "C_km_croisiere"})
    firs = D.fir[["j", "code", "nom", "A_km2", "n_vols", "km_croisiere", "n_voisins"]].copy()
    firs["secteurs"] = firs.code.map(lambda f: int((D.sec.fir == f).sum()))
    firs["voisines"] = firs.code.map(lambda c: " ".join(D.voisines_fir[c]))
    firs = firs.rename(columns={"n_vols": "vols_2025", "km_croisiere": "C_km_croisiere"})
    with pd.ExcelWriter(chemin, engine="xlsxwriter") as w:
        pd.DataFrame({"Lisez-moi": lisez}).to_excel(w, sheet_name="Lisez-moi", index=False)
        zones.to_excel(w, sheet_name="Zones", index=False)
        firs.to_excel(w, sheet_name="FIR", index=False)
        for nom, M in (("D_FIR", D.D_fir), ("D_FIR_croisiere", D.D_fir_cr), ("D_secteurs", D.D_sec),
                       ("D_secteurs_croisiere", D.D_sec_cr), ("y_FIR", D.y_fir), ("y_secteurs", D.y_sec)):
            M.to_excel(w, sheet_name=nom, index=True, index_label="code")
        wb = w.book
        tete = wb.add_format({"bold": True, "bg_color": "#efeee9", "border": 1, "border_color": "#c9c8c2"})
        ligne = wb.add_format({"bold": True, "bg_color": "#f4f3ef"})
        for nom, ws in w.sheets.items():
            ws.freeze_panes(1, 1)
            if nom.startswith(("D_", "y_")):
                ws.set_column(0, 0, 11, ligne)
                ws.set_column(1, 200, 7.5)
                ws.set_row(0, None, tete)
            elif nom == "Lisez-moi":
                ws.set_column(0, 0, 130)
            else:
                ws.set_column(0, 0, 4)
                ws.set_column(1, 1, 11)
                ws.set_column(2, 2, 26)
                ws.set_column(3, 8, 13)
                ws.set_column(8, 9, 60)
                ws.set_row(0, None, tete)


# --------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jeu", required=True, choices=sorted(JEUX))
    ap.add_argument("--sortie", help="dossier de sortie (défaut : celui du jeu)")
    ap.add_argument("--html", action="store_true", help="garder le HTML intermédiaire à côté du PDF")
    ap.add_argument("--sans-pdf", action="store_true", help="(mise au point) s'arrêter après le HTML et le tableur")
    args = ap.parse_args()
    t0 = time.time()
    J = dict(JEUX[args.jeu])
    if args.sortie:
        J["sortie"] = Path(args.sortie)
    sortie = J["sortie"]
    sortie.mkdir(parents=True, exist_ok=True)
    print(f"jeu {args.jeu} : {J['fab']} → {sortie}", flush=True)
    D = Donnees(J)
    print(f"  {len(D.codes_fir)} FIR, {len(D.codes_sec)} secteurs ({len(D.firs_avec_secteurs)} FIR découpées), "
          f"N_FLT {D.N_FLT}, NC_fir {D.NC_fir}, NC_sec {D.NC_sec}", flush=True)
    xlsx = sortie / J["xlsx"]
    tableur(J, D, xlsx)
    print(f"  tableur : {xlsx.name} ({xlsx.stat().st_size / 1e3:.0f} ko)", flush=True)
    carte = Carte(J, D)
    tete, doc = construire(J, D, carte)
    print(f"  rédaction : {time.time() - t0:.1f} s, {doc.nfig} figures, {doc.ntab} tableaux", flush=True)
    pdf = sortie / J["pdf"]
    if args.html or args.sans_pdf:
        pdf.with_suffix(".html").write_text(assembler(J, D, tete, doc, {}), encoding="utf-8")
    if args.sans_pdf:
        return
    chrome = R.trouver_chrome()
    with tempfile.TemporaryDirectory(prefix="complement-D-") as tmp:
        tmp = Path(tmp)
        profil = tmp / "profil"
        h1, p1 = tmp / "passe1.html", tmp / "passe1.pdf"
        h1.write_text(assembler(J, D, tete, doc, {}), encoding="utf-8")
        R.imprimer(chrome, h1, p1, profil)
        pages, total = R.pages_des_ancres(p1)
        print(f"  passe 1 : {total} pages, {len(pages)} ancres", flush=True)
        h2, p2 = tmp / "passe2.html", tmp / "passe2.pdf"
        texte = assembler(J, D, tete, doc, pages)
        h2.write_text(texte, encoding="utf-8")
        R.imprimer(chrome, h2, p2, profil)
        pages2, total2 = R.pages_des_ancres(p2)
        if pages2 and pages2 != pages:
            texte = assembler(J, D, tete, doc, pages2)
            h2.write_text(texte, encoding="utf-8")
            R.imprimer(chrome, h2, p2, profil)
            total2 = R.pages_des_ancres(p2)[1]
        signets(p2, doc, J)
        shutil.copyfile(p2, pdf)
        if args.html:
            pdf.with_suffix(".html").write_text(texte, encoding="utf-8")
    print(f"PDF : {pdf} — {total2} pages, {pdf.stat().st_size / 1e6:.1f} Mo, {time.time() - t0:.0f} s au total", flush=True)


if __name__ == "__main__":
    main()
