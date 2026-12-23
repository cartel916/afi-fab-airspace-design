"""Jeux de données de la chaîne vols-afrique : une période et des dossiers de sortie par jeu.

Les journées traitées (sortie/<date>/, gdrive:Vols-Afrique/jours/<date>/) sont COMMUNES à tous les jeux.
Chaque jeu a sa période et ses propres dossiers de résultats :

  jeu ""      (d'origine)   01/10/2025 → 30/09/2026   final/       fab/       web/       rapport/
  jeu "2025"  (année civile) 01/01/2025 → 31/12/2025   final-2025/  fab-2025/  web-2025/  rapport-2025/

Choix du jeu : variable d'environnement VOLS_JEU (absente ou vide = jeu d'origine). Les variables de mise au
point VOLS_FINAL, VOLS_FAB, VOLS_WEB et VOLS_RAPPORT gardent la priorité sur les dossiers du jeu.

Règle d'appartenance d'un vol à une période : sa date de DÉBUT (UTC) est dans la période. La consolidation lit
aussi, quand elles existent, la journée qui précède et celle qui suit la période (marges) : un vol parti le
31 décembre et posé le 1er janvier est recollé et compté en entier dans l'année de son départ, un vol parti la
veille du premier jour n'est pas compté.
"""
import datetime as dt
import os
from pathlib import Path

ICI = Path(__file__).resolve().parent

JEUX = {
    "": {"debut": "2025-10-01", "fin": "2026-09-30", "suffixe": "",
         "libelle": "octobre 2025 – septembre 2026", "drive": "gdrive:Vols-Afrique",
         "titre_page": "Atlas aérien de l'Afrique", "pdf": "Vols-Afrique-rapport.pdf",
         "html": "Atlas-aerien-Afrique.html"},
    "2025": {"debut": "2025-01-01", "fin": "2025-12-31", "suffixe": "-2025",
             "libelle": "année 2025", "drive": "gdrive:Vols-Afrique/annee-2025",
             "titre_page": "Atlas aérien de l'Afrique 2025", "pdf": "Vols-Afrique-2025-rapport.pdf",
             "html": "Atlas-aerien-Afrique-2025.html"},
}

NOM = os.environ.get("VOLS_JEU", "")
if NOM not in JEUX:
    raise SystemExit(f"VOLS_JEU={NOM!r} inconnu ; jeux disponibles : {sorted(JEUX)}")
J = JEUX[NOM]
DEBUT, FIN = J["debut"], J["fin"]
SUFFIXE = J["suffixe"]
LIBELLE = J["libelle"]
DRIVE = J["drive"]                      # dossier Drive des résultats du jeu (jours/ reste à la racine Vols-Afrique)
TITRE_PAGE, NOM_PDF, NOM_HTML = J["titre_page"], J["pdf"], J["html"]

FINAL = Path(os.environ.get("VOLS_FINAL") or ICI / f"final{SUFFIXE}")
FAB = Path(os.environ.get("VOLS_FAB") or ICI / f"fab{SUFFIXE}")
WEB = Path(os.environ.get("VOLS_WEB") or ICI / f"web{SUFFIXE}")
RAPPORT = Path(os.environ.get("VOLS_RAPPORT") or ICI / f"rapport{SUFFIXE}")


def _d(s):
    return dt.date.fromisoformat(s)


def jours_periode():
    """Toutes les dates (AAAA-MM-JJ) de la période du jeu, bornes comprises."""
    return [(_d(DEBUT) + dt.timedelta(days=i)).isoformat() for i in range((_d(FIN) - _d(DEBUT)).days + 1)]


N_JOURS_PERIODE = (_d(FIN) - _d(DEBUT)).days + 1
MARGE_AVANT = (_d(DEBUT) - dt.timedelta(days=1)).isoformat()   # journée lue pour le recollage, hors période
MARGE_APRES = (_d(FIN) + dt.timedelta(days=1)).isoformat()


def dans_periode(jour):
    """Vrai si la date AAAA-MM-JJ est dans la période du jeu."""
    return DEBUT <= jour <= FIN


def dans_periode_ou_marge(jour):
    """Vrai si la journée doit être LUE par la consolidation (période + une journée de marge de chaque côté)."""
    return MARGE_AVANT <= jour <= MARGE_APRES
