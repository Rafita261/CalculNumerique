"""Cohérence entre le code et les résultats versionnés cités dans le rapport (issue #8).

Les tableaux LaTeX (quelques chiffres significatifs) sont comparés tels quels ;
le CSV, qui contient les valeurs à pleine précision, est comparé avec une
tolérance relative de 1e-9 pour ne pas dépendre du dernier bit des
bibliothèques. Les versions exactes sont fixées dans requirements.txt.
"""

import csv
import math
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest

from edo import convergence, simulation

RACINE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def regeneres(tmp_path_factory):
    """Régénère les sorties avec les vrais générateurs (comme make resultats)."""
    dossier = tmp_path_factory.mktemp("depot")
    simulation.generer(dossier)
    convergence.main(["--racine", str(dossier)])
    return dossier / "resultats"


@pytest.mark.parametrize("nom", ["tab_convergence.tex", "tab_stabilite.tex",
                                 "tab_valeurs_h01.tex", "tab_effet_pas.tex", "tab_sensibilite.tex"])
def test_tableaux_versionnes_a_jour(regeneres, nom):
    attendu = (RACINE / "resultats" / nom).read_text(encoding="utf-8")
    assert (regeneres / nom).read_text(encoding="utf-8") == attendu


def _lire_csv(chemin):
    with open(chemin, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def test_csv_versionne_a_jour(regeneres):
    obtenu, attendu = _lire_csv(regeneres / "convergence.csv"), _lire_csv(RACINE / "resultats/convergence.csv")
    assert len(obtenu) == len(attendu) and obtenu[0] == attendu[0]
    for ligne_o, ligne_a in zip(obtenu[1:], attendu[1:]):
        assert ligne_o[:3] == ligne_a[:3]  # méthode, h, nombre de pas
        for o, a in zip(ligne_o[3:], ligne_a[3:]):
            if a == "":
                assert o == ""
            else:
                assert math.isclose(float(o), float(a), rel_tol=1e-9), (ligne_a, o, a)


def test_sortie_symbolique_a_jour():
    sortie = subprocess.run([sys.executable, str(RACINE / "sources/verifications/verif_symbolique.py")],
                            capture_output=True, text=True, check=True).stdout
    assert sortie == (RACINE / "resultats/verif_symbolique.txt").read_text(encoding="utf-8")


def test_sortie_scilab_coherente_avec_python():
    texte = (RACINE / "resultats/scilab_sortie.txt").read_text(encoding="utf-8")
    valeurs = dict(re.findall(r"^(euler|rk2|rk4)\s+h=0\.1\s+y\(2\) = ([0-9.]+)", texte, re.M))
    for m, v in valeurs.items():
        sim = simulation.simuler([m], 0.1)
        assert float(v) == pytest.approx(sim.solutions[m].y[-1], abs=1e-10)
    assert len(valeurs) == 3


def test_figures_du_rapport_presentes():
    tex = "".join(p.read_text(encoding="utf-8") for p in (RACINE / "chapitres").glob("*.tex"))
    for nom in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex):
        assert (RACINE / "figures" / nom).stat().st_size > 0, nom
    for nom in re.findall(r"\\(?:input|lstinputlisting)(?:\[[^]]*\])?\{((?:resultats|sources)/[^}]+)\}", tex):
        if "..." in nom:  # exemple cité dans le texte
            continue
        assert (RACINE / nom).exists(), nom
