"""Cohérence entre le code et les résultats versionnés cités dans le rapport (issue #8)."""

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
    dossier = tmp_path_factory.mktemp("depot")
    simulation.generer(dossier)
    tableau = convergence.etude_convergence(convergence.PAS_TABLEAU)
    (dossier / "resultats" / "tab_convergence.tex").write_text(convergence.tableau_convergence(tableau))
    convergence.ecrire_csv(tableau, dossier / "resultats" / "convergence.csv")
    exp = [convergence.experience_stabilite(m, h) for h in (0.2, 0.1) for m in convergence.METHODES]
    (dossier / "resultats" / "tab_stabilite.tex").write_text(convergence.tableau_stabilite(exp))
    return dossier / "resultats"


@pytest.mark.parametrize("nom", ["tab_convergence.tex", "tab_stabilite.tex", "convergence.csv",
                                 "tab_valeurs_h01.tex", "tab_effet_pas.tex", "tab_sensibilite.tex"])
def test_resultats_versionnes_a_jour(regeneres, nom):
    assert (regeneres / nom).read_text() == (RACINE / "resultats" / nom).read_text(encoding="utf-8")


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
