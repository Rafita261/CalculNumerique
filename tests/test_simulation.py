"""Simulations reproductibles (issue #6)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from edo import analytique, simulation


def test_dimensions_et_valeurs_initiales():
    sim = simulation.simuler(["euler", "rk2", "rk4"], 0.1, 0.0, 2.0, 1.0, 1.0)
    for sol in sim.solutions.values():
        assert sol.x.shape == sol.y.shape == sol.v.shape == (21,)
        assert (sol.x[0], sol.y[0], sol.v[0]) == (0.0, 1.0, 1.0)
    assert sim.exacte().shape == sim.x.shape


@pytest.mark.parametrize("x0,xf,y0,v0", [(0.0, 2.0, 1.0, 1.0), (0.0, 6.0, -1.0, 2.0), (0.5, 3.0, 2.0, 0.0)])
def test_reference_egale_a_la_formule_analytique(x0, xf, y0, v0):
    sim = simulation.simuler(["rk4"], 0.1, x0, xf, y0, v0)
    np.testing.assert_array_equal(sim.exacte(), analytique.solution_exacte(sim.x, x0, y0, v0))
    assert sim.exacte()[0] == pytest.approx(y0, abs=1e-14)


@pytest.mark.parametrize(
    "kwargs,motif",
    [
        (dict(liste_methodes=[], h=0.1), "au moins une"),
        (dict(liste_methodes=["euler"], h=0.0), "pas"),
        (dict(liste_methodes=["euler"], h=0.3), "ne divise pas"),
        (dict(liste_methodes=["euler"], h=0.1, xf=-1.0), "intervalle"),
        (dict(liste_methodes=["rk5"], h=0.1), "méthode inconnue"),
        (dict(liste_methodes=["rk4"], h=0.1, y0=float("nan")), "fini"),
    ],
)
def test_reglage_invalide_signale(kwargs, motif):
    with pytest.raises(ValueError, match=motif):
        simulation.simuler(**kwargs)


def test_batch_produit_des_fichiers_non_vides(tmp_path):
    ecrits = simulation.generer(tmp_path)
    noms = {p.name for p in ecrits}
    assert {"comparaison_h02.pdf", "comparaison_h01.pdf", "effet_pas_euler.pdf", "effet_pas_rk4.pdf",
            "sensibilite_ci.pdf", "interface.png", "tab_valeurs_h01.tex", "tab_effet_pas.tex", "tab_sensibilite.tex"} <= noms
    for p in ecrits:
        assert p.stat().st_size > 0


def test_figures_legendees():
    sim = simulation.simuler(["euler", "rk4"], 0.2)
    fig = simulation.figure_comparaison(sim, "titre")
    ax_sol, ax_err = fig.axes
    assert ax_sol.get_ylabel() and ax_err.get_xlabel() and ax_err.get_ylabel()
    assert "h=0.2" in ax_sol.get_title() and "[0,2]" in ax_sol.get_title()
    legende = [t.get_text() for t in ax_sol.get_legend().get_texts()]
    assert legende == ["solution exacte", "Euler explicite", "RK4 classique"]


def test_tableau_valeurs_coherent():
    sim = simulation.simuler(["rk4"], 0.1)
    texte = simulation.tableau_valeurs(sim)
    assert "0{,}775323" in texte  # y(2) exacte
    with pytest.raises(ValueError):
        simulation.tableau_valeurs(sim, points=(0.55,))


def test_interface_signale_puis_recupere():
    ui = simulation.Interface(interactif=False)
    assert ui.message.get_color() == "black"
    assert ui.mettre_a_jour(liste=[]) is False
    assert "invalide" in ui.message.get_text() and ui.message.get_color() == "red"
    assert ui.mettre_a_jour(liste=["rk4"], n=40, xf=4.0, y0=0.5, v0=-1.0) is True
    assert ui.message.get_color() == "black"
    simulation._matplotlib().close(ui.fig)


def test_ligne_de_commande(tmp_path, capsys):
    sortie = tmp_path / "f.png"
    assert simulation.main(["comparer", "--methodes", "euler", "rk4", "--h", "0.25", "--sortie", str(sortie)]) == 0
    assert sortie.stat().st_size > 0
    assert "RK4" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        simulation.main(["comparer", "--h", "-1"])


@pytest.mark.parametrize("args", [["--x0", "40", "--xf", "42"], ["--h", "1e-320"]])
def test_ligne_de_commande_valeurs_extremes(args):
    # Réglage extrême : message d'erreur argparse (SystemExit), jamais une trace Python.
    with pytest.raises(SystemExit):
        simulation.main(["comparer", *args])
