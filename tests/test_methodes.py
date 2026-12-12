"""Validation des méthodes Euler, RK2 et RK4 (issue #4).

Tolérance flottante des tests de pas : 1e-15 en absolu (quelques ulp sur des
grandeurs d'ordre 1).
"""

import numpy as np
import pytest

from edo import analytique, methodes, modele

TOUTES = list(methodes.METHODES)
F = modele.second_membre


@pytest.mark.parametrize("methode", TOUTES)
def test_grille_et_conditions_initiales(methode):
    sol = methodes.resoudre(methode, 0.1)
    assert sol.x[0] == 0.0 and sol.x[-1] == 2.0
    assert len(sol.x) == 21
    np.testing.assert_allclose(np.diff(sol.x), 0.1, rtol=1e-12)
    assert sol.y[0] == 1.0 and sol.v[0] == 1.0


@pytest.mark.parametrize("methode", TOUTES)
def test_pas_nul_restitue_l_etat(methode):
    pas, _ = methodes.METHODES[methode]
    u = np.array([1.0, 1.0])
    np.testing.assert_array_equal(pas(F, 0.3, u, 0.0), u)


@pytest.mark.parametrize("methode", TOUTES)
def test_sorties_finies_et_de_bonne_longueur(methode):
    sol = methodes.resoudre(methode, 0.05)
    assert sol.y.shape == sol.x.shape == sol.v.shape
    assert np.all(np.isfinite(sol.y)) and np.all(np.isfinite(sol.v))


# Un pas depuis (x, y, v) = (0, 1, 1) avec h = 0.1, calculé à la main :
#   F(x, (y, v)) = (v, -x v - y)
H = 0.1
ATTENDU = {
    # (1 + 0.1*1, 1 + 0.1*(-1))
    "euler": (1.1, 0.9),
    # K1 = (1, -1) ; U* = (1.05, 0.95), x* = 0.05 ;
    # K2 = (0.95, -0.05*0.95 - 1.05) = (0.95, -1.0975)
    "rk2": (1.095, 1 - 0.10975),
    # K1 = (1, -1) ; U* = (1.1, 0.9), x* = 0.1 ; K2 = (0.9, -0.09 - 1.1) = (0.9, -1.19)
    "heun": (1 + 0.05 * 1.9, 1 + 0.05 * (-2.19)),
}


def _rk4_a_la_main():
    k1 = np.array([1.0, -1.0])
    k2 = np.array([0.95, -0.05 * 0.95 - 1.05])
    u3 = np.array([1.0, 1.0]) + 0.05 * k2
    k3 = np.array([u3[1], -0.05 * u3[1] - u3[0]])
    u4 = np.array([1.0, 1.0]) + 0.1 * k3
    k4 = np.array([u4[1], -0.1 * u4[1] - u4[0]])
    return np.array([1.0, 1.0]) + 0.1 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@pytest.mark.parametrize("methode", ["euler", "rk2", "heun"])
def test_un_pas_contre_calcul_manuel(methode):
    pas, _ = methodes.METHODES[methode]
    np.testing.assert_allclose(pas(F, 0.0, np.array([1.0, 1.0]), H), ATTENDU[methode], atol=1e-15)


def test_un_pas_rk4_contre_calcul_manuel():
    obtenu = methodes.pas_rk4(F, 0.0, np.array([1.0, 1.0]), H)
    np.testing.assert_allclose(obtenu, _rk4_a_la_main(), atol=1e-15)
    # Et RK4 reproduit la série de Taylor (1 + x - x^2/2 - x^3/3 + x^4/8) à O(h^5).
    taylor = 1 + H - H**2 / 2 - H**3 / 3 + H**4 / 8
    assert abs(obtenu[0] - taylor) < 2 * H**5


@pytest.mark.parametrize("methode", TOUTES)
def test_erreur_locale_conforme_a_l_ordre(methode):
    pas, p = methodes.METHODES[methode]
    u0 = np.array([1.0, 1.0])
    erreurs = []
    for h in (0.1, 0.05):
        u1 = pas(F, 0.0, u0, h)
        erreurs.append(abs(u1[0] - analytique.solution_exacte(h)))
    # Erreur locale en O(h^{p+1}) : division par ~2^{p+1}.
    assert np.log2(erreurs[0] / erreurs[1]) == pytest.approx(p + 1, abs=0.35)


@pytest.mark.parametrize("h", [0.0, -0.1, float("nan"), float("inf")])
def test_pas_invalide(h):
    with pytest.raises(ValueError, match="pas|fini"):
        methodes.resoudre("rk4", h)


def test_methode_inconnue():
    with pytest.raises(ValueError, match="méthode inconnue"):
        methodes.resoudre("adams", 0.1)


@pytest.mark.parametrize("x0,xf", [(2.0, 0.0), (1.0, 1.0)])
def test_intervalle_incoherent(x0, xf):
    with pytest.raises(ValueError, match="intervalle"):
        methodes.resoudre("euler", 0.1, x0=x0, xf=xf)


def test_pas_ne_divisant_pas_l_intervalle():
    with pytest.raises(ValueError, match="ne divise pas"):
        methodes.resoudre("euler", 0.3)


def test_conditions_initiales_non_finies():
    with pytest.raises(ValueError):
        methodes.resoudre("euler", 0.1, y0=float("nan"))


def test_grille_non_croissante_refusee():
    with pytest.raises(ValueError, match="croissante"):
        methodes.integrer("euler", F, np.array([0.0, 0.2, 0.1]), [1.0, 1.0])


def test_rk2_et_rk4_plus_precis_qu_euler():
    exact = analytique.solution_exacte(2.0)
    err = {m: abs(methodes.resoudre(m, 0.05).y[-1] - exact) for m in TOUTES}
    assert err["rk4"] < err["rk2"] < err["euler"]
    assert err["heun"] < err["euler"]


@pytest.mark.parametrize("x0,xf,h", [(0.0, 2.0, 1e-320), (-1e308, 1e308, 1.0), (0.0, 2.0, 1e-8)])
def test_grille_non_representable_refusee(x0, xf, h):
    # Valeurs finies mais extrêmes : ValueError explicite, pas OverflowError.
    with pytest.raises(ValueError, match="non représentable|trop de pas"):
        methodes.grille(x0, xf, h)
