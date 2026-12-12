"""Validation de la solution analytique (issue #3)."""

import mpmath
import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp

from edo import analytique, modele
from edo.reference import residu_symbolique, x, y_reference

A, B = sp.symbols("A B", real=True)
Y1 = sp.exp(-x**2 / 2)
Y2 = sp.exp(-x**2 / 2) * sp.Integral(sp.exp(sp.Symbol("t") ** 2 / 2), (sp.Symbol("t"), 0, x))


def test_y1_est_solution():
    assert residu_symbolique(Y1) == 0


def test_y2_est_solution():
    assert residu_symbolique(Y2.doit()) == 0


def test_solution_generale_annule_le_residu():
    assert residu_symbolique(A * Y1 + B * Y2.doit()) == 0


def test_wronskien_symbolique_non_nul():
    y2 = Y2.doit()
    w = sp.simplify(Y1 * sp.diff(y2, x) - sp.diff(Y1, x) * y2)
    assert sp.simplify(w - sp.exp(-x**2 / 2)) == 0


def test_constantes_du_probleme_de_reference():
    y = A * Y1 + B * Y2.doit()
    sol = sp.solve([y.subs(x, 0) - 1, sp.diff(y, x).subs(x, 0) - 1], [A, B])
    assert sol == {A: 1, B: 1}
    assert analytique.constantes() == pytest.approx((1.0, 1.0))


def test_conditions_initiales_formule_numerique():
    assert float(analytique.solution_exacte(0.0)) == 1.0
    assert float(analytique.derivee_exacte(0.0)) == 1.0


def test_formule_numerique_identique_a_la_formule_symbolique():
    f = sp.lambdify(x, y_reference, modules="mpmath")
    df = sp.lambdify(x, sp.diff(y_reference, x), modules="mpmath")
    mpmath.mp.dps = 30
    for xi in np.linspace(0, 2, 21):
        assert float(analytique.solution_exacte(xi)) == pytest.approx(float(f(xi)), rel=1e-14, abs=1e-15)
        assert float(analytique.derivee_exacte(xi)) == pytest.approx(float(df(xi)), rel=1e-13, abs=1e-14)


def test_residu_numerique_par_differences_finies():
    xs = np.linspace(0.1, 1.9, 19)
    h = 1e-4
    y = analytique.solution_exacte
    d2 = (y(xs + h) - 2 * y(xs) + y(xs - h)) / h**2
    d1 = (y(xs + h) - y(xs - h)) / (2 * h)
    assert np.max(np.abs(modele.residu(xs, y(xs), d1, d2))) < 1e-6


def test_wronskien_numerique():
    xs = np.linspace(-3, 3, 61)
    np.testing.assert_allclose(analytique.wronskien(xs), np.exp(-xs**2 / 2), rtol=1e-13)
    assert np.all(analytique.wronskien(xs) > 0)


def test_serie_entiere_coincide_avec_la_solution():
    a = analytique.coefficients_serie(40)
    np.testing.assert_allclose(a[:6], [1, 1, -1 / 2, -1 / 3, 1 / 8, 1 / 15])
    xs = np.linspace(0, 1.5, 16)
    serie = np.polynomial.polynomial.polyval(xs, a)
    np.testing.assert_allclose(serie, analytique.solution_exacte(xs), rtol=1e-12)


@pytest.mark.parametrize("x0,y0,v0", [(0.0, 1.0, 1.0), (0.0, 0.0, 1.0), (0.5, -1.0, 2.0), (-1.0, 2.0, 0.0)])
def test_conditions_initiales_generales(x0, y0, v0):
    assert float(analytique.solution_exacte(x0, x0, y0, v0)) == pytest.approx(y0, abs=1e-14)
    assert float(analytique.derivee_exacte(x0, x0, y0, v0)) == pytest.approx(v0, abs=1e-14)


@pytest.mark.parametrize("x0,y0,v0,xf", [(0.0, 1.0, 1.0, 2.0), (0.5, -1.0, 2.0, 4.0)])
def test_comparaison_avec_un_solveur_independant(x0, y0, v0, xf):
    # Comparaison secondaire uniquement : DOP853 à haute précision.
    xs = np.linspace(x0, xf, 11)
    sol = solve_ivp(modele.second_membre, (x0, xf), [y0, v0], method="DOP853",
                    t_eval=xs, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sol.y[0], analytique.solution_exacte(xs, x0, y0, v0), atol=1e-10)
    np.testing.assert_allclose(sol.y[1], analytique.derivee_exacte(xs, x0, y0, v0), atol=1e-10)


def test_comportement_asymptotique():
    xs = np.array([20.0, 50.0, 100.0])
    np.testing.assert_allclose(xs * analytique.solution_exacte(xs), 1.0, rtol=5e-3)


@pytest.mark.parametrize("x0", [40.0, -50.0])
def test_constantes_non_representables(x0):
    # exp(-x0^2/2) vaut 0.0 en double précision : ValueError, pas ZeroDivisionError.
    with pytest.raises(ValueError, match="non représentable"):
        analytique.constantes(x0, 1.0, 1.0)
