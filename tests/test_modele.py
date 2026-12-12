"""Validation du cadrage (issue #2)."""

import numpy as np
import pytest
import sympy as sp

from edo import modele
from edo.reference import residu_symbolique, x, y_proposition_rejetee, y_reference


def test_reference_annule_le_residu():
    assert residu_symbolique(y_reference) == 0


def test_reference_respecte_les_conditions_initiales():
    assert sp.simplify(y_reference.subs(x, modele.X0) - modele.Y0) == 0
    assert sp.simplify(sp.diff(y_reference, x).subs(x, modele.X0) - modele.V0) == 0


def test_proposition_initiale_n_est_pas_solution():
    # (1 + x) exp(-x^2/2) donne un résidu -x exp(-x^2/2) : on l'écarte.
    assert sp.simplify(residu_symbolique(y_proposition_rejetee) + x * sp.exp(-x**2 / 2)) == 0


def test_coefficients_definis_sur_l_intervalle():
    xs = np.linspace(*modele.INTERVALLE, 201)
    assert np.all(np.isfinite(modele.p(xs)))
    assert np.all(np.isfinite(modele.q(xs)))


def test_second_membre_est_le_systeme_attendu():
    u = np.array([2.0, -3.0])
    np.testing.assert_allclose(modele.second_membre(1.5, u), [-3.0, 1.5 * 3.0 - 2.0])


def test_probleme_de_reference():
    pb = modele.REFERENCE
    assert (pb.x0, pb.y0, pb.v0) == (0.0, 1.0, 1.0)
    assert pb.intervalle == (0.0, 2.0)


@pytest.mark.parametrize(
    "kwargs",
    [dict(xf=0.0), dict(xf=-1.0), dict(y0=float("nan")), dict(v0=float("inf"))],
)
def test_probleme_invalide(kwargs):
    with pytest.raises(ValueError):
        modele.ProblemeCauchy(**kwargs)
