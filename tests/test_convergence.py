"""Erreur, ordre de convergence et stabilité (issue #5).

Régime asymptotique retenu : pas h = 0.2/2^k (k = 0..5) sur [0, 2]. Les
erreurs y restent supérieures à 1e-11, très au-dessus de l'arrondi (~1e-15).
Tolérances sur l'ordre observé : +/- 0.15 pour Euler et RK2 (ordre 1 et 2),
+/- 0.3 pour RK4, sur les raffinements où h <= 0.1.
"""

import mpmath
import numpy as np
import pytest

from edo import convergence, methodes, modele

ORDRES = {"euler": 1, "rk2": 2, "heun": 2, "rk4": 4}
TOL = {"euler": 0.15, "rk2": 0.15, "heun": 0.15, "rk4": 0.3}


@pytest.fixture(scope="module")
def etude():
    return convergence.etude_convergence(convergence.PAS_TABLEAU)


@pytest.mark.parametrize("methode", ORDRES)
def test_erreur_decroit_avec_le_pas(etude, methode):
    e = [r.linf_y for r in etude[methode]]
    assert all(b < a for a, b in zip(e, e[1:]))
    fin = [r.fin_y for r in etude[methode]]
    assert all(b < a for a, b in zip(fin, fin[1:]))


@pytest.mark.parametrize("methode", ORDRES)
def test_ordre_observe_conforme_a_la_theorie(etude, methode):
    p = convergence.ordres_observes([r.linf_y for r in etude[methode]])
    asymptotique = p[1:]  # raffinements à partir de h = 0.1
    assert np.all(np.abs(asymptotique - ORDRES[methode]) < TOL[methode]), p


@pytest.mark.parametrize("methode", ORDRES)
def test_regime_hors_arrondi(etude, methode):
    assert min(r.linf_y for r in etude[methode]) > 1e-12


@pytest.mark.parametrize("methode", ORDRES)
def test_indicateurs_finis_et_positifs(etude, methode):
    for r in etude[methode]:
        for v in (r.linf_y, r.linf_v, r.fin_y):
            assert np.isfinite(v) and v >= 0


def test_erreur_par_rapport_a_la_formule_analytique():
    # Erreur à l'extrémité recalculée à partir d'une valeur exacte indépendante (mpmath).
    mpmath.mp.dps = 30
    exact = mpmath.exp(-2) + mpmath.sqrt(mpmath.pi / 2) * mpmath.exp(-2) * mpmath.erfi(mpmath.sqrt(2))
    sol = methodes.resoudre("rk4", 0.1)
    assert convergence.mesurer("rk4", 0.1).fin_y == pytest.approx(abs(float(exact) - sol.y[-1]), rel=1e-6)


def test_non_regression_euler_calcul_manuel():
    # Euler, h = 0.5 sur [0, 2], calculé à la main (valeurs dyadiques exactes) :
    # (1, 1) -> (1.5, 0.5) -> (1.75, -0.375) -> (1.5625, -1.0625) -> (1.03125, -1.046875)
    sol = methodes.resoudre("euler", 0.5)
    np.testing.assert_array_equal(sol.y, [1, 1.5, 1.75, 1.5625, 1.03125])
    np.testing.assert_array_equal(sol.v, [1, 0.5, -0.375, -1.0625, -1.046875])
    mpmath.mp.dps = 30
    exact2 = float(mpmath.exp(-2) * (1 + mpmath.sqrt(mpmath.pi / 2) * mpmath.erfi(mpmath.sqrt(2))))
    assert convergence.mesurer("euler", 0.5).fin_y == pytest.approx(1.03125 - exact2, rel=1e-12)
    assert exact2 == pytest.approx(0.7753233578020218, rel=1e-14)


def test_ordres_observes_calcul():
    np.testing.assert_allclose(convergence.ordres_observes([1.0, 0.25, 0.0625]), [2.0, 2.0])


@pytest.mark.parametrize("e", [[1.0, 0.0], [1.0, -1.0], [1.0, float("nan")]])
def test_ordres_observes_refuse_les_erreurs_invalides(e):
    with pytest.raises(ValueError):
        convergence.ordres_observes(e)


def test_suite_de_pas_non_decroissante_refusee():
    with pytest.raises(ValueError, match="décroissante"):
        convergence.etude_convergence([0.1, 0.2])


def test_grille_mal_construite_refusee():
    with pytest.raises(ValueError, match="ne divise pas"):
        convergence.mesurer("euler", 0.3)


def test_conditions_initiales_incoherentes_refusees():
    sol = methodes.resoudre("euler", 0.1)
    with pytest.raises(ValueError):
        convergence.erreurs(sol, modele.X0, 2.0, modele.V0)


@pytest.mark.parametrize("methode,attendu", [("euler", 20.05), ("rk4", 27.889)])
def test_abscisse_critique(methode, attendu):
    assert convergence.abscisse_critique(methode, 0.1) == pytest.approx(attendu, abs=1e-3)
    # h |lambda_-(x_c)| = alpha
    xc = convergence.abscisse_critique(methode, 0.1)
    assert 0.1 * abs(convergence.lambda_moins(xc)) == pytest.approx(convergence.ALPHA[methode])


@pytest.mark.parametrize("methode", ["euler", "rk2", "rk4"])
def test_instabilite_apres_l_abscisse_critique(methode):
    s = convergence.experience_stabilite(methode, 0.1)
    avant = s.x < s.x_critique - 1
    assert np.max(s.erreur[avant]) < 0.1
    assert s.x_explosion > s.x_critique
    assert not np.all(np.isfinite(s.erreur)) or s.erreur[-1] > 1


def test_pas_de_stabilite_sur_l_intervalle_de_comparaison():
    for m in convergence.METHODES:
        assert convergence.abscisse_critique(m, 0.2) > modele.INTERVALLE[1]
