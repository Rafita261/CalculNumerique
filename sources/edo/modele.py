"""Définition du problème de Cauchy étudié dans le projet.

Problème de référence (variable indépendante x sans dimension) :

    y''(x) + x y'(x) + y(x) = 0,    y(0) = 1,    y'(0) = 1,

étudié sur l'intervalle de comparaison I = [0, 2].

L'équation s'écrit sous la forme générale y'' + p(x) y' + q(x) y = 0 avec
p(x) = x (coefficient variable) et q(x) = 1. Les deux coefficients sont des
polynômes, donc continus sur tout R : le problème de Cauchy admet une unique
solution définie sur R entier (théorème de Cauchy-Lipschitz linéaire).

Remarque : la référence (1 + x) exp(-x^2/2) envisagée au départ ne vérifie pas
l'équation (son résidu vaut -x exp(-x^2/2)). La solution exacte retenue est

    y(x) = exp(-x^2/2) + sqrt(2) D(x / sqrt(2)),

où D est la fonction de Dawson ; sa dérivation figure dans
``chapitres/resolution_analytique.tex``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Abscisse initiale du problème de Cauchy.
X0: float = 0.0
#: Valeur initiale y(X0).
Y0: float = 1.0
#: Valeur initiale y'(X0).
V0: float = 1.0
#: Intervalle de comparaison retenu pour les calculs de référence.
INTERVALLE: tuple[float, float] = (0.0, 2.0)


def p(x):
    """Coefficient de y' dans y'' + p(x) y' + q(x) y = 0 (ici p(x) = x)."""
    return np.asarray(x, dtype=float)


def q(x):
    """Coefficient de y dans y'' + p(x) y' + q(x) y = 0 (ici q(x) = 1)."""
    return np.ones_like(np.asarray(x, dtype=float))


def second_membre(x: float, u: np.ndarray) -> np.ndarray:
    """Champ de vecteurs du système du premier ordre équivalent.

    Avec u = (u1, u2) = (y, y') : u1' = u2 et u2' = -x u2 - u1.
    """
    u = np.asarray(u, dtype=float)
    return np.array([u[1], -p(x) * u[1] - q(x) * u[0]], dtype=float)


def residu(x, y, dy, d2y):
    """Résidu R = y'' + x y' + y, nul pour une solution exacte."""
    return d2y + p(x) * dy + q(x) * y


@dataclass(frozen=True)
class ProblemeCauchy:
    """Données complètes d'un problème de Cauchy pour l'EDO étudiée."""

    x0: float = X0
    y0: float = Y0
    v0: float = V0
    xf: float = INTERVALLE[1]

    def __post_init__(self) -> None:
        for nom in ("x0", "y0", "v0", "xf"):
            valeur = getattr(self, nom)
            if not np.isfinite(valeur):
                raise ValueError(f"{nom} doit être un réel fini (reçu {valeur!r})")
        if not self.xf > self.x0:
            raise ValueError(
                f"intervalle incohérent : il faut x0 < xf (reçu x0={self.x0}, xf={self.xf})"
            )

    @property
    def intervalle(self) -> tuple[float, float]:
        return (self.x0, self.xf)


#: Problème de référence commun à l'analyse, aux méthodes et aux simulations.
REFERENCE = ProblemeCauchy()
