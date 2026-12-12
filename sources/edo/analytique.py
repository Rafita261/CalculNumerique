"""Solution analytique de y'' + x y' + y = 0.

Base de solutions (voir chapitres/resolution_analytique.tex) :

    y1(x) = exp(-x^2/2)
    y2(x) = exp(-x^2/2) * int_0^x exp(t^2/2) dt = sqrt(2) D(x / sqrt(2))

où D(z) = exp(-z^2) int_0^z exp(s^2) ds est la fonction de Dawson
(``scipy.special.dawsn``). Cette écriture évite le dépassement de capacité de
la forme équivalente sqrt(pi/2) exp(-x^2/2) erfi(x/sqrt(2)).

Solution générale : y = A y1 + B y2, et y' = -x y + B (intégrale première
y' + x y = B, car l'équation s'écrit (y' + x y)' = 0).
Problème de référence (y(0) = 1, y'(0) = 1) : A = B = 1.
"""

from __future__ import annotations

import numpy as np
from scipy.special import dawsn

from . import modele

_RACINE2 = np.sqrt(2.0)


def y1(x):
    """Première solution de base exp(-x^2/2)."""
    x = np.asarray(x, dtype=float)
    return np.exp(-x**2 / 2)


def y2(x):
    """Seconde solution de base sqrt(2) D(x/sqrt(2)), avec y2(0)=0, y2'(0)=1."""
    x = np.asarray(x, dtype=float)
    return _RACINE2 * dawsn(x / _RACINE2)


def dy1(x):
    """Dérivée de y1 : -x y1(x)."""
    x = np.asarray(x, dtype=float)
    return -x * y1(x)


def dy2(x):
    """Dérivée de y2 : 1 - x y2(x)."""
    x = np.asarray(x, dtype=float)
    return 1.0 - x * y2(x)


def wronskien(x):
    """Wronskien W(y1, y2)(x) = y1 y2' - y1' y2 = exp(-x^2/2)."""
    return y1(x) * dy2(x) - dy1(x) * y2(x)


def constantes(x0: float = modele.X0, y0: float = modele.Y0, v0: float = modele.V0):
    """Constantes (A, B) telles que A y1 + B y2 vérifie y(x0)=y0, y'(x0)=v0.

    B est l'intégrale première y' + x y, conservée le long des solutions ;
    A s'obtient ensuite par y(x0) = y0. Le facteur exp(x0^2/2) limite
    l'usage à |x0| <~ 37 en double précision.
    """
    b = v0 + x0 * y0
    base = float(y1(x0))  # exp(-x0^2/2) vaut 0.0 en flottant dès |x0| > ~38.6
    if not (np.isfinite(b) and np.isfinite(base) and base > 0.0):
        raise ValueError(
            f"solution exacte non représentable en double précision pour x0={x0} "
            "(il faut |x0| <= 37 environ)"
        )
    a = (y0 - b * float(y2(x0))) / base
    if not np.isfinite(a):
        raise ValueError(f"solution exacte non représentable en double précision pour x0={x0}")
    return a, b


def solution_exacte(x, x0: float = modele.X0, y0: float = modele.Y0, v0: float = modele.V0):
    """Solution exacte y(x) du problème de Cauchy (x0, y0, v0)."""
    a, b = constantes(x0, y0, v0)
    return a * y1(x) + b * y2(x)


def derivee_exacte(x, x0: float = modele.X0, y0: float = modele.Y0, v0: float = modele.V0):
    """Dérivée exacte y'(x) = B - x y(x) du problème de Cauchy (x0, y0, v0)."""
    _, b = constantes(x0, y0, v0)
    x = np.asarray(x, dtype=float)
    return b - x * solution_exacte(x, x0, y0, v0)


def derivee_seconde_exacte(x, x0: float = modele.X0, y0: float = modele.Y0, v0: float = modele.V0):
    """Dérivée seconde exacte, tirée de l'équation : y'' = -x y' - y."""
    x = np.asarray(x, dtype=float)
    return -x * derivee_exacte(x, x0, y0, v0) - solution_exacte(x, x0, y0, v0)


def coefficients_serie(n: int, y0: float = modele.Y0, v0: float = modele.V0) -> np.ndarray:
    """Coefficients a_0..a_{n-1} de la série entière en 0 : a_{k+2} = -a_k/(k+2)."""
    a = np.zeros(n)
    if n > 0:
        a[0] = y0
    if n > 1:
        a[1] = v0
    for k in range(n - 2):
        a[k + 2] = -a[k] / (k + 2)
    return a
