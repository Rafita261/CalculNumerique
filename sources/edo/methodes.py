"""Méthodes à un pas explicites pour le système U' = F(x, U).

Méthodes disponibles (voir chapitres/resolution_numerique.tex) :

* ``euler`` : Euler explicite, ordre 1 ;
* ``rk2``   : Runge-Kutta d'ordre 2 du point milieu ;
* ``heun``  : Runge-Kutta d'ordre 2 de Heun (trapèzes explicite) ;
* ``rk4``   : Runge-Kutta classique d'ordre 4.

Les algorithmes sont écrits explicitement : aucun solveur de bibliothèque
n'est utilisé pour produire les approximations étudiées.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import modele

ChampVecteurs = Callable[[float, np.ndarray], np.ndarray]

#: Tolérance relative pour décider si un pas divise exactement l'intervalle.
TOLERANCE_GRILLE = 1e-9
#: Nombre maximal de pas d'une grille (limite la mémoire et le temps de calcul).
N_MAX = 10_000_000


def pas_euler(f: ChampVecteurs, x: float, u: np.ndarray, h: float) -> np.ndarray:
    """U_{n+1} = U_n + h F(x_n, U_n)."""
    return u + h * f(x, u)


def pas_point_milieu(f: ChampVecteurs, x: float, u: np.ndarray, h: float) -> np.ndarray:
    """RK2 du point milieu : U_{n+1} = U_n + h F(x_n + h/2, U_n + h/2 K1)."""
    k1 = f(x, u)
    k2 = f(x + h / 2, u + h / 2 * k1)
    return u + h * k2


def pas_heun(f: ChampVecteurs, x: float, u: np.ndarray, h: float) -> np.ndarray:
    """RK2 de Heun : U_{n+1} = U_n + h/2 (K1 + K2), K2 = F(x_n + h, U_n + h K1)."""
    k1 = f(x, u)
    k2 = f(x + h, u + h * k1)
    return u + h / 2 * (k1 + k2)


def pas_rk4(f: ChampVecteurs, x: float, u: np.ndarray, h: float) -> np.ndarray:
    """Runge-Kutta classique d'ordre 4."""
    k1 = f(x, u)
    k2 = f(x + h / 2, u + h / 2 * k1)
    k3 = f(x + h / 2, u + h / 2 * k2)
    k4 = f(x + h, u + h * k3)
    return u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


#: Fonction de pas et ordre théorique de chaque méthode.
METHODES: dict[str, tuple[Callable, int]] = {
    "euler": (pas_euler, 1),
    "rk2": (pas_point_milieu, 2),
    "heun": (pas_heun, 2),
    "rk4": (pas_rk4, 4),
}

#: Noms lisibles pour les légendes et tableaux.
NOMS = {
    "euler": "Euler explicite",
    "rk2": "RK2 (point milieu)",
    "heun": "RK2 (Heun)",
    "rk4": "RK4 classique",
}


def ordre_theorique(methode: str) -> int:
    return _verifier_methode(methode)[1]


def _verifier_methode(methode: str):
    try:
        return METHODES[methode]
    except KeyError:
        raise ValueError(
            f"méthode inconnue {methode!r} ; choix possibles : {', '.join(METHODES)}"
        ) from None


def grille(x0: float, xf: float, h: float) -> np.ndarray:
    """Grille uniforme x_n = x0 + n h, n = 0..N, avec N h = xf - x0.

    Le pas doit être strictement positif et diviser l'intervalle (à
    TOLERANCE_GRILLE près en relatif) ; le dernier point vaut exactement xf.
    """
    for nom, valeur in (("x0", x0), ("xf", xf), ("h", h)):
        if not np.isfinite(valeur):
            raise ValueError(f"{nom} doit être un réel fini (reçu {valeur!r})")
    if not xf > x0:
        raise ValueError(f"intervalle incohérent : il faut x0 < xf (reçu [{x0}, {xf}])")
    if not h > 0:
        raise ValueError(f"le pas doit être strictement positif (reçu h={h})")
    longueur = xf - x0
    if not (np.isfinite(longueur) and np.isfinite(longueur / h)):
        raise ValueError(f"grille non représentable : intervalle [{x0}, {xf}] trop grand ou pas h={h} trop petit")
    if longueur / h > N_MAX + 0.5:
        raise ValueError(f"trop de pas : {longueur / h:.3g} pas demandés (maximum {N_MAX})")
    n = int(round(longueur / h))
    if n < 1 or abs(n * h - longueur) > TOLERANCE_GRILLE * longueur:
        raise ValueError(
            f"le pas h={h} ne divise pas l'intervalle [{x0}, {xf}] "
            f"(longueur / h = {longueur / h:.6g})"
        )
    x = x0 + h * np.arange(n + 1)
    x[-1] = xf
    return x


@dataclass(frozen=True)
class Solution:
    """Approximation numérique sur une grille."""

    methode: str
    h: float
    x: np.ndarray
    y: np.ndarray
    v: np.ndarray


def integrer(methode: str, f: ChampVecteurs, x: np.ndarray, u0) -> np.ndarray:
    """Applique la méthode sur une grille donnée ; renvoie U aux points de la grille."""
    pas, _ = _verifier_methode(methode)
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 1:
        raise ValueError("la grille doit être un tableau 1D non vide")
    if x.size > 1 and not np.all(np.diff(x) > 0):
        raise ValueError("la grille doit être strictement croissante")
    u = np.empty((x.size, np.size(u0)))
    u[0] = u0
    for n in range(x.size - 1):
        u[n + 1] = pas(f, x[n], u[n], x[n + 1] - x[n])
    return u


def resoudre(
    methode: str,
    h: float,
    x0: float = modele.X0,
    xf: float = modele.INTERVALLE[1],
    y0: float = modele.Y0,
    v0: float = modele.V0,
) -> Solution:
    """Résout y'' + x y' + y = 0, y(x0)=y0, y'(x0)=v0 sur [x0, xf] avec un pas h."""
    _verifier_methode(methode)
    for nom, valeur in (("y0", y0), ("v0", v0)):
        if not np.isfinite(valeur):
            raise ValueError(f"{nom} doit être un réel fini (reçu {valeur!r})")
    x = grille(x0, xf, h)
    u = integrer(methode, modele.second_membre, x, [y0, v0])
    return Solution(methode=methode, h=h, x=x, y=u[:, 0], v=u[:, 1])
