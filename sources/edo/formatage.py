"""Mise en forme commune des tableaux LaTeX et des figures.

Un seul endroit pour l'écriture des nombres (virgule décimale française) et
pour la couleur/le marqueur de chaque méthode, afin que les tableaux et les
figures produits par ``edo.convergence`` et ``edo.simulation`` restent
cohérents entre eux.
"""

from __future__ import annotations

import numpy as np

#: Couleur et marqueur de chaque méthode dans toutes les figures.
COULEURS = {"euler": "#c0392b", "rk2": "#2471a3", "heun": "#7d3c98", "rk4": "#1e8449"}
MARQUEURS = {"euler": "o", "rk2": "s", "heun": "^", "rk4": "D"}


def scientifique(v: float, chiffres: int = 2) -> str:
    """Notation scientifique LaTeX à virgule décimale : $1{,}23\\times10^{-4}$."""
    if not np.isfinite(v):
        return "--"
    m, e = f"{v:.{chiffres}e}".split("e")
    return f"${m.replace('.', '{,}')}\\times10^{{{int(e)}}}$"


def decimal(v: float, chiffres: int = 2) -> str:
    """Nombre à virgule fixe, virgule décimale : 1{,}23."""
    if not np.isfinite(v):
        return "--"
    return f"{v:.{chiffres}f}".replace(".", "{,}")


def nombre(v: float, f: str = ".6f") -> str:
    """Nombre au format Python ``f``, virgule décimale et signe moins LaTeX."""
    return f"{v:{f}}".replace(".", "{,}").replace("-", "$-$")
