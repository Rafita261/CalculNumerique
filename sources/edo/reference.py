"""Expression symbolique de la solution de référence du problème de Cauchy.

    y(x) = exp(-x^2/2) * (1 + int_0^x exp(t^2/2) dt)
         = exp(-x^2/2) + sqrt(pi/2) exp(-x^2/2) erfi(x / sqrt(2))

La forme avec erfi est utilisée par SymPy ; la version numérique stable
(fonction de Dawson) est dans ``edo.analytique``.
"""

from __future__ import annotations

import sympy as sp

x = sp.symbols("x", real=True)

#: Solution exacte de y'' + x y' + y = 0, y(0) = 1, y'(0) = 1.
y_reference = sp.exp(-x**2 / 2) * (1 + sp.sqrt(sp.pi / 2) * sp.erfi(x / sp.sqrt(2)))

#: Proposition initiale, conservée pour documenter pourquoi elle est rejetée.
y_proposition_rejetee = (1 + x) * sp.exp(-x**2 / 2)


def residu_symbolique(y: sp.Expr) -> sp.Expr:
    """Résidu simplifié y'' + x y' + y d'une expression en x."""
    return sp.simplify(sp.diff(y, x, 2) + x * sp.diff(y, x) + y)
