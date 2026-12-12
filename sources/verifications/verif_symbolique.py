"""Vérification symbolique de la solution exacte (présentée dans le rapport)."""
import sympy as sp

x, A, B = sp.symbols("x A B", real=True)
t = sp.symbols("t", real=True)

y1 = sp.exp(-x**2 / 2)
y2 = sp.exp(-x**2 / 2) * sp.integrate(sp.exp(t**2 / 2), (t, 0, x))
residu = lambda y: sp.simplify(sp.diff(y, x, 2) + x * sp.diff(y, x) + y)

print("y2 =", y2)
print("résidu de y1 :", residu(y1))
print("résidu de y2 :", residu(y2))
print("résidu de A*y1 + B*y2 :", residu(A * y1 + B * y2))
print("wronskien :", sp.simplify(y1 * sp.diff(y2, x) - sp.diff(y1, x) * y2))

y = A * y1 + B * y2
print("constantes :", sp.solve([y.subs(x, 0) - 1, sp.diff(y, x).subs(x, 0) - 1], [A, B]))

yex = y1 + y2
print("y(0) =", yex.subs(x, 0), "  y'(0) =", sp.diff(yex, x).subs(x, 0))
print("série :", sp.series(yex, x, 0, 8))
print("résidu de (1+x)exp(-x^2/2) :", residu((1 + x) * sp.exp(-x**2 / 2)))
