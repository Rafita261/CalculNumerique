"""Mesure de l'erreur, de l'ordre de convergence et de la stabilité.

Toutes les erreurs sont calculées par rapport à la solution analytique
(``edo.analytique``), jamais en comparant une méthode à elle-même.

Exécution (depuis la racine du dépôt) :

    python -m edo.convergence            # avec PYTHONPATH=sources

produit ``resultats/convergence.csv``, ``resultats/tab_convergence.tex``,
``resultats/tab_stabilite.tex``, ``figures/convergence.pdf`` et
``figures/stabilite.pdf``.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import analytique, methodes, modele

#: Pas du tableau de convergence : 0.2 / 2^k, qui divisent tous [0, 2].
PAS_TABLEAU = tuple(0.2 / 2**k for k in range(6))
#: Pas de la figure : 2 / 2^k, jusqu'au plancher d'arrondi de RK4.
PAS_FIGURE = tuple(2.0 / 2**k for k in range(1, 15))
#: Méthodes étudiées dans l'ordre d'affichage.
METHODES = ("euler", "rk2", "heun", "rk4")
#: Demi-largeur réelle de la région de stabilité absolue (|R(z)| <= 1, z <= 0).
ALPHA = {"euler": 2.0, "rk2": 2.0, "heun": 2.0, "rk4": 2.785293563405282}
#: Polynômes de stabilité R(z).
STABILITE = {
    "euler": lambda z: 1 + z,
    "rk2": lambda z: 1 + z + z**2 / 2,
    "heun": lambda z: 1 + z + z**2 / 2,
    "rk4": lambda z: 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24,
}

RACINE = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Erreurs:
    """Indicateurs d'erreur d'une approximation sur sa grille."""

    methode: str
    h: float
    n_pas: int
    linf_y: float  # max_n |y(x_n) - y_n|
    linf_v: float  # max_n |y'(x_n) - v_n|
    fin_y: float  # |y(x_N) - y_N|


def erreurs(sol: methodes.Solution, x0: float, y0: float, v0: float) -> Erreurs:
    """Erreurs de ``sol`` par rapport à la solution exacte de (x0, y0, v0)."""
    if sol.x[0] != x0 or sol.y[0] != y0 or sol.v[0] != v0:
        raise ValueError("la solution ne part pas des conditions initiales annoncées")
    ey = np.abs(analytique.solution_exacte(sol.x, x0, y0, v0) - sol.y)
    ev = np.abs(analytique.derivee_exacte(sol.x, x0, y0, v0) - sol.v)
    return Erreurs(sol.methode, sol.h, len(sol.x) - 1, float(ey.max()), float(ev.max()), float(ey[-1]))


def mesurer(methode: str, h: float, x0=modele.X0, xf=modele.INTERVALLE[1], y0=modele.Y0, v0=modele.V0) -> Erreurs:
    return erreurs(methodes.resoudre(methode, h, x0, xf, y0, v0), x0, y0, v0)


def ordres_observes(erreurs_successives, rapport: float = 2.0) -> np.ndarray:
    """p = log(E(h) / E(h/r)) / log(r) pour des pas divisés par r."""
    e = np.asarray(erreurs_successives, dtype=float)
    if np.any(~np.isfinite(e)) or np.any(e <= 0):
        raise ValueError("les erreurs doivent être finies et strictement positives")
    return np.log(e[:-1] / e[1:]) / np.log(rapport)


def etude_convergence(pas=PAS_TABLEAU, liste_methodes=METHODES, **probleme) -> dict[str, list[Erreurs]]:
    """Erreurs de chaque méthode pour une suite de pas décroissante."""
    pas = tuple(pas)
    if any(b >= a for a, b in zip(pas, pas[1:])):
        raise ValueError("la suite de pas doit être strictement décroissante")
    return {m: [mesurer(m, h, **probleme) for h in pas] for m in liste_methodes}


# --------------------------------------------------------------------------
# Stabilité
# --------------------------------------------------------------------------

def lambda_moins(x):
    """Valeur propre de plus grand module de A(x) pour x >= 2 (partie réelle sinon)."""
    x = np.asarray(x, dtype=float)
    return -(x + np.sqrt(np.maximum(x**2 - 4, 0.0))) / 2


def abscisse_critique(methode: str, h: float) -> float:
    """x_c tel que h |lambda_-(x_c)| = alpha : x_c = alpha/h + h/alpha."""
    a = ALPHA[methode]
    return a / h + h / a


@dataclass(frozen=True)
class Stabilite:
    methode: str
    h: float
    x_critique: float
    x_prevu: float  # si toute l'erreur en x_c portait sur le mode raide
    x_explosion: float  # premier x où |e_n| > 1 (nan si jamais)
    x: np.ndarray
    erreur: np.ndarray


def experience_stabilite(methode: str, h: float, xf: float = 40.0) -> Stabilite:
    """Intègre le problème de référence sur [0, xf] et repère l'explosion."""
    with np.errstate(over="ignore", invalid="ignore"):
        sol = methodes.resoudre(methode, h, xf=xf)
        err = np.abs(sol.y - analytique.solution_exacte(sol.x))
    xc = abscisse_critique(methode, h)
    ic = int(np.searchsorted(sol.x, xc))
    x_prevu = float("nan")
    if ic < len(sol.x) and np.isfinite(err[ic]) and err[ic] > 0:
        gain = np.cumsum(np.log(np.abs(STABILITE[methode](h * lambda_moins(sol.x[ic:])))))
        j = np.flatnonzero(gain > -np.log(err[ic]))
        if j.size:
            x_prevu = float(sol.x[min(ic + j[0] + 1, len(sol.x) - 1)])
    au_dessus = np.flatnonzero(~(err <= 1.0))
    x_expl = float(sol.x[au_dessus[0]]) if au_dessus.size else float("nan")
    return Stabilite(methode, h, xc, x_prevu, x_expl, sol.x, err)


# --------------------------------------------------------------------------
# Sorties : CSV, tableaux LaTeX, figures
# --------------------------------------------------------------------------

def _nombre(v: float, chiffres: int = 2) -> str:
    """Notation scientifique LaTeX à virgule décimale."""
    if not np.isfinite(v):
        return "--"
    m, e = f"{v:.{chiffres}e}".split("e")
    return f"${m.replace('.', '{,}')}\\times10^{{{int(e)}}}$"


def _decimal(v: float, chiffres: int = 2) -> str:
    if not np.isfinite(v):
        return "--"
    return f"{v:.{chiffres}f}".replace(".", "{,}")


def ecrire_csv(resultats: dict[str, list[Erreurs]], chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["methode", "h", "n_pas", "linf_y", "linf_v", "fin_y", "ordre_linf_y"])
        for m, liste in resultats.items():
            p = ordres_observes([e.linf_y for e in liste])
            for i, e in enumerate(liste):
                w.writerow([m, repr(e.h), e.n_pas, repr(e.linf_y), repr(e.linf_v), repr(e.fin_y),
                            "" if i == 0 else f"{p[i - 1]:.4f}"])


def tableau_convergence(resultats: dict[str, list[Erreurs]]) -> str:
    """Tableau LaTeX : erreur L_inf sur y et ordre observé, par méthode et par pas."""
    ms = list(resultats)
    lignes = [
        "\\begin{tabular}{c" + "rc" * len(ms) + "}",
        "\\toprule",
        "& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{methodes.NOMS[m]}}}" for m in ms) + " \\\\",
        "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(ms))),
        "$h$ & " + " & ".join(["$E_\\infty(h)$ & $p_{\\mathrm{obs}}$"] * len(ms)) + " \\\\",
        "\\midrule",
    ]
    ordres = {m: ordres_observes([e.linf_y for e in resultats[m]]) for m in ms}
    for i, h in enumerate(e.h for e in resultats[ms[0]]):
        cellules = [f"{h:g}".replace(".", "{,}")]
        for m in ms:
            cellules.append(_nombre(resultats[m][i].linf_y))
            cellules.append("--" if i == 0 else _decimal(ordres[m][i - 1]))
        lignes.append(" & ".join(cellules) + " \\\\")
    lignes += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lignes)


def tableau_stabilite(experiences: list[Stabilite]) -> str:
    lignes = [
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Méthode & $h$ & $\\alpha$ & $x_c$ (théorie) & $x$ prévu & $x$ observé ($\\abs{e_n}>1$) \\\\",
        "\\midrule",
    ]
    for s in experiences:
        lignes.append(" & ".join([
            methodes.NOMS[s.methode], f"{s.h:g}".replace(".", "{,}"), _decimal(ALPHA[s.methode], 3),
            _decimal(s.x_critique), _decimal(s.x_prevu, 1), _decimal(s.x_explosion, 1),
        ]) + " \\\\")
    lignes += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lignes)


STYLES = {
    "euler": dict(color="#c0392b", marker="o"),
    "rk2": dict(color="#2471a3", marker="s"),
    "heun": dict(color="#7d3c98", marker="^"),
    "rk4": dict(color="#1e8449", marker="D"),
}


def figure_convergence(resultats: dict[str, list[Erreurs]], chemin: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.8))
    for m, liste in resultats.items():
        hs = np.array([e.h for e in liste])
        es = np.array([e.linf_y for e in liste])
        ax.loglog(hs, es, label=f"{methodes.NOMS[m]} (ordre {methodes.ordre_theorique(m)})",
                  markersize=4, linewidth=1.2, **STYLES[m])
    # Droites de référence h^p, placées sous les courbes correspondantes.
    for p, c, h_min in ((1, 0.25, 1e-4), (2, 0.08, 1e-4), (4, 1.2e-3, 2e-3)):
        href = np.array([h_min, 0.5])
        ax.loglog(href, c * href**p, ":", color="0.4", linewidth=1.0)
        ax.annotate(f"$\\propto h^{p}$", (href[0], c * href[0] ** p), fontsize=8, color="0.3",
                    xytext=(-4, -2), textcoords="offset points", ha="right", va="top")
    ax.axhline(np.finfo(float).eps, color="0.6", linewidth=0.8, linestyle="--")
    ax.annotate("précision machine", (1.2e-4, np.finfo(float).eps * 1.6), fontsize=8, color="0.4")
    ax.set_ylim(1e-17, 10)
    ax.set_xlabel("pas $h$")
    ax.set_ylabel(r"$E_\infty(h)=\max_n |y_{\mathrm{ex}}(x_n)-y_n|$")
    ax.set_title(r"Erreur globale en fonction du pas — $y''+xy'+y=0$, $y(0)=y'(0)=1$, $x\in[0,2]$",
                 fontsize=9)
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin)
    plt.close(fig)


def figure_stabilite(experiences: list[Stabilite], chemin: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.6))
    couleurs = ["#c0392b", "#1e8449", "#2471a3", "#7d3c98", "#b9770e"]
    for s, couleur in zip(experiences, couleurs):
        courbe = np.where(np.isfinite(s.erreur), s.erreur, np.nan)
        ax.semilogy(s.x, courbe, label=f"{methodes.NOMS[s.methode]}, $h={s.h:g}$ ($x_c={s.x_critique:.2f}$)",
                    linewidth=1.1, color=couleur)
        ax.axvline(s.x_critique, color=couleur, linestyle="--", linewidth=0.8)
    ax.set_ylim(1e-14, 1e6)
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"$|y_{\mathrm{ex}}(x_n)-y_n|$")
    ax.set_title(r"Instabilité des schémas explicites sur $[0,40]$ (tirets : $x_c=\alpha/h+h/\alpha$)",
                 fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--racine", type=Path, default=RACINE, help="racine du dépôt")
    args = parser.parse_args(argv)
    res_dir, fig_dir = args.racine / "resultats", args.racine / "figures"

    tableau = etude_convergence(PAS_TABLEAU)
    ecrire_csv(tableau, res_dir / "convergence.csv")
    (res_dir / "tab_convergence.tex").write_text(tableau_convergence(tableau), encoding="utf-8")
    figure_convergence(etude_convergence(PAS_FIGURE), fig_dir / "convergence.pdf")

    experiences = [experience_stabilite(m, h) for h in (0.2, 0.1) for m in METHODES]
    (res_dir / "tab_stabilite.tex").write_text(tableau_stabilite(experiences), encoding="utf-8")
    figure_stabilite([s for s in experiences if s.h == 0.1 and s.methode in ("euler", "rk4")]
                     + [s for s in experiences if s.h == 0.2 and s.methode == "rk4"],
                     fig_dir / "stabilite.pdf")

    for m, liste in tableau.items():
        p = ordres_observes([e.linf_y for e in liste])
        print(f"{methodes.NOMS[m]:<20} ordres observés : " + " ".join(f"{x:.2f}" for x in p))


if __name__ == "__main__":
    main()
