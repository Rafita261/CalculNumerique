"""Simulations : comparaison solution exacte / Euler / RK2 / RK4.

Trois modes, depuis la racine du dépôt (avec ``PYTHONPATH=sources``) :

    python -m edo.simulation batch
        régénère toutes les figures et tableaux de simulation du rapport
        (figures/*.pdf, resultats/*.tex) sans intervention ;

    python -m edo.simulation comparer --methodes euler rk4 --h 0.1 \
        --x0 0 --xf 2 --y0 1 --v0 1 [--sortie figure.pdf]
        une simulation paramétrée (affichée, ou enregistrée avec --sortie) ;

    python -m edo.simulation interactif
        interface graphique (curseurs matplotlib) : méthode, nombre de pas,
        borne finale et conditions initiales.

La référence exacte de chaque simulation est recalculée par la formule
générale de ``edo.analytique`` pour les conditions initiales choisies.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import analytique, methodes, modele

RACINE = Path(__file__).resolve().parents[2]

COULEURS = {"euler": "#c0392b", "rk2": "#2471a3", "heun": "#7d3c98", "rk4": "#1e8449"}
TRAITS = {"euler": "o-", "rk2": "s-", "heun": "^-", "rk4": "D-"}


def _matplotlib(interactif: bool = False):
    import matplotlib

    if not interactif:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


@dataclass
class Simulation:
    """Résultat d'une simulation : grille, approximations et référence exacte."""

    probleme: modele.ProblemeCauchy
    h: float
    solutions: dict[str, methodes.Solution] = field(default_factory=dict)

    @property
    def x(self) -> np.ndarray:
        return next(iter(self.solutions.values())).x

    def exacte(self, x=None) -> np.ndarray:
        pb = self.probleme
        return analytique.solution_exacte(self.x if x is None else x, pb.x0, pb.y0, pb.v0)

    def erreur(self, methode: str) -> np.ndarray:
        return np.abs(self.solutions[methode].y - self.exacte())

    def description(self) -> str:
        pb = self.probleme
        return (f"$h={self.h:g}$, $x\\in[{pb.x0:g},{pb.xf:g}]$, "
                f"$y({pb.x0:g})={pb.y0:g}$, $y'({pb.x0:g})={pb.v0:g}$")


def simuler(liste_methodes, h: float, x0: float = modele.X0, xf: float = modele.INTERVALLE[1],
            y0: float = modele.Y0, v0: float = modele.V0) -> Simulation:
    """Résout le problème (x0, y0, v0) sur [x0, xf] avec chaque méthode et le pas h.

    Lève ValueError avec un message explicite si un réglage est invalide.
    """
    liste_methodes = list(liste_methodes)
    if not liste_methodes:
        raise ValueError("au moins une méthode doit être choisie")
    pb = modele.ProblemeCauchy(x0=x0, y0=y0, v0=v0, xf=xf)
    sim = Simulation(pb, h)
    for m in liste_methodes:
        sim.solutions[m] = methodes.resoudre(m, h, x0, xf, y0, v0)
    return sim


# --------------------------------------------------------------------------
# Tracés
# --------------------------------------------------------------------------

def tracer_comparaison(sim: Simulation, ax_sol, ax_err, marqueurs: bool = True) -> None:
    """Solutions (haut) et erreurs absolues en échelle log (bas)."""
    xf = np.linspace(sim.probleme.x0, sim.probleme.xf, 600)
    ax_sol.plot(xf, sim.exacte(xf), "k-", linewidth=1.6, label="solution exacte")
    for m, sol in sim.solutions.items():
        style = TRAITS[m] if marqueurs else "-"
        ax_sol.plot(sol.x, sol.y, style, color=COULEURS[m], markersize=3, linewidth=1, label=methodes.NOMS[m])
        err = sim.erreur(m)
        ax_err.semilogy(sol.x[1:], err[1:], style, color=COULEURS[m], markersize=3, linewidth=1,
                        label=methodes.NOMS[m])
    ax_sol.set_ylabel("$y(x)$")
    ax_sol.set_title(sim.description(), fontsize=9)
    ax_sol.legend(fontsize=8)
    ax_sol.grid(True, alpha=0.3)
    ax_err.set_xlabel("$x$")
    ax_err.set_ylabel(r"$|y_{\mathrm{ex}}(x_n)-y_n|$")
    ax_err.grid(True, alpha=0.3)


def figure_comparaison(sim: Simulation, titre: str | None = None):
    plt = _matplotlib()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6.2), sharex=True, height_ratios=(3, 2))
    tracer_comparaison(sim, a1, a2)
    if titre:
        fig.suptitle(titre, fontsize=10)
    fig.tight_layout()
    return fig


def figure_effet_du_pas(methode: str, pas, **probleme):
    plt = _matplotlib()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8))
    sims = [simuler([methode], h, **probleme) for h in pas]
    xf = np.linspace(sims[0].probleme.x0, sims[0].probleme.xf, 600)
    a1.plot(xf, sims[0].exacte(xf), "k-", linewidth=1.6, label="solution exacte")
    teintes = plt.cm.viridis(np.linspace(0, 0.85, len(pas)))
    for sim, h, c in zip(sims, pas, teintes):
        sol = sim.solutions[methode]
        a1.plot(sol.x, sol.y, "o-", color=c, markersize=2.5, linewidth=1, label=f"$h={h:g}$")
        a2.semilogy(sol.x[1:], sim.erreur(methode)[1:], "-", color=c, linewidth=1.2, label=f"$h={h:g}$")
    pb = sims[0].probleme
    a1.set_title(f"{methodes.NOMS[methode]} : solutions sur $[{pb.x0:g},{pb.xf:g}]$", fontsize=9)
    a2.set_title(f"{methodes.NOMS[methode]} : erreur absolue", fontsize=9)
    for a in (a1, a2):
        a.set_xlabel("$x$")
        a.grid(True, alpha=0.3)
        a.legend(fontsize=7)
    a1.set_ylabel("$y(x)$")
    a2.set_ylabel(r"$|y_{\mathrm{ex}}(x_n)-y_n|$")
    fig.tight_layout()
    return fig, sims


#: Conditions initiales de l'expérience de sensibilité (x0 = 0).
CONDITIONS_SENSIBILITE = ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0), (1.0, -1.0), (-1.0, 2.0), (2.0, 1.0))


def figure_sensibilite(h: float = 0.1, xf: float = 6.0, methode: str = "rk4"):
    """Effet des conditions initiales : solutions et plan de phase (y, y')."""
    plt = _matplotlib()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    lignes = []
    teintes = plt.cm.tab10(np.arange(len(CONDITIONS_SENSIBILITE)))
    for (y0, v0), c in zip(CONDITIONS_SENSIBILITE, teintes):
        sim = simuler([methode], h, 0.0, xf, y0, v0)
        sol = sim.solutions[methode]
        xs = np.linspace(0, xf, 600)
        etiquette = f"$({y0:g},{v0:g})$"
        a1.plot(xs, sim.exacte(xs), "-", color=c, linewidth=1.2, label=etiquette)
        a1.plot(sol.x[::5], sol.y[::5], "o", color=c, markersize=3)
        a2.plot(sol.y, sol.v, "-", color=c, linewidth=1.2, label=etiquette)
        a2.plot([y0], [v0], "o", color=c, markersize=5)
        _, b = analytique.constantes(0.0, y0, v0)
        lignes.append((y0, v0, b, float(sim.exacte(np.array([xf]))[0]), float(sim.erreur(methode).max())))
    a1.set_title(f"Solutions exactes (traits) et {methodes.NOMS[methode]} (points), $h={h:g}$", fontsize=9)
    a1.set_xlabel("$x$")
    a1.set_ylabel("$y(x)$")
    a2.set_title(f"Plan de phase $(y, y')$ sur $[0,{xf:g}]$, {methodes.NOMS[methode]}", fontsize=9)
    a2.set_xlabel("$y$")
    a2.set_ylabel("$y'$")
    for a in (a1, a2):
        a.grid(True, alpha=0.3)
        a.axhline(0, color="0.6", linewidth=0.6)
    a1.legend(fontsize=7, title="$(y_0, v_0)$", title_fontsize=7)
    fig.tight_layout()
    return fig, lignes


# --------------------------------------------------------------------------
# Tableaux
# --------------------------------------------------------------------------

def _num(v: float, f: str = ".6f") -> str:
    return f"{v:{f}}".replace(".", "{,}").replace("-", "$-$")


def _sci(v: float) -> str:
    m, e = f"{v:.2e}".split("e")
    return f"${m.replace('.', '{,}')}\\times10^{{{int(e)}}}$"


def tableau_valeurs(sim: Simulation, points=(0.5, 1.0, 1.5, 2.0)) -> str:
    ms = list(sim.solutions)
    lignes = ["\\begin{tabular}{c" + "c" * (len(ms) + 1) + "}", "\\toprule",
              "$x$ & exacte & " + " & ".join(methodes.NOMS[m] for m in ms) + " \\\\", "\\midrule"]
    for p in points:
        i = int(np.argmin(np.abs(sim.x - p)))
        if abs(sim.x[i] - p) > 1e-9:
            raise ValueError(f"le point {p} n'est pas sur la grille")
        lignes.append(" & ".join([_num(p, ".1f"), _num(float(sim.exacte()[i]))]
                                 + [_num(sim.solutions[m].y[i]) for m in ms]) + " \\\\")
    lignes.append("\\midrule")
    lignes.append("$\\max_n\\abs{e_n}$ & -- & " + " & ".join(_sci(sim.erreur(m).max()) for m in ms) + " \\\\")
    lignes += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lignes)


def tableau_effet_du_pas(sims_par_methode: dict[str, list[Simulation]]) -> str:
    ms = list(sims_par_methode)
    pas = [s.h for s in sims_par_methode[ms[0]]]
    lignes = ["\\begin{tabular}{cc" + "c" * len(ms) + "}", "\\toprule",
              "$h$ & $N$ & " + " & ".join(methodes.NOMS[m] for m in ms) + " \\\\", "\\midrule"]
    for i, h in enumerate(pas):
        n = len(sims_par_methode[ms[0]][i].x) - 1
        lignes.append(" & ".join([_num(h, "g"), str(n)]
                                 + [_sci(sims_par_methode[m][i].erreur(m)[-1]) for m in ms]) + " \\\\")
    lignes += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lignes)


def tableau_sensibilite(lignes) -> str:
    out = ["\\begin{tabular}{ccccc}", "\\toprule",
           "$y_0$ & $v_0$ & $B=v_0+x_0y_0$ & $\\yex(6)$ & $\\max_n\\abs{e_n}$ (RK4) \\\\", "\\midrule"]
    for y0, v0, b, y6, e in lignes:
        out.append(" & ".join([_num(y0, "g"), _num(v0, "g"), _num(b, "g"), (_num(y6, ".5f") if abs(y6) >= 1e-3 else _sci(y6)), _sci(e)]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------
# Mode batch
# --------------------------------------------------------------------------

def generer(racine: Path = RACINE) -> list[Path]:
    """Régénère les figures et tableaux de simulation ; renvoie les fichiers écrits."""
    plt = _matplotlib()
    fig_dir, res_dir = racine / "figures", racine / "resultats"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    ecrits: list[Path] = []

    def enregistrer(fig, nom):
        chemin = fig_dir / nom
        fig.savefig(chemin, metadata={"CreationDate": None} if chemin.suffix == ".pdf" else None)
        plt.close(fig)
        ecrits.append(chemin)

    def ecrire(texte, nom):
        chemin = res_dir / nom
        chemin.write_text(texte, encoding="utf-8")
        ecrits.append(chemin)

    toutes = ["euler", "rk2", "heun", "rk4"]
    # 1. Comparaison des méthodes, pas grossier (h = 0.2) sur le problème de référence.
    sim = simuler(toutes, 0.2)
    enregistrer(figure_comparaison(sim, "Comparaison des méthodes, problème de référence"), "comparaison_h02.pdf")
    # 2. Même comparaison, h = 0.1, et tableau de valeurs.
    sim = simuler(toutes, 0.1)
    enregistrer(figure_comparaison(sim, "Comparaison des méthodes, problème de référence"), "comparaison_h01.pdf")
    ecrire(tableau_valeurs(sim), "tab_valeurs_h01.tex")
    # 3. Effet du pas pour Euler et RK4.
    pas = (0.5, 0.25, 0.1, 0.05)
    sims = {}
    for m in ("euler", "rk4"):
        fig, sims[m] = figure_effet_du_pas(m, pas)
        enregistrer(fig, f"effet_pas_{m}.pdf")
    sims["rk2"] = [simuler(["rk2"], h) for h in pas]
    sims = {m: sims[m] for m in ("euler", "rk2", "rk4")}
    ecrire(tableau_effet_du_pas(sims), "tab_effet_pas.tex")
    # 4. Expérience supplémentaire : conditions initiales variées sur [0, 6].
    fig, lignes = figure_sensibilite()
    enregistrer(fig, "sensibilite_ci.pdf")
    ecrire(tableau_sensibilite(lignes), "tab_sensibilite.tex")
    # 5. Aperçu de l'interface interactive (rendu hors écran).
    ui = Interface(interactif=False)
    ui.s_xf.set_val(4.0)
    ui.fig.savefig(fig_dir / "interface.png", dpi=110)
    plt.close(ui.fig)
    ecrits.append(fig_dir / "interface.png")
    return ecrits


# --------------------------------------------------------------------------
# Interface interactive
# --------------------------------------------------------------------------

class Interface:
    """Interface à curseurs : méthode, N (donc h), xf, y0, v0.

    Le nombre de pas N est choisi plutôt que h pour que la grille soit
    toujours admissible ; tout réglage invalide est signalé dans la figure.
    """

    def __init__(self, interactif: bool = True):
        plt = _matplotlib(interactif)
        from matplotlib.widgets import CheckButtons, Slider

        self.plt = plt
        self.fig = plt.figure(figsize=(10, 7))
        self.ax_sol = self.fig.add_axes((0.08, 0.50, 0.62, 0.42))
        self.ax_err = self.fig.add_axes((0.08, 0.28, 0.62, 0.17), sharex=self.ax_sol)
        self.message = self.fig.text(0.08, 0.955, "", fontsize=9)
        ax_cases = self.fig.add_axes((0.76, 0.55, 0.22, 0.25))
        self.cases = CheckButtons(ax_cases, [methodes.NOMS[m] for m in methodes.METHODES],
                                  [m in ("euler", "rk2", "rk4") for m in methodes.METHODES])
        def curseur(y, nom, vmin, vmax, v0, pas=None):
            return Slider(self.fig.add_axes((0.15, y, 0.55, 0.03)), nom, vmin, vmax, valinit=v0, valstep=pas)
        self.s_n = curseur(0.19, "N (pas)", 2, 200, 20, 1)
        self.s_xf = curseur(0.15, "$x_f$", 0.5, 40.0, 2.0, 0.5)
        self.s_y0 = curseur(0.11, "$y_0$", -3.0, 3.0, 1.0, 0.1)
        self.s_v0 = curseur(0.07, "$v_0$", -3.0, 3.0, 1.0, 0.1)
        for s in (self.s_n, self.s_xf, self.s_y0, self.s_v0):
            s.on_changed(lambda _: self.mettre_a_jour())
        self.cases.on_clicked(lambda _: self.mettre_a_jour())
        self.mettre_a_jour()

    def methodes_choisies(self) -> list[str]:
        return [m for m, actif in zip(methodes.METHODES, self.cases.get_status()) if actif]

    def mettre_a_jour(self, liste=None, n=None, xf=None, y0=None, v0=None) -> bool:
        """Relance la simulation ; renvoie False (et affiche l'erreur) si invalide."""
        liste = self.methodes_choisies() if liste is None else liste
        n = int(self.s_n.val) if n is None else n
        xf = float(self.s_xf.val) if xf is None else xf
        y0 = float(self.s_y0.val) if y0 is None else y0
        v0 = float(self.s_v0.val) if v0 is None else v0
        self.ax_sol.clear()
        self.ax_err.clear()
        try:
            if n < 1:
                raise ValueError("le nombre de pas doit être au moins 1")
            sim = simuler(liste, (xf - 0.0) / n, 0.0, xf, y0, v0)
        except ValueError as exc:
            self.message.set_text(f"Réglage invalide : {exc}")
            self.message.set_color("red")
            self.fig.canvas.draw_idle()
            return False
        with np.errstate(over="ignore", invalid="ignore"):
            tracer_comparaison(sim, self.ax_sol, self.ax_err, marqueurs=n <= 60)
        self.message.set_text(f"Simulation valide : N={n}, h={sim.h:.4g}, x dans [0, {xf:g}], "
                              f"y(0)={y0:g}, y'(0)={v0:g}")
        self.message.set_color("black")
        self.fig.canvas.draw_idle()
        return True

    def afficher(self) -> None:
        self.plt.show()


# --------------------------------------------------------------------------
# Ligne de commande
# --------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Simulations de y'' + x y' + y = 0.")
    sous = parser.add_subparsers(dest="mode", required=True)
    p_batch = sous.add_parser("batch", help="régénérer les figures et tableaux du rapport")
    p_batch.add_argument("--racine", type=Path, default=RACINE)
    p_cmp = sous.add_parser("comparer", help="une simulation paramétrée")
    p_cmp.add_argument("--methodes", nargs="+", default=["euler", "rk2", "rk4"], choices=list(methodes.METHODES))
    p_cmp.add_argument("--h", type=float, default=0.1)
    p_cmp.add_argument("--x0", type=float, default=modele.X0)
    p_cmp.add_argument("--xf", type=float, default=modele.INTERVALLE[1])
    p_cmp.add_argument("--y0", type=float, default=modele.Y0)
    p_cmp.add_argument("--v0", type=float, default=modele.V0)
    p_cmp.add_argument("--sortie", type=Path, help="fichier image (PDF/PNG) ; sinon affichage")
    sous.add_parser("interactif", help="interface graphique à curseurs")
    args = parser.parse_args(argv)

    if args.mode == "batch":
        for chemin in generer(args.racine):
            print(chemin.relative_to(args.racine) if chemin.is_relative_to(args.racine) else chemin)
        return 0
    if args.mode == "interactif":
        Interface().afficher()
        return 0
    try:
        sim = simuler(args.methodes, args.h, args.x0, args.xf, args.y0, args.v0)
    except ValueError as exc:
        parser.error(str(exc))
    for m in sim.solutions:
        print(f"{methodes.NOMS[m]:<20} erreur max = {sim.erreur(m).max():.3e}   y(xf) = {sim.solutions[m].y[-1]:.10f}")
    print(f"{'exacte':<20} y(xf) = {float(sim.exacte()[-1]):.10f}")
    if args.sortie:
        fig = figure_comparaison(sim)
        fig.savefig(args.sortie)
        print(f"figure enregistrée : {args.sortie}")
    else:
        plt = _matplotlib(interactif=True)
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6.2), sharex=True, height_ratios=(3, 2))
        tracer_comparaison(sim, a1, a2)
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
