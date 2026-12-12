# Résolution d'une équation différentielle du second ordre

Rapport de projet Calcul Numérique — Licence 3 Informatique, ENI Fianarantsoa (2025–2026).

Étude du problème de Cauchy

```
y'' + x y' + y = 0,   y(0) = 1,   y'(0) = 1,   x ∈ [0, 2]
```

- solution exacte : `y(x) = exp(-x²/2) + √2 D(x/√2)` (D : fonction de Dawson) ;
- méthodes numériques : Euler explicite, RK2 (point milieu), RK2 (Heun), RK4 ;
- mesures d'erreur, d'ordre de convergence et de stabilité ;
- simulations (mode batch, ligne de commande, interface interactive) ;
- rapport LaTeX (`main.tex`).

## Prérequis

| Outil | Version testée | Usage |
|---|---|---|
| Python | 3.13 (≥ 3.12) | calculs, tests, figures |
| NumPy, SciPy, SymPy, Matplotlib, pytest | versions exactes dans `requirements.txt` | |
| TeX Live (pdflatex, bibtex, latexmk) | 2024 | rapport |
| Scilab | 2024.1 | facultatif : vérification croisée |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduire tout le projet

Depuis la racine du dépôt, environnement Python activé :

```bash
make tout        # = make resultats, puis make tests, puis make rapport
```

| Commande | Effet |
|---|---|
| `make tests` | lance les tests automatisés (`pytest`, dossier `tests/`) |
| `make resultats` | régénère `figures/*.pdf`, `figures/interface.png` et `resultats/*` |
| `make rapport` | compile `main.tex` en `main.pdf` (latexmk gère bibtex et les passes) |
| `make scilab` | réexécute le script Scilab (facultatif) |
| `make clean` | supprime les fichiers auxiliaires LaTeX |

Commandes équivalentes sans `make` :

```bash
PYTHONPATH=sources python -m pytest
PYTHONPATH=sources python -m edo.convergence
PYTHONPATH=sources python -m edo.simulation batch
python sources/verifications/verif_symbolique.py > resultats/verif_symbolique.txt
latexmk -pdf main.tex
```

## Simulations

```bash
# Une simulation paramétrée
PYTHONPATH=sources python -m edo.simulation comparer \
    --methodes euler rk2 rk4 --h 0.1 --x0 0 --xf 2 --y0 1 --v0 1 --sortie comparaison.pdf

# Interface interactive (curseurs : nombre de pas, x_f, y0, v0 ; choix des méthodes)
PYTHONPATH=sources python -m edo.simulation interactif
```

Un réglage invalide (pas négatif, pas ne divisant pas l'intervalle, méthode
inconnue…) est refusé avec un message explicite.

## Organisation du dépôt

```
main.tex, preambule.tex, bibliographie.bib   rapport LaTeX
chapitres/                                   chapitres du rapport
sources/edo/                                 paquet Python
    modele.py        problème de Cauchy, second membre F
    reference.py     solution exacte symbolique (SymPy)
    analytique.py    solution exacte numérique (Dawson)
    methodes.py      Euler, RK2, Heun, RK4
    convergence.py   erreurs, ordres, stabilité  (python -m edo.convergence)
    simulation.py    figures, tableaux, interface (python -m edo.simulation)
sources/scilab/edo.sce                       version Scilab des méthodes
sources/verifications/verif_symbolique.py    vérification SymPy citée dans le rapport
tests/                                       tests pytest
figures/, resultats/                         sorties générées (versionnées)
```

Les figures et tableaux sont versionnés pour que le rapport compile sans
Python, mais ils sont tous régénérables par `make resultats`. Aucun chemin
absolu n'est utilisé : toutes les commandes se lancent depuis la racine.
