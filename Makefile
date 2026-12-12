# Parcours reproductible : tests -> résultats/figures -> rapport PDF.
# Usage : make tout   (ou make tests / make resultats / make rapport)

PYTHON  ?= python3
SCILAB  ?= scilab-cli
export PYTHONPATH := sources
export MPLBACKEND := Agg

.PHONY: tout tests resultats scilab rapport watch clean nettoyer-tout open all

tout: tests resultats rapport

# Compatibilité avec l'ancienne cible
all: tout

tests:
	$(PYTHON) -m pytest

resultats:
	$(PYTHON) -m edo.convergence
	$(PYTHON) -m edo.simulation batch
	$(PYTHON) sources/verifications/verif_symbolique.py > resultats/verif_symbolique.txt

# Facultatif : nécessite Scilab (la sortie est versionnée dans resultats/)
scilab:
	$(SCILAB) -nb -nwni -f sources/scilab/edo.sce < /dev/null > resultats/scilab_sortie.txt

rapport:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

watch:
	latexmk -pdf -pvc main.tex

clean:
	latexmk -c

nettoyer-tout:
	latexmk -C

open:
	xdg-open main.pdf
