# Parcours reproductible : résultats/figures -> tests -> rapport PDF.
# Usage : make tout   (ou make resultats / make tests / make rapport)

PYTHON  ?= python3
SCILAB  ?= scilab-cli
export PYTHONPATH := sources
export MPLBACKEND := Agg

.PHONY: tout all tests resultats scilab rapport watch clean nettoyer-tout open

# Étapes enchaînées dans l'ordre, même avec make -j : on régénère d'abord
# les résultats, puis on les vérifie, puis on compile le rapport.
tout:
	$(MAKE) resultats
	$(MAKE) tests
	$(MAKE) rapport

# Compatibilité avec l'ancienne cible
all: tout

tests:
	$(PYTHON) -m pytest

# Les sorties texte sont écrites dans un fichier temporaire puis renommées :
# un échec ne laisse jamais un fichier versionné vide ou tronqué.
resultats:
	$(PYTHON) -m edo.convergence
	$(PYTHON) -m edo.simulation batch
	$(PYTHON) sources/verifications/verif_symbolique.py > resultats/verif_symbolique.txt.tmp
	mv resultats/verif_symbolique.txt.tmp resultats/verif_symbolique.txt

# Facultatif : nécessite Scilab (la sortie est versionnée dans resultats/)
scilab:
	$(SCILAB) -nb -nwni -f sources/scilab/edo.sce < /dev/null > resultats/scilab_sortie.txt.tmp
	mv resultats/scilab_sortie.txt.tmp resultats/scilab_sortie.txt

rapport:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

watch:
	latexmk -pdf -pvc main.tex

clean:
	latexmk -c
	rm -f resultats/*.tmp

nettoyer-tout: clean
	latexmk -C

open:
	xdg-open main.pdf
