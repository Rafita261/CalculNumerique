.PHONY: all watch clean open

all:
	latexmk -pdf main.tex

watch:
	latexmk -pdf -pvc main.tex

clean:
	latexmk -c

open:
	xdg-open main.pdf