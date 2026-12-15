TARGET = main

all: $(TARGET).pdf

$(TARGET).pdf: $(TARGET).tex references.bib AeroBest_paper.cls
	pdflatex $(TARGET).tex
	bibtex $(TARGET)
	pdflatex $(TARGET).tex
	pdflatex $(TARGET).tex

clean:
	rm -f $(TARGET).aux $(TARGET).bbl $(TARGET).blg $(TARGET).log $(TARGET).out $(TARGET).toc
