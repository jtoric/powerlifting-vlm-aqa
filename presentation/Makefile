# Build the MIPRO Robotics 2026 slides (Beamer / Metropolis).
#   make        -> slides.pdf
#   make clean  -> remove auxiliary files
# Speaker notes: uncomment \setbeameroption in slides.tex, rebuild.

all: slides.pdf

slides.pdf: slides.tex tables/*.tex figure_dataset.jpg figure_diagnostics.pdf
	pdflatex -interaction=nonstopmode slides.tex
	pdflatex -interaction=nonstopmode slides.tex

clean:
	rm -f slides.aux slides.log slides.nav slides.out slides.snm slides.toc slides.vrb
