# Build the MIPRO Robotics 2026 slides (Beamer / Metropolis).
#   make        -> slides.pdf        (talk)
#   make notes  -> slides_notes.pdf  (slide on the left, speaker notes on the right)
#   make clean  -> remove auxiliary files

all: slides.pdf

slides.pdf: slides.tex tables/*.tex figure_dataset.jpg figure_diagnostics.pdf stills/*.jpg
	pdflatex -interaction=nonstopmode slides.tex
	pdflatex -interaction=nonstopmode slides.tex

notes: slides_notes.pdf

slides_notes.pdf: slides.tex tables/*.tex figure_dataset.jpg figure_diagnostics.pdf stills/*.jpg
	pdflatex -interaction=nonstopmode -jobname=slides_notes "\def\SHOWNOTES{1}\input{slides.tex}"
	pdflatex -interaction=nonstopmode -jobname=slides_notes "\def\SHOWNOTES{1}\input{slides.tex}"

clean:
	rm -f slides.aux slides.log slides.nav slides.out slides.snm slides.toc slides.vrb \
	      slides_notes.aux slides_notes.log slides_notes.nav slides_notes.out slides_notes.snm slides_notes.toc slides_notes.vrb
