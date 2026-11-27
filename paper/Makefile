# Build the poster and the report. Numbers come from the committed summaries.  [Aniket]
TEX ?= $(HOME)/Library/TinyTeX/bin/universal-darwin
PY ?= ../.venv/bin/python
export PATH := $(TEX):$(PATH)

all: poster report
numbers.tex: make_numbers.py $(wildcard ../results/metrics/gradient_panel_*/summary.json) $(wildcard ../results/metrics/panel_sampler_comparison_*.json)
	$(PY) make_numbers.py
poster: numbers.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error poster.tex
report: numbers.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
clean:
	latexmk -c poster.tex report.tex
.PHONY: all poster report clean
