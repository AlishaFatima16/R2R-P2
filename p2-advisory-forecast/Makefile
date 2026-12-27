PY ?= python

.PHONY: install panel run all test clean

install:            ## install exact versions
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e . --no-deps

panel:              ## verify export checksums, build data/processed/panel_v1.parquet
	$(PY) -m forecast.cli panel

run:                ## CV search on training pool, single held-out evaluation, write reports/
	$(PY) -m forecast.cli run

all: panel run

test:
	$(PY) -m pytest

clean:              ## remove generated artefacts (reports/ is kept: it is the submitted evidence)
	rm -rf data/processed models .pytest_cache
