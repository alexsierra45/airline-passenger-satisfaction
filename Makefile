# Reproducible entry points. Run `make help` for a summary.
PY      := .venv/bin/python
JUPYTER := .venv/bin/jupyter
KERNEL  := airline-satisfaction
NBEXEC  := $(JUPYTER) nbconvert --to notebook --execute --inplace \
           --ExecutePreprocessor.kernel_name=$(KERNEL) --ExecutePreprocessor.timeout=-1

.PHONY: help env data dev report test

help:
	@echo "make env     - create .venv, install pinned deps, package and Jupyter kernel"
	@echo "make data    - run professor's notebook (only if the prepared CSVs do not exist) and freeze them"
	@echo "make dev     - execute notebooks/02_model_development.ipynb (cached runs are not retrained)"
	@echo "make report  - regenerate report tables/figures and docs/logbook.md from the registry"
	@echo "make test    - run the test suite"

env:
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .
	$(PY) -m ipykernel install --user --name $(KERNEL) --display-name "Python ($(KERNEL))"

data:
	@if [ -f data/processed/SatisfactionPreparedCleanAttributes.csv ]; then \
		echo "Prepared CSVs already frozen; not re-running notebook 01 (it shuffles without a seed)."; \
	else \
		cd notebooks && ../$(NBEXEC) 01_PreparingSatisfactionDataset.ipynb; \
	fi
	$(PY) -m satisfaction.data freeze

dev:
	cd notebooks && ../$(NBEXEC) 02_model_development.ipynb
	$(PY) -m satisfaction.reporting

report:
	$(PY) -m satisfaction.reporting

test:
	$(PY) -m pytest
