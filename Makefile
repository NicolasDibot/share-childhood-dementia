PYTHON ?= python3

.PHONY: install install-r validate lint test dry-run smoke analysis

install:
	$(PYTHON) -m pip install -r requirements.txt

install-r:
	Rscript -e "install.packages('renv', repos='https://cloud.r-project.org'); renv::restore()"

validate:
	$(PYTHON) scripts/validate_inputs.py

lint:
	$(PYTHON) -m ruff check pipeline scripts tests
	$(PYTHON) -m ruff format --check pipeline scripts tests

test:
	$(PYTHON) -m compileall -q pipeline scripts tests
	$(PYTHON) -m pytest

dry-run:
	$(PYTHON) scripts/run_pipeline.py --dry-run

smoke:
	$(PYTHON) scripts/generate_synthetic_inputs.py
	$(PYTHON) scripts/run_pipeline.py --from-stage classifier --to-stage person-period --skip-validation
	$(PYTHON) -m pytest

analysis:
	$(PYTHON) scripts/run_pipeline.py
