.PHONY: setup data baseline dataset train evaluate timeseries test

PYTHON ?= python
ENABLE_UNET ?= 0

setup:
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install

data:
	$(PYTHON) run_pipeline.py --stage data

baseline:
	$(PYTHON) run_pipeline.py --stage baseline

dataset:
	$(PYTHON) run_pipeline.py --stage dataset

train:
	$(PYTHON) run_pipeline.py --stage train $(if $(filter 1,$(ENABLE_UNET)),--enable-unet,)

evaluate:
	$(PYTHON) run_pipeline.py --stage evaluate

timeseries:
	$(PYTHON) run_pipeline.py --stage timeseries

test:
	pytest -v
	ruff check src tests
