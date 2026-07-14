# Simple Makefile for common developer tasks
.PHONY: install lint test precommit-install format

install:
	python -m pip install --upgrade pip setuptools wheel
	if [ -f requirements.txt ]; then \
		pip install -r requirements.txt; \
	else \
		pip install -r requirements.txt || true; \
	fi

lint:
	flake8 .

format:
	black .

test:
	pytest -q

precommit-install:
	pip install pre-commit
	pre-commit install
