.PHONY: install test lint format type check clean

install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev]"

test:
	pytest --cov=foleydiff --cov-report=term-missing

lint:
	ruff check .

format:
	ruff format .

type:
	mypy

check: lint type test

clean:
	rm -rf build dist *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage coverage.xml
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
