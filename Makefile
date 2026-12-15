.PHONY: install test lint api ui bench docker
install: ; pip install -r requirements-dev.txt -e .
test: ; pytest -o addopts="" -q
lint: ; ruff check src api app tests scripts
api: ; uvicorn api.main:create_app --factory --reload
ui: ; python -m app.main
bench: ; python scripts/run_benchmark.py --config configs/benchmark.yaml
docker: ; docker build -t text-summarizer .
