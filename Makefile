.PHONY: install lint format typecheck test check serve docker
install:
	pip install -e ".[api,eval,demo,dev]"
lint:
	ruff check . && ruff format --check .
format:
	ruff check . --fix && ruff format .
typecheck:
	mypy
test:
	pytest
check: lint typecheck test
serve:
	dialogue-summarizer serve
docker:
	docker build -t dialogue-summarizer .
ui:
	dialogue-summarizer ui
