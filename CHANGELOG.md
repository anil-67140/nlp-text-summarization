# Changelog

## 0.1.0
- Rebuilt the project around a single fine-tuned FLAN-T5-small model trained in a reproducible Colab notebook.
- `dialogue_summarizer` package: typed settings, model wrapper, ROUGE evaluation with bootstrap CIs.
- FastAPI service (`/health`, `/ready`, `/v1/summarize`, `/v1/summarize/batch`), CLI, Dockerfile, CI.
- 30 tests (95% coverage), ruff, strict mypy.
