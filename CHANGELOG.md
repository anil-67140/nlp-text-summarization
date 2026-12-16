# Changelog

## 0.1.1
- New Gradio dashboard (`dialogue-summarizer ui`): summarise, batch CSV, measured-results tab. Needs `pip install -e ".[demo]"`.
- `Summarizer.summarize` accepts per-call `num_beams` / `max_new_tokens`.
- Results updated to the full training run (ROUGE-L 40.4 vs 37.7 zero-shot).
- Fixed the pydantic `model_` protected-namespace warning at start-up.
- Fixed the repeated "tied weights" warning when loading fine-tuned T5 bundles with a separate `lm_head`.
- `GET /` now redirects to the interactive API docs; model load time is logged as tokenizer + weights.

## 0.1.0
- Rebuilt the project around a single fine-tuned FLAN-T5-small model trained in a reproducible Colab notebook.
- `dialogue_summarizer` package: typed settings, model wrapper, ROUGE evaluation with bootstrap CIs.
- FastAPI service (`/health`, `/ready`, `/v1/summarize`, `/v1/summarize/batch`), CLI, Dockerfile, CI.
- 30 tests (95% coverage), ruff, strict mypy.
