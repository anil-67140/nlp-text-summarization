# Dialogue Summarizer

Turn a chat conversation into a short summary. A **FLAN-T5-small** model is fine-tuned on
[SAMSum](https://arxiv.org/abs/1911.12237) in a reproducible Colab notebook, then served on **CPU** through a typed
Python package, a CLI and a REST API.

[![CI](https://github.com/anil-67140/nlp-text-summarization/actions/workflows/ci.yml/badge.svg)](https://github.com/anil-67140/nlp-text-summarization/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

```text
Anna: Are we still on for lunch tomorrow?          ┐
Ben:  Yes! 12:30 at the usual place?               │  →  "Anna and Ben will have lunch
Anna: Perfect. I'll book a table.                  │      tomorrow at 12:30. Anna will
Ben:  Great, see you then.                         ┘      book a table."   (illustrative)
```

## Why this project is built the way it is

The goal was a model that **a laptop with 8 GB RAM can run**, trained without owning a GPU.

| Stage | Where | Why |
|---|---|---|
| Fine-tune + evaluate | Free Colab T4 ([notebook](notebooks/01_dialogue_summarization_flan_t5_colab.ipynb)) | No local GPU needed; 20 minutes for the full run |
| Serve, evaluate, test | Laptop CPU (this package) | The model is 77M parameters / 310 MB |

## Results

Full run: all 14,637 training dialogues, up to 4 epochs, 19.6 min on a free T4. Scored once on the **full SAMSum test set
(819 dialogues)**; ROUGE F1 x100 with 95% bootstrap confidence intervals. Details: [docs/results.md](docs/results.md).

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Lead-3 baseline | 31.3 | 8.7 | 24.2 |
| Zero-shot FLAN-T5-small | 46.2 | 21.1 | 37.7 [36.5, 38.8] |
| **Fine-tuned FLAN-T5-small** | **49.1** | **24.1** | **40.4** [39.2, 41.6] |

- Fine-tuning adds **+2.7 ROUGE-L** over the un-tuned model and the confidence intervals do not overlap.
- Quality falls with dialogue length (ROUGE-L 49.5 for the shortest quarter, 32.3 for the longest).
- Known failure modes (wrong focus, reversed meaning, echoing crude chat wording) are documented with examples in
  [docs/results.md](docs/results.md). ROUGE does not measure factual correctness.
- Single seed, one dataset. Inference on a laptop CPU, 1 thread: median 1.1 s per summary (T4 GPU: 0.4 s).

## Quick start

```bash
git clone https://github.com/anil-67140/nlp-text-summarization && cd nlp-text-summarization
python -m venv .venv && source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[api,eval,demo]"                             # add ,dev for tests and linters
```

Put your trained model in `models/flan-t5-small-samsum/` (see [models/README.md](models/README.md)), then:

```bash
echo "Anna: lunch tomorrow?
Ben: yes, 12:30" | dialogue-summarizer summarize

dialogue-summarizer ui                                        # dashboard: http://127.0.0.1:7860
dialogue-summarizer serve                                     # REST API: http://127.0.0.1:8000/docs
curl -s localhost:8000/v1/summarize -H 'content-type: application/json' \
     -d '{"dialogue": "Anna: lunch tomorrow?\nBen: yes, 12:30"}'

dialogue-summarizer evaluate predictions_test.csv --model models/flan-t5-small-samsum
```

Python:

```python
from dialogue_summarizer import Settings, Summarizer

s = Summarizer.from_settings(Settings(model_path="models/flan-t5-small-samsum"))
print(s.summarize_one("Anna: lunch tomorrow?\nBen: yes, 12:30").summary)
```

### Dashboard

`dialogue-summarizer ui` opens a Gradio app with three tabs:

| Tab | What it does |
|---|---|
| **Summarise** | Paste a chat or pick an example; shows the model summary next to the rule-based Lead-3 baseline, token count, latency, and a warning if the input was truncated. Beam and length settings are adjustable. |
| **Batch (CSV)** | Upload a CSV with a `dialogue` column, get summaries back in a table and as a downloadable CSV (100 rows per run by default, `--max-rows` to change). |
| **Results** | The measured evaluation: KPI cards, ROUGE for Lead-3 vs zero-shot vs fine-tuned, quality by dialogue length, latency and known limitations. |

Gradio usage analytics are switched off by default. The Results tab works even if no model is loaded. Options:
`--host`, `--port`, `--model`, `--max-rows`, `--open`.

### API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Process is alive (reports whether the model is loaded) |
| `GET /ready` | 200 only when the model is loaded, otherwise 503 with the reason |
| `POST /v1/summarize` | One dialogue |
| `POST /v1/summarize/batch` | Up to `DS_MAX_BATCH_ITEMS` dialogues |

Errors: `401` bad API key, `413` input too long, `422` invalid body, `503` model not loaded.
Every response carries an `X-Request-ID`. Set `DS_API_KEY` to require an `X-API-Key` header on `/v1` endpoints.

### Configuration

Environment variables with prefix `DS_` (see [`config.py`](src/dialogue_summarizer/config.py)): `DS_MODEL_PATH`,
`DS_DEVICE` (`auto`/`cpu`/`cuda`), `DS_NUM_BEAMS`, `DS_MAX_NEW_TOKENS`, `DS_MAX_INPUT_CHARS`, `DS_API_KEY`, ...

### Docker

```bash
docker compose up --build        # mounts ./models/flan-t5-small-samsum read-only
```

## Engineering practices

- **Reproducible training:** fixed seeds, config + library versions + data fingerprint saved with every run, resumable.
- **Honest evaluation:** two baselines, bootstrap confidence intervals, error analysis by input length, test set used once.
- **Data hygiene:** schema checks, de-duplication and a train/test leakage check (93 leaked rows found and removed).
- **Right-sized model:** fp32 (T5 breaks in fp16), CPU-servable, model mounted into the container instead of baked in.
- **Quality gates:** 30 tests (95% coverage, enforced at 85%), `ruff` lint and format, `mypy --strict`, CI matrix on Python 3.10 and 3.12.
- **Production basics:** typed settings, health vs readiness probes, request IDs, input limits, constant-time API-key check, non-root container.
- **Documentation:** [architecture and decisions](docs/architecture.md), [model card](docs/model_card.md), [results](docs/results.md).

```bash
make install && make check       # lint + types + tests
```

Tests use a tiny randomly initialised T5 built on the fly, so they need no downloads and run in a few seconds.

## Repository layout

```text
src/dialogue_summarizer/   config, text, model, evaluation, api, ui (Gradio), cli
tests/                     unit + API tests (offline)
notebooks/                 01_dialogue_summarization_flan_t5_colab.ipynb (executed, full run)
docs/                      architecture, model card, results
models/                    put the trained bundle here (not committed)
```

## Limitations

ROUGE is not factual accuracy: summaries can hallucinate names or details. Quality drops on long multi-speaker chats.
English only. Not validated for production use. **SAMSum is CC BY-NC-ND 4.0 (non-commercial)**, so this project is for
research and learning. See the [model card](docs/model_card.md).

## Roadmap

Multi-seed results, BERTScore/NLI factuality metrics, LoRA on a larger FLAN-T5, int8 CPU
quantisation, Hugging Face Hub release of the weights, a small demo UI.

## License

MIT for the code (see [LICENSE](LICENSE)). The dataset and base model have their own licences.
