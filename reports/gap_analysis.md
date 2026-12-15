# Gap Analysis — `new-text-summarizer`

Audit date: 2026-11-02 · Commit audited: `1b3dfaf` ("initial working modal") · Files read: all 29 tracked files.

**Evidence labels.** *[run]* = reproduced by executing code during the audit. *[read]* = established by reading the source. *[unverified]* = suspected but could not be confirmed in the audit environment (reason given).

## 1. What exists today

A single-purpose pipeline derived from the Krish Naik tutorial: download SAMSum CSVs → validate → tokenize → fine-tune `sshleifer/distilbart-cnn-12-6` for 1 epoch → ROUGE on the test split → serve one FastAPI route (`POST /predict`) with a single-page dark UI (`templates/index.html`). It summarizes **short chat dialogues only**. There are no tests, no CI, no Docker, no licence, no committed metrics.

## 2. Findings by priority

### Critical

| # | Finding | Evidence |
|---|---------|----------|
| C1 | **Training pipeline cannot run.** `ConfigurationManager.get_model_trainer_config()` raises `BoxKeyError: no attribute 'evaluation_strategy'` (params.yaml defines `eval_strategy`). The same function sets `eval_steps = params.evaluation_strategy` (copy/paste bug). `ModelTrainerConfig` also lacks fields the trainer reads (`model_name`, `output_dir`, `fp16`, `per_device_eval_batch_size`, `save_strategy`, `save_total_limit`, `load_best_model_at_end`, `resume_from_checkpoint`). The trainer still passes `evaluation_strategy=` and `tokenizer=`, which the README itself says were removed. The README's "Key Fixes" table describes fixes that exist only in the notebook, not in the package. | [run] + [read] |
| C2 | **Unauthenticated `GET /train`** runs `os.system("python main.py")` inside the web server: anyone who can reach the port can start an hours-long GPU job; it blocks the event loop; `os.system` never raises, so the response says "Training successful!" regardless of outcome. | [read] |
| C3 | **Model reloaded on every request.** `PredictionPipeline()` is constructed per call and `predict()` re-loads tokenizer and weights from disk each time. | [read] |
| C4 | **Silent truncation at 1024 tokens** in prediction, evaluation and transformation. Anything longer is dropped with no warning (violates the "no silent truncation" rule). The model is also fine-tuned on dialogue only, yet presented as a general summarizer. | [read] |
| C5 | **Private text leaks into logs.** Input is sent as a URL query parameter (`/predict?text=…`), so it lands in access logs, proxies and browser history; `predict()` additionally `print()`s the full input and output. | [read] |
| C6 | **Data validation is wrong.** The status file is rewritten inside the loop, so the verdict reflects only the *last* file listed. It lists a hard-coded `artifacts/data_ingestion/samsum_dataset` folder that does not match `config.yaml` (CSV names, `unzip_dir: artifacts/data_ingestion`). Class name is misspelled (`DataValiadtion`). | [read]; folder layout of the zip [unverified — sandbox proxy returned 403 for that URL] |
| C7 | **Unpinned, unchecked data source.** Training data is a zip from a third-party tutorial repo with no checksum or version. SAMSum's own licence terms (reported as non-commercial) must be checked before any redistribution or commercial use. | [read]; licence to be confirmed in dataset research |

### High

| # | Finding |
|---|---------|
| H1 | No tests, CI, Docker, linting, type-checking, `pyproject.toml`, `.env.example`, or LICENSE. |
| H2 | Evaluation is ROUGE-only. No BERTScore, factual consistency, coverage, redundancy, or human evaluation. No metrics file is committed, so README claims ("validation loss 0.310", "nearly identical ROUGE") are unverifiable. |
| H3 | Only dialogue summarization. No PDF/DOCX/TXT/URL ingestion, no multi-document, no long-document strategy, no length/style control, no extractive or LLM methods. |
| H4 | Notebook (260 KB, outputs stored) has empty cells, pins `transformers==4.47.0` while `requirements.txt` pins `5.0.0`, contains an optimizer-state workaround cell, and only checkpoints the model, not data/eval stages. Not runnable end-to-end from a fresh runtime. |
| H5 | README defects: placeholder clone URL ("git hub link"), empty screenshot, three different project names (`nlp-end-to-end-summarization`, `new-text-summarizer`, `SummarAI`), dependency list differs from `requirements.txt`. `setup.py` points to a non-existent repo name. |
| H6 | Dependency drift: pinned `fastapi==0.111.0` / `uvicorn==0.29.0` (latest on PyPI today: 0.162.0 / 0.54.0). All pinned versions do exist [run], but no lockfile/constraints and `ensure` is used only for annotations. |
| H7 | No request validation or limits on `/predict`; `raise e` returns raw exceptions; binds `0.0.0.0` by default. |

### Medium

- Config paths are cwd-relative (`Path("config/config.yaml")`); package breaks if launched from another directory.
- `logging` is configured with side effects at import time and writes `logs/` into the cwd.
- Dataclass types are wrong (`tokenizer_name: Path`, `save_steps: float`); `main.py` repeats the same try/except block five times; no CLI.
- Tokenization passes `max_length=1024` with `padding="max_length"` and `text_target`, so labels are also padded to 1024 rather than 128 (`max_target_length` is not a tokenizer-call argument). Wasteful and misleading.
- Evaluation pads every batch to 1024 tokens; no seeds; `use_stemmer` not set; no run metadata saved.
- UI loads Google Fonts from a CDN (external call, no offline use); no accessibility attributes; no error taxonomy.
- `.gitignore` ignores all of `artifacts/`, which conflicts with committing small reports.

### Optional

- Model card for the fine-tuned checkpoint; screenshots; dark/light theme; Urdu/Arabic (RTL) rendering support in the UI.

## 3. Retain / improve / replace / remove

| Decision | Items |
|----------|-------|
| **Retain** | The config → entity → component → pipeline-stage layout (clean separation); the DistilBART/SAMSum fine-tune recipe as *one* model among many; `text_target` tokenization fix; ROUGE through `evaluate`; the Colab-Drive checkpoint idea; the dark visual identity of `index.html`. |
| **Improve** | Training stages (fix C1, C6), evaluation (keep ROUGE, add the rest), packaging (`pyproject.toml`), README. |
| **Replace** | `app.py`, `PredictionPipeline`, data-validation component, `ConfigurationManager`, notebook, dependency pins. |
| **Remove** | `GET /train`, all `print()` of user text, tutorial zip as default data source. |

## 4. Important items not in the original brief (added to scope)

1. **Licences**: LICENSE for the project; per-model and per-dataset licence table (SAMSum and several models have non-commercial or custom terms).
2. **`SECURITY.md`**, secret scanning (pre-commit hook), `pip-audit` in CI.
3. **Upload hardening beyond type checks**: magic-byte verification, zip/PDF decompression-bomb limits, page-count and extracted-text limits, filename sanitising.
4. **Persistent job store** (SQLite) instead of in-memory dicts, so jobs survive restarts; idempotent job IDs.
5. **Explicit consent flag** per request before any text leaves the machine for an external LLM provider (default: local models only).
6. **"AI-generated" disclosure and hallucination warning** in UI and exports.
7. **Reproducibility**: global seeds, config hashing, cache keys that include model version and prompt version.
8. **Model cards and data cards** for anything we publish.
9. **CPU-only default profile** (small models) so the app works without a GPU; heavy models opt-in.
10. **Pre-commit** (ruff, mypy, secret scan), coverage threshold, `Makefile`, `CHANGELOG`, `CONTRIBUTING`.
11. **Non-root Docker user, healthchecks, `.dockerignore`**, API versioning (`/v1`), CORS and security headers.
12. **Data-retention policy**: automatic expiry and one-call deletion of uploaded documents and derived artifacts.

## 5. Constraints of this audit environment

- No GPU, 2 CPUs, 7 GB RAM; `huggingface.co` and the tutorial dataset URL are not reachable from the sandbox.
- Consequence: transformer and LLM benchmarks and HF dataset downloads **cannot be executed here**. They are implemented, unit-tested with mocks or tiny locally-built models, and wired into the Colab notebook, where they will run. No benchmark number will be reported unless it was actually produced by a run.
