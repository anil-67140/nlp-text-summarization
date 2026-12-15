# Text Summarizer – document intelligence platform

A modular, tested Python platform for summarising text, PDF, DOCX, web pages and multi-document collections.
It offers extractive, abstractive (transformer), LLM and hybrid methods, long-document strategies, retrieval QA with
citations, a reproducible and resumable benchmark, a Gradio UI, a FastAPI service, Docker and CI.

> **Status, stated plainly.** Everything below is implemented and covered by an automated suite
> (**273 tests passing, 85 % line coverage, ruff clean**) that runs **offline, without PyTorch or any API key**.
> Not yet verified in the development sandbox: real transformer/LLM output, the Docker image build, and **any
> benchmark scores**. No scores are published here because none were measured. See [Results](#results) and
> [Limitations](#limitations).

## Features

| Area | What is included |
|---|---|
| Ingestion | TXT, PDF (PyMuPDF/pdfplumber, optional OCR), DOCX (incl. tables), HTML and URLs; header/footer removal, near-duplicate detection, a per-file extraction report (failures are never silent) |
| Extractive (10) | frequency, tfidf, textrank, lexrank, lsa, luhn, sumbasic, position, centroid, embedding. Verbatim output with exact source offsets and page numbers |
| Abstractive | BART, DistilBART, PEGASUS, T5, FLAN-T5, LongT5, LED, mT5 via a registry (needs `[ml]`) |
| LLM | OpenAI-compatible, Groq, Ollama; explicit consent gate, retries, rate limiting, token budgets, structured output, no hardcoded keys |
| Hybrid (5) | extract→abstract, topic-based, and others |
| Long documents | stuff, map-reduce, refine, hierarchical, automatic selection; checks that every chunk is summarised and that context limits are never exceeded silently |
| Options | length, style, bullets/paragraph, audience, language, key takeaways, action items, entities/dates, section-by-section |
| NLP | keywords, entities, sentiment, language, readability, topics, classification, similarity, questions, insights |
| QA | retrieval over uploaded documents with cited passages |
| Evaluation | ROUGE, BLEU, METEOR, BERTScore, factual consistency (NLI), coverage, redundancy, readability, human rating; LLM-judge is labelled and never treated as ground truth. Unavailable metrics are reported as unavailable, never invented |
| Benchmarking | same items, options and seed for every method; per-pair checkpoints; failure rows; tables and charts; MLflow (optional) and DVC |
| Security | SSRF-safe URL fetcher (public IPs only, redirects re-checked, size caps, robots.txt), prompt-injection guard, upload validation (magic bytes, zip-bomb guard), API-key auth with per-key job isolation, rate limiting |
| Delivery | Gradio UI, FastAPI, CLI, resumable Colab notebook, Dockerfile, GitHub Actions |

## Architecture

```
src/textSummarizer/
  core/            types, errors, settings (SUMMARIZER_* env vars)
  ingestion/       extractors (txt, pdf, docx, html), quality checks, dedupe
  preprocessing/   cleaning, sentence splitting
  chunking/        token-aware strategies
  summarization/   extractive/ abstractive/ llm/ hybrid/ long_document/   (registry: 25 names)
  nlp/ qa/ explainability/
  evaluation/      metrics, LLM judge, human evaluation
  benchmarking/    datasets, checkpoint store, runner, report, pipeline, models
  security/        prompt injection, URL guard, file validation
  tracking/        MLflow wrapper with no-op fallback
  service.py cli.py
api/               FastAPI app (factory), auth, job store
app/               Gradio UI
notebooks/         summarization_benchmark_colab.ipynb
configs/           benchmark.yaml, licenses.yaml, llm_prices.yaml
tests/             one folder per module
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api,ui,eval,dev]"       # core + service + UI + metrics
pip install -e ".[ml]"                    # transformers / sentence-transformers (install a PyTorch build for your hardware first)
```

Extras: `ml`, `eval`, `api`, `ui`, `tracking`, `ocr` (also needs the Tesseract binary), `training`, `dev`.

## Usage

```bash
summarizer --help                          # CLI
python -m app.main                         # Gradio UI
uvicorn api.main:create_app --factory      # API
make test                                  # 273 tests, offline
```

API routes: `GET /health`, `GET /v1/models`, `POST /v1/summarize/{text,url,upload}`, `POST /v1/jobs/summarize/multi`,
`GET|DELETE /v1/jobs/{id}`, `POST /v1/evaluate`. Set `SUMMARIZER_API_KEYS` to require an `X-API-Key` header; set it
before exposing the service to anyone.

### External LLMs and privacy
LLM methods are off by default. Text is sent to a third-party provider only after explicit consent
(`SUMMARIZER_*` settings / UI checkbox). Keys come from environment variables only; copy `.env.example`.
Local Ollama keeps text on your machine.

## Benchmark and Google Colab

Open `notebooks/summarization_benchmark_colab.ipynb` in Colab, pick a T4 GPU, *Run all*. Every stage is checkpointed to
Google Drive with SHA-256 verification; after a disconnect run all again and only unfinished work is recomputed.
Locally: `make bench`. The notebook was executed headless end-to-end in the dev sandbox on a small local JSONL with
CPU-only methods (including a verified resume path); GPU and transformer paths have not been run there.

## Results

**Pending.** No benchmark scores are included because none were measured in the development environment. Run the
notebook; it writes `results.md`, charts and `experiment_manifest.json` per dataset. Expect that no single method wins
everywhere, and treat automatic metrics as a proxy for, not a replacement of, human judgement.

## Dataset licences (see `configs/licenses.yaml`)

| Dataset | Licence | Note |
|---|---|---|
| CNN/DailyMail | apache-2.0 | underlying articles are third-party text |
| SAMSum | CC BY-NC-ND 4.0 | **non-commercial, no derivatives**: research only, do not redistribute processed copies |
| Multi-News | custom, non-commercial research | |
| BillSum | cc0-1.0 (as recorded) | |
| XSum, XL-Sum | not declared / non-commercial | treat as research only |

Entries marked unverified in the file have not been confirmed; check upstream terms before commercial use. Model
licences also vary: check each model card.

## Security

See [SECURITY.md](SECURITY.md). Layered defences reduce, but cannot eliminate, prompt-injection risk; model output is
treated as text only.

## Limitations

- Docker image not built here (no daemon in the sandbox); CI builds it.
- Transformer and LLM methods were tested with fakes and stubs, not real weights or providers.
- OCR needs Tesseract and was not exercised on real scans.
- BERTScore, NLI and embedding metrics need `[ml]` and downloads; otherwise they are marked unavailable.
- Sentence splitting and readability are heuristics tuned for English.
- Fine-tuning on SAMSum is the original recipe (`scripts/train.py`); its quality has not been re-measured.

## Future work
Human-evaluation campaigns, multilingual benchmarks (mT5/XL-Sum), query-focused summarisation, GPU serving.

## Licence
MIT (code). Datasets and models keep their own licences.
