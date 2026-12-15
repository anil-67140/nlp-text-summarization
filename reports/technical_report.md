# Technical report

## 1. Scope
A modular summarisation platform: ingestion, four method families, long-document strategies, retrieval QA, evaluation,
benchmarking, service and UI. This report describes methodology. **It contains no benchmark scores**, because none have
been measured; generated results live in `reports/<dataset>/` after a notebook run.

## 2. Design principles
- One `Summarizer` interface and a registry (25 names) so every method is compared through the same code path.
- Extractive output is verbatim and carries exact `SourceRef` offsets and pages (None when unknown, never guessed).
- Failures are data: extraction reports, benchmark failure rows, `available=False` metrics. Nothing is silently dropped,
  truncated or replaced by a made-up value.
- Heavy dependencies are lazy and optional; the core suite runs without them.

## 3. Methods
Extractive: ten native numpy/scipy rankers with optional MMR redundancy reduction. Abstractive: transformer registry with
chunk-aware generation. LLM: provider-agnostic client, consent gate, token budget, retries, structured output with repair.
Hybrid: extract-then-abstract, topic-based and variants. Long documents: stuff, map-reduce, refine, hierarchical, each with
convergence guards and assertions that all chunks are processed.

## 4. Evaluation methodology
Metrics are tagged by kind: reference (ROUGE, BLEU, METEOR, BERTScore), reference-free, proxy (coverage, redundancy,
readability), model-based (NLI factual consistency) and LLM-judge (never ground truth). Factual consistency is reported only
when an NLI model is supplied. Benchmarks use identical items, options and seed for all methods, with per-pair checkpoints
so interrupted runs resume. Report tables should be read with sample sizes and failure counts alongside.

## 5. Reproducibility
Config copy and manifest are saved with each run; artifacts are SHA-256 verified; forced reruns archive (copy) previous
artifacts before atomic replacement. DVC stages and optional MLflow tracking are provided.

## 6. Security
SSRF protection (public IPs only, redirect re-validation, size/content-type limits, robots.txt), nonce-delimited untrusted
content with instruction-pattern warnings, upload validation, constant-time API-key checks, per-key job isolation, rate limits.
Defences are layered mitigations, not guarantees.

## 7. Verification performed
273 offline tests (unit, integration, API, UI over HTTP, crash/resume), ruff clean, clean-virtualenv replay of the Docker steps,
headless notebook execution on a local JSONL. Bugs found by tests and fixed during development include a data-losing
checkpoint archive and a cross-tenant job leak from API-key prefix identity.

## 8. Not verified
Docker build; real transformer/LLM outputs; GPU performance; real OCR; benchmark scores; unverified dataset licences.
