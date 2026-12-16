# Architecture and decisions

```
 Colab (GPU)                                   Laptop / server (CPU)
┌──────────────────────────┐   bundle.zip   ┌──────────────────────────────────────────┐
│ notebook 01              │ ─────────────▶ │ models/flan-t5-small-samsum/             │
│  clean → EDA → baselines │                │        │                                 │
│  → fine-tune → evaluate  │                │        ▼                                 │
│  → save + reload check   │                │ Summarizer (model.py)                    │
└──────────────────────────┘                │   ├─ CLI    (cli.py)                     │
                                            │   ├─ REST   (api.py, FastAPI)
                                            │   └─ UI     (ui.py, Gradio dashboard)            │
                                            │ evaluation.py: ROUGE + bootstrap CI      │
                                            └──────────────────────────────────────────┘
```

Training happens once, on a free GPU. The repository only needs to **load** the resulting bundle, so a laptop with
8 GB RAM can serve and evaluate it (the model is 310 MB).

## Decisions

| Decision | Why | Trade-off |
|---|---|---|
| FLAN-T5-small | Small enough to fine-tune free on Colab and serve on CPU; encoder-decoder suits summarization | Lower ceiling than larger models |
| Train in notebook, serve from package | Laptop cannot train; separation keeps the package light | Training code is not unit-tested |
| fp32, no fp16 | T5 overflows in fp16 (NaN loss) | Slower than mixed precision |
| Model mounted, not baked into the image | Small image, swap models without rebuilding, no licence-sensitive weights in a registry | Needs a volume |
| `/health` vs `/ready` split | Orchestrators restart dead processes but only route to ready ones; the API starts even if the model is missing and says why | Slightly more code |
| Settings via `DS_*` env vars (pydantic-settings) | 12-factor, validated at start-up | |
| Input limits (chars, batch items) | Protects a CPU server from huge requests | Returns 413 |
| Evaluation with bootstrap CIs | Prevents claiming wins inside the noise | |
| Heavy deps optional (`api`, `eval`) | Install only what you use | |

## Not done (deliberately)
Authentication beyond a static API key, rate limiting, GPU serving, model quantisation, metrics/tracing export,
factuality metrics (BERTScore/NLI), human evaluation.
