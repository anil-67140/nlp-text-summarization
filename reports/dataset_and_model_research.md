# Dataset and Model Research for the Summarization Benchmark

Checked on 2026-11-02. Every figure below was read from the page whose URL is beside it. `unverified` means I did not open a source that states it. Several Hugging Face pages were only reachable as a specific commit/PR revision of the card (noted); the live `main` card may differ. Licences describe the dataset/model licence only, not rights in the underlying text.

## 1. Datasets

| Dataset (code key) | HF id / source | Domain, language | Train / val / test | Input length (as reported) | Summary type and quality notes | Licence (exact) | Notes for extractive / abstractive / long-doc use |
|---|---|---|---|---|---|---|---|
| cnn_dailymail | [abisee/cnn_dailymail](https://huggingface.co/datasets/abisee/cnn_dailymail/blob/main/README.md) (v3.0.0) | News, en | 287,113 / 13,368 / 11,490 | avg 781 tokens article, 56 tokens highlights (card) | Author-written highlights concatenated. Card notes key information tends to be in the first third (lead bias); v3.0 not anonymised | `apache-2.0` | Good for extractive baselines (lead bias favours them) and general abstractive. Lead bias inflates lead-N. |
| xsum | [EdinburghNLP/xsum](https://huggingface.co/datasets/EdinburghNLP/xsum/blob/main/README.md?code=true) | BBC news, en | 204,045 / 11,332 / 11,334 | `unverified` (card says more info needed) | One-sentence summary. Maynez et al. found 76.9% of 500 sampled test reference summaries contained at least one hallucination (73.1% extrinsic) ([ar5iv 2005.00661](https://ar5iv.labs.arxiv.org/html/2005.00661)) | `unknown` (card header literally says unknown) | Strongly abstractive; poor for extractive. Do not use references as factuality ground truth. |
| samsum | [Samsung/samsum](https://huggingface.co/datasets/Samsung/samsum) (HF page not opened; values from [TFDS mirror](https://tensorflow.google.cn/datasets/community_catalog/huggingface/samsum)) | Chat dialogue, en | 14,732 / 818 / 819 | `unverified` | Manually written summaries (TFDS description) | `cc-by-nc-nd-4.0` (per TFDS mirror) | Dialogue benchmark. NonCommercial and NoDerivatives. |
| multi_news | [alexfabbri/multi_news](https://huggingface.co/datasets/alexfabbri/multi_news) | News, multi-document, en | 44,972 / 5,622 / 5,622 (also [TFDS](https://www.tensorflow.org/datasets/catalog/multi_news)) | about 2,103 words per source set, 2 to 10 articles per cluster (avg about 2.8, derived from a frequency table) ([arXiv 1906.01749](https://arxiv.org/pdf/1906.01749)) | Editor-written Newser summaries, about 264 words (paper) | `other` (custom agreement limiting use to non-commercial research and education) | Only multi-document set here. Long inputs exceed 1,024-token models. |
| billsum | [FiscalNote/billsum](https://huggingface.co/datasets/FiscalNote/billsum/blob/refs%2Fpr%2F7/README.md) (PR revision) | US Congress and California bills, en | 18,949 train / 1,237 ca_test / 3,269 test (no validation split in card) | card gives character-length fields only, no averages: `unverified` | Card does not describe annotators | `cc0-1.0` | Legal-ish long input, permissive licence: best for commercial-safe legal testing. |
| arxiv-summarization | [ccdv/arxiv-summarization](https://huggingface.co/datasets/ccdv/arxiv-summarization) | arXiv papers, en | 203,037 / 6,436 / 6,440 | avg 6,038 / 5,894 / 5,905 whitespace tokens (train/val/test); abstract avg 299 / 172 / 174 | Abstract as reference. Derived from [armancohan/long-summarization](https://github.com/armancohan/long-summarization) (Cohan et al. 2018) | none shown: `unverified` | Long scientific document. Inputs far exceed 1,024 tokens; needs LED/LongT5 or chunking. |
| pubmed-summarization | [ccdv/pubmed-summarization](https://huggingface.co/datasets/ccdv/pubmed-summarization) | PubMed papers, en | 119,924 / 6,633 / 6,658 | avg 3,043 / 3,111 / 3,092 whitespace tokens; abstract avg about 215 to 219 | Abstract as reference; same source repo | none shown: `unverified` | Long scientific document, shorter than arXiv. |
| gov_report | [ccdv/govreport-summarization](https://huggingface.co/datasets/ccdv/govreport-summarization) | US government reports, en | 17,517 / 973 / 973 | card gives only RoBERTa-token upper bounds (under 9,000 / under 500, columns unlabelled): `unverified` | Report summaries; from [LongDocSum](https://github.com/luyang-huang96/LongDocSum), arXiv 2104.02112 | none shown: `unverified` | Very long legal/policy input. |
| xlsum (extra) | [csebuetnlp/xlsum](https://huggingface.co/datasets/csebuetnlp/xlsum/tree/refs%2Fpr%2F6) (PR revision) | BBC news, 43 languages (HF tag) | not shown on page: `unverified` | `unverified` | One-sentence style (not opened); XSum-like, caveat likely applies but `unverified` | `cc-by-nc-sa-4.0` | Only multilingual option verified. NonCommercial + ShareAlike. |

Not opened, so no claims: MLSUM, WikiLingua, DialogSum, QMSum. Treat them as candidates to verify before adopting.

### Recommendation (benchmark set)

1. **cnn_dailymail** (news, `apache-2.0`): standard extractive/abstractive comparison; remember lead bias.
2. **samsum** (dialogue): covers the dialogue requirement. Licence is `cc-by-nc-nd-4.0`, so use for evaluation only, never ship derivatives or fine-tuned artefacts if the project is commercial. If that is a problem, replace with DialogSum after verifying its licence.
3. **billsum** (long legal, `cc0-1.0`) or **arxiv-summarization** (long scientific, licence `unverified`): pick billsum if licence cleanliness matters; add arxiv for scientific text.
4. **multi_news** (multi-document): the only multi-document candidate; research-only licence, so keep it out of any commercial redistribution.

Sampling suggestion (reasoning, not a measured fact): use a fixed-seed random sample of about 200 test examples per dataset (about 800 total). Reasoning: a T4 has limited memory and free sessions have time limits, long inputs (Multi-News, arXiv) are slow, and about 200 examples gives a usable but wide confidence interval; report bootstrap intervals. Run long-input datasets at 50 to 100 examples if time-limited. I did not measure runtime.

## 2. Models

| Model (code key) | HF id | Params | Max input (documented) | Languages | Licence (exact) | Memory | Training / summarization notes | Caveats |
|---|---|---|---|---|---|---|---|---|
| distilbart-cnn-12-6 | [sshleifer/distilbart-cnn-12-6](https://huggingface.co/sshleifer/distilbart-cnn-12-6) | 306M (metrics table, "distilbart-12-6-cnn") | not stated | en | `apache-2.0` | `unverified` | Card lists CNN/DM and XSum as training data | Trained on news; weak on dialogue/other domains without fine-tuning |
| bart-large-cnn | [facebook/bart-large-cnn](https://huggingface.co/facebook/bart-large-cnn/blob/a7534bbcee97d56ad2e8f67a20ed0edf0a6feefe/README.md) (old pinned revision) | not stated | not stated | en (not stated on page) | `mit` | `unverified` | cnn_dailymail dataset tag | CNN/DM-tuned: news-specific |
| pegasus-cnn_dailymail | [google/pegasus-cnn_dailymail](https://huggingface.co/google/pegasus-cnn_dailymail/tree/2c158316e0a9ed54702249914b25008f7460d238) | not stated (2.28 GB weights file) | not stated | `unverified` | not shown: `unverified` | `unverified` | Name implies CNN/DM; page did not confirm | Licence not displayed |
| pegasus-xsum | [google/pegasus-xsum](https://huggingface.co/google/pegasus-xsum/blob/acf8dc2493ab449c626307e4a06097ea8c4251f8/README.md?code=true) (old revision) | not stated | not stated | en | not shown: `unverified` | `unverified` | Header lists `xsum` | One-sentence outputs; inherits XSum hallucination issue |
| t5-base | [google-t5/t5-base](https://huggingface.co/google-t5/t5-base) | about 220M | not stated | en, fr, ro, de | `apache-2.0` | `unverified` | C4 pretraining plus supervised mixture (GLUE/SuperGLUE tasks listed) | Multitask, not summarization-specific on that page |
| flan-t5-base | [google/flan-t5-base](https://huggingface.co/google/flan-t5-base/blob/c782cba52f8ea6a704240578055cf1c3fc2f2ca9/README.md) | same as T5-base (count not stated) | not stated | multilingual (60 listed) | `apache-2.0` | `unverified` | Instruction-tuned on 1000+ tasks | Good zero-shot candidate; no max length documented |
| long-t5-tglobal-base | [google/long-t5-tglobal-base](https://huggingface.co/google/long-t5-tglobal-base/tree/main) | not stated (990 MB weights) | not stated on page | `unverified` | `apache-2.0` | `unverified` | Pretrained only (not shown fine-tuned) | Needs fine-tuning |
| led-base-16384 | [allenai/led-base-16384](https://huggingface.co/allenai/led-base-16384/tree/9b413d45575becd824777f7f0ed8e009e3f439cc) | not stated (605 MB weights) | 16,384 only inferred from name | `unverified` | `apache-2.0` | `unverified` | Not shown fine-tuned | Needs fine-tuning for quality summaries |
| mt5-multilingual-xlsum | [csebuetnlp/mT5_multilingual_XLSum](https://huggingface.co/csebuetnlp/mT5_multilingual_XLSum/tree/361416d0a10fe5df7e139081f3b5476fd39c860f) | not shown (2.33 GB weights) | not shown | 43 languages (tag) | not shown: `unverified` | `unverified` | Trained on XL-Sum, which is `cc-by-nc-sa-4.0` | Treat as non-commercial until confirmed |
| qwen3-4b-instruct-2507 | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | about 4.0B | 262,144 native | multilingual (no list) | `apache-2.0` | `unverified` (card suggests lowering context if out of memory) | General instruct, non-thinking | Long context costs memory |
| gemma-3-4b-it | [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) | about 4B | 128K | 140+ | `gemma` (custom terms, gated) | `unverified` | General instruct | Must accept Google terms |
| phi-4-mini-instruct | [microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | about 3.8B | 128K | 23 listed (header says 24) | `mit` | `unverified` | General instruct | Card says non-English is weaker |
| llama-3.2-3b-instruct | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 3.21B | 128k | 8 officially supported | `llama3.2` (community licence) | `unverified` | General instruct | Attribution and acceptable-use terms, gated |
| mistral-small-3.1-24b-instruct-2503 | [mistralai/Mistral-Small-3.1-24B-Instruct-2503](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503) | 24B | 128k | 24 | `apache-2.0` | card: about 55 GB GPU RAM bf16/fp16 | General instruct | Too big for T4 unquantised |

**Trained on CNN/DM (news-specific, likely poor on dialogue without fine-tuning):** distilbart-cnn-12-6, bart-large-cnn (per cards), and pegasus-cnn_dailymail by name only. pegasus-xsum and mt5-xlsum are trained on BBC one-sentence news data.

**Latest-release caveat:** I verified the four small LLMs above exist and checked their cards, but I did not verify these are the newest releases in each family as of November 2026. Ollama library pages could not be opened.

## 3. Metrics tooling

- **ROUGE** ([Lin 2004](https://aclanthology.org/W04-1013/)): package for automatic summary evaluation; abstract not retrievable, so variant details (ROUGE-1/2/L) and limitations here are `unverified` from that page. Rely on SummEval for broader context.
- **SummEval** ([TACL 2021](https://aclanthology.org/2021.tacl-1.24/)): re-evaluates 14 automatic metrics against expert and crowd human annotations on 23 models; releases a toolkit. Use for evidence rather than ROUGE alone; the abstract does not report correlation numbers.
- **BERTScore** ([GitHub](https://github.com/Tiiiger/bert_score)): MIT. README recommends `microsoft/deberta-xlarge-mnli`, optional baseline rescaling, inputs beyond about 510 tokens truncated, and reporting the hash code.
- **Factual consistency tools:**
  - **MiniCheck** ([GitHub](https://github.com/Liyan06/MiniCheck)): Apache-2.0 repo; sentence-level; variants roberta-large, deberta-v3-large, flan-t5-large, and Bespoke-MiniCheck-7B (stated commercially usable). Per-variant licences not stated on the page.
  - **AlignScore** ([GitHub](https://github.com/yuh-zha/alignscore)): MIT repo; RoBERTa base (125M) and large (355M); checkpoint licence not stated there.
  - **SummaC** ([GitHub](https://github.com/tingofurro/summac)): Apache-2.0; `pip install summac`.
  - **UniEval** ([GitHub](https://github.com/maszhongming/unieval)): MIT; coherence, consistency, fluency, relevance.
  - Commit dates were not visible for any repo, so "currently maintained" is `unverified`. FactCC not checked.
- **METEOR/BLEU:** no source opened; limitations `unverified`.
- **LLM-as-judge is not ground truth:** a study on SummEval (12 systems, 100 CNN/DM articles) found ChatGPT/GPT-4 better than common metrics but not yet reliable human replacements, with agreement falling as summary quality rises ([arXiv 2305.13091](https://arxiv.org/html/2305.13091v2)). A survey notes judge outputs can be unstable and biased by position, length, or style ([arXiv 2411.15594](https://arxiv.org/html/2411.15594v6)).
- Any ROUGE a paper reports must be labelled "reported by authors on <dataset>, not comparable across papers/settings". I cite none here.

## 4. Hosted inference / API

| Provider | OpenAI-compatible endpoint | Source |
|---|---|---|
| OpenAI | `https://api.openai.com/v1`; Responses and Chat Completions endpoints listed; Bearer auth | [API overview](https://developers.openai.com/api/reference/overview) |
| Groq | `https://api.groq.com/openai/v1`; also supports Responses API; `logprobs`, `logit_bias` unsupported on chat; `n` must be 1 | [Groq docs](https://console.groq.com/docs/openai) |
| Ollama (local) | `http://localhost:11434/v1/`; placeholder api key required by clients but ignored; chat completions, stateless responses, embeddings. Cloud: `https://ollama.com/v1` with real key | [Ollama docs](https://docs.ollama.com/api/openai-compatibility) |
| Hugging Face Inference Providers | `https://router.huggingface.co/v1`; HF token with Inference Providers permission; append `:<provider>` to model id to select a provider | [HF docs](https://huggingface.co/docs/inference-providers/tasks/chat-completion) |

Pricing: not stated here; see each provider's own pricing page. I did not open any provider privacy or data-retention policy, so no retention claims are made.

## 5. Open questions / could not verify

- SAMSum licence from the HF page itself (only TFDS mirror seen); SAMSum, XSum, XL-Sum average lengths; XL-Sum split sizes.
- Licences: pegasus-cnn_dailymail, pegasus-xsum, mT5-XLSum (none shown), arxiv/pubmed/govreport ccdv mirrors (none shown; upstream licences unopened).
- Parameter counts and max input for BART, PEGASUS, LongT5, LED, mT5 from the cards; memory needs for all but Mistral.
- BillSum average lengths; GovReport column meanings.
- ROUGE variants/limitations source; METEOR/BLEU; FactCC; maintenance status of all metric repos.
- Newest LLM releases in each family; Ollama library pages and licences; Mistral/Llama successors.
- Provider data-retention policies; DialogSum, QMSum, MLSUM, WikiLingua.
- Several cards were read from old or PR revisions (bart-large-cnn, pegasus-xsum, billsum, xlsum, flan-t5-base).

## 6. Sources

- https://huggingface.co/datasets/abisee/cnn_dailymail/blob/main/README.md
- https://huggingface.co/datasets/EdinburghNLP/xsum/blob/main/README.md?code=true
- https://huggingface.co/datasets/EdinburghNLP/xsum
- https://ar5iv.labs.arxiv.org/html/2005.00661
- https://tensorflow.google.cn/datasets/community_catalog/huggingface/samsum
- https://www.tensorflow.org/datasets/community_catalog/huggingface/samsum
- https://huggingface.co/datasets/alexfabbri/multi_news
- https://www.tensorflow.org/datasets/catalog/multi_news
- https://arxiv.org/pdf/1906.01749
- https://huggingface.co/datasets/FiscalNote/billsum/blob/refs%2Fpr%2F7/README.md
- https://huggingface.co/datasets/ccdv/arxiv-summarization
- https://huggingface.co/datasets/ccdv/pubmed-summarization
- https://huggingface.co/datasets/ccdv/govreport-summarization
- https://huggingface.co/datasets/csebuetnlp/xlsum/tree/refs%2Fpr%2F6
- https://huggingface.co/sshleifer/distilbart-cnn-12-6
- https://huggingface.co/facebook/bart-large-cnn/blob/a7534bbcee97d56ad2e8f67a20ed0edf0a6feefe/README.md
- https://huggingface.co/google/pegasus-cnn_dailymail/tree/2c158316e0a9ed54702249914b25008f7460d238
- https://huggingface.co/google/pegasus-xsum/blob/acf8dc2493ab449c626307e4a06097ea8c4251f8/README.md?code=true
- https://huggingface.co/google-t5/t5-base
- https://huggingface.co/google/flan-t5-base/blob/c782cba52f8ea6a704240578055cf1c3fc2f2ca9/README.md
- https://huggingface.co/google/long-t5-tglobal-base/tree/main
- https://huggingface.co/allenai/led-base-16384/tree/9b413d45575becd824777f7f0ed8e009e3f439cc
- https://huggingface.co/csebuetnlp/mT5_multilingual_XLSum/tree/361416d0a10fe5df7e139081f3b5476fd39c860f
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- https://huggingface.co/google/gemma-3-4b-it
- https://huggingface.co/microsoft/Phi-4-mini-instruct
- https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct
- https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503
- https://aclanthology.org/W04-1013/
- https://aclanthology.org/2021.tacl-1.24/
- https://arxiv.org/html/2305.13091v2
- https://arxiv.org/html/2411.15594v6
- https://github.com/Tiiiger/bert_score
- https://github.com/Liyan06/MiniCheck
- https://github.com/yuh-zha/alignscore
- https://github.com/tingofurro/summac
- https://github.com/maszhongming/unieval
- https://developers.openai.com/api/reference/overview
- https://console.groq.com/docs/openai
- https://docs.ollama.com/api/openai-compatibility
- https://huggingface.co/docs/inference-providers/tasks/chat-completion
