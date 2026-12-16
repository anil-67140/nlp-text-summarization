# Results

Source: executed notebook `notebooks/01_finetune_flan_t5_colab.ipynb` (outputs kept in the file).

> **Status: QUICK RUN.** These numbers come from a deliberately small pipeline check, not the full training run.
> Re-run the notebook with `quick_run=False` and replace the tables below before quoting any result.

## Setup of this run

| | |
|---|---|
| Model | `google/flan-t5-small` (77.0M parameters, 310 MB) |
| Data | SAMSum via `knkarthick/samsum`; 14,731 train rows, 93 removed by the train/test leakage check |
| Used in this run | **2,000** train / 200 validation / 200 test examples (random subset, seed 42) |
| Training | 2 epochs, 250 optimizer steps, effective batch 16, fp32, Tesla T4, **2.1 min** |
| Selection | Best checkpoint by validation ROUGE-L (greedy decoding) |
| Evaluation | Test subset, beam search (4 beams), ROUGE F1 x100, 95% bootstrap CI |

## Test ROUGE (n = 200)

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg words |
|---|---|---|---|---|
| Lead-3 (first 3 utterances) | 30.0 [28.3, 31.6] | 8.0 [6.8, 9.2] | 23.4 [21.8, 24.7] | 23.1 |
| Zero-shot FLAN-T5-small | 46.1 [43.8, 48.3] | 21.7 [19.2, 23.9] | 38.0 [35.7, 40.1] | 17.0 |
| Fine-tuned FLAN-T5-small (this run) | 45.0 [42.6, 47.3] | 21.4 [19.1, 23.7] | 37.2 [34.9, 39.4] | 17.2 |

Reference summaries average 20.6 words.

### What this does and does not show

- Both FLAN-T5 variants beat Lead-3 by a wide margin (confidence intervals do not overlap).
- **Fine-tuning did not beat zero-shot in this run:** ROUGE-L is 0.8 points lower and the intervals overlap, so the
  honest reading is "no measurable difference".
- Likely reason: the FLAN instruction-tuning mixture already includes SAMSum (the FLAN paper lists SamSum among the
  summarization datasets used for instruction tuning), so the zero-shot model is already strong on this dataset, and 2 epochs on
  2,000 examples is too little to add much. I have not verified which SAMSum splits FLAN saw.
- Next experiment: full run (`quick_run=False`: all 14.6k examples, up to 4 epochs with early stopping), then 2-3 seeds.
  Only claim an improvement if the intervals separate.

## Error analysis (fine-tuned, quick run)

| Dialogue length (tokens) | ROUGE-L | n |
|---|---|---|
| 26 - 75 | 45.0 | 50 |
| 75 - 134 | 38.4 | 50 |
| 134 - 218 | 35.5 | 51 |
| 218 - 759 | 30.0 | 49 |

Quality drops steadily with length. Reading the four lowest-scoring test examples shows three patterns:

1. **Wrong focus:** in multi-speaker chats the model summarises a side detail instead of the main point
   (e.g. "Larry called Betty last time they were at the park" when the point is that Hannah needs Betty's number).
2. **Implicit content:** the reference states what is only implied ("Julia knew Tim was gay"), the model restates an
   earlier explicit line.
3. **Reference noise:** one reference names "Michelle" while the dialogue speaker is "Melissa", so ROUGE-L is 0.0
   even though the model output is also a poor summary. SAMSum labels are not perfect, which caps achievable scores.

One of the four is a very short chat where the reference adds interpretation ("Amy is busy working and can't chat").

Hallucination heuristic (capitalised word in the summary that does not occur in the dialogue): model 4.5% vs
human references 7.5%. This is a crude heuristic, not a factuality evaluation.

## Efficiency (measured in the notebook)

| | Tesla T4 | CPU (1 thread, Colab) |
|---|---|---|
| Latency p50 / p95, single request | 417 / 941 ms | 1,641 / 2,179 ms |
| Throughput, batch 16 | 10.9 summaries/s | n/a |
| Peak GPU memory (training) | 6.6 GB | n/a |
