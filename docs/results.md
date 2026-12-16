# Results

Source: executed notebook `notebooks/01_dialogue_summarization_flan_t5_colab.ipynb` (outputs kept in the file).
Run id `flan-t5-small-full-d0f21db8`, **full run** (not the quick pipeline check).

## Setup

| | |
|---|---|
| Model | `google/flan-t5-small` (77.0M parameters, 310 MB on disk) |
| Data | SAMSum via `knkarthick/samsum`: 14,731 train / 818 validation / 819 test; 93 train dialogues also found in validation/test were removed, leaving **14,637** for training |
| Training | up to 4 epochs (3,660 optimizer steps planned), effective batch 16, lr 3e-4, fp32, Tesla T4, **19.6 min** |
| Selection | Best checkpoint by validation ROUGE-L (greedy decoding): step 2,745 (epoch 3), val ROUGE-L 38.8 |
| Evaluation | Full test set (n = 819), beam search (4 beams), ROUGE F1 x100, 95% bootstrap CI, test set scored once |

## Test ROUGE (n = 819)

| System | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg words |
|---|---|---|---|---|
| Lead-3 (first 3 utterances) | 31.3 [30.4, 32.2] | 8.7 [8.0, 9.4] | 24.2 [23.4, 24.9] | 23.6 |
| Zero-shot FLAN-T5-small | 46.2 [45.0, 47.4] | 21.1 [19.9, 22.3] | 37.7 [36.5, 38.8] | 16.7 |
| **Fine-tuned FLAN-T5-small** | **49.1** [47.9, 50.3] | **24.1** [22.7, 25.4] | **40.4** [39.2, 41.6] | 17.6 |

Reference summaries average 20.0 words.

### What this shows

- Fine-tuning improves on the un-tuned model by **+2.7 ROUGE-L** (+2.9 ROUGE-1, +3.0 ROUGE-2). The ROUGE-L
  confidence intervals do **not** overlap ([36.5, 38.8] vs [39.2, 41.6]), so the gain is unlikely to be noise.
- Both FLAN-T5 variants beat the rule-based Lead-3 baseline by a wide margin.
- The earlier 2,000-example, 2-epoch pipeline check showed no gain (37.2 vs 38.0 ROUGE-L). The difference is training
  data size: the full run uses 7x more examples and twice the epochs.
- Caveats: one seed, one dataset, one reference per dialogue. FLAN's instruction-tuning mixture already includes SAMSum
  (the FLAN paper lists SamSum among its summarization datasets; I have not verified which splits), which makes the
  zero-shot baseline unusually strong and may limit how much fine-tuning can add. Repeat with 2-3 seeds before
  claiming a precise size for the improvement.

## Error analysis (fine-tuned model)

| Dialogue length (tokens) | ROUGE-L | n |
|---|---|---|
| 24 - 75 | 49.5 | 205 |
| 75 - 127 | 42.7 | 206 |
| 127 - 209 | 37.0 | 203 |
| 209 - 759 | 32.3 | 205 |

Quality falls steadily with length, from 49.5 to 32.3 ROUGE-L between the shortest and longest quarter.

The four lowest-scoring test examples show these patterns:

1. **Wrong focus.** In multi-topic chats the model summarises a side story instead of the main point.
2. **Meaning reversed.** In one chat two people express disgust at someone's behaviour; the model's summary says one
   of them did it. ROUGE cannot see this kind of error.
3. **Echoing crude chat content.** The model can copy offensive wording from the dialogue into the summary.
4. **Reference noise.** One reference names "Michelle" while the speaker in the dialogue is "Melissa", so the label
   itself is wrong. SAMSum labels are imperfect, which caps achievable scores.

Hallucination heuristic (a capitalised word in the summary that never occurs in the dialogue): model 6.6% vs
human references 9.8%. This is a crude heuristic, not a factuality evaluation.

## Efficiency (measured in the notebook)

| | Tesla T4 | CPU (1 thread, Colab) |
|---|---|---|
| Latency p50 / p95, single request | 435 / 954 ms | 1,125 / 3,412 ms |
| Throughput, batch 16 | 10.1 summaries/s | n/a |
| Peak GPU memory (training) | 6.7 GB | n/a |

Serving startup on a laptop CPU also includes a one-time model load (about 12 s measured on the author's Windows laptop).
