# Model card: dialogue-summarizer (FLAN-T5-small on SAMSum)

## Intended use
Research and portfolio demonstration of abstractive summarization of short chat dialogues in English.
**Not** validated for production, legal, medical, HR or other high-stakes use.

## Model
`google/flan-t5-small` (77M parameters, Apache-2.0 base model), fine-tuned with `Seq2SeqTrainer` in fp32
(T5 is unstable in fp16). Input format: `Summarize this dialogue: <dialogue>`; inputs truncated to 512 tokens.

## Data
SAMSum (Gliwa et al., 2019): about 16k messenger-style dialogues with human-written summaries.
**Licence: CC BY-NC-ND 4.0, non-commercial use only.** Weights trained on it should be treated accordingly.
Cleaning: whitespace normalisation, empty/duplicate removal, removal of 93 train dialogues that also appear in
validation/test.

## Performance
See [results.md](results.md). Current numbers are from a quick run; fine-tuning showed no measurable gain over the
zero-shot base model there.

## Limitations and risks
- ROUGE measures word overlap, not truth. Summaries can contain wrong names, wrong attribution, or invented details.
- Quality falls on long, multi-speaker dialogues.
- English, linguist-written chats: real chats with slang, code-switching or emoji will be out of distribution.
- Dialogues are personal data. Do not send private conversations to a shared deployment; the API logs request
  metadata (id, path, status, latency) but never request bodies.
- Biases and toxic content in the source chats can surface in summaries.
