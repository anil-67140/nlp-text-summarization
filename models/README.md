# Model bundle

Model weights are **not committed** (about 310 MB). Put the bundle produced by the training notebook here:

```
models/flan-t5-small-samsum/
├── config.json
├── generation_config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
└── (other tokenizer files)
```

The notebook (`notebooks/01_dialogue_summarization_flan_t5_colab.ipynb`) downloads `summarizer_bundle.zip`. Unzip it and copy its
`model/` folder to `models/flan-t5-small-samsum/`:

```bash
unzip summarizer_bundle.zip -d bundle
mv bundle/model models/flan-t5-small-samsum
```

Use another location with `DS_MODEL_PATH=/path/to/model`. For sharing, host the folder on the Hugging Face Hub
(model weights belong there or in object storage, not in git).
