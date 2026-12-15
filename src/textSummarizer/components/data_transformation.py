"""Stage 3 — tokenization. Padding is left to the data collator (dynamic, per batch) instead of padding every
example to 1024 tokens, which wasted memory and time; labels use their own max length."""
import os

from datasets import load_from_disk
from transformers import AutoTokenizer

from textSummarizer.entity import DataTransformationConfig
from textSummarizer.logging import logger


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)

    def convert_examples_to_features(self, batch):
        enc = self.tokenizer(batch["dialogue"], max_length=self.config.max_input_length, truncation=True)
        labels = self.tokenizer(text_target=batch["summary"], max_length=self.config.max_target_length, truncation=True)
        enc["labels"] = labels["input_ids"]
        return enc

    def convert(self) -> None:
        ds = load_from_disk(self.config.data_path)
        tokenized = ds.map(self.convert_examples_to_features, batched=True)
        tokenized.save_to_disk(os.path.join(self.config.root_dir, "samsum_dataset"))
        logger.info("Data transformation complete.")
