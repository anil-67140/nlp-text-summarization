"""
Stage 5 — Model Evaluation
Fixes:
  - Uses `evaluate` library (replaces deprecated `datasets.load_metric`)
  - ROUGE scorer API updated (compute() returns dict with float values directly)
  - Works with both PEGASUS and DistilBART
"""
import evaluate
import pandas as pd
import torch
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from textSummarizer.entity import ModelEvaluationConfig
from textSummarizer.logging import logger


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def generate_batch_sized_chunks(self, list_of_elements, batch_size):
        for i in range(0, len(list_of_elements), batch_size):
            yield list_of_elements[i : i + batch_size]

    def calculate_metric_on_test_ds(
        self,
        dataset,
        metric,
        model,
        tokenizer,
        batch_size=8,
        column_text="dialogue",
        column_summary="summary",
    ):
        article_batches = list(
            self.generate_batch_sized_chunks(dataset[column_text], batch_size)
        )
        target_batches = list(
            self.generate_batch_sized_chunks(dataset[column_summary], batch_size)
        )

        predictions = []
        references = []

        for article_batch, target_batch in tqdm(
            zip(article_batches, target_batches, strict=True),
            total=len(article_batches),
            desc="Evaluating",
        ):
            inputs = tokenizer(
                article_batch,
                max_length=1024,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            summaries = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                length_penalty=0.8,
                num_beams=4,
                max_new_tokens=128,    # replaces deprecated max_length
            )

            decoded = tokenizer.batch_decode(
                summaries,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            predictions.extend(decoded)
            references.extend(target_batch)

        score = metric.compute(predictions=predictions, references=references, use_stemmer=True)
        return score

    def evaluate(self):
        tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_path)
        model.to(self.device)

        dataset_samsum_pt = load_from_disk(self.config.data_path)

        # FIXED: use `evaluate` library (not deprecated datasets.load_metric)
        rouge_metric = evaluate.load("rouge")

        score = self.calculate_metric_on_test_ds(
            dataset_samsum_pt["test"],
            rouge_metric,
            model,
            tokenizer,
            batch_size=8,
            column_text="dialogue",
            column_summary="summary",
        )

        # score is already a dict of floats in evaluate >= 0.3
        rouge_df = pd.DataFrame(
            [score], columns=["rouge1", "rouge2", "rougeL", "rougeLsum"]
        )
        rouge_df.to_csv(self.config.metric_file_name, index=False)
        logger.info(f"ROUGE scores:\n{rouge_df.to_string()}")
