"""
Stage 4 — Model Training
Fixes & improvements:
  - Updated AutoModelForSeq2SeqLM (works for both PEGASUS and DistilBART)
  - fp16=True for ~30% speed boost on Colab GPU
  - save_steps + save_total_limit for checkpoint safety (survives disconnects)
  - resume_from_checkpoint support
  - Removed deprecated AdamW import (PyTorch's AdamW is now used via Trainer automatically)
  - DataCollatorForSeq2Seq correctly imports from transformers (not deprecated path)
"""
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from textSummarizer.entity import ModelTrainerConfig
from textSummarizer.logging import logger


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Training device: {self.device}")

    def train(self):
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_name)
        model.to(self.device)

        # DataCollator handles dynamic padding — more efficient than padding to max_length
        data_collator = DataCollatorForSeq2Seq(
            tokenizer,
            model=model,
            pad_to_multiple_of=8 if self.device == "cuda" else None,  # fp16 perf
        )

        dataset_samsum_pt = load_from_disk(self.config.data_path)

        training_args = Seq2SeqTrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            warmup_steps=self.config.warmup_steps,
            weight_decay=self.config.weight_decay,
            fp16=self.config.fp16 and (self.device == "cuda"),  # only enable if GPU

            # Gradient accumulation for effective larger batch
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,

            # Evaluation & logging
            eval_strategy=self.config.eval_strategy,
            eval_steps=self.config.eval_steps,
            logging_steps=self.config.logging_steps,

            # CRITICAL: checkpointing so Colab disconnects don't lose work
            save_strategy=self.config.save_strategy,
            save_steps=self.config.save_steps,
            save_total_limit=self.config.save_total_limit,
            load_best_model_at_end=self.config.load_best_model_at_end,
            metric_for_best_model="eval_loss",

            # Seq2Seq specific — generate predictions during eval
            predict_with_generate=True,
            seed=self.config.seed,
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            processing_class=tokenizer,
            data_collator=data_collator,
            train_dataset=dataset_samsum_pt["train"],
            eval_dataset=dataset_samsum_pt["validation"],
        )

        # Resume from last checkpoint if it exists (saves you after a Colab crash)
        resume = self.config.resume_from_checkpoint
        if resume == "latest":
            from transformers.trainer_utils import get_last_checkpoint
            last_ckpt = get_last_checkpoint(self.config.output_dir)
            if last_ckpt:
                logger.info(f"Resuming from checkpoint: {last_ckpt}")
                resume = last_ckpt
            else:
                logger.info("No existing checkpoint found, starting fresh.")
                resume = None

        trainer.train(resume_from_checkpoint=resume)

        # Save final model + tokenizer
        model.save_pretrained(self.config.output_dir)
        tokenizer.save_pretrained(self.config.output_dir)
        logger.info(f"Model saved to {self.config.output_dir}")
