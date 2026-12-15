#!/usr/bin/env python
"""Fine-tune DistilBART on SAMSum (the original pipeline, repaired). Needs: pip install -e '.[training]'.

  python scripts/train.py                      # all stages
  python scripts/train.py --stages ingestion validation
  python scripts/train.py --stages trainer evaluation

Training is a long job: run it from a terminal or the Colab notebook, never from the web server.
"""
from __future__ import annotations

import argparse
import sys

from textSummarizer.logging import logger
from textSummarizer.utils.logging import configure_logging

STAGES = ("ingestion", "validation", "transformation", "trainer", "evaluation")


def _run(stage: str) -> None:
    if stage == "ingestion":
        from textSummarizer.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline as P
    elif stage == "validation":
        from textSummarizer.pipeline.stage_02_data_validation import DataValidationTrainingPipeline as P
    elif stage == "transformation":
        from textSummarizer.pipeline.stage_03_data_transformation import (
            DataTransformationTrainingPipeline as P,
        )
    elif stage == "trainer":
        from textSummarizer.pipeline.stage_04_model_trainer import ModelTrainerTrainingPipeline as P
    else:
        from textSummarizer.pipeline.stage_05_model_evaluation import ModelEvaluationTrainingPipeline as P
    P().main()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="*", choices=STAGES, default=list(STAGES))
    args = ap.parse_args(argv)
    configure_logging("INFO", json_logs=False)
    for stage in args.stages:
        logger.info(">>>>>> stage %s started <<<<<<", stage)
        try:
            _run(stage)
        except Exception:
            logger.exception("stage %s failed", stage)
            return 1
        logger.info(">>>>>> stage %s completed <<<<<<", stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
