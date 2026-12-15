from dataclasses import dataclass


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: str
    source_URL: str
    local_data_file: str
    unzip_dir: str
    expected_sha256: str | None = None


@dataclass(frozen=True)
class DataValidationConfig:
    root_dir: str
    STATUS_FILE: str
    ALL_REQUIRED_FILES: list
    data_dir: str


@dataclass(frozen=True)
class DataTransformationConfig:
    root_dir: str
    data_path: str
    tokenizer_name: str
    max_input_length: int = 1024
    max_target_length: int = 128


@dataclass(frozen=True)
class ModelTrainerConfig:
    root_dir: str
    data_path: str
    model_name: str
    output_dir: str
    num_train_epochs: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    warmup_steps: int
    weight_decay: float
    fp16: bool
    gradient_accumulation_steps: int
    eval_strategy: str
    eval_steps: int
    logging_steps: int
    save_strategy: str
    save_steps: int
    save_total_limit: int
    load_best_model_at_end: bool
    resume_from_checkpoint: str | None
    seed: int = 42


@dataclass(frozen=True)
class ModelEvaluationConfig:
    root_dir: str
    data_path: str
    model_path: str
    tokenizer_path: str
    metric_file_name: str
    batch_size: int = 8
    max_input_length: int = 1024
    max_new_tokens: int = 128
    num_beams: int = 4
