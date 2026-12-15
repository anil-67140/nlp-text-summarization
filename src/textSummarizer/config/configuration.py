from textSummarizer.constants import CONFIG_FILE_PATH, PARAMS_FILE_PATH
from textSummarizer.entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelEvaluationConfig,
    ModelTrainerConfig,
)
from textSummarizer.utils.common import create_directories, read_yaml


class ConfigurationManager:
    def __init__(self, config_filepath=CONFIG_FILE_PATH, params_filepath=PARAMS_FILE_PATH):
        self.config = read_yaml(config_filepath)
        self.params = read_yaml(params_filepath)
        create_directories([self.config.artifacts_root])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        c = self.config.data_ingestion
        create_directories([c.root_dir])
        return DataIngestionConfig(root_dir=c.root_dir, source_URL=c.source_URL, local_data_file=c.local_data_file,
                                   unzip_dir=c.unzip_dir, expected_sha256=getattr(c, "expected_sha256", None))

    def get_data_validation_config(self) -> DataValidationConfig:
        c = self.config.data_validation
        create_directories([c.root_dir])
        return DataValidationConfig(root_dir=c.root_dir, STATUS_FILE=c.STATUS_FILE,
                                    ALL_REQUIRED_FILES=list(c.ALL_REQUIRED_FILES), data_dir=c.data_dir)

    def get_data_transformation_config(self) -> DataTransformationConfig:
        c = self.config.data_transformation
        create_directories([c.root_dir])
        return DataTransformationConfig(root_dir=c.root_dir, data_path=c.data_path, tokenizer_name=c.tokenizer_name,
                                        max_input_length=getattr(c, "max_input_length", 1024),
                                        max_target_length=getattr(c, "max_target_length", 128))

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        c, p = self.config.model_trainer, self.params.TrainingArguments
        create_directories([c.root_dir])
        return ModelTrainerConfig(
            root_dir=c.root_dir, data_path=c.data_path, model_name=p.model_name, output_dir=p.output_dir,
            num_train_epochs=p.num_train_epochs, per_device_train_batch_size=p.per_device_train_batch_size,
            per_device_eval_batch_size=p.per_device_eval_batch_size, warmup_steps=p.warmup_steps,
            weight_decay=p.weight_decay, fp16=p.fp16, gradient_accumulation_steps=p.gradient_accumulation_steps,
            eval_strategy=p.eval_strategy, eval_steps=p.eval_steps, logging_steps=p.logging_steps,
            save_strategy=p.save_strategy, save_steps=p.save_steps, save_total_limit=p.save_total_limit,
            load_best_model_at_end=p.load_best_model_at_end, resume_from_checkpoint=p.resume_from_checkpoint,
            seed=getattr(p, "seed", 42))

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        c = self.config.model_evaluation
        create_directories([c.root_dir])
        return ModelEvaluationConfig(root_dir=c.root_dir, data_path=c.data_path, model_path=c.model_path,
                                     tokenizer_path=c.tokenizer_path, metric_file_name=c.metric_file_name)
