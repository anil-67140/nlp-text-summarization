import hashlib
import zipfile
from pathlib import Path

import pytest

from textSummarizer.components.data_ingestion import DataIngestion
from textSummarizer.components.data_validation import DataValidation
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.entity import DataIngestionConfig, DataValidationConfig


@pytest.fixture
def cm(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # config manager creates artifacts/ dirs: keep them out of the repo
    return ConfigurationManager()


def test_trainer_config_builds_with_every_field(cm):
    """Regression: this used to raise BoxKeyError('evaluation_strategy') and mis-assign eval_steps."""
    t = cm.get_model_trainer_config()
    assert t.eval_strategy == "steps" and isinstance(t.eval_steps, int) and t.eval_steps == 500
    assert t.model_name == "sshleifer/distilbart-cnn-12-6" and t.fp16 is True and t.seed == 42
    assert t.save_total_limit == 2 and t.resume_from_checkpoint is None


def test_all_stage_configs_build_and_work_from_any_cwd(cm):
    assert cm.get_data_ingestion_config().expected_sha256 is None
    assert cm.get_data_validation_config().ALL_REQUIRED_FILES
    assert cm.get_data_transformation_config().max_target_length == 128
    ev = cm.get_model_evaluation_config()
    assert ev.num_beams == 4 and ev.metric_file_name.endswith("metrics.csv")


def test_validation_requires_every_file_not_just_the_last(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    cfg = DataValidationConfig(str(tmp_path), str(tmp_path / "status.txt"), ["train", "test", "validation"], str(d))
    (d / "train").mkdir()
    assert DataValidation(cfg).validate_all_files_exist() is False  # old code could return True here
    for n in ("test", "validation"):
        (d / n).mkdir()
    assert DataValidation(cfg).validate_all_files_exist() is True
    (d / "unexpected.txt").write_text("x")
    assert DataValidation(cfg).validate_all_files_exist() is True
    assert "True" in (tmp_path / "status.txt").read_text()
    missing_dir = DataValidationConfig(str(tmp_path), str(tmp_path / "s2.txt"), ["train"], str(tmp_path / "nope"))
    assert DataValidation(missing_dir).validate_all_files_exist() is False


def _zip(path: Path, entries: dict[str, bytes]) -> str:
    with zipfile.ZipFile(path, "w") as z:
        for k, v in entries.items():
            z.writestr(k, v)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_ingestion_checksum_pin_and_zip_slip(tmp_path):
    src = tmp_path / "src.zip"
    digest = _zip(src, {"samsum_dataset/train/a.txt": b"hi"})
    local = tmp_path / "out" / "data.zip"
    local.parent.mkdir()
    ok = DataIngestionConfig(str(local.parent), src.as_uri(), str(local), str(local.parent), digest)
    di = DataIngestion(ok)
    di.download_file()
    di.extract_zip_file()
    assert (local.parent / "samsum_dataset" / "train" / "a.txt").read_text() == "hi"
    bad_pin = DataIngestionConfig(str(local.parent), src.as_uri(), str(local), str(local.parent), "0" * 64)
    with pytest.raises(ValueError, match="Checksum"):
        DataIngestion(bad_pin).download_file()
    evil = tmp_path / "evil.zip"
    _zip(evil, {"../../escape.txt": b"x"})
    loc2 = tmp_path / "o2" / "d.zip"
    loc2.parent.mkdir()
    cfg = DataIngestionConfig(str(loc2.parent), evil.as_uri(), str(loc2), str(loc2.parent))
    d2 = DataIngestion(cfg)
    d2.download_file()
    with pytest.raises(ValueError, match="Unsafe path"):
        d2.extract_zip_file()
    assert not (tmp_path / "escape.txt").exists()


def test_importing_logging_has_no_side_effects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import importlib

    import textSummarizer.logging as lg
    importlib.reload(lg)
    assert not (tmp_path / "logs").exists()


def test_transformation_and_trainer_modules_use_current_api():
    root = Path(__file__).resolve().parents[2] / "src" / "textSummarizer" / "components"
    trainer = (root / "model_trainer.py").read_text()
    assert "eval_strategy=" in trainer and "evaluation_strategy" not in trainer.replace("eval_strategy", "")
    assert "processing_class=tokenizer" in trainer and "tokenizer=tokenizer" not in trainer.replace("processing_class=tokenizer", "")
    tr = (root / "data_transformation.py").read_text()
    assert 'padding="max_length"' not in tr and "text_target" in tr
