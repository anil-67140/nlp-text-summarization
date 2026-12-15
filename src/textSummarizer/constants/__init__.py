from pathlib import Path

# Resolved from the repo root so the package works regardless of the current working directory.
_ROOT = Path(__file__).resolve().parents[3]
CONFIG_FILE_PATH = _ROOT / "config" / "config.yaml"
PARAMS_FILE_PATH = _ROOT / "params.yaml"
