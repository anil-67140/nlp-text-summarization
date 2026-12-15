"""Crash-safe artifact store. Every artifact is written atomically and recorded in manifest.json with its
sha256; `is_done` is True only when the file exists AND still matches its recorded hash, so partial or
corrupted files are recomputed instead of trusted. Valid completed artifacts are never overwritten."""
from __future__ import annotations

import json
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from textSummarizer.core.errors import CheckpointError
from textSummarizer.utils.io import atomic_write_json, atomic_write_text, sha256_file, stable_hash


class CheckpointStore:
    def __init__(self, root: str | Path, config: Any = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_hash = stable_hash(config) if config is not None else ""
        self._lock = threading.Lock()
        self._manifest_path = self.root / "manifest.json"
        self.manifest: dict[str, dict] = self._load()

    def _load(self) -> dict[str, dict]:
        if not self._manifest_path.exists():
            return {}
        try:
            return json.loads(self._manifest_path.read_text(encoding="utf-8")).get("artifacts", {})
        except (json.JSONDecodeError, OSError):
            raise CheckpointError("manifest.json is unreadable; refusing to guess which artifacts are valid.") from None

    def _save(self) -> None:
        atomic_write_json(self._manifest_path, {"version": 1, "config_hash": self.config_hash,
                                                "artifacts": self.manifest})

    @staticmethod
    def _key(stage: str, key: str) -> str:
        return f"{stage}/{key}"

    def path_for(self, stage: str, key: str, suffix: str = ".json") -> Path:
        safe = key.replace("/", "_").replace(":", "_").replace("\\", "_")
        return self.root / stage / f"{safe}{suffix}"

    def is_done(self, stage: str, key: str) -> bool:
        rec = self.manifest.get(self._key(stage, key))
        if not rec:
            return False
        p = self.root / rec["path"]
        try:
            return p.exists() and sha256_file(p) == rec["sha256"]
        except OSError:
            return False

    def write(self, stage: str, key: str, obj: Any, *, force: bool = False) -> Path:
        with self._lock:
            k = self._key(stage, key)
            if self.is_done(stage, key) and not force:
                return self.root / self.manifest[k]["path"]
            if force and k in self.manifest and (self.root / self.manifest[k]["path"]).exists():
                old = self.root / self.manifest[k]["path"]
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
                archive = old.with_name(f"{old.stem}.archived-{stamp}{old.suffix}")
                shutil.copy2(old, archive)  # copy, not move: the original stays valid until the new write lands
            path = self.path_for(stage, key)
            atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, default=str, ensure_ascii=False))
            self.manifest[k] = {"path": str(path.relative_to(self.root)), "sha256": sha256_file(path),
                                "size": path.stat().st_size, "stage": stage,
                                "created_at": datetime.now(UTC).isoformat(), "config_hash": self.config_hash}
            self._save()
            return path

    def read(self, stage: str, key: str) -> Any:
        if not self.is_done(stage, key):
            raise CheckpointError(f"No valid artifact for {stage}/{key}.")
        return json.loads((self.root / self.manifest[self._key(stage, key)]["path"]).read_text(encoding="utf-8"))

    def verify(self) -> dict[str, list[str]]:
        ok, missing, corrupted = [], [], []
        for k, rec in self.manifest.items():
            p = self.root / rec["path"]
            if not p.exists():
                missing.append(k)
            elif sha256_file(p) != rec["sha256"]:
                corrupted.append(k)
            else:
                ok.append(k)
        return {"ok": ok, "missing": missing, "corrupted": corrupted}
