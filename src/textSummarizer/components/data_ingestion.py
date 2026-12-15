import os
import urllib.request as request
import zipfile
from pathlib import Path

from textSummarizer.entity import DataIngestionConfig
from textSummarizer.logging import logger
from textSummarizer.utils.common import get_size
from textSummarizer.utils.io import sha256_file


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def download_file(self) -> None:
        target = self.config.local_data_file
        if not os.path.exists(target):
            tmp = target + ".part"  # download to a temp name so an interrupted download is never mistaken for a file
            request.urlretrieve(self.config.source_URL, tmp)  # noqa: S310 - URL comes from our own config
            os.replace(tmp, target)
            logger.info("downloaded %s (%s)", target, get_size(Path(target)))
        else:
            logger.info("file already exists: %s", get_size(Path(target)))
        digest = sha256_file(target)
        if self.config.expected_sha256:
            if digest != self.config.expected_sha256:
                raise ValueError(f"Checksum mismatch for {target}: got {digest}")
        else:
            logger.warning("Dataset is not pinned (no expected_sha256). sha256=%s — add it to config.yaml to pin.", digest)

    def extract_zip_file(self) -> None:
        unzip_path = Path(self.config.unzip_dir).resolve()
        os.makedirs(unzip_path, exist_ok=True)
        with zipfile.ZipFile(self.config.local_data_file) as zf:
            for member in zf.infolist():  # reject path traversal ("zip slip")
                if not (unzip_path / member.filename).resolve().is_relative_to(unzip_path):
                    raise ValueError(f"Unsafe path in archive: {member.filename}")
            zf.extractall(unzip_path)  # noqa: S202 - members validated above
