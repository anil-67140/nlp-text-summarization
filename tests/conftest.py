import pytest

from textSummarizer.core.settings import Settings
from textSummarizer.core.types import SummaryOptions


@pytest.fixture
def opts():
    return SummaryOptions(max_words=20)


@pytest.fixture
def settings_ext():
    return Settings(allow_external_providers=True, _env_file=None)
