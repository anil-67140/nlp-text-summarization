import pytest

from dialogue_summarizer import InputTooLongError, ModelNotFoundError, Settings, Summarizer


def test_missing_bundle_gives_actionable_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="DS_MODEL_PATH"):
        Summarizer.from_settings(Settings(model_path=tmp_path / "nope", _env_file=None))


def test_summarize_preserves_order_and_handles_empty(tiny_summarizer):
    texts = [
        "Anna: hi\nBen: ok",
        "",
        "Anna: lunch tomorrow\nBen: yes at noon\nAnna: see you then",
        "   ",
    ]
    out = tiny_summarizer.summarize(texts)
    assert len(out) == 4
    assert out[1].summary == ""
    assert out[3].summary == ""
    assert out[0].input_tokens > 0
    assert out[2].input_tokens > out[0].input_tokens
    assert all(isinstance(r.summary, str) for r in out)


def test_summarize_is_deterministic(tiny_summarizer):
    d = "Anna: lunch tomorrow\nBen: yes at noon"
    assert tiny_summarizer.summarize_one(d).summary == tiny_summarizer.summarize_one(d).summary


def test_truncation_flag(tiny_summarizer):
    tiny_summarizer.settings = tiny_summarizer.settings.model_copy(update={"max_source_len": 16})
    try:
        r = tiny_summarizer.summarize_one(" ".join(["lunch tomorrow"] * 40))
    finally:
        tiny_summarizer.settings = tiny_summarizer.settings.model_copy(
            update={"max_source_len": 512}
        )
    assert r.truncated is True


def test_input_length_limit(tiny_summarizer):
    s = tiny_summarizer.settings.model_copy(update={"max_input_chars": 100})
    tiny_summarizer.settings = s
    try:
        with pytest.raises(InputTooLongError):
            tiny_summarizer.summarize_one("x" * 101)
    finally:
        tiny_summarizer.settings = s.model_copy(update={"max_input_chars": 20_000})
