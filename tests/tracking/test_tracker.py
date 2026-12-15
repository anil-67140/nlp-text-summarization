from textSummarizer.core.settings import Settings
from textSummarizer.tracking import Tracker


def test_tracker_is_safe_noop_without_mlflow(caplog):
    t = Tracker(Settings(_env_file=None))
    assert t.active is False
    t.start_run("x")
    t.log_params({"a": 1})
    t.log_metrics({"m": 1.0})
    t.end_run()


def test_text_fields_are_dropped_unless_explicitly_enabled():
    t = Tracker(Settings(_env_file=None))
    d = {"method": "textrank", "text": "SECRET", "summary": "SECRET", "doc_id": "abc", "n.source": "SECRET"}
    assert t._guard(d) == {"method": "textrank", "doc_id": "abc"}
    t2 = Tracker(Settings(log_document_content=True, _env_file=None))
    assert t2._guard(d) == d
