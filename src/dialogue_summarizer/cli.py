"""Command line: ``dialogue-summarizer summarize|serve|evaluate``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from dialogue_summarizer.config import Settings
from dialogue_summarizer.errors import SummarizerError


def _cmd_summarize(args: argparse.Namespace) -> int:
    from dialogue_summarizer.model import Summarizer

    text = Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
    settings = Settings(**({"model_path": args.model} if args.model else {}))
    result = Summarizer.from_settings(settings).summarize_one(text)
    if args.json:
        print(
            json.dumps(
                {
                    "summary": result.summary,
                    "truncated": result.truncated,
                    "input_tokens": result.input_tokens,
                }
            )
        )
    else:
        print(result.summary)
        if result.truncated:
            print("[warning] input was truncated to the model's maximum length", file=sys.stderr)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "dialogue_summarizer.api:app_from_env", factory=True, host=args.host, port=args.port
    )
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    import logging
    import os

    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # private by default
    try:
        from dialogue_summarizer.ui import build_demo
    except ImportError:
        print("The dashboard needs Gradio: pip install -e '.[demo]'", file=sys.stderr)
        return 1
    from dialogue_summarizer.model import Summarizer

    settings = Settings(**({"model_path": args.model} if args.model else {}))
    try:
        summarizer: Summarizer | None = Summarizer.from_settings(settings)
    except SummarizerError as exc:  # still show the Results tab
        logging.getLogger(__name__).warning("starting without a model: %s", exc)
        summarizer = None
    demo = build_demo(summarizer, settings=settings, max_batch_rows=args.max_rows)
    demo.launch(server_name=args.host, server_port=args.port, inbrowser=args.open)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from dialogue_summarizer.evaluation import METRICS, score_system
    from dialogue_summarizer.model import Summarizer
    from dialogue_summarizer.text import lead_k

    with Path(args.csv).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if args.limit:
        rows = rows[: args.limit]
    if not rows or not {"dialogue", "summary"} <= rows[0].keys():
        print("CSV needs 'dialogue' and 'summary' columns", file=sys.stderr)
        return 2
    dialogues, refs = [r["dialogue"] for r in rows], [r["summary"] for r in rows]
    settings = Settings(**({"model_path": args.model} if args.model else {}))
    model_preds = [r.summary for r in Summarizer.from_settings(settings).summarize(dialogues)]
    systems = {
        "lead3": score_system([lead_k(d) for d in dialogues], refs),
        "model": score_system(model_preds, refs),
    }
    for name, scores in systems.items():
        print(
            f"{name:<7}"
            + " | ".join(
                f"{m} {scores[m].mean:5.1f} [{scores[m].low:.1f}, {scores[m].high:.1f}]"
                for m in METRICS
            )
        )
    if args.out:
        Path(args.out).write_text(
            json.dumps(
                {
                    "n": len(rows),
                    "systems": {
                        k: {m: vars(v) for m, v in sc.items()} for k, sc in systems.items()
                    },
                },
                indent=2,
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dialogue-summarizer", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("summarize", help="summarise a dialogue from a file or stdin")
    s.add_argument("file", nargs="?", help="text file (default: stdin)")
    s.add_argument("--model", help="model bundle directory (default: $DS_MODEL_PATH)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=_cmd_summarize)

    v = sub.add_parser("serve", help="run the REST API")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.set_defaults(func=_cmd_serve)

    u = sub.add_parser("ui", help="open the Gradio dashboard")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=7860)
    u.add_argument("--model", help="model bundle directory (default: $DS_MODEL_PATH)")
    u.add_argument("--max-rows", type=int, default=100, help="row limit for CSV batches")
    u.add_argument("--open", action="store_true", help="open the browser automatically")
    u.set_defaults(func=_cmd_ui)

    e = sub.add_parser("evaluate", help="ROUGE (with 95%% CI) of the model vs Lead-3 on a CSV")
    e.add_argument(
        "csv",
        help="CSV with 'dialogue' and 'summary' columns (e.g. the notebook's predictions_test.csv)",
    )
    e.add_argument("--model")
    e.add_argument("--limit", type=int)
    e.add_argument("--out", help="write JSON report here")
    e.set_defaults(func=_cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except SummarizerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
