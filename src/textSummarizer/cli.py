"""Command line: summarize a file, URL or stdin.

  summarizer report.pdf --method textrank --length short
  summarizer https://example.com/article --bullets
  cat notes.txt | summarizer - --method lexrank
  summarizer --list-methods
"""
from __future__ import annotations

import argparse
import sys

from textSummarizer.core.errors import SummarizerError


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="summarizer", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="file path, http(s) URL, or '-' for stdin")
    ap.add_argument("--method", default="textrank")
    ap.add_argument("--length", choices=["short", "medium", "detailed"], default="medium")
    ap.add_argument("--bullets", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    ap.add_argument("--list-methods", action="store_true")
    ap.add_argument("--consent-external", action="store_true", help="allow sending text to an external LLM provider")
    ap.add_argument("--provider")
    ap.add_argument("--model")
    args = ap.parse_args(argv)

    from textSummarizer.core.types import SummaryOptions
    from textSummarizer.ingestion import ingest_path, ingest_text, ingest_url
    from textSummarizer.service import SummarizationService

    svc = SummarizationService()
    if args.list_methods:
        for m in svc.methods():
            print(f"{m.name:40} {m.category:12} {'ok' if m.available else 'unavailable: ' + m.note}")
        return 0
    if not args.source:
        ap.error("source is required (or use --list-methods)")
    try:
        if args.source == "-":
            doc = ingest_text(sys.stdin.read(), name="stdin")
        elif args.source.startswith(("http://", "https://")):
            doc = ingest_url(args.source)
        else:
            doc = ingest_path(args.source)
        for w in doc.report.warnings:
            print(f"warning: {w}", file=sys.stderr)
        res = svc.summarize(doc, args.method, SummaryOptions(length=args.length,
                                                             output_format="bullets" if args.bullets else "paragraph"),
                            consent=args.consent_external, provider=args.provider, model=args.model)
    except SummarizerError as exc:
        print(f"error: {exc.user_message}", file=sys.stderr)
        return 2
    except FileNotFoundError:
        print(f"error: file not found: {args.source}", file=sys.stderr)
        return 2
    if args.json:
        import json
        print(json.dumps(res.to_dict(), indent=2, default=str, ensure_ascii=False))
    else:
        print(res.text)
        print(f"\n[{'extractive: verbatim' if res.verbatim else 'AI-generated: verify against the source'}]",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
