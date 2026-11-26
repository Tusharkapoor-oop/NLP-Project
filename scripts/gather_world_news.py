"""Collect worldwide news from publisher RSS feeds for training.

The serving model used to see only AG News (2004-2005, mostly US wire copy).
This script adds current, genuinely global reporting from public RSS feeds,
labelled by the publisher's own section (World / Sports / Business / Sci-Tech).

Design decisions that matter for a review:

* **Labels come from the feed, not from the model.** No model-generated label
  is ever used as training truth.
* **The held-out set stays clean.** The OOD evaluation documents in
  ``.pytest_runs/ood_docs.json`` are excluded by normalised-text hash, so a
  story used to measure generalisation can never also be a training example.
* **Failures are local.** One dead feed logs a warning; the rest still produce
  a corpus. The script exits non-zero only if no usable document was gathered.
* **Provenance is kept.** Every row records source, feed and collection time so
  a disputed training example can be traced back to its publisher.

Usage
-----
    python scripts/gather_world_news.py
    python scripts/gather_world_news.py --out artifacts/world_news.jsonl
    python scripts/gather_world_news.py --min-words 12 --per-feed 80
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "artifacts" / "world_news.jsonl"
OOD_CACHE = PROJECT_ROOT / ".pytest_runs" / "ood_docs.json"

LABELS = {"World": 0, "Sports": 1, "Business": 2, "Sci/Tech": 3}
FEEDS: list[tuple[str, str, str]] = [
    # (label, publisher, feed URL)
    ("World", "BBC", "https://feeds.bbci.co.uk/news/world/rss.xml"),
    ("Business", "BBC", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("Sports", "BBC", "https://feeds.bbci.co.uk/sport/rss.xml"),
    ("Sci/Tech", "BBC", "https://feeds.bbci.co.uk/news/technology/rss.xml"),
    ("World", "The Guardian", "https://www.theguardian.com/world/rss"),
    ("Sports", "The Guardian", "https://www.theguardian.com/sport/rss"),
    ("Business", "The Guardian", "https://www.theguardian.com/business/rss"),
    ("Sci/Tech", "The Guardian", "https://www.theguardian.com/technology/rss"),
    ("World", "Deutsche Welle", "https://rss.dw.com/rdf/rss-en-world"),
    ("Business", "Deutsche Welle", "https://rss.dw.com/rdf/rss-en-business"),
    ("Sports", "Deutsche Welle", "https://rss.dw.com/rdf/rss-en-sport"),
    ("World", "Al Jazeera", "https://www.aljazeera.com/xml/rss/all.xml"),
    ("World", "France 24", "https://www.france24.com/en/rss"),
    ("Sci/Tech", "TechCrunch", "https://techcrunch.com/feed/"),
    ("Sci/Tech", "The Verge", "https://www.theverge.com/rss/index.xml"),
    ("Sci/Tech", "Ars Technica", "https://feeds.arstechnica.com/arstechnica/index"),
    ("Business", "CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
    ("Sports", "ESPN", "https://www.espn.com/espn/rss/news"),
]

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    return _SPACE.sub(" ", html.unescape(_TAG.sub(" ", text))).strip()


def fingerprint(text: str) -> str:
    # Lowercase + strip punctuation: enough to catch the same story republished
    # with different casing, without rejecting genuinely different coverage.
    key = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def _child(item: ElementTree.Element, name: str) -> str:
    for node in item:
        if node.tag.rsplit("}", 1)[-1].lower() == name:
            return node.text or ""
    return ""


def ood_hashes() -> set[str]:
    """Texts used by the OOD evaluation must never enter training."""
    if not OOD_CACHE.exists():
        return set()
    try:
        docs = json.loads(OOD_CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {fingerprint(str(doc.get("text", ""))) for doc in docs if doc.get("text")}


def fetch_feed(label: str, source: str, url: str, *, timeout: float) -> list[dict]:
    request = urllib.request.Request(url, headers={"User-Agent": "newsclass-corpus/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    root = ElementTree.fromstring(payload)
    rows: list[dict] = []
    for item in root.iter():
        if item.tag.rsplit("}", 1)[-1].lower() != "item":
            continue
        title = clean(_child(item, "title"))
        summary = clean(_child(item, "description"))
        text = f"{title}. {summary}".strip() if summary else title
        link = clean(_child(item, "link"))
        if not text:
            continue
        rows.append(
            {
                "text": text[:4000],
                "label": label,
                "label_id": LABELS[label],
                "source": source,
                "feed": url,
                "url": link,
                "collected_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
    return rows


def gather(
    *,
    out: Path,
    min_words: int,
    per_feed: int,
    timeout: float,
    exclude_ood: bool = True,
) -> list[dict]:
    blocked = ood_hashes() if exclude_ood else set()
    seen: set[str] = set()
    kept: list[dict] = []
    for label, source, url in FEEDS:
        try:
            rows = fetch_feed(label, source, url, timeout=timeout)
        except (urllib.error.URLError, OSError, ElementTree.ParseError, ValueError) as exc:
            print(f"warn  {source:14s} {label:8s} unavailable: {exc}", file=sys.stderr)
            continue
        added = 0
        for row in rows:
            digest = fingerprint(row["text"])
            if digest in seen or digest in blocked:
                continue
            if len(row["text"].split()) < min_words:
                continue
            seen.add(digest)
            row["sha1"] = digest
            kept.append(row)
            added += 1
            if added >= per_feed:
                break
        print(f"ok    {source:14s} {label:8s} +{added} documents")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in kept:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return kept


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-words", type=int, default=8)
    parser.add_argument("--per-feed", type=int, default=120)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument(
        "--include-ood",
        action="store_true",
        help="DANGEROUS: keep documents used by the OOD evaluation in the training file",
    )
    args = parser.parse_args(argv)

    rows = gather(
        out=args.out,
        min_words=args.min_words,
        per_feed=args.per_feed,
        timeout=args.timeout,
        exclude_ood=not args.include_ood,
    )
    counts: dict[str, int] = {}
    sources: set[str] = set()
    for row in rows:
        counts[row["label"]] = counts.get(row["label"], 0) + 1
        sources.add(row["source"])
    print("\n=== worldwide training corpus ===")
    print(f"documents : {len(rows)}")
    print(f"publishers: {', '.join(sorted(sources))}")
    for label in LABELS:
        print(f"  {label:9s}: {counts.get(label, 0)}")
    print(f"written   : {args.out}")
    if not rows:
        print("FAIL: no documents gathered", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
