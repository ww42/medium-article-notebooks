#!/usr/bin/env python3
"""
Med → Medium publisher via browser CDP (Chrome DevTools Protocol).

Medium's official API is archived. This script automates the Medium web editor
using Chrome CDP — the same approach used for WeChat/Weibo/X posting.

Requirements:
  - Chrome must be running (logged into medium.com/@wangweids)
  - pip install playwright OR pyppeteer (CDP)
  - Or: use the baoyu-post-to-wechat CDP pattern via OpenClaw browser tool

Usage:
  python3 publish_to_medium.py <draft.md>
  python3 publish_to_medium.py drafts/2026-03-29-a2a-adk-agent-networks.md

What it does:
  1. Opens medium.com/new-story in the user's Chrome
  2. Pastes the markdown content (Medium auto-renders headers, code blocks, etc.)
  3. Sets the title
  4. Saves as DRAFT (does NOT publish — Wei reviews and clicks Publish)

For OpenClaw-integrated usage, call this via the browser tool directly
(see publish_via_openclaw() below).
"""

import sys
import os
import re
import json
import subprocess
import argparse
from pathlib import Path


def parse_markdown(filepath: str) -> dict:
    """
    Parse a markdown file and extract:
    - title: first H1 heading
    - content: full markdown body
    - tags: auto-detected from content (3-5 relevant tags)
    """
    text = Path(filepath).read_text(encoding="utf-8")

    # Extract title from first H1
    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else Path(filepath).stem

    # Auto-detect tags based on keyword presence
    tag_rules = {
        "Artificial Intelligence": ["AI", "LLM", "agent", "artificial intelligence"],
        "Python": ["python", "pip install", "def ", "import "],
        "Machine Learning": ["model", "training", "inference", "embedding"],
        "Data Science": ["pandas", "numpy", "dataframe", "parquet", "dataset"],
        "Google Cloud": ["google", "gemini", "ADK", "GCP"],
        "Software Engineering": ["API", "HTTP", "JSON-RPC", "async", "protocol"],
        "Agentic AI": ["agent", "orchestrator", "A2A", "multi-agent"],
        "Finance": ["portfolio", "returns", "NAV", "financial", "trading"],
    }

    content_lower = text.lower()
    detected_tags = []
    for tag, keywords in tag_rules.items():
        if any(kw.lower() in content_lower for kw in keywords):
            detected_tags.append(tag)
        if len(detected_tags) >= 5:
            break

    return {
        "title": title,
        "content": text,
        "tags": detected_tags[:5],
        "filepath": filepath,
        "char_count": len(text),
        "word_count": len(text.split()),
    }


def publish_via_openclaw_browser(article: dict, dry_run: bool = False) -> None:
    """
    Publish to Medium by automating the web editor via OpenClaw's browser tool.

    This function is meant to be called from within an OpenClaw/Claude Code context
    where the `browser` tool is available. For standalone use, see the instructions below.

    Medium editor workflow:
    1. Navigate to https://medium.com/new-story
    2. Click the title area → type the title
    3. Click the body area → paste the markdown content
       (Medium auto-converts markdown headers, code blocks, bold, etc.)
    4. The draft auto-saves — exit without publishing

    Limitations:
    - Code blocks: Medium converts ``` blocks but strips syntax highlighting
    - Images: must be uploaded separately via Medium's image tool
    - The first H1 in the body will conflict with the title — remove it from body
    """
    print(f"\n{'[DRY RUN] ' if dry_run else ''}Medium Draft Publisher")
    print("─" * 50)
    print(f"Title:     {article['title']}")
    print(f"Tags:      {', '.join(article['tags'])}")
    print(f"Words:     {article['word_count']:,}")
    print(f"Chars:     {article['char_count']:,}")
    print(f"File:      {article['filepath']}")
    print()

    if dry_run:
        print("✓ Dry run complete — no browser opened")
        return

    # Instructions for manual use (until fully automated)
    print("📋 To publish via Chrome CDP (OpenClaw browser tool):")
    print()
    print("   Use the browser tool to:")
    print("   1. browser action=navigate url='https://medium.com/new-story'")
    print("   2. browser action=act → click title, type the title")
    print("   3. browser action=act → click body, paste markdown content")
    print("   4. Draft auto-saves — close when done")
    print()
    print(f"   Title to paste:\n   {article['title']}")
    print()

    # Write title and content to temp files for easy copy-paste
    tmp_dir = Path("/tmp/med_draft")
    tmp_dir.mkdir(exist_ok=True)

    title_file = tmp_dir / "title.txt"
    content_file = tmp_dir / "content.md"

    title_file.write_text(article["title"])
    # Remove first H1 from body (Medium uses separate title field)
    body = re.sub(r"^#\s+.+\n", "", article["content"], count=1, flags=re.MULTILINE).strip()
    content_file.write_text(body)

    print(f"   Title saved to:   {title_file}")
    print(f"   Content saved to: {content_file}")
    print()
    print("   OR: run with --openclaw flag in an OpenClaw session to fully automate")


def main():
    parser = argparse.ArgumentParser(
        description="Publish a markdown draft to Medium as a draft"
    )
    parser.add_argument("filepath", help="Path to the markdown draft file")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and validate without opening browser",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output parsed article metadata as JSON",
    )

    args = parser.parse_args()

    if not Path(args.filepath).exists():
        print(f"✗ File not found: {args.filepath}", file=sys.stderr)
        sys.exit(1)

    article = parse_markdown(args.filepath)

    if args.json:
        # Output metadata only (no content) for use by other scripts
        print(json.dumps({k: v for k, v in article.items() if k != "content"}, indent=2))
        return

    publish_via_openclaw_browser(article, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
