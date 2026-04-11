#!/usr/bin/env python3
"""Scheduled digest runner — research all topics in topics.yaml.

Usage:
    python digest.py                        # use topics.yaml in current dir
    python digest.py --topics my-topics.yaml
    python digest.py --quiet                # suppress tool-call output

Scheduling:
    Windows Task Scheduler:
        Program:   python
        Arguments: C:\\path\\to\\research-agent\\digest.py
        Start in:  C:\\path\\to\\research-agent
        Trigger:   Daily at 07:00

    Linux/macOS cron (every day at 7am):
        0 7 * * * cd /path/to/research-agent && python digest.py >> logs/digest.log 2>&1

Each topic gets its own thread_id so the digest runs don't bleed into each
other's context.  Notes are saved to the notes/ directory as usual.
"""

import argparse
import sys
import uuid
from datetime import datetime
from pathlib import Path

import yaml  # pyyaml


def parse_args():
    parser = argparse.ArgumentParser(description="Research digest — run all topics from a YAML config.")
    parser.add_argument(
        "--topics",
        default="topics.yaml",
        help="Path to topics YAML file (default: topics.yaml)",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress tool-call progress output",
    )
    return parser.parse_args()


def load_topics(path: str) -> list[str]:
    topics_path = Path(path)
    if not topics_path.exists():
        print(f"Error: topics file not found: {topics_path}", file=sys.stderr)
        sys.exit(1)

    with topics_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)

    topics = data.get("topics", [])
    if not topics:
        print("No topics found in config file.", file=sys.stderr)
        sys.exit(1)

    return [str(t) for t in topics]


def main():
    args = parse_args()
    verbose = not args.quiet

    # Import here so dotenv is loaded before model init
    from agent.core import ResearchAgent

    topics = load_topics(args.topics)
    date_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    print(f"\n{'═' * 60}")
    print(f"Research Digest — {date_str}")
    print(f"Topics: {len(topics)}")
    print(f"{'═' * 60}\n")

    try:
        agent = ResearchAgent()
    except EnvironmentError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    for i, topic in enumerate(topics, 1):
        print(f"\n[{i}/{len(topics)}] {topic}")
        print("─" * 60)

        try:
            # Each topic gets a fresh thread so they don't share context.
            # In production you might want persistent thread IDs per topic
            # so re-runs can reference prior digests on the same topic.
            thread_id = f"digest-{uuid.uuid4()}"
            answer = agent.research(topic, verbose=verbose, thread_id=thread_id)
            print(f"\n{answer}\n")
        except Exception as e:
            # Don't abort the whole digest if one topic fails
            print(f"[digest] Error researching '{topic}': {e}", file=sys.stderr)

    print(f"\n{'═' * 60}")
    print("Digest complete. Notes saved to notes/")
    print(f"{'═' * 60}\n")


if __name__ == "__main__":
    main()
