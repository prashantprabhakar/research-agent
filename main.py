#!/usr/bin/env python3
"""Research Agent — CLI entry point.

Usage:
    python main.py "What are the latest techniques for reducing LLM hallucinations?"
    python main.py --quiet "History of the Roman Empire"
    python main.py  # interactive mode (multi-turn, agent remembers prior queries)
"""

import argparse
import sys
import uuid

from agent.core import ResearchAgent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Research Agent — autonomously searches the web and saves structured notes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "What are the latest LLM alignment techniques?"
  python main.py --quiet "Rust vs Go performance comparison 2025"
  python main.py                    # starts interactive session with memory
        """,
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Research question or topic (omit for interactive mode)",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress tool-call progress output",
    )
    return parser.parse_args()


def run_once(agent: ResearchAgent, query: str, verbose: bool, thread_id: str) -> None:
    print(f"\nResearching: {query!r}\n{'─' * 60}")
    answer = agent.research(query, verbose=verbose, thread_id=thread_id)
    print(f"\n{'─' * 60}\n{answer}")


def interactive_mode(agent: ResearchAgent, verbose: bool) -> None:
    # A single thread_id for the whole session — all queries share history.
    # The agent can say "as I found earlier..." or avoid re-fetching the same pages.
    session_thread = str(uuid.uuid4())
    print(f"Research Agent — interactive mode (session: {session_thread[:8]})")
    print("The agent remembers prior queries in this session. Type 'exit' or Ctrl-C to quit.\n")

    while True:
        try:
            query = input("Query> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit", "q"):
            print("Bye!")
            break

        run_once(agent, query, verbose, session_thread)

        follow_up = input("\nGo deeper on any section? (enter a follow-up or press Enter to skip): ").strip()
        if follow_up:
            # Same thread — the agent has full context of the previous research
            run_once(agent, follow_up, verbose, session_thread)


def main():
    args = parse_args()
    verbose = not args.quiet

    try:
        agent = ResearchAgent()
    except EnvironmentError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.query:
        # Single-shot query gets its own thread
        run_once(agent, args.query, verbose, thread_id=str(uuid.uuid4()))
    else:
        interactive_mode(agent, verbose)


if __name__ == "__main__":
    main()
