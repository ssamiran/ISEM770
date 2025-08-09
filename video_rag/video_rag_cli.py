#!/usr/bin/env python3
"""
CLI for Video RAG

Options:
  - interactive (default): A friendly guided CLI that substitutes the Streamlit app
  - process: Process a YouTube URL or local video into the vector store
  - ask: Ask a question against the current collection
  - chat: Start an interactive chat session in terminal

Quick examples (advanced):
  OPENAI_API_KEY=sk-... python -m video_rag.video_rag_cli \
      process --input /path/to/video.mp4 --persist ./chroma_store --collection video_rag \
      --frame-interval 20 --chunk-duration 30 --overlap 5

  OPENAI_API_KEY=sk-... python -m video_rag.video_rag_cli \
      ask --question "What are the key points?" --persist ./chroma_store --collection video_rag --top-k 4

  OPENAI_API_KEY=sk-... python -m video_rag.video_rag_cli \
      chat --persist ./chroma_store --collection video_rag
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from typing import Optional, Tuple

from video_rag_handler import VideoRAGSystem


def _require_api_key(cli_key: Optional[str]) -> str:
    api_key = cli_key or os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("❌ OPENAI_API_KEY not provided. Set env or pass --api-key.")
        sys.exit(1)
    return api_key


def cmd_process(args: argparse.Namespace) -> int:
    api_key = _require_api_key(args.api_key)
    rag = VideoRAGSystem(
        api_key,
        persist_path=args.persist,
        collection_name=args.collection,
    )
    ok = rag.process_video(
        args.input,
        frame_interval=args.frame_interval,
        chunk_duration=args.chunk_duration,
        overlap=args.overlap,
    )
    return 0 if ok else 2


def cmd_ask(args: argparse.Namespace) -> int:
    api_key = _require_api_key(args.api_key)
    if not args.persist:
        print("⚠️  You did not provide --persist. Without persistence, there may be no saved collection to query.")
    rag = VideoRAGSystem(
        api_key,
        persist_path=args.persist,
        collection_name=args.collection,
    )
    result = rag.query(args.question, top_k=args.top_k)
    print("\n🤖 Answer:\n" + "-" * 40)
    print(result.get("answer", ""))
    print("\n📍 Sources:\n" + "-" * 40)
    for i, src in enumerate(result.get("sources", []), 1):
        ts = src.get("metadata", {}).get("timestamp", "--:--")
        distance = src.get("distance", 0.0)
        preview = (src.get("content") or "").replace("\n", " ")[:120]
        print(f"{i}. [{ts}] (relevance: {1-float(distance):.2f})\n   {preview}...")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    api_key = _require_api_key(args.api_key)
    if not args.persist:
        print("⚠️  You did not provide --persist. Without persistence, there may be no saved collection to chat with.")
    rag = VideoRAGSystem(
        api_key,
        persist_path=args.persist,
        collection_name=args.collection,
    )
    rag.interactive_chat()
    return 0


# ------------------------
# Interactive guided mode
# ------------------------

def _prompt_with_default(prompt_text: str, default_value: Optional[str] = None) -> str:
    suffix = f" [{default_value}]" if default_value else ""
    while True:
        value = input(f"{prompt_text}{suffix}: ").strip()
        if value:
            return value
        if default_value is not None:
            return default_value
        print("Please enter a value.")


def _prompt_yes_no(prompt_text: str, default_yes: bool = True) -> bool:
    default_str = "Y/n" if default_yes else "y/N"
    while True:
        ans = input(f"{prompt_text} ({default_str}): ").strip().lower()
        if not ans:
            return default_yes
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("Please answer y or n.")


def _prompt_choice(prompt_text: str, choices: Tuple[str, ...]) -> int:
    for idx, label in enumerate(choices, start=1):
        print(f"  {idx}. {label}")
    while True:
        raw = input(f"{prompt_text} [1-{len(choices)}]: ").strip()
        if raw.isdigit():
            num = int(raw)
            if 1 <= num <= len(choices):
                return num
        print("Please enter a valid number.")


def interactive_flow() -> int:
    print("\n🎬 Video RAG - Interactive CLI")
    print("=" * 40)

    # API key
    env_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    api_key: str
    if env_api_key:
        use_env = _prompt_yes_no("Detected OPENAI_API_KEY in environment. Use it?", default_yes=True)
        if use_env:
            api_key = env_api_key
        else:
            api_key = getpass.getpass("Enter OpenAI API key: ").strip()
    else:
        api_key = getpass.getpass("Enter OpenAI API key: ").strip()
    if not api_key:
        print("❌ API key is required.")
        return 1

    # Persistence and collection
    default_store = os.path.join(os.getcwd(), "chroma_store")
    persist_path = _prompt_with_default("Persistent store path (for saving/reusing)", default_store)
    collection = _prompt_with_default("Collection name", "video_rag")

    rag: Optional[VideoRAGSystem] = None

    while True:
        print("\nWhat do you want to do?")
        choice = _prompt_choice(
            "Select an option",
            (
                "Process a YouTube URL",
                "Process a local video file",
                "Use existing vector store (skip processing)",
                "Exit",
            ),
        )

        if choice == 4:
            print("👋 Goodbye!")
            return 0

        # Ensure RAG system
        if rag is None:
            rag = VideoRAGSystem(api_key, persist_path=persist_path, collection_name=collection)

        if choice in (1, 2):
            if choice == 1:
                video_input = _prompt_with_default("Enter YouTube URL", None)
            else:
                while True:
                    candidate = _prompt_with_default("Enter local video file path", None)
                    if os.path.exists(candidate):
                        video_input = candidate
                        break
                    print("Path not found. Try again.")

            quick = _prompt_yes_no("Use quick defaults? (frame=20s, chunk=30s, overlap=5s)", default_yes=True)
            if quick:
                frame_interval = 20
                chunk_duration = 30
                overlap = 5
            else:
                frame_interval = int(_prompt_with_default("Frame interval (seconds)", "20"))
                chunk_duration = int(_prompt_with_default("Chunk duration (seconds)", "30"))
                overlap = int(_prompt_with_default("Overlap (seconds)", "5"))

            print("\nStarting processing...\n")
            ok = rag.process_video(
                video_input,
                frame_interval=frame_interval,
                chunk_duration=chunk_duration,
                overlap=overlap,
            )
            if not ok:
                print("❌ Processing failed.")
                if not _prompt_yes_no("Return to main menu?", default_yes=True):
                    return 2
                continue

            print("\n✅ Processing complete. The vector store is ready.\n")

        elif choice == 3:
            # Just initialize RAG against existing store
            rag = VideoRAGSystem(api_key, persist_path=persist_path, collection_name=collection)

        # Post-processing actions
        while True:
            print("What next?")
            next_choice = _prompt_choice(
                "Select an option",
                (
                    "Ask a single question",
                    "Start interactive chat",
                    "Change collection/store settings",
                    "Back to main menu",
                    "Exit",
                ),
            )

            if next_choice == 1:
                question = _prompt_with_default("Enter your question", None)
                result = rag.query(question)
                print("\n🤖 Answer:\n" + "-" * 40)
                print(result.get("answer", ""))
                print("\n📍 Sources:\n" + "-" * 40)
                for i, src in enumerate(result.get("sources", []), 1):
                    ts = src.get("metadata", {}).get("timestamp", "--:--")
                    distance = src.get("distance", 0.0)
                    preview = (src.get("content") or "").replace("\n", " ")[:160]
                    print(f"{i}. [{ts}] (relevance: {1-float(distance):.2f})\n   {preview}...")
                print()
            elif next_choice == 2:
                print("\nStarting chat. Type 'quit' to exit chat.\n")
                rag.interactive_chat()
            elif next_choice == 3:
                # Allow changing persistence/collection without exiting
                persist_path = _prompt_with_default("Persistent store path", persist_path)
                collection = _prompt_with_default("Collection name", collection)
                rag = VideoRAGSystem(api_key, persist_path=persist_path, collection_name=collection)
                print("Settings updated.\n")
            elif next_choice == 4:
                break
            else:
                print("👋 Goodbye!")
                return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="video-rag", description="CLI for Video RAG")
    subparsers = parser.add_subparsers(dest="command")

    # Common options helper
    def add_common(p: argparse.ArgumentParser):
        p.add_argument("--api-key", type=str, default=None, help="OpenAI API key (or set env OPENAI_API_KEY)")
        p.add_argument("--persist", type=str, default=None, help="Path for persistent Chroma storage")
        p.add_argument("--collection", type=str, default="video_rag", help="Chroma collection name")

    # process
    p_process = subparsers.add_parser("process", help="Process a video (URL or local path)")
    add_common(p_process)
    p_process.add_argument("--input", required=True, help="YouTube URL or local video file path")
    p_process.add_argument("--frame-interval", type=int, default=30, help="Seconds between key frames")
    p_process.add_argument("--chunk-duration", type=int, default=30, help="Seconds per chunk")
    p_process.add_argument("--overlap", type=int, default=5, help="Seconds overlap between chunks")
    p_process.set_defaults(func=cmd_process)

    # ask
    p_ask = subparsers.add_parser("ask", help="Ask a question about the processed video")
    add_common(p_ask)
    p_ask.add_argument("--question", required=True, help="Question to ask")
    p_ask.add_argument("--top-k", type=int, default=3, help="Number of results to retrieve")
    p_ask.set_defaults(func=cmd_ask)

    # chat
    p_chat = subparsers.add_parser("chat", help="Interactive terminal chat")
    add_common(p_chat)
    p_chat.set_defaults(func=cmd_chat)

    # interactive guided mode (default)
    p_interactive = subparsers.add_parser("interactive", help="Guided, user-friendly CLI (default)")
    p_interactive.set_defaults(func=lambda _args: interactive_flow())

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func") or args.command is None:
        # Default to interactive mode when no subcommand is given
        return interactive_flow()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

