"""Interactive CLI chat loop for asking grounded questions over indexed docs."""

import argparse
import sys

from agent import StudyAgent
import config
from llm import generate
from retrieval import EmptyDatabaseError, RetrievedChunk, format_context, retrieve

LOCAL_SYSTEM_PROMPT = (
    "You are a private study assistant. Answer the user's question ONLY using the "
    "provided context excerpts. Cite every factual claim inline using the exact tag "
    "shown above each excerpt, e.g. [filename p1]. If the answer is not contained in "
    "the context, reply that you don't know based on the provided documents. Never "
    "invent citations or use outside knowledge."
)


def print_sources(chunks: list[RetrievedChunk]) -> None:
    """Print deduplicated [filename p#] sources used for the answer."""
    if not chunks:
        return
    print("Sources used:")
    seen: set[tuple[str, int]] = set()
    for c in chunks:
        key = (c.source, c.page)
        if key in seen:
            continue
        seen.add(key)
        detail = f" (distance={c.distance:.4f})" if c.distance > 0 else ""
        print(f"  - [{c.source} p{c.page}]{detail}")
    print()


def answer_local(question: str) -> None:
    """Retrieve top-k chunks and stream a grounded answer using the local Ollama backend."""
    chunks = retrieve(question, top_k=config.TOP_K)
    prompt = f"Context:\n{format_context(chunks)}\n\nQuestion: {question}"

    print("\nAssistant: ", end="", flush=True)
    for token in generate(prompt=prompt, system=LOCAL_SYSTEM_PROMPT, backend="local", stream=True):
        print(token, end="", flush=True)
    print("\n")
    print_sources(chunks)


def answer_gemini(question: str, agent: StudyAgent) -> None:
    """Run one turn of the Gemini tool-calling agent and print answer + sources."""
    answer, chunks = agent.ask(question)
    print(f"\nAssistant: {answer}\n")
    print_sources(chunks)


def main() -> None:
    """Parse CLI arguments and run the interactive Q&A loop (or single-shot -q)."""
    parser = argparse.ArgumentParser(description="Chat with your local study documents.")
    parser.add_argument(
        "--backend",
        choices=["gemini", "local"],
        default="gemini",
        help="LLM backend for answer generation (default: gemini).",
    )
    parser.add_argument(
        "-q",
        "--question",
        help="Ask a single question and exit (useful for quick testing).",
    )
    args = parser.parse_args()

    try:
        agent = StudyAgent() if args.backend == "gemini" else None
    except RuntimeError as err:
        print(f"Error: {err}", file=sys.stderr)
        raise SystemExit(1)

    print(f"Study Assistant ready (backend: {args.backend}). Type 'exit' or Ctrl+C to quit.\n")

    if args.question:
        try:
            answer_gemini(args.question, agent) if agent else answer_local(args.question)
        except (EmptyDatabaseError, RuntimeError) as err:
            print(f"Error: {err}", file=sys.stderr)
            raise SystemExit(1)
        return

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            print("Bye!")
            break
        try:
            answer_gemini(question, agent) if agent else answer_local(question)
        except (EmptyDatabaseError, RuntimeError) as err:
            print(f"\nError: {err}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
