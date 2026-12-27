"""Command-line entry point for the RAG learning pipeline."""

import argparse
import os
from pathlib import Path

from rag_lab.generators import (
    LLMError,
    OllamaChatGenerator,
    OpenAIChatGenerator,
)
from rag_lab.pipeline import RAGPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Retrieve local documents and answer with an optional LLM."
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Directory containing .md and .txt documents",
    )
    parser.add_argument("--question", required=True, help="Question to ask the corpus")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, default=100, help="Words per chunk")
    parser.add_argument("--overlap", type=int, default=20, help="Overlapping words")

    generator_group = parser.add_mutually_exclusive_group()
    generator_group.add_argument(
        "--llm",
        action="store_true",
        help="Generate answers with an OpenAI-compatible chat API",
    )
    generator_group.add_argument(
        "--ollama",
        action="store_true",
        help="Generate answers with a local Ollama server",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Chat model (default: llama3.2 for --ollama or gpt-4o-mini for --llm)",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="API base URL (default: OPENAI_BASE_URL or OpenAI)",
    )
    parser.add_argument(
        "--ollama-url",
        default=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        help="Local Ollama server URL (default: OLLAMA_HOST or http://localhost:11434)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        generator = None
        if args.ollama:
            model = args.model or os.getenv("OLLAMA_MODEL", "llama3.2")
            generator = OllamaChatGenerator(model, args.ollama_url)
        elif args.llm:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                parser.error("--llm requires the OPENAI_API_KEY environment variable")
            model = args.model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            generator = OpenAIChatGenerator(api_key, model, args.base_url)

        pipeline = RAGPipeline.from_directory(
            args.docs, args.chunk_size, args.overlap, generator
        )
        answer, results = pipeline.ask(args.question, args.top_k)
    except (FileNotFoundError, ValueError, LLMError) as error:
        parser.error(str(error))

    print(f"Question: {args.question}\n")
    print(f"Answer: {answer}")
    if not results:
        print("\nNo relevant chunks were found.")
        return
    print("\nRetrieved context:")
    for result in results:
        print(
            f"\n[{result.chunk.source}#chunk-{result.chunk.index + 1}] "
            f"(score: {result.score:.3f})"
        )
        print(result.chunk.text)
