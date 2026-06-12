#!/usr/bin/env python3
"""
Run Speculative Decoding 2+3 via Ollama backend.

Usage:
    python run_ollama.py --prompt "Write a story" -n 128
    python run_ollama.py --benchmark
    python run_ollama.py --interactive
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.ollama_backend import OllamaBackend
from src.mistake_logger import MistakeLogger
from src.dual_loop_learner import FastInnerLoop, SlowOuterLoop
from src.ollama_decoder import OllamaSpeculativeDecoder
from src import config as cfg

BENCHMARK_PROMPTS = [
    "Explain how attention works in transformers in simple terms.",
    "Write a Python function to merge two sorted lists.",
    "What is the difference between REST and GraphQL?",
    "Write a short story about a robot learning to paint.",
    "Explain quantum computing to a 10-year-old.",
    "What are the advantages of using Docker containers?",
    "Write a haiku about debugging code.",
    "Explain what machine learning is in simple terms.",
    "How does garbage collection work in Java?",
    "What is the capital of France and what is its history?",
]


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Speculative Decoding 2+3 — Ollama Backend"
    )
    parser.add_argument("--prompt", "-p", type=str, default="Explain how attention works in transformers.")
    parser.add_argument("--max-tokens", "-n", type=int, default=128)
    parser.add_argument("--mode", "-m", type=str, choices=["vanilla", "sd", "both"], default="sd")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    setup_logging(args.verbose)

    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("SPECULATIVE DECODING 2+3 — Ollama Backend")
    logger.info("=" * 60)

    # ── Initialize ────────────────────────────────────────────────
    backend = OllamaBackend(
        draft_model="tinyllama:latest",
        target_model="qwen2.5:7b",
    )

    if not backend.is_available():
        logger.error("Ollama is not running! Start it first.")
        sys.exit(1)

    mistake_logger = MistakeLogger(
        log_dir=str(cfg.LOGS_DIR),
        max_records=cfg.LOG_MAX_RECORDS,
    )

    fast_loop = FastInnerLoop(
        window_size=50,
        default_temperature=0.7,
        default_top_k=40,
        default_top_p=0.9,
    )

    slow_loop = SlowOuterLoop(
        draft_model=None,
        batch_size=cfg.SLOW_LOOP_BATCH_SIZE,
        learning_rate=cfg.SLOW_LOOP_LEARNING_RATE,
        epochs=cfg.SLOW_LOOP_EPOCHS,
        accumulation_threshold=cfg.SLOW_LOOP_BATCH_SIZE,
        device="cpu",
    )

    decoder = OllamaSpeculativeDecoder(
        backend=backend,
        mistake_logger=mistake_logger,
        fast_loop=fast_loop,
        slow_loop=slow_loop,
        num_draft_tokens=cfg.NUM_DRAFT_TOKENS,
    )

    # ── Run ───────────────────────────────────────────────────────
    if args.benchmark:
        run_benchmark(decoder, logger)
    elif args.interactive:
        run_interactive(decoder, args, logger)
    else:
        run_single(decoder, args, logger)


def run_single(decoder, args, logger):
    """Run a single generation."""
    if args.mode in ("sd", "both"):
        logger.info(f"Generating with SD + Mistake Learning...")
        text, stats = decoder.generate(args.prompt, args.max_tokens, verbose=True)

        print(f"\n{'='*60}")
        print(f"SPECULATIVE DECODING 2+3")
        print(f"{'='*60}")
        print(f"Prompt: {args.prompt[:80]}")
        print(f"Tokens: {stats['tokens_generated']} | "
              f"Time: {stats['elapsed_seconds']}s | "
              f"Rate: {stats['tokens_per_second']} tok/s")
        print(f"Mistakes this run: {stats['mistakes_this_run']}")
        print(f"Total mistakes logged: {stats['total_mistakes']}")
        print(f"Acceptance rate: {stats['acceptance_rate']}")
        print(f"\nOutput:\n{text[:500]}")
        print(f"\n{'='*60}")

    if args.mode in ("vanilla", "both"):
        logger.info(f"Generating with Vanilla (baseline)...")
        text, stats = decoder.generate_vanilla(args.prompt, args.max_tokens)

        print(f"\n{'='*60}")
        print(f"VANILLA (BASELINE)")
        print(f"{'='*60}")
        print(f"Tokens: {stats['tokens_generated']} | "
              f"Time: {stats['elapsed_seconds']}s | "
              f"Rate: {stats['tokens_per_second']} tok/s")
        print(f"\nOutput:\n{text[:500]}")
        print(f"\n{'='*60}")

    # Show mistake log
    print(f"\nMistake stats: {decoder.logger.get_stats()}")
    print(f"Pattern analysis: {decoder.logger.get_pattern_analysis()}")


def run_benchmark(decoder, logger):
    """Run benchmark across prompts."""
    prompts = BENCHMARK_PROMPTS[:5]  # First 5 for speed
    logger.info(f"Benchmarking {len(prompts)} prompts...")
    decoder.benchmark(prompts, max_tokens=64)

    # Show accumulated stats
    print(f"\nFast loop params: {decoder.fast_loop.get_sampling_params()}")
    print(f"Mistake logger: {decoder.logger.get_stats()}")


def run_interactive(decoder, args, logger):
    """Interactive chat mode."""
    print(f"\n{'='*60}")
    print(f"Interactive Mode — Speculative Decoding 2+3")
    print(f"{'='*60}")
    print(f"Type 'quit' to exit, 'stats' for stats")
    print(f"{'='*60}\n")

    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            break

        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit", "q"):
            break
        if prompt.lower() == "stats":
            print(f"Mistakes: {decoder.logger.total_mistakes}")
            print(f"Fast loop: {decoder.fast_loop.get_sampling_params()}")
            continue

        text, stats = decoder.generate(prompt, args.max_tokens)
        print(f"\n[{stats['tokens_generated']}tok/{stats['elapsed_seconds']}s/"
              f"{stats['tokens_per_second']}tok/s acc={stats['acceptance_rate']:.2f}]")
        print(f"{text}\n")


if __name__ == "__main__":
    main()
