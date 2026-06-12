#!/usr/bin/env python3
"""
Entry point for Speculative Decoding 2+3.

Usage:
    python run.py --prompt "Write a story about..." --mode vanilla
    python run.py --prompt "Explain attention" --mode sd-early-exit
    python run.py --benchmark
    python run.py --interactive
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.config import (
    DRAFT_MODEL_NAME,
    TARGET_MODEL_NAME,
    NUM_DRAFT_TOKENS,
    EARLY_EXIT_LAYER,
    EARLY_EXIT_CONFIDENCE_THRESHOLD,
    FALLBACK_TO_FULL,
    BENCHMARK_PROMPTS,
)


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Speculative Decoding 2+3 — Mistake Learning + Early Exit Verification"
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        default="Write a short story about a robot learning to paint.",
        help="Input prompt for generation",
    )
    parser.add_argument(
        "--mode", "-m",
        type=str,
        choices=["vanilla", "sd", "sd-early-exit", "sd-full"],
        default="sd-early-exit",
        help="Generation mode",
    )
    parser.add_argument(
        "--max-tokens", "-n",
        type=int,
        default=128,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark across all prompts",
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Interactive mode",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose logging",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        default=DRAFT_MODEL_NAME,
        help="Draft model name",
    )
    parser.add_argument(
        "--target-model",
        type=str,
        default=TARGET_MODEL_NAME,
        help="Target model name",
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Speculative Decoding 2+3")
    logger.info("=" * 60)

    if args.benchmark:
        run_benchmark(args)
    elif args.interactive:
        run_interactive(args)
    else:
        run_single(args)


def load_models(args):
    """Load models based on mode."""
    from src.models import DraftModel, TargetModel

    logger = logging.getLogger(__name__)

    if args.mode == "vanilla":
        logger.info("Vanilla mode: loading target model only")
        target = TargetModel(
            model_name=args.target_model,
            quantize=True,
            load_in_4bit=True,
            output_hidden_states=False,
        )
        return None, target

    logger.info(f"Loading draft model: {args.draft_model}")
    draft = DraftModel(
        model_name=args.draft_model,
        quantize=True,
        load_in_4bit=False,  # Small model, no need
    )

    logger.info(f"Loading target model: {args.target_model}")
    target = TargetModel(
        model_name=args.target_model,
        quantize=True,
        load_in_4bit=False,  # 3B fits in 8-bit on 6GB VRAM
        output_hidden_states=(args.mode == "sd-early-exit"),
        use_cpu_offload=False,
    )

    # Recreate draft with shared tokenizer (required for vocab alignment)
    if args.mode in ("sd", "sd-early-exit"):
        draft = DraftModel(
            model_name=args.draft_model,
            quantize=True,
            load_in_4bit=False,
            tokenizer=target.tokenizer,
        )

    return draft, target


def setup_system(draft, target, args):
    """Set up early exit verifier, logger, and learners."""
    from src.early_exit_verifier import EarlyExitVerifier
    from src.mistake_logger import MistakeLogger
    from src.dual_loop_learner import FastInnerLoop, SlowOuterLoop
    from src.speculative_decoder import SpeculativeDecoder
    from src import config as cfg

    device = "cuda" if target.model.device.type == "cuda" else "cpu"

    # Early Exit Verifier
    verifier = EarlyExitVerifier(
        target_model=target,
        exit_layer=EARLY_EXIT_LAYER if args.mode == "sd-early-exit" else 0,
        confidence_threshold=EARLY_EXIT_CONFIDENCE_THRESHOLD,
        fallback_to_full=FALLBACK_TO_FULL,
        device=device,
    )

    # Mistake Logger
    mistake_logger = MistakeLogger(
        log_dir=str(cfg.LOGS_DIR),
        max_records=cfg.LOG_MAX_RECORDS,
        tokenizer=target.tokenizer,
    )

    # Fast Inner Loop
    fast_loop = FastInnerLoop(
        window_size=50,
        default_temperature=0.7,
        default_top_k=40,
        default_top_p=0.9,
    )

    # Slow Outer Loop
    slow_loop = SlowOuterLoop(
        draft_model=draft.model if draft else None,
        batch_size=cfg.SLOW_LOOP_BATCH_SIZE,
        learning_rate=cfg.SLOW_LOOP_LEARNING_RATE,
        epochs=cfg.SLOW_LOOP_EPOCHS,
        use_lora=cfg.SLOW_LOOP_USE_LORA,
        lora_rank=cfg.LORA_RANK,
        lora_alpha=cfg.LORA_ALPHA,
        accumulation_threshold=cfg.SLOW_LOOP_BATCH_SIZE,
        device=device,
    )

    # Decoder
    decoder = SpeculativeDecoder(
        draft_model=draft,
        target_model=target,
        verifier=verifier,
        mistake_logger=mistake_logger,
        fast_inner_loop=fast_loop,
        slow_outer_loop=slow_loop,
        num_draft_tokens=NUM_DRAFT_TOKENS,
        device=device,
    )

    return decoder


def run_single(args):
    """Run a single generation."""
    logger = logging.getLogger(__name__)

    if args.mode == "vanilla":
        _, target = load_models(args)
        logger.info(f"Generating with vanilla mode (no speculative decoding)...")
        start = time.time()

        input_ids = target.tokenizer(
            args.prompt, return_tensors="pt"
        ).input_ids.to(target.device)

        output_ids = target.model.generate(
            input_ids,
            max_new_tokens=args.max_tokens,
            temperature=0.7,
            do_sample=True,
            top_k=40,
            top_p=0.9,
        )

        elapsed = time.time() - start
        text = target.tokenizer.decode(
            output_ids[0, input_ids.shape[1]:],
            skip_special_tokens=True,
        )

        tokens = output_ids.shape[1] - input_ids.shape[1]
        print(f"\n{'='*60}")
        print(f"VANILLA GENERATION")
        print(f"{'='*60}")
        print(f"Prompt: {args.prompt[:100]}...")
        print(f"Tokens: {tokens} | Time: {elapsed:.2f}s | Rate: {tokens/elapsed:.2f} tok/s")
        print(f"\nOutput:\n{text}")
        print(f"{'='*60}\n")
        return

    # Load both models
    draft, target = load_models(args)
    decoder = setup_system(draft, target, args)

    logger.info(f"Generating {args.max_tokens} tokens...")
    text, stats = decoder.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        verbose=True,
    )

    print(f"\n{'='*60}")
    print(f"GENERATION RESULTS [{args.mode.upper()}]")
    print(f"{'='*60}")
    print(f"Prompt: {args.prompt[:100]}...")
    print(f"Tokens: {stats['tokens_generated']} | "
          f"Time: {stats['elapsed_seconds']}s | "
          f"Rate: {stats['tokens_per_second']} tok/s")
    print(f"Acceptance Rate: {stats['acceptance_rate']}")
    print(f"Mistakes: {stats['mistakes_this_run']}")
    print(f"\nOutput:\n{text}")
    print(f"{'='*60}\n")

    decoder.print_stats()


def run_benchmark(args):
    """Run benchmark across all prompts and modes."""
    logger = logging.getLogger(__name__)
    logger.info("Running benchmark...")

    modes = ["vanilla", "sd", "sd-early-exit"]
    results = {}

    for mode in modes:
        args.mode = mode
        logger.info(f"\n--- Benchmark mode: {mode} ---")

        if mode == "vanilla":
            _, target = load_models(args)
            total_tokens = 0
            total_time = 0

            for prompt in BENCHMARK_PROMPTS[:5]:  # First 5 for speed
                start = time.time()
                input_ids = target.tokenizer(
                    prompt, return_tensors="pt"
                ).input_ids.to(target.device)

                output_ids = target.model.generate(
                    input_ids,
                    max_new_tokens=64,
                    temperature=0.7,
                    do_sample=True,
                )

                elapsed = time.time() - start
                tokens = output_ids.shape[1] - input_ids.shape[1]
                total_tokens += tokens
                total_time += elapsed
                logger.info(f"  Prompt: {prompt[:40]}... | {tokens}tok in {elapsed:.2f}s")

            results[mode] = {
                "total_tokens": total_tokens,
                "total_time": round(total_time, 2),
                "tokens_per_second": round(total_tokens / total_time, 2),
            }

        else:
            draft, target = load_models(args)
            decoder = setup_system(draft, target, args)
            total_tokens = 0
            total_time = 0

            for prompt in BENCHMARK_PROMPTS[:5]:
                text, stats = decoder.generate(
                    prompt=prompt,
                    max_new_tokens=64,
                    verbose=False,
                )
                total_tokens += stats["tokens_generated"]
                total_time += stats["elapsed_seconds"]
                logger.info(
                    f"  Prompt: {prompt[:40]}... | "
                    f"{stats['tokens_generated']}tok in {stats['elapsed_seconds']}s "
                    f"(acc={stats['acceptance_rate']:.3f})"
                )

            results[mode] = {
                "total_tokens": total_tokens,
                "total_time": round(total_time, 2),
                "tokens_per_second": round(total_tokens / total_time, 2),
                "avg_acceptance_rate": round(decoder.logger.get_acceptance_rate(), 4),
            }

    # Print comparison table
    print(f"\n{'='*70}")
    print(f"BENCHMARK RESULTS")
    print(f"{'='*70}")
    print(f"{'Mode':<20} {'Tokens':<10} {'Time (s)':<10} {'Tok/s':<10} {'Acc Rate':<10}")
    print(f"{'-'*20} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for mode, data in results.items():
        acc = data.get("avg_acceptance_rate", "N/A")
        print(f"{mode:<20} {data['total_tokens']:<10} {data['total_time']:<10} "
              f"{data['tokens_per_second']:<10} {acc}")
    print(f"{'='*70}")

    if "vanilla" in results:
        base_speed = results["vanilla"]["tokens_per_second"]
        for mode, data in results.items():
            if mode != "vanilla":
                speedup = data["tokens_per_second"] / base_speed
                print(f"  {mode} speedup vs vanilla: {speedup:.2f}x")
    print()


def run_interactive(args):
    """Interactive mode for chatting."""

    logger = logging.getLogger(__name__)
    logger.info("Loading models for interactive mode...")

    draft, target = load_models(args)
    decoder = setup_system(draft, target, args)

    print(f"\n{'='*60}")
    print(f"Interactive Mode — Speculative Decoding 2+3")
    print(f"{'='*60}")
    print(f"Mode: {args.mode}")
    print(f"Draft: {args.draft_model}")
    print(f"Target: {args.target_model}")
    print(f"Type 'quit' to exit, 'stats' to see stats, 'reset' to reset")
    print(f"{'='*60}\n")

    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit", "q"):
            break
        if prompt.lower() == "stats":
            decoder.print_stats()
            continue
        if prompt.lower() == "reset":
            decoder.verifier.reset_stats()
            print("Stats reset.")
            continue

        text, stats = decoder.generate(
            prompt=prompt,
            max_new_tokens=args.max_tokens,
            verbose=False,
        )

        print(f"\n[{stats['tokens_generated']} tok / {stats['elapsed_seconds']}s / "
              f"{stats['tokens_per_second']} tok/s / acc={stats['acceptance_rate']:.3f}]")
        print(f"{text}\n")


if __name__ == "__main__":
    main()
