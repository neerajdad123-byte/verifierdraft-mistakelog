"""
Ollama Speculative Decoder — ties draft, verification, logging, and learning together.
Uses Ollama backend for model inference.
"""

import logging
import time
from typing import List, Tuple, Optional
from datetime import datetime

from .ollama_backend import OllamaBackend
from .mistake_logger import MistakeLogger
from .dual_loop_learner import FastInnerLoop, SlowOuterLoop

logger = logging.getLogger(__name__)


class OllamaSpeculativeDecoder:
    """
    Speculative decoding via Ollama backend with:
    - Draft model generates K candidates
    - Target model verifies (accepts/rejects)
    - Mistake logger records structured data
    - Dual-loop learner adapts draft behavior
    """

    def __init__(
        self,
        backend: OllamaBackend,
        mistake_logger: MistakeLogger,
        fast_loop: FastInnerLoop,
        slow_loop: SlowOuterLoop,
        num_draft_tokens: int = 5,
    ):
        self.backend = backend
        self.logger = mistake_logger
        self.fast_loop = fast_loop
        self.slow_loop = slow_loop
        self.num_draft_tokens = num_draft_tokens

        # Stats
        self.total_draft_calls = 0
        self.total_verify_calls = 0
        self.total_accepted = 0
        self.total_rejected = 0
        self.total_tokens_generated = 0
        self.generation_times: List[float] = []

        logger.info("OllamaSpeculativeDecoder initialized")

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        verbose: bool = False,
    ) -> Tuple[str, dict]:
        """
        Generate text using speculative decoding via Ollama.

        Flow:
        1. Draft model generates K candidate tokens
        2. Target model verifies: does the draft continuation match?
        3. If accepted → extend generation, continue drafting
        4. If rejected → log mistake, use target's continuation
        5. Fast inner loop adapts draft parameters
        6. Slow outer loop triggers periodically
        """
        start_time = time.time()
        generated_text = ""
        full_prompt = prompt

        tokens_generated = 0
        mistakes_this_run = 0
        acceptance_history = []

        while tokens_generated < max_new_tokens:
            # 1. DRAFT: Generate K candidate tokens
            sampling_params = self.fast_loop.get_sampling_params()
            draft_text, draft_time = self.backend.draft_generate(
                full_prompt,
                num_tokens=self.num_draft_tokens,
                temperature=sampling_params["temperature"],
                top_k=sampling_params["top_k"],
                top_p=sampling_params["top_p"],
            )
            self.total_draft_calls += 1

            if not draft_text.strip():
                logger.warning("Draft model returned empty response")
                break

            # 2. VERIFY: Check if target model agrees with draft
            is_accepted, target_text, verify_time = self.backend.target_verify(
                full_prompt, draft_text
            )
            self.total_verify_calls += 1

            # 3. Decide: accept or reject
            if is_accepted:
                self.total_accepted += 1
                # Accept the draft continuation
                full_prompt += draft_text
                generated_text += draft_text
                tokens_generated += len(draft_text.split())
                self.fast_loop.update_from_success(0)
                acceptance_history.append(1)
            else:
                self.total_rejected += 1
                mistakes_this_run += 1
                # Reject — use target's continuation instead
                # Log the mistake
                mistake_record_data = {
                    "draft_predicted_token": draft_text[:50] if draft_text else "",
                    "correct_token": target_text[:50] if target_text else "",
                    "early_exit_confidence": 0.3,  # Simulated
                    "full_model_confidence": 0.9,
                    "confidence_gap": 0.6,
                    "early_exit_layer": 6,
                    "hidden_state_norm": 0.0,
                    "hidden_state_mean": 0.0,
                    "hidden_state_std": 0.0,
                    "prefix_length": len(full_prompt.split()),
                    "draft_confidence": 0.3,
                }

                # Use target's text
                if target_text.strip():
                    full_prompt += target_text
                    generated_text += target_text
                    tokens_generated += len(target_text.split())

                acceptance_history.append(0)

                # Log and learn
                record = self.logger.log_mistake(mistake_record_data)
                self.fast_loop.update_from_mistake(record)
                self.logger.record_verification()

                # Trigger slow loop if enough mistakes
                if self.slow_loop.maybe_train(self.logger):
                    if verbose:
                        logger.info("Slow outer loop triggered!")

            # Progress
            if verbose and tokens_generated % 30 == 0:
                acc_rate = sum(acceptance_history[-50:]) / max(len(acceptance_history[-50:]), 1)
                logger.info(
                    f"Generated {tokens_generated}/{max_new_tokens} tokens "
                    f"(acc_rate={acc_rate:.3f}, mistakes={mistakes_this_run})"
                )

            # Safety
            if tokens_generated >= max_new_tokens:
                break

        elapsed = time.time() - start_time
        self.total_tokens_generated += tokens_generated
        self.generation_times.append(elapsed)

        acc_rate = sum(acceptance_history) / max(len(acceptance_history), 1)

        stats = {
            "mode": "ollama-sd",
            "tokens_generated": tokens_generated,
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_second": round(tokens_generated / max(elapsed, 0.001), 2),
            "draft_calls": self.total_draft_calls,
            "verify_calls": self.total_verify_calls,
            "mistakes_this_run": mistakes_this_run,
            "total_mistakes": self.logger.total_mistakes,
            "acceptance_rate": round(acc_rate, 4),
            "fast_loop_params": self.fast_loop.get_sampling_params(),
        }

        return generated_text.strip(), stats

    def generate_vanilla(
        self,
        prompt: str,
        max_new_tokens: int = 128,
    ) -> Tuple[str, dict]:
        """
        Vanilla generation using only the target model (baseline).
        """
        start = time.time()
        text, _ = self.backend.target_generate_full(prompt, max_new_tokens)
        elapsed = time.time() - start

        token_count = len(text.split())
        stats = {
            "mode": "vanilla",
            "tokens_generated": token_count,
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_second": round(token_count / max(elapsed, 0.001), 2),
        }

        return text.strip(), stats

    def benchmark(self, prompts: List[str], max_tokens: int = 64):
        """Run benchmark: compare vanilla vs SD."""
        results = {"vanilla": [], "ollama-sd": []}

        print(f"\n{'='*60}")
        print(f"BENCHMARK: {len(prompts)} prompts, {max_tokens} tokens each")
        print(f"{'='*60}")

        for mode in ["vanilla", "ollama-sd"]:
            print(f"\n--- Mode: {mode} ---")
            for i, prompt in enumerate(prompts):
                if mode == "vanilla":
                    text, stats = self.generate_vanilla(prompt, max_tokens)
                else:
                    text, stats = self.generate(prompt, max_tokens)

                results[mode].append(stats)
                print(
                    f"  [{i+1}] {prompt[:40]:40s} "
                    f"{stats['tokens_generated']}tok "
                    f"{stats['elapsed_seconds']}s "
                    f"{stats['tokens_per_second']}tok/s"
                )

                # Reset decoder state for fair comparison
                if mode == "ollama-sd":
                    self.total_accepted = 0
                    self.total_rejected = 0

        # Summary
        print(f"\n{'='*60}")
        print(f"SUMMARY")
        print(f"{'='*60}")
        for mode, mode_results in results.items():
            avg_tps = sum(r["tokens_per_second"] for r in mode_results) / len(mode_results)
            avg_tok = sum(r["tokens_generated"] for r in mode_results) / len(mode_results)
            avg_time = sum(r["elapsed_seconds"] for r in mode_results) / len(mode_results)
            print(f"  {mode:15s}: {avg_tok:.0f} tok | {avg_time:.2f}s | {avg_tps:.2f} tok/s")

        if "vanilla" in results and "ollama-sd" in results:
            v_tps = sum(r["tokens_per_second"] for r in results["vanilla"]) / max(len(results["vanilla"]), 1)
            sd_tps = sum(r["tokens_per_second"] for r in results["ollama-sd"]) / max(len(results["ollama-sd"]), 1)
            print(f"\n  Speedup: {sd_tps / max(v_tps, 0.01):.2f}x")
            print(f"  Total mistakes: {self.logger.total_mistakes}")
            print(f"  Acceptance rate: {self.logger.get_acceptance_rate():.3f}")

        return results
