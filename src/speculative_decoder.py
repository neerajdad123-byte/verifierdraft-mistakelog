"""
Speculative Decoder — Main orchestrator.

Ties together:
- Draft model (small, fast)
- Target model (large, accurate)
- Early Exit Verifier (verify at intermediate layers)
- Mistake Logger (log structured records of mistakes)
- Dual Loop Learner (fast inner + slow outer learning)
"""

import torch
import logging
import time
from typing import Optional, List, Tuple
from pathlib import Path
import statistics

from .models import DraftModel, TargetModel
from .early_exit_verifier import EarlyExitVerifier
from .mistake_logger import MistakeLogger
from .dual_loop_learner import FastInnerLoop, SlowOuterLoop
from . import config

logger = logging.getLogger(__name__)


class SpeculativeDecoder:
    """
    Main orchestrator for Speculative Decoding 2+3.

    Manages the generation loop:
    draft → verify (early exit) → accept/reject → log mistake → learn
    """

    def __init__(
        self,
        draft_model: DraftModel,
        target_model: TargetModel,
        verifier: EarlyExitVerifier,
        mistake_logger: MistakeLogger,
        fast_inner_loop: FastInnerLoop,
        slow_outer_loop: SlowOuterLoop,
        num_draft_tokens: int = 5,
        device: str = "cuda",
    ):
        self.draft = draft_model
        self.target = target_model
        self.verifier = verifier
        self.logger = mistake_logger
        self.fast_loop = fast_inner_loop
        self.slow_loop = slow_outer_loop
        self.num_draft_tokens = num_draft_tokens
        self.device = device if device else (self.draft.device if self.draft else "cpu")

        # Performance tracking
        self.total_tokens_generated = 0
        self.total_verifications = 0
        self.total_draft_tokens = 0
        self.total_accepted_via_ee = 0
        self.total_accepted_via_full = 0
        self.total_rejected = 0
        self.generation_times: List[float] = []

        logger.info(
            f"SpeculativeDecoder initialized: "
            f"draft={draft_model.model_name}, "
            f"target={target_model.model_name}, "
            f"K={num_draft_tokens}"
        )

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        verbose: bool = False,
    ) -> Tuple[str, dict]:
        """
        Generate text using speculative decoding with early exit verification
        and adaptive learning.

        Args:
            prompt: Input text
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Top-p filtering
            verbose: Print progress

        Returns:
            (generated_text, stats_dict)
        """
        start_time = time.time()

        # Tokenize prompt
        input_ids = self.target.tokenizer(
            prompt, return_tensors="pt"
        ).input_ids.to(self.device)

        generated_ids = input_ids.clone()
        prefix_text = prompt

        tokens_generated = 0
        mistakes_this_run = 0
        verifications_this_run = 0

        while tokens_generated < max_new_tokens:
            # 1. DRAFT: Generate K candidate tokens with draft model
            current_prefix = generated_ids  # (1, seq_len)

            # Get adapted sampling params from fast inner loop
            sampling_params = self.fast_loop.get_sampling_params()
            draft_temp = sampling_params["temperature"]
            draft_top_k = sampling_params["top_k"]
            draft_top_p = sampling_params["top_p"]

            # Draft K tokens
            draft_ids, draft_logits, draft_confidences = self.draft.generate_draft(
                current_prefix,
                num_tokens=self.num_draft_tokens,
                temperature=draft_temp,
                top_k=draft_top_k,
                top_p=draft_top_p,
            )

            if draft_ids.shape[1] == 0:
                break

            # 2. VERIFY: Run early exit verification on draft tokens
            accepted_mask, accepted_tokens, mistakes = self.verifier.verify_draft_tokens(
                current_prefix,
                draft_ids,
            )

            # 3. LOG MISTAKES + UPDATE FAST LOOP
            for m in mistakes:
                record = self.logger.log_mistake(m)
                self.fast_loop.update_from_mistake(record)
                mistakes_this_run += 1

            # Record successes
            for i, is_acc in enumerate(accepted_mask):
                if is_acc and i < draft_ids.shape[1]:
                    self.fast_loop.update_from_success(draft_ids[0, i].item())

            # 4. EXTEND GENERATION
            if accepted_tokens:
                accepted_tensor = torch.tensor(
                    [accepted_tokens], device=self.device
                )
                generated_ids = torch.cat(
                    [generated_ids, accepted_tensor], dim=1
                )
                tokens_generated += len(accepted_tokens)

            verifications_this_run += len(draft_ids[0])

            # Update stats
            self.total_verifications += len(accepted_mask)
            self.total_accepted_via_ee += sum(1 for a in accepted_mask if a)
            self.total_rejected += sum(1 for a in accepted_mask if not a)
            self.total_draft_tokens += draft_ids.shape[1]

            # 5. TRIGGER SLOW LOOP if enough mistakes accumulated
            if self.slow_loop.maybe_train(self.logger):
                if verbose:
                    logger.info("Slow outer loop triggered!")

            # Optional: verbose progress
            if verbose and tokens_generated % 50 == 0:
                acc_rate = self.logger.get_acceptance_rate()
                logger.info(
                    f"Generated {tokens_generated}/{max_new_tokens} tokens "
                    f"(acc_rate={acc_rate:.3f})"
                )

            # Safety: prevent infinite loop
            if tokens_generated >= max_new_tokens:
                break

        elapsed = time.time() - start_time
        generated_text = self.target.tokenizer.decode(
            generated_ids[0, input_ids.shape[1]:],
            skip_special_tokens=True,
        )

        self.total_tokens_generated += tokens_generated
        self.generation_times.append(elapsed)

        stats = {
            "tokens_generated": tokens_generated,
            "elapsed_seconds": round(elapsed, 2),
            "tokens_per_second": round(tokens_generated / max(elapsed, 0.001), 2),
            "total_verifications": verifications_this_run,
            "mistakes_this_run": mistakes_this_run,
            "acceptance_rate": round(self.logger.get_acceptance_rate(), 4),
            "early_exit_stats": self.verifier.get_stats(),
            "fast_loop_stats": self.fast_loop.get_stats(),
            "mistake_logger_stats": self.logger.get_stats(),
        }

        return generated_text, stats

    def get_cumulative_stats(self) -> dict:
        """Get comprehensive cumulative statistics."""
        avg_time = statistics.mean(self.generation_times) if self.generation_times else 0
        return {
            "total_tokens": self.total_tokens_generated,
            "total_generations": len(self.generation_times),
            "avg_time_per_generation": round(avg_time, 2),
            "total_verifications": self.total_verifications,
            "total_accepted_via_ee": self.total_accepted_via_ee,
            "total_rejected": self.total_rejected,
            "early_exit_verifier": self.verifier.get_stats(),
            "mistake_logger": self.logger.get_stats(),
            "fast_inner_loop": self.fast_loop.get_stats(),
            "slow_outer_loop": self.slow_loop.get_stats(),
        }

    def print_stats(self):
        """Print a formatted stats summary."""
        stats = self.get_cumulative_stats()
        print("=" * 60)
        print("SPECULATIVE DECODER 2+3 — STATISTICS")
        print("=" * 60)
        print(f"  Total tokens generated:  {stats['total_tokens']}")
        print(f"  Total generations:       {stats['total_generations']}")
        print(f"  Avg time/gen:            {stats['avg_time_per_generation']}s")
        print(f"  Total verifications:     {stats['total_verifications']}")
        print()
        print("  EARLY EXIT VERIFIER")
        print(f"    Total verifications:   {stats['early_exit_verifier']['total_verifications']}")
        print(f"    Accepted (fast path):  {stats['early_exit_verifier']['early_exit_accepted']}")
        print(f"    Rejected (slow path):  {stats['early_exit_verifier']['early_exit_rejected']}")
        print(f"    Fallback to full:      {stats['early_exit_verifier']['fallback_to_full']}")
        print(f"    Acceptance rate:       {stats['early_exit_verifier'].get('acceptance_rate', 'N/A')}")
        print()
        print("  MISTAKE LOGGER")
        print(f"    Total mistakes logged: {stats['mistake_logger']['total_mistakes']}")
        print(f"    Current acceptance:    {stats['mistake_logger']['current_acceptance_rate']}")
        print()
        print("  DUAL LOOP LEARNER")
        print(f"    Fast loop:            {stats['fast_inner_loop']}")
        print(f"    Slow loop:            {stats['slow_outer_loop']}")
        print("=" * 60)
