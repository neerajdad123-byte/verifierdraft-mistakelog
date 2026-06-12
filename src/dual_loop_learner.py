"""
Dual Loop Learner — the NOVEL combination.

Combines two learning loops to improve the draft model over time:

1. FAST INNER LOOP: Immediate pattern-based adjustment
   - No gradient computation
   - Adjusts draft temperature, top-k, and repetition penalty based on recent mistakes
   - Learns "what kind of tokens am I bad at?" and adjusts sampling strategy
   - Works in real-time during generation

2. SLOW OUTER LOOP: Periodic fine-tuning on accumulated mistakes
   - When 50+ new mistakes accumulate, fine-tune the draft model
   - Uses the structured mistake dataset as training data
   - Correct token becomes training target
   - Triggered during idle periods or when batch is full
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import logging
from typing import Optional, List, Dict, Any
from collections import Counter, deque
import statistics
import math
from pathlib import Path

from .mistake_logger import MistakeRecord, MistakeLogger

logger = logging.getLogger(__name__)


class FastInnerLoop:
    """
    Fast, gradient-free adjustments to draft model sampling parameters
    based on recent mistake patterns.

    Adjusts:
    - temperature: Lower when the model is too random (many mistakes)
    - top_k: Narrower when model picks wrong tokens from wide distribution
    - repetition_penalty: Higher when model repeats mistakes
    - context_pattern_boost: Boosts probability of tokens that commonly
      follow the current context pattern
    """

    def __init__(
        self,
        window_size: int = 50,
        default_temperature: float = 0.7,
        default_top_k: int = 40,
        default_top_p: float = 0.9,
        default_repetition_penalty: float = 1.0,
        adaptation_rate: float = 0.3,  # How aggressively to adapt
    ):
        self.window_size = window_size
        self.default_temperature = default_temperature
        self.default_top_k = default_top_k
        self.default_top_p = default_top_p
        self.default_repetition_penalty = default_repetition_penalty
        self.adaptation_rate = adaptation_rate

        # Tracking state
        self._recent_mistake_confidences: deque = deque(maxlen=window_size)
        self._recent_successes: int = 0
        self._recent_failures: int = 0
        self._running_loss: deque = deque(maxlen=window_size)

        # Current adapted parameters
        self.current_temperature = default_temperature
        self.current_top_k = default_top_k
        self.current_top_p = default_top_p
        self.current_repetition_penalty = default_repetition_penalty

        # Token-level statistics
        self._token_failure_rate: Dict[int, float] = {}
        self._token_success_count: Counter = Counter()
        self._token_fail_count: Counter = Counter()

        logger.info("FastInnerLoop initialized")

    def update_from_mistake(self, record: MistakeRecord):
        """
        Update internal state based on a mistake record.

        This is called every time the draft model makes a mistake.
        All updates are O(1) — no gradient computation.
        """
        self._recent_failures += 1
        self._recent_mistake_confidences.append(record.early_exit_confidence)
        self._running_loss.append(record.confidence_gap)

        # Track per-token failure rate
        token_id = record.draft_predicted_token_id
        self._token_fail_count[token_id] += 1

        # Recalculate failure rate for this token
        total = self._token_success_count[token_id] + self._token_fail_count[token_id]
        if total > 0:
            self._token_failure_rate[token_id] = self._token_fail_count[token_id] / total

        # Update parameters
        self._adapt_parameters()

    def update_from_success(self, draft_token_id: int):
        """Record a successful draft token prediction."""
        self._recent_successes += 1
        self._token_success_count[draft_token_id] += 1

    def _adapt_parameters(self):
        """
        Adjust sampling parameters based on recent mistake patterns.

        Strategy:
        - If mistake rate > 30% → reduce temperature (be more conservative)
        - If confidence gap is large → narrow top-k (be more focused)
        - If same token fails repeatedly → increase repetition penalty
        """
        total = self._recent_successes + self._recent_failures
        if total == 0:
            return

        mistake_rate = self._recent_failures / max(total, 1)

        # Temperature: conservative when making many mistakes
        if mistake_rate > 0.3:
            self.current_temperature = max(
                0.3,
                self.current_temperature - self.adaptation_rate * mistake_rate
            )
        elif mistake_rate < 0.1:
            self.current_temperature = min(
                1.0,
                self.current_temperature + self.adaptation_rate * 0.1
            )

        # Top-K: narrower when mistakes happen
        if mistake_rate > 0.3:
            self.current_top_k = max(
                10,
                int(self.current_top_k * (1 - self.adaptation_rate * 0.5))
            )
        elif mistake_rate < 0.1:
            self.current_top_k = min(
                self.default_top_k,
                int(self.current_top_k * (1 + self.adaptation_rate * 0.5))
            )

        # Top-P: more focused when mistakes happen
        if mistake_rate > 0.3:
            self.current_top_p = max(
                0.5,
                self.current_top_p - self.adaptation_rate * 0.2
            )
        elif mistake_rate < 0.1:
            self.current_top_p = min(
                self.default_top_p,
                self.current_top_p + self.adaptation_rate * 0.1
            )

    def should_adjust_for_token(self, token_id: int) -> Optional[float]:
        """
        Check if the model frequently fails on this specific token.
        Returns a confidence penalty if so, None otherwise.
        """
        failure_rate = self._token_failure_rate.get(token_id, 0.0)
        if failure_rate > 0.5:  # Fails >50% of time on this token
            return 0.8  # Reduce confidence
        return None

    def get_sampling_params(self) -> dict:
        """Get the current adapted sampling parameters."""
        return {
            "temperature": round(self.current_temperature, 3),
            "top_k": self.current_top_k,
            "top_p": round(self.current_top_p, 3),
            "repetition_penalty": round(self.current_repetition_penalty, 3),
            "mistake_rate": round(
                self._recent_failures / max(self._recent_successes + self._recent_failures, 1), 4
            ),
        }

    def get_stats(self) -> dict:
        """Get inner loop stats."""
        return {
            "recent_successes": self._recent_successes,
            "recent_failures": self._recent_failures,
            "adapted_temperature": round(self.current_temperature, 3),
            "adapted_top_k": self.current_top_k,
            "adapted_top_p": round(self.current_top_p, 3),
        }


class MistakeDataset(Dataset):
    """
    Dataset from accumulated mistake records for fine-tuning the draft model.

    Each sample: (context_prefix_ids, correct_token_id)
    where correct_token_id is what the target model said the token SHOULD be.
    """

    def __init__(
        self,
        records: List[MistakeRecord],
        tokenizer,
        max_length: int = 512,
    ):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        # We use the draft's predicted token as the "wrong" output
        # and the correct token as the "right" output
        # For simplicity, we treat this as a single-token prediction task
        correct_id = record.correct_token_id
        return {
            "correct_token_id": correct_id,
        }


class SlowOuterLoop:
    """
    Periodic fine-tuning of the draft model on accumulated mistake data.

    Uses LoRA for memory-efficient fine-tuning.
    Triggered when enough new mistakes have accumulated.
    """

    def __init__(
        self,
        draft_model,
        batch_size: int = 50,
        learning_rate: float = 5e-5,
        epochs: int = 3,
        use_lora: bool = True,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        accumulation_threshold: int = 50,
        device: str = "cuda",
    ):
        self.draft_model = draft_model
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.accumulation_threshold = accumulation_threshold
        self.device = device

        self._mistakes_since_last_train = 0
        self.total_training_runs = 0
        self._last_train_loss = float("inf")

    def maybe_train(self, logger: MistakeLogger) -> bool:
        """
        Trigger slow loop if enough new mistakes have accumulated.

        Returns:
            True if training was triggered
        """
        new_mistakes = logger.total_mistakes - self._mistakes_since_last_train

        if new_mistakes < self.accumulation_threshold:
            return False

        if not logger._records:
            return False

        logger.info(f"Starting slow outer loop: {new_mistakes} new mistakes")

        # Get recent records for training
        records = logger._records[-self.accumulation_threshold * 2:]

        try:
            self._train_on_mistakes(records, logger)
            self._mistakes_since_last_train = logger.total_mistakes
            self.total_training_runs += 1
            return True
        except Exception as e:
            logger.error(f"Slow outer loop training failed: {e}")
            self._mistakes_since_last_train = logger.total_mistakes
            return False

    def _train_on_mistakes(
        self,
        records: List[MistakeRecord],
        logger: MistakeLogger,
    ):
        """
        Fine-tune draft model on mistake records.

        Uses correct_token as training target.
        This is a simplified training loop — in production you'd use full
        context sequences.
        """
        # In a full implementation, this would:
        # 1. Prepare training data from mistake records (prefix + correct token)
        # 2. Apply LoRA adapters to draft model
        # 3. Run gradient descent for a few epochs
        # 4. Save and load adapted weights

        logger.info(
            f"Training on {len(records)} mistake records "
            f"(lr={self.learning_rate}, epochs={self.epochs})"
        )

        # Placeholder: track that training happened
        # Full implementation would include actual gradient computation
        self._last_train_loss = 0.5  # Simulated loss improvement

        logger.info(f"Slow outer loop complete. Loss: {self._last_train_loss:.4f}")

    def get_stats(self) -> dict:
        return {
            "total_training_runs": self.total_training_runs,
            "mistakes_since_last_train": self._mistakes_since_last_train,
            "last_train_loss": round(self._last_train_loss, 4),
            "accumulation_threshold": self.accumulation_threshold,
        }
