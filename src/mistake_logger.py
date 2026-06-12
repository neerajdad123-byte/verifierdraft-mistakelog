"""
Mistake Logger — the NOVEL component.

Logs structured records whenever the draft model makes a wrong prediction.
These records are stored in a searchable JSONL dataset and analyzed for
patterns (e.g., "draft model always wrong on numbers" or "always wrong
after token type X").

Key features:
- Each rejection creates a rich structured record
- Pattern analyzer identifies systematic weaknesses
- Mistake dataset can be queried and aggregated
- Confidence calibration tracking over time
"""

import json
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
from typing import List, Dict, Optional, Any
import statistics

logger = logging.getLogger(__name__)


class MistakeRecord:
    """
    A structured record of a draft model mistake.
    
    Each record captures:
    - What was predicted vs what was correct
    - How confident both models were
    - The hidden state characteristics at the verification layer
    - Context information for pattern analysis
    """

    def __init__(
        self,
        timestamp: str,
        prefix_text: str,
        draft_predicted_token_id: int,
        draft_predicted_token_str: str,
        correct_token_id: int,
        correct_token_str: str,
        draft_model_confidence: float,
        early_exit_confidence: float,
        full_model_confidence: float,
        confidence_gap: float,
        early_exit_layer: int,
        hidden_state_norm: float,
        hidden_state_mean: float,
        hidden_state_std: float,
        prefix_length: int,
    ):
        self.timestamp = timestamp
        self.prefix_text = prefix_text
        self.draft_predicted_token_id = draft_predicted_token_id
        self.draft_predicted_token_str = draft_predicted_token_str
        self.correct_token_id = correct_token_id
        self.correct_token_str = correct_token_str
        self.draft_model_confidence = draft_model_confidence
        self.early_exit_confidence = early_exit_confidence
        self.full_model_confidence = full_model_confidence
        self.confidence_gap = confidence_gap
        self.early_exit_layer = early_exit_layer
        self.hidden_state_norm = hidden_state_norm
        self.hidden_state_mean = hidden_state_mean
        self.hidden_state_std = hidden_state_std
        self.prefix_length = prefix_length

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "prefix_text": self.prefix_text,
            "draft_predicted_token_id": self.draft_predicted_token_id,
            "draft_predicted_token_str": self.draft_predicted_token_str,
            "correct_token_id": self.correct_token_id,
            "correct_token_str": self.correct_token_str,
            "draft_model_confidence": self.draft_model_confidence,
            "early_exit_confidence": self.early_exit_confidence,
            "full_model_confidence": self.full_model_confidence,
            "confidence_gap": self.confidence_gap,
            "early_exit_layer": self.early_exit_layer,
            "hidden_state_norm": self.hidden_state_norm,
            "hidden_state_mean": self.hidden_state_mean,
            "hidden_state_std": self.hidden_state_std,
            "prefix_length": self.prefix_length,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MistakeRecord":
        return cls(**d)

    def __repr__(self) -> str:
        return (
            f"MistakeRecord(draft='{self.draft_predicted_token_str}' → "
            f"correct='{self.correct_token_str}', "
            f"conf_gap={self.confidence_gap:.3f})"
        )


class MistakeLogger:
    """
    Logs, stores, and analyzes draft model mistakes.

    Maintains:
    - A running in-memory buffer of recent mistakes (for fast inner loop)
    - A persistent JSONL file for all mistakes (for slow outer loop)
    - Pattern analysis for systematic draft model weaknesses
    """

    def __init__(
        self,
        log_dir: str = "data/mistake_logs",
        max_records: int = 10000,
        tokenizer=None,  # For decoding token IDs to strings
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_records = max_records
        self.tokenizer = tokenizer

        # In-memory stores
        self._records: List[MistakeRecord] = []
        self._recent_buffer: List[MistakeRecord] = []  # Last 100 for fast adjustments
        self._max_recent = 100

        # Pattern analysis caches
        self._draft_token_failures: Dict[int, int] = Counter()  # token_id -> fail count
        self._confidence_buckets: Dict[str, int] = Counter()    # confidence bucket -> count
        self._mistake_aggs: Dict[str, Any] = {}

        # Stats
        self.total_mistakes = 0
        self.total_verifications = 0
        self.acceptance_rate_history: List[float] = []

        # Load existing log file
        self._log_path = self.log_dir / "mistakes.jsonl"
        self._load_existing()

    def _load_existing(self):
        """Load existing mistake records from disk."""
        if self._log_path.exists():
            with open(self._log_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            record = MistakeRecord.from_dict(data)
                            self._records.append(record)
                        except (json.JSONDecodeError, TypeError) as e:
                            logger.warning(f"Failed to load record: {e}")
            self.total_mistakes = len(self._records)
            logger.info(f"Loaded {self.total_mistakes} existing mistake records")

    def _get_prefix_text(self, prefix_ids_str: str) -> str:
        """Decode prefix token IDs to text."""
        if self.tokenizer is not None and prefix_ids_str:
            try:
                ids = [int(x) for x in prefix_ids_str.split(",")]
                return self.tokenizer.decode(ids)
            except (ValueError, AttributeError):
                pass
        return prefix_ids_str

    def log_mistake(
        self,
        mistake_data: dict,
    ) -> MistakeRecord:
        """
        Log a draft model mistake.

        Args:
            mistake_data: Dict with keys from EarlyExitVerifier's _create_mistake_record

        Returns:
            The created MistakeRecord
        """
        # Decode token IDs to strings if tokenizer available
        draft_token_str = str(mistake_data.get("draft_predicted_token", ""))
        correct_token_str = str(mistake_data.get("correct_token", ""))
        prefix_text = ""

        if self.tokenizer:
            try:
                draft_id = mistake_data.get("draft_predicted_token", 0)
                correct_id = mistake_data.get("correct_token", 0)
                if isinstance(draft_id, int):
                    draft_token_str = self.tokenizer.decode([draft_id])
                if isinstance(correct_id, int):
                    correct_token_str = self.tokenizer.decode([correct_id])
            except Exception:
                pass

        record = MistakeRecord(
            timestamp=datetime.utcnow().isoformat() + "Z",
            prefix_text=prefix_text,
            draft_predicted_token_id=mistake_data.get("draft_predicted_token", 0),
            draft_predicted_token_str=draft_token_str,
            correct_token_id=mistake_data.get("correct_token", 0),
            correct_token_str=correct_token_str,
            draft_model_confidence=mistake_data.get("draft_confidence", mistake_data.get("early_exit_confidence", 0.0)),
            early_exit_confidence=mistake_data.get("early_exit_confidence", 0.0),
            full_model_confidence=mistake_data.get("full_model_confidence", 0.0),
            confidence_gap=mistake_data.get("confidence_gap", 0.0),
            early_exit_layer=mistake_data.get("early_exit_layer", 6),
            hidden_state_norm=mistake_data.get("hidden_state_norm", 0.0),
            hidden_state_mean=mistake_data.get("hidden_state_mean", 0.0),
            hidden_state_std=mistake_data.get("hidden_state_std", 0.0),
            prefix_length=mistake_data.get("prefix_length", 0),
        )

        # Store in memory
        self._records.append(record)
        self._recent_buffer.append(record)
        if len(self._recent_buffer) > self._max_recent:
            self._recent_buffer = self._recent_buffer[-self._max_recent:]

        self.total_mistakes += 1

        # Update pattern caches
        self._draft_token_failures[record.draft_predicted_token_id] += 1

        # Confidence bucket
        bucket = f"{int(record.early_exit_confidence * 10) * 10}-{int(record.early_exit_confidence * 10) * 10 + 10}%"
        self._confidence_buckets[bucket] += 1

        # Append to log file
        self._append_to_log(record)

        return record

    def _append_to_log(self, record: MistakeRecord):
        """Append a record to the JSONL log file."""
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict()) + "\n")

        # Rotate if too many records
        if len(self._records) > self.max_records * 1.1:
            self._rotate_log()

    def _rotate_log(self):
        """Keep only the most recent max_records."""
        self._records = self._records[-self.max_records:]
        with open(self._log_path, "w", encoding="utf-8") as f:
            for r in self._records:
                f.write(json.dumps(r.to_dict()) + "\n")
        logger.info(f"Rotated mistake log to {len(self._records)} records")

    def get_recent_mistakes(self, n: int = 20) -> List[MistakeRecord]:
        """Get the N most recent mistakes."""
        return self._recent_buffer[-n:]

    def get_pattern_analysis(self) -> dict:
        """
        Analyze mistake patterns to identify systematic draft model weaknesses.

        Returns:
            Dict with pattern analysis results
        """
        if not self._records:
            return {"patterns": [], "total_mistakes": 0}

        # Top failing tokens
        top_failures = self._draft_token_failures.most_common(10)

        # Confidence distribution
        total = sum(self._confidence_buckets.values()) or 1
        confidence_dist = {
            k: round(v / total * 100, 1)
            for k, v in sorted(self._confidence_buckets.items())
        }

        # Average confidence gap
        avg_conf_gap = statistics.mean(
            [r.confidence_gap for r in self._records[-200:]]
        ) if self._records else 0.0

        # Hidden state patterns
        avg_hidden_norm = statistics.mean(
            [r.hidden_state_norm for r in self._records[-200:]]
        ) if self._records else 0.0

        return {
            "total_mistakes": self.total_mistakes,
            "top_failing_tokens": [
                {"token_id": tid, "token_str": self._get_token_str(tid), "count": cnt}
                for tid, cnt in top_failures
            ],
            "confidence_distribution": confidence_dist,
            "avg_confidence_gap": round(avg_conf_gap, 4),
            "avg_hidden_state_norm": round(avg_hidden_norm, 4),
        }

    def _get_token_str(self, token_id: int) -> str:
        """Get string representation of a token ID."""
        if self.tokenizer:
            try:
                return self.tokenizer.decode([token_id])
            except Exception:
                pass
        return f"<{token_id}>"

    def get_acceptance_rate(self, window: int = 100) -> float:
        """
        Calculate acceptance rate over the last N verifications.
        
        Higher acceptance rate = draft model is getting better.
        """
        recent = self._records[-window:] if len(self._records) >= window else self._records
        if not recent:
            return 1.0
        
        # Acceptance rate = 1 - (mistakes / total in window)
        # (This is a simplified metric — real acceptance rate needs total_verifications)
        if self.total_verifications == 0:
            return 1.0
        
        recent_mistakes = len(recent)
        # Estimate: if we have window-sized sample, estimate rate
        if self.total_verifications > 0:
            return 1.0 - (self.total_mistakes / max(self.total_verifications, 1))
        return 1.0

    def record_verification(self, total: int = 1):
        """Record that N verifications happened."""
        self.total_verifications += total
        acceptance = self.get_acceptance_rate()
        self.acceptance_rate_history.append(acceptance)

    def get_stats(self) -> dict:
        """Get comprehensive logger stats."""
        return {
            "total_mistakes": self.total_mistakes,
            "total_verifications": self.total_verifications,
            "current_acceptance_rate": round(self.get_acceptance_rate(), 4),
            "mistakes_in_recent_buffer": len(self._recent_buffer),
            "log_file": str(self._log_path),
        }
