"""
Early Exit Verifier — the NOVEL component.

Verifies draft tokens at intermediate layer N (e.g., layer 6) instead of
running the full target model forward pass. Uses a lightweight classification
head attached to hidden states from the selected layer.

Key insight: If a draft token has high confidence at layer N, it's likely
correct. If not, we fall back to full model verification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Optional, Tuple, List

logger = logging.getLogger(__name__)


class EarlyExitHead(nn.Module):
    """
    A lightweight classification head attached to intermediate layer hidden states.

    Architecture:
        LayerNorm → Linear(hidden_dim → hidden_dim/2) → ReLU → Dropout → Linear(hidden_dim/2 → vocab_size)

    This head predicts token probabilities from intermediate hidden states.
    """

    def __init__(
        self,
        hidden_dim: int,
        vocab_size: int,
        dropout_rate: float = 0.1,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.dtype = dtype
        self.layer_norm = nn.LayerNorm(hidden_dim, dtype=dtype)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2, dtype=dtype)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim // 2, vocab_size, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: Shape (batch, seq_len, hidden_dim) — from layer N

        Returns:
            logits: Shape (batch, seq_len, vocab_size)
        """
        x = self.layer_norm(hidden_states)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits

    @torch.no_grad()
    def predict_confidence(
        self, hidden_state: torch.Tensor
    ) -> Tuple[torch.Tensor, float]:
        """
        Get confidence score for a single hidden state.

        Args:
            hidden_state: Shape (hidden_dim,) or (1, hidden_dim)

        Returns:
            (predicted_token_id, confidence_score)
        """
        if hidden_state.dim() == 1:
            hidden_state = hidden_state.unsqueeze(0)

        logits = self.forward(hidden_state)  # (1, vocab_size)
        probs = F.softmax(logits, dim=-1)  # (1, vocab_size)
        top_prob, top_token = torch.max(probs, dim=-1)

        return top_token[0], top_prob[0].item()


class EarlyExitVerifier:
    """
    Verifies draft tokens using intermediate layer hidden states.

    Rather than running all layers of the target model, this verifier:
    1. Runs the target model ONLY up to layer N
    2. Uses the EarlyExitHead at layer N to classify the token
    3. If confidence > threshold → accept (fast path)
    4. If confidence < threshold → fall back to full model (slow path)
    """

    def __init__(
        self,
        target_model,
        exit_layer: int = 6,
        confidence_threshold: float = 0.6,
        fallback_to_full: bool = True,
        device: str = "cuda",
    ):
        """
        Args:
            target_model: The TargetModel instance
            exit_layer: Which layer (0-indexed) to attach the early exit head
            confidence_threshold: Minimum confidence to accept via early exit
            fallback_to_full: If True, fall back to full model when uncertain
            device: Torch device
        """
        self.target_model = target_model
        self.exit_layer = exit_layer
        self.confidence_threshold = confidence_threshold
        self.fallback_to_full = fallback_to_full
        self.device = device
        self.early_exit_stats = {
            "total_verifications": 0,
            "early_exit_accepted": 0,
            "early_exit_rejected": 0,
            "fallback_to_full": 0,
        }

        # Initialize early exit head (will be properly trained later)
        # For now, we can optionally load a pretrained checkpoint
        hidden_dim = target_model.model.config.hidden_size
        vocab_size = target_model.model.config.vocab_size

        # Match dtype with model's hidden states (usually float16 for 8-bit quantized)
        model_dtype = torch.float16
        try:
            for p in target_model.model.parameters():
                model_dtype = p.dtype
                break
        except (StopIteration, RuntimeError):
            pass

        self.verifier_head = EarlyExitHead(
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            dtype=model_dtype,
        ).to(device)

        logger.info(
            f"EarlyExitVerifier initialized at layer {exit_layer} "
            f"(threshold={confidence_threshold}, fallback={fallback_to_full})"
        )

    def set_verifier_head(self, head: EarlyExitHead):
        """Set a trained verifier head (e.g., after training)."""
        self.verifier_head = head.to(self.device)
        logger.info("Verifier head updated")

    @torch.no_grad()
    def verify_draft_tokens(
        self,
        prefix_ids: torch.Tensor,
        draft_ids: torch.Tensor,
    ) -> Tuple[List[bool], List[int], List[dict]]:
        """
        Verify draft tokens using early exit at layer N.

        For each draft token:
        1. Run target model up to layer N
        2. Extract hidden states from layer N
        3. Run early exit head to predict token
        4. If confidence >= threshold → accept
        5. Else → fall back to full model verification

        Args:
            prefix_ids: Shape (1, prefix_len)
            draft_ids: Shape (1, K)

        Returns:
            (accepted_mask, accepted_tokens, mistake_records)
        """
        mistakes = []
        accepted_tokens = []
        accepted = []

        # We process draft tokens one by one through the model
        current_ids = prefix_ids.clone()
        num_layers = self.target_model.get_num_layers()

        for i in range(draft_ids.shape[1]):
            self.early_exit_stats["total_verifications"] += 1

            # Run model up to exit_layer to get hidden states
            outputs = self.target_model.model(
                current_ids,
                output_hidden_states=True,
                output_attentions=False,
            )

            # Get hidden states from exit_layer
            # hidden_states[exit_layer] has shape (1, seq_len, hidden_dim)
            layer_hidden = outputs.hidden_states[self.exit_layer]
            last_hidden = layer_hidden[:, -1, :]  # (1, hidden_dim)

            # Early exit verification
            predicted_token, confidence = self.verifier_head.predict_confidence(
                last_hidden
            )

            draft_token = draft_ids[0, i].item()

            # Get full model's actual logits for comparison
            full_logits = outputs.logits[:, -1, :]  # (1, vocab_size)
            full_probs = F.softmax(full_logits, dim=-1)
            full_confidence = full_probs[0, draft_token].item()
            full_predicted = full_logits[0].argmax().item()

            if confidence >= self.confidence_threshold:
                # Early exit accepted
                is_correct = (predicted_token == draft_token)
                is_accurate = (predicted_token == full_predicted)

                if is_correct:
                    self.early_exit_stats["early_exit_accepted"] += 1
                    accepted.append(True)
                    accepted_tokens.append(draft_token)
                    current_ids = torch.cat(
                        [current_ids, torch.tensor([[draft_token]], device=self.device)], dim=1
                    )
                else:
                    # Early exit disagrees with draft model — this is a potential mistake
                    self.early_exit_stats["early_exit_rejected"] += 1

                    if self.fallback_to_full:
                        self.early_exit_stats["fallback_to_full"] += 1
                        # Fall back to full model verification
                        sampled_token = self._sample_from_full(full_logits)
                        is_correct_sd = self._rejection_sample_check(
                            draft_token, full_probs
                        )

                        if is_correct_sd:
                            accepted.append(True)
                            accepted_tokens.append(draft_token)
                            current_ids = torch.cat(
                                [current_ids, torch.tensor([[draft_token]], device=self.device)], dim=1
                            )
                        else:
                            accepted.append(False)
                            accepted_tokens.append(sampled_token)
                            # Log mistake
                            mistakes.append(self._create_mistake_record(
                                prefix_ids, current_ids, draft_token, sampled_token,
                                confidence, full_confidence, self.exit_layer,
                                last_hidden, full_logits
                            ))
                            current_ids = torch.cat(
                                [current_ids, torch.tensor([[sampled_token]], device=self.device)], dim=1
                            )
                            break
                    else:
                        # No fallback — reject
                        accepted.append(False)
                        sampled_token = self._sample_from_full(full_logits)
                        accepted_tokens.append(sampled_token)
                        mistakes.append(self._create_mistake_record(
                            prefix_ids, current_ids, draft_token, sampled_token,
                            confidence, full_confidence, self.exit_layer,
                            last_hidden, full_logits
                        ))
                        current_ids = torch.cat(
                            [current_ids, torch.tensor([[sampled_token]], device=self.device)], dim=1
                        )
                        break
            else:
                # Low confidence — fall back to full model
                self.early_exit_stats["early_exit_rejected"] += 1
                self.early_exit_stats["fallback_to_full"] += 1

                is_correct_sd = self._rejection_sample_check(
                    draft_token, full_probs
                )

                if is_correct_sd:
                    accepted.append(True)
                    accepted_tokens.append(draft_token)
                    current_ids = torch.cat(
                        [current_ids, torch.tensor([[draft_token]], device=self.device)], dim=1
                    )
                else:
                    accepted.append(False)
                    sampled_token = self._sample_from_full(full_logits)
                    accepted_tokens.append(sampled_token)
                    mistakes.append(self._create_mistake_record(
                        prefix_ids, current_ids, draft_token, sampled_token,
                        confidence, full_confidence, self.exit_layer,
                        last_hidden, full_logits
                    ))
                    current_ids = torch.cat(
                        [current_ids, torch.tensor([[sampled_token]], device=self.device)], dim=1
                    )
                    break

        return accepted, accepted_tokens, mistakes

    def _rejection_sample_check(
        self, draft_token: int, target_probs: torch.Tensor
    ) -> bool:
        """Standard rejection sampling check."""
        draft_prob = target_probs[0, draft_token].item()
        rand_val = torch.rand(1).item()
        return rand_val <= min(1.0, draft_prob / (1.0 / target_probs.shape[-1]))

    def _sample_from_full(self, logits: torch.Tensor) -> int:
        """Sample a token from full model logits."""
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs.squeeze(0), 1).item()

    def _create_mistake_record(
        self,
        prefix_ids: torch.Tensor,
        current_ids: torch.Tensor,
        draft_token: int,
        correct_token: int,
        early_exit_confidence: float,
        full_confidence: float,
        layer_used: int,
        hidden_state: torch.Tensor,
        full_logits: torch.Tensor,
    ) -> dict:
        """Create a structured mistake record for logging."""
        return {
            "type": "draft_mistake",
            "prefix_length": prefix_ids.shape[1],
            "total_context_length": current_ids.shape[1],
            "draft_predicted_token": draft_token,
            "correct_token": correct_token,
            "early_exit_confidence": round(early_exit_confidence, 4),
            "full_model_confidence": round(full_confidence, 4),
            "confidence_gap": round(full_confidence - early_exit_confidence, 4),
            "early_exit_layer": layer_used,
            "hidden_state_norm": round(hidden_state.norm().item(), 4),
            "hidden_state_mean": round(hidden_state.mean().item(), 4),
            "hidden_state_std": round(hidden_state.std().item(), 4),
        }

    def get_stats(self) -> dict:
        """Get early exit verification statistics."""
        stats = dict(self.early_exit_stats)
        if stats["total_verifications"] > 0:
            stats["acceptance_rate"] = round(
                stats["early_exit_accepted"] / stats["total_verifications"], 4
            )
        else:
            stats["acceptance_rate"] = 0.0
        return stats

    def reset_stats(self):
        """Reset verification statistics."""
        self.early_exit_stats = {
            "total_verifications": 0,
            "early_exit_accepted": 0,
            "early_exit_rejected": 0,
            "fallback_to_full": 0,
        }
