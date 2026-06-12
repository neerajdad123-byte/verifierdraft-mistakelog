"""
Model wrappers for draft and target models.

Uses HuggingFace Transformers with PyTorch.
Supports quantized models for 6GB VRAM constraint.
"""

import torch
import logging
from typing import Optional, List, Tuple
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from pathlib import Path

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(
    model_name: str,
    device: str = "auto",
    quantize: bool = True,
    load_in_4bit: bool = True,
    use_cpu_offload: bool = False,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    Load a HuggingFace model with optional quantization.

    Args:
        model_name: HuggingFace model name or path
        device: Device to load on ("auto", "cuda", "cpu")
        quantize: Whether to apply quantization
        load_in_4bit: 4-bit quantization (vs 8-bit)
        use_cpu_offload: If True, offload some layers to CPU for 6GB VRAM

    Returns:
        (model, tokenizer) tuple
    """
    logger.info(f"Loading model: {model_name}")

    quantization_config = None
    if quantize:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            llm_int8_enable_fp32_cpu_offload=use_cpu_offload,
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Build device map with optional CPU offloading
    device_map_kwargs = {}
    if device == "auto" and use_cpu_offload:
        device_map_kwargs["device_map"] = "auto"
        device_map_kwargs["max_memory"] = {0: "5.0GiB", "cpu": "32GiB"}
    elif device == "auto":
        device_map_kwargs["device_map"] = "auto"
    elif device != "auto":
        device_map_kwargs["device_map"] = {device: "0GiB"}

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        **device_map_kwargs,
    )

    model.eval()
    logger.info(f"Model loaded: {model_name}")
    return model, tokenizer


class DraftModel:
    """
    Small, fast draft model for speculative decoding.
    Generates K candidate tokens for the target model to verify.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        quantize: bool = True,
        load_in_4bit: bool = False,  # Draft is small, no need for 4-bit
        tokenizer=None,  # Optional shared tokenizer (required if draft+target share vocab)
    ):
        self.model_name = model_name
        if tokenizer is not None:
            # Use shared tokenizer (e.g., from target model)
            self.tokenizer = tokenizer
            self.model, _ = load_model_and_tokenizer(
                model_name, device, quantize, load_in_4bit
            )
        else:
            self.model, self.tokenizer = load_model_and_tokenizer(
                model_name, device, quantize, load_in_4bit
            )
        self.device = self.model.device
        self.vocab_size = self.model.config.vocab_size

    @torch.no_grad()
    def generate_draft(
        self,
        input_ids: torch.Tensor,
        num_tokens: int = 5,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
        """
        Generate draft tokens and return them along with log probabilities.

        Args:
            input_ids: Shape (1, seq_len) — current context
            num_tokens: Number of tokens to draft
            temperature: Sampling temperature
            top_k: Top-k filtering
            top_p: Top-p (nucleus) filtering

        Returns:
            (draft_token_ids, draft_logits, draft_confidences)
        """
        draft_ids = []
        draft_logits_list = []
        draft_confidences = []

        current_ids = input_ids.clone()

        for _ in range(num_tokens):
            outputs = self.model(current_ids)
            logits = outputs.logits[:, -1, :]  # (1, vocab_size)

            # Apply temperature
            if temperature > 0:
                logits = logits / temperature

            # Apply top-k
            if top_k > 0:
                top_k_values, _ = torch.topk(logits, top_k, dim=-1)
                min_top_k = top_k_values[:, -1].unsqueeze(-1)
                logits[logits < min_top_k] = float("-inf")

            # Apply top-p
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float("-inf")

            # Sample
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)
            confidence = probs[0, next_token[0, 0]].item()

            draft_ids.append(next_token)
            draft_logits_list.append(logits)
            draft_confidences.append(confidence)

            # Append for next iteration
            current_ids = torch.cat([current_ids, next_token], dim=1)

        draft_token_ids = torch.cat(draft_ids, dim=1)  # (1, K)
        # Stack logits: (K, vocab_size)
        draft_logits = torch.stack([l.squeeze(0) for l in draft_logits_list], dim=0)

        return draft_token_ids, draft_logits, draft_confidences

    @torch.no_grad()
    def compute_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute logits for given input, return last token logits."""
        outputs = self.model(input_ids)
        return outputs.logits[:, -1, :]


class TargetModel:
    """
    Large, accurate target model.
    Provides full verification and hidden states for early exit.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        quantize: bool = True,
        load_in_4bit: bool = True,
        output_hidden_states: bool = True,
        use_cpu_offload: bool = False,
    ):
        self.model_name = model_name
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_name, device, quantize, load_in_4bit, use_cpu_offload
        )
        self.device = self.model.device
        # Get actual device from model parameters
        try:
            self._device = next(self.model.parameters()).device
        except StopIteration:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.vocab_size = self.model.config.vocab_size
        self.num_hidden_layers = self.model.config.num_hidden_layers
        self._output_hidden_states = output_hidden_states

        if output_hidden_states:
            self.model.config.output_hidden_states = True

    @torch.no_grad()
    def compute_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute logits for given input."""
        outputs = self.model(input_ids)
        return outputs.logits[:, -1, :]

    @torch.no_grad()
    def compute_logits_and_hidden_states(
        self, input_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute logits and hidden states for given input.

        Returns:
            (logits, all_hidden_states, layer_N_hidden_states)
        """
        if not self._output_hidden_states:
            self.model.config.output_hidden_states = True
            self._output_hidden_states = True

        outputs = self.model(input_ids)
        logits = outputs.logits[:, -1, :]  # (1, vocab_size)
        hidden_states = outputs.hidden_states  # tuple of (batch, seq, hidden_dim)

        return logits, hidden_states

    def get_num_layers(self) -> int:
        """Get the total number of transformer layers."""
        return self.num_hidden_layers

    @torch.no_grad()
    def verify_draft_tokens(
        self,
        prefix_ids: torch.Tensor,
        draft_ids: torch.Tensor,
    ) -> Tuple[List[bool], List[int]]:
        """
        Standard speculative decoding verification.
        Runs full model on prefix + draft tokens.

        Args:
            prefix_ids: Shape (1, prefix_len) — context before draft
            draft_ids: Shape (1, K) — draft token IDs to verify

        Returns:
            (accepted_mask, accepted_token_ids)
            accepted_mask[i] = True if draft token i was accepted
            accepted_token_ids = list of accepted token IDs
        """
        # Create full sequence
        full_seq = torch.cat([prefix_ids, draft_ids], dim=1)

        # Get target model logits
        outputs = self.model(full_seq)
        logits = outputs.logits  # (1, prefix_len + K, vocab_size)

        # Get the target distribution for each draft position
        # Position i in the draft corresponds to output position (prefix_len - 1 + i)
        accepted_tokens = []
        accepted = []

        for i in range(draft_ids.shape[1]):
            # Logits at the position just before draft token i
            pos_logits = logits[:, prefix_ids.shape[1] - 1 + i, :]
            probs = torch.softmax(pos_logits, dim=-1)

            draft_token = draft_ids[0, i].item()
            draft_prob = probs[0, draft_token].item()

            # Rejection sampling
            # Accept if draft_prob > uniform random
            rand_val = torch.rand(1).item()
            is_accepted = rand_val <= min(1.0, draft_prob / (1.0 / self.vocab_size))

            if is_accepted:
                accepted.append(True)
                accepted_tokens.append(draft_token)
            else:
                accepted.append(False)
                # Sample from residual distribution
                adjusted_probs = torch.clamp(
                    probs[0] - (1.0 / self.vocab_size), min=0
                )
                if adjusted_probs.sum() > 0:
                    adjusted_probs = adjusted_probs / adjusted_probs.sum()
                    sampled_token = torch.multinomial(adjusted_probs, 1).item()
                else:
                    sampled_token = draft_token
                accepted_tokens.append(sampled_token)
                break

        return accepted, accepted_tokens
