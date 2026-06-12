#!/usr/bin/env python3
"""
Tests for Speculative Decoding 2+3.
Run with: python -m pytest tests/ -v
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pytest


class TestDraftModel:
    def test_draft_generation(self):
        """Test that draft model generates tokens."""
        from src.models import DraftModel
        draft = DraftModel("TinyLlama/TinyLlama-1.1B-Chat-v1.0", quantize=False)
        input_ids = torch.tensor([[1, 456, 789]]).to(draft.device)
        draft_ids, logits, confs = draft.generate_draft(input_ids, num_tokens=5)
        assert draft_ids.shape == (1, 5), f"Expected (1,5), got {draft_ids.shape}"
        assert len(confs) == 5
        assert all(0 <= c <= 1 for c in confs)


class TestEarlyExitHead:
    def test_forward_shape(self):
        """Test early exit head produces correct shapes."""
        from src.early_exit_verifier import EarlyExitHead
        head = EarlyExitHead(hidden_dim=2048, vocab_size=32000)
        batch = torch.randn(2, 10, 2048)
        logits = head(batch)
        assert logits.shape == (2, 10, 32000)

    def test_predict_confidence(self):
        """Test confidence prediction."""
        from src.early_exit_verifier import EarlyExitHead
        head = EarlyExitHead(hidden_dim=64, vocab_size=1000)
        hidden = torch.randn(64)
        token_id, conf = head.predict_confidence(hidden)
        assert isinstance(token_id, torch.Tensor)
        assert 0 <= conf <= 1


class TestMistakeLogger:
    def test_log_and_retrieve(self):
        """Test that mistakes are logged and retrievable."""
        from src.mistake_logger import MistakeLogger
        import tempfile
        
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = MistakeLogger(log_dir=tmpdir)
            
            mistake = {
                "draft_predicted_token": 123,
                "correct_token": 456,
                "early_exit_confidence": 0.3,
                "full_model_confidence": 0.9,
                "confidence_gap": 0.6,
                "early_exit_layer": 6,
                "hidden_state_norm": 12.5,
                "hidden_state_mean": 0.02,
                "hidden_state_std": 1.1,
                "prefix_length": 50,
            }
            
            record = logger.log_mistake(mistake)
            assert record.draft_predicted_token_id == 123
            assert record.correct_token_id == 456
            assert logger.total_mistakes == 1
            
            pattern = logger.get_pattern_analysis()
            assert pattern["total_mistakes"] == 1


class TestFastInnerLoop:
    def test_parameter_adaptation(self):
        """Test that fast loop adapts parameters after mistakes."""
        from src.dual_loop_learner import FastInnerLoop
        from src.mistake_logger import MistakeRecord
        
        loop = FastInnerLoop(adaptation_rate=0.5)
        initial_temp = loop.current_temperature
        
        # Simulate many mistakes
        import datetime
        for _ in range(20):
            record = MistakeRecord(
                timestamp=datetime.datetime.utcnow().isoformat() + "Z",
                prefix_text="test",
                draft_predicted_token_id=100,
                draft_predicted_token_str="test",
                correct_token_id=200,
                correct_token_str="test2",
                draft_model_confidence=0.5,
                early_exit_confidence=0.3,
                full_model_confidence=0.9,
                confidence_gap=0.6,
                early_exit_layer=6,
                hidden_state_norm=10.0,
                hidden_state_mean=0.0,
                hidden_state_std=1.0,
                prefix_length=10,
            )
            loop.update_from_mistake(record)
        
        # Temperature should have decreased
        assert loop.current_temperature < initial_temp, "Temperature should decrease after mistakes"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
