# Architecture: Speculative Decoding 2+3

## Core Innovation: Dual-Loop Mistake Learning + Early Exit Verification

```
┌─────────────────────────────────────────────────────────┐
│                   SPECULATIVE DECODER                    │
│                                                          │
│  ┌──────────┐    draft tokens    ┌──────────────────┐    │
│  │  DRAFT   │ ──────────────────►│  EARLY EXIT      │    │
│  │  MODEL   │                    │  VERIFIER        │    │
│  │ (small)  │◄───────────────── │  (layer N head)   │    │
│  └──────────┘    feedback        └────────┬─────────┘    │
│        ▲                                  │              │
│        │ accept/reject                    │ accept?      │
│        │                                  ▼              │
│        │                           ┌──────────┐         │
│        │◄──────────────────────────│ MISTAKE  │         │
│        │     learn from mistake    │ LOGGER   │         │
│        │                           └────┬─────┘         │
│        │                                │               │
│        │                     ┌──────────▼──────────┐    │
│        │                     │  DUAL LOOP LEARNER  │    │
│        │                     │  fast: immediate    │    │
│        │                     │  slow: batch finetune│    │
│        │                     └─────────────────────┘    │
└─────────────────────────────────────────────────────────┘
```

## System Components

### 1. Draft Model
- Small LM (e.g., 125M-1B params, or a pruned/layer-skipped version)
- Generates K candidate tokens speculatively
- Gets updated by the Dual Loop Learner

### 2. Early Exit Verifier (NOVEL COMPONENT)
- A classification head attached at layer N (e.g., layer 6 of 32) of the target model
- Takes hidden states from layer N and predicts token probabilities
- These are APPROXIMATE logits (lossy verification)
- Configurable confidence threshold for accepting/rejecting draft tokens
- If confidence < threshold, falls back to full model verification

### 3. Mistake Logger (NOVEL COMPONENT)
- Each rejection creates a structured record:
  ```json
  {
    "timestamp": "...",
    "context_tokens": [...],
    "context_length": 87,
    "draft_predicted_token": 4521,
    "correct_token": 8712,
    "draft_confidence": 0.67,
    "early_exit_confidence": 0.31,
    "layer_used": 6,
    "hidden_state_norm": 14.2,
    "predicted_vs_actual_prob_diff": 0.44
  }
  ```
- Aggregates mistakes into searchable dataset
- Pattern analysis: "draft model is always wrong after seeing token type X"
- Confidence calibration tracking

### 4. Dual Loop Learner (NOVEL COMBINATION)
- **Fast Inner Loop**: Immediate n-gram / pattern-based adjustment based on recent mistakes (last 100 tokens). No gradient computation, instant update.
- **Slow Outer Loop**: Periodic mini fine-tuning on accumulated mistake dataset. Runs when 50+ new mistakes accumulated or idle time detected.

### 5. Orchestrator
- Manages the generation loop: draft → verify → accept/reject → log → learn
- Tracks acceptance rate curve over time
- Falls back to full model where needed

## Data Flow

1. User sends prompt
2. Draft model generates K candidate tokens
3. Early Exit Verifier checks candidates at layer N
4. **If all pass**: tokens accepted, continue drafting
5. **If some fail**: 
   a. Rejected tokens → FULL MODEL verifies (fallback)
   b. Mistake record logged with full context
   c. Fast inner loop updates draft behavior immediately
   d. Slow outer loop triggered when batch accumulates
6. Acceptance rate tracked → displayed as curve

## Implementation Plan (MVP in 2 Weeks)

### Week 1: Core Infrastructure
- [ ] llama.cpp / transformers wrapper for draft + target
- [ ] Basic speculative decoding loop (no learning)
- [ ] Early exit verifier head at layer 6

### Week 2: Learning + Metrics
- [ ] Mistake logger with structured records
- [ ] Fast inner loop (pattern-based adjustment)
- [ ] Slow outer loop (mini fine-tuning)
- [ ] Acceptance rate curve visualization
- [ ] Performance benchmarks vs vanilla SD

## Tech Stack
- **Framework**: PyTorch + HuggingFace Transformers
- **Models**: LLaMA-3.2-1B (draft), LLaMA-3-8B (target) or any 2 compatible models
- **Visualization**: matplotlib for acceptance rate curves
- **Logging**: JSONL-structured mistake records
- **Training**: LoRA for slow loop fine-tuning
