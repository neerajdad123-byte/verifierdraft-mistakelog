# Build Plan: Idea 2+3 — Speculative Decoding with Mistake Learning + Early Exit

## Goal
Build a working system in 2 weeks that demonstrates:
1. Speculative decoding with a draft + target model
2. Early exit verification at intermediate layers (layer 6)
3. Structured mistake logging with searchable records
4. Dual-loop learning (fast pattern-based + slow fine-tuning)
5. Increasing acceptance rate curve

## Phase 1: Environment & Basics (Day 1)
- [ ] Set up Python environment with PyTorch + transformers
- [ ] Install llama.cpp or use HuggingFace for model loading
- [ ] Load draft model (tiny: SmolLM-135M or LLaMA-3.2-1B)
- [ ] Load target model (medium: LLaMA-3-8B or Qwen-2.5-7B)
- [ ] Verify both models generate independently

## Phase 2: Basic Speculative Decoding (Day 2-3)
- [ ] Implement vanilla speculative decoding loop
- [ ] Draft model generates K=5 candidates
- [ ] Target model verifies with full forward pass
- [ ] Rejection sampling for accepted tokens
- [ ] Benchmark: tokens/sec vs vanilla generation

## Phase 3: Early Exit Verifier (Day 4-6)
- [ ] Extract hidden states from layer 6 of target model
- [ ] Train/setup classification head at layer 6 for token prediction
- [ ] Implement confidence threshold for accept/reject decisions
- [ ] When early exit confidence < threshold → fallback to full model
- [ ] Benchmark: speed vs accuracy tradeoff at different thresholds

## Phase 4: Mistake Logger (Day 7-8)
- [ ] Structured JSONL logging for each rejection
- [ ] Fields: context, predicted token, correct token, confidence, hidden state stats
- [ ] Pattern analyzer: "what does the draft model suck at?"
- [ ] Mistake dataset viewer / query tool

## Phase 5: Dual Loop Learning (Day 9-11)
- [ ] Fast inner loop: pattern-based contextual adjustment
  - Track recent rejection patterns
  - Adjust draft temperature / top-k dynamically
  - Works instantly, no gradient computation
- [ ] Slow outer loop: periodic LoRA fine-tuning
  - When 50+ new mistakes → fine-tune draft on correct completions
  - Use accumulated mistake dataset as training data
  - Trigger during idle periods

## Phase 6: Metrics & Demo (Day 12-14)
- [ ] Real-time acceptance rate curve plotting
- [ ] Compare: vanilla SD vs SD + early exit vs SD + early exit + learning
- [ ] Generate demo video / notebook
- [ ] Write README with results
- [ ] Prepare internship pitch

## Milestones

| Day | Milestone | Deliverable |
|-----|-----------|-------------|
| 3 | Basic SD working | `python run.py --mode vanilla-sd` → 2x speedup |
| 6 | Early exit verifier | `python run.py --mode early-exit` → 3x speedup (lossy) |
| 8 | Mistake logger working | Structured JSONL output, queryable |
| 11 | Dual-loop learning | Acceptance rate curve goes UP over time 📈 |
| 14 | Demo ready | Notebook + benchmarks + README |

## Success Metrics
- **Tokens/sec**: Compare vanilla, SD, SD + early exit, SD + early exit + learning
- **Acceptance rate**: Should increase from baseline to +15-20% after learning
- **Mistake reduction**: Number of rejections per 1000 tokens should decrease
- **Speedup**: Target 2-4x over vanilla generation
