# Research Findings: Speculative Decoding + Mistake Logging + Early Exit Verification

## Date: May 15, 2026
## Researcher: Hermes Agent (Parallel Research)

---

## QUICK VERDICT: Does your idea exist yet?

| Component | Exists? | Details |
|-----------|---------|---------|
| **Standard Speculative Decoding** | ✅ Yes | EAGLE-2, Medusa, Lookahead, vanilla SD |
| **Mistake Logging / Online Adaptive Draft** | ⚠️ PARTIALLY | 5+ papers exist (OSD, OnlineSpec, DVI, TTS, TIDE) but NONE do structured "why was draft wrong?" logging |
| **Early Exit Verification** | ❌ NO | No existing paper uses early-exit classifiers as VERIFIERS for draft tokens |
| **Combined (2+3) System** | ❌ NO | Your specific combo is novel |

---

## RESEARCH AREA 1: Mistake Logging / Adaptive Draft Models

### Papers that EXIST (closest to your idea)

| Paper | What They Do | Missing (Your Novelty) |
|-------|-------------|----------------------|
| **Online Speculative Decoding** (2310.07177) | Continuously updates draft model via knowledge distillation on user queries. Shows acceptance rate increase from 0.1 → 0.65. | No structured "mistake record" logging. Uses rejection signal only as training gradient, not as logged data point. |
| **When Drafts Evolve / OnlineSpec** (2603.12617) | Online learning with optimistic gradients. 24% speedup. | Same — no structured mistake database with context analysis. |
| **Draft-Verify-Improve / DVI** (2510.05421) | Converts accept/reject decisions into supervision signals. 2.16x speedup. | Logging is implicit (training loss), not explicit (searchable dataset of mistakes). |
| **Test-Time Speculation / TTS** (2605.09329) | Online distillation at test time. 72% acceptance length improvement. | Shows increasing acceptance rate, but no confidence-calibrated mistake analysis. |
| **TIDE** (2602.05145) | Self-improving draft engine reusing hidden states. 1.15x improvement. | No separation of fast inner loop + slow outer loop. |
| **Learning to Draft / LTD** (2603.01639, ICLR 2026) | RL for draft/verify coordination. 4.32x speedup. | RL-based, not explicit logging + pattern recognition. |
| **BanditSpec** (2505.15141) | Training-free MAB for hyperparameter selection. | Adaptive hyperparams, NOT adaptive draft model itself. |

### Your Novelty Gap:
- **None** of these papers log structured "mistake records" (context, predicted token, correct token, hidden states, confidence scores) for analysis
- **None** create an explicit dataset of draft mistakes with metadata
- **None** do confidence-calibrated mistake analysis ("always wrong on numbers" / "wrong after certain tokens")
- **None** separate fast inner loop (immediate contextual adjustment) from slow outer loop (periodic fine-tuning)

---

## RESEARCH AREA 2: Early Exit Verification

### Does any paper combine Early Exit + Speculative Decoding?

| Paper | What They Do | Your Difference |
|-------|-------------|----------------|
| **SpecTr** (2304.01223) | Early termination in DRAFT phase — stops drafting if confidence drops. | Still runs FULL target model for verification. |
| **LayerSkip** (2404.16710, Meta) | Uses early-exit for DRAFTING (early layers generate draft), then FULL model verifies. | You want early-exit for VERIFICATION, not drafting. |
| **Self-Speculative Decoding** (2311.05771) | Drops layers for draft pass, full model verifies. | Same — full model verification. |
| **DeeBERT / PABEE / BERxiT** (2020-21) | Early exiting for classification, not generation. | Different domain entirely. |

### Verdict: NOVEL
**No existing paper proposes using early-exit classifiers at intermediate layers as a VERIFICATION mechanism for draft tokens.** All existing work uses FULL target model forward pass for verification.

### Key Challenge:
- Standard SD's lossless guarantee requires EXACT target model logits
- Early-exit verifier gives APPROXIMATE logits → lossy acceleration
- Tradeoff: speed vs quality — acceptable in many use cases

---

## YOUR DIFFERENTIATOR: Dual-Loop Mistake Learning + Early Exit

Your combined idea (2+3) is genuinely novel:

1. **Structured Mistake Database** → logs WHY draft predictions fail with full context, hidden states, confidence
2. **Early Exit Verification** → verifies draft tokens at intermediate layer N instead of full pass
3. **Dual Loop Learning** → fast inner loop (immediate adjustment), slow outer loop (periodic fine-tuning)
4. **Acceptance Rate Curve** → demonstrably increases over time within a session

---

## Key Papers to Read (Links)

1. Online Speculative Decoding: https://arxiv.org/abs/2310.07177
2. OnlineSpec / When Drafts Evolve: https://arxiv.org/abs/2603.12617
3. Draft-Verify-Improve (DVI): https://arxiv.org/abs/2510.05421
4. Test-Time Speculation (TTS): https://arxiv.org/abs/2605.09329
5. TIDE: https://arxiv.org/abs/2602.05145
6. Learning to Draft (ICLR 2026): https://arxiv.org/abs/2603.01639
7. LayerSkip (Meta): https://arxiv.org/abs/2404.16710
8. Self-Speculative Decoding: https://arxiv.org/abs/2311.05771
9. SpecTr: https://arxiv.org/abs/2304.01223
10. Original Speculative Decoding: https://arxiv.org/abs/2211.17192

## GitHub Repos to Reference

- Online Speculative Decoding: https://github.com/LiuXiaoxuanPKU/OSD
- Learning to Draft: https://github.com/zhzihao/Learning-to-Draft
- FastGRPO: https://github.com/yedaotian9/GRPO_speculative
- LayerSkip (Meta): https://github.com/facebookresearch/LayerSkip
- Medusa: https://github.com/FasterDecoding/Medusa
- Self-Speculative Decoding: https://github.com/horseee/self-speculative-decoding
