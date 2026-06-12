# Idea 2 + 3: Speculative Decoding with Mistake Logging + Early Exit Verification

**Goal:** Build a speculative decoding system that:
1. **Logs mistakes** — when the draft model predicts wrong, log WHY it was wrong
2. **Shows increasing acceptance rate curve** — the system learns from mistakes over time
3. **Early exit verification** — after N layers (e.g., layer 6), verify draft tokens early instead of running the full model
4. **Runs on consumer hardware** — measurable speedup, publishable metrics

**Why this gets you an internship:** Real ML contribution (not a wrapper), publishable metrics, solves a known unsolved problem (speculative decoding ceiling at 3-4x acceptance rate). Companies like Together AI, Fireworks, NVIDIA all care about this.

**Status:** 🚧 Research phase — verifying if this idea already exists.
