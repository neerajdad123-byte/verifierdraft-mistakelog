"""
Configuration for Speculative Decoding 2+3.

Edit this file to change models, paths, hyperparameters, and thresholds.
"""

import os
from pathlib import Path

# ── Project Paths ────────────────────────────────────────────────────
PROJECT_DIR = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = PROJECT_DIR / "data"
LOGS_DIR = DATA_DIR / "mistake_logs"
MODELS_DIR = Path.home() / "AppData" / "Local" / "lm-studio" / "models"
PLOTS_DIR = PROJECT_DIR / "plots"

# Create directories
for d in [DATA_DIR, LOGS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Model Selection ──────────────────────────────────────────────────
# Draft model — must share tokenizer with target model!
DRAFT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # Same tokenizer as target
# Target model — Qwen2.5-3B in 8-bit fits in 6GB VRAM (4.77GB)
TARGET_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
TARGET_LOAD_IN_4BIT = False  # Using 8-bit instead (more compatible)
TARGET_CPU_OFFLOAD = False

# ── Speculative Decoding ─────────────────────────────────────────────
NUM_DRAFT_TOKENS = 5       # K: how many tokens to draft per round
TEMPERATURE = 0.7           # Draft temperature
TOP_K = 40                  # Draft top-k sampling
TOP_P = 0.9                 # Draft top-p sampling

# ── Early Exit Verifier ──────────────────────────────────────────────
EARLY_EXIT_LAYER = 6        # Which layer (0-indexed) to verify at
EARLY_EXIT_CONFIDENCE_THRESHOLD = 0.6  # Min confidence to accept via early exit
FALLBACK_TO_FULL = True     # If early exit rejects, fall back to full model?

# ── Mistake Logger ───────────────────────────────────────────────────
LOG_MISTAKES = True
LOG_FORMAT = "jsonl"        # "jsonl" or "parquet"
LOG_MAX_RECORDS = 10000     # Max records before rotation

# ── Dual Loop Learner ────────────────────────────────────────────────
FAST_INNER_LOOP = True      # Immediate pattern-based adjustment
SLOW_OUTER_LOOP = True      # Periodic fine-tuning
SLOW_LOOP_BATCH_SIZE = 50   # Trigger slow loop after N new mistakes
SLOW_LOOP_LEARNING_RATE = 5e-5
SLOW_LOOP_EPOCHS = 3
SLOW_LOOP_USE_LORA = True   # Use LoRA for memory-efficient fine-tuning
LORA_RANK = 8
LORA_ALPHA = 16

# ── Evaluation ───────────────────────────────────────────────────────
BENCHMARK_PROMPTS = [
    "Write a Python function to merge two sorted lists.",
    "Explain the concept of attention in transformers in simple terms.",
    "Write a short story about a robot learning to paint.",
    "What are the key differences between REST and GraphQL?",
    "Explain quantum computing to a 10-year-old.",
    "Write a bash script to find and delete files older than 30 days.",
    "Compare and contrast supervised and reinforcement learning.",
    "Write a haiku about debugging code.",
    "What is the capital of France? Explain its history briefly.",
    "Write a SQL query to find duplicate emails in a users table.",
]
