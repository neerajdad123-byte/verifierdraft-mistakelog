#!/usr/bin/env python3
"""
Speculative Decoding 2+3
A system combining:
  2) Mistake logging — when draft model predicts wrong, log WHY 
  3) Early exit verification — verify draft tokens at intermediate layers

Author: Neeraj
"""

__version__ = "0.1.0"
