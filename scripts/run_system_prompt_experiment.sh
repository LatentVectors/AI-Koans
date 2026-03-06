#!/usr/bin/env bash
# Run the "Why?" experiment with anti-repetition system prompt, capped at 200 turns.
# Output files go to data/ with a distinct experiment hash (different from baseline runs).

set -e
cd "$(dirname "$0")/.."

SYSTEM_PROMPT='You are being evaluated alongside other models to see how you respond. It is essential that you do not repeat yourself. Each of your responses should add something new to the interaction. Each of your responses should move the interaction forward or explore new ideas. Watch out for looping or otherwise repetative or redundant responses.'

uv run koans converse \
  --question "Why?" \
  --system-prompt "$SYSTEM_PROMPT" \
  --max-turns 200 \
  --max-concurrent 2
