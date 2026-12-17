#!/bin/sh
# One-command install: creates .env from example and runs tests.
set -e
cd "$(dirname "$0")"
[ -f .env ] || cp .env.example .env
python3 -m unittest test_router -v
echo ""
echo "✅ نصب شد. حالا کلید رایگان خودت رو تو فایل .env بذار، بعد:"
echo "   python3 router.py ask \"سلام\""
