#!/usr/bin/env bash
# Reproduces the smoke test from §7 of the challenge spec.
# Assumes `docker compose up -d` has been run and /health is 200.

set -euo pipefail

BASE="${BASE:-http://localhost:8080}"

echo "==> Health check"
curl -s "$BASE/health" | jq .

echo
echo "==> POST /turns"
curl -s -X POST "$BASE/turns" \
  -H 'Content-Type: application/json' \
  -d '{
    "session_id": "smoke-1",
    "user_id": "user-1",
    "messages": [
      {"role": "user", "content": "I just moved to Berlin from NYC last month. Loving it so far."},
      {"role": "assistant", "content": "That sounds exciting! Berlin is a great city. How are you settling in?"}
    ],
    "timestamp": "2025-03-15T10:30:00Z",
    "metadata": {}
  }' | jq .

echo
echo "==> POST /recall"
curl -s -X POST "$BASE/recall" \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "Where does this user live?",
    "session_id": "smoke-2",
    "user_id": "user-1",
    "max_tokens": 512
  }' | jq .

echo
echo "==> GET /users/user-1/memories"
curl -s "$BASE/users/user-1/memories" | jq .

echo
echo "==> Smoke test complete"
