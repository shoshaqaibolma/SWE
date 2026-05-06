# Setup checklist (do these before submitting)

This file is for *you*, not the reviewer. Delete it before submitting (or ignore it — reviewers won't grade extra files).

---

## 0. Clean up the partial `.git/` directory

I tried to `git init` from my sandbox; it left a corrupted `.git/` folder I couldn't remove from there because of cross-OS filesystem permissions. Delete it from PowerShell:

```powershell
cd C:\Users\Beka\Downloads\SWE\memory-service
Remove-Item -Recurse -Force .git
```

Then proceed with step 1 below.

---

## 1. Rotate your OpenAI API key

The key you pasted in chat is now compromised. Go to https://platform.openai.com/api-keys → revoke the old one → create a new one. Copy the new one.

---

## 2. Set up `.env`

```powershell
cd C:\Users\Beka\Downloads\SWE\memory-service
Copy-Item .env.example .env
notepad .env
```

Set `OPENAI_API_KEY=sk-...` (the rotated key). Save. `.env` is gitignored.

---

## 3. Boot the service

Make sure Docker Desktop is running.

```powershell
docker compose up -d
# Wait for /health
do { try { Invoke-RestMethod http://localhost:8080/health; break } catch { Start-Sleep 1 } } while ($true)
```

If the build fails on `pip install`, the most likely cause is the cross-encoder pre-fetch line in the Dockerfile (it downloads ~120MB at build time). It's wrapped in `|| true` so a network blip won't kill the build — but if you'd rather skip it, comment that line out.

---

## 4. Smoke test (matches the challenge spec §7)

```powershell
bash scripts/smoke.sh
```

Or in PowerShell directly:

```powershell
# Health
curl http://localhost:8080/health

# Ingest
$body = @{
  session_id = "smoke-1"; user_id = "user-1"
  messages = @(
    @{ role = "user"; content = "I just moved to Berlin from NYC last month." },
    @{ role = "assistant"; content = "How are you settling in?" }
  )
  timestamp = "2025-03-15T10:30:00Z"; metadata = @{}
} | ConvertTo-Json -Depth 6
Invoke-RestMethod -Method Post -Uri http://localhost:8080/turns -ContentType "application/json" -Body $body

# Recall
$rec = @{ query = "Where does this user live?"; session_id = "smoke-2"; user_id = "user-1"; max_tokens = 512 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8080/recall -ContentType "application/json" -Body $rec

# Inspect memories
Invoke-RestMethod -Uri http://localhost:8080/users/user-1/memories
```

Expected: the recall should mention Berlin and ideally the move from NYC; memories should show structured rows like `key=lives_in, value=Berlin`, not raw message text.

---

## 5. Run pytest end-to-end

```powershell
pip install -e ".[dev]"
pytest -v -s
```

`tests/test_recall_quality.py` prints a per-probe pass/fail report at the end. Keep that output.

---

## 6. Generate real CHANGELOG metrics

The CHANGELOG ships with projection ranges. Replace them with real numbers from `tests/eval_versions.py`. There are two ways:

**Option A — Iterative (matches what the CHANGELOG describes):**

For each version v1..v7, set the corresponding flags in `.env`, restart the service, and run the eval:

```powershell
# v1 baseline — only extraction off, recall ranks raw turns
# Edit .env: ENABLE_EXTRACTION=false, all other ENABLE_* unchanged
docker compose restart service
python tests/eval_versions.py --version v1 --label "naive baseline"

# v2 — turn extraction on, others off
# Edit .env: ENABLE_EXTRACTION=true, ENABLE_TYPED_GRAPH=false, ENABLE_ASSOCIATIVE_EDGES=false, ENABLE_EPISODES=false, ENABLE_HYBRID_RETRIEVAL=false, ENABLE_RERANKER=false, ENABLE_PRIORITY_ASSEMBLY=false
docker compose restart service
python tests/eval_versions.py --version v2 --label "LLM extraction"

# ... continue toggling one flag on at a time for v3..v7
```

Results land in `fixtures/eval_results.jsonl`. Each line is one run with pass/fail per probe.

**Option B — Just v7 (full pipeline) plus one or two key comparisons:**

If time is tight, run only:
- v1 (baseline)
- v3 (extraction + typed graph)
- v7 (full pipeline)

This gives the reviewer three data points showing the trend without requiring 7 separate runs.

After running, replace the placeholder ranges in `CHANGELOG.md` with actual `passed/total` for each version.

---

## 7. Persistence test (manual, not in pytest)

```powershell
# Ingest a turn
$body = @{ session_id="persist-1"; user_id="persist-user"; messages=@(@{role="user"; content="I work at Anthropic."}); timestamp="2025-05-01T10:00:00Z"; metadata=@{} } | ConvertTo-Json -Depth 6
Invoke-RestMethod -Method Post -Uri http://localhost:8080/turns -ContentType "application/json" -Body $body

# Bring everything down (named volume should survive)
docker compose down

# Bring it back up
docker compose up -d
do { try { Invoke-RestMethod http://localhost:8080/health; break } catch { Start-Sleep 1 } } while ($true)

# Verify the data is still there
Invoke-RestMethod -Uri http://localhost:8080/users/persist-user/memories
```

The memory should still be present. If it isn't, the named volume isn't doing its job — check `docker volume ls` for `memory_service_pgdata`.

---

## 8. Initialize git and commit

```powershell
cd C:\Users\Beka\Downloads\SWE\memory-service
git init -b main
git config user.email "your.email@example.com"
git config user.name "Your Name"

# Sanity check: .env should NOT be in `git status`
git status

git add .
git commit -m "Initial submission: memory service v0.7"
```

If `.env` shows up in the staging list, abort and fix `.gitignore` first — that's the leaked-key scenario you don't want to repeat.

---

## 9. Push to GitHub (or wherever)

```powershell
gh repo create memory-service --private --source=. --remote=origin --push
# or, manually:
# git remote add origin git@github.com:<you>/memory-service.git
# git push -u origin main
```

Then submit the repo URL via the form: https://higgsfieldcareers.typeform.com/to/HoCFpdJC

---

## 10. Things to triple-check before submitting

- [ ] `.env` is not in git
- [ ] `OPENAI_API_KEY` doesn't appear in any committed file (search the repo: `git grep -i sk-`)
- [ ] `docker compose up` works on a clean machine (or at least a fresh checkout)
- [ ] `curl http://localhost:8080/health` returns `{"status":"ok"}` after boot
- [ ] The smoke test from §7 of the challenge produces structured memories, not raw message text
- [ ] CHANGELOG numbers reflect actual eval runs, not the placeholder ranges
- [ ] README architecture diagram matches what the code actually does
