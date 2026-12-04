---
name: qtlab-workflow
description: Operational runbook for the QTLab Derivatives Research multi-agent workflow, including model routing verification, task ledger, shared-memory proposals, independent reviews, and Lead-coordinated GitHub workflow (pre-push notification, PR/CI, merge only after explicit user approval).
---

# QTLab Multi-Agent Workflow Runbook

Use `.workflow/scripts/workflow.ps1` (Windows PowerShell 5.1 compatible, exclusive-locked, atomic JSON writes) for all task-ledger, shared-memory, review, and handoff mutations.

## 1. Fresh-Session State Recovery

Start every fresh session by reading:
1. `.workflow/DASHBOARD.md`
2. `.workflow/memory/SHARED_MEMORY.md`
3. `.workflow/config.json`
4. Relevant JSON files under `.workflow/tasks/` and `.workflow/memory/canonical/`.

## 2. Model Routing & Runtime Metadata Verification

Preferred assignments (pinned in `.workflow/config.json`):
- **Super Lead (`lead`)**: Google Gemini 4 Carbon (set via Antigravity Model Selector).
- **Static Researcher (`researcher`)**: Claude Opus / Google Gemini 4 Neon.
- **Dynamic Researcher (`researcher-aux`, max 1)**: Claude Opus.
- **Static & Dynamic Builder (`builder`, `builder-aux`, max 1 dynamic)**: Claude Sonnet.
- **Static & Dynamic Reviewers (`impl-test-reviewer`, `domain-evidence-reviewer`, `reviewer-aux`, max 1 dynamic)**: Google Gemini 4 Hydrogen.

Verified Antigravity 2.38.0 runtime behavior:
- `invoke_subagent` supports only `inherit`, `pro` (`gemini-4-hydrogen-tiered-xhigh`), `flash` (`gemini-4-hydrogen-tiered-high`), and `flash_lite` (`gemini-3.5-flash-lite`).
  - Reviewers natively route to Gemini Hydrogen using `Model="pro"` (xhigh) or `Model="flash"` (high).
  - Cross-vendor exact routing (`Claude Opus` / `Claude Sonnet`) is NOT available in `invoke_subagent`; use a user-invoked `/swarm` session (`swarm{action:"models", all:true}` + `swarm{action:"add", model:"<id>"}`) for exact per-role pinning on your existing signed-in Antigravity account.
- Verify actual runtime models from each agent's `transcript.jsonl` (`PLANNER_RESPONSE.model`) — never treat role text as proof of model routing.

## 3. Task Registration, Concurrency & Helper Lifecycle

Register a task **before** spawning any worker:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .workflow/scripts/workflow.ps1 register-task `
  -TaskId TASK-001 `
  -Workstream trading-research `
  -AssignedAgent researcher `
  -Status running `
  -Title "Investigate X" `
  -Inputs "doc1.md" `
  -NextAction "Return proposal and findings to Lead"
```

Update `run_id`, `status`, `ArtifactPaths`, `CommandsExecuted`, `ObservedResults`, and `Findings` via `update-task`. Release temporary helpers (`researcher-aux`, `builder-aux`, `reviewer-aux`) immediately when their assignment ends (`manage_subagents kill` + `-Status released`).

## 4. Shared-Memory Proposals & Independent Reviews

- Workers submit separate proposals via `workflow.ps1 propose-memory` (never edit `.workflow/memory/canonical/`).
- Both static reviewers (`impl-test-reviewer`, `domain-evidence-reviewer`) submit immutable initial reviews via `workflow.ps1 submit-review -IndependentInitial` before viewing each other's findings.
- Only `lead` resolves proposals via `workflow.ps1 resolve-memory -Actor lead -Action accept|reject|supersede|mark_conflict`. Lead must scrutinize mathematical/methodological conclusions before acceptance.

### Swarm Governance, Platform Workers & Board Review Safeguards
- **Platform workers**: Exclude platform-added workers (e.g., `monitor`) from the `max_concurrent_workers = 3` project cap, account for them separately in `swarm status` reports, and prohibit them from product edits, canonical memory edits, or reviewer/builder duties.
- **Workspaces & ownership verification**: Register Swarm tasks as `-Status queued`, spawn via `swarm{action:"add"}`, then call `workflow.ps1 update-task -Status running` with `run_id` so `pretool-guard.ps1` enforces strict additive caps cleanly. Use `workspace:"share"` for Builders (`builder`, `builder-aux`) and `workspace:"inherit"` for readers/researchers/reviewers. Before integrating a Builder's work, verify `git diff --name-only` with `workflow.ps1 verify-ownership -TaskId <id> -ChangedFiles <files>`. Workers are prohibited from calling `swarm{action:"add"}` (`pretool-guard.ps1` enforces concurrency/helper caps on `swarm add`; Lead audits `swarm status` for unauthorized workers).
- **Independent initial reviews on Swarm's shared board**: Reviewers write their sealed initial review via `workflow.ps1 submit-review -IndependentInitial` first and post only a minimal non-substantive acknowledgment on the board until Lead confirms both initial reviews exist. Advisory limitation: Swarm's shared board and shared `inherit` filesystem mean non-cross-reading is audited post-hoc via `transcript.jsonl` and timestamps; use native `invoke_subagent` on Gemini 4 Hydrogen when strict context isolation is required.

## 5. Formal GitHub Development, PR, CI & Merge-Approval Procedure (Lead Only)

For authorized product or setup tasks once the local git clone and `gh` CLI are authenticated:
1. Confirm clean status and remote (`git remote -v`; `gh auth status`). Verify no `.env`, secrets, or restricted datasets are staged.
2. Create scoped branch from default branch: `git checkout -b <workstream>/<task-id>-<short-slug>`.
3. Assign Builders disjoint `file_ownership` (or isolated `git worktree add` / `/swarm workspace:"share"`). Builders make focused commits locally and return commit SHAs/checks to Lead — Builders never push or merge.
4. Run relevant tests/checks and obtain independent initial reviews from BOTH `impl-test-reviewer` and `domain-evidence-reviewer`. Resolve confirmed blockers and rerun affected checks (max 2 correction rounds; escalate if unresolved).
5. **Pre-push notification**: before pushing, Lead notifies the user with the branch name and purpose; features, fixes, and important files included; tests actually run, results, and independent review status; and unresolved findings or limitations. Then, without waiting for a reply, Lead pushes the branch (`git push -u origin <branch>`) and creates or updates the PR using `.github/PULL_REQUEST_TEMPLATE.md`:
   `gh pr create --base main --head <branch> --title "<type>(<scope>): <summary>" --body-file <pr_body.md>`
6. Monitor required CI checks on the current PR head (`gh pr checks <pr> --watch`), then send the user the PR URL and a concise review/CI summary including the exact PR head commit SHA.
7. **Wait for explicit user approval before merging or enabling auto-merge** (supersedes all earlier automatic-merge authorization). Approval applies only to the PR revision presented; if substantive changes follow, summarize them and request explicit approval again. Only once approved, internal review is complete, checks pass on current head, and repository rules permit:
   `gh pr merge <pr> --auto --squash --delete-branch`
8. Verify actual merge state (`gh pr view <pr> --json state,mergedAt,mergeCommit,autoMergeRequest,reviewDecision,statusCheckRollup`):
   - Report **`auto-merge enabled`** vs **`merged`** accurately.
   - If `reviewDecision` requires an independent GitHub approval, report that prerequisite clearly — internal agent reviews under one GitHub account never count as independent GitHub approvals.
   - Never bypass protections, force-push the default branch, disable failing checks, or weaken approval requirements.

## 6. Standing Reporting Rule & Local `.env` Handling

### Standing Reporting Rule
- After every completed feature, bug fix, workflow/configuration change, or change to an agreed specification, report to the user:
  - What changed and why.
  - Tests actually run, their results, and independent review status.
  - Any remaining defects, limitations, or changes to previously reported behaviour.
  - Branch, commit, and PR link where available; explicitly distinguish `local`, `pushed`, `PR opened`, and `merged`.
  - What happens next.
- Pre-push notification is mandatory before every push, and explicit user approval is mandatory before merging or enabling auto-merge.
- Report blockers requiring user input promptly; routine work within the agreed scope may continue without waiting for acknowledgement; obtain user approval before changing the agreed product scope, agent roster/model allocation, or relaxing a workflow control; only describe work as complete when its required checks and reviews have passed.

### Local `.env` Handling
- Repository-root `.env` may hold a local Alpaca API key/secret for local loading when needed, must remain excluded from Git (`!! .env`), and its values must never be printed in logs, reports, or chat.
