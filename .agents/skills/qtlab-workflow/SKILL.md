---
name: qtlab-workflow
description: Operational runbook for the QTLab Derivatives Research multi-agent workflow, including model routing verification, task ledger, shared-memory proposals, independent reviews, and Lead-coordinated GitHub PR/CI/auto-merge workflow.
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

## 5. Formal GitHub Development, PR, CI & Auto-Merge Procedure (Lead Only)

For authorized product or setup tasks once the local git clone and `gh` CLI are authenticated:
1. Confirm clean status and remote (`git remote -v`; `gh auth status`). Verify no `.env`, secrets, or restricted datasets are staged.
2. Create scoped branch from default branch: `git checkout -b <workstream>/<task-id>-<short-slug>`.
3. Assign Builders disjoint `file_ownership` (or isolated `git worktree add` / `/swarm workspace:"share"`). Builders make focused commits locally and return commit SHAs/checks to Lead — Builders never push or merge.
4. Run relevant tests/checks and obtain independent initial reviews from BOTH `impl-test-reviewer` and `domain-evidence-reviewer`. Resolve confirmed blockers and rerun affected checks (max 2 correction rounds; escalate if unresolved).
5. Lead pushes branch (`git push -u origin <branch>`) and creates PR using `.github/PULL_REQUEST_TEMPLATE.md`:
   `gh pr create --base main --head <branch> --title "<type>(<scope>): <summary>" --body-file <pr_body.md>`
6. Monitor required CI checks on the current PR head (`gh pr checks <pr> --watch`).
7. When internal review is complete, checks pass on current head, and repository rules permit:
   `gh pr merge <pr> --auto --squash --delete-branch`
8. Verify actual merge state (`gh pr view <pr> --json state,mergedAt,mergeCommit,autoMergeRequest,reviewDecision,statusCheckRollup`):
   - Report **`auto-merge enabled`** vs **`merged`** accurately.
   - If `reviewDecision` requires an independent GitHub approval, report that prerequisite clearly — internal agent reviews under one GitHub account never count as independent GitHub approvals.
   - Never bypass protections, force-push the default branch, disable failing checks, or weaken approval requirements.
