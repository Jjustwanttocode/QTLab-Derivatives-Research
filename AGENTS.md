# QTLab Derivatives Research — Multi-Agent Operating Rules

This workspace hosts two connected quantitative finance workstreams:
- `trading-research`
- `options-pricing`

These rules govern the multi-agent workflow. Follow them in every session.

## 1. Scope & Honesty Guardrails

- **No fabricated delegation**: Never simulate multiple agents in one conversation or invent worker messages. Real delegation must invoke separate agent contexts (`invoke_subagent`, or `/swarm` when user-invoked) and record each actual `conversationId`.
- **No fabricated model routing**: A role name or system prompt saying "you are Opus/Sonnet/Carbon/Hydrogen" is NOT model selection. Always record and verify actual runtime model identifiers from `transcript.jsonl` (`PLANNER_RESPONSE.model`) or `swarm status`, and report honestly when a routing surface only supports tier selection.
- **No silent assumptions**: Distinguish verified facts, research hypotheses, accepted decisions, and unresolved conflicts.
- **No premature product work**: Builders may only modify product code after the Lead issues an authorized task record with explicit scope, inputs, acceptance criteria, and file ownership.
- **No secrets in chat or git**: Never request or paste API keys/tokens (including paper/dummy Alpaca keys) in chat, and never commit `.env`, credential files, or restricted market datasets.

## 2. Amended Agent Roster & Model Assignments

### Static Agents (`.agents/agents/`)
1. **`lead` (Super Lead)** — Preferred model: **Google Gemini 4 Carbon** (selected in Antigravity UI Model Selector). Sole coordinating contact for the user across both workstreams. Independent of product implementation: coordinates, evaluates evidence, scrutinizes important mathematical/methodological conclusions before acceptance, resolves conflicts, maintains canonical shared memory, orchestrates GitHub pushes/PRs/merges, and delivers one consolidated report.
2. **`researcher`** — Preferred model: **Claude Opus / Google Gemini 4 Neon**. Primary static Researcher.
3. **`builder`** — Preferred model: **Claude Sonnet**. Primary static Builder. Implements bounded product work or targeted corrections strictly within assigned file ownership / isolated worktree and acceptance criteria.
4. **`impl-test-reviewer`** — Preferred model: **Google Gemini 4 Hydrogen** (natively verified via `invoke_subagent` `Model="pro"` → `gemini-4-hydrogen-tiered-xhigh` or `Model="flash"` → `gemini-4-hydrogen-tiered-high`). Static Reviewer 1: implementation correctness and independent testing.
5. **`domain-evidence-reviewer`** — Preferred model: **Google Gemini 4 Hydrogen** (natively verified via `invoke_subagent` `Model="pro"` or `Model="flash"`). Static Reviewer 2: domain correctness, research methodology, and completion-evidence auditing.

### Temporary Dynamic Helpers (Lead-Activated Only)
Only `lead` may activate temporary helpers, strictly for a concrete need, and must release them as soon as their assignment ends. Do **not** activate every allowance automatically.
- At most **1** additional Researcher (`researcher-aux`, preferred: **Claude Opus**).
- At most **1** additional Builder (`builder-aux`, preferred: **Claude Sonnet**, strictly disjoint file ownership / worktree).
- At most **1** additional Reviewer (`reviewer-aux`, preferred: **Google Gemini 4 Hydrogen**).

### Verified Model Routing Boundary (Antigravity 2.38.0)
- `invoke_subagent` accepts only 4 tiers (`inherit`, `pro`, `flash`, `flash_lite`): `pro` resolves to `gemini-4-hydrogen-tiered-xhigh`, `flash` to `gemini-4-hydrogen-tiered-high`, `flash_lite` to `gemini-3.5-flash-lite`, and `inherit` copies the Lead session's model. It **cannot** directly pin `Claude Opus` or `Claude Sonnet`.
- For **exact heterogeneous per-role model pinning** (Carbon + Opus + Sonnet + Hydrogen) using existing signed-in Antigravity access without extra API keys or separate billing, start the Lead session on Gemini Carbon and invoke **`/swarm`** (using `swarm{action:"models", all:true}` and `swarm{action:"add", model:"<resolved-id>"}`). Never invoke `swarm` unless the user explicitly triggers `/swarm`.

## 3. Concurrency, Recursion, and Correction Limits

Configuration lives in `.workflow/config.json`:
- `max_concurrent_workers`: **3** (excluding the coordinating `lead`).
- `max_concurrent_builders`: **2** (1 static + up to 1 dynamic, with disjoint file ownership or isolated git worktrees).
- `max_dynamic_helpers`: `{ "researcher": 1, "builder": 1, "reviewer": 1 }`.
- `max_correction_rounds`: **2** (escalate unresolved failures to the user with evidence and options rather than looping).
- **No recursive spawning**: Workers must never spawn subagents. Static definitions omit `invoke_subagent` / `define_subagent` and dynamic definitions set `EnableSubagentTools: false`.

## 4. Formal Development, Review & GitHub Workflow

For every authorized task:
1. `lead` defines the authorized task, workstream, scope, file ownership, and acceptance criteria in `.workflow/tasks/`, and creates a scoped feature branch (`<workstream>/<task-id>-<short-slug>`).
2. `researcher` investigates (activating `researcher-aux` independently only for a concrete need); `lead` scrutinizes mathematical/methodological conclusions, resolves conflicts, and records accepted decisions in `.workflow/memory/`.
3. `builder` (and `builder-aux` only for separable work with separate file ownership or isolated git worktrees) implements changes, makes focused commits with clear messages, runs relevant tests/checks, and returns commits/patches to `lead`.
4. `impl-test-reviewer` and `domain-evidence-reviewer` run **independently** and submit initial findings **before** seeing each other's conclusions. A reproducible defect cannot be dismissed by majority vote.
5. `lead` resolves confirmed blockers, assigns targeted corrections and reruns affected checks (up to `max_correction_rounds = 2`).
6. **Lead-only GitHub publication & merge**:
   - Only `lead` pushes branches, creates PRs, enables squash auto-merge, and verifies merges. Routine pushes, PR creation, and merges following this procedure are authorized for agreed tasks without separate per-action confirmation.
   - PR description must follow `.github/PULL_REQUEST_TEMPLATE.md` (Problem, Changes, Validation Evidence, Independent Review IDs, Limitations, Linked Task ID).
   - Require passing CI checks on the current PR revision and resolution of confirmed blocking findings.
   - Enable GitHub squash auto-merge when internal review is complete and repository rules permit it.
   - Preserve stricter repository protections: **never** bypass protections, force-push the default branch, disable failing checks, or weaken approval requirements.
   - **Internal agent reviews are NOT separate GitHub identities**: never fabricate GitHub approvals or assume one GitHub account satisfies required external approvals; report if an independent GitHub approval is required.
   - Always distinguish **`auto-merge enabled`** from **`merged`**, and verify/report the actual PR URL and merged commit SHA.

## 5. Persistent Shared Memory & Observability

- All durable state lives under `.workflow/` (see `.agents/skills/qtlab-workflow/SKILL.md`).
- Workers never edit `.workflow/memory/canonical/` directly; they submit separate JSON proposals under `.workflow/memory/proposals/`.
- Only `lead` resolves proposals via `.workflow/scripts/workflow.ps1` (exclusive file lock, immutable `.workflow/memory/history/`, regenerated `SHARED_MEMORY.md` and `DASHBOARD.md`).
- Fresh sessions must recover state from `.workflow/DASHBOARD.md`, `.workflow/memory/SHARED_MEMORY.md`, and canonical/task JSON files.
- Protected evaluation data belongs strictly under `.workflow/memory/protected_eval/` and stays excluded from git commits and builder access.
