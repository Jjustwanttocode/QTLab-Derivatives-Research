# QTLab Derivatives Research — Multi-Agent Workflow Architecture & Runbook

This document captures the verified multi-agent setup for the **QTLab Derivatives Research** workspace (`trading-research` and `options-pricing`), configured under the amended roster.

## 1. Architecture Diagram (Amended Roster)

```mermaid
flowchart TD
    User["User (Product Scope, Milestones, Escalations)"]
    Lead["Static Lead (lead)<br/>Sole Coordinating Contact<br/>Independent of Product Code"]

    subgraph StaticWorkers["Static Specialists (.agents/agents/)"]
        Res["Static Researcher<br/>(researcher)"]
        Bld["Static Builder<br/>(builder)"]
        Rev1["Static Reviewer 1<br/>(impl-test-reviewer)<br/>Impl Correctness & Independent Testing"]
        Rev2["Static Reviewer 2<br/>(domain-evidence-reviewer)<br/>Domain, Methodology & Evidence Audit"]
    end

    subgraph DynamicHelpers["Temporary Dynamic Helpers (Lead-Activated Only, Released After Assignment)"]
        ResAux["Dynamic Researcher<br/>(researcher-aux, max 1)"]
        BldAux["Dynamic Builder<br/>(builder-aux, max 1,<br/>disjoint file ownership)"]
        RevAux["Dynamic Reviewer<br/>(reviewer-aux, max 1)"]
    end

    subgraph SharedState["Persistent Shared Memory & Observable Ledger (.workflow/)"]
        Config["config.json<br/>(max 3 workers, max 2 builders,<br/>max 2 correction rounds)"]
        CLI["scripts/workflow.ps1<br/>(Exclusive File Lock + Atomic Writes)"]
        Hook[".agents/hooks.json +<br/>scripts/pretool-guard.ps1"]
        Tasks["tasks/*.json & DASHBOARD.md"]
        Proposals["memory/proposals/*.json<br/>(Worker Append-Only Proposals)"]
        Canonical["memory/canonical/<br/>shared.json | trading-research.json | options-pricing.json"]
        History["memory/history/*.json<br/>(Immutable Audit Snapshots)"]
        Reviews["memory/reviews/*.json<br/>(Immutable Independent Reviews)"]
        Protected["memory/protected_eval/<br/>(Segregated Holdout Policy)"]
    end

    User <--> Lead
    Lead -->|Authorized Briefs| Res
    Lead -->|Authorized Briefs + File Ownership| Bld
    Lead -->|Parallel Independent Review| Rev1
    Lead -->|Parallel Independent Review| Rev2

    Lead -.->|Concrete Need Only| ResAux
    Lead -.->|Separable Work + Disjoint Paths| BldAux
    Lead -.->|Unresolved Findings / Perf| RevAux

    Res -->|propose-memory| Proposals
    ResAux -->|propose-memory| Proposals
    Bld -->|propose-memory| Proposals
    BldAux -->|propose-memory| Proposals

    Rev1 -->|submit-review| Reviews
    Rev2 -->|submit-review| Reviews
    RevAux -->|submit-review| Reviews

    Lead -->|register-task / update-task / resolve-memory| CLI
    CLI --> Config
    CLI --> Tasks
    CLI --> Canonical
    CLI --> History
    Proposals --> CLI
    Reviews --> CLI
    Hook -.->|PreToolUse Guardrails| Lead
```

## 2. Execution & Correction Loop

1. **Task Authorization**: `lead` defines scope, workstream (`shared` | `trading-research` | `options-pricing`), acceptance criteria, and file ownership via `workflow.ps1 register-task`.
2. **Research Phase**: `researcher` investigates primary sources and submits separate proposal records. Only when a concrete need warrants an independent second opinion does `lead` activate `researcher-aux` (without sharing `researcher`'s conclusions first) and release it immediately afterward.
3. **Specification Resolution**: `lead` resolves conflicts and accepts canonical decisions/schemas via `workflow.ps1 resolve-memory -Actor lead` before authorizing implementation.
4. **Implementation Phase**: `builder` implements within declared `file_ownership`. Only when separable work justifies parallel implementation does `lead` activate `builder-aux` with strictly disjoint `file_ownership` (enforced in `workflow.ps1`).
5. **Independent Initial Reviews**: `impl-test-reviewer` and `domain-evidence-reviewer` execute in parallel and submit immutable initial reviews (`submit-review -IndependentInitial`) **before** viewing each other's conclusions. `reviewer-aux` is activated only for concrete unresolved/specialized needs.
6. **Non-Dismissal & Correction Cap**: A reproducible defect cannot be dismissed by majority vote. `lead` assigns targeted corrections and targeted retesting up to `max_correction_rounds = 2`; beyond 2 rounds, `workflow.ps1` refuses further rounds and requires escalation to the user with evidence and options.
7. **Consolidation & Release**: `lead` releases any active temporary helpers, audits completion evidence, updates canonical shared memory, and returns one consolidated report.

## 3. Windows Launch & Resume Instructions

### Environment Snapshot (Verified)
- **Antigravity Surface**: Antigravity Desktop App `2.38.0` (`C:\Users\Johan\AppData\Local\Programs\antigravity\Antigravity.exe`, Language Server `hub-2.38.0`, existing signed-in access — no separate API keys or metered billing required).
- **CLI Status**: `agy` CLI is **not** installed on `PATH`.
- **Shell**: Windows PowerShell `5.1` (`Desktop`).
- **Python**: `python.exe` on `PATH` resolves to the Windows Store stub (`WindowsApps`), whereas `uv` (`C:\Users\Johan\.local\bin\uv.exe`) has Python `3.14.4` and `3.12.10` installed under `C:\Users\Johan\AppData\Local\Python\bin\`. Because all workflow ledger/memory scripts are pure PowerShell 5.1, workflow orchestration has zero Python PATH dependency.
- **Git**: Repository is cloned at `C:\Users\Johan\OneDrive\Desktop\QTLab\repo` with remote `origin` (`https://github.com/Jjustwanttocode/QTLab-Derivatives-Research.git`). `git` is installed at `C:\Program Files\Git\cmd\git.exe`, and Antigravity's isolated `Workspace="share"` / `"branch"` subagent modes are supported inside the cloned repository.

### Starting a Fresh Lead Session (Antigravity 2.0 Desktop App)
1. Open the project folder `C:\Users\Johan\OneDrive\Desktop\QTLab\repo` in **Antigravity**.
2. Start a **New Conversation** (fresh sessions discover `AGENTS.md`, `.agents/agents/*.md`, `.agents/skills/qtlab-workflow/SKILL.md`, and `.agents/hooks.json` at conversation startup).
3. If your Antigravity UI shows an agent selector dropdown, select **`lead`** (`mainAgent: true`); otherwise, the default main agent automatically loads `AGENTS.md` and `.agents/skills/qtlab-workflow/SKILL.md` and operates as Lead.
4. Prompt the Lead to recover state first:
   > "Recover project state from `.workflow/DASHBOARD.md` and `.workflow/memory/SHARED_MEMORY.md`, confirm active worker count and open conflicts, and wait for our task definition."

### Checking Workflow Status Directly from PowerShell
```powershell
Set-Location "C:\Users\Johan\OneDrive\Desktop\QTLab\repo"
powershell -NoProfile -ExecutionPolicy Bypass -File .workflow/scripts/workflow.ps1 status
```
Open `.workflow/DASHBOARD.md` and `.workflow/memory/SHARED_MEMORY.md` directly in Antigravity or any Markdown viewer to inspect queued, running, blocked, failed, completed, and released tasks, plus canonical memory and open conflicts.

### Optional Cleanup of Verification Fixtures (When Ready for Real Work)
The verification fixtures live strictly under `.workflow/verification/` and `VERIFY-*` / `PROP-VERIFY-*` / `REV-VERIFY-*` records. They contain only dummy text and can be kept as audit proof or archived before Milestone 1.

## 4. Model Assignments & Verified Routing Matrix (Antigravity 2.38.0)

| Role | Preferred Model | Native `invoke_subagent` Reality (Verified in `transcript.jsonl`) | Exact Per-Role Routing Path |
| :--- | :--- | :--- | :--- |
| `lead` (Super Lead) | Google Gemini 4 Carbon (`gemini-4-carbon`) | Set directly in Antigravity UI Model Selector (current session: `gemini-4-neon-high`) | Select Gemini 4 Carbon in Antigravity Model Selector |
| `researcher` (Static) | Claude Opus / Gemini 4 Neon | `Model="inherit"` copies Lead's active model (`gemini-4-neon-high`); cannot pin Opus or Neon separately when Lead is Carbon | Invoke `/swarm` and pin via `swarm{action:"add", model:"<id>"}` |
| `researcher-aux` (Dynamic, max 1) | Claude Opus (resolved via `swarm models`) | **Unsupported** in `invoke_subagent` (4-tier enum only) | Invoke `/swarm` and pin Claude Opus |
| `builder` / `builder-aux` (Static + max 1 Dynamic) | Claude Sonnet (resolved via `swarm models`) | **Unsupported** in `invoke_subagent` (4-tier enum only) | Invoke `/swarm` and pin Claude Sonnet with `workspace:"share"` |
| `impl-test-reviewer`, `domain-evidence-reviewer`, `reviewer-aux` | Google Gemini 4 Hydrogen (`gemini-4-hydrogen`) | **Natively verified**: `Model="pro"` → `gemini-4-hydrogen-tiered-xhigh`; `Model="flash"` → `gemini-4-hydrogen-tiered-high` | Works natively in both `invoke_subagent` and `/swarm` |

## 5. Formal GitHub PR, CI & Merge-Approval Procedure

- **Repository files**: `.gitignore`, `.env.example`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/workflows/workflow-setup-checks.yml`, `.workflow/scripts/verify-setup.ps1`.
- **Ownership**: Only `lead` pushes branches, opens PRs, merges or enables squash auto-merge (`gh pr merge --auto --squash --delete-branch`) only after explicit user approval, and verifies actual merge completion (`mergedAt` + `mergeCommit`). Builders work in scoped feature branches / disjoint paths or isolated worktrees and return local commits/patches to `lead`.
- **Pre-push notification**: Before pushing a branch, `lead` notifies the user with the branch name and purpose; features, fixes, and important files included; tests actually run, results, and independent review status; and unresolved findings or limitations. Afterwards `lead` may push and open or update the PR (per `.github/PULL_REQUEST_TEMPLATE.md`) without waiting for a reply, then sends the PR URL and a concise review/CI summary including the exact PR head commit SHA.
- **Explicit user approval before merge**: `lead` waits for the user's explicit approval before merging or enabling auto-merge (supersedes all earlier automatic-merge authorization). Approval applies only to the PR revision presented; if substantive changes follow, `lead` summarizes them and requests explicit approval again.
- **Merge safety**: Require passing CI checks on current PR head and resolved blocking findings; preserve branch protections; never force-push default branch or fabricate GitHub approvals from internal agent reviews. Always distinguish `auto-merge enabled` from `merged`.

## 6. Swarm Governance, Platform Workers & Independent Review Protocol

- **Platform-added workers (`monitor`)**: Excluded from the `max_concurrent_workers = 3` project worker cap (`config.json` `swarm_policy.platform_workers_excluded_from_project_cap`), reported separately in `swarm status` audits, and restricted from product edits, canonical memory mutations, or project builder/reviewer roles.
- **Hooks, ownership & memory controls**: `.agents/hooks.json` routes `define_subagent|invoke_subagent|swarm|write_file|edit_file` to `pretool-guard.ps1` (enforcing strict additive `swarm add` concurrency/builder/helper caps, canonical/history write blocks, review immutability, and `protected_eval/` segregation). Swarm task lifecycle ordering: register tasks as `-Status queued`, call `swarm{action:"add"}`, then `update-task -Status running` with `run_id`. Builders run with `workspace:"share"` and Lead enforces declared paths post-hoc via `workflow.ps1 verify-ownership`. Advisory limitation: `PreToolUse` stdin lacks caller-role identity, so worker `swarm add` prohibition relies on policy + Lead `swarm status` audit.
- **Verified Antigravity runtime hook probe** (recorded in `config.json` `hook_runtime_verification`): Lead executed a non-destructive `edit_file` runtime probe targeting a nonexistent string in `repo\.workflow\memory\canonical\shared.json` and observed:
  `Encountered error in tool execution: tool call denied by pre-tool hook: QTLab hook policy: Direct edits to .workflow/memory/canonical/ or history/ are blocked. Workers must submit proposals via workflow.ps1 propose-memory; only Lead resolves via workflow.ps1 resolve-memory.`
  In the Antigravity session opened at parent `C:\Users\Johan\OneDrive\Desktop\QTLab`, `.agents/hooks.json` (`../.workflow/scripts/pretool-guard.ps1`) resolved relative to `.agents/` and blocked the `edit_file` call before execution; `repo\.agents\hooks.json` uses the identical relative command (verified statically by `verify-setup.ps1`).
- **Preserving independent initial reviews on Swarm's shared board**: Reviewers run under `workspace:"inherit"`, submit immutable initial reviews via `workflow.ps1 submit-review -IndependentInitial` before inspecting sibling outputs, and post only minimal non-substantive board acknowledgments until Lead unlocks cross-review. Advisory limitation: because Swarm uses a shared board and shared filesystem under `workspace:"inherit"`, independence is audited post-hoc via `transcript.jsonl` and timestamps; use native `invoke_subagent` (`Model="pro"`/`"flash"` → Gemini 4 Hydrogen) for strict context isolation.

## 7. Standing Reporting Rule & Local `.env` Handling

### Standing Reporting Rule
- After every completed feature, bug fix, workflow/configuration change, or change to an agreed specification, report to the user:
  - What changed and why.
  - Tests actually run, their results, and independent review status.
  - Any remaining defects, limitations, or changes to previously reported behaviour.
  - Branch, commit, and PR link where available; explicitly distinguish `local`, `pushed`, `PR opened`, and `merged`.
  - What happens next.
- Pre-push notification is mandatory before every push, and explicit user approval is mandatory before merging or enabling auto-merge (see §5).
- Report blockers requiring user input promptly; routine work within the agreed scope may continue without waiting for acknowledgement; obtain user approval before changing the agreed product scope, agent roster/model allocation, or relaxing a workflow control; only describe work as complete when its required checks and reviews have passed.

### Local `.env` Handling
- Repository-root `.env` may hold a local Alpaca API key/secret for local loading when needed, must remain excluded from Git (`!! .env`), and its values must never be printed in logs, reports, or chat.
