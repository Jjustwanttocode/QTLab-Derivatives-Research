## Linked Task & Workstream

- **Task ID**: `TASK-...`
- **Workstream**: `shared` | `trading-research` | `options-pricing`
- **Lead Coordinator**: `lead`
- **Builder(s) & File Ownership**: `builder` (`path/...`)

## Problem

<!-- Concise statement of the problem or authorized objective. -->

## Changes

<!-- Focused summary of files changed and commits included. -->

## Validation Evidence

- **Commands executed & observed results**:
  ```text
  ```
- **Independent Static Reviews (`.workflow/memory/reviews/`)**:
  - `impl-test-reviewer`: `REV-...` (`independent_initial: true`, verdict: `...`)
  - `domain-evidence-reviewer`: `REV-...` (`independent_initial: true`, verdict: `...`)
- **Confirmed blockers resolved**: Yes / N/A (correction rounds used: `0/2`)
- **Shared-memory records updated**: `MEM-...` (if applicable)

## Limitations & Follow-Ups

<!-- Explicit assumptions, unverified edges, known limitations, or manual prerequisites. -->

## Merge & Hygiene Checklist

- [ ] No secrets, `.env` files, credentials, or restricted market datasets included.
- [ ] All CI checks pass on the current PR head revision.
- [ ] Both static reviewers submitted independent initial reviews before cross-reading.
- [ ] Reproducible defects resolved (none dismissed by majority vote).
- [ ] Note: Internal agent reviews do not substitute for required external GitHub approving reviews.
