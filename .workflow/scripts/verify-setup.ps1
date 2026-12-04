<#
.SYNOPSIS
    Deterministic verification suite for QTLab multi-agent workflow setup and CI checks.
.DESCRIPTION
    Validates:
      1. Workflow config (.workflow/config.json) limits, roster, model routing, and GitHub policy.
      2. Static agent definitions (.agents/agents/*.md) exist, have valid frontmatter, and
         omit subagent-spawning tools for all worker roles.
      3. Lifecycle hook config (.agents/hooks.json) parses and pretool-guard.ps1 enforces
         canonical-memory and anti-recursion blocks.
      4. Canonical shared-memory JSON files parse cleanly and contain valid record schemas.
      5. .gitignore excludes secrets (.env), restricted datasets, and protected_eval data;
         no real .env file is committed.
      6. workflow.ps1 enforces concurrency (max 3 workers), disjoint builder ownership,
         dynamic helper cap (1/class), correction-round cap (max 2), and Lead-only resolution.
#>
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkflowDir = Split-Path -Parent $ScriptDir
$RepoRoot = Split-Path -Parent $WorkflowDir
$WfCli = Join-Path $ScriptDir "workflow.ps1"
$HookScript = Join-Path $ScriptDir "pretool-guard.ps1"

$failures = New-Object System.Collections.Generic.List[string]
function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) {
        $failures.Add($Message)
        Write-Output "[FAIL] $Message"
    } else {
        Write-Output "[PASS] $Message"
    }
}

# 1. Config checks
$cfgPath = Join-Path $WorkflowDir "config.json"
Assert-True (Test-Path $cfgPath) "config.json exists"
$cfg = (Get-Content -Raw $cfgPath) | ConvertFrom-Json
Assert-True ($cfg.limits.max_concurrent_workers -eq 3) "max_concurrent_workers == 3"
Assert-True ($cfg.limits.max_concurrent_builders -eq 2) "max_concurrent_builders == 2"
Assert-True ($cfg.limits.max_correction_rounds -eq 2) "max_correction_rounds == 2"
Assert-True ($cfg.limits.allow_worker_subagent_spawning -eq $false) "allow_worker_subagent_spawning == false"
Assert-True ($cfg.roster.dynamic_helpers.researcher.max_active -eq 1) "dynamic researcher cap == 1"
Assert-True ($cfg.roster.dynamic_helpers.builder.max_active -eq 1) "dynamic builder cap == 1"
Assert-True ($cfg.roster.dynamic_helpers.reviewer.max_active -eq 1) "dynamic reviewer cap == 1"
Assert-True ($cfg.github_workflow.internal_agent_reviews_count_as_github_approvals -eq $false) "internal reviews never fabricate GitHub approvals"
Assert-True ($cfg.github_workflow.prefer_auto_merge -eq $false) "github_workflow.prefer_auto_merge == false"
Assert-True ($cfg.github_workflow.require_pre_push_notification -eq $true) "github_workflow.require_pre_push_notification == true"
Assert-True ($cfg.github_workflow.require_explicit_user_merge_approval -eq $true) "github_workflow.require_explicit_user_merge_approval == true"
Assert-True ($cfg.github_workflow.merge_approval_scoped_to_pr_revision -eq $true) "github_workflow.merge_approval_scoped_to_pr_revision == true"
Assert-True ($null -ne $cfg.swarm_policy) "swarm_policy configured in config.json"
Assert-True ($cfg.swarm_policy.platform_workers_excluded_from_project_cap -contains "monitor") "swarm_policy excludes platform monitor worker from project cap"
Assert-True ($cfg.swarm_policy.worker_swarm_add_prohibited -eq $true) "swarm_policy prohibits worker swarm add"
$hasHookRuntimeVerif = ($null -ne $cfg.PSObject.Properties["hook_runtime_verification"])
Assert-True $hasHookRuntimeVerif "hook_runtime_verification configured in config.json"
if ($hasHookRuntimeVerif) {
    $hrv = $cfg.hook_runtime_verification
    Assert-True (($null -ne $hrv.PSObject.Properties["edit_file_canonical_blocked"]) -and ($hrv.edit_file_canonical_blocked -eq $true)) "hook_runtime_verification.edit_file_canonical_blocked == true"
} else {
    Assert-True $false "hook_runtime_verification.edit_file_canonical_blocked == true"
}

# 2. Static agent files & anti-recursion tool boundaries
$agentsDir = Join-Path $RepoRoot ".agents\agents"
$expectedAgents = @("lead", "researcher", "builder", "impl-test-reviewer", "domain-evidence-reviewer")
foreach ($a in $expectedAgents) {
    $p = Join-Path $agentsDir "$a.md"
    Assert-True (Test-Path $p) "Static agent file exists: .agents/agents/$a.md"
    if (Test-Path $p) {
        $txt = Get-Content -Raw $p
        Assert-True ($txt -match "(?m)^name:\s*$a\s*$") "Frontmatter name matches '$a'"
        if ($a -ne "lead") {
            Assert-True (-not ($txt -match "(?m)^\s*-\s*(invoke_subagent|define_subagent)\s*$")) "Worker '$a' omits subagent-spawning tools"
            Assert-True ($txt -match "(?m)^subagent:\s*true\s*$") "Worker '$a' sets subagent: true"
        } else {
            Assert-True ($txt -match "(?m)^mainAgent:\s*true\s*$") "Lead sets mainAgent: true"
            Assert-True ($txt -match "(?m)^subagent:\s*false\s*$") "Lead sets subagent: false"
        }
    }
}

# 2b. Standing Reporting Rule & runtime hook probe documentation checks
$reportingDocs = @(
    @{ Path = (Join-Path $RepoRoot "AGENTS.md"); Label = "AGENTS.md" },
    @{ Path = (Join-Path $agentsDir "lead.md"); Label = ".agents/agents/lead.md" },
    @{ Path = (Join-Path $RepoRoot ".agents\skills\qtlab-workflow\SKILL.md"); Label = ".agents/skills/qtlab-workflow/SKILL.md" },
    @{ Path = (Join-Path $WorkflowDir "WORKFLOW_GUIDE.md"); Label = ".workflow/WORKFLOW_GUIDE.md" }
)
foreach ($doc in $reportingDocs) {
    Assert-True (Test-Path $doc.Path) "$($doc.Label) exists"
    if (Test-Path $doc.Path) {
        $docTxt = Get-Content -Raw $doc.Path
        Assert-True ($docTxt -match "Standing Reporting Rule") "$($doc.Label) contains Standing Reporting Rule"
        Assert-True (
            ($docTxt -match "explicitly distinguish") -and
            ($docTxt -match "local") -and
            ($docTxt -match "pushed") -and
            ($docTxt -match "PR opened") -and
            ($docTxt -match "merged")
        ) "$($doc.Label) explicitly distinguishes local/pushed/PR opened/merged states"
        Assert-True ($docTxt -match "pre-push notification") "$($doc.Label) requires pre-push notification before pushing"
        Assert-True (($docTxt -match "explicit user approval") -and ($docTxt -match "before merging or enabling auto-merge")) "$($doc.Label) requires explicit user approval before merging or enabling auto-merge"
        Assert-True ($docTxt -match "\.env") "$($doc.Label) documents local .env handling"
    }
}
$wgPath = Join-Path $WorkflowDir "WORKFLOW_GUIDE.md"
if (Test-Path $wgPath) {
    $wgTxt = Get-Content -Raw $wgPath
    Assert-True ($wgTxt -match "tool call denied by pre-tool hook") "WORKFLOW_GUIDE.md records Antigravity runtime hook probe result"
}

# 3. Hooks & pretool-guard checks
$hooksPath = Join-Path $RepoRoot ".agents\hooks.json"
Assert-True (Test-Path $hooksPath) ".agents/hooks.json exists"
$hooksObj = (Get-Content -Raw $hooksPath) | ConvertFrom-Json
Assert-True ($null -ne $hooksObj.'qtlab-workflow-guard') "qtlab-workflow-guard hook registered"
Assert-True ($hooksObj.'qtlab-workflow-guard'.PreToolUse[0].matcher -match "swarm") "hooks matcher covers swarm"

$hookCmd = [string]$hooksObj.'qtlab-workflow-guard'.PreToolUse[0].hooks[0].command
$hookScriptRel = if ($hookCmd -match "-File\s+([^\s]+)") { $Matches[1] } else { "" }
$resolvedHook = if (-not [string]::IsNullOrWhiteSpace($hookScriptRel)) {
    [System.IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $hooksPath) $hookScriptRel))
} else { "" }
Assert-True ((-not [string]::IsNullOrWhiteSpace($resolvedHook)) -and (Test-Path -LiteralPath $resolvedHook) -and ($resolvedHook -eq [System.IO.Path]::GetFullPath($HookScript))) "hooks.json command resolves relative to .agents/ to pretool-guard.ps1"

$hAllow = ('{"toolCall":{"name":"write_file","args":{"Path":"c:/repo/notes.txt"}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hAllow.decision -eq "allow") "pretool-guard allows normal write_file"

$hDenyCanon = ('{"toolCall":{"name":"write_file","args":{"Path":"c:/repo/.workflow/memory/canonical/shared.json"}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hDenyCanon.decision -eq "deny") "pretool-guard denies direct canonical memory write"

$hDenyCanonRel = ('{"toolCall":{"name":"write_file","args":{"Path":".workflow/memory/canonical/shared.json"}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hDenyCanonRel.decision -eq "deny") "pretool-guard denies relative canonical memory write"

$hDenyCanonTrav = ('{"toolCall":{"name":"write_file","args":{"Path":"c:/repo/.workflow/tasks/../memory/canonical/shared.json"}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hDenyCanonTrav.decision -eq "deny") "pretool-guard denies .. traversal canonical memory write"

$hDenyCanonTf = ('{"toolCall":{"name":"edit_file","args":{"TargetFile":"c:/repo/.workflow/memory/canonical/shared.json"}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hDenyCanonTf.decision -eq "deny") "pretool-guard denies TargetFile canonical memory edit"

$hDenyRec = ('{"toolCall":{"name":"define_subagent","args":{"Name":"x","EnableSubagentTools":true}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hDenyRec.decision -eq "deny") "pretool-guard denies EnableSubagentTools=true"

$hDenyRevEdit = ('{"toolCall":{"name":"edit_file","args":{"Path":"c:/repo/.workflow/memory/reviews/REV-TEST.json"}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hDenyRevEdit.decision -eq "deny") "pretool-guard denies edit_file on immutable review"

$hDenyRevRel = ('{"toolCall":{"name":"edit_file","args":{"Path":".workflow/memory/reviews/REV-TEST.json"}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hDenyRevRel.decision -eq "deny") "pretool-guard denies relative edit_file on immutable review"

$hDenyProt = ('{"toolCall":{"name":"write_file","args":{"Path":"c:/repo/.workflow/memory/protected_eval/holdout.csv"}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hDenyProt.decision -eq "deny") "pretool-guard denies direct write to protected_eval"

$hDenyProtRel = ('{"toolCall":{"name":"write_file","args":{"Path":".workflow/memory/protected_eval/holdout.csv"}}}' | powershell -NoProfile -ExecutionPolicy Bypass -File $HookScript) | ConvertFrom-Json
Assert-True ($hDenyProtRel.decision -eq "deny") "pretool-guard denies relative write to protected_eval"

# 4. Canonical shared memory JSON validity
foreach ($ws in @("shared", "trading-research", "options-pricing")) {
    $cp = Join-Path $WorkflowDir "memory\canonical\$ws.json"
    Assert-True (Test-Path $cp) "Canonical store exists: $ws.json"
    $cObj = (Get-Content -Raw $cp) | ConvertFrom-Json
    Assert-True ($cObj.workstream -eq $ws) "Canonical store workstream matches '$ws'"
}

# 5. Repository hygiene (.gitignore, PR template, CI workflow, no committed .env)
$giPath = Join-Path $RepoRoot ".gitignore"
Assert-True (Test-Path $giPath) ".gitignore exists"
$giTxt = Get-Content -Raw $giPath
Assert-True ($giTxt -match "(?m)^\.env\s*$") ".gitignore excludes .env"
Assert-True ($giTxt -match "(?m)^\.workflow/memory/protected_eval/\*\s*$") ".gitignore excludes protected_eval data"
if (Test-Path (Join-Path $RepoRoot ".git")) {
    $trackedEnv = @(git -C $RepoRoot ls-files ".env" ".env.*" 2>$null | Where-Object { $_ -ne ".env.example" })
    Assert-True ($trackedEnv.Count -eq 0) "No .env secret file tracked or staged in git"
} else {
    Assert-True (-not (Test-Path (Join-Path $RepoRoot ".env"))) "No local .env file present in non-git workspace"
}
Assert-True (Test-Path (Join-Path $RepoRoot ".github\PULL_REQUEST_TEMPLATE.md")) "PR template exists"
Assert-True (Test-Path (Join-Path $RepoRoot ".github\workflows\workflow-setup-checks.yml")) "CI workflow exists"

# 6. Isolated stateful checks for workflow.ps1 and pretool-guard.ps1 (never mutates live .workflow/)
$TempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("qtlab-verify-" + [System.Guid]::NewGuid().ToString("N"))
$TempWf = Join-Path $TempRoot ".workflow"
$TempScripts = Join-Path $TempWf "scripts"
$TempWfCli = Join-Path $TempScripts "workflow.ps1"
$TempHook = Join-Path $TempScripts "pretool-guard.ps1"

function Run-Wf {
    param([string[]]$CliArgs, [string]$CliPath = $TempWfCli)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $out = & powershell -NoProfile -ExecutionPolicy Bypass -File $CliPath @CliArgs 2>&1
    $code = $LASTEXITCODE
    $ErrorActionPreference = $prev
    return [ordered]@{ code = $code; output = ($out -join " ") }
}

function Invoke-Hook {
    param([string]$PayloadJson, [string]$HookPath = $TempHook)
    return (($PayloadJson | powershell -NoProfile -ExecutionPolicy Bypass -File $HookPath) | ConvertFrom-Json)
}

try {
    New-Item -ItemType Directory -Path $TempScripts -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $TempWf "tasks") -Force | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $TempWf "memory\canonical") -Force | Out-Null
    Copy-Item -Path $cfgPath -Destination (Join-Path $TempWf "config.json") -Force
    Copy-Item -Path $WfCli -Destination $TempWfCli -Force
    Copy-Item -Path $HookScript -Destination $TempHook -Force
    foreach ($ws in @("shared", "trading-research", "options-pricing")) {
        Copy-Item -Path (Join-Path $WorkflowDir "memory\canonical\$ws.json") -Destination (Join-Path $TempWf "memory\canonical\$ws.json") -Force
    }
    [void](Run-Wf @("init"))

    # Swarm add checks on empty isolated tasks/
    $hAllowSwarm = Invoke-Hook '{"toolCall":{"name":"swarm","args":{"action":"add","name":"researcher"}}}'
    Assert-True ($hAllowSwarm.decision -eq "allow") "pretool-guard allows valid single swarm add"

    $hDenySwarmCap = Invoke-Hook '{"toolCall":{"name":"swarm","args":{"action":"add","name":"researcher","n":4}}}'
    Assert-True ($hDenySwarmCap.decision -eq "deny") "pretool-guard denies swarm add exceeding max_concurrent_workers"

    $hDenySwarmDyn = Invoke-Hook '{"toolCall":{"name":"swarm","args":{"action":"add","name":"researcher-aux","n":2}}}'
    Assert-True ($hDenySwarmDyn.decision -eq "deny") "pretool-guard denies dynamic helper swarm add with n=2"

    $hDenyTasks3Bld = Invoke-Hook '{"toolCall":{"name":"swarm","args":{"action":"add","tasks":[{"name":"builder"},{"name":"builder"},{"name":"builder"}]}}}'
    Assert-True ($hDenyTasks3Bld.decision -eq "deny") "pretool-guard denies tasks array exceeding max_concurrent_builders"

    $r1 = Run-Wf @("register-task","-TaskId","CI-W1","-Workstream","shared","-AssignedAgent","researcher","-Status","running","-Title","CI1")
    $r2 = Run-Wf @("register-task","-TaskId","CI-W2","-Workstream","shared","-AssignedAgent","builder","-Status","running","-Title","CI2","-FileOwnership","ci/a.txt,ci/sub/")
    $r3 = Run-Wf @("register-task","-TaskId","CI-W3","-Workstream","shared","-AssignedAgent","impl-test-reviewer","-Status","running","-Title","CI3")
    Assert-True ($r1.code -eq 0 -and $r2.code -eq 0 -and $r3.code -eq 0) "workflow.ps1 allows up to 3 concurrent workers"

    $hDenyAtCap = Invoke-Hook '{"toolCall":{"name":"swarm","args":{"action":"add","name":"reviewer-aux"}}}'
    Assert-True ($hDenyAtCap.decision -eq "deny") "pretool-guard denies single swarm add at 3/3 active workers"

    $r4 = Run-Wf @("register-task","-TaskId","CI-W4","-Workstream","shared","-AssignedAgent","domain-evidence-reviewer","-Status","running","-Title","CI4")
    Assert-True ($r4.code -ne 0 -and $r4.output -match "ENFORCED LIMIT") "workflow.ps1 blocks 4th concurrent worker"

    [void](Run-Wf @("update-task","-TaskId","CI-W3","-Status","completed"))
    $rOverlap = Run-Wf @("register-task","-TaskId","CI-B2","-Workstream","shared","-AssignedAgent","builder-aux","-Status","running","-Title","CIB2","-FileOwnership","ci/a.txt")
    Assert-True ($rOverlap.code -ne 0 -and $rOverlap.output -match "ENFORCED OWNERSHIP CONFLICT") "workflow.ps1 blocks overlapping builder ownership"

    $rDisjoint = Run-Wf @("register-task","-TaskId","CI-B2","-Workstream","shared","-AssignedAgent","builder-aux","-Status","running","-Title","CIB2","-FileOwnership","ci/b.txt")
    Assert-True ($rDisjoint.code -eq 0) "workflow.ps1 allows disjoint builder-aux ownership"

    $hDenyBldAtCap = Invoke-Hook '{"toolCall":{"name":"swarm","args":{"action":"add","name":"builder"}}}'
    Assert-True ($hDenyBldAtCap.decision -eq "deny") "pretool-guard denies single builder swarm add at 2/2 active builders"

    [void](Run-Wf @("update-task","-TaskId","CI-W1","-Status","completed"))
    $hAllowResFree = Invoke-Hook '{"toolCall":{"name":"swarm","args":{"action":"add","name":"researcher"}}}'
    Assert-True ($hAllowResFree.decision -eq "allow") "pretool-guard allows single researcher swarm add when 1 slot free"

    $rDyn2 = Run-Wf @("register-task","-TaskId","CI-B3","-Workstream","shared","-AssignedAgent","builder-aux","-Status","running","-Title","CIB3","-FileOwnership","ci/c.txt")
    Assert-True ($rDyn2.code -ne 0 -and $rDyn2.output -match "ENFORCED LIMIT") "workflow.ps1 blocks 2nd dynamic builder helper"

    $rRoundNeg = Run-Wf @("update-task","-TaskId","CI-W2","-CorrectionRound","-1")
    Assert-True ($rRoundNeg.code -ne 0 -and $rRoundNeg.output -match "ENFORCED POLICY") "workflow.ps1 blocks negative correction_round"

    $rRound3 = Run-Wf @("update-task","-TaskId","CI-W2","-CorrectionRound","3")
    Assert-True ($rRound3.code -ne 0 -and $rRound3.output -match "ENFORCED LIMIT") "workflow.ps1 blocks correction_round > 2"

    $rNonLead = Run-Wf @("resolve-memory","-Actor","researcher","-Action","accept","-ProposalId","PROP-NONEXISTENT")
    Assert-True ($rNonLead.code -ne 0 -and $rNonLead.output -match "ENFORCED POLICY") "workflow.ps1 blocks non-lead resolve-memory"

    [void](Run-Wf @("propose-memory","-ProposalId","CI-PROP-1","-Origin","researcher:CI-W1","-Workstream","shared","-RecordType","verified_finding","-Title","CI Prop"))
    $rRes1 = Run-Wf @("resolve-memory","-Actor","lead","-Action","accept","-ProposalId","CI-PROP-1")
    $rRes2 = Run-Wf @("resolve-memory","-Actor","lead","-Action","accept","-ProposalId","CI-PROP-1")
    Assert-True ($rRes1.code -eq 0 -and $rRes2.code -ne 0 -and $rRes2.output -match "ENFORCED IMMUTABILITY") "workflow.ps1 blocks re-resolving an already resolved proposal"

    $rBadRevRole = Run-Wf @("submit-review","-ReviewId","CI-REV-BAD","-TaskId","CI-W2","-Workstream","shared","-AssignedAgent","bogus-role","-Verdict","pass")
    Assert-True ($rBadRevRole.code -ne 0 -and $rBadRevRole.output -match "ENFORCED POLICY") "workflow.ps1 blocks invalid reviewer role in submit-review"

    $rOwnOk = Run-Wf @("verify-ownership","-TaskId","CI-W2","-ChangedFiles","ci/a.txt")
    Assert-True ($rOwnOk.code -eq 0) "workflow.ps1 verify-ownership allows declared file_ownership"

    $rOwnBad = Run-Wf @("verify-ownership","-TaskId","CI-W2","-ChangedFiles","ci/outside.txt")
    Assert-True ($rOwnBad.code -ne 0 -and $rOwnBad.output -match "ENFORCED OWNERSHIP VIOLATION") "workflow.ps1 verify-ownership blocks outside file_ownership"

    $rOwnTrav = Run-Wf @("verify-ownership","-TaskId","CI-W2","-ChangedFiles","ci/sub/../../outside.txt")
    Assert-True ($rOwnTrav.code -ne 0 -and $rOwnTrav.output -match "ENFORCED OWNERSHIP VIOLATION") "workflow.ps1 verify-ownership blocks .. traversal"

    $rOwnEmpty = Run-Wf @("verify-ownership","-TaskId","CI-W2")
    Assert-True ($rOwnEmpty.code -ne 0 -and $rOwnEmpty.output -match "ENFORCED POLICY") "workflow.ps1 verify-ownership requires non-empty ChangedFiles"
} finally {
    Remove-Item -Recurse -Force -LiteralPath $TempRoot -ErrorAction SilentlyContinue
}

if ($failures.Count -gt 0) {
    Write-Error "Workflow setup verification failed with $($failures.Count) failure(s)."
    exit 1
}
Write-Output "ALL WORKFLOW SETUP CHECKS PASSED."
exit 0
