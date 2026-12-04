<#
.SYNOPSIS
    QTLab Multi-Agent Workflow Ledger & Shared-Memory CLI (Windows PowerShell 5.1 compatible).
.DESCRIPTION
    Provides exclusive-locked, atomic JSON operations for task leases, concurrency & dynamic-helper
    enforcement, builder file-ownership checks, correction-round caps, worker memory proposals,
    Lead-only canonical memory resolution with immutable history, independent review recording,
    handoff records, and deterministic Markdown rendering (DASHBOARD.md & SHARED_MEMORY.md).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("init", "register-task", "update-task", "propose-memory", "resolve-memory", "submit-review", "record-handoff", "verify-ownership", "render", "status")]
    [string]$Command,

    [string]$TaskId = "",
    [string]$ParentId = "",
    [string]$Workstream = "shared",
    [string]$AssignedAgent = "",
    [string]$RunId = "",
    [string]$Status = "",
    [string]$Title = "",
    [string]$Summary = "",
    [string]$Content = "",
    [string]$RecordType = "",
    [string]$Origin = "",
    [string]$Actor = "",
    [string]$ProposalId = "",
    [string]$Action = "",
    [string]$Supersedes = "",
    [string]$ConflictsWith = "",
    [string]$ResolutionNote = "",
    [string]$ReviewId = "",
    [string]$Verdict = "",
    [string]$FromAgent = "",
    [string]$ToAgent = "",
    [string]$NextAction = "",
    [int]$CorrectionRound = 0,
    [switch]$IndependentInitial,
    [string[]]$Inputs = @(),
    [string[]]$FileOwnership = @(),
    [string[]]$ArtifactPaths = @(),
    [string[]]$CommandsExecuted = @(),
    [string[]]$ObservedResults = @(),
    [string[]]$Findings = @(),
    [string[]]$ReproducibleDefects = @(),
    [string[]]$Blockers = @(),
    [string[]]$EvidenceRefs = @(),
    [string[]]$Assumptions = @(),
    [string[]]$ChangedFiles = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$WorkflowDir = Split-Path -Parent $ScriptDir
$RepoRoot = Split-Path -Parent $WorkflowDir
$ConfigPath = Join-Path $WorkflowDir "config.json"
$LockPath = Join-Path $WorkflowDir ".lock"

$TasksDir = Join-Path $WorkflowDir "tasks"
$HandoffsDir = Join-Path $WorkflowDir "handoffs"
$MemoryDir = Join-Path $WorkflowDir "memory"
$CanonicalDir = Join-Path $MemoryDir "canonical"
$ProposalsDir = Join-Path $MemoryDir "proposals"
$HistoryDir = Join-Path $MemoryDir "history"
$ReviewsDir = Join-Path $MemoryDir "reviews"
$ProtectedEvalDir = Join-Path $MemoryDir "protected_eval"
$VerificationDir = Join-Path $WorkflowDir "verification"

$DashboardPath = Join-Path $WorkflowDir "DASHBOARD.md"
$SharedMemoryPath = Join-Path $MemoryDir "SHARED_MEMORY.md"

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Get-IsoTimestamp {
    return (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
}

function Write-TextAtomic {
    param([string]$Path, [string]$Text)
    $dir = Split-Path -Parent $Path
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    $tmp = "$Path.tmp.$([System.Guid]::NewGuid().ToString('N'))"
    [System.IO.File]::WriteAllText($tmp, $Text, $Utf8NoBom)
    [System.IO.File]::Copy($tmp, $Path, $true)
    Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
}

function Read-JsonFile {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $null }
    $raw = [System.IO.File]::ReadAllText($Path, $Utf8NoBom)
    if ([string]::IsNullOrWhiteSpace($raw)) { return $null }
    return ($raw | ConvertFrom-Json)
}

function Write-JsonAtomic {
    param([string]$Path, $Object)
    $json = $Object | ConvertTo-Json -Depth 12
    Write-TextAtomic -Path $Path -Text ($json + "`n")
}

function Invoke-WithLock {
    param([scriptblock]$Body)
    if (-not (Test-Path $WorkflowDir)) {
        New-Item -ItemType Directory -Path $WorkflowDir -Force | Out-Null
    }
    $stream = $null
    $deadline = (Get-Date).AddSeconds(10)
    while ($null -eq $stream) {
        try {
            $stream = [System.IO.File]::Open($LockPath, [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
        } catch {
            if ((Get-Date) -gt $deadline) {
                throw "Timed out waiting for exclusive workflow lock: $LockPath"
            }
            Start-Sleep -Milliseconds 50
        }
    }
    try {
        & $Body
    } finally {
        if ($null -ne $stream) {
            $stream.Close()
            $stream.Dispose()
        }
    }
}

function Normalize-RelPath {
    param([string]$PathStr)
    if ([string]::IsNullOrWhiteSpace($PathStr)) { return "" }
    $p = $PathStr.Trim().Replace("\", "/")
    $parts = $p -split "/"
    $stack = New-Object System.Collections.Generic.List[string]
    foreach ($part in $parts) {
        if ([string]::IsNullOrEmpty($part) -or $part -eq ".") { continue }
        if ($part -eq "..") {
            if ($stack.Count -eq 0) {
                throw "ENFORCED POLICY: Path '$PathStr' traverses above repository root."
            }
            $stack.RemoveAt($stack.Count - 1)
            continue
        }
        $stack.Add($part.ToLowerInvariant())
    }
    return ($stack -join "/")
}

function Normalize-PathList {
    param([string[]]$Items)
    $out = @()
    foreach ($item in @($Items)) {
        if ([string]::IsNullOrWhiteSpace($item)) { continue }
        foreach ($part in ($item -split ",")) {
            $trimmed = $part.Trim()
            if (-not [string]::IsNullOrWhiteSpace($trimmed)) {
                $out += $trimmed
            }
        }
    }
    return @($out)
}

function Test-PathOverlap {
    param([string]$A, [string]$B)
    $na = Normalize-RelPath $A
    $nb = Normalize-RelPath $B
    if ([string]::IsNullOrEmpty($na) -or [string]::IsNullOrEmpty($nb)) { return $false }
    if ($na -eq $nb) { return $true }
    if ($na.StartsWith($nb + "/") -or $nb.StartsWith($na + "/")) { return $true }
    return $false
}

function Get-Config {
    $cfg = Read-JsonFile -Path $ConfigPath
    if ($null -eq $cfg) {
        throw "Missing workflow config at $ConfigPath"
    }
    return $cfg
}

function Ensure-Directories {
    foreach ($d in @($TasksDir, $HandoffsDir, $MemoryDir, $CanonicalDir, $ProposalsDir, $HistoryDir, $ReviewsDir, $ProtectedEvalDir, $VerificationDir)) {
        if (-not (Test-Path $d)) {
            New-Item -ItemType Directory -Path $d -Force | Out-Null
        }
    }
    foreach ($ws in @("shared", "trading-research", "options-pricing")) {
        $p = Join-Path $CanonicalDir "$ws.json"
        if (-not (Test-Path $p)) {
            $initStore = [ordered]@{
                workstream  = $ws
                updated_at  = Get-IsoTimestamp
                records     = @()
            }
            Write-JsonAtomic -Path $p -Object $initStore
        }
    }
}

function Get-AllTasks {
    $list = @()
    if (-not (Test-Path $TasksDir)) { return @() }
    $files = Get-ChildItem -Path $TasksDir -Filter "*.json" -ErrorAction SilentlyContinue | Sort-Object Name
    foreach ($f in $files) {
        $obj = Read-JsonFile -Path $f.FullName
        if ($null -ne $obj) { $list += $obj }
    }
    return @($list)
}

function Get-AllProposals {
    $list = @()
    if (-not (Test-Path $ProposalsDir)) { return @() }
    $files = Get-ChildItem -Path $ProposalsDir -Filter "*.json" -ErrorAction SilentlyContinue | Sort-Object Name
    foreach ($f in $files) {
        $obj = Read-JsonFile -Path $f.FullName
        if ($null -ne $obj) { $list += $obj }
    }
    return @($list)
}

function Get-AllReviews {
    $list = @()
    if (-not (Test-Path $ReviewsDir)) { return @() }
    $files = Get-ChildItem -Path $ReviewsDir -Filter "*.json" -ErrorAction SilentlyContinue | Sort-Object Name
    foreach ($f in $files) {
        $obj = Read-JsonFile -Path $f.FullName
        if ($null -ne $obj) { $list += $obj }
    }
    return @($list)
}

function Get-AllHandoffs {
    $list = @()
    if (-not (Test-Path $HandoffsDir)) { return @() }
    $files = Get-ChildItem -Path $HandoffsDir -Filter "*.json" -ErrorAction SilentlyContinue | Sort-Object Name
    foreach ($f in $files) {
        $obj = Read-JsonFile -Path $f.FullName
        if ($null -ne $obj) { $list += $obj }
    }
    return @($list)
}

function Get-AgentMeta {
    param([string]$AgentName, $Cfg)
    if ($AgentName -eq $Cfg.roster.lead) {
        return [ordered]@{ is_lead = $true; is_dynamic = $false; helper_class = "lead"; is_builder = $false }
    }
    if ($Cfg.roster.static_workers -contains $AgentName) {
        return [ordered]@{
            is_lead      = $false
            is_dynamic   = $false
            helper_class = if ($AgentName -eq "builder") { "builder" } elseif ($AgentName -eq "researcher") { "researcher" } else { "reviewer" }
            is_builder   = ($AgentName -eq "builder")
        }
    }
    foreach ($cls in @("researcher", "builder", "reviewer")) {
        $dyn = $Cfg.roster.dynamic_helpers.$cls
        if ($AgentName -eq $dyn.name) {
            return [ordered]@{
                is_lead      = $false
                is_dynamic   = $true
                helper_class = $cls
                is_builder   = ($cls -eq "builder")
            }
        }
    }
    throw "Unknown agent '$AgentName'. Valid agents: lead, researcher, builder, impl-test-reviewer, domain-evidence-reviewer, researcher-aux, builder-aux, reviewer-aux."
}

function Assert-TaskConstraints {
    param($CandidateTask, $AllTasks, $Cfg)

    if (-not ($Cfg.workstreams -contains $CandidateTask.workstream)) {
        throw "Invalid workstream '$($CandidateTask.workstream)'. Valid: $($Cfg.workstreams -join ', ')."
    }

    if ($CandidateTask.correction_round -lt 0) {
        throw "ENFORCED POLICY: correction_round ($($CandidateTask.correction_round)) cannot be negative."
    }
    if ($CandidateTask.correction_round -gt [int]$Cfg.limits.max_correction_rounds) {
        throw "ENFORCED LIMIT: correction_round ($($CandidateTask.correction_round)) exceeds max_correction_rounds ($($Cfg.limits.max_correction_rounds)). Escalate unresolved failure to the user with evidence and options instead of looping."
    }

    $meta = Get-AgentMeta -AgentName $CandidateTask.assigned_agent -Cfg $Cfg
    if ($meta.is_lead) { return }

    if ($CandidateTask.status -ne "running") { return }

    $otherRunningWorkers = @($AllTasks | Where-Object {
        $_.task_id -ne $CandidateTask.task_id -and
        $_.status -eq "running" -and
        $_.assigned_agent -ne $Cfg.roster.lead
    })

    if (($otherRunningWorkers.Count + 1) -gt [int]$Cfg.limits.max_concurrent_workers) {
        $activeIds = ($otherRunningWorkers | ForEach-Object { "$($_.task_id)($($_.assigned_agent))" }) -join ", "
        throw "ENFORCED LIMIT: Cannot start '$($CandidateTask.task_id)' ($($CandidateTask.assigned_agent)). Active workers ($($otherRunningWorkers.Count)) would exceed max_concurrent_workers ($($Cfg.limits.max_concurrent_workers)). Currently running: $activeIds"
    }

    if ($meta.is_dynamic) {
        $sameClassDynamic = @($otherRunningWorkers | Where-Object {
            $_.is_dynamic -eq $true -and $_.helper_class -eq $meta.helper_class
        })
        $cap = [int]$Cfg.roster.dynamic_helpers.($meta.helper_class).max_active
        if (($sameClassDynamic.Count + 1) -gt $cap) {
            throw "ENFORCED LIMIT: Dynamic helper class '$($meta.helper_class)' already at cap ($cap). Release existing helper before activating another."
        }
    }

    if ($meta.is_builder) {
        $otherRunningBuilders = @($otherRunningWorkers | Where-Object {
            $_.assigned_agent -eq "builder" -or $_.assigned_agent -eq "builder-aux"
        })
        if (($otherRunningBuilders.Count + 1) -gt [int]$Cfg.limits.max_concurrent_builders) {
            throw "ENFORCED LIMIT: Concurrent builders would exceed max_concurrent_builders ($($Cfg.limits.max_concurrent_builders))."
        }
        $candFiles = @($CandidateTask.file_ownership)
        if ($candFiles.Count -eq 0) {
            throw "ENFORCED POLICY: Running builder task '$($CandidateTask.task_id)' must declare non-empty file_ownership."
        }
        foreach ($ob in $otherRunningBuilders) {
            foreach ($cf in $candFiles) {
                foreach ($of in @($ob.file_ownership)) {
                    if (Test-PathOverlap -A $cf -B $of) {
                        throw "ENFORCED OWNERSHIP CONFLICT: Builder '$($CandidateTask.task_id)' path '$cf' overlaps with running builder '$($ob.task_id)' path '$of'."
                    }
                }
            }
        }
    }
}

function Render-Views {
    param($Cfg)
    $tasks = @(Get-AllTasks)
    $proposals = @(Get-AllProposals)
    $reviews = @(Get-AllReviews)
    $handoffs = @(Get-AllHandoffs)
    $now = Get-IsoTimestamp

    # --- Render DASHBOARD.md ---
    $runningWorkers = @($tasks | Where-Object { $_.status -eq "running" -and $_.assigned_agent -ne $Cfg.roster.lead })
    $runningBuilders = @($runningWorkers | Where-Object { $_.assigned_agent -eq "builder" -or $_.assigned_agent -eq "builder-aux" })
    $dynRes = @($runningWorkers | Where-Object { $_.is_dynamic -eq $true -and $_.helper_class -eq "researcher" }).Count
    $dynBld = @($runningWorkers | Where-Object { $_.is_dynamic -eq $true -and $_.helper_class -eq "builder" }).Count
    $dynRev = @($runningWorkers | Where-Object { $_.is_dynamic -eq $true -and $_.helper_class -eq "reviewer" }).Count

    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine("# QTLab Workflow Dashboard")
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("_Auto-generated by ``.workflow/scripts/workflow.ps1`` at ``$now``._")
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("## Capacity & Active Leases")
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("| Pool | Active | Limit |")
    [void]$sb.AppendLine("| :--- | ---: | ---: |")
    [void]$sb.AppendLine("| Concurrent Workers (excl. Lead) | $($runningWorkers.Count) | $($Cfg.limits.max_concurrent_workers) |")
    [void]$sb.AppendLine("| Concurrent Builders | $($runningBuilders.Count) | $($Cfg.limits.max_concurrent_builders) |")
    [void]$sb.AppendLine('| Dynamic Researcher (`researcher-aux`) | ' + $dynRes + ' | ' + $Cfg.roster.dynamic_helpers.researcher.max_active + ' |')
    [void]$sb.AppendLine('| Dynamic Builder (`builder-aux`) | ' + $dynBld + ' | ' + $Cfg.roster.dynamic_helpers.builder.max_active + ' |')
    [void]$sb.AppendLine('| Dynamic Reviewer (`reviewer-aux`) | ' + $dynRev + ' | ' + $Cfg.roster.dynamic_helpers.reviewer.max_active + ' |')
    [void]$sb.AppendLine("| Max Correction Rounds per Task | — | $($Cfg.limits.max_correction_rounds) |")
    [void]$sb.AppendLine("")

    foreach ($st in @("running", "queued", "blocked", "failed", "completed", "released")) {
        $group = @($tasks | Where-Object { $_.status -eq $st })
        [void]$sb.AppendLine("## Tasks: $($st.ToUpperInvariant()) ($($group.Count))")
        [void]$sb.AppendLine("")
        if ($group.Count -eq 0) {
            [void]$sb.AppendLine("_None._")
            [void]$sb.AppendLine("")
        } else {
            [void]$sb.AppendLine("| Task ID | Parent | Workstream | Agent | Run ID | Round | File Ownership | Artifacts | Next Action |")
            [void]$sb.AppendLine("| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- |")
            foreach ($t in $group) {
                $own = if (@($t.file_ownership).Count -gt 0) { (@($t.file_ownership) -join ", ") } else { "—" }
                $art = if (@($t.artifact_paths).Count -gt 0) { (@($t.artifact_paths) -join ", ") } else { "—" }
                $rid = if ([string]::IsNullOrWhiteSpace($t.run_id)) { "—" } else { "``$($t.run_id)``" }
                $par = if ([string]::IsNullOrWhiteSpace($t.parent_id)) { "—" } else { $t.parent_id }
                $nxt = if ([string]::IsNullOrWhiteSpace($t.next_action)) { "—" } else { $t.next_action }
                [void]$sb.AppendLine("| ``$($t.task_id)`` | $par | $($t.workstream) | $($t.assigned_agent) | $rid | $($t.correction_round) | $own | $art | $nxt |")
            }
            [void]$sb.AppendLine("")
        }
    }

    $pendingProps = @($proposals | Where-Object { $_.status -eq "proposed" -or $_.status -eq "conflicting" })
    [void]$sb.AppendLine("## Pending / Conflicting Memory Proposals ($($pendingProps.Count))")
    [void]$sb.AppendLine("")
    if ($pendingProps.Count -eq 0) {
        [void]$sb.AppendLine("_None._")
        [void]$sb.AppendLine("")
    } else {
        [void]$sb.AppendLine("| Proposal ID | Workstream | Type | Status | Origin | Title | Conflicts With |")
        [void]$sb.AppendLine("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        foreach ($p in $pendingProps) {
            $cw = if ([string]::IsNullOrWhiteSpace($p.conflicts_with)) { "—" } else { $p.conflicts_with }
            [void]$sb.AppendLine("| ``$($p.id)`` | $($p.workstream) | $($p.record_type) | $($p.status) | $($p.origin) | $($p.title) | $cw |")
        }
        [void]$sb.AppendLine("")
    }

    Write-TextAtomic -Path $DashboardPath -Text $sb.ToString()

    # --- Render SHARED_MEMORY.md ---
    $ms = New-Object System.Text.StringBuilder
    [void]$ms.AppendLine("# QTLab Shared Memory Store")
    [void]$ms.AppendLine("")
    [void]$ms.AppendLine("_Auto-generated by ``.workflow/scripts/workflow.ps1`` at ``$now``. Canonical records live under ``.workflow/memory/canonical/*.json``; immutable history under ``.workflow/memory/history/``._")
    [void]$ms.AppendLine("")

    foreach ($ws in @("shared", "trading-research", "options-pricing")) {
        $store = Read-JsonFile -Path (Join-Path $CanonicalDir "$ws.json")
        $recs = @(if ($null -ne $store -and $null -ne $store.records) { $store.records })
        [void]$ms.AppendLine("## Section: ``$ws`` ($($recs.Count) records)")
        [void]$ms.AppendLine("")
        if ($recs.Count -eq 0) {
            [void]$ms.AppendLine("_No canonical records yet._")
            [void]$ms.AppendLine("")
        } else {
            [void]$ms.AppendLine("| ID | Type | Status | Ver | Origin | Title | Evidence | Assumptions | Timestamp |")
            [void]$ms.AppendLine("| :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |")
            foreach ($r in $recs) {
                $ev = if (@($r.evidence_refs).Count -gt 0) { (@($r.evidence_refs) -join "; ") } else { "—" }
                $as = if (@($r.assumptions).Count -gt 0) { (@($r.assumptions) -join "; ") } else { "—" }
                [void]$ms.AppendLine("| ``$($r.id)`` | $($r.record_type) | **$($r.status)** | v$($r.version) | $($r.origin) | $($r.title): $($r.content) | $ev | $as | $($r.timestamp) |")
            }
            [void]$ms.AppendLine("")
        }
    }

    [void]$ms.AppendLine("## Preserved Independent Reviews ($($reviews.Count))")
    [void]$ms.AppendLine("")
    if ($reviews.Count -eq 0) {
        [void]$ms.AppendLine("_No reviews recorded yet._")
        [void]$ms.AppendLine("")
    } else {
        [void]$ms.AppendLine("| Review ID | Task ID | Workstream | Reviewer | Run ID | Independent Initial | Verdict | Reproducible Defects | Timestamp |")
        [void]$ms.AppendLine("| :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- |")
        foreach ($rv in $reviews) {
            $def = if (@($rv.reproducible_defects).Count -gt 0) { (@($rv.reproducible_defects) -join "; ") } else { "None" }
            [void]$ms.AppendLine("| ``$($rv.review_id)`` | ``$($rv.task_id)`` | $($rv.workstream) | $($rv.reviewer) | ``$($rv.run_id)`` | $($rv.independent_initial) | **$($rv.verdict)** | $def | $($rv.timestamp) |")
        }
        [void]$ms.AppendLine("")
    }

    [void]$ms.AppendLine("## Open Proposals & Conflicting Proposals ($($pendingProps.Count))")
    [void]$ms.AppendLine("")
    if ($pendingProps.Count -eq 0) {
        [void]$ms.AppendLine("_No pending or conflicting proposals._")
        [void]$ms.AppendLine("")
    } else {
        foreach ($p in $pendingProps) {
            $ev = if (@($p.evidence_refs).Count -gt 0) { (@($p.evidence_refs) -join ", ") } else { "none" }
            $as = if (@($p.assumptions).Count -gt 0) { (@($p.assumptions) -join "; ") } else { "none" }
            $cw = if ([string]::IsNullOrWhiteSpace($p.conflicts_with)) { "none" } else { $p.conflicts_with }
            [void]$ms.AppendLine("- **``$($p.id)``** [$($p.workstream) / $($p.record_type) / **$($p.status)**] by ``$($p.origin)`` at ``$($p.timestamp)`` (v$($p.version), conflicts_with: ``$cw``): **$($p.title)** — $($p.content) _(evidence: $ev; assumptions: $as)_")
        }
        [void]$ms.AppendLine("")
    }

    [void]$ms.AppendLine("## Recent Handoffs ($($handoffs.Count))")
    [void]$ms.AppendLine("")
    if ($handoffs.Count -eq 0) {
        [void]$ms.AppendLine("_No handoffs recorded yet._")
        [void]$ms.AppendLine("")
    } else {
        foreach ($h in $handoffs) {
            [void]$ms.AppendLine("- **``$($h.id)``** [$($h.workstream) / $($h.status)] ``$($h.from_agent)`` -> ``$($h.to_agent)`` (task ``$($h.task_id)``) at ``$($h.timestamp)``: $($h.summary)")
        }
        [void]$ms.AppendLine("")
    }

    Write-TextAtomic -Path $SharedMemoryPath -Text $ms.ToString()
}

$Inputs = @(Normalize-PathList -Items $Inputs)
$FileOwnership = @(Normalize-PathList -Items $FileOwnership)
$ArtifactPaths = @(Normalize-PathList -Items $ArtifactPaths)
$EvidenceRefs = @(Normalize-PathList -Items $EvidenceRefs)
$ChangedFiles = @(Normalize-PathList -Items $ChangedFiles)

# --- Main Command Dispatch ---
$HasCorrectionRound = $PSBoundParameters.ContainsKey("CorrectionRound")

Invoke-WithLock {
    $cfg = Get-Config
    Ensure-Directories

    switch ($Command) {
        "init" {
            Render-Views -Cfg $cfg
            Write-Output ([ordered]@{ ok = $true; command = "init"; workflow_dir = $WorkflowDir } | ConvertTo-Json -Compress)
        }

        "register-task" {
            if ([string]::IsNullOrWhiteSpace($TaskId)) { throw "-TaskId is required." }
            if ([string]::IsNullOrWhiteSpace($AssignedAgent)) { throw "-AssignedAgent is required." }
            $taskPath = Join-Path $TasksDir "$TaskId.json"
            if (Test-Path $taskPath) { throw "Task '$TaskId' already exists. Use update-task." }

            $st = if ([string]::IsNullOrWhiteSpace($Status)) { "queued" } else { $Status }
            $validStatuses = @("queued", "running", "blocked", "failed", "completed", "released")
            if (-not ($validStatuses -contains $st)) { throw "Invalid status '$st'." }

            $meta = Get-AgentMeta -AgentName $AssignedAgent -Cfg $cfg
            $now = Get-IsoTimestamp
            $taskObj = [ordered]@{
                task_id           = $TaskId
                parent_id         = $ParentId
                workstream        = $Workstream
                assigned_agent    = $AssignedAgent
                is_dynamic        = $meta.is_dynamic
                helper_class      = $meta.helper_class
                run_id            = $RunId
                status            = $st
                correction_round  = $CorrectionRound
                title             = $Title
                inputs            = @($Inputs)
                file_ownership    = @($FileOwnership)
                artifact_paths    = @($ArtifactPaths)
                commands_executed = @($CommandsExecuted)
                observed_results  = @($ObservedResults)
                findings          = @($Findings)
                blockers          = @($Blockers)
                next_action       = $NextAction
                created_at        = $now
                updated_at        = $now
            }

            $all = @(Get-AllTasks)
            Assert-TaskConstraints -CandidateTask $taskObj -AllTasks $all -Cfg $cfg
            Write-JsonAtomic -Path $taskPath -Object $taskObj
            Render-Views -Cfg $cfg
            Write-Output ([ordered]@{ ok = $true; command = "register-task"; task_id = $TaskId; status = $st; assigned_agent = $AssignedAgent } | ConvertTo-Json -Compress)
        }

        "update-task" {
            if ([string]::IsNullOrWhiteSpace($TaskId)) { throw "-TaskId is required." }
            $taskPath = Join-Path $TasksDir "$TaskId.json"
            if (-not (Test-Path $taskPath)) { throw "Task '$TaskId' not found." }
            $task = Read-JsonFile -Path $taskPath

            if (-not [string]::IsNullOrWhiteSpace($Status)) {
                $validStatuses = @("queued", "running", "blocked", "failed", "completed", "released")
                if (-not ($validStatuses -contains $Status)) { throw "Invalid status '$Status'." }
                $task.status = $Status
            }
            if (-not [string]::IsNullOrWhiteSpace($RunId)) { $task.run_id = $RunId }
            if ($HasCorrectionRound) { $task.correction_round = $CorrectionRound }
            if ($FileOwnership.Count -gt 0) { $task.file_ownership = @($FileOwnership) }
            if ($ArtifactPaths.Count -gt 0) { $task.artifact_paths = @($task.artifact_paths) + @($ArtifactPaths) | Select-Object -Unique }
            if ($CommandsExecuted.Count -gt 0) { $task.commands_executed = @($task.commands_executed) + @($CommandsExecuted) }
            if ($ObservedResults.Count -gt 0) { $task.observed_results = @($task.observed_results) + @($ObservedResults) }
            if ($Findings.Count -gt 0) { $task.findings = @($task.findings) + @($Findings) }
            if ($Blockers.Count -gt 0) { $task.blockers = @($Blockers) }
            if (-not [string]::IsNullOrWhiteSpace($NextAction)) { $task.next_action = $NextAction }
            $task.updated_at = Get-IsoTimestamp

            $all = @(Get-AllTasks)
            Assert-TaskConstraints -CandidateTask $task -AllTasks $all -Cfg $cfg
            Write-JsonAtomic -Path $taskPath -Object $task
            Render-Views -Cfg $cfg
            Write-Output ([ordered]@{ ok = $true; command = "update-task"; task_id = $TaskId; status = $task.status; run_id = $task.run_id } | ConvertTo-Json -Compress)
        }

        "propose-memory" {
            if ([string]::IsNullOrWhiteSpace($ProposalId)) {
                $ProposalId = "PROP-" + (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss") + "-" + ([System.Guid]::NewGuid().ToString("N").Substring(0, 6))
            }
            if ([string]::IsNullOrWhiteSpace($Origin)) { throw "-Origin is required (e.g., researcher:run_id:task_id)." }
            if ([string]::IsNullOrWhiteSpace($RecordType)) { throw "-RecordType is required." }
            $validTypes = @("decision", "verified_finding", "hypothesis", "schema_convention", "interface_dependency", "open_question", "conflict")
            if (-not ($validTypes -contains $RecordType)) { throw "Invalid RecordType '$RecordType'. Valid: $($validTypes -join ', ')." }
            if (-not ($cfg.workstreams -contains $Workstream)) { throw "Invalid workstream '$Workstream'." }
            if ([string]::IsNullOrWhiteSpace($Title)) { throw "-Title is required." }

            $propPath = Join-Path $ProposalsDir "$ProposalId.json"
            if (Test-Path $propPath) {
                throw "ENFORCED NO-OVERWRITE: Proposal '$ProposalId' already exists. Create a new proposal ID."
            }

            $prop = [ordered]@{
                id              = $ProposalId
                origin          = $Origin
                workstream      = $Workstream
                record_type     = $RecordType
                status          = "proposed"
                title           = $Title
                content         = $Content
                evidence_refs   = @($EvidenceRefs)
                assumptions     = @($Assumptions)
                supersedes      = $Supersedes
                conflicts_with  = $ConflictsWith
                timestamp       = Get-IsoTimestamp
                version         = 1
            }

            Write-JsonAtomic -Path $propPath -Object $prop
            Render-Views -Cfg $cfg
            Write-Output ([ordered]@{ ok = $true; command = "propose-memory"; proposal_id = $ProposalId; path = $propPath } | ConvertTo-Json -Compress)
        }

        "resolve-memory" {
            if ($Actor -ne "lead") {
                throw "ENFORCED POLICY: Only Actor='lead' may resolve canonical shared memory proposals."
            }
            if ([string]::IsNullOrWhiteSpace($ProposalId)) { throw "-ProposalId is required." }
            $validActions = @("accept", "reject", "supersede", "mark_conflict")
            if (-not ($validActions -contains $Action)) { throw "Invalid -Action '$Action'. Valid: $($validActions -join ', ')." }

            $propPath = Join-Path $ProposalsDir "$ProposalId.json"
            if (-not (Test-Path $propPath)) { throw "Proposal '$ProposalId' not found." }
            $prop = Read-JsonFile -Path $propPath
            if ($prop.status -notin @("proposed", "conflicting")) {
                throw "ENFORCED IMMUTABILITY: Proposal '$ProposalId' is already resolved (status='$($prop.status)')."
            }
            $now = Get-IsoTimestamp

            $wsPath = Join-Path $CanonicalDir "$($prop.workstream).json"
            $store = Read-JsonFile -Path $wsPath
            $records = @($store.records)

            # Archive immutable history snapshot before mutation
            $histId = "HIST-" + (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss") + "-" + $ProposalId + "-" + $Action
            $histPath = Join-Path $HistoryDir "$histId.json"
            Write-JsonAtomic -Path $histPath -Object ([ordered]@{
                history_id      = $histId
                timestamp       = $now
                actor           = $Actor
                action          = $Action
                proposal_before = $prop
                resolution_note = $ResolutionNote
            })

            if ($Action -eq "accept" -or $Action -eq "supersede") {
                $newVersion = 1
                $supTarget = if (-not [string]::IsNullOrWhiteSpace($Supersedes)) { $Supersedes } else { $prop.supersedes }
                $canonId = "MEM-" + $ProposalId

                if (-not [string]::IsNullOrWhiteSpace($supTarget)) {
                    $found = $false
                    foreach ($r in $records) {
                        if ($r.id -eq $supTarget) {
                            $r.status = "superseded"
                            $r | Add-Member -NotePropertyName "superseded_by" -NotePropertyValue $canonId -Force
                            $newVersion = ([int]$r.version) + 1
                            $found = $true
                        }
                    }
                    if (-not $found) { throw "Cannot supersede '$supTarget': record not found in canonical/$($prop.workstream).json." }
                }

                $newRec = [ordered]@{
                    id              = $canonId
                    proposal_id     = $prop.id
                    origin          = $prop.origin
                    accepted_by     = $Actor
                    workstream      = $prop.workstream
                    record_type     = $prop.record_type
                    status          = "accepted"
                    title           = $prop.title
                    content         = $prop.content
                    evidence_refs   = @(Normalize-PathList -Items @($prop.evidence_refs))
                    assumptions     = @($prop.assumptions)
                    supersedes      = $supTarget
                    resolution_note = $ResolutionNote
                    timestamp       = $now
                    version         = $newVersion
                }
                $records += $newRec
                $store.records = @($records)
                $store.updated_at = $now
                Write-JsonAtomic -Path $wsPath -Object $store

                $prop.status = "accepted"
                $prop | Add-Member -NotePropertyName "resolved_at" -NotePropertyValue $now -Force
                $prop | Add-Member -NotePropertyName "resolved_by" -NotePropertyValue $Actor -Force
                $prop | Add-Member -NotePropertyName "canonical_id" -NotePropertyValue $canonId -Force
                $prop | Add-Member -NotePropertyName "resolution_note" -NotePropertyValue $ResolutionNote -Force
                Write-JsonAtomic -Path $propPath -Object $prop
            } elseif ($Action -eq "reject") {
                $prop.status = "rejected"
                $prop | Add-Member -NotePropertyName "resolved_at" -NotePropertyValue $now -Force
                $prop | Add-Member -NotePropertyName "resolved_by" -NotePropertyValue $Actor -Force
                $prop | Add-Member -NotePropertyName "resolution_note" -NotePropertyValue $ResolutionNote -Force
                Write-JsonAtomic -Path $propPath -Object $prop
            } elseif ($Action -eq "mark_conflict") {
                $prop.status = "conflicting"
                if (-not [string]::IsNullOrWhiteSpace($ConflictsWith)) {
                    $prop.conflicts_with = $ConflictsWith
                }
                $prop | Add-Member -NotePropertyName "resolution_note" -NotePropertyValue $ResolutionNote -Force
                Write-JsonAtomic -Path $propPath -Object $prop

                $confId = "CONF-" + $ProposalId
                $confRec = [ordered]@{
                    id              = $confId
                    proposal_id     = $prop.id
                    origin          = $prop.origin
                    workstream      = $prop.workstream
                    record_type     = "conflict"
                    status          = "conflicting"
                    title           = "Conflict: $($prop.title)"
                    content         = "$($prop.content) [conflicts_with: $($prop.conflicts_with); note: $ResolutionNote]"
                    evidence_refs   = @(Normalize-PathList -Items @($prop.evidence_refs))
                    assumptions     = @($prop.assumptions)
                    timestamp       = $now
                    version         = 1
                }
                $records += $confRec
                $store.records = @($records)
                $store.updated_at = $now
                Write-JsonAtomic -Path $wsPath -Object $store
            }

            Render-Views -Cfg $cfg
            Write-Output ([ordered]@{ ok = $true; command = "resolve-memory"; proposal_id = $ProposalId; action = $Action; history_id = $histId } | ConvertTo-Json -Compress)
        }

        "submit-review" {
            if ([string]::IsNullOrWhiteSpace($ReviewId)) {
                $ReviewId = "REV-" + (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss") + "-" + ([System.Guid]::NewGuid().ToString("N").Substring(0, 6))
            }
            if ([string]::IsNullOrWhiteSpace($TaskId)) { throw "-TaskId is required." }
            if (-not ($cfg.workstreams -contains $Workstream)) { throw "ENFORCED POLICY: Invalid workstream '$Workstream'. Valid: $($cfg.workstreams -join ', ')." }
            if ([string]::IsNullOrWhiteSpace($AssignedAgent)) { throw "-AssignedAgent (reviewer role) is required." }
            $validReviewers = @("impl-test-reviewer", "domain-evidence-reviewer", "reviewer-aux")
            if (-not ($validReviewers -contains $AssignedAgent)) {
                throw "ENFORCED POLICY: Invalid reviewer '$AssignedAgent'. Valid: $($validReviewers -join ', ')."
            }
            $validVerdicts = @("pass", "pass_with_notes", "changes_required", "blocked")
            if (-not ($validVerdicts -contains $Verdict)) { throw "Invalid -Verdict '$Verdict'. Valid: $($validVerdicts -join ', ')." }

            $revPath = Join-Path $ReviewsDir "$ReviewId.json"
            if (Test-Path $revPath) {
                throw "ENFORCED IMMUTABILITY: Review '$ReviewId' already exists and cannot be overwritten."
            }

            $revObj = [ordered]@{
                review_id            = $ReviewId
                task_id              = $TaskId
                workstream           = $Workstream
                reviewer             = $AssignedAgent
                run_id               = $RunId
                independent_initial  = [bool]$IndependentInitial
                verdict              = $Verdict
                findings             = @($Findings)
                reproducible_defects = @($ReproducibleDefects)
                evidence_refs        = @($EvidenceRefs)
                commands_executed    = @($CommandsExecuted)
                assumptions          = @($Assumptions)
                timestamp            = Get-IsoTimestamp
                version              = 1
            }

            Write-JsonAtomic -Path $revPath -Object $revObj
            Render-Views -Cfg $cfg
            Write-Output ([ordered]@{ ok = $true; command = "submit-review"; review_id = $ReviewId; path = $revPath } | ConvertTo-Json -Compress)
        }

        "record-handoff" {
            $hid = "HO-" + (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss") + "-" + ([System.Guid]::NewGuid().ToString("N").Substring(0, 6))
            if ([string]::IsNullOrWhiteSpace($FromAgent) -or [string]::IsNullOrWhiteSpace($ToAgent)) {
                throw "-FromAgent and -ToAgent are required."
            }
            $hObj = [ordered]@{
                id            = $hid
                origin        = if ([string]::IsNullOrWhiteSpace($Origin)) { $FromAgent } else { $Origin }
                workstream    = $Workstream
                status        = if ([string]::IsNullOrWhiteSpace($Status)) { "handed_off" } else { $Status }
                from_agent    = $FromAgent
                to_agent      = $ToAgent
                task_id       = $TaskId
                summary       = $Summary
                evidence_refs = @($EvidenceRefs)
                assumptions   = @($Assumptions)
                timestamp     = Get-IsoTimestamp
                version       = 1
            }
            $hPath = Join-Path $HandoffsDir "$hid.json"
            Write-JsonAtomic -Path $hPath -Object $hObj
            Render-Views -Cfg $cfg
            Write-Output ([ordered]@{ ok = $true; command = "record-handoff"; handoff_id = $hid; path = $hPath } | ConvertTo-Json -Compress)
        }

        "verify-ownership" {
            if ([string]::IsNullOrWhiteSpace($TaskId)) { throw "-TaskId is required." }
            $taskPath = Join-Path $TasksDir "$TaskId.json"
            if (-not (Test-Path $taskPath)) { throw "Task '$TaskId' not found." }
            $task = Read-JsonFile -Path $taskPath
            $owned = @($task.file_ownership)
            if ($owned.Count -eq 0) {
                throw "ENFORCED POLICY: Task '$TaskId' has no declared file_ownership."
            }
            if (@($ChangedFiles).Count -eq 0) {
                throw "ENFORCED POLICY: -ChangedFiles must contain at least one path."
            }
            $violations = @()
            $checked = 0
            foreach ($cf in @($ChangedFiles)) {
                $ncf = Normalize-RelPath $cf
                if ([string]::IsNullOrEmpty($ncf)) { continue }
                $checked++
                $covered = $false
                foreach ($of in $owned) {
                    $nof = Normalize-RelPath $of
                    if ([string]::IsNullOrEmpty($nof)) { continue }
                    if ($ncf -eq $nof -or $ncf.StartsWith($nof + "/")) {
                        $covered = $true
                        break
                    }
                }
                if (-not $covered) {
                    $violations += $cf
                }
            }
            if ($checked -eq 0) {
                throw "ENFORCED POLICY: -ChangedFiles must contain at least one non-empty path."
            }
            if ($violations.Count -gt 0) {
                throw "ENFORCED OWNERSHIP VIOLATION: Task '$TaskId' modified files outside declared file_ownership ($($owned -join ', ')): $($violations -join ', ')"
            }
            Write-Output ([ordered]@{ ok = $true; command = "verify-ownership"; task_id = $TaskId; checked_count = $checked } | ConvertTo-Json -Compress)
        }

        "render" {
            Render-Views -Cfg $cfg
            Write-Output ([ordered]@{ ok = $true; command = "render"; dashboard = $DashboardPath; shared_memory = $SharedMemoryPath } | ConvertTo-Json -Compress)
        }

        "status" {
            $tasks = @(Get-AllTasks)
            $props = @(Get-AllProposals)
            $revs = @(Get-AllReviews)
            $runningWorkers = @($tasks | Where-Object { $_.status -eq "running" -and $_.assigned_agent -ne $cfg.roster.lead })
            $summaryObj = [ordered]@{
                timestamp                 = Get-IsoTimestamp
                active_workers            = $runningWorkers.Count
                max_concurrent_workers    = $cfg.limits.max_concurrent_workers
                active_builders           = @($runningWorkers | Where-Object { $_.assigned_agent -eq "builder" -or $_.assigned_agent -eq "builder-aux" }).Count
                max_concurrent_builders   = $cfg.limits.max_concurrent_builders
                total_tasks               = $tasks.Count
                pending_or_conflict_props = @($props | Where-Object { $_.status -eq "proposed" -or $_.status -eq "conflicting" }).Count
                total_reviews             = $revs.Count
            }
            Write-Output ($summaryObj | ConvertTo-Json -Depth 6)
        }
    }
}
