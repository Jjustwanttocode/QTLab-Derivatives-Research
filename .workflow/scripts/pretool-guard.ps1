<#
.SYNOPSIS
    Antigravity PreToolUse lifecycle hook for QTLab multi-agent workflow guardrails.
.DESCRIPTION
    Reads Antigravity PreToolUse JSON payload from stdin and outputs {"decision":"allow"|"deny", ...}.
    Enforces:
      1. No dynamic subagent may be defined with EnableSubagentTools=true (prevents recursive spawning).
      2. invoke_subagent cannot exceed max_concurrent_workers tracked in .workflow/tasks/*.json.
      3. Direct write_file/edit_file mutations to canonical memory or immutable history are blocked
         (must use exclusive-locked .workflow/scripts/workflow.ps1).
#>
$ErrorActionPreference = "SilentlyContinue"

function Emit-Decision {
    param([string]$Decision, [string]$Reason = "")
    $obj = if ([string]::IsNullOrWhiteSpace($Reason)) {
        [ordered]@{ decision = $Decision }
    } else {
        [ordered]@{ decision = $Decision; reason = $Reason }
    }
    Write-Output ($obj | ConvertTo-Json -Compress)
    exit 0
}

function Get-ToolTargetPath {
    param($ToolArgs)
    if ($null -eq $ToolArgs) { return "" }
    foreach ($k in @("Path", "TargetFile", "path", "target_file")) {
        $prop = $ToolArgs.PSObject.Properties[$k]
        if ($null -ne $prop -and -not [string]::IsNullOrWhiteSpace([string]$prop.Value)) {
            return [string]$prop.Value
        }
    }
    return ""
}

function Normalize-GuardPath {
    param([string]$RawPath)
    if ([string]::IsNullOrWhiteSpace($RawPath)) { return "" }
    $p = $RawPath.Trim().Replace("\", "/")
    $hasLeadingSlash = $p.StartsWith("/")
    $parts = $p -split "/"
    $stack = New-Object System.Collections.Generic.List[string]
    $drivePrefix = ""
    foreach ($part in $parts) {
        if ([string]::IsNullOrEmpty($part) -or $part -eq ".") { continue }
        if ($stack.Count -eq 0 -and $drivePrefix -eq "" -and $part -match "^[A-Za-z]:$") {
            $drivePrefix = $part.ToLowerInvariant()
            continue
        }
        if ($part -eq "..") {
            if ($stack.Count -gt 0 -and $stack[$stack.Count - 1] -ne "..") {
                $stack.RemoveAt($stack.Count - 1)
            } elseif (-not $hasLeadingSlash -and $drivePrefix -eq "") {
                $stack.Add("..")
            }
            continue
        }
        $stack.Add($part.ToLowerInvariant())
    }
    $joined = ($stack -join "/")
    if ($drivePrefix -ne "") {
        if ($joined -eq "") { return $drivePrefix }
        return "$drivePrefix/$joined"
    }
    if ($hasLeadingSlash) { return "/$joined" }
    return $joined
}

try {
    $raw = [Console]::In.ReadToEnd()
    if ([string]::IsNullOrWhiteSpace($raw)) {
        Emit-Decision -Decision "allow"
    }
    $payload = $raw | ConvertFrom-Json
    $toolName = if ($null -ne $payload.toolCall) { [string]$payload.toolCall.name } else { "" }
    $toolArgs = if ($null -ne $payload.toolCall) { $payload.toolCall.args } else { $null }

    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $workflowDir = Split-Path -Parent $scriptDir
    $repoRoot = Split-Path -Parent $workflowDir
    $configPath = Join-Path $workflowDir "config.json"
    $tasksDir = Join-Path $workflowDir "tasks"

    # Rule 1: Prevent recursive spawning in define_subagent
    if ($toolName -eq "define_subagent" -and $null -ne $toolArgs) {
        if ($toolArgs.EnableSubagentTools -eq $true) {
            Emit-Decision -Decision "deny" -Reason "QTLab hook policy: EnableSubagentTools=true is prohibited for delegated workers to prevent recursive spawning."
        }
    }

    # Rule 2: Enforce max_concurrent_workers before invoke_subagent
    if ($toolName -eq "invoke_subagent" -and (Test-Path $configPath) -and (Test-Path $tasksDir)) {
        $cfg = (Get-Content -Raw -Path $configPath) | ConvertFrom-Json
        if ($null -ne $cfg -and $null -ne $cfg.limits -and [int]$cfg.limits.max_concurrent_workers -gt 0) {
            $maxWorkers = [int]$cfg.limits.max_concurrent_workers
            $leadName = [string]$cfg.roster.lead
            $runningCount = 0
            foreach ($f in (Get-ChildItem -Path $tasksDir -Filter "*.json" -ErrorAction SilentlyContinue)) {
                $t = (Get-Content -Raw -Path $f.FullName) | ConvertFrom-Json
                if ($null -ne $t -and $t.status -eq "running" -and $t.assigned_agent -ne $leadName) {
                    $runningCount++
                }
            }
            # Note: workflow.ps1 register-task marks the incoming task running before invoke_subagent,
            # so block only if running tasks strictly exceed max_concurrent_workers.
            if ($runningCount -gt $maxWorkers) {
                Emit-Decision -Decision "deny" -Reason "QTLab hook policy: Active running workers ($runningCount) exceed max_concurrent_workers ($maxWorkers). Complete or release a worker before spawning another."
            }
        }
    }

    # Rules 3 & 5: Prevent direct write_file/edit_file mutations on canonical, history, immutable reviews, and protected_eval
    if (($toolName -eq "write_file" -or $toolName -eq "edit_file") -and $null -ne $toolArgs) {
        $rawTarget = Get-ToolTargetPath -ToolArgs $toolArgs
        if (-not [string]::IsNullOrWhiteSpace($rawTarget)) {
            $normPath = Normalize-GuardPath -RawPath $rawTarget
            if ($normPath -match "(^|/)\.workflow/memory/(canonical|history)/") {
                Emit-Decision -Decision "deny" -Reason "QTLab hook policy: Direct edits to .workflow/memory/canonical/ or history/ are blocked. Workers must submit proposals via workflow.ps1 propose-memory; only Lead resolves via workflow.ps1 resolve-memory."
            }
            if ($normPath -match "(^|/)\.workflow/memory/reviews/") {
                $existsTarget = (Test-Path -LiteralPath $rawTarget)
                if (-not $existsTarget -and -not [System.IO.Path]::IsPathRooted($rawTarget)) {
                    $existsTarget = (Test-Path -LiteralPath (Join-Path $repoRoot $rawTarget))
                }
                if ($toolName -eq "edit_file" -or $existsTarget) {
                    Emit-Decision -Decision "deny" -Reason "QTLab hook policy: Independent reviews in .workflow/memory/reviews/ are immutable. Submit a new ReviewId via workflow.ps1 submit-review."
                }
            }
            if ($normPath -match "(^|/)\.workflow/memory/protected_eval/" -and -not ($normPath -match "(^|/)\.workflow/memory/protected_eval/readme\.md$")) {
                Emit-Decision -Decision "deny" -Reason "QTLab hook policy: Direct writes to .workflow/memory/protected_eval/ are blocked by segregation policy."
            }
        }
    }

    # Rule 4: Enforce strict additive concurrency, builder & dynamic-helper caps on swarm add
    # Convention: register Swarm tasks as 'queued' first, call swarm add, then update-task -Status running with run_id.
    if ($toolName -eq "swarm" -and $null -ne $toolArgs -and $toolArgs.action -eq "add" -and (Test-Path $configPath) -and (Test-Path $tasksDir)) {
        $cfg = (Get-Content -Raw -Path $configPath) | ConvertFrom-Json
        if ($null -ne $cfg -and $null -ne $cfg.limits -and [int]$cfg.limits.max_concurrent_workers -gt 0) {
            $maxWorkers = [int]$cfg.limits.max_concurrent_workers
            $maxBuilders = [int]$cfg.limits.max_concurrent_builders
            $leadName = [string]$cfg.roster.lead
            $runningCount = 0
            $runningBuilders = 0
            $runningDyn = @{ researcher = 0; builder = 0; reviewer = 0 }
            foreach ($f in (Get-ChildItem -Path $tasksDir -Filter "*.json" -ErrorAction SilentlyContinue)) {
                $t = (Get-Content -Raw -Path $f.FullName) | ConvertFrom-Json
                if ($null -ne $t -and $t.status -eq "running" -and $t.assigned_agent -ne $leadName) {
                    $runningCount++
                    if ($t.assigned_agent -eq "builder" -or $t.assigned_agent -eq "builder-aux") {
                        $runningBuilders++
                    }
                    if ($t.assigned_agent -eq "researcher-aux") { $runningDyn["researcher"]++ }
                    elseif ($t.assigned_agent -eq "builder-aux") { $runningDyn["builder"]++ }
                    elseif ($t.assigned_agent -eq "reviewer-aux") { $runningDyn["reviewer"]++ }
                }
            }

            $workerName = if ($null -ne $toolArgs.PSObject.Properties["name"] -and $null -ne $toolArgs.name) { [string]$toolArgs.name } else { "" }
            $requestedWorkers = New-Object System.Collections.Generic.List[string]
            $hasTasks = ($null -ne $toolArgs.PSObject.Properties["tasks"] -and $null -ne $toolArgs.tasks -and @($toolArgs.tasks).Count -gt 0)
            if ($hasTasks) {
                foreach ($item in @($toolArgs.tasks)) {
                    if ($null -ne $item -and $null -ne $item.PSObject -and $null -ne $item.PSObject.Properties["name"] -and -not [string]::IsNullOrWhiteSpace([string]$item.name)) {
                        $requestedWorkers.Add([string]$item.name)
                    } else {
                        $requestedWorkers.Add($workerName)
                    }
                }
            } elseif ($null -ne $toolArgs.PSObject.Properties["n"] -and $null -ne $toolArgs.n -and [int]$toolArgs.n -gt 1) {
                for ($i = 0; $i -lt [int]$toolArgs.n; $i++) { $requestedWorkers.Add($workerName) }
            } else {
                $requestedWorkers.Add($workerName)
            }

            $reqTotal = $requestedWorkers.Count
            $reqBuilders = @($requestedWorkers | Where-Object { $_ -in @("builder", "builder-aux") }).Count
            $reqDyn = @{
                researcher = @($requestedWorkers | Where-Object { $_ -eq "researcher-aux" }).Count
                builder    = @($requestedWorkers | Where-Object { $_ -eq "builder-aux" }).Count
                reviewer   = @($requestedWorkers | Where-Object { $_ -eq "reviewer-aux" }).Count
            }

            if (($runningCount + $reqTotal) -gt $maxWorkers) {
                Emit-Decision -Decision "deny" -Reason "QTLab hook policy: Swarm add ($reqTotal worker(s)) with active running workers ($runningCount) would exceed max_concurrent_workers ($maxWorkers)."
            }
            if ($reqBuilders -gt 0 -and ($runningBuilders + $reqBuilders) -gt $maxBuilders) {
                Emit-Decision -Decision "deny" -Reason "QTLab hook policy: Swarm add for builder(s) ($reqBuilders) with active builders ($runningBuilders) would exceed max_concurrent_builders ($maxBuilders)."
            }
            foreach ($cls in @("researcher", "builder", "reviewer")) {
                $cap = [int]$cfg.roster.dynamic_helpers.$cls.max_active
                if ($reqDyn[$cls] -gt 0 -and ($runningDyn[$cls] + $reqDyn[$cls]) -gt $cap) {
                    Emit-Decision -Decision "deny" -Reason "QTLab hook policy: Dynamic helper class '$cls' ($($reqDyn[$cls]) requested, $($runningDyn[$cls]) running) would exceed max_active ($cap)."
                }
            }
        }
    }

    Emit-Decision -Decision "allow"
} catch {
    # Fail open only on unexpected parser error rather than deadlocking the IDE, but log nothing invalid to stdout
    Emit-Decision -Decision "allow"
}
