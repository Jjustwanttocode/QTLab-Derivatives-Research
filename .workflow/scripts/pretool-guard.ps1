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

    # Rule 3: Prevent direct write_file/edit_file bypass of locked canonical memory & immutable history
    if (($toolName -eq "write_file" -or $toolName -eq "edit_file") -and $null -ne $toolArgs -and -not [string]::IsNullOrWhiteSpace($toolArgs.Path)) {
        $normPath = ([string]$toolArgs.Path).Replace("\", "/").ToLowerInvariant()
        if ($normPath -match "/\.workflow/memory/(canonical|history)/") {
            Emit-Decision -Decision "deny" -Reason "QTLab hook policy: Direct edits to .workflow/memory/canonical/ or history/ are blocked. Workers must submit proposals via workflow.ps1 propose-memory; only Lead resolves via workflow.ps1 resolve-memory."
        }
    }

    Emit-Decision -Decision "allow"
} catch {
    # Fail open only on unexpected parser error rather than deadlocking the IDE, but log nothing invalid to stdout
    Emit-Decision -Decision "allow"
}
