<#
.SYNOPSIS
    Tiered test runner for Count and Design.

.DESCRIPTION
    fast      default; everything except the slow process-level tier (~12 s, 8 workers)
    heavy     the slow tier only: real Qt windows, spawned interpreters, multiprocessing
    full      everything, in parallel, once
    affected  only the test modules that (transitively) import the changed sources

    heavy/full runs are gated on a working-tree signature: if nothing changed since
    the last green run of that tier, the run is skipped. Pass -NoCache to force.

.EXAMPLE
    .\scripts\test.ps1
    .\scripts\test.ps1 -Tier heavy
    .\scripts\test.ps1 -Tier affected -Changed src/count_and_design/gui/viewmodels/ai_statistics.py
#>
[CmdletBinding()]
param(
    [ValidateSet('fast', 'heavy', 'full', 'affected')]
    [string] $Tier = 'fast',
    [int] $Workers = 0,
    [switch] $NoCache,
    [switch] $DryRun,
    [switch] $GuardOnly,
    [switch] $StrictBudget,
    [string[]] $Changed = @(),
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $Extra = @()
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

# Worktrees under .agents/worktrees share the main checkout venv, so walk up.
function Find-Python {
    $dir = $repo
    for ($i = 0; $i -lt 5; $i++) {
        $candidate = Join-Path $dir '.venv\Scripts\python.exe'
        if (Test-Path $candidate) { return $candidate }
        $parent = Split-Path -Parent $dir
        if (-not $parent -or $parent -eq $dir) { break }
        $dir = $parent
    }
    return 'python'
}

$python = Find-Python
$env:PYTHONPATH = Join-Path $repo "src"
if (-not $env:QT_QPA_PLATFORM) { $env:QT_QPA_PLATFORM = 'offscreen' }

# Size the pool to the machine: 8 workers on a 20-core box is fine, 8 on a
# 4-core CI agent just oversubscribes and inflates every duration.
if ($Workers -le 0) {
    $cores = [Environment]::ProcessorCount
    if ($Tier -eq 'heavy') {
        $Workers = [Math]::Max(2, [Math]::Min(6, [int][Math]::Floor($cores / 2)))
    }
    else {
        $Workers = [Math]::Max(2, [Math]::Min(8, [int][Math]::Floor($cores * 0.75)))
    }
}

$cacheDir = Join-Path $repo '.pytest_cache'
$gateFile = Join-Path $cacheDir 'tier-gate.json'
$junitPath = Join-Path $cacheDir ('report-{0}.xml' -f $Tier)

# An interrupted run leaves 'python -m count_and_design' children behind; they
# eat CPU and make the next run look slow. Warn, never kill: the user may have
# a real window open.
function Test-OrphanedGuiProcesses {
    try {
        $leftover = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction Stop |
            Where-Object { $_.CommandLine -like '*-m count_and_design*' })
    }
    catch {
        return
    }
    if ($leftover.Count -gt 0) {
        Write-Host ("[warn] {0} leftover 'python -m count_and_design' process(es); an interrupted run may still be running. Timings below may be inflated." -f $leftover.Count) -ForegroundColor Yellow
    }
}

function Get-TreeSignature {
    # Tracked edits + the contents of untracked files. Hashing only the untracked
    # names would miss an edit to a new file and skip a run that must happen.
    $head = (& git -C $repo rev-parse HEAD 2>$null)
    $diffHash = (& git -C $repo diff HEAD --binary | & git hash-object --stdin)
    $untracked = & git -C $repo ls-files --others --exclude-standard
    $untrackedHashes = foreach ($path in $untracked) { & git -C $repo hash-object -- $path }
    return "$head/$diffHash/$($untrackedHashes -join ',')"
}

$targets = @()
$marker = $null
$note = $null

switch ($Tier) {
    'fast'  { $marker = 'not slow' }
    'heavy' { $marker = 'slow' }
    'full'  { $marker = $null }
    'affected' {
        $affectedArgs = @('--repo', $repo)
        if ($Changed.Count -gt 0) { $affectedArgs += @('--changed') + $Changed }
        $json = & $python (Join-Path $PSScriptRoot "affected_tests.py") @affectedArgs
        $result = ($json | Out-String) | ConvertFrom-Json
        if ($result.mode -eq "all") {
            $marker = "not slow"
            $note = "affected -> fast tier: $($result.reason); use -Tier full for the final process-level check"
        }
        elseif ($result.mode -eq "fast" -or $result.targets.Count -eq 0) {
            $marker = "not slow"
            $note = "affected -> fast tier: $($result.reason)"
        }
        else {
            $targets = @($result.targets)
            $note = "affected -> $($targets.Count) module(s): $($result.reason)"
        }
    }
}

$runArgs = @("-m", "pytest", "-q", "-n", "$Workers", "--dist", "loadscope")
$runArgs += "--junitxml=$junitPath"
if ($Tier -eq 'full') { $runArgs += '--run-heavy' }
if ($marker) { $runArgs += @("-m", $marker) }
if ($targets.Count -gt 0) { $runArgs += $targets } else { $runArgs += "tests" }
if ($Extra.Count -gt 0) { $runArgs += $Extra }

function Read-TierGate {
    # Windows PowerShell 5.1 has no ConvertFrom-Json -AsHashtable.
    $entries = @{}
    if (Test-Path -LiteralPath $gateFile) {
        $parsed = Get-Content -LiteralPath $gateFile -Raw | ConvertFrom-Json
        foreach ($property in $parsed.PSObject.Properties) {
            $entries[$property.Name] = $property.Value
        }
    }
    return $entries
}

$sig = $null
if (-not $DryRun -and -not $NoCache -and $Tier -in @('heavy', 'full')) {
    $sig = Get-TreeSignature
    if (Test-Path $gateFile) {
        $gate = Read-TierGate
        $prev = $gate[$Tier]
        # The suite is deterministic for a fixed tree, so an unchanged tree gives
        # the same answer. Re-running it just burns 20-30 s (and CI minutes).
        if ($prev -and $prev.signature -eq $sig) {
            Write-Host "[$Tier] no changes since $($prev.at) - skipped." -ForegroundColor Yellow
            Write-Host "[$Tier] last result: $($prev.summary)" -ForegroundColor DarkGray
            Write-Host "[$Tier] pass -NoCache to force a re-run." -ForegroundColor DarkGray
            exit $prev.exitCode
        }
    }
}

Test-OrphanedGuiProcesses

if ($note) { Write-Host "[$Tier] $note" -ForegroundColor Cyan }
Write-Host ("[{0}] {1} {2}" -f $Tier, $python, ($runArgs -join " ")) -ForegroundColor DarkGray
if ($DryRun) { exit 0 }

New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null
$runLog = Join-Path $cacheDir ("last-{0}.log" -f $Tier)

Push-Location $repo
try {
    # Windows PowerShell 5.1 turns every native stderr line into a terminating
    # error while $ErrorActionPreference is Stop.  A crashed test worker writes
    # its faulthandler report to stderr, which used to abort this script in the
    # middle of the run; pytest then kept its workers running with nobody
    # draining the output pipe, and the run looked hung instead of failed.
    # Keep the native stderr visible, but let the run finish and report itself.
    $nativePreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $python @runArgs 2>&1 | Tee-Object -FilePath $runLog
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $nativePreference
    }
}
finally {
    Pop-Location
}

if ((Test-Path -LiteralPath $runLog) -and
    (Select-String -LiteralPath $runLog -Pattern 'Windows fatal exception|worker .* crashed' -Quiet)) {
    Write-Host ("[{0}] native exception in the run (a worker may have crashed); see {1}" -f $Tier, $runLog) -ForegroundColor Yellow
}

$summary = (Get-Content -LiteralPath $runLog -ErrorAction SilentlyContinue |
    Where-Object { $_ -match "^\d+ (passed|failed)|=+ .*(passed|failed).* in " } |
    Select-Object -Last 1)
if (-not $summary) { $summary = "exit code $code" }

# Budget ratchet: a new test that is slow but not marked `slow` fails here.
$guardResult = 0
if ($Tier -eq 'fast' -and -not $DryRun -and (Test-Path $junitPath)) {
    $budgetArgs = @("--xml", $junitPath, "--repo", $repo)
    if (-not $StrictBudget) { $budgetArgs += "--advisory" }
    & $python (Join-Path $PSScriptRoot "test_budget.py") @budgetArgs
    $guardResult = $LASTEXITCODE
}

if ($GuardOnly) { exit $guardResult }

if ($sig -and -not $DryRun) {
    $gate = Read-TierGate
    $gate[$Tier] = @{ signature = $sig; exitCode = $code; summary = $summary; at = (Get-Date).ToString("s") }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $gateFile) | Out-Null
    $gate | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $gateFile -Encoding utf8
}

exit $code
