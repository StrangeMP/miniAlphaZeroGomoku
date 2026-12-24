param(
    [ValidateSet("Counters", "Nsys")]
    [string]$Mode = "Counters",
    [int]$Sims = 1000,
    [int]$WarmupSims = 100,
    [int]$Threads = 10,
    [string]$ReportName
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$buildDir = Join-Path $repoRoot "build-profile-$Mode"

if ($Sims -le 0 -or $WarmupSims -lt 0 -or $Threads -le 0) {
    throw "Sims and Threads must be positive; WarmupSims cannot be negative."
}

if ($Mode -eq "Nsys") {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw "Nsys mode requires an elevated PowerShell session for ETW CPU sampling and context switches."
    }
    $nsysCommand = (Get-Command nsys -ErrorAction SilentlyContinue).Source
    if (-not $nsysCommand) {
        $nsysCommand = Get-ChildItem (Join-Path $env:ProgramFiles "NVIDIA Corporation") `
            -Directory -Filter "Nsight Systems*" -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            ForEach-Object { Join-Path $_.FullName "target-windows-x64\nsys.exe" } |
            Where-Object { Test-Path -LiteralPath $_ } |
            Select-Object -First 1
    }
    if (-not $nsysCommand) {
        throw "Nsight Systems CLI 'nsys' was not found on PATH or in the standard Program Files installation directory."
    }
}

$profileEnabled = if ($Mode -eq "Counters") { "ON" } else { "OFF" }
$nvtxEnabled = if ($Mode -eq "Nsys") { "ON" } else { "OFF" }
& cmake -S $repoRoot -B $buildDir -DCMAKE_BUILD_TYPE=RelWithDebInfo `
    "-DMCTS_ENABLE_PROFILE=$profileEnabled" "-DMCTS_ENABLE_NVTX=$nvtxEnabled"
if ($LASTEXITCODE -ne 0) {
    throw "CMake configure failed with exit code $LASTEXITCODE."
}

& cmake --build $buildDir --config RelWithDebInfo --target profile_mcts
if ($LASTEXITCODE -ne 0) {
    throw "Profiling benchmark build failed with exit code $LASTEXITCODE."
}

$exePath = Join-Path $buildDir "profile_mcts.exe"
if (-not (Test-Path $exePath)) {
    $exePath = Join-Path $buildDir "RelWithDebInfo\profile_mcts.exe"
}
if (-not (Test-Path $exePath)) {
    throw "Could not locate profile_mcts.exe in $buildDir."
}

if ($Mode -eq "Counters") {
    foreach ($threadCount in @(1, 2, 4, 6, 8, 12)) {
        Write-Host "`n--- MCTS profiling: $threadCount threads ---"
        & $exePath --threads $threadCount --sims $Sims --warmup-sims $WarmupSims
        if ($LASTEXITCODE -ne 0) {
            throw "Counter run with $threadCount threads failed with exit code $LASTEXITCODE."
        }
    }
} else {
    if ([string]::IsNullOrWhiteSpace($ReportName)) {
        $ReportName = Join-Path $repoRoot ("profile\" + "profile-mcts-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
    }
    # Windows Nsight Systems does not offer the osrt trace provider; context switches use ETW below.
    $profileArgs = @(
        "profile",
        "--trace=cuda,nvtx",
        "--sample=cpu",
        "--cpuctxsw=process-tree",
        "--capture-range=cudaProfilerApi",
        "--cuda-memory-usage=true",
        "--force-overwrite=true",
        "-o", $ReportName,
        $exePath,
        "--threads", "$Threads",
        "--sims", "$Sims",
        "--warmup-sims", "$WarmupSims"
    )
    & $nsysCommand @profileArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Nsight Systems profiling failed with exit code $LASTEXITCODE."
    }
    Write-Host "Nsight report saved to: $ReportName.nsys-rep"
}
