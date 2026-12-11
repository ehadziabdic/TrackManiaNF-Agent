<#
.SYNOPSIS
    Set up the `offlinemania-rl` conda environment (resume by default, -Force to recreate).

.DESCRIPTION
    Offline RL training environment for the OfflineMania benchmark.

    This script resumes by default: if the environment already exists it is kept
    and only the missing steps rerun (use -Force to recreate from scratch).

    This script is the *training* side of the split:
      * `offlinemania`       -> Unity game + policy evaluation (DO NOT TOUCH)
      * `offlinemania-rl`    -> this script: HDF5 -> offline RL training only

    The two environments never share packages.  `offlinemania-rl` never imports
    `mlagents_envs` and never launches the Unity game.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup_rl_env.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup_rl_env.ps1 -SmokeTest
#>

[CmdletBinding()]
param(
    # Recreate the environment even if it already exists.
    [switch]$Force,
    # Run the end-to-end smoke test after the install.
    [switch]$SmokeTest,
    # Force the CPU-only torch build instead of the CUDA one.
    [switch]$CpuOnly
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$RepoRoot   = Split-Path -Parent $PSScriptRoot
$EnvName    = 'offlinemania-rl'
$CondaExe   = 'C:\Users\eminha\miniconda3\Scripts\conda.exe'
$EnvPrefix  = 'C:\Users\eminha\miniconda3\envs\offlinemania-rl'
$EnvPython  = Join-Path $EnvPrefix 'python.exe'
$Dataset    = Join-Path $RepoRoot 'OfflineMania\Datasets\mixSmall.h5'

function Write-Step { param([string]$Text) Write-Host "`n==> $Text" -ForegroundColor Cyan }
function Write-Ok   { param([string]$Text) Write-Host "    OK  $Text" -ForegroundColor Green }
function Write-Info { param([string]$Text) Write-Host "    ..  $Text" -ForegroundColor DarkGray }

if (-not (Test-Path $CondaExe)) {
    throw "conda not found at $CondaExe"
}

# --------------------------------------------------------------------------- #
# 1. conda create
# --------------------------------------------------------------------------- #
Write-Step "conda create -n $EnvName python=3.11 pip"
if (Test-Path $EnvPrefix) {
    if ($Force) {
        Write-Info "env exists, removing it (-Force)"
        & $CondaExe env remove -y -n $EnvName
        if ($LASTEXITCODE -ne 0) { throw "conda env remove failed" }
    } else {
        Write-Info "env already exists, keeping it (use -Force to recreate)"
    }
}
if (-not (Test-Path $EnvPrefix)) {
    & $CondaExe create -y -n $EnvName python=3.11 pip
    if ($LASTEXITCODE -ne 0) { throw "conda create failed" }
}
Write-Ok "env python: $EnvPrefix"

# --------------------------------------------------------------------------- #
# 2. torch
# --------------------------------------------------------------------------- #
Write-Step "install torch"
& $EnvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) { throw "pip bootstrap failed" }

if ($CpuOnly) {
    & $EnvPython -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
} else {
    & $EnvPython -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
}
if ($LASTEXITCODE -ne 0) {
    Write-Info "CUDA wheel failed, retrying with the CPU wheel"
    & $EnvPython -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "torch install failed" }
}
Write-Ok "torch installed"

# --------------------------------------------------------------------------- #
# 3. base scientific stack
# --------------------------------------------------------------------------- #
Write-Step "install base stack"
& $EnvPython -m pip install numpy h5py pandas matplotlib tqdm pyyaml pytest
if ($LASTEXITCODE -ne 0) { throw "base stack install failed" }
Write-Ok "base stack installed"

# --------------------------------------------------------------------------- #
# 4. d3rlpy (the offline RL library)
# --------------------------------------------------------------------------- #
Write-Step "install d3rlpy"
& $EnvPython -m pip install "d3rlpy==2.8.1"
if ($LASTEXITCODE -ne 0) {
    throw "d3rlpy install failed - see docs\rl_env.md for the recorded error and the fallback"
} else {
    Write-Ok "d3rlpy installed"
}

# --------------------------------------------------------------------------- #
# 5. verify (d3rlpy is mandatory: this step fails loudly if d3rlpy is broken)
# --------------------------------------------------------------------------- #
Write-Step "verify"
& $EnvPython -c "import torch, numpy, h5py, d3rlpy; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| numpy', numpy.__version__, '| d3rlpy', d3rlpy.__version__)"
if ($LASTEXITCODE -ne 0) { throw "verification failed (torch/d3rlpy unusable; see docs\rl_env.md)" }

if ($SmokeTest) {
    Write-Step "smoke test"
    & $EnvPython (Join-Path $PSScriptRoot 'smoke_rl_env.py') --dataset $Dataset --steps 200
    if ($LASTEXITCODE -ne 0) { throw "smoke test failed" }
}

Write-Step "done"
Write-Ok "env '$EnvName' ready at $EnvPrefix"
Write-Info "activate with: conda activate $EnvName"
