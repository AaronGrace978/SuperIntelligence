<#
  SuperIntelligence one-shot setup for Windows (PowerShell).

    .\setup.ps1                         # Python env + bst + Docker check + dry-run self-test
    .\setup.ps1 -Gpu                    # also PyTorch (CUDA 12.8, needed for RTX 50-series) + training packages
    .\setup.ps1 -Gpu -ModelFolder "C:\AI\models\Qwen2.5-Coder-3B-Instruct"
                                        # also write a config for a model folder you already downloaded

  If PowerShell refuses to run scripts:  Set-ExecutionPolicy -Scope Process Bypass
  Stops at the first failure and says what to fix. Safe to run again.
#>
param(
  [switch]$Gpu,
  [string]$ModelFolder = ""
)
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Yellow }
function Fail($msg) { Write-Host "`nSTOPPED: $msg" -ForegroundColor Red; exit 1 }
function Run($exe, [string[]]$argList) {
  & $exe @argList
  if ($LASTEXITCODE -ne 0) { Fail "'$exe $($argList -join ' ')' failed (exit $LASTEXITCODE)" }
}

Step "Python"
$py = $null
foreach ($cand in @(@("py", "-3.12"), @("py", "-3.13"), @("py", "-3.11"), @("python"))) {
  try {
    $exe = $cand[0]; $pre = @($cand | Select-Object -Skip 1)
    $v = & $exe @pre -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -eq 0 -and [version]$v -ge [version]"3.11") { $py = $cand; break }
  } catch { }
}
if (-not $py) { Fail "Python 3.11+ not found. Install Python 3.12 from python.org (tick 'Add to PATH'), then run this again." }
Write-Host "using: $($py -join ' ')"

Step "Virtual environment (.venv)"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
  $exe = $py[0]; $pre = @($py | Select-Object -Skip 1)
  Run $exe ($pre + @("-m", "venv", ".venv"))
}
$vpy = (Resolve-Path ".venv\Scripts\python.exe").Path
Run $vpy @("-m", "pip", "install", "--upgrade", "pip")
Run $vpy @("-m", "pip", "install", "-e", ".[dev]")

if ($Gpu) {
  Step "PyTorch with CUDA 12.8 (RTX 50-series needs this build)"
  Run $vpy @("-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cu128")
  Step "Training packages (transformers, peft, trl, bitsandbytes, datasets)"
  Run $vpy @("-m", "pip", "install", "-e", ".[gpu]", "huggingface_hub[cli]")
  & $vpy -c "import torch,sys; ok=torch.cuda.is_available(); print('CUDA:', ok, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)"
  if ($LASTEXITCODE -ne 0) { Fail "PyTorch cannot see the GPU. Update the NVIDIA driver, then run: .\setup.ps1 -Gpu" }
}

Step "Docker (the verifier runs model code inside disposable containers)"
& docker info --format "{{.ServerVersion}}" 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { Fail "Docker is not running. Install/start Docker Desktop, wait for 'Engine running', then run this again." }
Run "docker" @("pull", "python:3.12-slim")

Step "Dry run: verifier self-test in the Docker sandbox (no GPU, no model)"
Run $vpy @("-m", "bst", "-c", "configs/dryrun_docker.toml", "init")
& $vpy -m bst -c configs/dryrun_docker.toml selftest | Out-Null
if ($LASTEXITCODE -ne 0) { Fail "Verifier self-test failed. Run: .venv\Scripts\python -m bst -c configs/dryrun_docker.toml selftest" }
Write-Host "self-test passed"

$config = ""
if ($ModelFolder) {
  Step "Model config for $ModelFolder"
  if ($ModelFolder -match "OneDrive") {
    Write-Host "WARNING: this folder is inside OneDrive. Move it (e.g. C:\AI\models) so 6 GB of weights are not uploaded." -ForegroundColor Red
  }
  $out = & $vpy -m bst quickstart --local-path "$ModelFolder"
  if ($LASTEXITCODE -ne 0) { Fail "That folder is not a usable model folder (it needs the .safetensors version, not GGUF)." }
  $config = ($out | Out-String | ConvertFrom-Json).config_path
  Write-Host "config: $config"
}

Step "Final check"
if ($config) { & $vpy -m bst -c "$config" doctor } else { & $vpy -m bst doctor }
Write-Host "`nDone. Open SuperIntelligence Console, choose this folder" -ForegroundColor Green
if ($config) { Write-Host "and the config $config, then Setup -> Step 3 (Init, Self-test, Run round)." -ForegroundColor Green }
else { Write-Host "and follow the Setup tab." -ForegroundColor Green }
