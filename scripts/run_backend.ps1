$ErrorActionPreference = "Continue"

$ScriptsDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Split-Path -Parent $ScriptsDir
$BackendDir = Join-Path $ProjectRoot "backend"

$ExternalVenvDir = Join-Path $env:USERPROFILE ".pneumobayes_venv"
$VenvPython = Join-Path $ExternalVenvDir "Scripts\python.exe"
$SitePackages = Join-Path $ExternalVenvDir "Lib\site-packages"

if (-not (Test-Path $VenvPython)) {
    $BasePython = "C:\ProgramData\anaconda3\python.exe"
    if (-not (Test-Path $BasePython)) {
        $BasePython = "python"
    }
    Write-Host "[*] Creating local Python environment at $ExternalVenvDir ..." -ForegroundColor Yellow
    & $BasePython -m venv $ExternalVenvDir
}

$HasFastApi = Test-Path (Join-Path $SitePackages "fastapi")
$HasUvicorn = Test-Path (Join-Path $SitePackages "uvicorn")
$HasTorch = Test-Path (Join-Path $SitePackages "torch")
$HasCv2 = Test-Path (Join-Path $SitePackages "cv2")

if (-not ($HasFastApi -and $HasUvicorn -and $HasTorch -and $HasCv2)) {
    Write-Host "[*] Installing backend dependencies into $ExternalVenvDir ..." -ForegroundColor Yellow
    Push-Location $BackendDir
    & $VenvPython -m pip install -r "requirements.txt" --extra-index-url https://download.pytorch.org/whl/cpu
    Pop-Location
}

Write-Host "[+] Running FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
Set-Location $BackendDir
& $VenvPython -m uvicorn app.main:app --host 127.0.0.1 --port 8000
