$ErrorActionPreference = "Continue"

$ScriptsDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Split-Path -Parent $ScriptsDir
$WorkspaceRoot = Split-Path -Parent $ProjectRoot
$BackendDir = Join-Path $ProjectRoot "backend"
$FrontendDir = Join-Path $ProjectRoot "frontend"
$WeightsPath = Join-Path $BackendDir "weights\densenet121_pneumonia.pth"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " PneumoBayes - Local Launcher" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# Auto-import Colab artifact zip if weights are missing
if (-not (Test-Path $WeightsPath)) {
    $SearchPaths = @(
        (Join-Path $ProjectRoot "pneumobayes_colab_artifacts*.zip"),
        (Join-Path $WorkspaceRoot "pneumobayes_colab_artifacts*.zip"),
        (Join-Path $env:USERPROFILE "Downloads\pneumobayes_colab_artifacts*.zip")
    )
    $FoundZips = Get-ChildItem -Path $SearchPaths -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending
    if ($FoundZips -and $FoundZips.Count -gt 0) {
        $ZipFile = $FoundZips[0].FullName
        Write-Host "[+] Found Colab archive: $ZipFile" -ForegroundColor Green
        $TempExtract = Join-Path $ProjectRoot "_colab_extract_tmp"
        if (Test-Path $TempExtract) { Remove-Item -Recurse -Force $TempExtract }
        Expand-Archive -Path $ZipFile -DestinationPath $TempExtract -Force

        $ExtractedWeights = Get-ChildItem -Path $TempExtract -Filter "densenet121_pneumonia.pth" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($ExtractedWeights) {
            $SrcRoot = Split-Path -Parent $ExtractedWeights.DirectoryName
            if (Test-Path (Join-Path $SrcRoot "weights\*")) {
                Copy-Item -Path (Join-Path $SrcRoot "weights\*") -Destination (Join-Path $BackendDir "weights") -Force
            }
            if (Test-Path (Join-Path $SrcRoot "sample_scans\*")) {
                Copy-Item -Path (Join-Path $SrcRoot "sample_scans\*") -Destination (Join-Path $BackendDir "sample_scans") -Force
            }
            if (Test-Path (Join-Path $SrcRoot "evaluation_plots\*")) {
                Copy-Item -Path (Join-Path $SrcRoot "evaluation_plots\*") -Destination (Join-Path $ProjectRoot "ml_training\evaluation_plots") -Force
            }
        }
        Remove-Item -Recurse -Force $TempExtract
        Write-Host "[+] Extracted weights, sample_scans, and evaluation_plots." -ForegroundColor Green
    }
}

if (Test-Path $WeightsPath) {
    Write-Host "[OK] Trained weights found: backend/weights/densenet121_pneumonia.pth" -ForegroundColor Green
} else {
    Write-Host "[!] Trained weights missing in backend/weights/. Falling back to ImageNet DenseNet121." -ForegroundColor Yellow
}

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

$NodeModulesBin = Join-Path $FrontendDir "node_modules\.bin\vite.cmd"
if (-not (Test-Path $NodeModulesBin)) {
    Write-Host "[*] Installing frontend dependencies..." -ForegroundColor Yellow
    Push-Location $FrontendDir
    cmd /c "npm install"
    if (Test-Path "node_modules\esbuild\install.js") {
        node "node_modules\esbuild\install.js"
    }
    Pop-Location
}

Write-Host "[1/2] Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -FilePath "cmd.exe" `
    -ArgumentList "/k `"$VenvPython`" -m uvicorn app.main:app --host 127.0.0.1 --port 8000" `
    -WorkingDirectory $BackendDir

Write-Host "[2/2] Starting Vite frontend on http://localhost:5173 ..." -ForegroundColor Cyan
Start-Process -FilePath "cmd.exe" `
    -ArgumentList "/k npm run dev" `
    -WorkingDirectory $FrontendDir

Start-Sleep -Seconds 4
Start-Process "http://localhost:5173"
Write-Host "[READY] UI: http://localhost:5173 | API docs: http://127.0.0.1:8000/docs" -ForegroundColor Green
