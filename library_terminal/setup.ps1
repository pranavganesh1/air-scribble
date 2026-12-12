$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    python -m venv library_terminal\.venv
    if ($LASTEXITCODE) { throw 'Unable to create the Python environment.' }
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    & $python -m pip install -r library_terminal\requirements.txt
    if ($LASTEXITCODE) { throw 'Could not install backend dependencies.' }
    & $python -m pip install -r library_terminal\requirements-torch-cpu.txt
    if ($LASTEXITCODE) { throw 'Could not install CPU inference dependencies.' }
    $modelDir = Join-Path $PSScriptRoot 'models'
    New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
    $model = Join-Path $modelDir 'hand_landmarker.task'
    if (-not (Test-Path -LiteralPath $model)) {
        curl.exe --fail --location --retry 2 --output "$model.download" https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
        if ($LASTEXITCODE) { throw 'Could not download the MediaPipe hand landmark model.' }
        Move-Item -LiteralPath "$model.download" -Destination $model
    }
    if (Test-Path -LiteralPath 'library_terminal\frontend\package-lock.json') {
        npm.cmd --prefix library_terminal/frontend ci --no-audit --no-fund
    } else {
        npm.cmd --prefix library_terminal/frontend install --no-audit --no-fund
    }
    if ($LASTEXITCODE) { throw 'Could not install frontend dependencies.' }
    npm.cmd --prefix library_terminal/frontend run build
    if ($LASTEXITCODE) { throw 'Frontend build failed.' }
    & $python -m library_terminal.init_db
    if ($LASTEXITCODE) { throw 'Catalog initialization failed.' }
} finally {
    Pop-Location
}
