$ErrorActionPreference = 'Stop'

$repository = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repository
try {
    uv sync --extra dev --python 3.11 --no-editable `
        --reinstall-package nju-coding-agent
    if ($LASTEXITCODE -ne 0) { throw 'wheel installation failed' }

    uv run --no-sync python -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw 'pytest failed' }

    uv run --no-sync ruff format --check src tests scripts
    if ($LASTEXITCODE -ne 0) { throw 'ruff format check failed' }

    uv run --no-sync ruff check src tests scripts
    if ($LASTEXITCODE -ne 0) { throw 'ruff lint failed' }

    uv run --no-sync pyright `
        --pythonpath '.\.venv\Scripts\python.exe' src
    if ($LASTEXITCODE -ne 0) { throw 'pyright failed' }

    uv run --no-sync python scripts/check_submission.py --readme README.txt
    if ($LASTEXITCODE -ne 0) { throw 'submission README validation failed' }
}
finally {
    Pop-Location
}
