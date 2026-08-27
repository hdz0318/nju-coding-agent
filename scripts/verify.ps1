$ErrorActionPreference = 'Stop'

$repository = Split-Path -Parent $PSScriptRoot
$auditRoot = $null
Push-Location -LiteralPath $repository
try {
    uv sync --extra dev --extra demo --python 3.11 --no-editable `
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

    $auditRoot = Join-Path $repository (
        'tmp\wheel-audit-' + [guid]::NewGuid().ToString('N')
    )
    $wheelRoot = Join-Path $auditRoot 'dist'
    $venvRoot = Join-Path $auditRoot 'venv'
    New-Item -ItemType Directory -Path $wheelRoot -Force | Out-Null
    uv build --wheel --out-dir $wheelRoot
    if ($LASTEXITCODE -ne 0) { throw 'wheel build failed' }
    $wheels = @(Get-ChildItem -LiteralPath $wheelRoot -Filter '*.whl')
    if ($wheels.Count -ne 1) { throw 'wheel build did not produce exactly one wheel' }

    uv venv --python 3.11 $venvRoot
    if ($LASTEXITCODE -ne 0) { throw 'wheel smoke venv creation failed' }
    $python = Join-Path $venvRoot 'Scripts\python.exe'
    $entrypoint = Join-Path $venvRoot 'Scripts\coding-agent.exe'
    uv pip install --python $python $wheels[0].FullName
    if ($LASTEXITCODE -ne 0) { throw 'wheel smoke installation failed' }

    Push-Location -LiteralPath $auditRoot
    try {
        $moduleRelative = & $python -I -c @'
import pathlib
import sys
import coding_agent

module = pathlib.Path(coding_agent.__file__).resolve()
prefix = pathlib.Path(sys.prefix).resolve()
if not module.is_relative_to(prefix):
    raise SystemExit('installed module is outside sys.prefix')
print(module.relative_to(prefix).as_posix())
'@
        if ($LASTEXITCODE -ne 0) { throw 'isolated wheel import failed' }
        $resolvedVenv = (Resolve-Path -LiteralPath $venvRoot).Path
        $resolvedModule = Join-Path $resolvedVenv (
            $moduleRelative -replace '/', [IO.Path]::DirectorySeparatorChar
        )
        if (-not (Test-Path -LiteralPath $resolvedModule -PathType Leaf)) {
            throw "wheel module was not found: $moduleRelative"
        }
        & $entrypoint --help | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'installed CLI help failed' }
    }
    finally {
        Pop-Location
    }
    Write-Output "Wheel smoke: PASS ($resolvedModule)"
}
finally {
    Pop-Location
    if ($null -ne $auditRoot -and (Test-Path -LiteralPath $auditRoot)) {
        $temporaryRoot = [IO.Path]::GetFullPath(
            (Join-Path $repository 'tmp')
        ).TrimEnd('\') + '\'
        $resolvedAudit = (Resolve-Path -LiteralPath $auditRoot).Path
        $auditLeaf = [IO.Path]::GetFileName($resolvedAudit)
        if (
            -not $resolvedAudit.StartsWith(
                $temporaryRoot,
                [StringComparison]::OrdinalIgnoreCase
            ) -or
            -not $auditLeaf.StartsWith(
                'wheel-audit-',
                [StringComparison]::Ordinal
            )
        ) {
            throw "Refusing to remove unexpected wheel audit path: $resolvedAudit"
        }
        Remove-Item -LiteralPath $resolvedAudit -Recurse -Force
    }
}
