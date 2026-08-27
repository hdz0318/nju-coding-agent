$ErrorActionPreference = 'Stop'

$repositoryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$source = (Resolve-Path -LiteralPath (Join-Path $repositoryRoot 'examples\buggy-calculator')).Path
$temporaryRoot = Join-Path $repositoryRoot 'tmp'
$demoWorkspace = Join-Path $temporaryRoot 'demo-workspace'

$repositoryPrefix = $repositoryRoot.TrimEnd('\') + '\'
$resolvedParent = [System.IO.Path]::GetFullPath($temporaryRoot).TrimEnd('\') + '\'
if (-not $resolvedParent.StartsWith($repositoryPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw 'Refusing to prepare a demo outside the repository.'
}

New-Item -ItemType Directory -Force -Path $temporaryRoot | Out-Null
if (Test-Path -LiteralPath $demoWorkspace) {
    $resolvedDemo = (Resolve-Path -LiteralPath $demoWorkspace).Path
    if (-not $resolvedDemo.StartsWith($resolvedParent, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw 'Refusing to remove a demo directory outside tmp.'
    }
    Remove-Item -LiteralPath $resolvedDemo -Recurse -Force
}
New-Item -ItemType Directory -Path $demoWorkspace | Out-Null
Copy-Item -LiteralPath (Join-Path $source 'calculator.py') -Destination $demoWorkspace
Copy-Item -LiteralPath (Join-Path $source 'test_calculator.py') -Destination $demoWorkspace

Write-Output "Demo workspace: $demoWorkspace"
Write-Output 'Task: 修复 add 函数，补充 0 和负数测试，运行全部测试，并总结修改。'
