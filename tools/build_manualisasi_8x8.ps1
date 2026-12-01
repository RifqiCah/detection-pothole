$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$builder = Join-Path $PSScriptRoot 'build_workbook.py'

& python $builder
if ($LASTEXITCODE -ne 0) {
    throw "Workbook generation failed with exit code $LASTEXITCODE."
}
