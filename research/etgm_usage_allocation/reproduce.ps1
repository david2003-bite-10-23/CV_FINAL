[CmdletBinding()]
param(
    [string]$Python = 'python',
    [string]$Workspace
)
$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot 'scripts\archive.py'
$archiveArgs = @()
if ($Workspace) {
    $archiveArgs = @('--workspace', (Resolve-Path -LiteralPath $Workspace).Path)
}
& $Python -X utf8 $script @archiveArgs
if ($LASTEXITCODE -ne 0) { throw "ETGM archive regeneration failed ($LASTEXITCODE)" }
