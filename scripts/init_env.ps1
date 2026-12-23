<#
.SYNOPSIS
  Create or complete .env from .env.example without touching values you already have.

.DESCRIPTION
  Run from anywhere:  powershell -ExecutionPolicy Bypass -File scripts\init_env.ps1
  - No .env yet: copies .env.example to .env.
  - Every variable in .env.example that .env lacks is appended (an older .env gains the
    variables later phases added, such as POSTGRES_APP_PASSWORD).
  - A secret that is missing or empty gets a random value of letters and digits.
  - A value that is already set is never changed. Nothing secret is ever printed: the
    script names the variables it added or that need your attention, never their values.
  Works in Windows PowerShell 5.1 and PowerShell 7. Twin: scripts/init_env.sh.
#>
[CmdletBinding()]
param([string]$Root = '')

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

# The project folder is resolved here, in the body, never in the param() default: under
# Windows PowerShell 5.1 with -File, $PSScriptRoot is still empty while parameter
# defaults are evaluated. In the body it is set; $PSCommandPath and
# $MyInvocation.MyCommand.Path are fallbacks for hosts that leave it empty.
if ([string]::IsNullOrEmpty($Root)) {
    $scriptDir = $PSScriptRoot
    if ([string]::IsNullOrEmpty($scriptDir) -and -not [string]::IsNullOrEmpty($PSCommandPath)) {
        $scriptDir = Split-Path -Parent $PSCommandPath
    }
    if ([string]::IsNullOrEmpty($scriptDir) -and $MyInvocation.MyCommand.Path) {
        $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    }
    if ([string]::IsNullOrEmpty($scriptDir)) {
        throw 'Cannot tell where this script is. Run it from the project folder as: scripts\init_env.ps1 -Root .'
    }
    $Root = Split-Path -Parent $scriptDir  # scripts\ -> project folder
}
# Absolute path: .NET file calls resolve relative paths against the process directory,
# which is not always PowerShell's current location.
$Root = (Resolve-Path -LiteralPath $Root).ProviderPath

# INBOX_GITHUB_TOKEN (D-66) is known but not generated: it stays empty until the owner
# pastes the GitHub token, so it is deliberately absent from this list.
# Secret variable -> length of the random value. Letters and digits only, because the
# database passwords are written into connection URLs.
$Secrets = [ordered]@{
    'POSTGRES_PASSWORD'                     = 32
    'POSTGRES_APP_PASSWORD'                 = 32
    'FREQTRADE__API_SERVER__PASSWORD'       = 32
    'FREQTRADE__API_SERVER__JWT_SECRET_KEY' = 64
}
$Alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'

function New-Secret([int]$Length) {
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $chars = New-Object char[] $Length
    $buf = New-Object byte[] 1
    $i = 0
    while ($i -lt $Length) {
        $rng.GetBytes($buf)
        if ($buf[0] -lt 248) {  # 248 = 4 * 62: rejection sampling keeps it unbiased
            $chars[$i] = $Alphabet[$buf[0] % 62]
            $i++
        }
    }
    $rng.Dispose()
    return -join $chars
}

function Read-EnvLines([string]$Path) {
    # name -> value for every KEY=VALUE line that is not a comment
    $map = [ordered]@{}
    foreach ($line in [System.IO.File]::ReadAllLines($Path)) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$') {
            $map[$Matches[1]] = $Matches[2].Trim().Trim('"').Trim("'")
        }
    }
    return $map
}

$example = Join-Path $Root '.env.example'
$envFile = Join-Path $Root '.env'
if (-not (Test-Path -LiteralPath $example)) { throw ".env.example not found in $Root" }
$utf8 = New-Object System.Text.UTF8Encoding($false)  # no BOM: docker compose reads it as-is

if (-not (Test-Path -LiteralPath $envFile)) {
    [System.IO.File]::WriteAllText($envFile, [System.IO.File]::ReadAllText($example), $utf8)
    Write-Host 'created .env from .env.example'
}

$text = [System.IO.File]::ReadAllText($envFile)
$newline = if ($text.Contains("`r`n")) { "`r`n" } else { "`n" }
$lines = New-Object System.Collections.Generic.List[string]
$lines.AddRange([string[]]($text -split '\r?\n'))
if ($lines.Count -gt 0 -and $lines[$lines.Count - 1] -eq '') { $lines.RemoveAt($lines.Count - 1) }

$current = Read-EnvLines $envFile
$wanted = Read-EnvLines $example
$changed = New-Object System.Collections.Generic.List[string]

foreach ($name in $wanted.Keys) {
    $isSecret = $Secrets.Contains($name)
    if ($current.Contains($name)) {
        if ($isSecret -and $current[$name] -eq '') {
            # fill the empty value in place, keeping the line where it is
            for ($i = 0; $i -lt $lines.Count; $i++) {
                if ($lines[$i] -match "^\s*$name\s*=") {
                    $lines[$i] = "$name=$(New-Secret $Secrets[$name])"
                }
            }
            $changed.Add("$name (generated)")
        }
        continue
    }
    $value = if ($isSecret) { New-Secret $Secrets[$name] } else { $wanted[$name] }
    $lines.Add("$name=$value")
    $changed.Add($(if ($isSecret) { "$name (generated)" } else { "$name (example value)" }))
}

if ($changed.Count -gt 0) {
    [System.IO.File]::WriteAllText($envFile, ($lines -join $newline) + $newline, $utf8)
    foreach ($c in $changed) { Write-Host "added $c" }
} else {
    Write-Host '.env already has every variable; nothing changed'
}

# Checks on values you set yourself. Names only, never values.
$final = Read-EnvLines $envFile
foreach ($name in $Secrets.Keys) {
    $v = [string]$final[$name]
    if ($v -match '^change-me') { Write-Warning "$name is still the old change-me placeholder" }
}
foreach ($name in 'POSTGRES_PASSWORD', 'POSTGRES_APP_PASSWORD') {
    $v = [string]$final[$name]
    if ($v -and $v -notmatch '^[A-Za-z0-9]+$') {
        Write-Warning "$name must be letters and digits only (it goes into a connection URL)"
    }
}
$app = [string]$final['POSTGRES_APP_PASSWORD']
if ($app.Length -gt 0 -and $app.Length -lt 20) {
    Write-Warning 'POSTGRES_APP_PASSWORD must be at least 20 characters'
}
if ($app -and $app -ceq [string]$final['POSTGRES_PASSWORD']) {
    Write-Warning 'POSTGRES_APP_PASSWORD must differ from POSTGRES_PASSWORD'
}
