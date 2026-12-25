<#
Local Postgres for development WITHOUT Docker (uses an existing PostgreSQL install).
Creates a private cluster in .local/pgdata on port 5433 — it never touches your system Postgres.

  .\scripts\dev_db.ps1 start     # init on first run, then start
  .\scripts\dev_db.ps1 stop
  .\scripts\dev_db.ps1 status

With Docker available, `docker compose up -d postgres` gives the same thing on the same port.
#>
param([Parameter(Position = 0)][ValidateSet("start", "stop", "status")][string]$Action = "start")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$data = Join-Path $root ".local\pgdata"
$log = Join-Path $root ".local\pg.log"
$port = 5433

$pgBin = $env:PG_BIN
if (-not $pgBin) {
    $found = Get-ChildItem "C:\Program Files\PostgreSQL" -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    if (-not $found) { throw "PostgreSQL not found. Install it or set PG_BIN to its bin directory." }
    $pgBin = Join-Path $found.FullName "bin"
}

switch ($Action) {
    "start" {
        if (-not (Test-Path (Join-Path $data "PG_VERSION"))) {
            New-Item -ItemType Directory -Force (Split-Path $data) | Out-Null
            & "$pgBin\initdb.exe" -D $data -U h0 --auth=trust -E UTF8 --locale=C | Out-Null
            $fresh = $true
        }
        & "$pgBin\pg_isready.exe" -h localhost -p $port -U h0 -d h0 | Out-Null
        if ($LASTEXITCODE -ne 0) {
            # Start-Process detaches the server so it survives this shell.
            Start-Process -FilePath "$pgBin\pg_ctl.exe" -WindowStyle Hidden `
                -ArgumentList "-D", "`"$data`"", "-o", "`"-p $port`"", "-l", "`"$log`"", "start"
            for ($i = 0; $i -lt 30; $i++) {
                Start-Sleep -Milliseconds 500
                & "$pgBin\pg_isready.exe" -h localhost -p $port -U h0 -d h0 | Out-Null
                if ($LASTEXITCODE -eq 0) { break }
            }
        }
        if ($fresh) {
            & "$pgBin\createdb.exe" -h localhost -p $port -U h0 h0
            & "$pgBin\createdb.exe" -h localhost -p $port -U h0 h0_test
        }
        & "$pgBin\pg_isready.exe" -h localhost -p $port -U h0 -d h0
    }
    "stop" { & "$pgBin\pg_ctl.exe" -D $data stop -m fast }
    "status" { & "$pgBin\pg_isready.exe" -h localhost -p $port -U h0 -d h0 }
}
