<#
Windows equivalent of the Makefile.

  .\scripts\tasks.ps1 install      # uv sync
  .\scripts\tasks.ps1 db           # start the local Postgres (no Docker needed)
  .\scripts\tasks.ps1 migrate
  .\scripts\tasks.ps1 seed         # 10 years of NIFTY 50 data (about an hour, resumable)
  .\scripts\tasks.ps1 api          # FastAPI on :8000
  .\scripts\tasks.ps1 frontend     # Vite dev server on :5173
  .\scripts\tasks.ps1 worker       # daily ingestion + watchlist
  .\scripts\tasks.ps1 test         # fast tests      (test-all = including slow ones)
  .\scripts\tasks.ps1 lint | typecheck | eval | eval-quick | demo

If uv fails with a certificate error (TLS-inspecting antivirus or proxy), this script already
sets UV_SYSTEM_CERTS=1 so uv trusts the Windows certificate store.
#>
param([Parameter(Position = 0)][string]$Task = "help")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:UV_SYSTEM_CERTS = "1"
$env:PYTHONIOENCODING = "utf-8"

switch ($Task) {
    "install"    { uv sync; if ($?) { Push-Location frontend; npm install; Pop-Location } }
    "db"         { & "$PSScriptRoot\dev_db.ps1" start }
    "db-stop"    { & "$PSScriptRoot\dev_db.ps1" stop }
    "migrate"    { uv run alembic upgrade head }
    "seed"       { uv run python -m backend.data_layer.ingest seed --years 10 }
    "daily"      { uv run python -m backend.data_layer.ingest daily }
    "api"        { uv run uvicorn backend.api.main:app --reload }
    "worker"     { uv run python -m backend.worker }
    "frontend"   { Push-Location frontend; npm run dev; Pop-Location }
    "test"       { uv run pytest -m "not slow" }
    "test-all"   { uv run pytest }
    "lint"       { uv run ruff check .; if ($?) { uv run ruff format --check . } }
    "format"     { uv run ruff check --fix .; uv run ruff format . }
    "typecheck"  { uv run mypy; if ($?) { Push-Location frontend; npm run typecheck; Pop-Location } }
    "eval"       { uv run python -m backend.evals.run_all }
    "eval-quick" { uv run python -m backend.evals.run_all --quick --skip-llm }
    "demo"       { uv run python scripts/demo_runs.py }
    default      { Get-Help $PSCommandPath }
}
