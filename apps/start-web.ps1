$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot/harness-web"
try {
    if (!(Test-Path node_modules)) {
        npm.cmd ci --no-audit --no-fund
        if ($LASTEXITCODE) { throw 'npm ci failed' }
    }
    npm.cmd run build -- --emptyOutDir false
    if ($LASTEXITCODE) { throw 'Web build failed' }
    python -X utf8 ../harness-gateway/server.py
} finally {
    Pop-Location
}
