<#
.SYNOPSIS
    掌柜智库 (shopkeeper-brain) 一键启动/停止脚本。
.DESCRIPTION
    默认在新控制台窗口中分别启动：
      1. 知识库导入服务 (api.file_import_service, 端口 8000)
      2. 智能问答查询服务 (api.query_service, 端口 8001)
      3. 只读查询 MCP 服务 (api.mcp_query_server, 端口 8002)
      4. 管理员导入 MCP 服务 (api.mcp_import_server, 端口 8003)
    支持参数：
      -Stop         一键停止 8000 / 8001 / 8002 / 8003 端口对应的服务进程
      -OpenBrowser  服务就绪后自动在默认浏览器打开前端页面
      -TimeoutSec   等待服务就绪的超时秒数（默认 60 秒）
.EXAMPLE
    .\start.ps1
    .\start.ps1 -OpenBrowser
    .\start.ps1 -Stop
#>
param(
    [switch]$Stop,
    [switch]$OpenBrowser,
    [int]$TimeoutSec = 60
)

$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$EnvFile = Join-Path $ProjectRoot ".env"

# 确保局域网基础服务（如 Milvus/MongoDB/MinIO）不走系统 HTTP 代理，避免 gRPC 连接超时
$extraNoProxy = @("localhost", "127.0.0.1", "::1")
if (Test-Path -LiteralPath $EnvFile) {
    $envLines = Get-Content -LiteralPath $EnvFile -ErrorAction SilentlyContinue
    foreach ($line in $envLines) {
        if ($line -match '^\s*(MILVUS_URL|MONGO_HOST|MINIO_ENDPOINT)\s*=\s*(.+)$') {
            $val = $matches[2].Trim().Trim('"').Trim("'")
            if ($val -match '(\d{1,3}(?:\.\d{1,3}){3})') {
                $extraNoProxy += $matches[1]
            }
        }
    }
}
$currentNoProxy = @()
if ($env:NO_PROXY) {
    $currentNoProxy = $env:NO_PROXY -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }
}
$mergedNoProxy = ($currentNoProxy + $extraNoProxy | Select-Object -Unique) -join ','
$env:NO_PROXY = $mergedNoProxy
$env:no_proxy = $mergedNoProxy

$Services = @(
    @{
        Name       = "知识库导入服务"
        Module     = "api.file_import_service"
        Port       = 8000
        HealthUrl  = "http://127.0.0.1:8000/import.html"
        PageUrl    = "http://127.0.0.1:8000/import.html"
        WindowName = "shopkeeper-brain | Import Service (:8000)"
    },
    @{
        Name       = "智能问答查询服务"
        Module     = "api.query_service"
        Port       = 8001
        HealthUrl  = "http://127.0.0.1:8001/health"
        PageUrl    = "http://127.0.0.1:8001/chat.html"
        WindowName = "shopkeeper-brain | Query Service (:8001)"
    },
    @{
        Name       = "只读查询 MCP 服务"
        Module     = "api.mcp_query_server"
        Port       = 8002
        HealthUrl  = "http://127.0.0.1:8002/health"
        PageUrl    = "http://127.0.0.1:8002/mcp"
        WindowName = "shopkeeper-brain | Query MCP (:8002)"
    },
    @{
        Name       = "管理员导入 MCP 服务"
        Module     = "api.mcp_import_server"
        Port       = 8003
        HealthUrl  = "http://127.0.0.1:8003/health"
        PageUrl    = "http://127.0.0.1:8003/mcp"
        WindowName = "shopkeeper-brain | Import MCP (:8003)"
    }
)

function Get-ListeningPid {
    param([int]$Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $conn) {
        return [int]$conn.OwningProcess
    }
    return $null
}

function Stop-ProjectServices {
    $stoppedAny = $false
    foreach ($svc in $Services) {
        $listeningPid = Get-ListeningPid -Port $svc.Port
        if ($null -ne $listeningPid) {
            try {
                Stop-Process -Id $listeningPid -Force -ErrorAction Stop
                Write-Host "[已停止] $($svc.Name) (端口 $($svc.Port), PID $listeningPid)" -ForegroundColor Yellow
                $stoppedAny = $true
            } catch {
                Write-Host "[停止失败] $($svc.Name) (端口 $($svc.Port), PID $listeningPid): $($_.Exception.Message)" -ForegroundColor Red
            }
        } else {
            Write-Host "[未运行] $($svc.Name) (端口 $($svc.Port))" -ForegroundColor DarkGray
        }
    }
    if (-not $stoppedAny) {
        Write-Host "当前没有正在运行的服务。" -ForegroundColor Cyan
    }
}

function Wait-ServiceReady {
    param(
        [hashtable]$Service,
        [int]$MaxSeconds
    )
    $deadline = (Get-Date).AddSeconds($MaxSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $Service.HealthUrl -UseBasicParsing -TimeoutSec 2 -ErrorAction Stop
            if ($resp.StatusCode -eq 200) {
                return $true
            }
        } catch {
            Start-Sleep -Milliseconds 1000
        }
    }
    return $false
}

if ($Stop) {
    Stop-ProjectServices
    exit 0
}

if (-not (Test-Path -LiteralPath $PythonExe)) {
    Write-Host "[错误] 未找到虚拟环境解释器：$PythonExe" -ForegroundColor Red
    Write-Host "请先在项目根目录执行 'uv sync' 初始化环境。" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path -LiteralPath $EnvFile)) {
    Write-Host "[警告] 未检测到 .env 文件，服务启动或运行可能缺少必要配置（可参考 .env.example）。" -ForegroundColor Yellow
}

Write-Host "=== 正在启动掌柜智库 (shopkeeper-brain) ===" -ForegroundColor Cyan
$startedServices = @()

foreach ($svc in $Services) {
    $existingPid = Get-ListeningPid -Port $svc.Port
    if ($null -ne $existingPid) {
        Write-Host "[已运行] $($svc.Name) 已监听端口 $($svc.Port) (PID $existingPid)，跳过重复启动。" -ForegroundColor Green
        continue
    }

    $escapedRoot = $ProjectRoot.Replace("'", "''")
    $escapedPython = $PythonExe.Replace("'", "''")
    $escapedTitle = $svc.WindowName.Replace("'", "''")
    $launchCmd = "`$Host.UI.RawUI.WindowTitle = '$escapedTitle'; Set-Location -LiteralPath '$escapedRoot'; & '$escapedPython' -m $($svc.Module)"

    Start-Process -FilePath "powershell.exe" `
        -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $launchCmd) `
        -WorkingDirectory $ProjectRoot | Out-Null

    Write-Host "[启动中] $($svc.Name) (端口 $($svc.Port))..." -ForegroundColor Cyan
    $startedServices += $svc
}

$allReady = $true
foreach ($svc in $startedServices) {
    Write-Host "等待 $($svc.Name) 就绪 (最多 $TimeoutSec 秒)..." -ForegroundColor DarkCyan
    if (Wait-ServiceReady -Service $svc -MaxSeconds $TimeoutSec) {
        $readyPid = Get-ListeningPid -Port $svc.Port
        Write-Host "[已就绪] $($svc.Name) -> $($svc.PageUrl) (PID $readyPid)" -ForegroundColor Green
    } else {
        Write-Host "[超时] $($svc.Name) 在 $TimeoutSec 秒内未响应 $($svc.HealthUrl)，请查看对应服务窗口日志。" -ForegroundColor Red
        $allReady = $false
    }
}

Write-Host ""
Write-Host "访问地址：" -ForegroundColor Cyan
foreach ($svc in $Services) {
    Write-Host "  - $($svc.Name): $($svc.PageUrl)" -ForegroundColor White
}
Write-Host "提示：如需一键关闭所有服务，请执行 .\start.ps1 -Stop" -ForegroundColor DarkGray

if ($OpenBrowser -and $allReady) {
    foreach ($svc in $Services | Where-Object { $_.PageUrl -like "*.html" }) {
        Start-Process $svc.PageUrl
    }
}
