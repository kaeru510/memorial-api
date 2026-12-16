# keep_app.ps1 - アプリを動かし続ける見張り（2026-12-16、スマホから使うため PC はつけっぱなし）
# PC にログインすると スタートアップ の keep_app.vbs がこれを隠れて動かす。
# 30秒おきに、AivisSpeech（10101）と各アプリが止まっていれば立ち上げ直す。
#   - アバター生成: 8000、データはこのフォルダ
#   - おじいちゃん（話すだけ）: C:\dev\grandpa\app.env があれば、その PORT で、そこに書いた設定（データの置き場など）で
# 見張りを止める: タスクマネージャーで powershell（keep_app.ps1）を終わらせる。
$ErrorActionPreference = "SilentlyContinue"
$App = "C:\dev\memorial-api"
$Py = "C:\Users\yamada\anaconda3\envs\grave\python.exe"
$Aivis = "$App\AivisSpeech-Engine-Windows-x64-1.2.0\Windows-x64\run.exe"
$Log = "$App\keep_app.log"
$EnvFiles = @("C:\dev\grandpa\app.env")

# 見張りは1つだけ
$me = $PID
$others = Get-CimInstance Win32_Process -Filter "name='powershell.exe'" | Where-Object { $_.ProcessId -ne $me -and $_.CommandLine -like "*keep_app.ps1*" }
if ($others) { exit }

function Test-Port($p) { [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) }
function Write-Log($m) { Add-Content -Path $Log -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) -Encoding utf8 }

function Read-AppEnv($path) {
    $h = @{}
    foreach ($line in Get-Content -Path $path -Encoding utf8) {
        $t = $line.Trim()
        if ($t -eq "" -or $t.StartsWith("#") -or -not $t.Contains("=")) { continue }
        $i = $t.IndexOf("=")
        $h[$t.Substring(0, $i).Trim()] = $t.Substring($i + 1).Trim()
    }
    return $h
}

function Start-App($port, $vars, $logDir) {
    # 設定は起動する間だけ環境変数に入れる（アプリは親の環境変数を受け継ぐ）
    foreach ($k in $vars.Keys) { Set-Item -Path "env:$k" -Value $vars[$k] }
    $env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
    foreach ($n in "server_out", "server_err") { Move-Item -Force "$logDir\$n.log" "$logDir\$n.prev.log" }  # 前の記録は1つだけ残す
    Start-Process -FilePath $Py -ArgumentList "-m uvicorn main:app --host 127.0.0.1 --port $port" -WorkingDirectory $App `
        -WindowStyle Hidden -RedirectStandardOutput "$logDir\server_out.log" -RedirectStandardError "$logDir\server_err.log"
    foreach ($k in $vars.Keys) { Remove-Item -Path "env:$k" }
}

Write-Log "見張りを始めました"
while ($true) {
    if (-not (Test-Port 10101) -and (Test-Path $Aivis)) {
        Write-Log "AivisSpeech を起動"
        Start-Process -FilePath $Aivis -ArgumentList "--host 127.0.0.1 --port 10101" -WindowStyle Hidden
    }
    $started = $false
    if (-not (Test-Port 8000)) {
        Write-Log "アバター生成（8000）を起動"
        Start-App 8000 @{} $App
        $started = $true
    }
    foreach ($f in $EnvFiles) {
        if (-not (Test-Path $f)) { continue }
        $vars = Read-AppEnv $f
        $port = [int]$vars["PORT"]
        $vars.Remove("PORT")
        if ($port -and -not (Test-Port $port)) {
            Write-Log "$(Split-Path $f -Parent) の話すだけのアプリ（$port）を起動"
            Start-App $port $vars (Split-Path $f -Parent)
            $started = $true
        }
    }
    if ($started) { Start-Sleep -Seconds 60 }  # 立ち上がるまで待つ（二重に起動しない）
    Start-Sleep -Seconds 30
}
