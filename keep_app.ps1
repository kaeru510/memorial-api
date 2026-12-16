# keep_app.ps1 - アプリを動かし続ける見張り（2026-12-16、スマホから使うため PC はつけっぱなし）
# PC にログインすると スタートアップ の keep_app.vbs がこれを隠れて動かす。
# 30秒おきに、アプリ（8000）と AivisSpeech（10101）が止まっていれば立ち上げ直す。
# 見張りを止める: タスクマネージャーで powershell（keep_app.ps1）を終わらせる。
$ErrorActionPreference = "SilentlyContinue"
$App = "C:\dev\memorial-api"
$Py = "C:\Users\yamada\anaconda3\envs\grave\python.exe"
$Aivis = "$App\AivisSpeech-Engine-Windows-x64-1.2.0\Windows-x64\run.exe"
$Log = "$App\keep_app.log"

# 見張りは1つだけ
$me = $PID
$others = Get-CimInstance Win32_Process -Filter "name='powershell.exe'" | Where-Object { $_.ProcessId -ne $me -and $_.CommandLine -like "*keep_app.ps1*" }
if ($others) { exit }

function Test-Port($p) { [bool](Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) }
function Write-Log($m) { Add-Content -Path $Log -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $m) -Encoding utf8 }

Write-Log "見張りを始めました"
while ($true) {
    if (-not (Test-Port 10101) -and (Test-Path $Aivis)) {
        Write-Log "AivisSpeech を起動"
        Start-Process -FilePath $Aivis -ArgumentList "--host 127.0.0.1 --port 10101" -WindowStyle Hidden
    }
    if (-not (Test-Port 8000)) {
        Write-Log "アプリを起動"
        foreach ($n in "server_out", "server_err") { Move-Item -Force "$App\$n.log" "$App\$n.prev.log" }  # 前の記録は1つだけ残す
        $env:PYTHONUTF8 = "1"; $env:PYTHONUNBUFFERED = "1"
        Start-Process -FilePath $Py -ArgumentList "-m uvicorn main:app --host 127.0.0.1 --port 8000" -WorkingDirectory $App `
            -WindowStyle Hidden -RedirectStandardOutput "$App\server_out.log" -RedirectStandardError "$App\server_err.log"
        Start-Sleep -Seconds 60  # 立ち上がるまで待つ（二重に起動しない）
    }
    Start-Sleep -Seconds 30
}
