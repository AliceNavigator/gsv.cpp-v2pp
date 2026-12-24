@echo off
setlocal
for %%I in ("%~dp0..") do set "RT=%%~fI"
set "DEV=%~1"
if "%DEV%"=="" set "DEV=vulkan:1"
start "gsv sidecar 9882" cmd /k ""%RT%\scripts\start_sidecar.bat""
powershell -NoProfile -Command "$u='http://127.0.0.1:9882/health'; for($i=0;$i -lt 30;$i++){ try{ $r=Invoke-RestMethod $u -TimeoutSec 2; if($r.ready){ exit 0 } }catch{}; Start-Sleep -Seconds 1 }; exit 1"
start "gsv server 9880 (%DEV%)" cmd /k ""%RT%\scripts\start_server.bat" %DEV%"
start "tlm proxy 9883" cmd /k ""%RT%\scripts\start_proxy.bat""
echo Started: sidecar(9882), gsv_server(9880, device=%DEV%), tlm proxy(9883)
echo TLM site url = http://127.0.0.1:9883/tts
