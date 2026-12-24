@echo off
setlocal
for %%I in ("%~dp0..") do set "RT=%%~fI"
"%RT%\py\python.exe" "%RT%\scripts\tlm_tts_proxy.py" --listen 127.0.0.1:9883 --backend http://127.0.0.1:9880/tts
