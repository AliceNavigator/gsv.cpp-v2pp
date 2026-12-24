@echo off
setlocal
for %%I in ("%~dp0..") do set "RT=%%~fI"
set "DEV=%~1"
if "%DEV%"=="" set "DEV=vulkan:1"
if "%GSV_CPU_OFFLOAD%"=="" set "GSV_CPU_OFFLOAD=0"
set "GSV_VERSION=v2proplus"
set "GSV_V2_FIXED_REF="
set "GSV_V2_FIXED_PROMPT="
set "GSV_V2_FIXED_PROMPT_LANG="
"%RT%\bin\gsv_server.exe" --models "%RT%\models_nikki" --device %DEV% --port 9880 ^
  --sidecar 127.0.0.1:9882 --allow-path "*" --verbose
