$procs = Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -eq 'gsv_server.exe') -or
    ($_.CommandLine -and ($_.CommandLine -match 'text_sidecar\.py' -or $_.CommandLine -match 'tlm_tts_proxy\.py'))
}
if (-not $procs) { 'nothing to stop'; exit 0 }
foreach ($p in $procs) {
    try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop; "stopped $($p.Name) pid=$($p.ProcessId)" }
    catch { "failed to stop pid=$($p.ProcessId): $($_.Exception.Message)" }
}
