param([string]$Mode = "all")

switch ($Mode) {
    "supervised" { $Cmd = "uv run python -u -m agent.train_supervised" }
    "rl"         { $Cmd = "uv run python -u -m agent.train_rl" }
    "all"        { $Cmd = "uv run python -u -m agent.train_supervised && uv run python -u -m agent.train_rl" }
    default {
        Write-Host "Usage: .\train_model_bg.ps1 [all|supervised|rl]"
        exit 1
    }
}

$proc = Start-Process -FilePath "cmd.exe" `
    -ArgumentList "/d /c `"($Cmd) > output.log 2>&1`"" `
    -WorkingDirectory $PSScriptRoot `
    -WindowStyle Hidden `
    -PassThru

Write-Host "Started $Mode training (PID: $($proc.Id)). Logs: Get-Content output.log -Wait"
Write-Host "To stop: taskkill /PID $($proc.Id) /T /F"
