# AlFareed repair: download 1.9.44, verify it, put it where the program runs from, start it.
# ASCII only. Windows PowerShell 5.1 compatible.
$ErrorActionPreference = 'Stop'
$url = 'https://github.com/Mohamed1000578/alfareed-app/releases/download/v1.9.44-code/alfareed-1.9.44.ps1'
$sz  = 934672
$sha = '3d3543eca9080cf7d303070a51e655e0c0dd4de5583c6c595aa69fe3593c915b'
function Say([string]$m) { Write-Host $m }

function DoFix {
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  $app = (Get-ChildItem -Path $env:LOCALAPPDATA -Recurse -Filter gui.ps1 -ErrorAction SilentlyContinue | Select-Object -First 1).DirectoryName
  if (-not $app) {
    $lg = Get-ChildItem -Path $env:LOCALAPPDATA -Recurse -Filter gui-start.log -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($lg) { $app = Join-Path $lg.DirectoryName 'app' }
  }
  if (-not $app) { Say 'FAIL: app folder not found'; return }
  if (-not (Test-Path -LiteralPath $app)) { New-Item -ItemType Directory -Path $app -Force | Out-Null }
  Say ('Target folder: ' + $app)
  $tmp = Join-Path $env:TEMP 'alfareed-new.ps1'
  if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
  Say 'Downloading 1.9.44 ...'
  Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
  $len = (Get-Item -LiteralPath $tmp).Length
  $h = (Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash.ToLower()
  if (($len -ne $sz) -or ($h -ne $sha)) {
    Say ('FAIL: file check size=' + $len + ' sha=' + $h)
    Say 'Nothing was replaced.'
    return
  }
  Say 'File verified.'
  $cur = Join-Path $app 'gui.ps1'
  $bak = Join-Path $app 'gui.ps1.prev'
  if (Test-Path -LiteralPath $cur) {
    try { Copy-Item -LiteralPath $cur -Destination $bak -Force } catch { }
  }
  Copy-Item -LiteralPath $tmp -Destination $cur -Force
  Say ('Installed 1.9.44 in ' + $app)
  $vb = $null
  foreach ($root in @('C:\Program Files', 'C:\Program Files (x86)')) {
    if (-not (Test-Path -LiteralPath $root)) { continue }
    $vb = Get-ChildItem -Path $root -Recurse -Filter alfareed.vbs -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($vb) { break }
  }
  if (-not $vb) { Say 'DONE: installed, but the launcher was not found. Open the app from its shortcut.'; return }
  $ok = 0
  try { Start-Process -FilePath 'wscript.exe' -ArgumentList ('"' + $vb.FullName + '"'); $ok = 1 } catch {
    try { Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-STA','-ExecutionPolicy','Bypass','-File',(Join-Path $vb.DirectoryName 'run.ps1')); $ok = 1 } catch { }
  }
  if ($ok -eq 1) { Say 'OK: installed and started' } else { Say 'DONE: installed, but it did not start. Open the app yourself.' }
}

try { DoFix } catch { Say ('FAIL: ' + $_.Exception.Message) }
Say '---'
Read-Host 'Press Enter to close'
