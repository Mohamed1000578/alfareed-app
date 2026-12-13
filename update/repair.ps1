# AlFareed repair: download 1.9.44, verify it, put it where the program runs from, start it.
# ASCII only. Windows PowerShell 5.1 compatible.
$ErrorActionPreference = 'Stop'
$url = 'https://github.com/Mohamed1000578/alfareed-app/releases/download/v1.9.44-code/alfareed-1.9.44.ps1'
$sz  = 934672
$sha = '3d3543eca9080cf7d303070a51e655e0c0dd4de5583c6c595aa69fe3593c915b'
$bad = '\\Packages\\|\\Temp\\|\\Downloads\\|\\WindowsApps\\|Unigram|\\OneDrive\\'
function Say([string]$m) { Write-Host $m }

function FindApp {
  # 1) strongest evidence: the program's own log. The app folder is the "app"
  #    folder next to the folder that holds gui-start.log.
  $logs = @(Get-ChildItem -Path $env:LOCALAPPDATA -Recurse -Filter gui-start.log -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -notmatch $bad } | Sort-Object LastWriteTime -Descending)
  foreach ($l in $logs) {
    $cand = Join-Path $l.DirectoryName 'app'
    if (Test-Path -LiteralPath $cand) {
      Say ('Evidence: log ' + $l.FullName)
      return $cand
    }
  }
  # 2) a gui.ps1 that sits in a real program folder: it has version.txt or name.ps1
  $hits = @(Get-ChildItem -Path $env:LOCALAPPDATA -Recurse -Filter gui.ps1 -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -notmatch $bad })
  foreach ($h in $hits) {
    $d = $h.DirectoryName
    if ((Test-Path -LiteralPath (Join-Path $d 'version.txt')) -or (Test-Path -LiteralPath (Join-Path $d 'name.ps1'))) {
      Say ('Evidence: program file ' + $h.FullName)
      return $d
    }
  }
  return $null
}

function FindLauncher([string]$app) {
  # a) right next to the program file, or in the data folder above it
  if ($app) {
    foreach ($c in @((Join-Path $app 'alfareed.vbs'), (Join-Path (Split-Path -Parent $app) 'alfareed.vbs'))) {
      if (Test-Path -LiteralPath $c) { return @{ kind = 'vbs'; path = $c } }
    }
  }
  # b) Program Files, both of them
  foreach ($root in @('C:\Program Files', 'C:\Program Files (x86)')) {
    if (-not (Test-Path -LiteralPath $root)) { continue }
    $v = Get-ChildItem -Path $root -Recurse -Filter alfareed.vbs -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($v) { return @{ kind = 'vbs'; path = $v.FullName } }
  }
  # c) the user profile, skipping download and app-package folders
  if ($env:LOCALAPPDATA) {
    $v = Get-ChildItem -Path $env:LOCALAPPDATA -Recurse -Filter alfareed.vbs -ErrorAction SilentlyContinue |
         Where-Object { $_.FullName -notmatch $bad } | Select-Object -First 1
    if ($v) { return @{ kind = 'vbs'; path = $v.FullName } }
  }
  # d) a run.ps1 sitting next to the program file
  if ($app) {
    $r = Join-Path $app 'run.ps1'
    if (Test-Path -LiteralPath $r) { return @{ kind = 'run'; path = $r } }
  }
  return $null
}

function FindShortcut {
  $shell = $null
  try { $shell = New-Object -ComObject WScript.Shell } catch { return $null }
  $places = @()
  if ($env:USERPROFILE) { $places += (Join-Path $env:USERPROFILE 'Desktop') }
  if ($env:APPDATA) { $places += (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs') }
  if ($env:PUBLIC) { $places += (Join-Path $env:PUBLIC 'Desktop') }
  foreach ($p in $places) {
    if (-not (Test-Path -LiteralPath $p)) { continue }
    foreach ($lnk in (Get-ChildItem -Path $p -Recurse -Filter *.lnk -ErrorAction SilentlyContinue)) {
      try {
        $t = [string]$shell.CreateShortcut($lnk.FullName).TargetPath
        if ($t -match 'alfareed|gui\.ps1') { return $lnk.FullName }
      } catch { }
    }
  }
  return $null
}

function DoFix {
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  $app = FindApp
  if (-not $app) { Say 'FAIL: no AlFareed program folder found. Nothing was changed.'; return }
  if (-not (Test-Path -LiteralPath $app)) { Say ('FAIL: folder missing: ' + $app); return }
  Say ('Target folder: ' + $app)
  $mark = @('gui-start.log', 'version.txt', 'gui.ps1', 'name.ps1', 'gui.ps1.prev')
  $seen = @()
  foreach ($f in $mark) { if (Test-Path -LiteralPath (Join-Path $app $f)) { $seen += $f } }
  if ($seen.Count -eq 0) { Say 'FAIL: that folder has no AlFareed files. Nothing was changed.'; return }
  Say ('Files found there: ' + ($seen -join ', '))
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
  $after = (Get-Item -LiteralPath $cur).Length
  if ($after -ne $sz) { Say ('FAIL: installed file size=' + $after); return }
  Say ('INSTALLED FILE: ' + $cur + '  size=' + $after)
  $ln = FindLauncher $app
  if ($ln) { Say ('Launcher: ' + $ln.path) } else { Say 'Launcher: none found' }
  $ok = 0
  if ($ln -and $ln.kind -eq 'vbs') {
    try { Start-Process -FilePath 'wscript.exe' -ArgumentList ('"' + $ln.path + '"'); $ok = 1 } catch { }
  }
  if (($ok -eq 0) -and $ln -and $ln.kind -eq 'run') {
    try { Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-STA','-ExecutionPolicy','Bypass','-File',('"' + $ln.path + '"')); $ok = 1 } catch { }
  }
  if ($ok -eq 0) {
    $sc = FindShortcut
    if ($sc) {
      Say ('Shortcut: ' + $sc)
      try { Start-Process -FilePath $sc; $ok = 1 } catch { }
    }
  }
  if ($ok -eq 1) {
    Say 'OK: 1.9.44 installed and the program was started.'
  } else {
    Say 'DONE: 1.9.44 installed in the folder above. Open the program from its desktop shortcut.'
  }
}

try { DoFix } catch { Say ('FAIL: ' + $_.Exception.Message) }
Say '---'
Read-Host 'Press Enter to close'
