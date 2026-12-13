# AlFareed repair: download 1.9.44, verify it, put it where the program runs from, start it.
# ASCII only. Windows PowerShell 5.1 compatible.
$ErrorActionPreference = 'Stop'
$url = 'https://github.com/Mohamed1000578/alfareed-app/releases/download/v1.9.44-code/alfareed-1.9.44.ps1'
$sz  = 934672
$sha = '3d3543eca9080cf7d303070a51e655e0c0dd4de5583c6c595aa69fe3593c915b'
$bad = '\\Packages\\|\\Temp\\|\\Downloads\\|\\WindowsApps\\|Unigram|\\OneDrive\\'
$roots = @('C:\Program Files', 'C:\Program Files (x86)')
if ($env:LOCALAPPDATA) { $roots += $env:LOCALAPPDATA }
function Say([string]$m) { Write-Host $m }

function FindApps {
  $found = New-Object System.Collections.ArrayList
  $logs = @()
  foreach ($r in $roots) {
    if (-not (Test-Path -LiteralPath $r)) { continue }
    $logs += @(Get-ChildItem -Path $r -Recurse -Filter gui-start.log -ErrorAction SilentlyContinue |
               Where-Object { $_.FullName -notmatch $bad })
  }
  foreach ($l in @($logs | Sort-Object LastWriteTime -Descending)) {
    $cand = Join-Path $l.DirectoryName 'app'
    if (Test-Path -LiteralPath $cand) { if (-not $found.Contains($cand)) { [void]$found.Add($cand) } }
    if (-not $found.Contains($l.DirectoryName)) { [void]$found.Add($l.DirectoryName) }
  }
  foreach ($r in $roots) {
    if (-not (Test-Path -LiteralPath $r)) { continue }
    $hits = @(Get-ChildItem -Path $r -Recurse -Filter gui.ps1 -ErrorAction SilentlyContinue |
              Where-Object { $_.FullName -notmatch $bad })
    foreach ($h in $hits) {
      $d = $h.DirectoryName
      if ((Test-Path -LiteralPath (Join-Path $d 'name.ps1')) -or (Test-Path -LiteralPath (Join-Path $d 'version.txt')) -or (Test-Path -LiteralPath (Join-Path $d 'gui.ps1.prev'))) {
        if (-not $found.Contains($d)) { [void]$found.Add($d) }
      }
    }
  }
  return $found
}

function CanWrite([string]$dir) {
  try {
    $t = Join-Path $dir ('w-' + [guid]::NewGuid().ToString('N') + '.tmp')
    [IO.File]::WriteAllText($t, 'x')
    Remove-Item -LiteralPath $t -Force -ErrorAction SilentlyContinue
    return $true
  } catch { return $false }
}

function FindLauncher([string]$app) {
  foreach ($c in @((Join-Path $app 'alfareed.vbs'), (Join-Path (Split-Path -Parent $app) 'alfareed.vbs'))) {
    if (Test-Path -LiteralPath $c) { return @{ kind = 'vbs'; path = $c } }
  }
  foreach ($root in @('C:\Program Files', 'C:\Program Files (x86)')) {
    if (-not (Test-Path -LiteralPath $root)) { continue }
    $v = Get-ChildItem -Path $root -Recurse -Filter alfareed.vbs -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($v) { return @{ kind = 'vbs'; path = $v.FullName } }
  }
  $r = Join-Path $app 'run.ps1'
  if (Test-Path -LiteralPath $r) { return @{ kind = 'run'; path = $r } }
  return $null
}

function LaunchApp([string]$app) {
  $ln = FindLauncher $app
  if ($ln) {
    Say ('Launcher: ' + $ln.path)
    if ($ln.kind -eq 'vbs') {
      try { Start-Process -FilePath 'wscript.exe' -ArgumentList ('"' + $ln.path + '"'); return $true } catch { }
    }
    try { Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-STA','-ExecutionPolicy','Bypass','-File',('"' + $ln.path + '"')); return $true } catch { }
  }
  try {
    $shell = New-Object -ComObject WScript.Shell
    foreach ($p in @((Join-Path $env:USERPROFILE 'Desktop'), (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'))) {
      if (-not (Test-Path -LiteralPath $p)) { continue }
      foreach ($lnk in (Get-ChildItem -Path $p -Recurse -Filter *.lnk -ErrorAction SilentlyContinue)) {
        try {
          $t = [string]$shell.CreateShortcut($lnk.FullName).TargetPath
          if ($t -match 'alfareed|gui\.ps1') { Start-Process -FilePath $lnk.FullName; return $true }
        } catch { }
      }
    }
  } catch { }
  return $false
}

function DoFix {
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  $list = FindApps
  if ($list.Count -eq 0) {
    Say 'NOT FOUND: the AlFareed program folder is not on this PC. Reinstall AlFareed from the setup file you downloaded before.'
    return
  }
  foreach ($p in $list) { Say ('Found: ' + $p) }
  $target = $null
  foreach ($p in $list) { if (Test-Path -LiteralPath (Join-Path $p 'gui.ps1')) { $target = $p; break } }
  if (-not $target) { $target = $list[0] }
  Say ('Target folder: ' + $target)
  $tmp = Join-Path $env:TEMP 'alfareed-new.ps1'
  if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
  Say 'Downloading 1.9.44 ...'
  Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
  $len = (Get-Item -LiteralPath $tmp).Length
  $h = (Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash.ToLower()
  if (($len -ne $sz) -or ($h -ne $sha)) { Say ('FAIL: file check size=' + $len + ' sha=' + $h); Say 'Nothing was replaced.'; return }
  Say 'File verified.'
  $cur = Join-Path $target 'gui.ps1'
  $bak = Join-Path $target 'gui.ps1.prev'
  if (CanWrite $target) {
    if (Test-Path -LiteralPath $cur) { try { Copy-Item -LiteralPath $cur -Destination $bak -Force } catch { } }
    Copy-Item -LiteralPath $tmp -Destination $cur -Force
  } else {
    Say 'This folder needs administrator rights. Windows will ask you now - choose Yes.'
    $helper = Join-Path $env:TEMP 'alfareed-copy.ps1'
    $code = @'
param([string]$target, [string]$src)
$cur = Join-Path $target 'gui.ps1'
$bak = Join-Path $target 'gui.ps1.prev'
$out = Join-Path $env:TEMP 'alfareed-copy-result.txt'
try {
  if (Test-Path -LiteralPath $cur) { Copy-Item -LiteralPath $cur -Destination $bak -Force }
  Copy-Item -LiteralPath $src -Destination $cur -Force
  Set-Content -LiteralPath $out -Value 'OK' -Encoding ASCII
} catch { Set-Content -LiteralPath $out -Value ('ERR ' + $_.Exception.Message) -Encoding ASCII }
'@
    Set-Content -LiteralPath $helper -Value $code -Encoding ASCII
    $res = Join-Path $env:TEMP 'alfareed-copy-result.txt'
    if (Test-Path -LiteralPath $res) { Remove-Item -LiteralPath $res -Force -ErrorAction SilentlyContinue }
    try {
      Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',('"' + $helper + '"'),('-"' + $target + '"'),('-"' + $tmp + '"'))
    } catch {
      Say ('FAIL: administrator step was refused. Nothing was changed.')
      return
    }
    $r = ''
    try { $r = [string](Get-Content -LiteralPath $res -Raw) } catch { $r = '' }
    if ($r.Trim() -ne 'OK') { Say ('FAIL: admin copy did not finish. ' + $r.Trim()); return }
  }
  $after = 0
  try { $after = (Get-Item -LiteralPath $cur).Length } catch { $after = 0 }
  if ($after -ne $sz) { Say ('FAIL: installed file size=' + $after); return }
  Say ('INSTALLED: ' + $cur)
  if (LaunchApp $target) { Say 'OK: 1.9.44 installed and the program was started.' }
  else { Say 'OK: 1.9.44 installed. Open the program from its desktop shortcut.' }
}

try { DoFix } catch { Say ('FAIL: ' + $_.Exception.Message) }
Say '---'
Read-Host 'Press Enter to close'
