# AlFareed repair 2: find the program from its shortcuts or its folders, then install 1.9.44.
# ASCII only. Windows PowerShell 5.1 compatible. All output is copied to the clipboard.
$ErrorActionPreference = 'Stop'
$url = 'https://github.com/Mohamed1000578/alfareed-app/releases/download/v1.9.44-code/alfareed-1.9.44.ps1'
$sz  = 934672
$sha = '3d3543eca9080cf7d303070a51e655e0c0dd4de5583c6c595aa69fe3593c915b'
$bad = '\\Packages\\|\\Temp\\|\\Downloads\\|\\WindowsApps\\|Unigram|\\OneDrive\\'
$log = New-Object System.Collections.ArrayList
function Say([string]$m) { Write-Host $m; [void]$log.Add([string]$m) }

$cands = New-Object System.Collections.ArrayList
function AddCand([string]$d) {
  if (-not $d) { return }
  if (-not (Test-Path -LiteralPath $d)) { return }
  if ($cands.Contains($d)) { return }
  $m = @('gui.ps1', 'name.ps1', 'version.txt', 'gui-start.log')
  $ok = $false
  foreach ($f in $m) { if (Test-Path -LiteralPath (Join-Path $d $f)) { $ok = $true } }
  if (-not $ok) { return }
  [void]$cands.Add($d)
}

function ScanRegistry {
  $keys = @(
    'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*',
    'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*'
  )
  foreach ($k in $keys) {
    try {
      foreach ($p in (Get-ItemProperty -Path $k -ErrorAction SilentlyContinue)) {
        $loc = [string]$p.InstallLocation
        $ico = [string]$p.DisplayIcon
        if (($loc -match 'gui\.ps1|alfareed') -or ($ico -match 'gui\.ps1|alfareed')) {
          Say ('REG ' + [string]$p.PSChildName + ' -> ' + $loc + ' ' + $ico)
          if ($loc) { AddCand $loc }
          if ($ico) { try { AddCand (Split-Path -Parent ($ico.Trim('"'))) } catch { } }
        }
      }
    } catch { }
  }
  try {
    $run = Get-ItemProperty -Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run' -ErrorAction SilentlyContinue
    foreach ($pr in $run.PSObject.Properties) {
      $v = [string]$pr.Value
      if ($v -match 'alfareed|gui\.ps1|run\.ps1') {
        Say ('RUNKEY ' + $pr.Name + ' = ' + $v)
        if ($v -match '([A-Za-z]:\\.*\\.ps1)') { try { $pp = $matches[1].Trim('"'); AddCand (Split-Path -Parent $pp) } catch { } }
      }
    }
  } catch { }
}

function ScanShortcuts {
  $shell = $null
  try { $shell = New-Object -ComObject WScript.Shell } catch { Say 'Shortcuts: cannot read them here.'; return }
  $places = @()
  if ($env:USERPROFILE) { $places += (Join-Path $env:USERPROFILE 'Desktop') }
  if ($env:PUBLIC) { $places += (Join-Path $env:PUBLIC 'Desktop') }
  if ($env:APPDATA) { $places += (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs') }
  if ($env:ProgramData) { $places += (Join-Path $env:ProgramData 'Microsoft\Windows\Start Menu\Programs') }
  $n = 0
  foreach ($p in $places) {
    if (-not (Test-Path -LiteralPath $p)) { continue }
    foreach ($lnk in (Get-ChildItem -Path $p -Recurse -Filter *.lnk -ErrorAction SilentlyContinue)) {
      $n = $n + 1
      $t = ''
      $a = ''
      try { $s = $shell.CreateShortcut($lnk.FullName); $t = [string]$s.TargetPath; $a = [string]$s.Arguments } catch { }
      Say ('LNK ' + $lnk.FullName + ' -> ' + $t + ' ' + $a)
      if ($t -match 'gui\.ps1|run\.ps1|alfareed') {
        $d = Split-Path -Parent $t
        Say ('  shortcut points at the program folder: ' + $d)
        AddCand $d
      }
    }
  }
  Say ('Shortcuts checked: ' + $n)
}

function ScanFolders {
  $roots = @()
  if ($env:LOCALAPPDATA) { $roots += $env:LOCALAPPDATA }
  $roots += 'C:\Program Files'
  $roots += 'C:\Program Files (x86)'
  if ($env:APPDATA) { $roots += $env:APPDATA }
  foreach ($r in $roots) {
    if (-not (Test-Path -LiteralPath $r)) { Say ('Tried: ' + $r + ' (not there)'); continue }
    Say ('Tried: ' + $r)
    foreach ($f in @('gui.ps1', 'gui-start.log')) {
      $hits = @(Get-ChildItem -Path $r -Recurse -Filter $f -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -notmatch $bad })
      foreach ($h in $hits) {
        Say ('  found ' + $f + ': ' + $h.FullName)
        if ($f -eq 'gui-start.log') {
          AddCand (Join-Path $h.DirectoryName 'app')
          AddCand $h.DirectoryName
        } else {
          $d = $h.DirectoryName
          if ((Test-Path -LiteralPath (Join-Path $d 'name.ps1')) -or (Test-Path -LiteralPath (Join-Path $d 'version.txt')) -or (Test-Path -LiteralPath (Join-Path $d 'gui.ps1.prev')) -or ((Split-Path -Leaf $d) -eq 'app')) {
            AddCand $d
          }
        }
      }
    }
  }
}

function CanWrite([string]$dir) {
  try {
    $t = Join-Path $dir ('w-' + [guid]::NewGuid().ToString('N') + '.tmp')
    [IO.File]::WriteAllText($t, 'x')
    Remove-Item -LiteralPath $t -Force -ErrorAction SilentlyContinue
    return $true
  } catch { return $false }
}

function LaunchApp([string]$app) {
  $tries = @((Join-Path $app 'alfareed.vbs'), (Join-Path (Split-Path -Parent $app) 'alfareed.vbs'), (Join-Path $app 'run.ps1'))
  foreach ($t in $tries) {
    if (-not (Test-Path -LiteralPath $t)) { continue }
    Say ('Launcher: ' + $t)
    if ($t -like '*.vbs') {
      try { Start-Process -FilePath 'wscript.exe' -ArgumentList ('"' + $t + '"'); return $true } catch { }
    } else {
      try { Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-STA','-ExecutionPolicy','Bypass','-File',('"' + $t + '"')); return $true } catch { }
    }
  }
  try {
    $shell = New-Object -ComObject WScript.Shell
    foreach ($p in @((Join-Path $env:USERPROFILE 'Desktop'), (Join-Path $env:PUBLIC 'Desktop'), (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'))) {
      if (-not (Test-Path -LiteralPath $p)) { continue }
      foreach ($lnk in (Get-ChildItem -Path $p -Recurse -Filter *.lnk -ErrorAction SilentlyContinue)) {
        try {
          $tg = [string]$shell.CreateShortcut($lnk.FullName).TargetPath
          if ($tg -match 'gui\.ps1|run\.ps1|alfareed') { Say ('Shortcut: ' + $lnk.FullName); Start-Process -FilePath $lnk.FullName; return $true }
        } catch { }
      }
    }
  } catch { }
  return $false
}

function DoFix {
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  Say '=== registry'
  ScanRegistry
  Say '=== shortcuts'
  ScanShortcuts
  Say '=== folders'
  ScanFolders
  if ($cands.Count -eq 0) {
    Say 'NOT FOUND: no AlFareed folder was found. Reinstall AlFareed from the setup file you downloaded before.'
    return
  }
  foreach ($c in $cands) { Say ('Candidate: ' + $c) }
  $target = $null
  foreach ($c in $cands) { if (Test-Path -LiteralPath (Join-Path $c 'gui.ps1')) { $target = $c; break } }
  if (-not $target) { $target = $cands[0] }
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
    Say 'This folder needs administrator rights. Windows will ask now - choose Yes.'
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
    } catch { Say 'FAIL: administrator step was refused. Nothing was changed.'; return }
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
$text = ($log -join "`r`n")
$copied = $false
try { Set-Clipboard -Value $text; $copied = $true } catch {
  try {
    $cf = Join-Path $env:TEMP 'alfareed-report.txt'
    Set-Content -LiteralPath $cf -Value $text -Encoding UTF8
    Start-Process -FilePath 'cmd.exe' -ArgumentList ('/c type "' + $cf + '" | clip') -WindowStyle Hidden -Wait
    $copied = $true
  } catch { $copied = $false }
}
Write-Host '---'
if ($copied) { Write-Host 'The report is on the clipboard. Paste it in the chat.' }
else { Write-Host 'Could not copy to the clipboard. Read the lines above.' }
Read-Host 'Press Enter to close'
