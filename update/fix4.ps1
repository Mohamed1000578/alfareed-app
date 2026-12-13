# AlFareed repair 3: install 1.9.44 into the folder the program actually runs from.
# ASCII only. Windows PowerShell 5.1 compatible. All output goes to the clipboard.
$ErrorActionPreference = 'Stop'
$url = 'https://github.com/Mohamed1000578/alfareed-app/releases/download/v1.9.45-code/alfareed-1.9.45.ps1'
$sz  = 934948
$sha = '9e5f66e751c8541cfd40e1c9ae95032480f479e23e17dd960e771f40a26a817c'
$log = New-Object System.Collections.ArrayList
function Say([string]$m) { Write-Host $m; [void]$log.Add([string]$m) }

# The install folder name in Arabic, built from code points so this file stays ASCII.
$nm = [string]([char]0x0627 + [char]0x0644 + [char]0x0641 + [char]0x0631 + [char]0x064A + [char]0x062F)
$roots = @('C:\Program Files', 'C:\Program Files (x86)')

function FileInfo2([string]$p) {
  if (-not (Test-Path -LiteralPath $p)) { return 'missing' }
  try {
    $i = Get-Item -LiteralPath $p
    $h = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLower()
    return ('size=' + $i.Length + ' sha=' + $h.Substring(0, 16) + ' modified=' + $i.LastWriteTime.ToString('yyyy-MM-dd HH:mm'))
  } catch { return 'unreadable' }
}

function CanWrite([string]$dir) {
  try {
    $t = Join-Path $dir ('w-' + [guid]::NewGuid().ToString('N') + '.tmp')
    [IO.File]::WriteAllText($t, 'x')
    Remove-Item -LiteralPath $t -Force -ErrorAction SilentlyContinue
    return $true
  } catch { return $false }
}

function LaunchApp([string]$dir) {
  foreach ($c in @((Join-Path $dir 'run.ps1'), (Join-Path $dir 'alfareed.vbs'))) {
    if (-not (Test-Path -LiteralPath $c)) { continue }
    Say ('Launcher: ' + $c)
    if ($c -like '*.vbs') {
      try { Start-Process -FilePath 'wscript.exe' -ArgumentList ('"' + $c + '"'); return $true } catch { }
    } else {
      try { Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-STA','-ExecutionPolicy','Bypass','-File',('"' + $c + '"')); return $true } catch { }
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
  $cands = New-Object System.Collections.ArrayList
  foreach ($r in $roots) {
    $p = Join-Path (Join-Path $r $nm) 'gui.ps1'
    Say ('Check: ' + $p + '  ' + (FileInfo2 $p))
    if (Test-Path -LiteralPath $p) { if (-not $cands.Contains($p)) { [void]$cands.Add($p) } }
  }
  # top level of Program Files: a folder that has gui.ps1 straight inside it
  foreach ($r in $roots) {
    if (-not (Test-Path -LiteralPath $r)) { continue }
    foreach ($d in (Get-ChildItem -Path $r -Directory -ErrorAction SilentlyContinue)) {
      $p = Join-Path $d.FullName 'gui.ps1'
      if (Test-Path -LiteralPath $p) {
        Say ('Found: ' + $p + '  ' + (FileInfo2 $p))
        if (-not $cands.Contains($p)) { [void]$cands.Add($p) }
      }
    }
  }
  # last resort: the user profile copy
  if ($env:LOCALAPPDATA) {
    $p = Join-Path (Join-Path (Join-Path $env:LOCALAPPDATA $nm) 'app') 'gui.ps1'
    Say ('Check: ' + $p + '  ' + (FileInfo2 $p))
    if ((Test-Path -LiteralPath $p) -and (-not $cands.Contains($p))) { [void]$cands.Add($p) }
  }
  if ($cands.Count -eq 0) {
    Say 'NOT FOUND: no gui.ps1 in Program Files, Program Files (x86) or the user profile. Reinstall AlFareed from the setup file you downloaded before.'
    return
  }
  $target = $cands[0]
  Say ('Target file: ' + $target)
  $dir = Split-Path -Parent $target
  $tmp = Join-Path $env:TEMP 'alfareed-new.ps1'
  if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }
  Say 'Downloading 1.9.45 ...'
  Invoke-WebRequest -Uri $url -OutFile $tmp -UseBasicParsing
  $len = (Get-Item -LiteralPath $tmp).Length
  $h = (Get-FileHash -LiteralPath $tmp -Algorithm SHA256).Hash.ToLower()
  if (($len -ne $sz) -or ($h -ne $sha)) { Say ('FAIL: download check size=' + $len + ' sha=' + $h); Say 'Nothing was replaced.'; return }
  Say 'Download verified.'
  $bak = Join-Path $dir 'gui.ps1.prev'
  Say ('OLD FILE BEFORE REPLACE: ' + (FileInfo2 $target))
  if (CanWrite $dir) {
    try { Copy-Item -LiteralPath $target -Destination $bak -Force } catch { }
    Copy-Item -LiteralPath $tmp -Destination $target -Force
  } else {
    Say 'Administrator rights are needed for this folder. Windows will ask now - choose Yes.'
    $helper = Join-Path $env:TEMP 'alfareed-copy.ps1'
    $code = @'
param([string]$target, [string]$src)
$out = Join-Path $env:TEMP 'alfareed-copy-result.txt'
try {
  $bak = Join-Path (Split-Path -Parent $target) 'gui.ps1.prev'
  if (Test-Path -LiteralPath $target) { Copy-Item -LiteralPath $target -Destination $bak -Force }
  Copy-Item -LiteralPath $src -Destination $target -Force
  Set-Content -LiteralPath $out -Value ('OK ' + (Get-Item -LiteralPath $target).Length) -Encoding ASCII
} catch { Set-Content -LiteralPath $out -Value ('ERR ' + $_.Exception.Message) -Encoding ASCII }
'@
    Set-Content -LiteralPath $helper -Value $code -Encoding ASCII
    $res = Join-Path $env:TEMP 'alfareed-copy-result.txt'
    if (Test-Path -LiteralPath $res) { Remove-Item -LiteralPath $res -Force -ErrorAction SilentlyContinue }
    try {
      Start-Process -FilePath 'powershell.exe' -Verb RunAs -Wait -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File',('"' + $helper + '"'),('-"' + $target + '"'),('-"' + $tmp + '"'))
    } catch { Say 'FAIL: the administrator step was refused. Nothing was changed.'; return }
    $r = ''
    try { $r = ([string](Get-Content -LiteralPath $res -Raw)).Trim() } catch { $r = '' }
    if (-not $r.StartsWith('OK')) { Say ('FAIL: admin copy did not finish. ' + $r); return }
  }
  $after = FileInfo2 $target
  Say ('Now: ' + $after)
  if ($after -notmatch ('size=' + $sz + ' ')) { Say 'FAIL: installed file does not have the expected size.'; return }
  Say ('INSTALLED: ' + $target)
  if (LaunchApp $dir) { Say 'OK: 1.9.45 installed and the program was started.' }
  else { Say 'OK: 1.9.45 installed. Open the program from its desktop shortcut.' }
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
