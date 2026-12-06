# Starts the CRT oscilloscope toy (native CRT law stages, live).
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$tmp = Join-Path (Split-Path -Parent $here) 'tmp'
New-Item -ItemType Directory -Force $tmp | Out-Null
$env:TEMP = $tmp; $env:TMP = $tmp; $env:CFFI_TMPDIR = $tmp
$env:NODUS_TENSOR_CORE = 'C:\dev\Powershell\nodus\build\Release\nodus_tensor_core.dll'
$env:PYTHONPATH = 'C:\dev\Powershell\turing'
Set-Location (Split-Path -Parent $here)
& 'C:\Users\alber\AppData\Local\Programs\Python\Python311\python.exe' (Join-Path $here 'crt_scope_launcher.py')
