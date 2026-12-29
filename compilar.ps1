# Quetzal — compilar.ps1
# Compila el motor de Qwen4, la interfaz de Quetzal, el agente de equipo y los tres conectores en build\.
# Necesita MSYS2 (https://www.msys2.org) con g++ en ucrt64 y en mingw64:
#   pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-x86_64-gcc
# El motor se compila con ucrt64: con mingw64 cambian exp/log y la huella del modelo deja de ser la del catálogo.
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File compilar.ps1 [-Msys C:\msys64]
param([string]$Msys = 'C:\msys64')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$ucrt = Join-Path $Msys 'ucrt64\bin'; $mingw = Join-Path $Msys 'mingw64\bin'
if (-not (Test-Path (Join-Path $ucrt 'g++.exe'))) { throw "falta g++ de ucrt64 en $ucrt" }
if (-not (Test-Path (Join-Path $mingw 'g++.exe'))) { Write-Output "(sin g++ de mingw64: la interfaz y los conectores se compilan con ucrt64)"; $mingw = $ucrt }
New-Item -ItemType Directory -Force build, build\conectores | Out-Null
$base = $env:PATH
function Compilar-Con([string]$bin, [string]$que, [string[]]$args_) {
    $env:PATH = "$bin;$base"
    Write-Output "compilando $que ..."
    & g++ @args_
    if ($LASTEXITCODE -ne 0) { throw "g++ falló: $que" }
}
Compilar-Con $ucrt 'el motor (build\qwen4.exe)' @('-std=c++20', '-O3', '-mavx2', '-mfma', '-msse4.2', '-Wall', '-Wextra', '-static', 'mediciones/qwen4.cpp', '-o', 'build/qwen4.exe', '-lws2_32', '-ld3d11', '-ldxgi', '-ld3dcompiler_47')
Compilar-Con $mingw 'la interfaz (build\quetzal_web.exe)' @('-std=c++20', '-O2', '-msse4.2', '-Wall', '-Wextra', '-static', 'interfaz/quetzal_web.cpp', '-o', 'build/quetzal_web.exe', '-lws2_32', '-lwinhttp', '-ladvapi32', '-luserenv', '-liphlpapi', '-lcrypt32', '-lbcrypt')
Compilar-Con $mingw 'el agente de equipo (build\agente.exe)' @('-std=c++20', '-O2', '-static', 'herramientas/agente/agente.cpp', '-o', 'build/agente.exe')
Compilar-Con $mingw 'el conector calculadora' @('-std=c++20', '-O2', '-static', 'herramientas/conectores/calculadora.cpp', '-o', 'build/conectores/calculadora.exe')
Compilar-Con $mingw 'el conector web' @('-std=c++20', '-O2', '-static', 'herramientas/conectores/web.cpp', '-o', 'build/conectores/web.exe', '-lwinhttp')
$env:PATH = "$mingw;$base"
Write-Output 'compilando el conector nexlang ...'
& powershell -NoProfile -ExecutionPolicy Bypass -File herramientas\conectores\construir_nexlang.ps1 -Salida build\conectores\nexlang.exe
if ($LASTEXITCODE -ne 0) { throw 'g++ falló: nexlang' }
$env:PATH = $base

# Los conectores se dejan en quetzal_datos\conectores\<nombre>; Quetzal no los usa hasta que el usuario los aprueba en el panel «Conectores».
# Si ya hay uno instalado no se toca (el panel avisa de las versiones nuevas).
foreach ($c in 'calculadora', 'nexlang', 'web') {
    $d = "quetzal_datos\conectores\$c"
    if (Test-Path $d) { Write-Output "conector $c ya instalado: no se toca"; continue }
    New-Item -ItemType Directory -Force $d | Out-Null
    Copy-Item "conectores\$c\conector.json", "conectores\$c\pruebas.jsonl", "build\conectores\$c.exe" $d
    Write-Output "conector $c instalado en $d (sin aprobar)"
}
Write-Output 'listo: build\qwen4.exe, build\quetzal_web.exe, build\agente.exe. Arranca con quetzal.ps1'
