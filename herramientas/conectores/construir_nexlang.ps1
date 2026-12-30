# Nex Gen (Claude) — herramientas/conectores/construir_nexlang.ps1  (docs/104)
# Compila el conector NEXLANG. Antes mete el texto del motor (nexlang_rt.hpp) en nexlang_rt_texto.inc, para que
# «traducir» con completo=true dé un solo archivo con el motor dentro, idéntico al que usa el intérprete.
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File herramientas\conectores\construir_nexlang.ps1 [-Salida build\conectores\nexlang.exe]
param([string]$Salida = "build\conectores\nexlang.exe")
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $raiz
$motor = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "nexlang_rt.hpp"), [Text.Encoding]::UTF8)
$motor = [Text.RegularExpressions.Regex]::Replace($motor, '(?m)^#pragma once\r?\n', '')
if ($motor.Contains(')NXRT"')) { throw "el motor contiene el cierre del literal" }
$inc = 'R"NXRT(' + $motor + ')NXRT"' + "`n"
[IO.File]::WriteAllText((Join-Path $PSScriptRoot "nexlang_rt_texto.inc"), $inc, (New-Object Text.UTF8Encoding $false))
$env:PATH = "C:\msys64\mingw64\bin;$env:PATH"
New-Item -ItemType Directory -Force (Split-Path -Parent $Salida) | Out-Null
$mas = @(); if ($env:NG_GXX) { $mas = @($env:NG_GXX) }  # la opción que pone compilar.ps1 si la ruta tiene espacios
& g++ @mas '-std=c++20' -O2 -Wall -Wextra -static '-Wl,--stack,268435456' herramientas/conectores/nexlang.cpp -o $Salida
if ($LASTEXITCODE -ne 0) { throw "g++ falló" }
Write-Output "compilado: $Salida"
