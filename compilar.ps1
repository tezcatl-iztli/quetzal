# Quetzal — compilar.ps1
# Compila el motor de Qwen4, la interfaz de Quetzal, el agente de equipo y los tres conectores en build\.
# El compilador (g++ con UCRT) se busca en -Msys, en compilador\ y en C:\msys64. Si no está, se descarga de la liga oficial que da
# ligas.json, se comprueba su SHA-256 y se deja en compilador\ (no instala nada en Windows: para quitarlo, borra esa carpeta).
# El motor necesita UCRT: con mingw64 (msvcrt) cambian exp/log y la huella del modelo deja de ser la del catálogo.
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File compilar.ps1 [-Msys C:\msys64] [-SinDescargar]
param([string]$Msys = '', [switch]$SinDescargar)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function Get-Compilador {
    $propio = Join-Path $PSScriptRoot 'compilador\mingw64\bin'
    if ($Msys) {
        $b = Join-Path $Msys 'ucrt64\bin'
        if (-not (Test-Path (Join-Path $b 'g++.exe'))) { throw "falta g++ de ucrt64 en $b" }
        return $b
    }
    foreach ($b in $propio, 'C:\msys64\ucrt64\bin') { if (Test-Path (Join-Path $b 'g++.exe')) { return $b } }
    $L = (ConvertFrom-Json ([IO.File]::ReadAllText((Join-Path $PSScriptRoot 'ligas.json'), [Text.Encoding]::UTF8))).compilador_windows
    if ($SinDescargar) { throw "falta g++. Descárgalo de $($L.pagina) y descomprímelo en compilador\, o quita -SinDescargar" }
    $libre = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($PSScriptRoot))).AvailableFreeSpace
    if ($libre -lt 2GB) { throw ("el compilador necesita 2 GB libres y hay {0:N1}" -f ($libre / 1GB)) }
    $zip = Join-Path $PSScriptRoot 'compilador.zip.parte'; $tmp = Join-Path $PSScriptRoot 'compilador.parte'
    Write-Host "No hay g++: se descarga $($L.nombre) (unos 264 MB)"
    Write-Host "  de $($L.liga)"
    # curl y tar vienen con Windows 10 y 11; curl sigue donde se quedó si se cortó antes
    & "$env:SystemRoot\System32\curl.exe" --fail --location --retry 5 --continue-at - --progress-bar --output $zip $L.liga | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "no se pudo descargar el compilador (curl $LASTEXITCODE). Vuelve a lanzar esto para seguir donde se quedó" }
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $L.sha256) {
        Move-Item -LiteralPath $zip "$zip.malo" -Force
        throw 'el compilador descargado no coincide con su SHA-256: no se usa (quedó como compilador.zip.parte.malo)'
    }
    Write-Host 'SHA-256 comprobado. Descomprimiendo (cerca de 1 GB)...'
    if (Test-Path $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }  # restos de un intento anterior de este mismo guion
    New-Item -ItemType Directory -Force $tmp | Out-Null
    & "$env:SystemRoot\System32\tar.exe" -xf $zip -C $tmp | Out-Host
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $tmp 'mingw64\bin\g++.exe'))) { throw 'no se pudo descomprimir el compilador' }
    Move-Item -LiteralPath $tmp (Join-Path $PSScriptRoot 'compilador')
    Remove-Item -LiteralPath $zip
    return $propio
}
$ucrt = Get-Compilador
# El enlazador de g++ falla si la ruta del compilador tiene espacios («C:\Users\Juan Pérez\...»). En ese caso se compila a través de
# una letra de unidad libre que apunta a esta carpeta (subst: no pide permisos y se quita al terminar) y con -no-canonical-prefixes,
# para que g++ no busque la ruta de verdad que hay detrás de la letra.
$letra = ''; $mas = @(); $env:NG_GXX = ''; $temporales = $env:TMP, $env:TEMP
if ($PSScriptRoot -match '[^\x21-\x7E]') {
    $usadas = [IO.DriveInfo]::GetDrives() | ForEach-Object { $_.Name.Substring(0, 2) }
    foreach ($x in 'Q:', 'Y:', 'X:', 'W:', 'V:', 'U:', 'T:', 'S:', 'P:', 'O:', 'N:', 'M:') {
        if ($usadas -contains $x) { continue }
        & "$env:SystemRoot\System32\subst.exe" $x $PSScriptRoot
        if ($LASTEXITCODE -eq 0) { $letra = $x; break }
    }
    if (-not $letra) { throw 'la ruta de esta carpeta tiene espacios o acentos y no hay una letra de unidad libre: muévela, por ejemplo, a C:\Quetzal' }
    if ($ucrt.StartsWith("$PSScriptRoot\")) { $ucrt = $letra + $ucrt.Substring($PSScriptRoot.Length) }
    New-Item -ItemType Directory -Force build\tmp | Out-Null
    $env:TMP = $env:TEMP = "$letra\build\tmp"; $mas = @('-no-canonical-prefixes'); $env:NG_GXX = $mas[0]  # NG_GXX: para construir_nexlang.ps1
}
try {
if ($letra) { [void](Get-PSDrive -PSProvider FileSystem); Set-Location "$letra\" }
$mingw = $ucrt
if ($ucrt -like '*\ucrt64\bin') {  # MSYS2: la interfaz y los conectores, con mingw64 si está
    $m = Join-Path (Split-Path -Parent (Split-Path -Parent $ucrt)) 'mingw64\bin'
    if (Test-Path (Join-Path $m 'g++.exe')) { $mingw = $m }
}
Write-Output "compilador: $ucrt"
New-Item -ItemType Directory -Force build, build\conectores | Out-Null
if (Test-Path build\version.txt) { Remove-Item build\version.txt }  # se vuelve a poner cuando todo haya compilado
$base = $env:PATH
function Compilar-Con([string]$bin, [string]$que, [string[]]$args_) {
    $env:PATH = "$bin;$base"
    Write-Output "compilando $que ..."
    & g++ @mas @args_
    if ($LASTEXITCODE -ne 0) { throw "g++ falló: $que" }
}
$env:PATH = "$ucrt;$base"
& windres -I herramientas/windows herramientas/windows/utf8.rc -O coff -o build/utf8.o  # docs/128: rutas con cualquier letra
if ($LASTEXITCODE -ne 0) { throw 'windres falló: utf8.rc' }
Compilar-Con $ucrt 'el motor (build\qwen4.exe)' @('-std=c++20', '-O3', '-mavx2', '-mfma', '-msse4.2', '-Wall', '-Wextra', '-static', 'mediciones/qwen4.cpp', 'build/utf8.o', '-o', 'build/qwen4.exe', '-lws2_32', '-ld3d11', '-ldxgi', '-ld3dcompiler_47')
Compilar-Con $mingw 'la interfaz (build\quetzal_web.exe)' @('-std=c++20', '-O2', '-msse4.2', '-Wall', '-Wextra', '-static', 'interfaz/quetzal_web.cpp', 'build/utf8.o', '-o', 'build/quetzal_web.exe', '-lws2_32', '-lwinhttp', '-ladvapi32', '-luserenv', '-liphlpapi', '-lcrypt32', '-lbcrypt')
Compilar-Con $mingw 'el agente de equipo (build\agente.exe)' @('-std=c++20', '-O2', '-static', 'herramientas/agente/agente.cpp', 'build/utf8.o', '-o', 'build/agente.exe')
Compilar-Con $mingw 'el conector calculadora' @('-std=c++20', '-O2', '-static', 'herramientas/conectores/calculadora.cpp', '-o', 'build/conectores/calculadora.exe')
Compilar-Con $mingw 'el conector web' @('-std=c++20', '-O2', '-static', 'herramientas/conectores/web.cpp', '-o', 'build/conectores/web.exe', '-lwinhttp')
$env:PATH = "$mingw;$base"
Write-Output 'compilando el conector nexlang ...'
& powershell -NoProfile -ExecutionPolicy Bypass -File herramientas\conectores\construir_nexlang.ps1 -Salida build\conectores\nexlang.exe
if ($LASTEXITCODE -ne 0) { throw 'g++ falló: nexlang' }
} finally {
    $env:PATH = $base; $env:TMP, $env:TEMP = $temporales
    Set-Location $PSScriptRoot
    if ($letra) { & "$env:SystemRoot\System32\subst.exe" $letra /d }
}

# Los conectores se dejan en quetzal_datos\conectores\<nombre>; Quetzal no los usa hasta que el usuario los aprueba en el panel «Conectores».
# Si ya hay uno instalado no se toca (el panel avisa de las versiones nuevas).
foreach ($c in 'calculadora', 'nexlang', 'web') {
    $d = "quetzal_datos\conectores\$c"
    if (Test-Path $d) { Write-Output "conector $c ya instalado: no se toca"; continue }
    New-Item -ItemType Directory -Force $d | Out-Null
    Copy-Item "conectores\$c\conector.json", "conectores\$c\pruebas.jsonl", "build\conectores\$c.exe" $d
    Write-Output "conector $c instalado en $d (sin aprobar)"
}
[IO.File]::WriteAllText((Join-Path $PSScriptRoot 'build\version.txt'), (& (Join-Path $PSScriptRoot 'herramientas\version_codigo.ps1')))
Write-Output 'listo: build\qwen4.exe, build\quetzal_web.exe, build\agente.exe. Arranca con quetzal.ps1'
