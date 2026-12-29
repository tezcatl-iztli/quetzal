# Quetzal — quetzal.ps1: arranca la interfaz (http://127.0.0.1:7373/) y el motor de Qwen4.
# La primera vez prepara lo que falte, él solo: compila (compilar.ps1, que descarga g++ si no hay) y descarga los pesos de la liga
# del catálogo. Si se corta, vuelve a lanzarlo y sigue donde se quedó. Con -SinDescargar no descarga nada: sólo dice qué falta.
# Los pesos se buscan en -Pesos; si no se da, en modelos\qwen4 y después en ..\Hugginface.
# Sólo escucha en 127.0.0.1. Lo del usuario (pláticas, memoria, conectores aprobados) queda en quetzal_datos\.
# Piezas encendidas (para quitar una, borra su opción de $piezas):
#   --rag lineas --salida resumida --efectos si --confinar si --transacciones si --monitor si --fuera si --aislar si --herramientas 2
#   --libertad si --subtareas si --aparcar si --reloj si --reloj-respuesta si --dudas si --creativa 0.7 --conectores si --veto si
#   --repetidas otra --parches no --sello si
# --sello si: lo del usuario se cifra con una llave atada a este equipo; si la carpeta se copia a otro equipo,
#   lo de allá se aparta a quetzal_datos\de_otro_equipo_<fecha> (sin borrar) y empieza como nueva.
# El catálogo trae "--ram auto": la interfaz mide la RAM, la CPU y la tarjeta de video y elige RAM, contexto e hilos.
# Con -Dinamico: --calidad auto (si la RAM alcanza, los pesos con más calidad; mismos archivos, otro índice) y --ram-elastica si
#   (el motor toma la RAM que sobra y la devuelve cuando otro programa la necesita). Sin él, todo queda como siempre.
param([string]$Pesos = '', [int]$Puerto = 7373, [int]$PuertoMotor = 7374, [switch]$SinDescargar, [switch]$Dinamico)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Test-Url([string]$u) { try { Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 3 | Out-Null; return $true } catch { return $false } }
$motor = Join-Path $PSScriptRoot 'build\qwen4.exe'
$web = Join-Path $PSScriptRoot 'build\quetzal_web.exe'
if (-not ((Test-Path $motor) -and (Test-Path $web))) {
    Write-Host 'Quetzal no está compilado: se compila ahora (unos 5 minutos)...'
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $PSScriptRoot 'compilar.ps1')); if ($SinDescargar) { $a += '-SinDescargar' }
    & powershell @a
    if ($LASTEXITCODE -ne 0) { Write-Host 'No se pudo compilar (el motivo está arriba).'; exit 1 }
}

# el catálogo apunta a modelos\qwen4; si los pesos están en otra carpeta se escribe una copia en quetzal_datos con esa carpeta
$catalogo = 'modelos\catalogo_escalon.json'
$texto = [IO.File]::ReadAllText((Join-Path $PSScriptRoot $catalogo), [Text.Encoding]::UTF8)
$indice = Split-Path -Leaf ((ConvertFrom-Json $texto -ErrorAction Stop).modelos[0].indice)
if (-not $Pesos) {
    foreach ($p in 'modelos\qwen4', '..\Hugginface') { if (Test-Path (Join-Path $PSScriptRoot "$p\$indice")) { $Pesos = $p; break } }
    if (-not $Pesos) { $Pesos = 'modelos\qwen4' }  # la interfaz dirá qué archivos faltan
}
$Pesos = [IO.Path]::GetFullPath([IO.Path]::Combine($PSScriptRoot, $Pesos)).TrimEnd('\')  # vale una ruta completa o una relativa a esta carpeta
if ($Pesos -ne [IO.Path]::GetFullPath((Join-Path $PSScriptRoot 'modelos\qwen4'))) {
    New-Item -ItemType Directory -Force quetzal_datos | Out-Null
    $texto = $texto.Replace('"modelos\\qwen4', '"' + $Pesos.Replace('\', '\\'))
    ConvertFrom-Json $texto -ErrorAction Stop | Out-Null
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot 'quetzal_datos\catalogo_local.json'), $texto, (New-Object Text.UTF8Encoding $false))
    $catalogo = 'quetzal_datos\catalogo_local.json'
}
Write-Host "Pesos de Qwen4: $Pesos"

$url = "http://127.0.0.1:$Puerto/"
$piezas = "--sello si --dudas si --creativa 0.7 --rag lineas --salida resumida --efectos si --confinar si --transacciones si --monitor si --reloj si --fuera si --aislar si --herramientas 2 --libertad si --subtareas si --aparcar si --parches no --reloj-respuesta si --conectores si --veto si --repetidas otra --catalogo $catalogo --web web\quetzal_escalon.html --guia web\quetzal_guia.md"
if ($Dinamico) { $piezas += ' --calidad auto --ram-elastica si' }
if (-not (Test-Url ($url + 'api/estado'))) {
    $agente = Join-Path $PSScriptRoot 'build\agente.exe'
    if (Test-Path $agente) {
        Write-Host 'Agente de equipo:'
        & $agente --indice (Join-Path $Pesos $indice) | ForEach-Object { Write-Host "  $_" }
        if ($LASTEXITCODE -eq 2) { Write-Host '  (se arranca igual: Windows saca a disco lo que esté en reposo)' }
    }
    Start-Process -FilePath $web -WorkingDirectory $PSScriptRoot -WindowStyle Minimized -ArgumentList "--puerto $Puerto --motor $PuertoMotor --motor-exe `"$motor`" $piezas"
}
# los pesos que falten: los descarga la interfaz (con reanudación y CRC32C) de la liga del catálogo; aquí se le pide y se enseña el avance
function Get-Modelos { ConvertFrom-Json ([Text.Encoding]::UTF8.GetString((Invoke-WebRequest ($url + 'api/modelos') -UseBasicParsing -TimeoutSec 10).RawContentStream.ToArray())) }
function Send-Modelo([string]$que, [string]$id) { Invoke-WebRequest ($url + "api/modelos/$que") -Method Post -Body (ConvertTo-Json @{ id = $id }) -ContentType 'application/json' -UseBasicParsing -TimeoutSec 1000 | Out-Null }
for ($i = 0; $i -lt 60 -and -not (Test-Url ($url + 'api/estado')); $i++) { Start-Sleep -Milliseconds 500 }
$M = (Get-Modelos).modelos[0]
if ($M.faltan -gt 0) {
    if ($SinDescargar) { Write-Host ("Faltan {0} archivos de los pesos ({1:N1} GB) en {2}. Están en {3}" -f $M.archivos_faltan, ($M.faltan / 1e9), $Pesos, $M.liga); exit 1 }
    $parte = 0; if (Test-Path $Pesos) { $parte = [long](Get-ChildItem -LiteralPath $Pesos -Filter '*.parte' -File | Measure-Object Length -Sum).Sum }
    $libre = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Pesos))).AvailableFreeSpace
    if ($libre -lt $M.faltan - $parte + 1GB) { Write-Host ("Los pesos necesitan {0:N1} GB libres en {1} y hay {2:N1}. Usa -Pesos para ponerlos en otro disco." -f (($M.faltan - $parte + 1GB) / 1e9), $Pesos, ($libre / 1e9)); exit 1 }
    Write-Host ("Se descargan los pesos que faltan: {0:N1} GB en {1}" -f ($M.faltan / 1e9), $Pesos)
    Write-Host '  Puedes cerrar esta ventana: la descarga sigue mientras la interfaz esté abierta.'
    $fallos = 0; $ultimo = Get-Date
    while ($true) {
        $x = Get-Modelos; $d = $x.descarga
        if (-not $d.activa) {
            if ($x.modelos[0].faltan -eq 0) { break }
            if ($d.estado -eq 'cancelado') { Write-Host "`nDescarga cancelada. Vuelve a lanzar quetzal.ps1 para seguir."; exit 1 }
            if ($d.estado -eq 'error') {
                if (((Get-Date) - $ultimo).TotalMinutes -gt 5) { $fallos = 0 }  # llevaba un rato bajando bien
                $ultimo = Get-Date
                if (++$fallos -gt 10) { Write-Host "`nLa descarga falló: $($d.error)`nVuelve a lanzar quetzal.ps1 para seguir donde se quedó."; exit 1 }
                Write-Host "`n  $($d.error). Se reintenta..."; Start-Sleep -Seconds ([Math]::Min(60, 5 * $fallos))
            }
            Send-Modelo 'descargar' $M.id
        } elseif ($d.total -gt 0) { Write-Host -NoNewline ("`r  {0,5:N1} %  {1:N1} de {2:N1} GB  {3} {4}          " -f (100.0 * $d.hecho / $d.total), ($d.hecho / 1e9), ($d.total / 1e9), $d.estado, $d.archivo) }
        Start-Sleep -Seconds 1
    }
    Write-Host "`nPesos completos y comprobados (CRC32C). Arrancando el motor..."
    Send-Modelo 'elegir' $M.id
}
Write-Host 'Cargando el motor de Quetzal (unos 2 minutos en un SSD; desde un disco USB puede pasar de 20)...'
$listo = $false; $fin = (Get-Date).AddMinutes(10)
while (-not $listo -and (Get-Date) -lt $fin) { $listo = Test-Url "http://127.0.0.1:$PuertoMotor/api/estado"; if (-not $listo) { Start-Sleep -Seconds 1 } }
if (-not $listo) { Write-Host 'El motor todavía no contesta. Puede seguir cargando: mira su ventana (qwen4.exe) para ver por dónde va o si dio un error.' }
Start-Process $url
Write-Host "Quetzal: $url"
