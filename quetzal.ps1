# Quetzal — quetzal.ps1: arranca la interfaz (http://127.0.0.1:7373/) y el motor de Qwen4.
# Antes: compilar.ps1 (build\qwen4.exe y build\quetzal_web.exe) y los pesos de Qwen4 en una carpeta.
# Los pesos se buscan en -Pesos; si no se da, en modelos\qwen4 y después en ..\Hugginface.
# Sólo escucha en 127.0.0.1. Lo del usuario (pláticas, memoria, conectores aprobados) queda en quetzal_datos\.
# Piezas encendidas (para quitar una, borra su opción de $piezas):
#   --rag lineas --salida resumida --efectos si --confinar si --transacciones si --monitor si --fuera si --aislar si --herramientas 2
#   --libertad si --subtareas si --aparcar si --reloj si --reloj-respuesta si --dudas si --creativa 0.7 --conectores si --veto si
#   --repetidas otra --parches no --sello si
# --sello si: lo del usuario se cifra con una llave atada a este equipo; si la carpeta se copia a otro equipo,
#   lo de allá se aparta a quetzal_datos\de_otro_equipo_<fecha> (sin borrar) y empieza como nueva.
# El catálogo trae "--ram auto": la interfaz mide la RAM, la CPU y la tarjeta de video y elige RAM, contexto e hilos.
param([string]$Pesos = '', [int]$Puerto = 7373, [int]$PuertoMotor = 7374)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Test-Url([string]$u) { try { Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 3 | Out-Null; return $true } catch { return $false } }
$motor = Join-Path $PSScriptRoot 'build\qwen4.exe'
$web = Join-Path $PSScriptRoot 'build\quetzal_web.exe'
foreach ($e in $motor, $web) { if (-not (Test-Path $e)) { Write-Host "Falta $e (compila con compilar.ps1)"; exit 1 } }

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
if (-not (Test-Url ($url + 'api/estado'))) {
    $agente = Join-Path $PSScriptRoot 'build\agente.exe'
    if (Test-Path $agente) {
        Write-Host 'Agente de equipo:'
        & $agente --indice (Join-Path $Pesos $indice) | ForEach-Object { Write-Host "  $_" }
        if ($LASTEXITCODE -eq 2) { Write-Host '  (se arranca igual: Windows saca a disco lo que esté en reposo)' }
    }
    Start-Process -FilePath $web -WorkingDirectory $PSScriptRoot -WindowStyle Minimized -ArgumentList "--puerto $Puerto --motor $PuertoMotor --motor-exe `"$motor`" $piezas"
    Write-Host 'Cargando el motor de Quetzal (unos 2 minutos en un SSD; desde un disco USB puede pasar de 20)...'
}
$listo = $false; $fin = (Get-Date).AddMinutes(10)
while (-not $listo -and (Get-Date) -lt $fin) { $listo = Test-Url "http://127.0.0.1:$PuertoMotor/api/estado"; if (-not $listo) { Start-Sleep -Seconds 1 } }
if (-not $listo) { Write-Host 'El motor todavía no contesta. Puede seguir cargando: mira su ventana (qwen4.exe) para ver por dónde va o si dio un error.' }
Start-Process $url
Write-Host "Quetzal: $url"
