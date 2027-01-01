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
# De serie se acopla al equipo: --calidad auto (si la RAM alcanza, los pesos con más calidad; mismos archivos, otro índice) y
#   --ram-elastica si (el motor toma la RAM que sobra y la devuelve cuando otro programa la necesita). -SinDinamico lo quita.
#   -Dinamico se sigue aceptando: ya no hace falta.
# -Instalar (lo usa INSTALAR.cmd): pone en el escritorio los accesos «Quetzal» y «Cerrar Quetzal», una sola vez.
# -Diagnostico (lo usa DIAGNOSTICO.cmd): escribe en el escritorio un texto con lo que hace falta para saber por qué falla.
# -Api: además, otros programas de este equipo pueden usar el modelo con el formato de OpenAI, en http://127.0.0.1:7373/v1.
# -Cerrar (lo usa CERRAR.cmd): cierra el motor y la interfaz de esta carpeta. No borra nada.
param([string]$Pesos = '', [int]$Puerto = 7373, [int]$PuertoMotor = 7374, [switch]$SinDescargar, [switch]$Dinamico, [switch]$SinDinamico, [switch]$Instalar, [switch]$Cerrar, [switch]$Diagnostico, [switch]$Api)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
function Test-Url([string]$u) { try { Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 3 | Out-Null; return $true } catch { return $false } }
$motor = Join-Path $PSScriptRoot 'build\qwen4.exe'
$web = Join-Path $PSScriptRoot 'build\quetzal_web.exe'
if ($Cerrar) {
    $mios = @(Get-Process quetzal_web, qwen4 -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $motor -or $_.Path -eq $web })  # sólo los de esta carpeta
    if (-not $mios) { Write-Host 'Quetzal no estaba abierto.'; exit 0 }
    foreach ($p in $mios) { [void]$p.CloseMainWindow() }  # como pulsar la X de su ventana
    foreach ($p in $mios) { if (-not $p.WaitForExit(15000)) { Stop-Process -Id $p.Id -Force -Confirm:$false } }
    Write-Host 'Quetzal está cerrado. Tus pláticas quedan guardadas.'; exit 0
}
# mientras este guion trabaja (compilar, descargar), Windows no se duerme solo
try { Add-Type -Namespace Quetzal -Name Energia -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint e);'; [void][Quetzal.Energia]::SetThreadExecutionState([uint32]2147483649) } catch {}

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
if ($Diagnostico) {
    # Un texto para mandar cuando algo falla. No lleva pláticas ni memoria, y la carpeta del usuario sale como %USERPROFILE%.
    $sal = New-Object Collections.Generic.List[string]
    function Add-Dato([string]$x) { $x = $x.Replace($env:USERPROFILE, '%USERPROFILE%').Replace($env:USERPROFILE.Replace('\', '\\'), '%USERPROFILE%'); $sal.Add($x); Write-Host $x }
    function Get-Texto([string]$u, [int]$s = 10) { [Text.Encoding]::UTF8.GetString((Invoke-WebRequest $u -UseBasicParsing -TimeoutSec $s).RawContentStream.ToArray()) }
    Add-Dato "DIAGNÓSTICO DE QUETZAL  $(Get-Date -Format 'yyyy-MM-dd HH:mm')"
    $o = Get-CimInstance Win32_OperatingSystem; $c = Get-CimInstance Win32_Processor | Select-Object -First 1
    Add-Dato "Windows: $($o.Caption) $($o.Version) $($o.OSArchitecture)"
    Add-Dato "procesador: $($c.Name.Trim()), $($c.NumberOfCores) núcleos, $($c.NumberOfLogicalProcessors) hilos"
    Add-Dato ("RAM: {0:N1} GB, libre {1:N1}; memoria virtual {2:N1} GB, libre {3:N1}" -f ($o.TotalVisibleMemorySize / 1MB), ($o.FreePhysicalMemory / 1MB), ($o.TotalVirtualMemorySize / 1MB), ($o.FreeVirtualMemory / 1MB))
    Get-CimInstance Win32_VideoController | ForEach-Object { Add-Dato "video: $($_.Name)" }
    try { Get-CimInstance -Namespace root/SecurityCenter2 -ClassName AntiVirusProduct -ErrorAction Stop | ForEach-Object { Add-Dato "antivirus: $($_.displayName)" } } catch {}
    Add-Dato ("carpeta: {0}; libres {1:N0} GB" -f $PSScriptRoot, ((New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Pesos))).AvailableFreeSpace / 1e9))
    $vb = if (Test-Path build\version.txt) { [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'build\version.txt')) } else { 'ninguna' }
    Add-Dato "versión compilada: $vb; código: $(& (Join-Path $PSScriptRoot 'herramientas\version_codigo.ps1'))"
    foreach ($x in $motor, $web) { Add-Dato "$(Split-Path -Leaf $x): $(if (Test-Path $x) { "$((Get-Item $x).Length) bytes" } else { 'NO ESTÁ' })" }
    if (Test-Path $web) { [Console]::OutputEncoding = [Text.Encoding]::UTF8; & $web --equipo $PSScriptRoot | ForEach-Object { Add-Dato "equipo: $_" } }
    $malos = 0
    foreach ($a in (ConvertFrom-Json $texto).modelos[0].archivos) { $r = Join-Path $Pesos $a.nombre; $n = if (Test-Path -LiteralPath $r) { (Get-Item -LiteralPath $r).Length } else { -1 }; if ($n -ne $a.bytes) { $malos++; Add-Dato "PESOS: $($a.nombre) $(if ($n -lt 0) { 'no está' } else { "mide $n y debe medir $($a.bytes)" })" } }
    if (-not $malos) { Add-Dato 'pesos: todos, con su tamaño' }
    $g = Join-Path $Pesos 'expertos_q4_lloyd.q4e'
    if (Test-Path -LiteralPath $g) {  # como lee el motor: trozos de 2 MB repartidos, sin la caché de Windows
        try {
            $f = New-Object IO.FileStream ($g, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read, 4096, [IO.FileOptions]0x20000000); $b = New-Object byte[] 2097152; $cr = [Diagnostics.Stopwatch]::StartNew(); $k = 0
            while ($k -lt 128 -and $cr.Elapsed.TotalSeconds -lt 15) { [void]$f.Seek(2097152L * ((7919L * $k) % [long][Math]::Floor($f.Length / 2097152)), 'Begin'); [void]$f.Read($b, 0, $b.Length); $k++ }
            $f.Close(); Add-Dato ("disco: {0:N0} MB/s en trozos de 2 MB (un SSD suele pasar de 400)" -f (2.097152 * $k / $cr.Elapsed.TotalSeconds))
        } catch { Add-Dato "disco: no se pudo medir ($($_.Exception.Message))" }
    }
    Get-Process quetzal_web, qwen4 -ErrorAction SilentlyContinue | ForEach-Object { Add-Dato "abierto: $($_.Path) ($([int]($_.WorkingSet64 / 1MB)) MB)" }
    $viva = Test-Url "http://127.0.0.1:$Puerto/api/estado"
    if (-not $viva) { Add-Dato 'la interfaz no está abierta: abre Quetzal, espera a que falle y repite DIAGNOSTICO sin cerrarlo' }
    else {
        try {
            $e = ConvertFrom-Json (Get-Texto "http://127.0.0.1:$Puerto/api/estado"); $cr = [Diagnostics.Stopwatch]::StartNew()
            if ($e.ocupado) { Write-Host 'Quetzal está ocupado (al abrirse se prepara durante un rato). Se espera hasta 5 minutos...' }
            while ($e.ocupado -and $cr.Elapsed.TotalSeconds -lt 300) { Start-Sleep -Seconds 2; $e = ConvertFrom-Json (Get-Texto "http://127.0.0.1:$Puerto/api/estado") }
            if ($cr.Elapsed.TotalSeconds -gt 3) { Add-Dato ("estuvo ocupado {0:N0} s" -f $cr.Elapsed.TotalSeconds) }
            Add-Dato "aviso: $($e.aviso_motor)"; Add-Dato "motor: $(if ($e.motor) { ConvertTo-Json $e.motor -Compress -Depth 6 } else { 'no contesta' }); ocupado: $($e.ocupado)" } catch { Add-Dato "estado: $($_.Exception.Message)" }
        try { Add-Dato "lo que dijo el motor al cargar:`r`n$(Get-Texto "http://127.0.0.1:$Puerto/api/motor/arranque")" } catch { Add-Dato 'arranque: esta interfaz es de una versión anterior' }
        if ($e.motor) {
            Write-Host 'Se le hace una pregunta corta (hasta 3 minutos)...'
            $cr = [Diagnostics.Stopwatch]::StartNew()
            try { $r = Invoke-WebRequest "http://127.0.0.1:$PuertoMotor/api/completar" -Method Post -Body ([Text.Encoding]::UTF8.GetBytes('{"mensajes":[{"rol":"user","texto":"Di hola."}],"max":8}')) -ContentType 'application/json' -UseBasicParsing -TimeoutSec 180; Add-Dato ("respuesta de prueba en {0:N0} s: {1}" -f $cr.Elapsed.TotalSeconds, [Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray())) } catch { Add-Dato ("sin respuesta tras {0:N0} s: {1}" -f $cr.Elapsed.TotalSeconds, $_.Exception.Message) }
        }
    }
    $esc = if ($env:QUETZAL_ESCRITORIO) { $env:QUETZAL_ESCRITORIO } else { [Environment]::GetFolderPath('Desktop') }
    $f = Join-Path $esc 'Quetzal_diagnostico.txt'
    [IO.File]::WriteAllLines($f, $sal, (New-Object Text.UTF8Encoding $true)); Write-Host "`nQuedó en el escritorio: Quetzal_diagnostico.txt. Míralo y mándalo tú; Quetzal no lo envía."
    exit 0
}
$otro = Get-Process quetzal_web -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path -ne $web } | Select-Object -First 1
if ($otro -and (Test-Url "http://127.0.0.1:$Puerto/api/estado")) { Write-Host "Hay otro Quetzal abierto, en $(Split-Path -Parent (Split-Path -Parent $otro.Path)).`nCiérralo (CERRAR.cmd de esa carpeta) y vuelve a abrir éste."; exit 1 }
# ¿lo compilado es de este código? Si se puso encima una versión nueva, los programas de antes no entienden las opciones de ahora
$compilado = (Test-Path $motor) -and (Test-Path $web)
if ($compilado -and (-not (Test-Path build\version.txt) -or [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'build\version.txt')) -ne (& (Join-Path $PSScriptRoot 'herramientas\version_codigo.ps1')))) {
    Write-Host 'Hay una versión nueva del programa: se prepara otra vez. El modelo descargado y tus pláticas se conservan.'
    & powershell -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath -Cerrar
    $compilado = $false
}
# antes de empezar: una carpeta que se sincroniza o sin sitio daría el problema horas después
$hacen = if ($compilado) { 0 } else { 2GB }  # el compilador y lo compilado
foreach ($a in (ConvertFrom-Json $texto).modelos[0].archivos) { $r = Join-Path $Pesos $a.nombre; if (Test-Path -LiteralPath $r) { continue }; $hacen += [long]$a.bytes; if (Test-Path -LiteralPath "$r.parte") { $hacen -= (Get-Item -LiteralPath "$r.parte").Length } }
if ($hacen -gt 0 -and -not $SinDescargar) {
    if ($env:OneDrive -and "$Pesos\".StartsWith("$($env:OneDrive)\", [StringComparison]::OrdinalIgnoreCase)) { Write-Host "Esta carpeta está dentro de OneDrive, que intentaría subir 44 GB a internet.`nMueve la carpeta de Quetzal a otro sitio (por ejemplo, C:\Quetzal) y vuelve a abrir INSTALAR."; exit 1 }
    $hay = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Pesos))).AvailableFreeSpace
    if ($hay -lt $hacen) { Write-Host ("Hacen falta {0:N0} GB libres en el disco {1} y hay {2:N0}.`nLibera espacio o mueve la carpeta de Quetzal a otro disco, y vuelve a abrir INSTALAR." -f ($hacen / 1e9), [IO.Path]::GetPathRoot($Pesos), ($hay / 1e9)); exit 1 }
}
if (-not $compilado) {
    Write-Host "`nPASO 1 de 3: preparar el programa (unos 5 minutos; si falta el compilador, algo más)"
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $PSScriptRoot 'compilar.ps1')); if ($SinDescargar) { $a += '-SinDescargar' }
    & powershell @a
    if ($LASTEXITCODE -ne 0) { Write-Host 'No se pudo compilar (el motivo está arriba).'; exit 1 }
}
Get-ChildItem build -Filter *.exe -Recurse | Unblock-File  # los programas del ZIP que acabas de aprobar al abrir INSTALAR
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$equipo = & $web --equipo $PSScriptRoot
if ($LASTEXITCODE -eq 1) { Write-Host "`nEste equipo no puede con Quetzal. No se descargan los pesos."; $equipo | ForEach-Object { Write-Host "  $_" }; exit 1 }
if ($Instalar -and -not (Test-Path 'quetzal_datos\accesos.txt')) {
    $esc = if ($env:QUETZAL_ESCRITORIO) { $env:QUETZAL_ESCRITORIO } else { [Environment]::GetFolderPath('Desktop') }
    try {
        $sh = New-Object -ComObject WScript.Shell
        foreach ($x in @('Quetzal', 'INSTALAR.cmd'), @('Cerrar Quetzal', 'CERRAR.cmd')) { $l = $sh.CreateShortcut((Join-Path $esc "$($x[0]).lnk")); $l.TargetPath = Join-Path $PSScriptRoot $x[1]; $l.WorkingDirectory = $PSScriptRoot; $l.Save() }
        New-Item -ItemType Directory -Force quetzal_datos | Out-Null
        [IO.File]::WriteAllText((Join-Path $PSScriptRoot 'quetzal_datos\accesos.txt'), $esc)
        Write-Host 'En el escritorio quedaron los accesos «Quetzal» y «Cerrar Quetzal».'
    } catch { Write-Host "No se pudieron poner los accesos en el escritorio ($($_.Exception.Message)). Puedes abrir Quetzal con INSTALAR.cmd." }
}
Write-Host "Pesos de Qwen4: $Pesos"

$url = "http://127.0.0.1:$Puerto/"
$piezas = "--sello si --dudas si --creativa 0.7 --rag lineas --salida resumida --efectos si --confinar si --transacciones si --monitor si --reloj si --fuera si --aislar si --herramientas 2 --libertad si --subtareas si --aparcar si --parches no --reloj-respuesta si --conectores si --veto si --repetidas otra --catalogo $catalogo --web web\quetzal_escalon.html --guia web\quetzal_guia.md"
if (-not $SinDinamico) { $piezas += ' --calidad auto --ram-elastica si' }
if ($Api) { $piezas += ' --api si' }
if ($Api -and (Test-Url ($url + 'api/estado')) -and -not (Test-Url ($url + 'v1/models'))) { Write-Host 'Quetzal ya está abierto sin la API. Ciérralo (CERRAR.cmd) y repite este comando.'; exit 1 }
if (-not (Test-Url ($url + 'api/estado'))) {
    $agente = Join-Path $PSScriptRoot 'build\agente.exe'
    if ((Test-Path $agente) -and -not $Instalar) {
        Write-Host 'Agente de equipo:'
        & $agente --indice (Join-Path $Pesos $indice) | Where-Object { $_ -notmatch '^NO CORRE\s*$' } | ForEach-Object { Write-Host "  $($_ -replace 'NO CORRE AHORA: ', '')" }
        if ($LASTEXITCODE -eq 2) { Write-Host '  Hay poca memoria libre: Quetzal se abre igual, pero irá más lento. Si cierras otros programas, irá mejor.' }
    }
    foreach ($p in $Puerto, $PuertoMotor) {  # docs/128: antes se descubría tras cargar el modelo entero
        $s = New-Object Net.Sockets.TcpListener ([Net.IPAddress]::Loopback, $p); $s.ExclusiveAddressUse = $true
        try { $s.Start(); $s.Stop() } catch { Write-Host "Otro programa de este equipo está usando el puerto $p, que Quetzal necesita.`nCierra ese programa (o reinicia el equipo) y vuelve a abrir Quetzal."; exit 1 }
    }
    Start-Process -FilePath $web -WorkingDirectory $PSScriptRoot -WindowStyle Minimized -ArgumentList "--puerto $Puerto --motor $PuertoMotor --motor-exe build\qwen4.exe $piezas"
}
# los pesos que falten: los descarga la interfaz (con reanudación y CRC32C) de la liga del catálogo; aquí se le pide y se enseña el avance
function Get-Modelos { ConvertFrom-Json ([Text.Encoding]::UTF8.GetString((Invoke-WebRequest ($url + 'api/modelos') -UseBasicParsing -TimeoutSec 10).RawContentStream.ToArray())) }
function Send-Modelo([string]$que, [string]$id) { Invoke-WebRequest ($url + "api/modelos/$que") -Method Post -Body (ConvertTo-Json @{ id = $id }) -ContentType 'application/json' -UseBasicParsing -TimeoutSec 1000 | Out-Null }
for ($i = 0; $i -lt 60 -and -not (Test-Url ($url + 'api/estado')); $i++) { Start-Sleep -Milliseconds 500 }
if (-not (Test-Url ($url + 'api/estado'))) { Write-Host 'La ventana de Quetzal no contestó. Puede que el antivirus la haya detenido: permite la carpeta de Quetzal y vuelve a abrirlo.'; exit 1 }
$M = (Get-Modelos).modelos[0]
if ($M.faltan -gt 0) {
    if ($SinDescargar) { Write-Host ("Faltan {0} archivos de los pesos ({1:N1} GB) en {2}. Están en {3}" -f $M.archivos_faltan, ($M.faltan / 1e9), $Pesos, $M.liga); exit 1 }
    $parte = 0; if (Test-Path $Pesos) { $parte = [long](Get-ChildItem -LiteralPath $Pesos -Filter '*.parte' -File | Measure-Object Length -Sum).Sum }
    $libre = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Pesos))).AvailableFreeSpace
    if ($libre -lt $M.faltan - $parte + 1GB) { Write-Host ("Los pesos necesitan {0:N1} GB libres en {1} y hay {2:N1}. Usa -Pesos para ponerlos en otro disco." -f (($M.faltan - $parte + 1GB) / 1e9), $Pesos, ($libre / 1e9)); exit 1 }
    Write-Host ("`nPASO 2 de 3: descargar el modelo. Faltan {0:N1} GB, en {1}" -f ($M.faltan / 1e9), $Pesos)
    Write-Host '  Puede tardar horas, según tu internet. Si se corta o apagas el equipo, vuelve a abrir Quetzal y sigue donde se quedó.'
    Write-Host '  No cierres esta ventana: mientras está abierta, el equipo no se duerme solo.'
    $fallos = 0; $ultimo = Get-Date; $t0 = $null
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
        } elseif ($d.total -gt 0) {
            if ($null -eq $t0 -or $d.hecho -lt $h0) { $t0 = Get-Date; $h0 = $d.hecho }
            $s = ((Get-Date) - $t0).TotalSeconds; $queda = ''
            if ($s -gt 20 -and $d.hecho -gt $h0) { $min = [int](($d.total - $d.hecho) / (($d.hecho - $h0) / $s) / 60); $queda = if ($min -ge 60) { "quedan unas {0} h {1:00} min" -f [Math]::Floor($min / 60), ($min % 60) } else { "quedan unos $min min" } }
            Write-Host -NoNewline ("`r  {0,5:N1} %  {1:N1} de {2:N1} GB  {3}          " -f (100.0 * $d.hecho / $d.total), ($d.hecho / 1e9), ($d.total / 1e9), $queda)
        }
        Start-Sleep -Seconds 1
    }
    Write-Host "`nPesos completos y comprobados (CRC32C). Arrancando el motor..."
    Send-Modelo 'elegir' $M.id
}
Write-Host "`nPASO 3 de 3: cargar el modelo (unos 2 minutos en un SSD; desde un disco USB puede pasar de 20)..."
$listo = $false; $fin = (Get-Date).AddMinutes(40); $dicho = ''
while (-not $listo -and (Get-Date) -lt $fin) {
    $listo = Test-Url "http://127.0.0.1:$PuertoMotor/api/estado"
    if ($listo) { break }
    try { $e = ConvertFrom-Json ([Text.Encoding]::UTF8.GetString((Invoke-WebRequest ($url + 'api/estado') -UseBasicParsing -TimeoutSec 5).RawContentStream.ToArray())) } catch { $e = $null }
    if ($e -and $e.aviso_motor -and $e.aviso_motor -ne $dicho) { $dicho = $e.aviso_motor; Write-Host $dicho }
    if ($e -and $e.motor_caido -and $e.aviso_motor) { exit 1 }
    Start-Sleep -Seconds 1
}
if (-not $listo) { Write-Host 'El motor todavía no contesta. Puede seguir cargando si el disco es lento. Si no arranca, abre DIAGNOSTICO.cmd en la carpeta de Quetzal.' }
Start-Process $url
Write-Host "Quetzal está abierto en tu navegador: $url"
Write-Host 'Las dos ventanas minimizadas (quetzal_web y qwen4) son el programa: déjalas abiertas mientras lo uses. Ésta ya puedes cerrarla.'
