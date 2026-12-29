# Nex Gen (Claude) — pruebas/sello/probar_sello_interfaz.ps1  (docs/114)
# La interfaz con --sello si, sin motor, en carpetas temporales (nunca toca quetzal_datos):
#   A. lo que ya había sin cifrar (plática, memoria, aprobaciones) se cifra al arrancar y se sigue leyendo; lo nuevo se guarda cifrado
#   B. en el mismo equipo vuelve a abrir
#   C. copiada de otro equipo (sello.bin de otra huella): lo de allá se aparta sin borrar y empieza como nueva
#   D. sin --sello, lo cifrado no se lee ni se toca
#   E. --ram auto: la RAM y el contexto salen del plan del equipo (un programa de prueba hace de motor)
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File pruebas\sello\probar_sello_interfaz.ps1 [-Exe build\quetzal_web_105.exe]
param([string]$Exe = 'build\quetzal_web_105.exe')
$ErrorActionPreference = 'Stop'
$raiz = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $raiz
$exeAbs = (Resolve-Path $Exe).Path
$base = Join-Path $env:TEMP 'quetzal_pruebas\sello_interfaz'
if (Test-Path $base) { Remove-Item -Recurse -Force $base }
New-Item -ItemType Directory -Force $base | Out-Null
$bien = 0; $mal = 0
function Test-Caso([bool]$c, [string]$q) { if ($c) { $script:bien++; Write-Output "BIEN   $q" } else { $script:mal++; Write-Output "FALLA  $q" } }
function Get-Api([string]$ruta) { (Invoke-WebRequest "http://127.0.0.1:7391$ruta" -UseBasicParsing -TimeoutSec 10).Content | ConvertFrom-Json }
function Test-Cifrado([string]$f) { if (-not (Test-Path -LiteralPath $f)) { return $false }; $b = [IO.File]::ReadAllBytes($f); return $b.Length -ge 4 -and [Text.Encoding]::ASCII.GetString($b, 0, 4) -eq 'QZC1' }
function Start-Interfaz([string]$datos, [string[]]$mas, [string]$salida) {
    $a = @('--puerto', '7391', '--motor', '7392', '--datos', "`"$datos`"", '--catalogo', 'modelos\catalogo_escalon.json', '--conectores', 'si') + $mas
    $p = Start-Process -FilePath $exeAbs -WorkingDirectory $raiz -ArgumentList $a -WindowStyle Hidden -PassThru -RedirectStandardOutput $salida
    for ($i = 0; $i -lt 40; $i++) { Start-Sleep -Milliseconds 250; try { Invoke-WebRequest 'http://127.0.0.1:7391/api/estado' -UseBasicParsing -TimeoutSec 2 | Out-Null; return $p } catch {} }
    return $p
}
function Stop-Interfaz($p) { if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Confirm:$false; $p.WaitForExit(10000) | Out-Null } }
function Get-Bytes([string]$dir, [string]$texto) {  # ¿aparece el texto en claro en algún archivo de la carpeta?
    $t = [Text.Encoding]::UTF8.GetBytes($texto); $n = 0
    foreach ($f in Get-ChildItem $dir -Recurse -File) { if ([Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($f.FullName)).Contains($texto)) { $n++ } }
    return $n
}

# ---- A. migración
$D = Join-Path $base 'datos'
New-Item -ItemType Directory -Force "$D\platicas", "$D\conectores" | Out-Null
[IO.File]::WriteAllText("$D\platicas\vieja.json", '{"id":"vieja","titulo":"vieja","mensajes":[{"rol":"user","texto":"texto-viejo-en-claro"}]}', (New-Object Text.UTF8Encoding $false))
[IO.File]::WriteAllText("$D\memoria.txt", "# Memoria`nrecuerdo-viejo-en-claro`n", (New-Object Text.UTF8Encoding $false))
[IO.File]::WriteAllText("$D\conectores\huellas.json", "{`n  `"calculadora`": `"aprobada-en-claro`"`n}`n", (New-Object Text.UTF8Encoding $false))
$p = Start-Interfaz $D @('--sello', 'si') "$base\a.txt"
try {
    $e = Get-Api '/api/estado'
    Test-Caso ($e.sello -eq 'instalación nueva en este equipo') "A: primera vez con --sello: «$($e.sello)»"
    Test-Caso ((Test-Cifrado "$D\platicas\vieja.json") -and (Test-Cifrado "$D\memoria.txt") -and (Test-Cifrado "$D\conectores\huellas.json")) 'A: plática, memoria y aprobaciones que estaban en claro quedaron cifradas'
    Test-Caso ((Get-Bytes $D 'texto-viejo-en-claro') + (Get-Bytes $D 'recuerdo-viejo-en-claro') + (Get-Bytes $D 'aprobada-en-claro') -eq 0) 'A: ningún archivo lleva ya esos textos en claro'
    $ps = Get-Api '/api/platicas'
    Test-Caso (@($ps | Where-Object { $_.id -eq 'vieja' }).Count -eq 1 -or ($ps.platicas | Where-Object { $_.id -eq 'vieja' })) 'A: la plática se sigue viendo'
    $m = Get-Api '/api/memoria'
    Test-Caso ($m.entradas -contains 'recuerdo-viejo-en-claro') 'A: la memoria se sigue leyendo'
    $imp = '{"formato":"quetzal-exportado","platicas":[{"id":"nueva1","titulo":"nueva","mensajes":[{"rol":"user","texto":"secreto-nuevo-xyz"}]}],"memoria":["recuerdo-nuevo-xyz"]}'
    $r = (Invoke-WebRequest 'http://127.0.0.1:7391/api/importar' -Method POST -Body ([Text.Encoding]::UTF8.GetBytes($imp)) -ContentType 'application/json' -UseBasicParsing).Content
    Test-Caso ((Test-Cifrado "$D\platicas\nueva1.json") -and (Get-Bytes $D 'secreto-nuevo-xyz') -eq 0 -and (Get-Bytes $D 'recuerdo-nuevo-xyz') -eq 0) 'A: lo nuevo (plática y memoria) se guarda cifrado'
} finally { Stop-Interfaz $p }

# ---- B. mismo equipo
$p = Start-Interfaz $D @('--sello', 'si') "$base\b.txt"
try {
    $e = Get-Api '/api/estado'
    Test-Caso ($e.sello -eq 'este equipo' -and $e.platicas -eq 2 -and $e.memoria -eq 2) "B: mismo equipo: «$($e.sello)», $($e.platicas) pláticas, $($e.memoria) recuerdos"
} finally { Stop-Interfaz $p }

# ---- D. sin --sello: lo cifrado no se lee ni se toca
$antes = @{}; Get-ChildItem $D -Recurse -File | ForEach-Object { $antes[$_.FullName] = (Get-FileHash $_.FullName).Hash }
$p = Start-Interfaz $D @() "$base\d.txt"
try {
    $e = Get-Api '/api/estado'
    Test-Caso ($e.sello -eq 'apagado' -and $e.platicas -eq 0 -and $e.memoria -eq 0) "D: sin --sello: $($e.platicas) pláticas y $($e.memoria) recuerdos (no se lee basura)"
} finally { Stop-Interfaz $p }
$igual = $true; Get-ChildItem $D -Recurse -File | ForEach-Object { if ($antes.ContainsKey($_.FullName) -and $antes[$_.FullName] -ne (Get-FileHash $_.FullName).Hash) { $igual = $false } }
Test-Caso $igual 'D: sin --sello no cambió ningún archivo cifrado'

# ---- C. copiada de otro equipo
$C = Join-Path $base 'de_otro'
$env:Path = "C:\msys64\mingw64\bin;" + $env:Path
& g++ '-std=c++20' -O2 -Wall -Wextra -static pruebas/sello/sello_ajeno.cpp -o "$base\sello_ajeno.exe" -lcrypt32 -lbcrypt
& "$base\sello_ajeno.exe" $C | Out-Null
Test-Caso ($LASTEXITCODE -eq 0) 'C: se preparó una carpeta cifrada en «otro equipo»'
$n0 = @(Get-ChildItem $C -Recurse -File).Count
$p = Start-Interfaz $C @('--sello', 'si') "$base\c.txt"
try {
    $e = Get-Api '/api/estado'
    Test-Caso ($e.sello -eq 'instalación nueva en este equipo' -and $e.aviso_sello -like '*otro equipo*') "C: copiada de otro equipo: empieza como nueva y lo avisa"
    Test-Caso ($e.platicas -eq 0 -and $e.memoria -eq 0) 'C: no se ve nada de allá'
} finally { Stop-Interfaz $p }
$ap = @(Get-ChildItem $C -Directory -Filter 'de_otro_equipo_*')
Test-Caso ($ap.Count -eq 1 -and (Test-Path "$($ap[0].FullName)\platicas\de_alla.json") -and (Test-Path "$($ap[0].FullName)\memoria.txt") -and (Test-Path "$($ap[0].FullName)\sello.bin")) 'C: lo de allá quedó apartado (plática, memoria y sello), sin borrar'
Test-Caso ((Test-Cifrado "$($ap[0].FullName)\platicas\de_alla.json") -and (Get-Bytes $C 'secreto-de-alla') -eq 0) 'C: y sigue cifrado'
Test-Caso (@(Get-ChildItem $ap[0].FullName -Recurse -File).Count -eq $n0) "C: los $n0 archivos de allá están todos"

# ---- E. --ram auto
$cat = Get-Content 'modelos\catalogo_escalon.json' -Raw -Encoding UTF8
$cat = $cat.Replace('"modelos\\qwen4', '"' + ([IO.Path]::GetFullPath((Join-Path (Get-Location).Path 'modelos\qwen4')).Replace('\', '\\')))
$cat = [regex]::Replace($cat, '"opciones":\s*"--ram 2331', '"opciones":  "--ram auto')
$cat = [regex]::Replace($cat, '"archivos":\s*\[[^\]]*\]', '"archivos":  []')   # sin pesos: aquí sólo importa qué opciones le llegan al motor
[IO.File]::WriteAllText("$base\catalogo_auto.json", $cat, (New-Object Text.UTF8Encoding $false))
$E = Join-Path $base 'auto'
New-Item -ItemType Directory -Force $E | Out-Null
& g++ '-std=c++20' -O2 -static pruebas/sello/motor_falso.cpp -o "$E\motor_falso.exe"   # anota sus argumentos y sale
$falso = "$E\motor_falso.exe"
$a = @('--puerto', '7391', '--motor', '7392', '--datos', "`"$E`"", '--catalogo', "`"$base\catalogo_auto.json`"", '--motor-exe', "`"$falso`"")
$p = Start-Process -FilePath $exeAbs -WorkingDirectory $raiz -ArgumentList $a -WindowStyle Hidden -PassThru
for ($i = 0; $i -lt 40 -and -not (Test-Path "$E\argumentos.txt"); $i++) { Start-Sleep -Milliseconds 250 }
Start-Sleep -Milliseconds 500
Stop-Interfaz $p
$lin = if (Test-Path "$E\argumentos.txt") { (Get-Content "$E\argumentos.txt" -Encoding UTF8 | Select-Object -First 1) } else { '' }
$ram = if ($lin -match '--ram (\d+)') { [int]$Matches[1] } else { 0 }
$ctx = if ($lin -match '--max-contexto (\d+)') { [int]$Matches[1] } else { 0 }
$tot = (Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize / 1024
Test-Caso ($lin -notmatch '--ram auto') 'E: al motor no le llega «--ram auto»'
Test-Caso ($ram -eq [int][math]::Floor([math]::Max(1900, [math]::Min(20000, [math]::Max($tot * 0.32, $tot - 6144))))) "E: --ram auto → --ram $ram (equipo de $([int]$tot) MB)"
Test-Caso ($ctx -eq 32768) "E: contexto $ctx"

Write-Output "sello en la interfaz: $bien bien, $mal mal"
Remove-Item -Recurse -Force $base -ErrorAction SilentlyContinue
if ($mal) { exit 1 }
