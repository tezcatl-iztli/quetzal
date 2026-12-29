# Nex Gen (Claude) — pruebas/ram_elastica_servidor.ps1  (docs/123)
# La RAM elástica con el modelo real: el motor crece con la RAM libre, otro programa la pide de golpe, el motor la devuelve, y
# la respuesta es la misma que con el tamaño fijo. Pide unos 3 GB libres. No guarda ninguna plática.
# -Ram: la RAM fija de los dos, baja para dejar sitio; -Suelo: MB que deja libres (0: hasta 445, el 6 % de la RAM de este equipo, según lo libre; con uno muy bajo Windows recorta antes a otros programas)
param([string]$Motor = 'build\qwen4.exe', [string]$Indice = 'modelos\qwen4\qwen4_lloyd_qkvqv5_z5.ngc', [int]$Ram = 1450, [int]$Suelo = 0, [int]$Pide = 600, [int]$Puerto = 7391)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$utf = New-Object Text.UTF8Encoding $false
function Get-Libre { [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024) }
function Get-Estado { Invoke-RestMethod "http://127.0.0.1:$Puerto/api/estado" -TimeoutSec 60 }
function Send-Pregunta([string]$q, [int]$max) {
    $c = $utf.GetBytes((ConvertTo-Json @{ mensajes = @(@{ rol = 'user'; texto = $q }); max = $max } -Depth 5 -Compress))
    $r = Invoke-WebRequest "http://127.0.0.1:$Puerto/api/completar" -Method Post -Body $c -ContentType 'application/json' -UseBasicParsing -TimeoutSec 300
    $utf.GetString($r.RawContentStream.ToArray())
}
function Start-Motor([string[]]$mas) {
    $o = @('servidor', $Indice, 'modelos\qwen4\tokenizer.json', '--ram', "$Ram", '--adelanto', '--pequenos', '--rope', 'toroide', '--kv8', '--atencion-simd', '--lectura-capas', '2048', '--sin-parches', '--puerto', "$Puerto") + $mas
    $p = Start-Process -FilePath (Resolve-Path $Motor) -ArgumentList $o -WorkingDirectory (Get-Location) -WindowStyle Hidden -PassThru
    for ($i = 0; $i -lt 240; $i++) { if ($p.HasExited) { throw 'el motor salió' }; try { Get-Estado | Out-Null; return $p } catch { Start-Sleep -Milliseconds 500 } }
    throw 'el motor no contesta'
}
$P = 'Explica en dos frases por qué el cielo es azul.', 'Escribe los días de la semana en orden.'
$bien = 0; $mal = 0
function Test-Caso([bool]$c, [string]$q) { if ($c) { $script:bien++; "BIEN   $q" } else { $script:mal++; "FALLA  $q" } }
"RAM libre al empezar: $(Get-Libre) MB"
$fijo = @(); $s0 = @()
$m = Start-Motor @()
try { foreach ($q in $P) { $fijo += Send-Pregunta $q 40; $s0 += (Get-Estado).ultima.s_por_token }; $lf = Get-Libre } finally { Stop-Process -Id $m.Id -Force; $m.WaitForExit(10000) | Out-Null }
if (-not $Suelo) { $Suelo = [Math]::Max(200, [Math]::Min(445, $lf - 800)) }; "libre con el tamaño fijo: $lf MB; suelo $Suelo MB"; if ($Suelo) { $env:NG_ELASTICA_SUELO_MB = "$Suelo" }
$m = Start-Motor @('--ram-elastica')
$env:NG_ELASTICA_SUELO_MB = $null
$otro = $null
try {
    $r = @(Send-Pregunta $P[0] 40)
    Start-Sleep -Seconds 12
    $e1 = Get-Estado
    "crecida: $($e1.ram_elastica | ConvertTo-Json -Compress); libre $(Get-Libre) MB; $($e1.ultima.s_por_token) s/token (fija: $($s0[0]))"
    Test-Caso ($e1.ram_elastica.expertos_por_capa -gt 8) "con RAM de sobra crece: 8 → $($e1.ram_elastica.expertos_por_capa) expertos por capa"
    # otro programa: toca $Pide MB y los tiene hasta que se le para
    $otro = Start-Process powershell -WindowStyle Hidden -PassThru -ArgumentList '-NoProfile', '-Command', "`$b = New-Object byte[] (${Pide}MB); for (`$i = 0; `$i -lt `$b.Length; `$i += 4096) { `$b[`$i] = 1 }; Start-Sleep 180"
    $r += Send-Pregunta $P[1] 40
    Start-Sleep -Seconds 14  # más que la calma: aun así no debe volver a crecer
    $e2 = Get-Estado
    "con otro programa pidiendo $Pide MB: $($e2.ram_elastica | ConvertTo-Json -Compress); libre $(Get-Libre) MB; $($e2.ultima.s_por_token) s/token (fija: $($s0[1]))"
    Test-Caso ($e2.ram_elastica.bajadas -gt $e1.ram_elastica.bajadas -and $e2.ram_elastica.expertos_por_capa -lt $e1.ram_elastica.expertos_por_capa) "devuelve: $($e1.ram_elastica.expertos_por_capa) → $($e2.ram_elastica.expertos_por_capa) expertos por capa"
    for ($i = 0; $i -lt $P.Count; $i++) { Test-Caso ($r[$i] -ceq $fijo[$i]) "misma respuesta que con el tamaño fijo ($($i + 1))" }
    if (-not $otro.HasExited) { Stop-Process -Id $otro.Id -Force }
    Start-Sleep -Seconds 22
    $e3 = Get-Estado
    "cuando el otro termina: $($e3.ram_elastica | ConvertTo-Json -Compress)"
    Test-Caso ($e3.ram_elastica.expertos_por_capa -gt $e2.ram_elastica.expertos_por_capa) "vuelve a crecer: $($e2.ram_elastica.expertos_por_capa) → $($e3.ram_elastica.expertos_por_capa)"
} finally {
    if ($otro -and -not $otro.HasExited) { Stop-Process -Id $otro.Id -Force }
    if (-not $m.HasExited) { Stop-Process -Id $m.Id -Force }
}
"RAM elástica con el modelo: $bien bien, $mal mal"
if ($mal) { exit 1 }
