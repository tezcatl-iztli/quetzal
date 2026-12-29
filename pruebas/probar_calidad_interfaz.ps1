# Nex Gen (Claude) — pruebas/probar_calidad_interfaz.ps1  (docs/123)
# Qué pesos y qué opciones recibe el motor según la RAM del equipo. Un programa de prueba hace de motor y la RAM total se
# simula con NG_ENSAYO_RAM_MB. Trabaja en una carpeta temporal; no carga el modelo.
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File pruebas\probar_calidad_interfaz.ps1 -Exe build\quetzal_web_109.exe
param([string]$Exe = 'build\quetzal_web.exe', [string]$Mingw = 'C:\msys64\mingw64\bin')
$ErrorActionPreference = 'Stop'
$raiz = Split-Path -Parent $PSScriptRoot
Set-Location $raiz
$exeAbs = (Resolve-Path $Exe).Path
$base = Join-Path $env:TEMP "quetzal_pruebas\calidad_$PID"
New-Item -ItemType Directory -Force $base | Out-Null
$env:Path = "$Mingw;" + $env:Path
& g++ '-std=c++20' -O2 -static pruebas/sello/motor_falso.cpp -o "$base\motor_falso.exe"
$m = $base.Replace('\', '\\')
foreach ($f in 'base.ngc', 'alta.ngc') { [IO.File]::WriteAllText("$base\$f", 'x') }
$cal = "`"calidades`": [{`"nombre`": `"alta`", `"indice`": `"$m\\alta.ngc`", `"ram_minima`": 8000}, {`"nombre`": `"sin archivo`", `"indice`": `"$m\\no_esta.ngc`", `"ram_minima`": 9000}],"
$bien = 0; $mal = 0
function Test-Arranque([string]$que, [int]$ram, [string[]]$mas, [bool]$conCalidades, [string]$indice, [string]$lleva, [string]$noLleva) {
    Remove-Item "$base\argumentos.txt" -ErrorAction SilentlyContinue
    $c = "{`"modelos`": [{`"id`": `"p`", `"nombre`": `"p`", `"carpeta`": `"$m`", `"indice`": `"$m\\base.ngc`", `"tokenizador`": `"t.json`", `"opciones`": `"--ram auto --adelanto`", $(if ($conCalidades) { $cal }) `"contexto`": 32768, `"archivos`": []}]}"
    [IO.File]::WriteAllText("$base\cat.json", $c, (New-Object Text.UTF8Encoding $false))
    $env:NG_ENSAYO_RAM_MB = "$ram"
    $a = @('--puerto', '7391', '--motor', '7392', '--datos', "`"$base\datos`"", '--catalogo', "`"$base\cat.json`"", '--motor-exe', "`"$base\motor_falso.exe`"") + $mas
    $p = Start-Process -FilePath $exeAbs -WorkingDirectory $raiz -ArgumentList $a -WindowStyle Hidden -PassThru
    for ($i = 0; $i -lt 60 -and -not (Test-Path "$base\argumentos.txt"); $i++) { Start-Sleep -Milliseconds 100 }
    Start-Sleep -Milliseconds 200
    if (-not $p.HasExited) { Stop-Process -Id $p.Id -Confirm:$false; $p.WaitForExit(10000) | Out-Null }
    $env:NG_ENSAYO_RAM_MB = $null
    $l = if (Test-Path "$base\argumentos.txt") { Get-Content "$base\argumentos.txt" -Encoding UTF8 | Select-Object -First 1 } else { '' }
    $ok = $l -like "*\$indice*" -and (-not $lleva -or $l.Contains($lleva)) -and (-not $noLleva -or -not $l.Contains($noLleva))
    if ($ok) { $script:bien++; "BIEN   $que" } else { $script:mal++; "FALLA  $que → $l" }
}
Test-Arranque '16 GB con --calidad auto: los de más calidad' 16384 @('--calidad', 'auto') $true 'alta.ngc' '--ram 10240' '--ram-elastica'
Test-Arranque '16 GB sin la opción: los de siempre' 16384 @() $true 'base.ngc' '--ram 10240' '--ram-elastica'
Test-Arranque '12 GB: los de siempre' 12288 @('--calidad', 'auto') $true 'base.ngc' '--ram 6144' ''
Test-Arranque '7,2 GB: los de siempre' 7373 @('--calidad', 'auto') $true 'base.ngc' '--ram 2359' ''
Test-Arranque '16 GB con un catálogo sin calidades' 16384 @('--calidad', 'auto') $false 'base.ngc' '--ram 10240' ''
Test-Arranque '--ram-elastica si llega al motor' 16384 @('--ram-elastica', 'si', '--calidad', 'auto') $true 'alta.ngc' '--ram-elastica' ''
"calidad en la interfaz: $bien bien, $mal mal"
Remove-Item -Recurse -Force $base
if ($mal) { exit 1 }
