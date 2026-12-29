# Nex Gen (Claude) — pruebas/prueba_perfil_equipo.ps1  (docs/114)
# Compila pruebas/prueba_perfil_equipo.cpp en 64 bits (mingw64) y en 32 bits (mingw32, si está) y compara lo que lee con
# lo que dice Windows por otro camino: WMI (núcleos, hilos, RAM, tarjetas, UUID de la placa), el registro (MachineGuid)
# y Get-PhysicalDisk (si el disco gira). No necesita el modelo.
# Uso: powershell -NoProfile -ExecutionPolicy Bypass -File pruebas\prueba_perfil_equipo.ps1
$ErrorActionPreference = 'Stop'
$raiz = Split-Path -Parent $PSScriptRoot
Set-Location $raiz
$bien = 0; $mal = 0
function Test-Caso([bool]$c, [string]$q) { if ($c) { $script:bien++; Write-Output "BIEN   $q" } else { $script:mal++; Write-Output "FALLA  $q" } }

# lo que dice Windows
$cpu = @(Get-CimInstance Win32_Processor)
$nucleos = ($cpu | Measure-Object NumberOfCores -Sum).Sum
$logicos = ($cpu | Measure-Object NumberOfLogicalProcessors -Sum).Sum
$ram = (Get-CimInstance Win32_PhysicalMemory | Measure-Object Capacity -Sum).Sum   # instalada
$ramSO = (Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize * 1024     # la que ve el sistema
$uuid = ((Get-CimInstance Win32_ComputerSystemProduct).UUID).ToLower()
$guid = (Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Cryptography' -Name MachineGuid).MachineGuid
$videos = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name })
$gira = $null
try {
    $disco = Get-Partition -DriveLetter ($raiz.Substring(0, 1)) | Get-Disk
    $pd = Get-PhysicalDisk | Where-Object { $_.DeviceId -eq [string]$disco.Number }
    if ($pd.MediaType -eq 'HDD') { $gira = 1 } elseif ($pd.MediaType -eq 'SSD') { $gira = 0 }
} catch {}
$so64 = [Environment]::Is64BitOperatingSystem

# el UUID de SMBIOS en crudo lleva los tres primeros campos al revés de como lo escribe Windows
function ConvertTo-Uuid([string]$h) {
    if ($h.Length -ne 32) { return '' }
    $b = for ($i = 0; $i -lt 32; $i += 2) { $h.Substring($i, 2) }
    $o = @($b[3], $b[2], $b[1], $b[0], '-', $b[5], $b[4], '-', $b[7], $b[6], '-', $b[8], $b[9], '-') + $b[10..15]
    return ($o -join '')
}

$base = $env:Path
foreach ($t in @(@('mingw64', 'build\prueba_perfil_equipo.exe', 64), @('mingw32', 'build\prueba_perfil_equipo32.exe', 32))) {
    $bin = "C:\msys64\$($t[0])\bin"
    if (-not (Test-Path "$bin\g++.exe")) { Write-Output "SALTA  $($t[2]) bits: no hay g++ en $bin"; continue }
    $env:Path = "$bin;$base"
    & g++ '-std=c++20' -O2 -Wall -Wextra -static pruebas/prueba_perfil_equipo.cpp -o $t[1]
    $env:Path = $base
    Test-Caso ($LASTEXITCODE -eq 0) "$($t[2]) bits: compila"
    if ($LASTEXITCODE -ne 0) { continue }
    $o = & ".\$($t[1])" $raiz
    $v = @{}; $vid = @()
    foreach ($l in $o) { $i = $l.IndexOf('='); if ($i -gt 0) { $k = $l.Substring(0, $i); $x = $l.Substring($i + 1); if ($k -eq 'video') { $vid += $x.Split('|')[0] } else { $v[$k] = $x } } }
    $n = "$($t[2]) bits"
    Test-Caso ($v['internas_mal'] -eq '0') "${n}: comprobaciones internas"
    Test-Caso ([int]$v['bits_proceso'] -eq $t[2]) "${n}: el proceso dice $($v['bits_proceso']) bits"
    Test-Caso (([int]$v['bits_so'] -eq 64) -eq $so64) "${n}: bits del sistema ($($v['bits_so'])) = Windows (64: $so64)"
    Test-Caso ([int]$v['fisicos'] -eq $nucleos) "${n}: núcleos físicos $($v['fisicos']) = WMI $nucleos"
    Test-Caso ([int]$v['logicos'] -eq $logicos) "${n}: hilos lógicos $($v['logicos']) = WMI $logicos"
    $rt = [double]$v['ram_total']
    Test-Caso ([math]::Abs($rt - $ramSO) / $ramSO -lt 0.01) ("${n}: RAM {0:N0} MB = la que ve Windows {1:N0} MB (instalada {2:N0})" -f ($rt / 1MB), ($ramSO / 1MB), ($ram / 1MB))
    Test-Caso ($v['cpu'] -eq $cpu[0].Name.Trim()) "${n}: procesador «$($v['cpu'])»"
    Test-Caso ((ConvertTo-Uuid $v['id_placa']) -eq $uuid) "${n}: UUID de la placa = WMI"
    Test-Caso ($v['id_sistema'] -eq $guid) "${n}: MachineGuid = registro"
    $todas = @($vid | Where-Object { $videos -contains $_ -or $_ -like 'Microsoft Basic Render*' }).Count -eq $vid.Count -and $vid.Count -ge 1
    Test-Caso $todas "${n}: tarjetas ($($vid -join '; ')) están en WMI ($($videos -join '; '))"
    if ($null -ne $gira) { Test-Caso ([int]$v['disco_gira'] -eq $gira) "${n}: disco que gira = $($v['disco_gira']) (Get-PhysicalDisk: $gira)" }
    if ($t[2] -eq 32) { Test-Caso ([double]$v['direcciones'] -le 4GB) "32 bits: direcciones $([math]::Round([double]$v['direcciones'] / 1GB, 1)) GB (≤ 4)" }
}
Write-Output "perfil del equipo: $bien bien, $mal mal"
if ($mal) { exit 1 }
