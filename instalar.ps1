# Quetzal - instalar.ps1: instala Quetzal en Windows con un solo comando (pegado en PowerShell):
#   irm https://raw.githubusercontent.com/tezcatl-iztli/quetzal/main/instalar.ps1 | iex
# Descarga la ultima version de Quetzal para Windows (programas ya compilados y su codigo), la deja en la carpeta Quetzal y abre INSTALAR.cmd, que hace el resto.
# No pide permisos de administrador. Otra carpeta: $env:QUETZAL_CARPETA = 'D:\Quetzal' antes del comando.
# Va sin acentos y sin BOM a proposito: asi se lee igual pegado en PowerShell que como archivo.
# Pone la version de $nueva encima de la instalada en $destino. Lo que habia queda en $destino\anterior_<fecha>. No toca el modelo, las platicas ni el compilador.
function Update-Quetzal([string]$nueva, [string]$destino) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $destino 'quetzal.ps1') -Cerrar
    $viejo = Join-Path $destino ('anterior_' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    New-Item -ItemType Directory $viejo | Out-Null
    $movidos = @()
    try {
        foreach ($x in Get-ChildItem -LiteralPath $nueva -Force | Where-Object { $_.Name -ne 'quetzal_datos' }) {
            if ($x.Name -eq 'modelos') { $pares = @(Get-ChildItem -LiteralPath $x.FullName -File | ForEach-Object { "modelos\$($_.Name)" }) } else { $pares = @($x.Name) }  # en modelos esta tambien lo descargado
            foreach ($p in $pares) {
                $d = Join-Path $destino $p
                if (Test-Path -LiteralPath $d) {
                    $v = Join-Path $viejo $p
                    New-Item -ItemType Directory -Force (Split-Path -Parent $v) | Out-Null
                    Move-Item -LiteralPath $d $v
                    $movidos += $p
                }
                New-Item -ItemType Directory -Force (Split-Path -Parent $d) | Out-Null
                Copy-Item -LiteralPath (Join-Path $nueva $p) $d -Recurse
            }
        }
    } catch {
        foreach ($p in $movidos) {  # se deja como estaba; lo nuevo que se alcanzo a copiar se aparta
            $d = Join-Path $destino $p
            if (Test-Path -LiteralPath $d) { $n = Join-Path $viejo "sin_terminar\$p"; New-Item -ItemType Directory -Force (Split-Path -Parent $n) | Out-Null; Move-Item -LiteralPath $d $n }
            Move-Item -LiteralPath (Join-Path $viejo $p) $d
        }
        Write-Host "No se pudo actualizar ($($_.Exception.Message)). Quetzal queda como estaba."; return
    }
    $con = Join-Path $nueva 'quetzal_datos\conectores'
    if (Test-Path -LiteralPath $con) { foreach ($c in Get-ChildItem -LiteralPath $con -Directory) { $d = Join-Path $destino "quetzal_datos\conectores\$($c.Name)"; if (-not (Test-Path -LiteralPath $d)) { New-Item -ItemType Directory -Force (Split-Path -Parent $d) | Out-Null; Copy-Item -LiteralPath $c.FullName $d -Recurse } } }
    Write-Host "Quetzal esta actualizado. El modelo y tus platicas siguen igual; la version de antes quedo en $viejo"
}
function Install-Quetzal {
    $ErrorActionPreference = 'Stop'
    $zipUrl = if ($env:QUETZAL_ZIP) { $env:QUETZAL_ZIP } else { 'https://github.com/tezcatl-iztli/quetzal/releases/latest/download/Quetzal-Windows.zip' }
    if (-not [Environment]::Is64BitOperatingSystem) { Write-Host 'Quetzal necesita Windows de 64 bits.'; return }
    $destino = $env:QUETZAL_CARPETA
    if (-not $destino) {
        $casa = Join-Path $env:USERPROFILE 'Quetzal'
        if ($casa -match '[^\x20-\x7E]') { $casa = Join-Path "$env:SystemDrive\" 'Quetzal' }  # una ruta sencilla da menos problemas
        $discos = @([IO.DriveInfo]::GetDrives() | Where-Object { $_.DriveType -eq 'Fixed' -and $_.IsReady -and $_.DriveFormat -eq 'NTFS' })
        # si ya estaba, se abre; si no, el disco de Windows, o el que mas sitio tenga
        $destino = @($casa) + @($discos | ForEach-Object { Join-Path $_.Name 'Quetzal' }) | Where-Object { Test-Path -LiteralPath (Join-Path $_ 'quetzal.ps1') } | Select-Object -First 1
        if (-not $destino) {
            $d = $discos | Where-Object { $_.Name -eq [IO.Path]::GetPathRoot($casa) -and $_.AvailableFreeSpace -ge 46e9 } | Select-Object -First 1
            if ($d) { $destino = $casa } else {
                $d = $discos | Sort-Object AvailableFreeSpace -Descending | Select-Object -First 1
                if (-not $d -or $d.AvailableFreeSpace -lt 46e9) { Write-Host 'Hacen falta 46 GB libres en un disco y ninguno los tiene. Libera espacio y repite el comando.'; return }
                $destino = Join-Path $d.Name 'Quetzal'
            }
        }
    }
    $ya = Test-Path -LiteralPath (Join-Path $destino 'quetzal.ps1')
    $script:qzNo = $false
    & {
        if ($ya) { Write-Host "Quetzal ya esta en ${destino}: se mira si hay una version nueva." }
        elseif ((Test-Path -LiteralPath $destino) -and @(Get-ChildItem -LiteralPath $destino -Force).Count) { Write-Host "La carpeta $destino ya existe y tiene otras cosas: no se toca. Elige otra con `$env:QUETZAL_CARPETA."; $script:qzNo = $true; return }
        else { Write-Host "Se instala Quetzal en $destino" }
        $tmp = "$destino.descarga-" + [Guid]::NewGuid().ToString('N').Substring(0, 8)  # nueva y solo de este guion
        New-Item -ItemType Directory $tmp | Out-Null
        try {
            & "$env:SystemRoot\System32\curl.exe" --fail --location --retry 5 --silent --show-error --output "$tmp\q.zip" $zipUrl
            if ($LASTEXITCODE -ne 0) { if ($ya) { Write-Host 'No se pudo mirar (sin internet?): se abre la que hay.' } else { Write-Host 'No se pudo descargar. Revisa tu internet y repite el comando.'; $script:qzNo = $true }; return }
            Expand-Archive -LiteralPath "$tmp\q.zip" -DestinationPath "$tmp\x"
            $raiz = Get-ChildItem -LiteralPath "$tmp\x" -Directory | Select-Object -First 1
            if (-not $raiz -or -not (Test-Path -LiteralPath (Join-Path $raiz.FullName 'INSTALAR.cmd'))) { Write-Host 'La descarga no trae lo esperado. Repite el comando.'; $script:qzNo = -not $ya; return }
            if ($ya) {
                $de = Join-Path $raiz.FullName 'build\version.txt'; $tengo = Join-Path $destino 'build\version.txt'
                if ((Test-Path -LiteralPath $de) -and (Test-Path -LiteralPath $tengo) -and [IO.File]::ReadAllText($de) -eq [IO.File]::ReadAllText($tengo)) { Write-Host 'Ya tienes la ultima version.' }
                else { Update-Quetzal $raiz.FullName $destino }
                return
            }
            if (Test-Path -LiteralPath $destino) { Remove-Item -LiteralPath $destino }  # vacia
            Move-Item -LiteralPath $raiz.FullName $destino
        } finally { Remove-Item -LiteralPath $tmp -Recurse -Force -Confirm:$false }
    }
    if ($script:qzNo) { return }
    & (Join-Path $destino 'INSTALAR.cmd')
}
Install-Quetzal
