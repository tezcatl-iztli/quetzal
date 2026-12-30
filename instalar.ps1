# Quetzal - instalar.ps1: instala Quetzal en Windows con un solo comando (pegado en PowerShell):
#   irm https://raw.githubusercontent.com/tezcatl-iztli/quetzal/main/instalar.ps1 | iex
# Descarga la ultima version de Quetzal para Windows (programas ya compilados y su codigo), la deja en la carpeta Quetzal y abre INSTALAR.cmd, que hace el resto.
# No pide permisos de administrador. Otra carpeta: $env:QUETZAL_CARPETA = 'D:\Quetzal' antes del comando.
# Va sin acentos y sin BOM a proposito: asi se lee igual pegado en PowerShell que como archivo.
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
    if (Test-Path -LiteralPath (Join-Path $destino 'quetzal.ps1')) { Write-Host "Quetzal ya esta en ${destino}: se abre." }
    else {
        if ((Test-Path -LiteralPath $destino) -and @(Get-ChildItem -LiteralPath $destino -Force).Count) { Write-Host "La carpeta $destino ya existe y tiene otras cosas: no se toca. Elige otra con `$env:QUETZAL_CARPETA."; return }
        Write-Host "Se instala Quetzal en $destino"
        $tmp = "$destino.descarga-" + [Guid]::NewGuid().ToString('N').Substring(0, 8)  # nueva y solo de este guion
        New-Item -ItemType Directory $tmp | Out-Null
        try {
            & "$env:SystemRoot\System32\curl.exe" --fail --location --retry 5 --silent --show-error --output "$tmp\q.zip" $zipUrl
            if ($LASTEXITCODE -ne 0) { Write-Host 'No se pudo descargar. Revisa tu internet y repite el comando.'; return }
            Expand-Archive -LiteralPath "$tmp\q.zip" -DestinationPath "$tmp\x"
            $raiz = Get-ChildItem -LiteralPath "$tmp\x" -Directory | Select-Object -First 1
            if (-not $raiz -or -not (Test-Path -LiteralPath (Join-Path $raiz.FullName 'INSTALAR.cmd'))) { Write-Host 'La descarga no trae lo esperado. Repite el comando.'; return }
            if (Test-Path -LiteralPath $destino) { Remove-Item -LiteralPath $destino }  # vacia
            Move-Item -LiteralPath $raiz.FullName $destino
        } finally { Remove-Item -LiteralPath $tmp -Recurse -Force -Confirm:$false }
    }
    & (Join-Path $destino 'INSTALAR.cmd')
}
Install-Quetzal
