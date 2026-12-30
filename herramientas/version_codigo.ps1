# Quetzal — herramientas/version_codigo.ps1: la huella del código que se compila (SHA-256 de los SHA-256, en orden de nombre).
# compilar.ps1 la deja en build\version.txt y quetzal.ps1 la compara: si se puso encima una versión nueva, se vuelve a compilar.
$raiz = Split-Path -Parent $PSScriptRoot
$sha = [Security.Cryptography.SHA256]::Create()
$s = New-Object Text.StringBuilder
$rutas = foreach ($d in 'familias', 'interfaz', 'mediciones', 'nucleo', 'piezas') { [IO.Directory]::GetFiles((Join-Path $raiz $d), '*', 'AllDirectories') }
$rel = [string[]]@($rutas | Where-Object { $_ -match '\.(cpp|hpp|h|inc|hlsl)$' } | ForEach-Object { $_.Substring($raiz.Length + 1).Replace('\', '/') })
[Array]::Sort($rel, [StringComparer]::Ordinal)
foreach ($r in $rel) { [void]$s.Append($r).Append(' ').Append([BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes((Join-Path $raiz $r))))).Append("`n") }
[BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($s.ToString()))).Replace('-', '').Substring(0, 16).ToLower()