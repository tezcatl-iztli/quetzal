# Quetzal - herramientas/empaquetar_windows.ps1 (docs/128): hace Quetzal-Windows.zip, ya compilado, desde el ultimo commit.
# Uso: powershell -ExecutionPolicy Bypass -File herramientas\empaquetar_windows.ps1 -Trabajo <carpeta nueva> -Salida <archivo.zip>
param([Parameter(Mandatory)][string]$Trabajo, [Parameter(Mandatory)][string]$Salida)
$ErrorActionPreference = 'Stop'
$raiz = Split-Path $PSScriptRoot
if (Test-Path -LiteralPath $Trabajo) { throw "$Trabajo ya existe: usa una carpeta nueva" }
if (Test-Path -LiteralPath $Salida) { throw "$Salida ya existe" }
New-Item -ItemType Directory $Trabajo | Out-Null
$tar = Join-Path $Trabajo 'codigo.tar'
git -C $raiz -c core.autocrlf=false archive --prefix=Quetzal/ -o $tar HEAD
if ($LASTEXITCODE) { throw 'git archive fallo' }
& "$env:SystemRoot\System32\tar.exe" -xf $tar -C $Trabajo
if ($LASTEXITCODE) { throw 'tar fallo' }
$q = Join-Path $Trabajo 'Quetzal'
powershell -NoProfile -ExecutionPolicy Bypass -File "$q\compilar.ps1" -SinDescargar | Out-Host
if ($LASTEXITCODE) { throw 'no compila' }
# solo los programas y la version; los restos de la compilacion se quedan en la carpeta de trabajo
$resto = New-Item -ItemType Directory (Join-Path $Trabajo 'restos')
Get-ChildItem "$q\build" | Where-Object { $_.Name -notin 'qwen4.exe', 'quetzal_web.exe', 'agente.exe', 'version.txt' } | Move-Item -Destination $resto
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$z = [IO.Compression.ZipFile]::Open($Salida, 'Create', [Text.Encoding]::UTF8)
try {
    foreach ($f in Get-ChildItem $q -Recurse -File -Force) {  # con «/»: asi lo abren todos los programas
        [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($z, $f.FullName, 'Quetzal/' + $f.FullName.Substring($q.Length + 1).Replace('\', '/'), 'Optimal')
    }
} finally { $z.Dispose() }
"{0}  {1}  {2} bytes" -f (Get-FileHash -LiteralPath $Salida -Algorithm SHA256).Hash.ToLower(), $Salida, (Get-Item -LiteralPath $Salida).Length