@echo off
title Quetzal
if not exist "%~dp0quetzal.ps1" (
  echo.
  echo  Falta descomprimir: cierra esta ventana, pulsa el archivo ZIP con el boton
  echo  derecho, elige "Extraer todo" y abre INSTALAR en la carpeta que aparece.
  echo.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0quetzal.ps1" -Instalar
if errorlevel 1 (
  echo.
  echo  No se pudo terminar. El motivo esta arriba. Cuando lo arregles, vuelve a abrir
  echo  INSTALAR: sigue donde se quedo.
  echo  Ayuda: https://github.com/tezcatl-iztli/quetzal/issues
  echo.
  pause
  exit /b 1
)
timeout /t 15 >nul 2>nul
exit /b 0
