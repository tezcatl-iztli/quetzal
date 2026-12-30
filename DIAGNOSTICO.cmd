@echo off
title Diagnostico de Quetzal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0quetzal.ps1" -Diagnostico
pause
