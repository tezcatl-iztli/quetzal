@echo off
title Cerrar Quetzal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0quetzal.ps1" -Cerrar
timeout /t 5 >nul 2>nul
