#!/bin/sh
# Quetzal — compilar en Linux (docs/116). Deja build/qwen4 (el motor) y build/quetzal_web (la interfaz).
# Si no hay g++, lo instala con el gestor de paquetes del sistema (pide tu contraseña con sudo).
# Hace falta g++ 13 o posterior (C++20) y un procesador con AVX2 y FMA (Intel desde 2013, AMD desde 2015).
# En Linux: el chat completo (página, pláticas, memoria, sello, catálogo, el motor) y el modo agente con los comandos en una
# caja sin red (sh quetzal.sh --agente). Los conectores todavía no.
# Uso: sh compilar.sh
cd "$(dirname "$0")" || exit 1
mkdir -p build
if ! command -v g++ > /dev/null; then
  if   command -v apt-get > /dev/null; then I="apt-get install -y g++"
  elif command -v dnf     > /dev/null; then I="dnf install -y gcc-c++"
  elif command -v pacman  > /dev/null; then I="pacman -S --needed --noconfirm gcc"
  elif command -v zypper  > /dev/null; then I="zypper --non-interactive install gcc-c++"
  else echo "falta g++ y no reconozco el gestor de paquetes: instala g++ 13 o posterior"; exit 1; fi
  [ "$(id -u)" = 0 ] || I="sudo $I"
  echo "no hay g++: se instala con «$I»"
  case $I in "sudo apt-get"*) sudo apt-get update ;; apt-get*) apt-get update ;; esac
  $I || { echo "no se pudo instalar g++"; exit 1; }
fi
V=$(g++ -dumpversion | cut -d. -f1)
[ "$V" -ge 13 ] 2> /dev/null || { echo "g++ $V es antiguo: hace falta la versión 13 o posterior"; exit 1; }
grep -q avx2 /proc/cpuinfo && grep -q fma /proc/cpuinfo || echo "AVISO: este procesador no dice tener AVX2 y FMA; el motor no correrá aquí"
echo "motor…"
g++ -std=c++20 -O3 -mavx2 -mfma -msse4.2 -Wall -Wextra -pthread mediciones/qwen4.cpp -o build/qwen4 || exit 1
echo "interfaz…"
g++ -std=c++20 -O2 -msse4.2 -Wall -Wextra -pthread interfaz/quetzal_web.cpp -o build/quetzal_web || exit 1
echo "listo: build/qwen4 y build/quetzal_web (para arrancar: sh quetzal.sh)"
