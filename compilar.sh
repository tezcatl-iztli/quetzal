#!/bin/sh
# Quetzal — compilar en Linux (docs/116). Deja build/qwen4 (el motor) y build/quetzal_web (la interfaz).
# Si no hay g++, lo instala con el gestor de paquetes del sistema (pide tu contraseña con sudo).
# Hace falta g++ 13 o posterior (C++20) y un procesador con AVX2 y FMA (Intel desde 2013, AMD desde 2015).
# En Linux: el chat completo (página, pláticas, memoria, sello, catálogo, el motor) y el modo agente con los comandos en una
# caja sin red (sh quetzal.sh --agente). Los conectores todavía no.
# Uso: sh compilar.sh        (ESTATICO=1 sh compilar.sh: sin depender de las bibliotecas del sistema, para repartir los programas)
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
# Ubuntu 22.04, Mint 21 o Debian 12 traen g++ 11 o 12 de serie, pero puede haber otro más nuevo al lado (g++-13, g++-14…)
CXX=
for c in g++ g++-16 g++-15 g++-14 g++-13; do
  command -v $c > /dev/null || continue
  V=$($c -dumpversion | cut -d. -f1)
  [ "$V" -ge 13 ] 2> /dev/null && { CXX=$c; break; }
done
[ -n "$CXX" ] || { echo "g++ $(g++ -dumpversion) es antiguo y hace falta la versión 13 o posterior."; echo "En Ubuntu 22.04 o Mint 21:  sudo add-apt-repository ppa:ubuntu-toolchain-r/test && sudo apt-get update && sudo apt-get install g++-13"; exit 1; }
echo "compilador: $CXX $($CXX -dumpfullversion)"
# medido: g++ pide hasta 1,7 GB; sin sitio, el sistema lo mata a la mitad («Killed») sin decir por qué
L=$(awk "/MemAvailable|SwapFree/{s+=\$2}END{print int(s/1024)}" /proc/meminfo)
[ "$L" -ge 1900 ] || echo "AVISO: hay $L MB libres (RAM e intercambio) y compilar pide unos 1900: cierra programas si se detiene con «Killed»"
grep -q avx2 /proc/cpuinfo && grep -q fma /proc/cpuinfo || echo "AVISO: este procesador no dice tener AVX2 y FMA; el motor no correrá aquí"
S=; [ -z "$ESTATICO" ] || S=-static
echo "motor…"
$CXX -std=c++20 -O3 -mavx2 -mfma -msse4.2 -Wall -Wextra -pthread $S mediciones/qwen4.cpp -o build/qwen4 || exit 1
echo "interfaz…"
$CXX -std=c++20 -O2 -msse4.2 -Wall -Wextra -pthread $S interfaz/quetzal_web.cpp -o build/quetzal_web || exit 1
echo "listo: build/qwen4 y build/quetzal_web (para arrancar: sh quetzal.sh)"
