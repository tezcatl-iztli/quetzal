#!/bin/sh
# Quetzal — compilar en Linux (docs/116). Deja build/qwen4 (el motor) y build/quetzal_web (la interfaz).
# Hace falta g++ 13 o posterior (C++20) y un procesador con AVX2 y FMA (Intel desde 2013, AMD desde 2015).
# En Linux: el chat completo (página, pláticas, memoria, sello, catálogo, el motor) y el modo agente con los comandos en una
# caja sin red (sh quetzal.sh --agente). Los conectores todavía no.
# Uso: sh compilar.sh
cd "$(dirname "$0")" || exit 1
mkdir -p build
command -v g++ > /dev/null || { echo "falta g++ (en Ubuntu/Debian: apt install g++)"; exit 1; }
grep -q avx2 /proc/cpuinfo && grep -q fma /proc/cpuinfo || echo "AVISO: este procesador no dice tener AVX2 y FMA; el motor no correrá aquí"
echo "motor…"
g++ -std=c++20 -O3 -mavx2 -mfma -msse4.2 -Wall -Wextra -pthread mediciones/qwen4.cpp -o build/qwen4 || exit 1
echo "interfaz…"
g++ -std=c++20 -O2 -msse4.2 -Wall -Wextra -pthread interfaz/quetzal_web.cpp -o build/quetzal_web || exit 1
echo "listo: build/qwen4 y build/quetzal_web (para arrancar: sh quetzal.sh)"
