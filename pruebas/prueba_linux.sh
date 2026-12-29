#!/bin/sh
# Nex Gen (Claude) — pruebas/prueba_linux.sh  (docs/114)
# En Linux: compila y corre las pruebas del plan, del sello y del perfil del equipo, y compara el perfil
# (nucleo/perfil_equipo.hpp) con lo que dice Linux por otro camino: lscpu, /proc, df, /etc/machine-id, /sys.
# Si g++ puede compilar a 32 bits (-m32), repite el perfil y el sello en 32 bits.
# Uso: sh pruebas/prueba_linux.sh [carpeta de trabajo]   (desde la raíz del proyecto)
set -u
RAIZ=$(pwd)
TMP=${1:-/tmp/quetzal_pruebas_linux}
mkdir -p "$TMP"
bien=0; mal=0
ok()    { bien=$((bien+1)); echo "BIEN   $1"; }
falla() { mal=$((mal+1));   echo "FALLA  $1"; }
comp()  { if [ "$2" = "$3" ]; then ok "$1 = $2"; else falla "$1: perfil «$2», Linux «$3»"; fi; }
cerca() { # $1 nombre, $2 perfil, $3 linux, $4 tolerancia en por mil
  d=$(( $2 > $3 ? $2 - $3 : $3 - $2 )); t=$(( $3 / 1000 * $4 ))
  if [ "$d" -le "$t" ]; then ok "$1 = $2 (Linux $3)"; else falla "$1: perfil $2, Linux $3"; fi; }

CXX="g++ -std=c++20 -O2 -Wall -Wextra"
echo "== compilar (64 bits) =="
for p in prueba_plan_equipo prueba_sello prueba_perfil_equipo; do
  if $CXX "pruebas/$p.cpp" -o "$TMP/$p" 2> "$TMP/$p.err"; then
    if [ -s "$TMP/$p.err" ]; then falla "$p compila con avisos (ver $TMP/$p.err)"; else ok "$p compila sin avisos"; fi
  else falla "$p no compila"; cat "$TMP/$p.err" | head -20; fi
done

echo "== plan del equipo (15 equipos simulados) =="
if "$TMP/prueba_plan_equipo" > "$TMP/plan.txt"; then ok "$(tail -1 "$TMP/plan.txt")"; else falla "$(tail -1 "$TMP/plan.txt")"; fi

echo "== sello (RFC 8439, RFC 5869 y comportamiento) =="
rm -rf "$TMP/sello64"
if "$TMP/prueba_sello" "$TMP/sello64" > "$TMP/sello.txt"; then ok "$(tail -1 "$TMP/sello.txt")"; else falla "$(tail -1 "$TMP/sello.txt")"; grep -v '^BIEN' "$TMP/sello.txt"; fi
echo "== perfil del equipo frente a Linux =="
"$TMP/prueba_perfil_equipo" "$RAIZ" > "$TMP/perfil.txt"; r=$?
v() { grep "^$1=" "$TMP/perfil.txt" | head -1 | cut -d= -f2-; }
if [ $r -eq 0 ]; then ok "comprobaciones internas"; else falla "comprobaciones internas: $(grep FALLA "$TMP/perfil.txt")"; fi
comp "so" "$(v so)" "linux"
comp "bits del proceso" "$(v bits_proceso)" "64"
case "$(uname -m)" in *64*) b=64;; *) b=32;; esac
comp "bits del sistema" "$(v bits_so)" "$b"
comp "hilos (lógicos)" "$(v logicos)" "$(nproc --all)"
comp "núcleos físicos" "$(v fisicos)" "$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)"
comp "procesador" "$(v cpu)" "$(grep -m1 '^model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//;s/ *$//')"
f=$(grep -m1 '^flags' /proc/cpuinfo)
a=0; echo "$f" | grep -qw avx2 && a=1; comp "AVX2" "$(v avx2)" "$a"
a=0; echo "$f" | grep -qw fma && a=1; comp "FMA" "$(v fma)" "$a"
a=0; echo "$f" | grep -qw avx512f && a=1; comp "AVX-512" "$(v avx512)" "$a"
comp "RAM total" "$(v ram_total)" "$(( $(grep MemTotal /proc/meminfo | awk '{print $2}') * 1024 ))"
cerca "RAM disponible" "$(v ram_disponible)" "$(( $(grep MemAvailable /proc/meminfo | awk '{print $2}') * 1024 ))" 50
cerca "disco libre" "$(v disco_libre)" "$(df -B1 --output=avail "$RAIZ" | tail -1 | tr -d ' ')" 10
comp "machine-id" "$(v id_sistema)" "$(cat /etc/machine-id)"
pu=$(cat /sys/class/dmi/id/product_uuid 2>/dev/null || true)
comp "UUID de la placa (vacío si no se puede leer)" "$(v id_placa)" "$pu"
dev=$(stat -c %d "$RAIZ"); maj=$((dev / 256)); min=$((dev % 256))
rot=$(cat /sys/dev/block/$maj:$min/queue/rotational 2>/dev/null || cat /sys/dev/block/$maj:$min/../queue/rotational 2>/dev/null || echo "-1")
if grep -qi microsoft /proc/sys/kernel/osrelease; then rot=-1; fi  # WSL: el disco virtual dice «gira» sin saberlo
comp "disco que gira (-1 = no se sabe)" "$(v disco_gira)" "$rot"
echo "   (tarjetas de video según el perfil: $(grep -c '^video=' "$TMP/perfil.txt"))"

echo "== 32 bits (si g++ -m32 puede) =="
if echo 'int main(){}' | g++ -m32 -x c++ - -o "$TMP/m32" 2>/dev/null; then
  for p in prueba_sello prueba_perfil_equipo; do
    if $CXX -m32 "pruebas/$p.cpp" -o "$TMP/${p}32" 2> "$TMP/${p}32.err"; then ok "$p compila en 32 bits"; else falla "$p no compila en 32 bits"; head -20 "$TMP/${p}32.err"; fi
  done
  rm -rf "$TMP/sello32"
  if "$TMP/prueba_sello32" "$TMP/sello32" > "$TMP/sello32.txt"; then ok "32 bits: $(tail -1 "$TMP/sello32.txt")"; else falla "32 bits: $(tail -1 "$TMP/sello32.txt")"; fi
  "$TMP/prueba_perfil_equipo32" "$RAIZ" > "$TMP/perfil32.txt"
  comp "32 bits: bits del proceso" "$(grep '^bits_proceso=' "$TMP/perfil32.txt" | cut -d= -f2)" "32"
  comp "32 bits: bits del sistema" "$(grep '^bits_so=' "$TMP/perfil32.txt" | cut -d= -f2)" "$b"
  comp "32 bits: misma huella de equipo (procesador)" "$(grep '^cpu=' "$TMP/perfil32.txt" | cut -d= -f2-)" "$(v cpu)"
else
  echo "SALTA  32 bits: g++ no tiene -m32 (falta g++-multilib)"
fi

echo "pruebas en linux: $bien bien, $mal mal"
[ $mal -eq 0 ]
