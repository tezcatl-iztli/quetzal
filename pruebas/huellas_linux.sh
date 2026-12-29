#!/bin/sh
# Nex Gen (Claude) — pruebas/huellas_linux.sh  (docs/116)
# Las huellas del motor compilado en Linux, con los mismos casos que «pipeline.ps1 huellas» (texto propio
# pruebas/datos/texto_huellas.txt desde el byte 1290905, 32 + 32 tokens). Se comparan con las de Windows.
# Uso (desde la raíz del proyecto): sh pruebas/huellas_linux.sh <motor> [ram en MB] [caso…]
#   casos: oficial toroide kv8 kv8g64 simd kv8simd escalon   (sin casos: los 7)
set -u
MOTOR=${1:?falta el motor}; shift
RAM=${1:-2331}; [ $# -gt 0 ] && shift
CASOS=${*:-"oficial toroide kv8 kv8g64 simd kv8simd escalon"}
OF=modelos/qwen4/qwen4_oficial_opt8s.ngc
ES=modelos/qwen4/qwen4_lloyd_qkvqv5_z5.ngc
REG=${REG:-/var/tmp/quetzal_huellas}; mkdir -p "$REG"
bien=0; mal=0
for c in $CASOS; do
  case $c in
    oficial) idx=$OF; op=""; h=26f06b9aa80ca148;;
    toroide) idx=$OF; op="--rope toroide"; h=a2747322e3ea61cf;;
    kv8)     idx=$OF; op="--rope toroide --kv8"; h=e95a020c3945261f;;
    kv8g64)  idx=$OF; op="--rope toroide --kv8-g64"; h=41b21105f40e4496;;
    simd)    idx=$OF; op="--rope toroide --atencion-simd"; h=2ea8c38c8a3e52b6;;
    kv8simd) idx=$OF; op="--rope toroide --kv8 --atencion-simd"; h=a45f91a7d47649a5;;
    escalon) idx=$ES; op="--rope toroide --kv8 --atencion-simd"; h=2cc752eabcf33c69;;
    *) echo "caso desconocido: $c"; continue;;
  esac
  t0=$(date +%s)
  # shellcheck disable=SC2086
  "$MOTOR" velocidad "$idx" modelos/qwen4/tokenizer.json pruebas/datos/texto_huellas.txt 1290905 32 32 --ram "$RAM" --adelanto --pequenos $op > "$REG/huella_$c.txt" 2>&1
  r=$(grep -m1 "huella de las salidas:" "$REG/huella_$c.txt" | awk '{print $NF}')
  s=$(( $(date +%s) - t0 ))
  if [ "$r" = "$h" ]; then bien=$((bien+1)); echo "BIEN   $c  $r  ($s s)"; else mal=$((mal+1)); echo "FALLA  $c  «$r», Windows $h  ($s s; ver $REG/huella_$c.txt)"; fi
done
echo "huellas en linux: $bien bien, $mal mal"
[ $mal -eq 0 ]
