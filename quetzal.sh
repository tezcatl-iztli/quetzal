#!/bin/sh
# Quetzal — arrancar en Linux (docs/116). La interfaz arranca el motor del catálogo y sirve la página SÓLO en este
# equipo: http://127.0.0.1:7373/ (ábrela en el navegador). Ctrl+C para la interfaz; el motor se para desde la página
# o con:  curl -X POST --data '{}' http://127.0.0.1:7374/api/salir
# La primera vez prepara lo que falte: compila (compilar.sh) y descarga los pesos con curl de la liga del catálogo; si se corta,
# vuelve a lanzarlo y sigue donde se quedó. Con SIN_DESCARGAR=1 no descarga nada.
# Los pesos van en modelos/qwen4 (o cambia «carpeta», «indice», «tokenizador» y «visual» en modelos/catalogo_escalon.json).
#
#   sh quetzal.sh              sólo el chat
#   sh quetzal.sh --agente     además, el modo agente (docs/117): los comandos corren en una caja, sin red, y cada uno pide permiso;
#                              para escribir en tu carpeta personal tienen que decir dónde, y se puede deshacer
#   sh quetzal.sh --sin-dinamico   de serie se acopla al equipo (si la RAM alcanza, los pesos con más calidad; y el motor toma y
#                              devuelve RAM en marcha); esto lo quita. «--dinamico» se sigue aceptando: ya no hace falta
#   sh quetzal.sh --api si         además, otros programas de este equipo pueden usar el modelo con el formato de OpenAI, en http://127.0.0.1:7373/v1
cd "$(dirname "$0")" || exit 1
# si se puso encima una versión nueva, lo compilado antes no entiende las opciones de ahora: se vuelve a compilar
V=$(find familias interfaz mediciones nucleo piezas -type f \( -name "*.cpp" -o -name "*.hpp" -o -name "*.h" -o -name "*.inc" \) | LC_ALL=C sort | xargs cat | cksum)
[ -x build/quetzal_web ] && [ -x build/qwen4 ] && [ "$(cat build/version.txt 2> /dev/null)" = "$V" ] || { sh compilar.sh && echo "$V" > build/version.txt; } || exit 1
# ¿puede este equipo? (antes de descargar 43,6 GB)
E=$(build/quetzal_web --equipo .) || { echo "este equipo no puede con Quetzal; no se descargan los pesos:"; echo "$E"; exit 1; }

C=modelos/catalogo_escalon.json
P=$(sed -n 's/.*"carpeta": *"\([^"]*\)".*/\1/p' $C | head -1 | sed 's/\\\\/\//g')
LIGA=$(sed -n 's/.*"liga": *"\(http[^"]*\)".*/\1/p' $C | head -1)
LISTA=$(tr '\n' ' ' < $C | tr '{' '\n' | sed -n 's/.*"nombre": *"\([^"]*\)".*"bytes": *\([0-9]*\).*"crc32c": *"\([0-9a-f]*\)".*/\1 \2 \3/p')
[ -n "$P" ] && [ -n "$LISTA" ] || { echo "no entiendo $C"; exit 1; }
tam() { stat -c %s "$1" 2> /dev/null || echo 0; }
falta=$(echo "$LISTA" | { s=0; while read -r n b x; do [ "$(tam "$P/$n")" = "$b" ] || s=$((s + b - $(tam "$P/$n.parte"))); done; echo $s; })
quedan=$(echo "$LISTA" | while read -r n b x; do [ "$(tam "$P/$n")" = "$b" ] || echo "$n"; done | wc -l)
if [ "$quedan" -gt 0 ]; then
  [ -z "$SIN_DESCARGAR" ] || { echo "faltan pesos en $P ($((falta / 1000000)) MB). Están en $LIGA"; exit 1; }
  command -v curl > /dev/null || { echo "falta curl para descargar los pesos (instálalo con tu gestor de paquetes)"; exit 1; }
  mkdir -p "$P"
  libre=$(($(df -Pk "$P" | awk 'NR==2{print $4}') * 1024))
  [ "$libre" -gt $((falta + 1000000000)) ] || { echo "los pesos necesitan $((falta / 1000000000 + 1)) GB libres en $P y hay $((libre / 1000000000))"; exit 1; }
  echo "se descargan los pesos que faltan: $((falta / 1000000)) MB en $P"
  echo "$LISTA" | while read -r n b x; do
    [ "$(tam "$P/$n")" = "$b" ] && continue
    echo "  $n"
    i=0
    while [ "$(tam "$P/$n.parte")" -lt "$b" ]; do
      curl --fail --location --retry 5 --continue-at - --progress-bar --output "$P/$n.parte" "$LIGA$n" < /dev/null && break
      i=$((i + 1)); [ $i -lt 10 ] || { echo "no se pudo descargar $n; vuelve a lanzar quetzal.sh para seguir"; exit 1; }
      sleep $((i * 5))
    done
    case $(build/quetzal_web --crc "$P/$n.parte") in
      *"\"bytes\":$b,\"crc32c\":\"$x\""*) mv "$P/$n.parte" "$P/$n" ;;
      *) mv "$P/$n.parte" "$P/$n.crc_malo"; echo "$n: el tamaño o el CRC32C no coincide (quedó como $n.crc_malo); vuelve a lanzar quetzal.sh"; exit 1 ;;
    esac
  done || exit 1
  echo "pesos completos y comprobados (CRC32C)"
fi
A=; D=1
while :; do
  case "$1" in
    --agente) A=1; shift ;;
    --dinamico) D=1; shift ;;
    --sin-dinamico) D=; shift ;;
    *) break ;;
  esac
done
[ -z "$A" ] || set -- --confinar si --transacciones si --monitor si --fuera si --salida resumida "$@"
[ -z "$D" ] || set -- --calidad auto --ram-elastica si "$@"
# con escritorio, abre la página en el navegador cuando el motor ya contesta
if command -v xdg-open > /dev/null && command -v curl > /dev/null && [ -n "$DISPLAY$WAYLAND_DISPLAY" ]; then
  ( i=0; until curl -s -o /dev/null http://127.0.0.1:7374/api/estado; do i=$((i + 1)); [ $i -lt 600 ] || exit; sleep 2; done; xdg-open http://127.0.0.1:7373/ ) > /dev/null 2>&1 &
fi
echo "cuando termine de cargar (unos 2 minutos en un SSD), Quetzal está en http://127.0.0.1:7373/  ·  para cerrarlo: Ctrl+C"
# las mismas piezas del chat que en Windows (quetzal.ps1)
exec build/quetzal_web --puerto 7373 --motor 7374 --motor-exe build/qwen4 --catalogo modelos/catalogo_escalon.json \
    --web web/quetzal_escalon.html --guia web/quetzal_guia.md \
    --sello si --dudas si --creativa 0.7 --rag lineas --reloj si --reloj-respuesta si --parches no "$@"
