#!/bin/sh
# Quetzal — arrancar en Linux (docs/116). La interfaz arranca el motor del catálogo y sirve la página SÓLO en este
# equipo: http://127.0.0.1:7373/ (ábrela en el navegador). Ctrl+C para la interfaz; el motor se para desde la página
# o con:  curl -X POST --data '{}' http://127.0.0.1:7374/api/salir
# Los pesos van en modelos/qwen4 (o cambia «carpeta», «indice», «tokenizador» y «visual» en modelos/catalogo_escalon.json).
#
#   sh quetzal.sh              sólo el chat
#   sh quetzal.sh --agente     además, el modo agente (docs/117): los comandos corren en una caja, sin red, y cada uno pide permiso;
#                              para escribir en tu carpeta personal tienen que decir dónde, y se puede deshacer
cd "$(dirname "$0")" || exit 1
[ -x build/quetzal_web ] && [ -x build/qwen4 ] || { echo "primero: sh compilar.sh"; exit 1; }
if [ "$1" = --agente ]; then shift; set -- --confinar si --transacciones si --monitor si --fuera si --salida resumida "$@"; fi
# las mismas piezas del chat que en Windows (quetzal.ps1)
exec build/quetzal_web --puerto 7373 --motor 7374 --motor-exe build/qwen4 --catalogo modelos/catalogo_escalon.json \
    --web web/quetzal_escalon.html --guia web/quetzal_guia.md \
    --sello si --dudas si --creativa 0.7 --rag lineas --reloj si --reloj-respuesta si --parches no "$@"
