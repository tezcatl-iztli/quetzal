#!/bin/sh
# Nex Gen (Claude) — pruebas/chat_linux.sh  (docs/116)
# Una plática de punta a punta en Linux, con el modelo de verdad: la interfaz de Linux arranca el motor de Linux (posix_spawn),
# espera a que conteste y le hace una pregunta por /api/chat. Mide cuánto tarda cada parte.
# Uso (desde la carpeta del core):  sh pruebas/chat_linux.sh <interfaz> <motor> [ram MB] [índice]
# Deja todo en ${REG:-/var/tmp/quetzal_chat} (se rehace en cada pasada).
cd "$(dirname "$0")/.." || exit 1
Q=$1
MOT=$2
RAM=${3:-1900}
IDX=${4:-qwen4_lloyd_qkvqv5_z5.ngc}
REG=${REG:-/var/tmp/quetzal_chat}
P=${PUERTO:-7395}
M=$((P + 1))
[ -x "$Q" ] && [ -x "$MOT" ] || { echo "uso: sh pruebas/chat_linux.sh <interfaz> <motor> [ram] [índice]"; exit 2; }
rm -rf "$REG"
mkdir -p "$REG/datos"
CORE=$(pwd)
printf 'Eres Quetzal, un asistente. Responde en español, en una sola frase.\n' > "$REG/sistema.txt"
cat > "$REG/catalogo.json" << FIN
{"version": 1, "modelos": [{"id": "qwen4-linux", "nombre": "Qwen4 en Linux", "carpeta": "$CORE/modelos/qwen4",
 "indice": "$CORE/modelos/qwen4/$IDX", "tokenizador": "$CORE/modelos/qwen4/tokenizer.json",
 "opciones": "--ram $RAM --adelanto --pequenos", "contexto": 4096, "sistema": "$REG/sistema.txt", "archivos": []}]}
FIN
t0=$(date +%s)
"$Q" --datos "$REG/datos" --puerto $P --motor $M --web web/quetzal_escalon.html --catalogo "$REG/catalogo.json" \
    --motor-exe "$MOT" --sistema "$REG/sistema.txt" --max-respuesta 32 > "$REG/interfaz.txt" 2>&1 &
QPID=$!
echo "interfaz: pid $QPID"
i=0
until curl -s "http://127.0.0.1:$P/api/estado" 2> /dev/null | grep -q '"motor":{'; do
    sleep 2
    i=$((i + 1))
    if ! kill -0 $QPID 2> /dev/null || [ $i -gt 900 ]; then echo "el motor no contestó (ver $REG/interfaz.txt)"; kill $QPID 2> /dev/null; exit 1; fi
done
t1=$(date +%s)
echo "motor listo en $((t1 - t0)) s"
curl -s -m 5400 -X POST --data '{"texto":"¿Cuál es la capital de México?"}' "http://127.0.0.1:$P/api/chat" > "$REG/chat.ndjson"
t2=$(date +%s)
echo "respuesta en $((t2 - t1)) s"
echo "--- lo que llegó a la página (eventos):"
cut -c1-300 "$REG/chat.ndjson" | grep -o '{"e":[^}]*}' | head -60
echo "--- la plática guardada:"
ls -l "$REG/datos/platicas"
curl -s "http://127.0.0.1:$P/api/estado" | cut -c1-400
echo
# el motor sigue vivo sin la interfaz (como en Windows): se le pide que salga, y luego se para la interfaz (los dos son nuestros)
curl -s -m 30 -X POST --data '{}' "http://127.0.0.1:$M/api/salir" > /dev/null
kill $QPID 2> /dev/null
wait $QPID 2> /dev/null
sleep 3
pgrep -f "$MOT servidor" > /dev/null && echo "AVISO: el motor sigue vivo" || echo "motor parado"
echo "--- interfaz:"
cat "$REG/interfaz.txt" | tail -25
