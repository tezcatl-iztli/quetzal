#!/bin/sh
# Nex Gen (Claude) — pruebas/interfaz_linux.sh  (docs/116)
# La interfaz de Quetzal en Linux, sin el modelo: la compila, la arranca con un motor falso (que sólo anota con qué
# opciones lo lanzaron) y comprueba lo que tiene que hacer en Linux y lo que tiene que negar.
# Uso (desde la carpeta del core):  sh pruebas/interfaz_linux.sh [interfaz ya compilada]
# Deja todo en ${REG:-/var/tmp/quetzal_interfaz} (se rehace en cada pasada; no toca nada más).
cd "$(dirname "$0")/.." || exit 1
REG=${REG:-/var/tmp/quetzal_interfaz}
P=${PUERTO:-7393}
M=$((P + 1))
rm -rf "$REG"
mkdir -p "$REG/motor" "$REG/modelo" "$REG/datos"
bien=0
mal=0
ok() { bien=$((bien + 1)); echo "  bien  $1"; }
no() { mal=$((mal + 1)); echo "  MAL   $1"; }
comprobar() { if eval "$2"; then ok "$1"; else no "$1"; fi; }

Q=$1
if [ -z "$Q" ]; then
    Q=$REG/quetzal_web
    echo "compilando la interfaz…"
    g++ -std=c++20 -O2 -msse4.2 -Wall -Wextra -pthread interfaz/quetzal_web.cpp -o "$Q" 2> "$REG/avisos.txt"
    comprobar "compila (avisos: $(grep -c warning "$REG/avisos.txt"))" "[ -x '$Q' ] && ! grep -q warning '$REG/avisos.txt'"
fi
g++ -std=c++20 -O1 pruebas/sello/motor_falso.cpp -o "$REG/motor/qwen4" || exit 1

# --crc: el mismo CRC32C que en Windows (el catálogo se hace con él)
printf 'Quetzal en Linux\n' > "$REG/modelo/indice.ngc"
crc=$("$Q" --crc "$REG/modelo/indice.ngc")
comprobar "--crc da tamaño y CRC32C" "echo '$crc' | grep -q '\"bytes\":17,\"crc32c\":\"'"
CRC=$(echo "$crc" | sed 's/.*"crc32c":"\([0-9a-f]*\)".*/\1/')

# lo del agente que en Linux aún no existe se niega al arrancar (falla cerrado, con motivo); el agente con caja: prueba_agente_linux (docs/117)
for op in "--libertad si --confinar si --aislar si" "--herramientas 2" "--efectos si" "--conectores si" "--subtareas si"; do
    # shellcheck disable=SC2086
    s=$("$Q" --datos "$REG/datos_no" $op --puerto $P 2>&1)
    r=$?
    comprobar "se niega a arrancar con $op (código $r)" "[ $r -eq 2 ] && echo '$s' | grep -q 'en Linux no están disponibles'"
done
comprobar "no dejó nada al negarse" "[ ! -e '$REG/datos_no' ]"

# catálogo con rutas de Windows («\»), como los de verdad
cat > "$REG/catalogo.json" << FIN
{"version": 1, "modelos": [{"id": "prueba", "nombre": "Prueba Linux", "carpeta": "$REG/modelo",
 "indice": "$REG/modelo/indice.ngc", "tokenizador": "$REG/modelo/tokenizer.json",
 "opciones": "--ram 1900 --adelanto", "contexto": 4096, "sistema": "web\\\\quetzal_sistema_escalon.txt",
 "archivos": [{"nombre": "indice.ngc", "bytes": 17, "crc32c": "$CRC"}]}]}
FIN

arrancar() {
    "$Q" --datos "$REG/datos" --puerto $P --motor $M --web 'web\quetzal_escalon.html' --catalogo "$REG/catalogo.json" \
        $CON_MOTOR --sello si > "$REG/interfaz_$1.txt" 2>&1 &
    QPID=$!
    i=0
    while [ $i -lt 100 ] && ! grep -q "Quetzal en http://127.0.0.1:$P/" "$REG/interfaz_$1.txt"; do sleep 0.1; i=$((i + 1)); done
}
parar() { kill "$QPID" 2> /dev/null; wait "$QPID" 2> /dev/null; }

CON_MOTOR="--motor-exe $REG/motor/qwen4"
arrancar 1
comprobar "arranca y escucha en 127.0.0.1:$P" "grep -q 'Quetzal en http://127.0.0.1:$P/' '$REG/interfaz_1.txt'"
comprobar "escucha sólo en 127.0.0.1" "ss -ltn | grep ':$P ' | grep -q '127.0.0.1:$P' && ! ss -ltn | grep ':$P ' | grep -q '0.0.0.0:$P'"
comprobar "sello abierto («este equipo» o «nueva»)" "grep -q '^\[sello: .*cifradas' '$REG/interfaz_1.txt'"
comprobar "sello.bin con permisos 600" "[ \"\$(stat -c %a '$REG/datos/sello.bin')\" = 600 ]"
sleep 1
comprobar "arrancó el motor (motor falso)" "[ -s '$REG/motor/argumentos.txt' ]"
comprobar "  con «servidor», el índice y el puerto del motor" "grep -q '^servidor $REG/modelo/indice.ngc $REG/modelo/tokenizer.json --ram 1900 --adelanto --puerto $M --max-contexto 4096' '$REG/motor/argumentos.txt'"
comprobar "  con el sistema del catálogo, con «/» (venía con «\\»)" "grep -q -- '--sistema web/quetzal_sistema_escalon.txt' '$REG/motor/argumentos.txt'"

h=$(curl -s -o "$REG/pagina.html" -w '%{http_code}' "http://127.0.0.1:$P/")
comprobar "GET / sirve la página (200, la de --web con «\\»)" "[ '$h' = 200 ] && sed 's/PowerShell/bash/g' web/quetzal_escalon.html | cmp -s - '$REG/pagina.html'"
curl -s "http://127.0.0.1:$P/api/estado" > "$REG/estado.json"
comprobar "/api/estado: motor null (el falso no contesta)" "grep -q '\"motor\":null' '$REG/estado.json'"
curl -s "http://127.0.0.1:$P/api/modelos" > "$REG/modelos.json"
comprobar "/api/modelos: el del catálogo, sin nada que falte" "grep -q '\"id\":\"prueba\"' '$REG/modelos.json' && grep -q '\"faltan\":0' '$REG/modelos.json'"
curl -s "http://127.0.0.1:$P/api/memoria" > "$REG/memoria.json"
comprobar "/api/memoria: cifrada" "grep -q '\"cifrada\":true' '$REG/memoria.json'"

h=$(curl -s -o "$REG/agente.txt" -w '%{http_code}' -X POST --data '{"texto":"lista la carpeta","agente":1}' "http://127.0.0.1:$P/api/chat")
comprobar "modo agente sin --confinar: 400 y dice por qué" "[ '$h' = 400 ] && grep -q 'modo agente está apagado' '$REG/agente.txt'"
comprobar "  y no creó plática" "[ -z \"\$(ls '$REG/datos/platicas' 2> /dev/null)\" ]"

h=$(curl -s -m 30 -o "$REG/ocupado.txt" -w '%{http_code}' -X POST --data '{"texto":"hola"}' "http://127.0.0.1:$P/api/chat")
comprobar "chat con el motor sin contestar: 503 y dice por qué" "[ '$h' = 503 ] && [ -s '$REG/ocupado.txt' ]"
comprobar "  y no guardó nada: la página conserva el mensaje" "[ -z \"\$(ls '$REG/datos/platicas' 2> /dev/null)\" ]"
parar

CON_MOTOR=
arrancar 3
curl -s -m 30 -X POST --data '{"texto":"hola, contraseña-de-prueba-ñ"}' "http://127.0.0.1:$P/api/chat" > "$REG/chat.txt"
comprobar "chat sin motor propio (sin --motor-exe): contesta con la plática y un final" "grep -q '\"e\":\"platica\"' '$REG/chat.txt'"
n=$(ls "$REG/datos/platicas" 2> /dev/null | grep -c '\.json$')
comprobar "la plática se guardó (1 archivo)" "[ '$n' = 1 ]"
comprobar "  cifrada: el texto no está en claro" "! grep -rq 'contraseña-de-prueba' '$REG/datos/platicas'"
parar
comprobar "se para por su pid" "! kill -0 $QPID 2> /dev/null"

arrancar 2
comprobar "al volver a arrancar lee la plática cifrada (1 plática)" "grep -q 'Quetzal (interfaz): 1 pláticas' '$REG/interfaz_2.txt'"
curl -s "http://127.0.0.1:$P/api/platicas" > "$REG/platicas.json"
comprobar "  y su título es el texto (descifrado)" "grep -q 'contraseña-de-prueba' '$REG/platicas.json'"
parar

echo "interfaz en Linux: $bien de $((bien + mal))"
[ $mal -eq 0 ]
