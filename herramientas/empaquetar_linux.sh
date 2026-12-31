#!/bin/sh
# Quetzal — herramientas/empaquetar_linux.sh (docs/128): hace el paquete ya compilado que descarga instalar.sh.
# Uso: sh herramientas/empaquetar_linux.sh <carpeta de trabajo, en un disco de Linux> <salida.tar.gz>
# Copia el árbol (sin lo que no va en el repositorio), compila en estático y anota la versión para que quetzal.sh no recompile.
G=$(cd "$(dirname "$0")/.." && pwd); W=$1; O=$2
[ -n "$W" ] && [ -n "$O" ] || { sed -n 3p "$0"; exit 1; }
[ ! -e "$W/Quetzal" ] || { echo "$W/Quetzal ya existe: usa otra carpeta"; exit 1; }
mkdir -p "$W/Quetzal" || exit 1
(cd "$G" && tar -cf - --exclude=./.git --exclude=./build --exclude=./quetzal_datos --exclude=./compilador --exclude=./modelos/qwen4 .) | tar -xf - -C "$W/Quetzal" || exit 1
cd "$W/Quetzal" || exit 1
ESTATICO=1 sh compilar.sh || exit 1
strip build/qwen4 build/quetzal_web
# la misma cuenta que quetzal.sh
find familias interfaz mediciones nucleo piezas -type f \( -name "*.cpp" -o -name "*.hpp" -o -name "*.h" -o -name "*.inc" \) | LC_ALL=C sort | xargs cat | cksum > build/version.txt
find . -type d -exec chmod 755 {} + ; find . -type f -exec chmod 644 {} + ; chmod 755 build/qwen4 build/quetzal_web ./*.sh
cd .. && tar --owner=0 --group=0 --numeric-owner -czf "$O" Quetzal && ls -l "$O" && sha256sum "$O"
