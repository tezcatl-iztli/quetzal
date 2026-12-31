#!/bin/sh
# Quetzal — instalar.sh: instala Quetzal en Linux con un solo comando:
#   curl -fsSL https://raw.githubusercontent.com/tezcatl-iztli/quetzal/main/instalar.sh | sh
# Descarga la última versión ya compilada a ~/quetzal (u otra carpeta: QUETZAL_CARPETA=/ruta) y lanza quetzal.sh, que hace el
# resto. Si no hay versión compilada, descarga el código y quetzal.sh lo compila (hace falta g++ 13 o posterior).
# QUETZAL_TAR=liga usa ese paquete y ningún otro (también vale file:///ruta/paquete.tar.gz).
# Pone la version de $1 encima de la instalada en $2; lo que habia queda en $2/anterior_<fecha>. No toca el modelo ni las platicas.
actualizar() {
  V="$2/anterior_$(date +%Y%m%d-%H%M%S)"
  (cd "$1" && find . -type f) | while read -r f; do
    f=${f#./}
    cmp -s "$1/$f" "$2/$f" && continue
    if [ "$f" = modelos/catalogo_escalon.json ] && [ -f "$2/$f" ] && [ "$(grep "\"carpeta\"" "$1/$f")" != "$(grep "\"carpeta\"" "$2/$f")" ]; then
      cp "$1/$f" "$2/$f.nuevo"; echo "tu catalogo apunta a otra carpeta de pesos: se conserva (el nuevo queda como $f.nuevo)"; continue
    fi
    if [ -f "$2/$f" ]; then mkdir -p "$V/$(dirname "$f")" && mv "$2/$f" "$V/$f" || exit 1; fi
    mkdir -p "$2/$(dirname "$f")" && cp -p "$1/$f" "$2/$f" || exit 1
  done || { echo "no se pudo actualizar del todo; lo de antes esta en $V"; return 1; }
  [ ! -d "$V" ] || echo "Quetzal esta actualizado; el modelo y tus platicas siguen igual. Lo de antes quedo en $V"
}
bajar() {  # deja el paquete abierto en $1/x
  for u in ${QUETZAL_TAR:-https://github.com/tezcatl-iztli/quetzal/releases/latest/download/Quetzal-Linux.tar.gz https://github.com/tezcatl-iztli/quetzal/archive/refs/heads/main.tar.gz}; do
    rm -rf "$1/x"
    curl -fsSL --retry 5 -o "$1/q.tgz" "$u" 2> /dev/null && mkdir "$1/x" && tar -xzf "$1/q.tgz" -C "$1/x" --strip-components=1 && [ -f "$1/x/quetzal.sh" ] && return 0
  done
  return 1
}
instalar() {
  D=${QUETZAL_CARPETA:-$HOME/quetzal}
  [ "$(uname -m)" = x86_64 ] || { echo "Quetzal necesita un procesador x86-64; éste es $(uname -m)"; return 1; }
  grep -q avx2 /proc/cpuinfo && grep -q fma /proc/cpuinfo || { echo "este procesador no tiene AVX2 y FMA: el motor no puede correr aquí"; return 1; }
  command -v curl > /dev/null || { echo "falta curl: instálalo con tu gestor de paquetes"; return 1; }
  if [ -f "$D/quetzal.sh" ]; then
    echo "Quetzal ya está en $D: se mira si hay una versión nueva"
    T=$(mktemp -d "$D.descarga-XXXXXX") || return 1
    if bajar "$T"; then
      actualizar "$T/x" "$D" || { rm -rf "$T"; return 1; }
    else echo "no se pudo mirar (¿sin internet?): se abre la que hay"; fi
    rm -rf "$T"
  else
    [ ! -e "$D" ] || rmdir "$D" 2> /dev/null || { echo "$D ya existe y tiene otras cosas: no se toca. Elige otra con QUETZAL_CARPETA"; return 1; }
    mkdir -p "$(dirname "$D")" || return 1
    libre=$(($(df -Pk "$(dirname "$D")" | awk 'NR==2{print $4}') / 1000000))
    [ "$libre" -ge "${QUETZAL_GB:-46}" ] || { echo "hacen falta ${QUETZAL_GB:-46} GB libres para $D y hay $libre"; return 1; }
    T=$(mktemp -d "$D.descarga-XXXXXX") || return 1
    echo "se instala Quetzal en $D"
    bajar "$T" || { rm -rf "$T"; echo "no se pudo descargar; revisa tu internet y repite el comando"; return 1; }
    mv "$T/x" "$D"; rm -rf "$T"
  fi
  echo "para abrirlo otro día:  sh \"$D/quetzal.sh\""
  sh "$D/quetzal.sh"
}
instalar
