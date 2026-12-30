#!/bin/sh
# Quetzal — instalar.sh: instala Quetzal en Linux con un solo comando:
#   curl -fsSL https://raw.githubusercontent.com/tezcatl-iztli/quetzal/main/instalar.sh | sh
# Descarga el código de este repositorio a ~/quetzal (u otra carpeta: QUETZAL_CARPETA=/ruta) y lanza quetzal.sh, que hace el resto.
instalar() {
  D=${QUETZAL_CARPETA:-$HOME/quetzal}
  U=${QUETZAL_TAR:-https://github.com/tezcatl-iztli/quetzal/archive/refs/heads/main.tar.gz}
  [ "$(uname -m)" = x86_64 ] || { echo "Quetzal necesita un procesador x86-64; éste es $(uname -m)"; return 1; }
  grep -q avx2 /proc/cpuinfo && grep -q fma /proc/cpuinfo || { echo "este procesador no tiene AVX2 y FMA: el motor no puede correr aquí"; return 1; }
  command -v curl > /dev/null || { echo "falta curl: instálalo con tu gestor de paquetes"; return 1; }
  if [ -f "$D/quetzal.sh" ]; then echo "Quetzal ya está en $D: se abre"
  else
    [ ! -e "$D" ] || rmdir "$D" 2> /dev/null || { echo "$D ya existe y tiene otras cosas: no se toca. Elige otra con QUETZAL_CARPETA"; return 1; }
    mkdir -p "$(dirname "$D")" || return 1
    libre=$(($(df -Pk "$(dirname "$D")" | awk 'NR==2{print $4}') / 1000000))
    [ "$libre" -ge "${QUETZAL_GB:-46}" ] || { echo "hacen falta ${QUETZAL_GB:-46} GB libres para $D y hay $libre"; return 1; }
    T=$(mktemp -d "$D.descarga-XXXXXX") || return 1
    echo "se instala Quetzal en $D"
    curl -fsSL --retry 5 -o "$T/q.tgz" "$U" && mkdir "$T/x" && tar -xzf "$T/q.tgz" -C "$T/x" --strip-components=1 && [ -f "$T/x/quetzal.sh" ] ||
      { rm -rf "$T"; echo "no se pudo descargar; revisa tu internet y repite el comando"; return 1; }
    mv "$T/x" "$D"; rm -rf "$T"
  fi
  echo "para abrirlo otro día:  sh $D/quetzal.sh"
  sh "$D/quetzal.sh"
}
instalar
