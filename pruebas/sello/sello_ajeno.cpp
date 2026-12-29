// Nex Gen (Claude) — pruebas/sello/sello_ajeno.cpp  (docs/114)
// Para probar «copiada de otro equipo» sin otro equipo: crea <carpeta>/sello.bin con la huella de un equipo inventado
// (mismo procesador, otra placa y otro sistema) y cifra con esa clave una plática y la memoria, como las dejaría allá.
// Uso: sello_ajeno.exe <carpeta de datos vacía>
// g++ -std=c++20 -O2 -Wall -Wextra -static pruebas/sello/sello_ajeno.cpp -o build/sello_ajeno.exe -lcrypt32 -lbcrypt
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "../../nucleo/perfil_equipo.hpp"
#include "../../piezas/sello.hpp"

namespace S = ng::piezas::sello;
static bool guardar(const std::filesystem::path& r, const S::Bytes& b) {
    std::filesystem::create_directories(r.parent_path());
    std::ofstream f(r, std::ios::binary);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    return static_cast<bool>(f);
}
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::filesystem::path d = argv[1];
    std::filesystem::create_directories(d);
    const auto P = ng::perfil::leer(".");
    const auto otro = S::huella_equipo(P.cpu_firma, "ffeeddccbbaa99887766554433221100", "equipo-de-alla");
    S::Sello s;
    if (s.abrir(d.string(), otro) != S::Estado::nueva) return 1;
    const std::string pl = "{\"id\":\"de_alla\",\"titulo\":\"plática de allá\",\"mensajes\":[{\"rol\":\"user\",\"texto\":\"secreto-de-alla\"}]}";
    const std::string me = "# Memoria\nrecuerdo-de-alla\n";
    S::Bytes c1, c2;
    if (!s.cifrar("platicas/de_alla.json", S::Bytes(pl.begin(), pl.end()), c1) || !s.cifrar("memoria.txt", S::Bytes(me.begin(), me.end()), c2)) return 1;
    if (!guardar(d / "platicas" / "de_alla.json", c1) || !guardar(d / "memoria.txt", c2)) return 1;
    std::printf("sello ajeno en %s\n", d.string().c_str());
    return 0;
}
