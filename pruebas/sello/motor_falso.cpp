// Nex Gen (Claude) — pruebas/sello/motor_falso.cpp  (docs/114)
// Hace de motor en las pruebas de la interfaz: anota con qué opciones lo arrancaron (en <su carpeta>/argumentos.txt) y sale.
#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    std::string r = argv[0];
    const size_t k = r.find_last_of("\\/");
    r = (k == std::string::npos ? std::string() : r.substr(0, k + 1)) + "argumentos.txt";
    FILE* f = std::fopen(r.c_str(), "ab");
    if (!f) return 1;
    for (int i = 1; i < argc; ++i) std::fprintf(f, "%s%s", argv[i], i + 1 < argc ? " " : "\n");
    std::fclose(f);
    return 0;
}
