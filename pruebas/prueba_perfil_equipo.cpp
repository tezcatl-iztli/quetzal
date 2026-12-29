// Nex Gen (Claude) — pruebas/prueba_perfil_equipo.cpp  (docs/114)
// Escribe el perfil del equipo (nucleo/perfil_equipo.hpp) como «clave=valor» para que pruebas/prueba_perfil_equipo.ps1 lo
// compare con lo que dice Windows por su lado (WMI, registro). Comprueba además lo que no depende de Windows.
// Compilar: g++ -std=c++20 -O2 -Wall -Wextra -static pruebas/prueba_perfil_equipo.cpp -o build/prueba_perfil_equipo.exe
#include <cstdio>

#include "../nucleo/perfil_equipo.hpp"

int main(int argc, char** argv) {
    const auto P = ng::perfil::leer(argc > 1 ? argv[1] : ".");
    std::printf("so=%s\nbits_proceso=%d\nbits_so=%d\narquitectura=%s\ncpu=%s\nfisicos=%d\nlogicos=%d\nrendimiento=%d\n", P.so.c_str(), P.bits_proceso, P.bits_so,
                P.arquitectura.c_str(), P.cpu.c_str(), P.fisicos, P.logicos, P.rendimiento);
    std::printf("avx2=%d\nfma=%d\navx512=%d\nso_avx=%d\nram_total=%llu\nram_disponible=%llu\ndirecciones=%llu\n", P.avx2, P.fma, P.avx512, P.so_avx,
                static_cast<unsigned long long>(P.ram_total), static_cast<unsigned long long>(P.ram_disponible), static_cast<unsigned long long>(P.direcciones));
    for (const auto& v : P.video) std::printf("video=%s|%llu|%d\n", v.nombre.c_str(), static_cast<unsigned long long>(v.propia), v.programa ? 1 : 0);
    std::printf("disco_libre=%llu\ndisco_gira=%d\nid_placa=%s\nid_sistema=%s\n", static_cast<unsigned long long>(P.disco_libre), P.disco_gira, P.id_placa.c_str(), P.id_sistema.c_str());
    int mal = 0;
    auto c = [&](bool b, const char* q) { if (!b) ++mal, std::printf("FALLA %s\n", q); };
    c(P.fisicos >= 1 && P.logicos >= P.fisicos && P.rendimiento >= 1 && P.rendimiento <= P.fisicos, "núcleos coherentes");
    c(P.ram_total > 0 && P.ram_disponible <= P.ram_total, "RAM coherente");
    c(P.bits_so >= P.bits_proceso, "bits del sistema ≥ bits del proceso");
    c(P.bits_proceso == 64 || P.direcciones <= (4ull << 30), "un proceso de 32 bits tiene ≤ 4 GB de direcciones");
    c(!P.cpu_firma.empty(), "firma del procesador");
    std::printf("internas_mal=%d\n", mal);
    return mal ? 1 : 0;
}
