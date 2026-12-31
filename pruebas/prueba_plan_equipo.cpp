// Nex Gen (Claude) — pruebas/prueba_plan_equipo.cpp  (docs/114)
// El plan de arranque (nucleo/plan_equipo.hpp) en equipos SIMULADOS: los que no son éste. Cada caso dice qué debe salir.
// Compilar (sin AVX2, como el agente): g++ -std=c++20 -O2 -Wall -Wextra -static pruebas/prueba_plan_equipo.cpp -o build/prueba_plan_equipo.exe
#include <cstdio>
#include <string>

#include "../nucleo/plan_equipo.hpp"

using ng::perfil::Perfil;
using ng::perfil::Video;
static int bien = 0, mal = 0;
static void comprobar(bool c, const std::string& que) {
    if (c) ++bien;
    else ++mal, std::printf("FALLA  %s\n", que.c_str());
}
static bool contiene(const std::vector<std::string>& v, const char* s) {
    for (const auto& x : v)
        if (x.find(s) != std::string::npos) return true;
    return false;
}
static Perfil equipo(const char* cpu, int fisicos, int rendimiento, double ram_gb, int bits = 64, const char* arq = "x86-64", bool avx2 = true) {
    Perfil P;
    P.so = "windows", P.bits_proceso = bits, P.bits_so = bits, P.arquitectura = arq, P.cpu = cpu;
    P.fisicos = fisicos, P.rendimiento = rendimiento, P.logicos = fisicos * 2;
    P.avx2 = P.fma = P.so_avx = avx2;
    P.ram_total = static_cast<uint64_t>(ram_gb * 1024 * 1024 * 1024), P.ram_disponible = P.ram_total / 3;
    P.disco_libre = 200ull << 30, P.disco_gira = 0;
    return P;
}

int main() {
    using ng::plan::planificar;
    // 1. este equipo: Ryzen 3 7320U, 4 núcleos, 7,2 GB → lo mismo que el escalón (--ram 2331 ± redondeo, 4 hilos, 32 768)
    {
        auto L = planificar(equipo("AMD Ryzen 3 7320U", 4, 4, 7373.0 / 1024));
        comprobar(L.corre, "7320U corre");
        comprobar(L.hilos == 4, "7320U: 4 hilos (dio " + std::to_string(L.hilos) + ")");
        comprobar(L.ram_mb >= 2300 && L.ram_mb <= 2360, "7320U: --ram cerca de 2331 (dio " + std::to_string(L.ram_mb) + ")");
        comprobar(L.contexto == 32768, "7320U: contexto 32768");
        comprobar(!L.probar_video, "7320U: la integrada no se prueba");
    }
    // 2. portátil de 4 GB: corre al mínimo, contexto 16 384, avisa
    {
        auto L = planificar(equipo("Intel Core i3-1115G4", 2, 2, 4.0));
        comprobar(L.corre, "4 GB corre");
        comprobar(L.ram_mb == 1900, "4 GB: --ram 1900 (dio " + std::to_string(L.ram_mb) + ")");
        comprobar(L.contexto == 16384, "4 GB: contexto 16384");
        comprobar(contiene(L.avisos, "sacará a disco"), "4 GB: avisa que el sistema saca a disco");
    }
    // 3. 3 GB: no corre, y lo dice
    {
        auto L = planificar(equipo("Intel Celeron N4500", 2, 2, 3.0));
        comprobar(!L.corre && contiene(L.motivos, "un equipo de 4 GB"), "3 GB: no corre por RAM");
        comprobar(contiene(L.motivos, "al menos 3.4 GB visibles"), "3 GB: dice el mínimo como 3.4 GB (3400 MB redondeado hacia arriba)");
    }
    // 3b. docs/127: un equipo de 4 GB muestra menos (firmware y tarjeta integrada): 3,8 y 3,4 GB visibles corren; 3,3 no
    {
        auto a = planificar(equipo("WSL de 4 GB", 4, 4, 3917.0 / 1024)), b = planificar(equipo("4 GB con 512 MB de video", 2, 2, 3.4)),
             c = planificar(equipo("3,3 GB", 2, 2, 3.3));
        comprobar(a.corre && a.ram_mb == 1900, "3,8 GB visibles corren con --ram 1900 (dio " + std::to_string(a.ram_mb) + ")");
        comprobar(b.corre && b.ram_mb == 1900 && b.contexto == 8192, "3,4 GB visibles corren (--ram 1900, contexto 8192)");
        comprobar(!c.corre, "3,3 GB visibles no corren");
    }
    // 3c. docs/127: 4 GB instalados pero la integrada se queda 1,1 GB: lo explica y dice cómo arreglarlo
    {
        auto P = equipo("4 GB con 1 GB de video", 2, 2, 2.9);
        P.ram_instalada = 4ull << 30;
        auto L = planificar(P);
        comprobar(!L.corre && contiene(L.motivos, "tarjeta de video integrada") && contiene(L.motivos, "UMA"), "4 GB instalados y 2,9 visibles: culpa a la integrada y dice qué cambiar");
    }
    // 4. escritorio de 16 núcleos y 64 GB: 16 hilos, RAM 0,32 × 64 GB = 20 972 → tope útil 20 000
    {
        auto L = planificar(equipo("AMD Ryzen 9 7950X", 16, 16, 64));
        comprobar(L.corre && L.hilos == 16, "7950X: 16 hilos");
        comprobar(L.ram_mb == 20000, "64 GB: --ram 20000 (tope útil; dio " + std::to_string(L.ram_mb) + ")");
    }
    // 5. híbrido Intel 13.ª (8 P + 16 E): sólo los 8 de rendimiento
    {
        auto L = planificar(equipo("Intel Core i9-13900K", 24, 8, 32));
        comprobar(L.hilos == 8, "13900K: 8 hilos de rendimiento (dio " + std::to_string(L.hilos) + ")");
        comprobar(contiene(L.avisos, "eficiencia"), "13900K: avisa de los de eficiencia");
        comprobar(L.ram_mb == 20000, "32 GB: --ram 20000 (32 GB menos la reserva, con tope)");
    }
    // 5b. 8 y 16 GB (lo que más habrá): 8 GB sigue como antes; 16 GB fija 16 − 6 = 10 GB
    {
        auto a = planificar(equipo("8 GB", 4, 4, 8)), b = planificar(equipo("16 GB", 8, 8, 16));
        comprobar(a.corre && a.ram_mb == static_cast<int>(8 * 1024 * 0.32), "8 GB: --ram 2621 (dio " + std::to_string(a.ram_mb) + ")");
        comprobar(b.corre && b.ram_mb == 10240 && b.contexto == 32768, "16 GB: --ram 10240 (dio " + std::to_string(b.ram_mb) + ")");
    }
    // 6. servidor de 96 núcleos: tope de 64 hilos
    {
        auto L = planificar(equipo("AMD EPYC 9654", 96, 96, 128));
        comprobar(L.hilos == 64, "EPYC: tope de 64 hilos");
    }
    // 7. sin AVX2 (Core 2 / Ivy Bridge): no corre, explica
    {
        auto L = planificar(equipo("Intel Core i5-3470", 4, 4, 8, 64, "x86-64", false));
        comprobar(!L.corre && contiene(L.motivos, "AVX2"), "Ivy Bridge: no corre por AVX2");
    }
    // 8. Windows de 32 bits en un procesador moderno: no corre, dice que instale 64 bits
    {
        auto P = equipo("Intel Core i5-8250U", 4, 4, 8, 32, "x86");
        auto L = planificar(P);
        comprobar(!L.corre && contiene(L.motivos, "32 bits"), "Windows 32: no corre, lo explica");
    }
    // 9. programa de 32 bits en Windows de 64: no corre, dice que use la de 64
    {
        auto P = equipo("Intel Core i5-8250U", 4, 4, 8, 32, "x86");
        P.bits_so = 64;
        auto L = planificar(P);
        comprobar(!L.corre && contiene(L.motivos, "versión de 64 bits"), "proceso 32 en SO 64: pide la versión de 64");
    }
    // 10. Mac con M2 (ARM): no corre todavía, lo explica (NEON pendiente)
    {
        auto P = equipo("Apple M2", 8, 4, 16, 64, "arm64", false);
        P.so = "macos", P.neon = true;
        P.video.push_back({"GPU de Apple (memoria unificada)", 0, P.ram_total, false});
        auto L = planificar(P);
        comprobar(!L.corre && contiene(L.motivos, "NEON"), "Mac M2: no corre todavía (NEON)");
        comprobar(L.hilos == 4, "Mac M2: 4 de rendimiento");
    }
    // 11. Linux con tarjeta de 12 GB propios: se prueba la tarjeta
    {
        auto P = equipo("AMD Ryzen 7 5800X", 8, 8, 32);
        P.so = "linux";
        P.video.push_back({"NVIDIA GeForce RTX 3060", 12ull << 30, 16ull << 30, false});
        auto L = planificar(P);
        comprobar(L.corre && L.probar_video && L.video.find("3060") != std::string::npos, "RTX 3060: se prueba la tarjeta");
    }
    // 12. tarjeta por programa con mucha "memoria": no se prueba
    {
        auto P = equipo("Intel Core i7-12700", 8, 8, 16);
        P.video.push_back({"Microsoft Basic Render Driver", 8ull << 30, 8ull << 30, true});
        auto L = planificar(P);
        comprobar(!L.probar_video, "Basic Render: no se prueba");
    }
    // 13. disco que gira: corre, avisa
    {
        auto P = equipo("Intel Core i5-10400", 6, 6, 16);
        P.disco_gira = 1;
        auto L = planificar(P);
        comprobar(L.corre && contiene(L.avisos, "HDD"), "HDD: avisa");
    }
    // 14. sin espacio para descargar los pesos: no corre, dice cuánto falta
    {
        auto P = equipo("Intel Core i5-10400", 6, 6, 16);
        P.disco_libre = 20ull << 30;
        auto L = planificar(P, {}, false);
        comprobar(!L.corre && contiene(L.motivos, "en el disco"), "20 GB libres: faltan GB para los pesos");
        auto L2 = planificar(P, {}, true);
        comprobar(L2.corre, "con los pesos ya en el disco, el espacio libre no importa");
    }
    // 15. topología ilegible: 1 hilo, corre
    {
        auto P = equipo("?", 0, 0, 8);
        auto L = planificar(P);
        comprobar(L.hilos == 1, "sin topología: 1 hilo");
    }
    // 16. docs/123: la calidad de los pesos según la RAM fija
    {
        const std::vector<ng::plan::Calidad> v = {{"alta", "a.ngc", "", 8000}, {"máxima", "m.ngc", "", 18000}, {"mal escrita", "x.ngc", "", 0}};
        auto si = [](const std::string&) { return true; };
        auto sin_m = [](const std::string& s) { return s != "m.ngc"; };
        comprobar(ng::plan::elegir_calidad(v, planificar(equipo("7,2 GB", 4, 4, 7.2)).ram_mb, si) == -1, "7,2 GB: la de siempre");
        comprobar(ng::plan::elegir_calidad(v, planificar(equipo("12 GB", 4, 4, 12)).ram_mb, si) == -1, "12 GB: la de siempre");
        comprobar(ng::plan::elegir_calidad(v, planificar(equipo("16 GB", 8, 8, 16)).ram_mb, si) == 0, "16 GB: alta");
        comprobar(ng::plan::elegir_calidad(v, planificar(equipo("32 GB", 8, 8, 32)).ram_mb, si) == 1, "32 GB: máxima");
        comprobar(ng::plan::elegir_calidad(v, planificar(equipo("32 GB", 8, 8, 32)).ram_mb, sin_m) == 0, "32 GB sin el archivo de la máxima: alta");
        comprobar(ng::plan::elegir_calidad({}, 20000, si) == -1, "sin calidades en el catálogo: la de siempre");
    }
    std::printf("plan del equipo: %d bien, %d mal\n", bien, mal);
    return mal ? 1 : 0;
}
