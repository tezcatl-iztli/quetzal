// Nex Gen (Claude) — nucleo/plan_equipo.hpp  (docs/114: que el core se ajuste a cada equipo)
// De un perfil (nucleo/perfil_equipo.hpp) a las opciones de arranque del motor: si puede correr (y si no, por qué, en
// palabras), cuántos hilos, cuánta RAM fija, cuánto contexto y si vale la pena probar la tarjeta de video.
// Es una función pura: las pruebas (pruebas/prueba_plan_equipo.cpp) la recorren con equipos simulados de 2 a 64 núcleos,
// de 4 a 128 GB, de 32 y 64 bits, con y sin AVX2, con disco que gira, con tarjeta propia y en ARM.
//
// Lo MEDIDO en que se apoya:
//   · los hilos no cambian los bits (pruebas/huellas_hilos.ps1, docs/114 §2: 1, 2, 3, 4, 6, 8 y 16 hilos, misma huella);
//     por eso se usan todos los núcleos de rendimiento (los de eficiencia retrasan el reparto estático: docs/24 §5);
//   · en este equipo (7,2 GB) el motor corre con --ram 2331 junto al navegador y VS Code; con 1600 escribe al doble de
//     lento (docs/97 §5). Se toma como fracción de la RAM total;
//   · el contexto de 32 768 tokens con K/V de 8 bits cabe en ese equipo (docs/100, 102).
// Lo DECLARADO (política, no medida; se puede cambiar en Politica):
//   · el mayor entre 0,32 de la RAM total (2331 de 7373 MB aquí) y la RAM total menos 6 GB, hasta util_mb (con 16 GB
//     o más, sin medir: aquí no hay un equipo así);
//   · contexto: 32 768 con 6 GB o más, 16 384 con 4 GB o más, 8 192 si no;
//   · tarjeta de video: sólo se PRUEBA si tiene 4 GB propios o más; se enciende si la prueba dice que es más rápida y
//     exacta (docs/73: la integrada de este equipo es exacta pero 5–10 veces más lenta: apagada).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "perfil_equipo.hpp"

namespace ng::plan {

struct Politica {
    double fraccion_ram = 0.32;   // de la RAM total, para lo fijo del motor (2331/7373 en el equipo de referencia)
    double reserva_mb = 6144;     // en equipos grandes se deja esto libre y se fija el resto (el lector no usa la caché del sistema)
    double minimo_ram_mb = 1900;  // lo que el motor fija sí o sí (denso + contenedor + cabeza; docs/97)
    double util_mb = 20000;       // con más que esto no hay nada más que fijar
    double pesos_mb = 41560;      // lo que ocupan los pesos (catálogo: 43 579 222 760 bytes)
    // RAM VISIBLE mínima. Un equipo de 4 GB muestra 3,4–3,9 GB: el resto se lo quedan el firmware y la tarjeta integrada.
    // Con 4096 se rechazaban (docs/126: 3,8 GB visibles). docs/127: el motor corre y contesta con 3,4 GB visibles.
    double ram_total_min_mb = 3400;
    double video_propia_min_mb = 4096;
    int hilos_max = 64;           // tope de nucleo/motor/calculo.hpp (NG_HILOS)
};

struct Plan {
    bool corre = false;
    std::vector<std::string> motivos;  // por qué no corre (en palabras para el usuario)
    std::vector<std::string> avisos;   // corre, pero conviene saber esto
    int hilos = 0;
    int ram_mb = 0;
    int contexto = 0;
    bool probar_video = false;
    std::string video;
    std::string opciones() const {  // las del motor que dependen del equipo (el resto las pone el catálogo)
        return "--ram " + std::to_string(ram_mb) + " --max-contexto " + std::to_string(contexto);
    }
};

inline Plan planificar(const perfil::Perfil& P, const Politica& R = {}, bool pesos_presentes = true) {
    Plan L;
    const double mb = 1024.0 * 1024.0;
    const double total_mb = static_cast<double>(P.ram_total) / mb;
    // ---- ¿puede correr?
    if (P.bits_so == 32) L.motivos.push_back("el sistema es de 32 bits: el modelo necesita un sistema de 64 bits (su procesador lo admite si tiene AVX2: basta instalar Windows de 64 bits)");
    else if (P.bits_proceso == 32) L.motivos.push_back("esta copia del programa es de 32 bits y el sistema es de 64: use la versión de 64 bits (un proceso de 32 bits sólo tiene 2 a 4 GB de direcciones)");
    if (P.arquitectura == "arm64") L.motivos.push_back("procesador ARM (" + (P.cpu.empty() ? std::string("Apple o similar") : P.cpu) + "): el motor todavía sólo tiene núcleos de cálculo para x86-64 con AVX2; la versión con NEON está pendiente");
    else if (P.arquitectura == "x86-64" || P.arquitectura == "x86") {
        if (!P.avx2 || !P.fma) L.motivos.push_back("el procesador no tiene AVX2 y FMA (llegaron en 2013 con Intel Haswell y en 2015 con AMD Excavator): el motor no puede correr");
        else if (!P.so_avx) L.motivos.push_back("el sistema no guarda los registros de AVX (XCR0): actualice el sistema");
    } else
        L.motivos.push_back("arquitectura " + P.arquitectura + " sin núcleos de cálculo");
    if (total_mb > 0 && total_mb < R.ram_total_min_mb) {
        char m[16];
        std::snprintf(m, sizeof m, "%.1f", std::ceil(R.ram_total_min_mb / 102.4) / 10);  // hacia arriba: 3400 MB → «3.4», no «3.3»
        const double instalada_mb = static_cast<double>(P.ram_instalada) / mb;
        if (instalada_mb >= R.ram_total_min_mb + 300)  // hay RAM de sobra en los módulos: se la queda la tarjeta integrada
            L.motivos.push_back("hay " + perfil::gb(P.ram_instalada) + " de RAM instalada pero sólo " + perfil::gb(P.ram_total) + " visibles: la tarjeta de video integrada y el firmware se quedan " +
                                perfil::gb(P.ram_instalada - P.ram_total) + ". En la BIOS o UEFI se puede bajar la memoria de video («UMA Frame Buffer», «iGPU Memory» o parecido); hacen falta al menos " + m + " GB visibles");
        else
            L.motivos.push_back("hay " + perfil::gb(P.ram_total) + " de RAM y hace falta un equipo de 4 GB (al menos " + m + " GB visibles)");
    }
    if (!pesos_presentes && P.disco_libre && static_cast<double>(P.disco_libre) / mb < R.pesos_mb * 1.02)
        L.motivos.push_back("faltan " + perfil::gb(static_cast<uint64_t>((R.pesos_mb * 1.02 - static_cast<double>(P.disco_libre) / mb) * mb)) + " en el disco para los pesos");
    L.corre = L.motivos.empty();
    // ---- hilos: los núcleos de rendimiento (los bits no dependen de cuántos son)
    L.hilos = std::clamp(P.rendimiento > 0 ? P.rendimiento : P.fisicos, 1, R.hilos_max);
    if (P.fisicos > P.rendimiento && P.rendimiento > 0)
        L.avisos.push_back(std::to_string(P.fisicos - P.rendimiento) + " núcleos de eficiencia quedan libres para el sistema");
    // ---- RAM fija
    double r = std::max(R.minimo_ram_mb, std::min(R.util_mb, std::max(total_mb * R.fraccion_ram, total_mb - R.reserva_mb)));
    if (total_mb > 0 && r > total_mb - 1024) r = std::max(R.minimo_ram_mb, total_mb - 1024);
    L.ram_mb = static_cast<int>(r);
    if (total_mb > 0 && total_mb * R.fraccion_ram < R.minimo_ram_mb)
        L.avisos.push_back("con " + perfil::gb(P.ram_total) + " el motor fija " + std::to_string(L.ram_mb) + " MB: el sistema sacará a disco lo que esté en reposo");
    // ---- contexto
    L.contexto = total_mb >= 6144 ? 32768 : total_mb >= 4096 ? 16384 : 8192;
    // ---- disco
    if (P.disco_gira == 1) L.avisos.push_back("los pesos están en un disco que gira (HDD): cada token lee del disco y será varias veces más lento que en un SSD");
    // ---- video
    for (const auto& v : P.video) {
        if (v.programa) continue;
        if (static_cast<double>(v.propia) / mb >= R.video_propia_min_mb) {
            L.probar_video = true, L.video = v.nombre;
            L.avisos.push_back("tarjeta con " + perfil::gb(v.propia) + " propios (" + v.nombre + "): se puede encender desde la página; el motor la compara con el procesador y sólo la usa si gana");
            break;
        }
    }
    return L;
}

// docs/123: varias calidades de pesos para el mismo motor. El catálogo da, de cada una, la RAM fija desde la que conviene
// (ram_minima); se elige la que más pide de las que caben y están enteras en el disco. −1: la de siempre
struct Calidad {
    std::string nombre, indice, huella;
    int ram_minima = 0;
};
template <class Existe>
inline int elegir_calidad(const std::vector<Calidad>& v, int ram_mb, const Existe& existe) {
    int k = -1;
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i].ram_minima > 0 && v[i].ram_minima <= ram_mb && (k < 0 || v[i].ram_minima > v[static_cast<size_t>(k)].ram_minima) && existe(v[i].indice)) k = static_cast<int>(i);
    return k;
}

}  // namespace ng::plan
