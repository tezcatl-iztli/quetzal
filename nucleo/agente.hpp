// Nex Gen (Claude) — nucleo/agente.hpp  (docs/70: agente de equipo)
// Decide CÓMO arrancar el motor en el equipo donde está: si puede correr, con cuánta RAM, cómo repartirla y cuánto tardará.
//
// Qué es distinto de AetherSymplecta (aether_organism_bootstrap.hpp) y del gobernador de Gemini
// (nexgen_adaptive_hardware_governor.hpp), de donde viene la idea:
//   · ellos clasifican el equipo en niveles hechos a mano (Supervivencia / Estándar / Bestia, umbrales 4,5 GB, 8 núcleos,
//     24 GB…) y de cada nivel salen constantes puestas a ojo; el gobernador además SUPONE el disco (1500 MB/s por defecto)
//     y el ancho de banda de la RAM (por el número de núcleos). Aquí no hay niveles ni valores supuestos.
//   · el plan es el mínimo de un MODELO FÍSICO del token (docs/49, F53): lo que tarda es lo que cuestan sus bytes en el
//     disco, combinado con el cálculo:
//         T = sqrt(R² + C²),   R = (denso_sin_fijar + fallos(c)·experto) / BW_disco,   C = cálculo por token
//     con fallos(c) = f8·(c/8)^−β (ley de potencias de los 3 puntos medidos c = 8, 12, 16 de F53).
//   · el reparto de la RAM es la solución en forma cerrada de «igualar el valor marginal» (docs/49 §2.2): lo denso fijo
//     vale 1 byte de disco por MB de RAM y la caché de expertos ≤ 0,21, así que el óptimo es de esquina (caché en su
//     mínimo, el resto a lo denso, y lo que sobre a la caché). nucleo/agente.cpp lo comprueba por fuerza bruta.
//   · lo único no deducido es la reserva que se deja libre al sistema (512 MB, el umbral de «presión alta» de
//     HomeostaticPilot de Aether); se declara en `Politica` y no se disfraza de medida.
// Se compila SIN AVX2 (g++ sin -mavx2): tiene que poder correr, y decir «aquí no», en un equipo donde el motor daría
// «instrucción ilegal». Por eso sondeo.hpp lee XCR0 con ensamblador y fma_por_ns lleva su propio atributo de destino.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "sondeo.hpp"

namespace ng::agente {

// ----------------------------------------------------------------------------------------------- el modelo y el equipo
struct Modelo {
    std::string nombre;
    int capas = 40, expertos = 256, minimo = 8;  // 8 por capa: el tramo de una capa no puede echarse a sí mismo (docs/49)
    double experto_mb = 1.594;                   // un experto en el disco (q4e: 63,75 MB por hueco en las 40 capas)
    double fijo_mb = 817;                        // siempre en RAM y sin leerse: contenedor .q4c 540 + tabla de cabeza2 277
    double denso_mb = 0;                         // lo denso que se lee por token si nada está fijo; 0 = sin calibrar
    double fallos8 = 104.7, beta = 0.4435;       // fallos de caché por token generado con 8 por capa; exponente (F53: 8, 12, 16)
    double util_mb = 20000;                      // con más RAM que esto el modelo ya está entero: no sirve
    double disco_mb = 41621;                     // lo que ocupa en el disco (catálogo: 43 642 138 600 bytes)
    bool exige_avx2 = true;                      // el motor se compila con -mavx2 -mfma
    double calc_ref_s = 0, fma_ref = 0;          // cálculo por token medido en un equipo y suma de sus FMA/ns (0 = sin calibrar)
    double hueco_mb() const { return capas * experto_mb; }  // un hueco por capa, en todas las capas
    double base_mb() const { return minimo * hueco_mb() + fijo_mb + 64; }  // lo que exige repartir_ram (docs/49, 55, 51)
};

struct Maquina {
    Equipo E;                    // sondeo.hpp
    double bw_mbs = 0;           // MB/s del disco del modelo en bloques de 4 MB (lector.hpp), 0 = sin medir
    bool hdd = false;            // MEDIDO (lector.hpp), no lo que informa Windows
    double fma_ns = 0;           // suma de FMA/ns de los hilos de cálculo (sondeo.hpp: plan_fijacion), 0 = sin medir
    bool modelo_presente = true;
    double disco_libre_mb = 0;
};

struct Politica {
    double reserva_mb = 512;  // lo que se deja libre al sistema (HomeostaticPilot: «presión alta» < 512 MB). NO deducido.
};

// ----------------------------------------------------------------------------------------------- el modelo físico
inline double fallos(const Modelo& M, double c) { return M.fallos8 * std::pow(c / M.minimo, -M.beta); }
inline double calculo_s(const Modelo& M, const Maquina& m) {
    return (M.calc_ref_s > 0 && M.fma_ref > 0 && m.fma_ns > 0) ? M.calc_ref_s * M.fma_ref / m.fma_ns : 0.0;
}
// segundos por token con c huecos por capa y f MB de lo denso fijos; NaN si falta algo por calibrar
inline double tiempo_token(const Modelo& M, double bw_mbs, double calc_s, double c, double f) {
    if (M.denso_mb <= 0 || bw_mbs <= 0 || calc_s <= 0) return std::nan("");
    const double leer = std::max(0.0, M.denso_mb - f) + fallos(M, c) * M.experto_mb;
    const double R = leer / bw_mbs;
    return std::sqrt(R * R + calc_s * calc_s);
}

// MB que se leen del disco por token con c huecos por capa y f MB de lo denso fijos
inline double leer_mb(const Modelo& M, double c, double f) { return std::max(0.0, M.denso_mb - f) + fallos(M, c) * M.experto_mb; }

// El reparto óptimo de r MB: lo denso hasta tenerlo entero; después, la caché (esquina de la relajación continua, porque
// 1 MB de lo denso ahorra 1 MB de disco y 1 MB de caché ≤ 0,21). Un hueco es INDIVISIBLE: si a lo denso le falta poco
// para el hueco siguiente, quitarle unos MB a lo denso para ganarlo puede pagar (docs/70 §2: 0,5 ms en 1 de 202 casos);
// la integralidad se resuelve probando el hueco siguiente (T crece con los bytes leídos, así que no hace falta BW ni cálculo).
struct Reparto { int cache = 0; double fijo_mb = 0; };
inline Reparto repartir(const Modelo& M, double r_mb) {
    const double resto = r_mb - M.minimo * M.hueco_mb() - M.fijo_mb;
    const double tope = M.denso_mb > 0 ? M.denso_mb : 1e12;
    Reparto p;
    p.cache = M.minimo;
    p.fijo_mb = std::max(0.0, std::min(resto, tope));
    const double extra = resto - p.fijo_mb;
    if (extra > 0) p.cache = std::min(M.expertos, M.minimo + static_cast<int>(extra / M.hueco_mb()));
    if (M.denso_mb > 0 && extra > 0 && p.cache < M.expertos) {
        const int c1 = p.cache + 1;
        const double f1 = resto - (c1 - M.minimo) * M.hueco_mb();
        if (f1 >= 0 && leer_mb(M, c1, f1) < leer_mb(M, p.cache, p.fijo_mb)) p.cache = c1, p.fijo_mb = f1;
    }
    return p;
}

// ----------------------------------------------------------------------------------------------- el plan
struct Plan {
    bool corre = false;
    std::string equipo;
    std::vector<std::string> razones, avisos;
    double ram_mb = 0, fijo_mb = 0, s_token = std::nan("");
    int cache = 0;
    std::string opciones() const {
        char b[160];
        std::snprintf(b, sizeof b, "--ram %d --adelanto --pequenos", static_cast<int>(ram_mb));
        return b;
    }
};

inline std::string fmt(const char* f, double a = 0, double b = 0, double c = 0, double d = 0, double e = 0) {
    char s[400];
    std::snprintf(s, sizeof s, f, a, b, c, d, e);
    return s;
}

inline Plan planificar(const Maquina& m, const Modelo& M, const Politica& P = {}) {
    Plan p;
    p.equipo = describir(m.E);
    if (M.exige_avx2 && !m.E.avx2_usable()) {
        p.razones.push_back("NO CORRE: el motor se compila con AVX2+FMA y este equipo " +
                            std::string(m.E.avx2 && m.E.fma ? "no deja usar los registros YMM (el sistema no los guarda)" : "no los tiene") +
                            "; daría «instrucción ilegal». Hace falta una variante sin AVX2 del motor (no existe).");
        return p;
    }
    if (!m.modelo_presente && m.disco_libre_mb < M.disco_mb) {
        p.razones.push_back(fmt("NO CORRE: el modelo no está y el disco tiene %.0f MB libres; hacen falta %.0f MB para descargarlo.", m.disco_libre_mb, M.disco_mb));
        return p;
    }
    const double libre = m.E.ram_libre / 1048576.0, total = m.E.ram_total / 1048576.0;
    const double tope_libre = libre - P.reserva_mb;
    if (tope_libre < M.base_mb()) {
        if (total - P.reserva_mb < M.base_mb())
            p.razones.push_back(fmt("NO CORRE: con %.0f MB de RAM en total, menos la reserva de %.0f MB, quedan %.0f MB y el modelo exige al menos %.0f MB.",
                                    total, P.reserva_mb, total - P.reserva_mb, M.base_mb()));
        else
            p.razones.push_back(fmt("NO CORRE AHORA: hay %.0f MB libres; menos la reserva de %.0f MB quedan %.0f MB y el modelo exige al menos %.0f MB. Cierra programas.",
                                    libre, P.reserva_mb, std::max(0.0, tope_libre), M.base_mb()) +
                                fmt(" El equipo tiene %.0f MB en total; modelo y reserva suman %.0f, más lo que use el sistema.", total, M.base_mb() + P.reserva_mb));
        return p;
    }
    p.corre = true;
    p.ram_mb = std::floor(std::min(tope_libre, M.util_mb));
    const Reparto r = repartir(M, p.ram_mb);
    p.cache = r.cache, p.fijo_mb = r.fijo_mb;
    p.razones.push_back(fmt("--ram %.0f MB = min(libre %.0f − reserva %.0f, tope útil %.0f)", p.ram_mb, libre, P.reserva_mb, M.util_mb));
    if (M.denso_mb > 0)
        p.razones.push_back(fmt("reparto óptimo (valor marginal igual): caché de %.0f por capa + lo denso fijo %.0f MB", p.cache, p.fijo_mb));
    else
        p.razones.push_back("reparto: lo hace el motor (repartir_ram, mismo criterio); aquí no se evalúa porque falta calibrar el tamaño de lo denso");
    p.s_token = tiempo_token(M, m.bw_mbs, calculo_s(M, m), p.cache, p.fijo_mb);
    if (std::isnan(p.s_token)) {
        std::string falta;
        auto sumar = [&](bool cond, const char* t) { if (cond) falta += (falta.empty() ? "" : ", ") + std::string(t); };
        sumar(M.denso_mb <= 0, "lo denso del modelo");
        sumar(m.bw_mbs <= 0, "el disco (--medir-disco)");
        sumar(calculo_s(M, m) <= 0, "el cálculo de referencia");
        p.avisos.push_back("sin tiempo previsto: faltan por calibrar " + falta);
    } else if (p.cache > 16)
        p.avisos.push_back(fmt("caché de %.0f por capa: fuera de lo medido (8 a 16); el tiempo previsto es una extrapolación", p.cache));
    if (m.hdd) p.avisos.push_back("el disco del modelo gira: cada MB leído cuesta mucho más; conviene mover el modelo a un SSD");
    if (m.E.avx512_usable()) p.avisos.push_back("tiene AVX-512: el motor aún no lo usa (sin núcleos para él)");
    if (m.E.fisicos() > 0 && m.E.fisicos() <= 2) p.avisos.push_back(fmt("sólo %.0f núcleos físicos: el cálculo será lento", m.E.fisicos()));
    if (p.ram_mb < 1800) p.avisos.push_back(fmt("%.0f MB es poco: lo denso casi no cabe fijo y casi todo se lee del disco en cada token", p.ram_mb));
    return p;
}

// ----------------------------------------------------------------------------------------------- los modelos conocidos
// F53 (docs/49): configuración int16/q9 que se midió con 5 reparto distintos. denso_mb sale de A (un solo parámetro).
inline Modelo modelo_f53() {
    Modelo M;
    M.nombre = "Qwen4 q9 (docs/49, F53)";
    M.experto_mb = 1.27, M.fijo_mb = 0, M.denso_mb = 2435, M.util_mb = 15500;
    return M;
}
// La configuración oficial (docs/61, 65): denso y cálculo por calibrar con una corrida (el agente los apuntaría tras la primera).
inline Modelo modelo_oficial() {
    Modelo M;
    M.nombre = "Qwen4-35B-A3B 4 bits (--oficial)";
    return M;
}

}  // namespace ng::agente
