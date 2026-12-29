// Nex Gen (Claude) — piezas/ram_elastica.hpp  (docs/123): cuántos expertos por capa guarda el motor, según la RAM libre AHORA.
// Sólo decide; la memoria la mueve el motor (mediciones/qwen4.cpp, al empezar una pasada o en reposo). El tamaño de la caché no
// cambia ningún bit de las salidas: sólo cuánto se lee del disco.
//
// Sea p lo que ocupa un hueco en todas las capas, L la RAM libre, B el suelo y A > B el techo.
//   L < B:            soltar ⌈(B − L)/p⌉ huecos (nunca por debajo del mínimo). Lo que falta se salda de una vez.
//   L ≥ A + 2p, en calma:  tomar ⌊(L − A)/(2p)⌋, con tope por paso.
//   B ≤ L < A + 2p:   nada.
// No oscila sola: tras tomar k huecos queda L' = L − k·p ≥ L − (L − A)/2 = (L + A)/2 ≥ A > B, así que tomar nunca provoca
// soltar. Y soltar deja L' < B + p < A (se exige A − B ≥ 2p), así que soltar nunca provoca tomar. Sólo otro programa la mueve.
//
// Con otros programas (medido el 2026-12-29): si falta RAM, el sistema manda a disco parte de TODOS los programas, y L sube sin
// que nadie haya devuelto nada. Quien mirase sólo L se quedaría con la RAM que los demás siguen necesitando. Por eso, tras soltar
// hasta C₀ huecos con los demás ocupando K₀ (memoria pedida, esté en RAM o en disco), sólo se vuelve a tomar lo devuelto de verdad:
//   C ≤ C₀ + ⌊(K₀ − K)/p⌋.
#pragma once
#include <algorithm>
#include <cmath>

namespace ng::piezas {

struct RamElastica {
    int minimo = 8, maximo = 256;
    double p_mb = 65;       // MB de un hueco en todas las capas
    double suelo_mb = 400;  // B
    double techo_mb = 640;  // A
    double calma_s = 10;    // sin haber soltado nada en este tiempo
    double cada_s = 1;      // entre dos subidas
    int tope_paso = 4;      // huecos por subida
    double t_baja = -1e18, t_sube = -1e18;
    int c0 = -1;     // C tras la última vez que se soltó (−1: nunca)
    double k0 = -1;  // lo que tenían pedido los demás entonces, en MB

    // el suelo es el 6 % de la RAM total, entre 400 y 1500 MB; el techo, un 3 % más (o dos huecos)
    void preparar(double total_mb, double p, int mn, int mx) {
        p_mb = p, minimo = mn, maximo = std::max(mn, mx);
        suelo_mb = std::clamp(0.06 * total_mb, 400.0, 1500.0);
        techo_mb = suelo_mb + std::max(2 * p, 0.03 * total_mb);
    }
    // huecos por capa que conviene tener, con C ahora, libre_mb de RAM libre y t en segundos; otros_mb = lo que tienen pedido los demás
    // programas, en RAM o en disco (−1: no se sabe)
    int decidir(int C, double libre_mb, double t, double otros_mb = -1) {
        if (!std::isfinite(libre_mb) || libre_mb < 0) return C;
        if (libre_mb < suelo_mb) {
            t_baja = t;
            const double k = std::ceil((suelo_mb - libre_mb) / p_mb);
            const int N = k >= C - minimo ? std::min(C, minimo) : C - static_cast<int>(k);
            if (c0 < 0 || N < C) c0 = N, k0 = otros_mb;
            return N;
        }
        if (C >= maximo || t - t_baja < calma_s || t - t_sube < cada_s) return C;
        int k = static_cast<int>(std::min<double>(tope_paso, std::floor((libre_mb - techo_mb) / (2 * p_mb))));
        if (c0 >= 0 && k0 >= 0 && otros_mb >= 0) k = std::min(k, c0 + static_cast<int>(std::min(1e6, std::floor(std::max(0.0, k0 - otros_mb) / p_mb))) - C);
        if (k <= 0) return C;
        t_sube = t;
        return std::min(maximo, C + k);
    }
};

}  // namespace ng::piezas
