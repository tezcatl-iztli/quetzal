// Nex Gen (Claude) — piezas/covarianza.hpp  (docs/44)
// Dos resultados de matrices aleatorias para covarianzas estimadas con pocas muestras (n claves de dimensión p):
//   · borde de Marchenko–Pastur: con covarianza σ²I, los valores propios de la muestra llenan [σ²(1−√c)², σ²(1+√c)²],
//     c = p/n. σ² se ajusta al grueso (media de los que quedan por debajo del borde, iterando); lo de encima es estructura.
//   · contracción no lineal analítica de Ledoit y Wolf (Annals of Statistics, 2020), para p ≤ n:
//       d̃_i = λ_i / [(π c λ_i f̃(λ_i))² + (1 − c − π c λ_i Hf̃(λ_i))²],
//     f̃ = densidad de los valores propios con el núcleo de Epanechnikov de ancho h·λ_j (h = n^(−1/3)), Hf̃ su transformada
//     de Hilbert (cerrada para ese núcleo). Estima de forma consistente los valores propios que minimizan la pérdida de
//     Frobenius entre las matrices con los mismos vectores propios que la muestra: invierte la ley de Marchenko–Pastur.
// Los valores propios van en orden creciente (como piezas/simetrica.hpp).
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace ng::piezas {

// borde superior de MP; s2 = σ² ajustada; picos = cuántos quedan por encima
inline double borde_marchenko_pastur(const std::vector<double>& val, int p, long long n, double& s2, int& picos) {
    const double c = static_cast<double>(p) / static_cast<double>(n), f = (1 + std::sqrt(c)) * (1 + std::sqrt(c));
    s2 = 0;
    for (double x : val) s2 += x / static_cast<double>(val.size());
    int prev = -1;
    for (int it = 0; it < 200; ++it) {
        double s = 0;
        int k = 0;
        for (double x : val)
            if (x <= s2 * f) s += x, ++k;
        if (k == 0 || k == prev) break;
        prev = k, s2 = s / k;
    }
    picos = static_cast<int>(std::count_if(val.begin(), val.end(), [&](double x) { return x > s2 * f; }));
    return s2 * f;
}

// valores propios contraídos (mismo orden); requiere p ≤ n
inline std::vector<double> contraccion_ledoit_wolf(const std::vector<double>& val, long long n) {
    const int p = static_cast<int>(val.size());
    const double c = static_cast<double>(p) / static_cast<double>(n), h = std::pow(static_cast<double>(n), -1.0 / 3);
    const double PI_ = 3.14159265358979323846, r5 = std::sqrt(5.0);
    std::vector<double> lam(val), d(p);
    const double piso = 1e-12 * std::max(1e-300, *std::max_element(lam.begin(), lam.end()));
    for (double& x : lam) x = std::max(x, piso);
    for (int i = 0; i < p; ++i) {
        double f = 0, hf = 0;
        for (int j = 0; j < p; ++j) {
            const double H = h * lam[j], x = (lam[i] - lam[j]) / H;
            f += std::max(1 - x * x / 5, 0.0) / H;
            double t = -3.0 / (10 * PI_) * x;
            if (std::fabs(std::fabs(x) - r5) > 1e-12) t += 3.0 / (4 * r5 * PI_) * (1 - x * x / 5) * std::log(std::fabs((r5 - x) / (r5 + x)));
            hf += t / H;
        }
        f *= 3.0 / (4 * r5) / p, hf /= p;
        const double a = PI_ * c * lam[i] * f, b = 1 - c - PI_ * c * lam[i] * hf;
        d[i] = lam[i] / (a * a + b * b);
    }
    return d;
}

}  // namespace ng::piezas
