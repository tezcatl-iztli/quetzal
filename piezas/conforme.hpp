// Nex Gen (Claude) — piezas/conforme.hpp  (pieza desacoplable; docs/30 §5)
// Decidir cuándo responder y cuándo abstenerse con una garantía SIN supuestos sobre la distribución (sólo que los
// casos de calibración y el nuevo sean intercambiables: sacados igual de la misma fuente).
//
// (a) Cuantil conforme (predicción conforme partida; Vovk et al.; Angelopoulos y Bates 2021). Con n puntuaciones de
//     «no conformidad» s₁…s_n de calibración (mayor = peor; p. ej. −log p de la respuesta, o 1 − p del token), el umbral
//         q̂ = la ⌈(n+1)(1−α)⌉-ésima menor (∞ si ese índice pasa de n)
//     cumple P(s_{n+1} ≤ q̂) ≥ 1 − α; y, sin empates, ≤ 1 − α + 1/(n+1). Regla: responder si s ≤ q̂.
// (b) Control conforme del riesgo (Angelopoulos, Bates, Fisch, Lei, Schuster, ICLR 2024). Con pérdidas L_i(λ) ∈ [0, B]
//     no crecientes en λ (p. ej. λ = umbral de confianza para responder, L = 1 si responde mal), el
//         λ̂ = ínfimo { λ : n/(n+1)·R̂_n(λ) + B/(n+1) ≤ α },  R̂_n(λ) = (1/n) Σ L_i(λ)
//     cumple E[L_{n+1}(λ̂)] ≤ α. Con L = «respondió y estaba mal», controla la tasa de errores dichos; el precio es la
//     tasa de abstención, que se mide.
// Lo que NO hay: garantía caso a caso (es en media sobre los casos), ni con datos de otra fuente que la calibración.
// Hace falta un conjunto de calibración con la etiqueta «aceptable / no aceptable»: lo pone el usuario.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace ng::piezas {

// (a) el umbral q̂ para un nivel α ∈ (0, 1)
inline double umbral_conforme(std::vector<double> s, double alfa) {
    const long long n = static_cast<long long>(s.size());
    const long long k = static_cast<long long>(std::ceil((static_cast<double>(n) + 1.0) * (1.0 - alfa) - 1e-12));
    if (k > n || n == 0) return std::numeric_limits<double>::infinity();
    if (k < 1) return -std::numeric_limits<double>::infinity();
    std::nth_element(s.begin(), s.begin() + (k - 1), s.end());
    return s[static_cast<size_t>(k - 1)];
}

// (b) perdidas[i·L + j] = L_i(λ_j), con λ_0 < λ_1 < … y L_i no creciente en j; devuelve el índice j de λ̂, o L
// (ninguno basta: abstenerse siempre)
inline int lambda_conforme(const std::vector<double>& perdidas, int n, int L, double alfa, double B = 1.0) {
    for (int j = 0; j < L; ++j) {
        double r = 0;
        for (int i = 0; i < n; ++i) r += perdidas[static_cast<size_t>(i) * L + j];
        r /= std::max(1, n);
        if (static_cast<double>(n) / (n + 1.0) * r + B / (n + 1.0) <= alfa) return j;
    }
    return L;
}

}  // namespace ng::piezas
