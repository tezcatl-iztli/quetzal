// Nex Gen (Claude) — nucleo/freivalds.hpp  (docs/30 §1)
// Comprobación de Freivalds de un producto y = W·x (W: N × K) SOBRE LOS VALORES QUE SE USAN DE VERDAD: en el motor,
// los logits que recibe el muestreador (lm_head), no un recálculo aparte (el fallo del verificador de Gemini, docs/29).
//
// Matemática. Con r ∈ {±1}^N al azar y s = Wᵀr (precalculado una vez, K números), si y = Wx entonces rᵀy = sᵀx.
// Si un y_n está mal por δ, rᵀy − sᵀx = r_n·δ: con UN fallo la diferencia es exactamente |δ| (se detecta siempre que
// |δ| supere la tolerancia); con varios, se anulan con probabilidad ≤ 1/2 por vector → k vectores, ≤ 2^−k.
// En coma flotante y no es exactamente Wx: cada y_n lleva el redondeo de un producto escalar de longitud K. Cota de
// peor caso γ_K·Σ|w||x| sumada sobre N = 248 000 filas da una tolerancia inútil (decenas de logits). Se usa el modelo
// probabilístico (Higham y Mary, SIAM J. Sci. Comput. 2019): con errores de redondeo independientes de media 0,
// |err_n| ≲ λ·√K·u·Σ_k|w_nk x_k| con probabilidad ≥ 1 − 2·exp(−λ²(1−u)²/2); y Σ_n r_n·err_n, suma de N términos
// independientes de signo al azar, tiene desviación ≤ u·√K·√(Σ_n ‖w_n‖²‖x‖²) = u·√K·‖W‖_F·‖x‖ (Cauchy–Schwarz). La
// tolerancia es τ = λ·u·√(K+2)·‖W‖_F·‖x‖ (+2: la escala por bloque y la suma final del núcleo int8), λ = 8.
// Lo que garantiza: si salta, algo está mal (salvo una probabilidad del orden de e^−32 por comprobación bajo el
// modelo); si no salta, ningún logit cambió en más de ≈ 2τ (con un fallo) o con probabilidad ≥ 1 − 2^−k (con varios).
// Coste: s se acumula en la primera llamada (una pasada por W en double); después, por token, N sumas de ±z y K
// productos: ≈ 0,05 % del producto.
#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace ng {

struct Freivalds {
    int N = 0, K = 0, k = 2;
    uint64_t semilla = 0;
    double lambda = 8.0;
    std::vector<double> s;  // k × K
    double frob2 = 0;       // ‖W‖_F²
    std::vector<char> vista;
    int filas = 0;
    bool completo = false;
    // la comprobación en curso: rᵀy por token y vector
    std::vector<double> lhs;
    int T = 0;

    static uint64_t mezcla(uint64_t x) {
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    }
    // los k signos de la fila n: bit j del mismo hash (k ≤ 64)
    uint64_t signos(int n) const { return mezcla(semilla ^ (static_cast<uint64_t>(n) * 0xD1B54A32D192ED03ull)); }

    void iniciar(int N_, int K_, uint64_t semilla_, int k_ = 2) {
        N = N_, K = K_, k = k_ < 1 ? 1 : (k_ > 64 ? 64 : k_), semilla = semilla_;
        s.assign(static_cast<size_t>(k) * K, 0.0), frob2 = 0, vista.assign(N, 0), filas = 0, completo = false;
    }
    // fila n de W, con los valores que usa el núcleo (una vez por fila)
    void fila(int n, const float* w) {
        if (completo || n < 0 || n >= N || vista[n]) return;
        vista[n] = 1, ++filas;
        const uint64_t b = signos(n);
        double f = 0;
        for (int i = 0; i < K; ++i) f += static_cast<double>(w[i]) * w[i];
        frob2 += f;
        for (int j = 0; j < k; ++j) {
            double* sj = &s[static_cast<size_t>(j) * K];
            if ((b >> j) & 1)
                for (int i = 0; i < K; ++i) sj[i] -= w[i];
            else
                for (int i = 0; i < K; ++i) sj[i] += w[i];
        }
        if (filas == N) completo = true;
    }
    void empezar(int T_) { T = T_, lhs.assign(static_cast<size_t>(T) * k, 0.0); }
    // salidas y de las filas n0…n0+n−1 de los T tokens (z[t·ldz + i])
    void salidas(int n0, int n, const float* z, int ldz) {
        for (int i = 0; i < n; ++i) {
            const uint64_t b = signos(n0 + i);
            for (int t = 0; t < T; ++t) {
                const double v = z[static_cast<size_t>(t) * ldz + i];
                double* l = &lhs[static_cast<size_t>(t) * k];
                for (int j = 0; j < k; ++j) l[j] += ((b >> j) & 1) ? -v : v;
            }
        }
    }
    struct Veredicto {
        bool comprobado = false, ok = true;
        double desvio = 0, tolerancia = 0;  // los de la peor razón desvío/tolerancia
        double razon = 0;
    };
    // compara rᵀy con sᵀx para los T tokens (x: T × K)
    Veredicto cerrar(const float* x) const {
        Veredicto v;
        if (!completo) return v;
        v.comprobado = true;
        constexpr double u = 5.9604644775390625e-8;  // 2^−24
        for (int t = 0; t < T; ++t) {
            const float* xt = x + static_cast<size_t>(t) * K;
            double nx = 0;
            for (int i = 0; i < K; ++i) nx += static_cast<double>(xt[i]) * xt[i];
            const double tol0 = lambda * u * std::sqrt(static_cast<double>(K) + 2.0) * std::sqrt(frob2 * nx);
            for (int j = 0; j < k; ++j) {
                const double* sj = &s[static_cast<size_t>(j) * K];
                double r = 0;
                for (int i = 0; i < K; ++i) r += sj[i] * xt[i];
                const double l = lhs[static_cast<size_t>(t) * k + j];
                // Inf/NaN (un bit de exponente o de signo cambiado) no pueden pasar: d > tol es falso con Inf o NaN
                // (nota de Gemini 2026-12-08 §1); un x no finito también cuenta como fallo
                const bool fin = std::isfinite(l) && std::isfinite(r) && std::isfinite(tol0);
                const double d = fin ? std::fabs(l - r) : std::numeric_limits<double>::infinity(),
                             tol = fin ? tol0 + 1e-12 * (std::fabs(l) + std::fabs(r)) : tol0;
                const double q = fin ? d / tol : std::numeric_limits<double>::infinity();
                if (q > v.razon) v.razon = q, v.desvio = d, v.tolerancia = tol;
                if (!fin || !(d <= tol)) v.ok = false;
            }
        }
        if (v.razon == 0 && T > 0) v.tolerancia = lambda * u;  // nada que comparar con peso
        return v;
    }
};

}  // namespace ng
