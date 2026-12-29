// Nex Gen (Claude) — nucleo/certificado.hpp
// Certificado de la decisión (docs/32 §4; F6 de docs/31; versión 2 en docs/33 §1): el token elegido (argmax de los
// logits z = W·x de lm_head) es el MISMO que daría la aritmética exacta sobre los pesos guardados y el x dado. Lo que se
// certifica es el redondeo del producto; que el producto no tenga fallos lo comprueba Freivalds (nucleo/freivalds.hpp):
// son complementarios.
//
// Cota de redondeo, determinista (Higham, «Accuracy and Stability of Numerical Algorithms», §3.1): una suma de
// productos en coma flotante en la que cada término pasa por a lo sumo d redondeos cumple
//     |ẑ_i − z_i| ≤ γ_d · Σ_j |w_ij|·|x_j|,   γ_d = d·u/(1 − d·u),  u = 2⁻²⁴.
// La profundidad d sale del núcleo de nucleo/qwen4.hpp (no de K): con int8 por bloques de 64 y ≤ 4 tokens
// (fila_i8: 4 FMA por carril, s0 + s1, una FMA con la escala por bloque encadenada en los B = K/64 bloques, y la suma
// horizontal de 8 carriles) d = 4 + 1 + B + 3 = B + 8 (40 con K = 2048, en vez de 2048). Con más tokens el peso se pasa
// a float (1 redondeo) y la cadena es de K/8 por carril: d = K/8 + 4.
//
// Versión 2 (docs/33 §1): dos niveles, el primero con UN número por fila y fuera del producto.
//   0. Por fila se guardan ‖w_i‖₁ y ‖w_i‖₂ (redondeadas hacia arriba), calculadas una vez (2 floats por fila, 2 MB con
//      el Qwen4; la versión 1 guardaba 32 por fila, 32 MB, y hacía una cadena de 32 sumas por fila y token). Por Hölder
//          Σ_j |w_ij||x_j| ≤ min(‖w_i‖₁·‖x‖_∞, ‖w_i‖₂·‖x‖₂) =: a_i,
//      y β_i = γ_d·a_i. Con los N logits ya calculados, dos pasadas vectorizadas (4 filas en double por instrucción):
//      L* = máx_i (ẑ_i − β_i) y las candidatas, ẑ_i + β_i ≥ L*. La mejor siempre es candidata.
//   1. Cota EXACTA (Σ_j |w_ij||x_j| en double) sólo para las candidatas, con la fila pedida a quien llama (en el motor,
//      una lectura de 2 KB por fila): certificado si ninguna rival cumple ẑ_i + β*_i ≥ ẑ_mejor − β*_mejor.
// Además, para la mejor y la segunda (por ẑ) se calcula el valor de referencia en double: el error real frente a la
// cota (cuánto sobra a la cota, medido).
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

namespace ng {

struct Certificado {
    int N = 0, K = 0;
    bool listo = false;            // normas calculadas para todas las filas
    std::vector<float> n1, n2;     // ‖w_i‖₁ y ‖w_i‖₂, hacia arriba
    std::vector<char> hecha;       // filas con sus normas (la primera vez llegan por trozos)
    size_t max_candidatas = 4096;  // más candidatas que esto: no se certifica (desbordado)

    struct Veredicto {
        bool comprobado = false, certificado = false, desbordado = false;
        int mejor = -1, segunda = -1;
        int rivales_baratos = 0;   // candidatas (≠ mejor) que el nivel 0 no descarta
        int rivales = 0;           // las que tampoco descarta la cota exacta
        double margen = 0;         // ẑ_mejor − ẑ_segunda
        double cota0_mejor = 0;    // β (nivel 0) de la mejor: cuánto más floja que la exacta
        double cota_mejor = 0, cota_segunda = 0;      // β* (exacta) de las dos
        double error_mejor = 0, error_segunda = 0;    // |ẑ − z_ref| con z_ref en double
        int d = 0;
    };

    void iniciar(int n, int k) {
        N = n, K = k, listo = false;
        n1.assign(N, 0.f), n2.assign(N, 0.f);
        hecha.assign(N, 0);
    }
    static double gamma(int d) {
        const double u = std::ldexp(1.0, -24);
        return d * u / (1 - d * u);
    }

    // ---- normas de las filas f0…f0+n−1 (sólo las que falten); la primera pasada de cabeza las va dando por trozos
    // int8 por bloques de 64: w = q·esc. Σ|q| y Σq² de cada bloque en enteros (exactos), la suma con las escalas en
    // double y el resultado hacia arriba (×(1 + 10⁻⁶) antes de pasar a float: cubre ese redondeo y el de la raíz).
    // Σq² con q a 16 bits y madd (exacto también con q = −128: |−128| en int8 es −128 y maddubs daba −16 384; nota de
    // Gemini 2026-12-08 §2; nuestro cuantizador recorta a ±127 y el lm_head real no tiene ningún −128). K debe ser
    // múltiplo de 64: si no, ninguna fila queda hecha y no se certifica.
    void normas_i8(int f0, int n, const int8_t* q, const float* esc) {
        if (K % 64 != 0) return;
        const int B = K / 64;
        const __m256i cero = _mm256_setzero_si256();
        for (int j = 0; j < n; ++j) {
            const int f = f0 + j;
            if (hecha[f]) continue;
            const int8_t* qf = q + static_cast<size_t>(j) * K;
            const float* ef = esc + static_cast<size_t>(j) * B;
            double s1 = 0, s2 = 0;
            for (int b = 0; b < B; ++b) {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qf + 64 * b)),
                              v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qf + 64 * b + 32));
                const __m256i a0 = _mm256_abs_epi8(v0), a1 = _mm256_abs_epi8(v1);
                // Σ|q|: sad contra 0 (4 sumas de 64 bits por registro); |−128| = 0x80 = 128 sin signo: exacto
                const __m256i sa = _mm256_add_epi64(_mm256_sad_epu8(a0, cero), _mm256_sad_epu8(a1, cero));
                // Σq²: q a int16 y madd (q·q por pares ≤ 2·128² = 32 768, en int32 sin problema)
                auto cuad = [](__m256i v) {
                    const __m256i lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)), hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1));
                    return _mm256_add_epi32(_mm256_madd_epi16(lo, lo), _mm256_madd_epi16(hi, hi));
                };
                const __m256i sc = _mm256_add_epi32(cuad(v0), cuad(v1));
                alignas(32) int64_t ta[4];
                alignas(32) int32_t tc[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(ta), sa);
                _mm256_store_si256(reinterpret_cast<__m256i*>(tc), sc);
                const int64_t A = ta[0] + ta[1] + ta[2] + ta[3];
                int64_t C = 0;
                for (int i = 0; i < 8; ++i) C += tc[i];
                const double e = std::fabs(static_cast<double>(ef[b]));
                s1 += static_cast<double>(A) * e, s2 += static_cast<double>(C) * e * e;
            }
            n1[f] = static_cast<float>(s1 * (1 + 1e-6)), n2[f] = static_cast<float>(std::sqrt(s2) * (1 + 1e-6));
            hecha[f] = 1;
        }
    }
    void normas_f32(int f0, int n, const float* w) {  // w: n × K en float (bf16 pasado a float: exacto)
        for (int j = 0; j < n; ++j) {
            const int f = f0 + j;
            if (hecha[f]) continue;
            const float* wf = w + static_cast<size_t>(j) * K;
            double s1 = 0, s2 = 0;
            for (int i = 0; i < K; ++i) s1 += std::fabs(wf[i]), s2 += static_cast<double>(wf[i]) * wf[i];
            n1[f] = static_cast<float>(s1 * (1 + 1e-6)), n2[f] = static_cast<float>(std::sqrt(s2) * (1 + 1e-6));
            hecha[f] = 1;
        }
    }

    // ---- docs/34 §2: las cotas de TODAS las filas (nivel 0, β_i = γ_d·min(‖w_i‖₁‖x‖_∞, ‖w_i‖₂‖x‖₂), las mismas de
    // decidir) y la exacta de una fila (γ_d·Σ|w_ij||x_j| en double), para el certificado del muestreo
    bool cotas0(const float* x, int d, double* beta) const {
        if (!std::all_of(hecha.begin(), hecha.end(), [](char c) { return c != 0; }) || N == 0) return false;
        double xi = 0, x2 = 0;
        for (int j = 0; j < K; ++j) xi = std::max(xi, std::fabs(static_cast<double>(x[j]))), x2 += static_cast<double>(x[j]) * x[j];
        x2 = std::sqrt(x2) * (1 + 1e-12);
        const double g = gamma(d) * (1 + 1e-6), c1 = g * xi, c2 = g * x2;
        for (int i = 0; i < N; ++i) beta[i] = std::min(static_cast<double>(n1[i]) * c1, static_cast<double>(n2[i]) * c2);
        return true;
    }
    double cota_exacta(const double* w, const float* x, int d, double* ref = nullptr) const {
        double a = 0, r = 0;
        for (int j = 0; j < K; ++j) a += std::fabs(w[j]) * std::fabs(static_cast<double>(x[j])), r += w[j] * static_cast<double>(x[j]);
        if (ref) *ref = r;
        return gamma(d) * (1 + 1e-6) * a;
    }

    // ---- la decisión: z = los N logits calculados (ẑ) de la fila x, d = profundidad del núcleo; fila(f, w) da la
    // fila f en double (exacta: int8·escala cabe en double; bf16 también). La mejor es la primera con el ẑ máximo,
    // como el núcleo.
    Veredicto decidir(const float* z, const float* x, int d, const std::function<bool(int, double*)>& fila) {
        Veredicto V;
        V.d = d;
        listo = std::all_of(hecha.begin(), hecha.end(), [](char c) { return c != 0; });
        if (!listo || N == 0) return V;
        // ‖x‖_∞ y ‖x‖₂, hacia arriba
        double xi = 0, x2 = 0;
        for (int j = 0; j < K; ++j) xi = std::max(xi, std::fabs(static_cast<double>(x[j]))), x2 += static_cast<double>(x[j]) * x[j];
        // Inf/NaN en x, en un logit o en una norma: no se certifica (con NaN las comparaciones son falsas y el
        // certificado salía «true» sin rivales; nota de Gemini 2026-12-08 §2)
        if (!std::isfinite(x2)) return V;
        for (int k = 0; k < N; ++k)
            if (!std::isfinite(z[k]) || !std::isfinite(n1[k]) || !std::isfinite(n2[k])) return V;
        x2 = std::sqrt(x2) * (1 + 1e-12);
        const double g = gamma(d) * (1 + 1e-6);  // el 1e-6 cubre el redondeo de calcular la propia cota
        const double c1 = g * xi, c2 = g * x2;
        // pasada 1: ẑ máximo y L* = máx (ẑ − β)
        const __m256d C1 = _mm256_set1_pd(c1), C2 = _mm256_set1_pd(c2);
        __m256d zmx = _mm256_set1_pd(-std::numeric_limits<double>::infinity()), lmx = zmx;
        auto beta4 = [&](int i) {
            const __m256d a = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(&n1[i])), C1), b = _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(&n2[i])), C2);
            return _mm256_min_pd(a, b);
        };
        int i = 0;
        for (; i + 4 <= N; i += 4) {
            const __m256d zz = _mm256_cvtps_pd(_mm_loadu_ps(z + i));
            zmx = _mm256_max_pd(zmx, zz), lmx = _mm256_max_pd(lmx, _mm256_sub_pd(zz, beta4(i)));
        }
        alignas(32) double tz[4], tl[4];
        _mm256_store_pd(tz, zmx), _mm256_store_pd(tl, lmx);
        double zmax = std::max(std::max(tz[0], tz[1]), std::max(tz[2], tz[3])), Lstar = std::max(std::max(tl[0], tl[1]), std::max(tl[2], tl[3]));
        auto beta1 = [&](int k) { return std::min(static_cast<double>(n1[k]) * c1, static_cast<double>(n2[k]) * c2); };
        for (int k = i; k < N; ++k) zmax = std::max(zmax, static_cast<double>(z[k])), Lstar = std::max(Lstar, z[k] - beta1(k));
        // pasada 2: candidatas (ẑ + β ≥ L*), la mejor (primera con ẑ = máx) y la segunda por ẑ
        std::vector<int> cand;
        const __m256d LS = _mm256_set1_pd(Lstar), ZM = _mm256_set1_pd(zmax);
        __m256d smx = _mm256_set1_pd(-std::numeric_limits<double>::infinity());  // máx de ẑ < zmax
        int mejor = -1, empatadas = 0, segunda_empate = -1;
        auto mirar1 = [&](int k) {
            const double zk = z[k];
            if (zk + beta1(k) >= Lstar) cand.push_back(k);
            if (zk == zmax) {
                if (mejor < 0) mejor = k;
                else if (segunda_empate < 0) segunda_empate = k;
                ++empatadas;
            }
        };
        for (i = 0; i + 4 <= N; i += 4) {
            const __m256d zz = _mm256_cvtps_pd(_mm_loadu_ps(z + i));
            const int mc = _mm256_movemask_pd(_mm256_cmp_pd(_mm256_add_pd(zz, beta4(i)), LS, _CMP_GE_OQ));
            const int me = _mm256_movemask_pd(_mm256_cmp_pd(zz, ZM, _CMP_EQ_OQ));
            smx = _mm256_max_pd(smx, _mm256_blendv_pd(zz, _mm256_set1_pd(-std::numeric_limits<double>::infinity()), _mm256_cmp_pd(zz, ZM, _CMP_EQ_OQ)));
            if (!(mc | me)) continue;
            for (int k = 0; k < 4; ++k) {
                if (mc >> k & 1) cand.push_back(i + k);
                if (me >> k & 1) {
                    if (mejor < 0) mejor = i + k;
                    else if (segunda_empate < 0) segunda_empate = i + k;
                    ++empatadas;
                }
            }
        }
        for (int k = i; k < N; ++k) {
            mirar1(k);
            if (z[k] != zmax) {
                alignas(32) double t[4];
                _mm256_store_pd(t, smx);
                t[0] = std::max(t[0], static_cast<double>(z[k]));
                smx = _mm256_load_pd(t);
            }
        }
        if (mejor < 0) return V;
        int segunda = segunda_empate;
        double segz = zmax;
        if (segunda < 0) {  // sin empate: la primera con el ẑ máximo de las demás
            alignas(32) double t[4];
            _mm256_store_pd(t, smx);
            segz = std::max(std::max(t[0], t[1]), std::max(t[2], t[3]));
            for (int k = 0; k < N; ++k)
                if (z[k] == segz) { segunda = k; break; }
        }
        V.comprobado = true, V.mejor = mejor, V.segunda = segunda, V.margen = zmax - segz;
        V.cota0_mejor = beta1(mejor);
        V.rivales_baratos = static_cast<int>(cand.size()) - 1;
        if (cand.size() > max_candidatas) { V.desbordado = true; return V; }
        // nivel 1: cota exacta y referencia en double de las candidatas (y de la segunda, para medir)
        std::vector<double> w(K);
        auto exacta = [&](int f, double& cota, double& ref) {
            if (!fila(f, w.data())) return false;
            double a = 0, r = 0;
            for (int j = 0; j < K; ++j) a += std::fabs(w[j]) * std::fabs(static_cast<double>(x[j])), r += w[j] * static_cast<double>(x[j]);
            cota = g * a, ref = r;
            return true;
        };
        double cb = 0, rb = 0;
        if (!exacta(mejor, cb, rb)) { V.desbordado = true; return V; }
        V.cota_mejor = cb, V.error_mejor = std::fabs(zmax - rb);
        const double umbral = zmax - cb;
        int rivales = 0;
        bool segunda_vista = false;
        for (int f : cand) {
            if (f == mejor) continue;
            double ci = 0, ri = 0;
            if (!exacta(f, ci, ri)) { V.desbordado = true; return V; }
            if (z[f] + ci >= umbral) ++rivales;
            if (f == segunda) V.cota_segunda = ci, V.error_segunda = std::fabs(z[f] - ri), segunda_vista = true;
        }
        if (!segunda_vista && segunda >= 0) {
            double ci = 0, ri = 0;
            if (exacta(segunda, ci, ri)) V.cota_segunda = ci, V.error_segunda = std::fabs(z[segunda] - ri);
        }
        V.rivales = rivales;
        V.certificado = rivales == 0;
        return V;
    }
};

}  // namespace ng
