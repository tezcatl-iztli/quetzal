// Yóllotl Quetzalcoatl (Claude) — nucleo/motor/calculo.hpp  (docs/112: el núcleo separado del modelo)
// Lo que no depende de ningún modelo: el reparto en hilos, los productos de matrices (float, bf16, int8, 9 niveles,
// 4 bits), las activaciones y los productos de la atención con AVX2. Antes eran las líneas 116–460 de nucleo/qwen4.hpp;
// se movieron sin cambiar ninguna operación ni su orden (mismas huellas). Los productos sobre la dimensión de cabeza son
// plantillas sobre esa dimensión: el modelo dice cuánto vale (Qwen4: punto_hd = punto_n<256>).
#pragma once
#include "../mates.hpp"  // docs/128: mismos bits en Windows y Linux
#include <immintrin.h>
#ifdef __linux__
#include <sched.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "../certificado.hpp"
#include "../freivalds.hpp"
#include "../hilos.hpp"
#include "../nxlm2.hpp"  // bf16_a_float (antes llegaba sólo porque qwen4.hpp lo incluía antes; visto con banco_qkv)
#include "../q4.hpp"
#include "../q4e.hpp"
#include "../q9.hpp"

namespace ng::calculo {

// docs/114: los hilos de cálculo se ajustan al equipo: los núcleos FÍSICOS de la clase más rápida (en un híbrido, los de
// rendimiento; los hilos lógicos de un mismo núcleo van a media velocidad, docs/24 §5), hasta 64. NG_HILOS=n lo fija a mano.
// Los bits no dependen de cuántos son (pruebas/huellas_hilos.ps1: 1, 2, 3, 4, 6, 8 y 16 hilos, misma huella); en este
// equipo (4 núcleos) sale 4, como antes. Más hilos que núcleos NO: con la espera activa de la piscina va varias veces más lento.
inline int hilos_calculo() {
    static const int h = [] {
        if (const char* e = std::getenv("NG_HILOS")) { const int v = std::atoi(e); if (v >= 1 && v <= 64) return v; }
        const Equipo E = sondear();
        int n = 0;
        for (const auto& k : E.nucleos) n += k.eficiencia == E.nucleos.front().eficiencia;
#ifdef __linux__  // docs/130: no más hilos que núcleos deja usar el sistema (taskset, contenedores): de sobra, la espera activa los frena
        if (cpu_set_t c; sched_getaffinity(0, sizeof c, &c) == 0) n = std::min(n, std::max(1, CPU_COUNT(&c)));
#endif
        return n >= 1 ? std::min(n, 64) : 4;
    }();
    return h;
}

// reparto de [0, n) en tramos seguidos, con la piscina persistente de nucleo/hilos.hpp (antes: hilos nuevos en cada
// llamada; con un token son ~1 000 llamadas por token). Mismo reparto que antes: mismos resultados. No anidar.
// docs/52 (perfil): llamadas a para() y segundos dentro (sólo los cuenta el hilo que llama, con g_perfil_para puesto)
inline bool g_perfil_para = false;
inline uint64_t g_para_llamadas = 0;
inline double g_para_s = 0;
inline void para(int n, const std::function<void(int, int)>& f) {
    const int h = std::min(hilos_calculo(), std::max(1, n));
    if (h == 1) { f(0, n); return; }
    const auto t0 = g_perfil_para ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    piscina().ejecutar(h, [&](int th, int nt) {
        const int a = static_cast<int>(static_cast<int64_t>(n) * th / nt), b = static_cast<int>(static_cast<int64_t>(n) * (th + 1) / nt);
        f(a, b);
    });
    if (g_perfil_para) ++g_para_llamadas, g_para_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

inline float hsuma(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}

// docs/101: --atencion-simd: los productos de la atención completa con AVX2 (4 acumuladores de 8, FMA). Sin la opción, la
// suma número a número de siempre (el compilador no la vectoriza sin -ffast-math). Otro orden de suma → otra huella;
// apagado por defecto. Con --kv8 la escala de cada grupo multiplica la suma del grupo (una vez, no por número).
inline bool atencion_simd = false;
inline __m256 i8_a_ps(const int8_t* q) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q)))); }
template <int HD>
inline float punto_n(const float* a, const float* b) {  // Σ a·b sobre HD (múltiplo de 32)
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < HD; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    return hsuma(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
}
template <int HD>
inline float punto_n_q8(const float* a, const int8_t* q, const float* esc, int G) {  // Σ_g esc_g · Σ a·q (G múltiplo de 32)
    float s = 0;
    for (int g0 = 0; g0 < HD; g0 += G) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for (int i = g0; i < g0 + G; i += 32) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), i8_a_ps(q + i), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), i8_a_ps(q + i + 8), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), i8_a_ps(q + i + 16), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), i8_a_ps(q + i + 24), s3);
        }
        s += esc[g0 / G] * hsuma(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    }
    return s;
}
template <int HD>
inline void sumar_n(float* o, float p, const float* v) {  // o += p·v sobre HD
    const __m256 pp = _mm256_set1_ps(p);
    for (int i = 0; i < HD; i += 8) _mm256_storeu_ps(o + i, _mm256_fmadd_ps(pp, _mm256_loadu_ps(v + i), _mm256_loadu_ps(o + i)));
}
template <int HD>
inline void sumar_n_q8(float* o, float p, const int8_t* q, const float* esc, int G) {  // o += p·esc_g·q
    for (int g0 = 0; g0 < HD; g0 += G) {
        const __m256 pe = _mm256_set1_ps(p * esc[g0 / G]);
        for (int i = g0; i < g0 + G; i += 8) _mm256_storeu_ps(o + i, _mm256_fmadd_ps(pe, i8_a_ps(q + i), _mm256_loadu_ps(o + i)));
    }
}

// 8 pesos → float: de float, o de bf16 (exacto: bf16 son los 16 bits altos de un float)
inline __m256 carga8(const float* p) { return _mm256_loadu_ps(p); }
inline __m256 carga8(const uint16_t* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

// filas n0…n1 − 1 de Y = X·Wᵀ; Wf apunta a la fila n0. Con W en bf16 el resultado es el mismo bit a bit que con W en
// float (mismas operaciones en el mismo orden).
template <typename Wt>
inline void matmul_bloque(const float* X, int T, int K, const Wt* Wf, int n0, int n1, int N, float* Y) {
    const auto W = [&](int n) { return Wf + static_cast<size_t>(n - n0) * K; };
    {
        {
            int t = 0;
            for (; t + 4 <= T; t += 4) {
                const float *x0 = X + static_cast<size_t>(t) * K, *x1 = x0 + K, *x2 = x1 + K, *x3 = x2 + K;
                int n = n0;
                for (; n + 2 <= n1; n += 2) {
                    const Wt *w0 = W(n), *w1 = w0 + K;
                    __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00;
                    for (int k = 0; k < K; k += 8) {
                        const __m256 u = carga8(w0 + k), v = carga8(w1 + k);
                        __m256 x = _mm256_loadu_ps(x0 + k);
                        a00 = _mm256_fmadd_ps(x, u, a00), a01 = _mm256_fmadd_ps(x, v, a01);
                        x = _mm256_loadu_ps(x1 + k);
                        a10 = _mm256_fmadd_ps(x, u, a10), a11 = _mm256_fmadd_ps(x, v, a11);
                        x = _mm256_loadu_ps(x2 + k);
                        a20 = _mm256_fmadd_ps(x, u, a20), a21 = _mm256_fmadd_ps(x, v, a21);
                        x = _mm256_loadu_ps(x3 + k);
                        a30 = _mm256_fmadd_ps(x, u, a30), a31 = _mm256_fmadd_ps(x, v, a31);
                    }
                    float* y = Y + static_cast<size_t>(t) * N + n;
                    y[0] = hsuma(a00), y[1] = hsuma(a01), y[N] = hsuma(a10), y[N + 1] = hsuma(a11);
                    y[2 * N] = hsuma(a20), y[2 * N + 1] = hsuma(a21), y[3 * N] = hsuma(a30), y[3 * N + 1] = hsuma(a31);
                }
                for (; n < n1; ++n) {
                    const Wt* w0 = W(n);
                    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                    for (int k = 0; k < K; k += 8) {
                        const __m256 u = carga8(w0 + k);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), u, a0), a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k), u, a1);
                        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k), u, a2), a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k), u, a3);
                    }
                    float* y = Y + static_cast<size_t>(t) * N + n;
                    y[0] = hsuma(a0), y[N] = hsuma(a1), y[2 * N] = hsuma(a2), y[3 * N] = hsuma(a3);
                }
            }
            for (; t < T; ++t) {
                const float* x0 = X + static_cast<size_t>(t) * K;
                for (int n = n0; n < n1; ++n) {
                    const Wt* w0 = W(n);
                    __m256 a = _mm256_setzero_ps(), c = a;
                    int k = 0;
                    for (; k + 16 <= K; k += 16)
                        a = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), carga8(w0 + k), a),
                        c = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k + 8), carga8(w0 + k + 8), c);
                    for (; k < K; k += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), carga8(w0 + k), a);
                    Y[static_cast<size_t>(t) * N + n] = hsuma(_mm256_add_ps(a, c));
                }
            }
        }
    }
}

// Y[t][n] = Σ_k X[t][k]·W[n][k]   (X: T×K, W: N×K por filas, Y: T×N; K múltiplo de 8)
inline void matmul(const float* X, int T, int K, const float* W, int N, float* Y) {
    para((N + 15) / 16, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            const int n0 = b * 16, n1 = std::min(N, n0 + 16);
            matmul_bloque(X, T, K, W + static_cast<size_t>(n0) * K, n0, n1, N, Y);
        }
    });
}
// W en int8 por bloques de 64 (q: N×K; esc: una escala por bloque, N·K/64, en el orden de q): w = q·esc. Con pocos
// tokens, producto directo (por bloque: 8 FMA en float sobre q pasados a float, y una FMA con la escala); con muchos,
// cada bloque de 16 filas se pasa a float una vez y se usa el núcleo de siempre (docs/18).
// Una fila int8 contra NT ≤ 4 tokens: cada bloque de 64 se pasa a float UNA vez y se aplica a los NT (docs/19, opción 3;
// antes se pasaba una vez por token). Mismo orden de operaciones por token (s0: pesos 0–7, 16–23…; s1: 8–15, 24–31…):
// mismos bits que la versión de un token, con cualquier agrupación.
template <int NT>
inline void fila_i8(const int8_t* q, const float* e, int B, const float* X, int K, float* y, size_t ldy) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int k = 0; k < B; ++k) {
        __m256 w[8];
        const int8_t* qb = q + 64 * k;
        for (int i = 0; i < 4; ++i) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb + 16 * i));
            w[2 * i] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
            w[2 * i + 1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v, 8)));
        }
        const __m256 es = _mm256_set1_ps(e[k]);
        for (int t = 0; t < NT; ++t) {
            const float* xb = X + static_cast<size_t>(t) * K + 64 * k;
            __m256 s0 = _mm256_setzero_ps(), s1 = s0;
            for (int i = 0; i < 4; ++i) {
                s0 = _mm256_fmadd_ps(w[2 * i], _mm256_loadu_ps(xb + 16 * i), s0);
                s1 = _mm256_fmadd_ps(w[2 * i + 1], _mm256_loadu_ps(xb + 16 * i + 8), s1);
            }
            acc[t] = _mm256_fmadd_ps(_mm256_add_ps(s0, s1), es, acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) y[t * ldy] = hsuma(acc[t]);
}
inline void fila_i8(int nt, const int8_t* q, const float* e, int B, const float* X, int K, float* y, size_t ldy) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const float* x = X + static_cast<size_t>(t0) * K;
        float* yt = y + t0 * ldy;
        switch (std::min(4, nt - t0)) {
            case 1: fila_i8<1>(q, e, B, x, K, yt, ldy); break;
            case 2: fila_i8<2>(q, e, B, x, K, yt, ldy); break;
            case 3: fila_i8<3>(q, e, B, x, K, yt, ldy); break;
            default: fila_i8<4>(q, e, B, x, K, yt, ldy); break;
        }
    }
}
// docs/52: las matrices pequeñas (≤ 256 KB de pesos por token: in_proj_a/b, las inyecciones, la puerta del experto
// común) van en el hilo que llama: repartirlas cuesta más (15–90 µs por llamada, medido) que calcularlas. La
// aritmética de cada fila no cambia: mismos bits.
inline void para_si_grande(int n, size_t trabajo, const std::function<void(int, int)>& f) {
    if (trabajo <= (1u << 18)) f(0, n);
    else para(n, f);
}
inline void matmul(const float* X, int T, int K, const int8_t* Q, const float* esc, int N, float* Y) {
    const int B = K / 64;
    para_si_grande((N + 15) / 16, static_cast<size_t>(N) * K * T, [&](int b0, int b1) {
        std::vector<float> wf;
        for (int b = b0; b < b1; ++b) {
            const int n0 = b * 16, n1 = std::min(N, n0 + 16);
            if (T <= 4) {
                for (int n = n0; n < n1; ++n)
                    fila_i8(T, Q + static_cast<size_t>(n) * K, esc + static_cast<size_t>(n) * B, B, X, K, Y + n, static_cast<size_t>(N));
                continue;
            }
            const size_t m = static_cast<size_t>(n1 - n0) * K;
            wf.resize(m);
            const int8_t* q = Q + static_cast<size_t>(n0) * K;
            const float* e = esc + static_cast<size_t>(n0) * B;
            for (size_t i = 0; i < m; i += 8)
                _mm256_storeu_ps(&wf[i], _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i)))),
                                                       _mm256_set1_ps(e[i / 64])));
            matmul_bloque(X, T, K, wf.data(), n0, n1, N, Y);
        }
    });
}
// ---- docs/52: producto denso int8 con las activaciones en int16, por bloques de 64 ----
// El núcleo float de arriba gasta 0,40 ciclos por peso (8 pesos por FMA, tras pasar cada int8 a float) y va a
// 11–13 GB/s con 4 hilos, cuando la RAM da 28: el cálculo de lo denso está limitado por el núcleo, no por la memoria.
// Aquí x se redondea a 16 bits con UNA ESCALA POR BLOQUE de 64 (los mismos bloques que las escalas de los pesos):
// x ≈ xq·fx. Entonces Σ_k w_k·x_k = Σ_b (esc_b·fx_b)·(Σ_{k∈b} q_k·xq_k), y la suma de dentro es ENTERA y exacta
// (64·127·32767 < 2³¹): pmaddwd, 16 pesos por operación; 0,115 ciclos por peso. No da los mismos bits que el núcleo
// float: x se redondea (error relativo ≈ 3·10⁻⁵ por producto con x gaussiano; la escala por bloque lo mantiene aunque
// x tenga coordenadas muy grandes).
// x (K floats, K múltiplo de 64) → xq (K int16) y fx (K/64 pasos). false si x tiene algún valor no finito.
inline bool cuantizar_x16(const float* x, int K, int16_t* xq, float* fx) {
    const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF)), tope = _mm256_set1_ps(3.0e38f);
    __m256 mal = _mm256_setzero_ps();
    for (int b = 0; b < K / 64; ++b) {
        const float* xb = x + 64 * b;
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 64; i += 8) {
            const __m256 v = _mm256_and_ps(_mm256_loadu_ps(xb + i), abs_m);
            mal = _mm256_or_ps(mal, _mm256_cmp_ps(v, tope, _CMP_NLE_UQ));  // NaN o > 3·10³⁸
            mx = _mm256_max_ps(mx, v);
        }
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float m = _mm_cvtss_f32(m4);
        int16_t* qb = xq + 64 * b;
        if (!(m > 0)) {  // bloque de ceros (o no finito: se detecta al final)
            fx[b] = 0.f;
            std::memset(qb, 0, 64 * sizeof(int16_t));
            continue;
        }
        fx[b] = m / 32767.f;
        const __m256 s = _mm256_set1_ps(32767.f / m);
        for (int i = 0; i < 64; i += 16) {
            const __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i), s)), c = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + i + 8), s));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(qb + i), _mm256_permute4x64_epi64(_mm256_packs_epi32(a, c), 0xD8));  // satura a ±32767
        }
    }
    return _mm256_movemask_ps(mal) == 0;
}
// una fila int8 contra NT ≤ 4 vectores en int16 (XQ: NT × K; FX: NT × B)
template <int NT>
inline void fila_i8_x16(const int8_t* q, const float* e, int B, const int16_t* XQ, const float* FX, int K, float* y, size_t ldy) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int k = 0; k < B; ++k) {
        const int8_t* qb = q + 64 * k;
        __m256i w[4];
        for (int i = 0; i < 4; ++i) w[i] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qb + 16 * i)));
        for (int t = 0; t < NT; ++t) {
            const int16_t* xb = XQ + static_cast<size_t>(t) * K + 64 * k;
            __m256i s = _mm256_madd_epi16(w[0], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w[1], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 16))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w[2], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w[3], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 48))));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(e[k] * FX[static_cast<size_t>(t) * B + k]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) y[t * ldy] = hsuma(acc[t]);
}
// Y[t][n] con T ≤ 4 vectores ya cuantizados (el mismo reparto en bloques de 16 filas que el núcleo float)
inline void matmul_x16(const int16_t* XQ, const float* FX, int T, int K, const int8_t* Q, const float* esc, int N, float* Y) {
    const int B = K / 64;
    para_si_grande((N + 15) / 16, static_cast<size_t>(N) * K * T, [&](int b0, int b1) {
        for (int b = b0; b < b1; ++b) {
            const int n0 = b * 16, n1 = std::min(N, n0 + 16);
            for (int n = n0; n < n1; ++n) {
                const int8_t* q = Q + static_cast<size_t>(n) * K;
                const float* e = esc + static_cast<size_t>(n) * B;
                switch (T) {
                    case 1: fila_i8_x16<1>(q, e, B, XQ, FX, K, Y + n, static_cast<size_t>(N)); break;
                    case 2: fila_i8_x16<2>(q, e, B, XQ, FX, K, Y + n, static_cast<size_t>(N)); break;
                    case 3: fila_i8_x16<3>(q, e, B, XQ, FX, K, Y + n, static_cast<size_t>(N)); break;
                    default: fila_i8_x16<4>(q, e, B, XQ, FX, K, Y + n, static_cast<size_t>(N)); break;
                }
            }
        }
    });
}
// lo mismo con W en bf16 (tal como está en el archivo): con pocos tokens se lee bf16 directamente; con muchos, cada
// bloque de 16 filas se pasa a float una vez (en un búfer del hilo) y se usa para todos los tokens
inline void matmul(const float* X, int T, int K, const uint16_t* W, int N, float* Y) {
    para((N + 15) / 16, [&](int b0, int b1) {
        std::vector<float> wf;
        for (int b = b0; b < b1; ++b) {
            const int n0 = b * 16, n1 = std::min(N, n0 + 16);
            const uint16_t* src = W + static_cast<size_t>(n0) * K;
            if (T < 8) { matmul_bloque(X, T, K, src, n0, n1, N, Y); continue; }
            const size_t m = static_cast<size_t>(n1 - n0) * K;
            wf.resize(m);
            size_t i = 0;
            for (; i + 8 <= m; i += 8) _mm256_storeu_ps(&wf[i], carga8(src + i));
            for (; i < m; ++i) wf[i] = nxlm2::bf16_a_float(src[i]);
            matmul_bloque(X, T, K, wf.data(), n0, n1, N, Y);
        }
    });
}

// W en q9fila (docs/19, opción 1): filas de 9 niveles en la base girada. x se gira una vez por llamada
// (H·(D⊙x)/√K, los signos D del tensor) y, con ≤ 16 tokens, se multiplica sobre las palabras empaquetadas
// (q9::producto, de 4 en 4 tokens); con más, cada bloque de 16 filas se desempaqueta a float una vez.
inline void matmul_q9(const float* X, int T, int K, const uint8_t* ent, const float* Dg, int N, float* Y) {
    const size_t ldx = static_cast<size_t>(K) + 8, R = q9::bytes_fila(K);
    std::vector<float> Xr(static_cast<size_t>(T) * ldx, 0.f);
    para(T, [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
            float* x = &Xr[static_cast<size_t>(t) * ldx];
            std::copy_n(X + static_cast<size_t>(t) * K, K, x);
            q9::girar(x, K, Dg);
        }
    });
    if (T <= 16) {
        para((N + 15) / 16, [&](int b0, int b1) {
            const int r0 = b0 * 16, r1 = std::min(N, b1 * 16);
            for (int t0 = 0; t0 < T; t0 += 4)
                q9::producto(std::min(4, T - t0), ent, r0, r1, K, &Xr[static_cast<size_t>(t0) * ldx], ldx, Y + static_cast<size_t>(t0) * N, static_cast<size_t>(N));
        });
        return;
    }
    std::vector<float> Xc(static_cast<size_t>(T) * K);
    for (int t = 0; t < T; ++t) std::copy_n(&Xr[static_cast<size_t>(t) * ldx], K, &Xc[static_cast<size_t>(t) * K]);
    para((N + 15) / 16, [&](int b0, int b1) {
        std::vector<float> wf;
        for (int b = b0; b < b1; ++b) {
            const int n0 = b * 16, n1 = std::min(N, n0 + 16);
            wf.resize(static_cast<size_t>(n1 - n0) * K);
            q9::desempaquetar(ent + static_cast<size_t>(n0) * R, n1 - n0, K, wf.data());
            matmul_bloque(Xc.data(), T, K, wf.data(), n0, n1, N, Y);
        }
    });
}

inline float silu(float x) { return x / (1.f + ng::mates::exp(-x)); }
inline float sigm(float x) { return 1.f / (1.f + ng::mates::exp(-x)); }
inline float softplus(float x) { return x > 20.f ? x : ng::mates::log1p(ng::mates::exp(x)); }

}  // namespace ng::calculo
