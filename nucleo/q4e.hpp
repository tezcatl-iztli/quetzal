// Nex Gen (Claude) — nucleo/q4e.hpp
// Expertos del Qwen4-35B a 4 bits (docs/61): GPTQ simétrico −7…7 con una escala bf16 por grupo de 64 entradas, en la
// misma base girada que los 9 niveles (nucleo/q9.hpp: giro de Hadamard con los signos de q9::semilla, la entrada se
// gira una vez por capa). El núcleo es el de la atención lineal a 4 bits (nucleo/q4.hpp) con la escala en bf16.
//
// Archivo .q4e: cabecera de 4096 B (q9::Cabecera con magia "GNQ4") y un registro por (capa, experto), alineado a
// 4096, en el orden del cálculo. Registro: gate_up (códigos 2I·D/2 B, escalas 2I·D/64 bf16), down (códigos D·I/2 B,
// escalas D·I/64 bf16): 1 671 168 B = 408 páginas (4,25 bits por peso; los 9 niveles, 3,2).
// Códigos de una fila: por bloque de 64, 32 bytes; el byte j lleva el elemento j en el nibble bajo y el j+32 en el
// alto, como c + 8 (c ∈ [−7, 7]). Peso = escala_bloque · c.
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

#include "q9.hpp"

namespace ng::q4e {

constexpr uint32_t MAGIA = 0x34514E47;  // "GNQ4"
constexpr int G = 64;

inline float bf(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// float → bf16 al más cercano (empate a par); los no finitos no llegan aquí
inline uint16_t a_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

struct Forma {
    int capas = 40, expertos = 256, D = 2048, I = 512;  // gate_up: 2I × D; down: D × I
    static size_t bytes_mat(int N, int K) { return static_cast<size_t>(N) * K / 2 + static_cast<size_t>(N) * (K / G) * 2; }
    size_t bytes_gu() const { return bytes_mat(2 * I, D); }
    size_t bytes_dn() const { return bytes_mat(D, I); }
    size_t registro() const { return (bytes_gu() + bytes_dn() + 4095) / 4096 * 4096; }
    uint64_t desplazamiento(int l, int e) const { return 4096 + (static_cast<uint64_t>(l) * expertos + e) * registro(); }
};
// las escalas de una matriz del registro (tras sus códigos)
inline const uint16_t* escalas(const uint8_t* mat, int N, int K) { return reinterpret_cast<const uint16_t*>(mat + static_cast<size_t>(N) * K / 2); }

// ----------------------------------------------------------------------------- núcleo
inline float hsuma8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
inline void bloque_a_i16(const uint8_t* c, __m256i w[4]) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c));
    const __m256i m = _mm256_set1_epi8(0x0F), ocho = _mm256_set1_epi16(8);
    const __m256i lo = _mm256_and_si256(v, m), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m);
    w[0] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(lo)), ocho);
    w[1] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(lo, 1)), ocho);
    w[2] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(hi)), ocho);
    w[3] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(hi, 1)), ocho);
}
// una fila (K/2 bytes de códigos, B = K/64 escalas bf16) contra NT ≤ 8 vectores en int16 (XQ: paso K; FX: paso B).
// Por bloque, Σ c·xq es entera y exacta (64·7·32767 < 2³¹); luego una FMA float con escala·fx.
// docs/107 §9: escala·fx como producto de dos difusiones (la de fx, desde memoria): el mismo float que el producto
// escalar de antes, sin pasar por un registro escalar. Mismos bits (mediciones/banco_q4e_113.cpp).
template <int NT>
inline void fila(const uint8_t* c, const uint16_t* e, int B, const int16_t* XQ, const float* FX, int K, float* y, size_t ldy) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int k = 0; k < B; ++k) {
        __m256i w[4];
        bloque_a_i16(c + 32 * k, w);
        const __m256 sv = _mm256_set1_ps(bf(e[k]));
        for (int t = 0; t < NT; ++t) {
            const int16_t* xb = XQ + static_cast<size_t>(t) * K + 64 * k;
            __m256i q = _mm256_madd_epi16(w[0], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
            q = _mm256_add_epi32(q, _mm256_madd_epi16(w[1], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 16))));
            q = _mm256_add_epi32(q, _mm256_madd_epi16(w[2], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32))));
            q = _mm256_add_epi32(q, _mm256_madd_epi16(w[3], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 48))));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_mul_ps(sv, _mm256_broadcast_ss(FX + static_cast<size_t>(t) * B + k)), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) y[t * ldy] = hsuma8(acc[t]);
}
// filas r0…r1−1 de la matriz (N × K, en el registro) contra nt vectores: Y[t·ldy + r]
// docs/107 §6: los grupos de 4 vectores por fuera y las filas por dentro. Así los 4 vectores (4·K int16) quedan en L1 y
// las filas de este hilo en L2; antes, con las filas por fuera, cada fila volvía a leer los nt vectores. Cada par
// (fila, vector) hace exactamente la misma cuenta que antes: mismos bits.
// docs/107 §9: de 8 en 8 vectores (el desempaquetado de cada bloque se reparte entre 8); cada par, la misma cuenta.
inline void producto(int nt, const uint8_t* mat, int N, int K, int r0, int r1, const int16_t* XQ, const float* FX, float* Y, size_t ldy) {
    const int B = K / G;
    const uint16_t* esc = escalas(mat, N, K);
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int16_t* xq = XQ + static_cast<size_t>(t0) * K;
        const float* fx = FX + static_cast<size_t>(t0) * B;
        const int n8 = std::min(8, nt - t0);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* c = mat + static_cast<size_t>(r) * K / 2;
            const uint16_t* e = esc + static_cast<size_t>(r) * B;
            float* yt = Y + static_cast<size_t>(t0) * ldy + r;
            switch (n8) {
                case 1: fila<1>(c, e, B, xq, fx, K, yt, ldy); break;
                case 2: fila<2>(c, e, B, xq, fx, K, yt, ldy); break;
                case 3: fila<3>(c, e, B, xq, fx, K, yt, ldy); break;
                case 4: fila<4>(c, e, B, xq, fx, K, yt, ldy); break;
                case 5: fila<5>(c, e, B, xq, fx, K, yt, ldy); break;
                case 6: fila<6>(c, e, B, xq, fx, K, yt, ldy); break;
                case 7: fila<7>(c, e, B, xq, fx, K, yt, ldy); break;
                default: fila<8>(c, e, B, xq, fx, K, yt, ldy); break;
            }
        }
    }
}
// la matriz del registro a float (N × K)
inline void desempaquetar(const uint8_t* mat, int N, int K, float* W) {
    const int B = K / G;
    const uint16_t* esc = escalas(mat, N, K);
    for (int r = 0; r < N; ++r)
        for (int k = 0; k < B; ++k) {
            const uint8_t* cb = mat + static_cast<size_t>(r) * K / 2 + 32 * k;
            const float s = bf(esc[static_cast<size_t>(r) * B + k]);
            float* wb = W + static_cast<size_t>(r) * K + 64 * k;
            for (int j = 0; j < 32; ++j) wb[j] = s * static_cast<float>((cb[j] & 15) - 8), wb[j + 32] = s * static_cast<float>((cb[j] >> 4) - 8);
        }
}

// ----------------------------------------------------------------------------- cuantizar
// escala de un grupo: máx|w|/7 redondeada a bf16 (la que se guarda es la que se usa)
inline float escala_grupo(const float* w) {
    float m = 0;
    for (int i = 0; i < G; ++i) m = std::max(m, std::fabs(w[i]));
    return bf(a_bf(m / 7.f));
}
inline int codigo(float w, float s) { return s > 0 ? static_cast<int>(std::clamp(std::nearbyint(w / s), -7.f, 7.f)) : 0; }

// docs/85: rejilla opcional (por defecto, la de arriba: máx/7 y −7…7, la del .q4e oficial).
//   optima: la escala bf16 de mínimo error cuadrático del grupo, entre 0,45 y 1,05 veces máx/7 (docs/84 §3);
//   bajo = −8: el código −8 que el núcleo ya sabe leer ((c&15)−8);
//   signo: también prueba la escala negativa, que pone el −8 del lado del extremo mayor del grupo.
// El núcleo multiplica por la escala tal cual, así que una escala negativa no le cambia nada.
struct Rejilla {
    bool optima = false;
    int bajo = -7;
    bool signo = false;
    bool normal() const { return !optima && bajo == -7 && !signo; }
};
inline Rejilla g_rejilla;
// docs/109 §0 (sólo para ESTUDIAR; el motor no lo usa): niveles NO uniformes. Si g_niveles apunta a 16 valores
// crecientes (los de los códigos −8…7), el peso es escala · nivel[c + 8] en vez de escala · c. Con nullptr (por
// defecto) todo queda como antes, bit a bit. Es la rejilla de Lloyd–Max: con 16 niveles fijos, la de mínimo error
// para una gaussiana no es la uniforme (20,22 dB frente a 19,38 dB).
inline const float* g_niveles = nullptr;
inline float valor_r(int k, float s) { return g_niveles ? g_niveles[k + 8] * s : k * s; }
inline int codigo_r(float w, float s, int bajo) {
    if (g_niveles) {
        if (s == 0) return 0;
        const float v = w / s;
        int k = bajo;
        float mejor = std::fabs(v - g_niveles[bajo + 8]);
        for (int c = bajo + 1; c <= 7; ++c) {
            const float d = std::fabs(v - g_niveles[c + 8]);
            if (d < mejor) mejor = d, k = c;
        }
        return k;
    }
    return s != 0 ? static_cast<int>(std::clamp(std::nearbyint(w / s), static_cast<float>(bajo), 7.f)) : 0;
}
inline float escala_rejilla(const float* w, const Rejilla& r) {
    if (g_niveles) {  // la escala bf16 de mínimo error entre 0,45 y 1,65 veces máx/nivel mayor
        float m = 0, tope = 0;
        for (int i = 0; i < G; ++i) m = std::max(m, std::fabs(w[i]));
        for (int c = r.bajo; c <= 7; ++c) tope = std::max(tope, std::fabs(g_niveles[c + 8]));
        if (m == 0 || tope == 0) return 0;
        float mejor_s = bf(a_bf(m / tope));
        double mejor = 1e300;
        for (int k = 0; k <= 60; ++k) {
            const float s = bf(a_bf(m / tope * (0.45f + 0.02f * k)));
            if (s == 0) continue;
            double e = 0;
            for (int i = 0; i < G; ++i) {
                const double d = w[i] - valor_r(codigo_r(w[i], s, r.bajo), s);
                e += d * d;
            }
            if (e < mejor) mejor = e, mejor_s = s;
        }
        return mejor_s;
    }
    if (r.normal()) return escala_grupo(w);
    float m = 0;
    for (int i = 0; i < G; ++i) m = std::max(m, std::fabs(w[i]));
    if (m == 0) return 0;
    float mejor_s = bf(a_bf(m / 7.f));
    double mejor = 1e300;
    const int k0 = r.optima ? 0 : 55, k1 = r.optima ? 60 : 55;  // sin «optima», sólo f = 1 (máx/7)
    for (int sg = 0; sg < (r.signo ? 2 : 1); ++sg)
        for (int k = k0; k <= k1; ++k) {
            const float s = bf(a_bf((sg ? -1.f : 1.f) * m / 7.f * (0.45f + 0.01f * k)));
            if (s == 0) continue;
            double e = 0;
            for (int i = 0; i < G; ++i) {
                const double d = w[i] - codigo_r(w[i], s, r.bajo) * s;
                e += d * d;
            }
            if (e < mejor) mejor = e, mejor_s = s;
        }
    return mejor_s;
}

// W: filas × n (YA girada), n múltiplo de 128. Sale: códigos (filas × n, −7…7) y escalas bf16 (filas × n/64); W queda
// con los valores de la rejilla. U vacía → redondeo (RTN); si no, GPTQ (Frantar et al. 2022) con ese factor, por
// bloques de 128 entradas como q9::cuantizar. La escala de cada grupo se fija al entrar en él, sobre los pesos ya
// corregidos por el error de las columnas anteriores (como gptq4 de la atención lineal, docs/55 §3).
inline void cuantizar(float* W, int filas, int n, const std::vector<float>& U, int8_t* cod, uint16_t* esc, int hilos) {
    const int B = n / G;
    if (U.empty()) {
        q9::para(filas, hilos, [&](int a, int b) {
            for (int r = a; r < b; ++r)
                for (int g = 0; g < B; ++g) {
                    float* w = W + static_cast<size_t>(r) * n + G * g;
                    const float s = escala_rejilla(w, g_rejilla);
                    esc[static_cast<size_t>(r) * B + g] = a_bf(s);
                    int8_t* q = cod + static_cast<size_t>(r) * n + G * g;
                    for (int i = 0; i < G; ++i) q[i] = static_cast<int8_t>(codigo_r(w[i], s, g_rejilla.bajo)), w[i] = valor_r(q[i], s);
                }
        });
        return;
    }
    constexpr int BL = 128;
    std::vector<float> E(static_cast<size_t>(filas) * BL), Ut;
    for (int b0 = 0; b0 < n; b0 += BL) {
        const int b1 = std::min(n, b0 + BL), nb = b1 - b0;
        q9::para(filas, hilos, [&](int a, int b) {
            for (int r = a; r < b; ++r) {
                float* w = W + static_cast<size_t>(r) * n;
                int8_t* q = cod + static_cast<size_t>(r) * n;
                float* e = &E[static_cast<size_t>(r) * BL];
                float s = 0;
                for (int i = b0; i < b1; ++i) {
                    if (i % G == 0) {
                        s = escala_rejilla(w + i, g_rejilla);
                        esc[static_cast<size_t>(r) * B + i / G] = a_bf(s);
                    }
                    const float* Ui = &U[static_cast<size_t>(i) * n];
                    const int k = codigo_r(w[i], s, g_rejilla.bajo);
                    const float qq = valor_r(k, s), err = (w[i] - qq) / Ui[i];
                    q[i] = static_cast<int8_t>(k), w[i] = qq, e[i - b0] = err;
                    for (int j = i + 1; j < b1; ++j) w[j] -= Ui[j] * err;
                }
            }
        });
        const int resto = n - b1;
        if (resto <= 0) continue;
        Ut.assign(static_cast<size_t>(resto) * nb, 0.f);  // Ut[j][i] = U[b0+i][b1+j]
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < resto; ++j) Ut[static_cast<size_t>(j) * nb + i] = U[static_cast<size_t>(b0 + i) * n + b1 + j];
        q9::para(filas, hilos, [&](int a, int b) {
            for (int r = a; r < b; ++r) {
                float* w = W + static_cast<size_t>(r) * n + b1;
                const float* e = &E[static_cast<size_t>(r) * BL];
                for (int j = 0; j < resto; ++j) {
                    const float* u = &Ut[static_cast<size_t>(j) * nb];
                    __m256 acc = _mm256_setzero_ps();
                    int i = 0;
                    for (; i + 8 <= nb; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(e + i), _mm256_loadu_ps(u + i), acc);
                    float s = hsuma8(acc);
                    for (; i < nb; ++i) s += e[i] * u[i];
                    w[j] -= s;
                }
            }
        });
    }
}
// códigos (filas × n, −7…7) y escalas → la matriz del registro
inline void empaquetar(const int8_t* cod, const uint16_t* esc, int filas, int n, uint8_t* sal) {
    const int B = n / G;
    for (int r = 0; r < filas; ++r)
        for (int k = 0; k < B; ++k) {
            const int8_t* q = cod + static_cast<size_t>(r) * n + G * k;
            uint8_t* d = sal + static_cast<size_t>(r) * n / 2 + 32 * k;
            for (int j = 0; j < 32; ++j) d[j] = static_cast<uint8_t>((q[j] + 8) | ((q[j + 32] + 8) << 4));
        }
    std::memcpy(sal + static_cast<size_t>(filas) * n / 2, esc, static_cast<size_t>(filas) * B * 2);
}

// ============================================================================ niveles de Lloyd–Max en el núcleo (docs/110 §4)
// El mismo registro de 4 bits (mismos bytes, mismas escalas), pero el código c (0…15) no vale c − 8 sino tabla[c]: 16
// niveles enteros no uniformes, más juntos cerca del cero (por defecto ±6, 18, 30, 43, 58, 74, 95, 126). Cuesta una
// instrucción más por cada 32 pesos (pshufb). Σ nivel·xq de cada bloque sigue entera y exacta en int32
// (64·127·32767 < 2³¹); al pasarla a float se redondea una vez, siempre igual.
constexpr int8_t NIVELES_LLOYD[16] = {-126, -95, -74, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 74, 95, 126};
// La tabla de un .q4e va en su página de cabecera, en el byte 512: "NIV1" y los 16 niveles (int8). Un archivo sin esa
// marca (todos los de antes: ahí hay ceros) se lee como siempre, con c − 8.
constexpr size_t POS_NIVELES = 512;
inline void poner_niveles(uint8_t* cabecera, const int8_t* niveles) {
    std::memcpy(cabecera + POS_NIVELES, "NIV1", 4);
    std::memcpy(cabecera + POS_NIVELES + 4, niveles, 16);
}
inline bool leer_niveles(const uint8_t* cabecera, int8_t* niveles) {
    if (std::memcmp(cabecera + POS_NIVELES, "NIV1", 4) != 0) return false;
    std::memcpy(niveles, cabecera + POS_NIVELES + 4, 16);
    for (int i = 1; i < 16; ++i)
        if (niveles[i] <= niveles[i - 1]) return false;  // tienen que ser crecientes
    return true;
}
inline void bloque_a_i16_t(const uint8_t* c, __m256i w[4], __m256i tabla) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c));
    const __m256i m = _mm256_set1_epi8(0x0F);
    const __m256i lo = _mm256_shuffle_epi8(tabla, _mm256_and_si256(v, m)), hi = _mm256_shuffle_epi8(tabla, _mm256_and_si256(_mm256_srli_epi16(v, 4), m));
    w[0] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(lo));
    w[1] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(lo, 1));
    w[2] = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(hi));
    w[3] = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(hi, 1));
}
template <int NT>
inline void fila_t(const uint8_t* c, const uint16_t* e, int B, const int16_t* XQ, const float* FX, int K, float* y, size_t ldy, __m256i tabla) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int k = 0; k < B; ++k) {
        __m256i w[4];
        bloque_a_i16_t(c + 32 * k, w, tabla);
        const __m256 sv = _mm256_set1_ps(bf(e[k]));
        for (int t = 0; t < NT; ++t) {
            const int16_t* xb = XQ + static_cast<size_t>(t) * K + 64 * k;
            __m256i q = _mm256_madd_epi16(w[0], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
            q = _mm256_add_epi32(q, _mm256_madd_epi16(w[1], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 16))));
            q = _mm256_add_epi32(q, _mm256_madd_epi16(w[2], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32))));
            q = _mm256_add_epi32(q, _mm256_madd_epi16(w[3], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 48))));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_mul_ps(sv, _mm256_broadcast_ss(FX + static_cast<size_t>(t) * B + k)), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) y[t * ldy] = hsuma8(acc[t]);
}
// como producto(), con la tabla de 16 niveles (niveles[c] para c = 0…15)
inline void producto_t(int nt, const uint8_t* mat, int N, int K, int r0, int r1, const int16_t* XQ, const float* FX, float* Y, size_t ldy, const int8_t* niveles) {
    const int B = K / G;
    const uint16_t* esc = escalas(mat, N, K);
    const __m256i tabla = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(niveles)));
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int16_t* xq = XQ + static_cast<size_t>(t0) * K;
        const float* fx = FX + static_cast<size_t>(t0) * B;
        const int n8 = std::min(8, nt - t0);
        for (int r = r0; r < r1; ++r) {
            const uint8_t* c = mat + static_cast<size_t>(r) * K / 2;
            const uint16_t* e = esc + static_cast<size_t>(r) * B;
            float* yt = Y + static_cast<size_t>(t0) * ldy + r;
            switch (n8) {
                case 1: fila_t<1>(c, e, B, xq, fx, K, yt, ldy, tabla); break;
                case 2: fila_t<2>(c, e, B, xq, fx, K, yt, ldy, tabla); break;
                case 3: fila_t<3>(c, e, B, xq, fx, K, yt, ldy, tabla); break;
                case 4: fila_t<4>(c, e, B, xq, fx, K, yt, ldy, tabla); break;
                case 5: fila_t<5>(c, e, B, xq, fx, K, yt, ldy, tabla); break;
                case 6: fila_t<6>(c, e, B, xq, fx, K, yt, ldy, tabla); break;
                case 7: fila_t<7>(c, e, B, xq, fx, K, yt, ldy, tabla); break;
                default: fila_t<8>(c, e, B, xq, fx, K, yt, ldy, tabla); break;
            }
        }
    }
}
inline void desempaquetar_t(const uint8_t* mat, int N, int K, float* W, const int8_t* niveles) {
    const int B = K / G;
    const uint16_t* esc = escalas(mat, N, K);
    for (int r = 0; r < N; ++r)
        for (int k = 0; k < B; ++k) {
            const uint8_t* cb = mat + static_cast<size_t>(r) * K / 2 + 32 * k;
            const float s = bf(esc[static_cast<size_t>(r) * B + k]);
            float* wb = W + static_cast<size_t>(r) * K + 64 * k;
            for (int j = 0; j < 32; ++j) wb[j] = s * static_cast<float>(niveles[cb[j] & 15]), wb[j + 32] = s * static_cast<float>(niveles[cb[j] >> 4]);
        }
}

// ============================================================================ expertos PROMOVIDOS a 8 bits (docs/110 §8)
// «Expandir el peso donde el modelo lo usa»: los expertos que llevan casi toda la masa de enrutado se guardan aparte
// con 8 bits por peso, en la misma base girada y con la misma forma que los de 4 (una escala bf16 por grupo de 64).
// El núcleo es el mismo que el de 4 bits salvo que los códigos ya vienen en un byte: no hay que desempaquetar nibbles.
// Σ c·xq de cada bloque es entera y exacta en int32 (64·127·32767 < 2³¹); al pasar a float se redondea una vez
// (8·127·32767 > 2²⁴), siempre igual: mismos bits en cada ejecución.
// Archivo .q8e: cabecera de 4096 B (Cabecera8), tabla de capas × expertos int32 (el número de registro de cada
// experto, o −1 si no está promovido), rellena hasta múltiplo de 4096, y los registros, de 3 244 032 B (792 páginas):
// gate_up (códigos 2I·D B, escalas 2I·D/64 bf16) y down (códigos D·I B, escalas D·I/64 bf16).
constexpr uint32_t MAGIA8 = 0x38514E47;  // "GNQ8"
struct Cabecera8 {
    uint32_t magia = MAGIA8, version = 1;
    int32_t capas = 40, expertos = 256, D = 2048, I = 512;
    uint64_t registro = 0, datos = 0;  // bytes por registro; posición del primer registro
    int32_t promovidos = 0, reservado = 0;
    char metodo[96] = {};
};
struct Forma8 {
    int capas = 40, expertos = 256, D = 2048, I = 512;
    static size_t bytes_mat(int N, int K) { return static_cast<size_t>(N) * K + static_cast<size_t>(N) * (K / G) * 2; }
    size_t bytes_gu() const { return bytes_mat(2 * I, D); }
    size_t bytes_dn() const { return bytes_mat(D, I); }
    size_t registro() const { return (bytes_gu() + bytes_dn() + 4095) / 4096 * 4096; }
    size_t bytes_tabla() const { return (static_cast<size_t>(capas) * expertos * 4 + 4095) / 4096 * 4096; }
    uint64_t datos() const { return 4096 + bytes_tabla(); }
};
inline const uint16_t* escalas8(const uint8_t* mat, int N, int K) { return reinterpret_cast<const uint16_t*>(mat + static_cast<size_t>(N) * K); }
inline void bloque8_a_i16(const int8_t* c, __m256i w[4]) {
    w[0] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c)));
    w[1] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 16)));
    w[2] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 32)));
    w[3] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + 48)));
}
template <int NT>
inline void fila8(const int8_t* c, const uint16_t* e, int B, const int16_t* XQ, const float* FX, int K, float* y, size_t ldy) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int k = 0; k < B; ++k) {
        __m256i w[4];
        bloque8_a_i16(c + 64 * k, w);
        const __m256 sv = _mm256_set1_ps(bf(e[k]));
        for (int t = 0; t < NT; ++t) {
            const int16_t* xb = XQ + static_cast<size_t>(t) * K + 64 * k;
            __m256i q = _mm256_madd_epi16(w[0], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
            q = _mm256_add_epi32(q, _mm256_madd_epi16(w[1], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 16))));
            q = _mm256_add_epi32(q, _mm256_madd_epi16(w[2], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32))));
            q = _mm256_add_epi32(q, _mm256_madd_epi16(w[3], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 48))));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_mul_ps(sv, _mm256_broadcast_ss(FX + static_cast<size_t>(t) * B + k)), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) y[t * ldy] = hsuma8(acc[t]);
}
// filas r0…r1−1 de la matriz de 8 bits (N × K, en el registro) contra nt vectores: Y[t·ldy + r]. Misma disposición que producto().
inline void producto8(int nt, const uint8_t* mat, int N, int K, int r0, int r1, const int16_t* XQ, const float* FX, float* Y, size_t ldy) {
    const int B = K / G;
    const uint16_t* esc = escalas8(mat, N, K);
    for (int t0 = 0; t0 < nt; t0 += 8) {
        const int16_t* xq = XQ + static_cast<size_t>(t0) * K;
        const float* fx = FX + static_cast<size_t>(t0) * B;
        const int n8 = std::min(8, nt - t0);
        for (int r = r0; r < r1; ++r) {
            const int8_t* c = reinterpret_cast<const int8_t*>(mat) + static_cast<size_t>(r) * K;
            const uint16_t* e = esc + static_cast<size_t>(r) * B;
            float* yt = Y + static_cast<size_t>(t0) * ldy + r;
            switch (n8) {
                case 1: fila8<1>(c, e, B, xq, fx, K, yt, ldy); break;
                case 2: fila8<2>(c, e, B, xq, fx, K, yt, ldy); break;
                case 3: fila8<3>(c, e, B, xq, fx, K, yt, ldy); break;
                case 4: fila8<4>(c, e, B, xq, fx, K, yt, ldy); break;
                case 5: fila8<5>(c, e, B, xq, fx, K, yt, ldy); break;
                case 6: fila8<6>(c, e, B, xq, fx, K, yt, ldy); break;
                case 7: fila8<7>(c, e, B, xq, fx, K, yt, ldy); break;
                default: fila8<8>(c, e, B, xq, fx, K, yt, ldy); break;
            }
        }
    }
}
inline void desempaquetar8(const uint8_t* mat, int N, int K, float* W) {
    const int B = K / G;
    const uint16_t* esc = escalas8(mat, N, K);
    const int8_t* c = reinterpret_cast<const int8_t*>(mat);
    for (int r = 0; r < N; ++r)
        for (int k = 0; k < B; ++k) {
            const float s = bf(esc[static_cast<size_t>(r) * B + k]);
            const int8_t* cb = c + static_cast<size_t>(r) * K + 64 * k;
            float* wb = W + static_cast<size_t>(r) * K + 64 * k;
            for (int j = 0; j < G; ++j) wb[j] = s * static_cast<float>(cb[j]);
        }
}
// W: filas × n (YA girada) → la matriz del registro de 8 bits. Redondeo simple: a 8 bits el error es ≈ 250 veces menor
// que a 4 y no hace falta calibrar. La escala bf16 de cada grupo es la de mínimo error entre 0,80 y 1,02 veces máx/127.
inline void cuantizar8(const float* W, int filas, int n, uint8_t* mat, int hilos) {
    const int B = n / G;
    int8_t* cod = reinterpret_cast<int8_t*>(mat);
    uint16_t* esc = reinterpret_cast<uint16_t*>(mat + static_cast<size_t>(filas) * n);
    q9::para(filas, hilos, [&](int a, int b) {
        for (int r = a; r < b; ++r)
            for (int g = 0; g < B; ++g) {
                const float* w = W + static_cast<size_t>(r) * n + G * g;
                float m = 0;
                for (int i = 0; i < G; ++i) m = std::max(m, std::fabs(w[i]));
                float mejor_s = 0;
                double mejor = 1e300;
                for (int k = 0; m > 0 && k <= 11; ++k) {
                    const float s = bf(a_bf(m / 127.f * (0.80f + 0.02f * k)));
                    if (s == 0) continue;
                    double e = 0;
                    for (int i = 0; i < G; ++i) {
                        const double d = w[i] - std::clamp(std::nearbyint(w[i] / s), -127.f, 127.f) * s;
                        e += d * d;
                    }
                    if (e < mejor) mejor = e, mejor_s = s;
                }
                esc[static_cast<size_t>(r) * B + g] = a_bf(mejor_s);
                int8_t* q = cod + static_cast<size_t>(r) * n + G * g;
                for (int i = 0; i < G; ++i) q[i] = mejor_s != 0 ? static_cast<int8_t>(std::clamp(std::nearbyint(w[i] / mejor_s), -127.f, 127.f)) : 0;
            }
    });
}

}  // namespace ng::q4e
