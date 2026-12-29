// docs/55 §4: matrices densas a 4 bits (GPTQ, mediciones/gptq4.cpp) y su núcleo.
//
// Contenedor .q4c (todo little-endian):
//   "NGQ4C\0\0\1" (8 bytes), n_tensores (uint32), G = 64 (uint32)
//   por tensor: largo del nombre (uint32), nombre, N (uint32), K (uint32), desplazamiento (uint64), CRC32C (uint32)
//   en el desplazamiento (alineado a 64): N·K/2 bytes de códigos y N·K/64 escalas float
// v2 (docs/110 §17): "NGQ4C\0\0\2", y en el índice, tras K, los bits de la matriz (uint32: 4, 5 o 6). En los datos:
//   N·K/2 bytes de nibbles (como v1), N·K/64·8·(bits−4) bytes de planos (por fila y bloque, 1 o 2 palabras de 64 bits:
//   el bit 4 y el bit 5 de cada elemento) y N·K/64 escalas float. Peso = escala·(u − 2^(bits−1)), u el código sin signo.
// v3 (docs/110 §18): "NGQ4C\0\0\3", y en el índice, tras K, el número de tramos de filas (1–4) y por tramo (fila final,
//   bits). En los datos: nibbles de todas las filas, los planos de cada tramo uno tras otro (0 bytes los de 4 bits) y
//   las escalas. Un tramo = v2.
// Códigos: por fila y bloque de 64, 32 bytes; el byte j lleva el elemento j en el nibble bajo y el j+32 en el alto,
// los dos como c + 8 (c ∈ [−7, 7]). Peso = escala_bloque · c.
//
// Núcleo: x en int16 por bloques de 64 (cuantizar_x16 de qwen4.hpp: x ≈ xq·fx). Por bloque, Σ c·xq es ENTERA y
// exacta (64·8·32767 < 2³¹): nibbles → int16 − 8 y pmaddwd; luego una FMA float con escala·fx.
#pragma once
#include <immintrin.h>
#include <nmmintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace ng::q4 {

inline uint32_t crc32c(const void* p, size_t n, uint32_t c = 0) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    uint64_t r = ~static_cast<uint64_t>(c) & 0xFFFFFFFFu;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, b + i, 8);
        r = _mm_crc32_u64(r, v);
    }
    uint32_t r32 = static_cast<uint32_t>(r);
    for (; i < n; ++i) r32 = _mm_crc32_u8(r32, b[i]);
    return ~r32;
}

inline float hsuma8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// los 64 códigos de un bloque como 4 × 16 int16 (elementos 0–15, 16–31, 32–47, 48–63)
inline void bloque_a_i16(const uint8_t* c, __m256i w[4]) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c));
    const __m256i m = _mm256_set1_epi8(0x0F), ocho = _mm256_set1_epi16(8);
    const __m256i lo = _mm256_and_si256(v, m), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m);
    w[0] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(lo)), ocho);
    w[1] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(lo, 1)), ocho);
    w[2] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(hi)), ocho);
    w[3] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(hi, 1)), ocho);
}

// una fila (K/2 bytes de códigos, B = K/64 escalas) contra NT ≤ 4 vectores en int16 (XQ: NT × K; FX: NT × B)
template <int NT>
inline void fila_x16(const uint8_t* c, const float* e, int B, const int16_t* XQ, const float* FX, int K, float* y, size_t ldy) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int k = 0; k < B; ++k) {
        __m256i w[4];
        bloque_a_i16(c + 32 * k, w);
        for (int t = 0; t < NT; ++t) {
            const int16_t* xb = XQ + static_cast<size_t>(t) * K + 64 * k;
            __m256i s = _mm256_madd_epi16(w[0], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w[1], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 16))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w[2], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w[3], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 48))));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(e[k] * FX[static_cast<size_t>(t) * B + k]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) y[t * ldy] = hsuma8(acc[t]);
}
inline void fila_x16(int nt, const uint8_t* c, const float* e, int B, const int16_t* XQ, const float* FX, int K, float* y, size_t ldy) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int16_t* xq = XQ + static_cast<size_t>(t0) * K;
        const float* fx = FX + static_cast<size_t>(t0) * B;
        float* yt = y + t0 * ldy;
        switch (std::min(4, nt - t0)) {
            case 1: fila_x16<1>(c, e, B, xq, fx, K, yt, ldy); break;
            case 2: fila_x16<2>(c, e, B, xq, fx, K, yt, ldy); break;
            case 3: fila_x16<3>(c, e, B, xq, fx, K, yt, ldy); break;
            default: fila_x16<4>(c, e, B, xq, fx, K, yt, ldy); break;
        }
    }
}
// ---- docs/110 §17: 5 y 6 bits (contenedor v2) ----
// Por bloque de 64: los 32 bytes de nibbles de siempre (bits 0–3 del código) y, aparte, 1 o 2 planos de bits de 8 bytes
// (palabra de 64 bits: el bit i es el bit 4, o el 5, del elemento i). Código sin signo u ∈ [0, 2^b); peso = escala·(u − 2^(b−1)).
// Con extra = 0 es el formato de 4 bits (u − 8). La suma por bloque sigue siendo entera y exacta: 64·32·32767 < 2³¹.
// Los planos se suman en BYTES (el código cabe: < 64), antes de pasar a int16: la palabra de 64 bits se difunde a todo
// el registro, pshufb pone en el byte j el byte j/8 de la palabra (los índices 2, 3 del carril alto valen porque las
// cuatro palabras de 64 bits del registro son la misma), y se compara con la máscara de su bit (1 << j%8).
inline void bloque_a_i16b(const uint8_t* c, const uint8_t* pl, int extra, __m256i w[4]) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c));
    const __m256i m = _mm256_set1_epi8(0x0F);
    __m256i lo = _mm256_and_si256(v, m), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m);  // elementos 0–31 y 32–63
    const __m256i idx_lo = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i idx_hi = _mm256_add_epi8(idx_lo, _mm256_set1_epi8(4));
    const __m256i selb = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    for (int p = 0; p < extra; ++p) {
        uint64_t b;
        std::memcpy(&b, pl + 8 * p, 8);
        const __m256i bc = _mm256_set1_epi64x(static_cast<long long>(b));
        const __m256i suma = _mm256_set1_epi8(static_cast<char>(16 << p));
        const __m256i on_lo = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bc, idx_lo), selb), selb);
        const __m256i on_hi = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bc, idx_hi), selb), selb);
        lo = _mm256_add_epi8(lo, _mm256_and_si256(on_lo, suma));
        hi = _mm256_add_epi8(hi, _mm256_and_si256(on_hi, suma));
    }
    const __m256i off = _mm256_set1_epi16(static_cast<short>(8 << extra));
    w[0] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(lo)), off);
    w[1] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(lo, 1)), off);
    w[2] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(hi)), off);
    w[3] = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(hi, 1)), off);
}
template <int NT>
inline void fila_x16b(const uint8_t* c, const uint8_t* pl, int extra, const float* e, int B, const int16_t* XQ, const float* FX, int K, float* y, size_t ldy) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    for (int k = 0; k < B; ++k) {
        __m256i w[4];
        bloque_a_i16b(c + 32 * k, pl + 8 * extra * k, extra, w);
        for (int t = 0; t < NT; ++t) {
            const int16_t* xb = XQ + static_cast<size_t>(t) * K + 64 * k;
            __m256i s = _mm256_madd_epi16(w[0], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w[1], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 16))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w[2], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w[3], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 48))));
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(e[k] * FX[static_cast<size_t>(t) * B + k]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) y[t * ldy] = hsuma8(acc[t]);
}
// una fila con su plano (pl = plano de ESA fila, 8·extra·B bytes); con extra = 0, el núcleo de 4 bits de siempre
inline void fila_x16(int nt, const uint8_t* c, const uint8_t* pl, int extra, const float* e, int B, const int16_t* XQ, const float* FX, int K, float* y, size_t ldy) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int16_t* xq = XQ + static_cast<size_t>(t0) * K;
        const float* fx = FX + static_cast<size_t>(t0) * B;
        float* yt = y + t0 * ldy;
        const int n4 = std::min(4, nt - t0);
        if (!extra) {
            switch (n4) {
                case 1: fila_x16<1>(c, e, B, xq, fx, K, yt, ldy); break;
                case 2: fila_x16<2>(c, e, B, xq, fx, K, yt, ldy); break;
                case 3: fila_x16<3>(c, e, B, xq, fx, K, yt, ldy); break;
                default: fila_x16<4>(c, e, B, xq, fx, K, yt, ldy); break;
            }
            continue;
        }
        switch (n4) {
            case 1: fila_x16b<1>(c, pl, extra, e, B, xq, fx, K, yt, ldy); break;
            case 2: fila_x16b<2>(c, pl, extra, e, B, xq, fx, K, yt, ldy); break;
            case 3: fila_x16b<3>(c, pl, extra, e, B, xq, fx, K, yt, ldy); break;
            default: fila_x16b<4>(c, pl, extra, e, B, xq, fx, K, yt, ldy); break;
        }
    }
}
// ---- docs/110 §18: el núcleo de 5/6 bits sin restar el desplazamiento a cada peso ----
// Σ (u − d)·x = Σ u·x − d·Σx por carril de madd (enteros: la suma de cada carril es la MISMA, y lo que sigue igual: mismos
// bits). Σx por carril y bloque se calcula una vez por vector (la comparten todas las filas): SX = NT × B × 8 int32, con
// sumas_x16. Ahorra las 4 restas por bloque; con 4 hilos, ≈ −5 % en la qkv de 5 bits (mediciones/banco_q5.cpp).
inline void sumas_x16(const int16_t* XQ, int T, int K, int32_t* SX) {
    const int B = K / 64;
    const __m256i uno = _mm256_set1_epi16(1);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < B; ++k) {
            const int16_t* xb = XQ + static_cast<size_t>(t) * K + 64 * k;
            __m256i s = _mm256_madd_epi16(uno, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
            for (int g = 1; g < 4; ++g) s = _mm256_add_epi32(s, _mm256_madd_epi16(uno, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 16 * g))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(SX + (static_cast<size_t>(t) * B + k) * 8), s);
        }
}
template <int NT, int E>
inline void fila_x16s(const uint8_t* c, const uint8_t* pl, const float* e, int B, const int16_t* XQ, const float* FX, const int32_t* SX, int K, float* y, size_t ldy) {
    __m256 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
    const __m256i m = _mm256_set1_epi8(0x0F);
    const __m256i idx_lo = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i idx_hi = _mm256_add_epi8(idx_lo, _mm256_set1_epi8(4));
    const __m256i selb = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    for (int k = 0; k < B; ++k) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 32 * k));
        __m256i lo = _mm256_and_si256(v, m), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m);
        for (int p = 0; p < E; ++p) {
            const __m256i bc = _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(pl + 8 * (E * k + p))));
            const __m256i suma = _mm256_set1_epi8(static_cast<char>(16 << p));
            lo = _mm256_add_epi8(lo, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bc, idx_lo), selb), selb), suma));
            hi = _mm256_add_epi8(hi, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(bc, idx_hi), selb), selb), suma));
        }
        const __m256i w0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(lo)), w1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(lo, 1)),
                      w2 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(hi)), w3 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(hi, 1));
        for (int t = 0; t < NT; ++t) {
            const int16_t* xb = XQ + static_cast<size_t>(t) * K + 64 * k;
            __m256i s = _mm256_madd_epi16(w0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 16))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 32))));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(w3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb + 48))));
            const __m256i sx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(SX + (static_cast<size_t>(t) * B + k) * 8));
            s = _mm256_sub_epi32(s, _mm256_slli_epi32(sx, 3 + E));  // d = 8·2^E
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(e[k] * FX[static_cast<size_t>(t) * B + k]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) y[t * ldy] = hsuma8(acc[t]);
}
// una fila de 5 o 6 bits (extra 1 o 2) con SX de sumas_x16 (de los mismos nt vectores): mismos bits que fila_x16 con planos
inline void fila_x16(int nt, const uint8_t* c, const uint8_t* pl, int extra, const float* e, int B, const int16_t* XQ, const float* FX, const int32_t* SX, int K, float* y,
                     size_t ldy) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int16_t* xq = XQ + static_cast<size_t>(t0) * K;
        const float* fx = FX + static_cast<size_t>(t0) * B;
        const int32_t* sx = SX + static_cast<size_t>(t0) * B * 8;
        float* yt = y + t0 * ldy;
        const int n4 = std::min(4, nt - t0);
        if (extra == 1) switch (n4) {
                case 1: fila_x16s<1, 1>(c, pl, e, B, xq, fx, sx, K, yt, ldy); break;
                case 2: fila_x16s<2, 1>(c, pl, e, B, xq, fx, sx, K, yt, ldy); break;
                case 3: fila_x16s<3, 1>(c, pl, e, B, xq, fx, sx, K, yt, ldy); break;
                default: fila_x16s<4, 1>(c, pl, e, B, xq, fx, sx, K, yt, ldy); break;
            }
        else switch (n4) {
                case 1: fila_x16s<1, 2>(c, pl, e, B, xq, fx, sx, K, yt, ldy); break;
                case 2: fila_x16s<2, 2>(c, pl, e, B, xq, fx, sx, K, yt, ldy); break;
                case 3: fila_x16s<3, 2>(c, pl, e, B, xq, fx, sx, K, yt, ldy); break;
                default: fila_x16s<4, 2>(c, pl, e, B, xq, fx, sx, K, yt, ldy); break;
            }
    }
}
// código sin signo del elemento i de un bloque (para pasar a float y para comprobar)
inline int codigo_b(const uint8_t* c, const uint8_t* pl, int extra, int i) {
    int u = i < 32 ? (c[i] & 15) : (c[i - 32] >> 4);
    for (int p = 0; p < extra; ++p) {
        uint64_t b;
        std::memcpy(&b, pl + 8 * p, 8);
        u |= static_cast<int>((b >> i) & 1) << (4 + p);
    }
    return u - (8 << extra);
}
// filas a float con planos (pl = plano de la primera fila)
inline void filas_a_float_b(const uint8_t* c, const uint8_t* pl, int extra, const float* e, int n, int K, float* w) {
    const int B = K / 64;
    for (int r = 0; r < n; ++r)
        for (int k = 0; k < B; ++k) {
            const uint8_t* cb = c + static_cast<size_t>(r) * K / 2 + 32 * k;
            const uint8_t* pb = pl + (static_cast<size_t>(r) * B + k) * 8 * extra;
            const float s = e[static_cast<size_t>(r) * B + k];
            float* wb = w + static_cast<size_t>(r) * K + 64 * k;
            for (int i = 0; i < 64; ++i) wb[i] = s * static_cast<float>(codigo_b(cb, pb, extra, i));
        }
}
// filas a float (para muchos tokens: se usa el núcleo float de siempre sobre bloques de 16 filas)
inline void filas_a_float(const uint8_t* c, const float* e, int n, int K, float* w) {
    const int B = K / 64;
    for (int r = 0; r < n; ++r)
        for (int k = 0; k < B; ++k) {
            const uint8_t* cb = c + static_cast<size_t>(r) * K / 2 + 32 * k;
            const float s = e[static_cast<size_t>(r) * B + k];
            float* wb = w + static_cast<size_t>(r) * K + 64 * k;
            for (int j = 0; j < 32; ++j) wb[j] = s * static_cast<float>((cb[j] & 15) - 8), wb[j + 32] = s * static_cast<float>((cb[j] >> 4) - 8);
        }
}

// del orden de gptq4 (byte i: elementos 2i bajo, 2i+1 alto) al del núcleo
inline void reordenar_desde_gptq(const uint8_t* src, int N, int K, uint8_t* dst) {
    for (size_t r = 0; r < static_cast<size_t>(N); ++r)
        for (int k = 0; k < K / 64; ++k) {
            uint8_t v[64];
            const uint8_t* s = src + r * K / 2 + 32 * k;
            for (int j = 0; j < 32; ++j) v[2 * j] = s[j] & 15, v[2 * j + 1] = s[j] >> 4;
            uint8_t* d = dst + r * K / 2 + 32 * k;
            for (int j = 0; j < 32; ++j) d[j] = static_cast<uint8_t>(v[j] | (v[j + 32] << 4));
        }
}

// docs/110 §18: bits por tramos de filas. Hasta 4 tramos [ini, fin) con su extra (bits − 4) y el plano de la PRIMERA fila
// del tramo. n = 0: toda la matriz a 4 bits (el camino de siempre). Una matriz uniforme de 5 o 6 bits es un solo tramo.
struct Planos {
    static constexpr int MAX = 4;
    int n = 0;
    int fin[MAX] = {};
    int extra[MAX] = {};
    const uint8_t* pl[MAX] = {};
    int ini(int i) const { return i ? fin[i - 1] : 0; }
    int tramo(int r) const {
        int i = 0;
        while (i + 1 < n && r >= fin[i]) ++i;
        return i;
    }
    int extra_fila(int r) const { return n ? extra[tramo(r)] : 0; }
    // B = bloques de 64 por fila
    const uint8_t* plano_fila(int r, int B) const {
        if (!n) return nullptr;
        const int i = tramo(r);
        return extra[i] ? pl[i] + static_cast<size_t>(r - ini(i)) * B * 8 * extra[i] : nullptr;
    }
};

struct Tensor {
    std::string nombre;
    uint32_t N = 0, K = 0, crc = 0;
    uint64_t pos = 0;
    uint32_t bits = 4;             // docs/110 §17: 4, 5 o 6 (contenedor v2); el v1 es siempre 4; 0 = por tramos (v3, mixta)
    const uint8_t* cod = nullptr;  // en RAM tras cargar
    const uint8_t* plano = nullptr;  // bits > 4: los planos (8·(bits−4) bytes por bloque), tras los nibbles; mixta: el primero
    const float* esc = nullptr;
    // docs/110 §18 (v3): tramos de filas, cada uno con sus bits; en los datos, los planos de cada tramo uno tras otro
    int ntramos = 1;
    uint32_t tramo_fin[Planos::MAX] = {}, tramo_bits[Planos::MAX] = {};
    int extra() const { return static_cast<int>(bits) - 4; }  // sólo si bits ≥ 4 (uniforme)
    bool mixta() const { return bits == 0; }
    uint64_t bytes_cod() const { return static_cast<uint64_t>(N) * K / 2; }
    uint64_t bytes_plano() const {
        if (!mixta()) return static_cast<uint64_t>(N) * K / 64 * 8 * extra();
        uint64_t b = 0;
        for (int i = 0; i < ntramos; ++i) b += static_cast<uint64_t>(tramo_fin[i] - (i ? tramo_fin[i - 1] : 0)) * K / 64 * 8 * (tramo_bits[i] - 4);
        return b;
    }
    uint64_t bytes() const { return bytes_cod() + bytes_plano() + static_cast<uint64_t>(N) * K / 64 * 4; }
    // los planos por tramo (tras cargar): n = 0 si todo es de 4 bits
    Planos planos() const {
        Planos P;
        if (!mixta()) {
            if (bits > 4) P.n = 1, P.fin[0] = static_cast<int>(N), P.extra[0] = extra(), P.pl[0] = plano;
            return P;
        }
        const uint8_t* p = cod + bytes_cod();
        bool alguno = false;
        P.n = ntramos;
        for (int i = 0; i < ntramos; ++i) {
            const int e = static_cast<int>(tramo_bits[i]) - 4, filas = static_cast<int>(tramo_fin[i]) - (i ? static_cast<int>(tramo_fin[i - 1]) : 0);
            P.fin[i] = static_cast<int>(tramo_fin[i]), P.extra[i] = e, P.pl[i] = e ? p : nullptr;
            p += static_cast<size_t>(filas) * K / 64 * 8 * e;
            alguno = alguno || e;
        }
        if (!alguno) P.n = 0;
        return P;
    }
};

// filas [r0, r0 + n) a float con los bits de cada fila (cualquier tensor: v1, v2 o v3)
inline void filas_a_float_t(const Tensor& t, int r0, int n, float* w) {
    const Planos P = t.planos();
    const int K = static_cast<int>(t.K), B = K / 64;
    for (int r = r0; r < r0 + n; ++r) {
        const uint8_t* c = t.cod + static_cast<size_t>(r) * K / 2;
        const float* e = t.esc + static_cast<size_t>(r) * B;
        float* wr = w + static_cast<size_t>(r - r0) * K;
        if (const int x = P.extra_fila(r)) filas_a_float_b(c, P.plano_fila(r, B), x, e, 1, K, wr);
        else filas_a_float(c, e, 1, K, wr);
    }
}

// el contenedor entero en RAM (≈ 0,54 GB para las 90 matrices de la atención lineal)
struct Contenedor {
    std::vector<Tensor> ts;
    std::unordered_map<std::string, size_t> idx;
    std::vector<uint8_t> datos;
    uint64_t base = 0;
    std::string error;
    const Tensor* buscar(const std::string& n) const {
        const auto it = idx.find(n);
        return it == idx.end() ? nullptr : &ts[it->second];
    }
    bool abrir(const std::string& ruta, bool comprobar_crc = true) {
        std::FILE* f = std::fopen(ruta.c_str(), "rb");
        if (!f) return error = "no se pudo abrir " + ruta, false;
        auto mal = [&](const std::string& m) { std::fclose(f); error = m + " en " + ruta; return false; };
        char mg[8];
        uint32_t n = 0, G = 0;
        // v1 "NGQ4C\0\0\1": todo a 4 bits; v2 "NGQ4C\0\0\2" (docs/110 §17): cada matriz lleva sus bits (4, 5 o 6) tras K
        // v3 "NGQ4C\0\0\3" (docs/110 §18): tras K, el número de tramos (1–4) y por tramo (fila final, bits); con un tramo
        // es igual que v2. Los tramos cubren 0…N en orden.
        if (std::fread(mg, 1, 8, f) != 8 || std::memcmp(mg, "NGQ4C\0\0", 7) || mg[7] < 1 || mg[7] > 3 || std::fread(&n, 4, 1, f) != 1 ||
            std::fread(&G, 4, 1, f) != 1 || G != 64 || n > 100000)
            return mal("cabecera mala");
        const bool v2 = mg[7] == 2, v3 = mg[7] == 3;
        ts.resize(n);
        uint64_t fin = 0, ini = ~0ull;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t L = 0;
            if (std::fread(&L, 4, 1, f) != 1 || L > 4096) return mal("índice malo");
            ts[i].nombre.resize(L);
            if (std::fread(ts[i].nombre.data(), 1, L, f) != L || std::fread(&ts[i].N, 4, 1, f) != 1 || std::fread(&ts[i].K, 4, 1, f) != 1 ||
                (v2 && std::fread(&ts[i].bits, 4, 1, f) != 1))
                return mal("índice malo");
            if (v3) {
                uint32_t nt = 0;
                if (std::fread(&nt, 4, 1, f) != 1 || nt < 1 || nt > static_cast<uint32_t>(Planos::MAX)) return mal("índice malo");
                ts[i].ntramos = static_cast<int>(nt);
                uint32_t prev = 0;
                for (uint32_t j = 0; j < nt; ++j) {
                    if (std::fread(&ts[i].tramo_fin[j], 4, 1, f) != 1 || std::fread(&ts[i].tramo_bits[j], 4, 1, f) != 1 || ts[i].tramo_fin[j] <= prev ||
                        ts[i].tramo_bits[j] < 4 || ts[i].tramo_bits[j] > 6)
                        return mal("índice malo (tramos)");
                    prev = ts[i].tramo_fin[j];
                }
                if (prev != ts[i].N) return mal("índice malo (los tramos no cubren las filas)");
                ts[i].bits = nt == 1 ? ts[i].tramo_bits[0] : 0;  // un tramo = uniforme, como v2
            } else
                ts[i].tramo_fin[0] = ts[i].N, ts[i].tramo_bits[0] = ts[i].bits;
            if (std::fread(&ts[i].pos, 8, 1, f) != 1 || std::fread(&ts[i].crc, 4, 1, f) != 1 || ts[i].K % 64 || !ts[i].N || (ts[i].bits && (ts[i].bits < 4 || ts[i].bits > 6)))
                return mal("índice malo");
            idx[ts[i].nombre] = i;
            ini = std::min(ini, ts[i].pos), fin = std::max(fin, ts[i].pos + ts[i].bytes());
        }
        if (!n) return std::fclose(f), true;
        base = ini;
        datos.resize(fin - ini);
        if (_fseeki64(f, static_cast<long long>(ini), SEEK_SET) || std::fread(datos.data(), 1, datos.size(), f) != datos.size()) return mal("datos cortos");
        std::fclose(f);
        for (auto& t : ts) {
            const uint8_t* p = datos.data() + (t.pos - base);
            if (comprobar_crc && crc32c(p, t.bytes()) != t.crc) return error = "CRC mal en " + t.nombre, false;
            t.cod = p, t.plano = (t.bits > 4 || (t.mixta() && t.bytes_plano())) ? p + t.bytes_cod() : nullptr,
            t.esc = reinterpret_cast<const float*>(p + t.bytes_cod() + t.bytes_plano());
        }
        return true;
    }
};

}  // namespace ng::q4
