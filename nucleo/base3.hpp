// Nex Gen (Claude) — nucleo/base3.hpp
// Motor de pesos en base 3 (docs/09): ternario a 5 trits por byte (1,6 bits/peso) y 9 niveles como dos planos
// ternarios (3,2 bits/peso), con UN formato y dos núcleos:
//   · un token (generación): los trits se descodifican en registro, sin tablas;
//   · lotes de 8 o 16 tokens: tablas de 16 bits por ranura de 5 trits (sumas de las 5 activaciones), una carga
//     por 5 pesos × 16 tokens, con las filas por bloques para leer cada peso de memoria una sola vez.
// Todo en enteros: el resultado es Σ t·x exacto (int32) con x en int8; la escala se aplica fuera.
//
// Codificación (la de TQ1_0 de llama.cpp, con un cambio de dominio propio): 5 trits t_i (d_i = t_i + 1 ∈ {0,1,2})
// → b = Σ d_i·3^(4−i) ∈ [0, 242] → q = ⌈256·b/243⌉ → z = q − 128 (int8). Es decir, q/256 es b/243 en coma fija, y
// el dígito i es ⌊3·frac(3^i·q/256)⌋. Proposición 20 (docs/09): con v = q (mod 256), el dígito es [v ≥ 86] + [v ≥ 171]
// y el siguiente v es 3v mod 256; en el dominio con signo z = v − 128 eso es d = [z > −43] + [z > 42] y z ← 3z
// (con desbordamiento de 8 bits): DOS comparaciones con signo y DOS sumas de bytes por dígito, sin multiplicar.
// Los dígitos salen negados (las máscaras valen −1), así que el producto es maddubs(x + 128, −d) y se corrige con
// Σd por fila (constante de los pesos) y Σx por vector.
//
// Disposición: por fila, bloques de 160 pesos = 32 bytes; el byte j del bloque guarda los pesos j + 32·i, i = 0…4
// (así el dígito i de los 32 bytes son 32 pesos seguidos, alineados con 32 activaciones seguidas).
//   g++ … -mavx2 -mfma   (hilos: piscina propia, nucleo/hilos.hpp; ya no hace falta OpenMP)
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "hilos.hpp"

namespace ng {

// ----------------------------------------------------------------------------- codificación
inline int8_t b3_byte(const int8_t* t5) {
    int b = 0;
    for (int i = 0; i < 5; ++i) b = 3 * b + (t5[i] + 1);
    const int q = (256 * b + 242) / 243;  // ⌈256 b / 243⌉ ≤ 255
    return static_cast<int8_t>(q - 128);
}
inline int8_t b3_triplicar(int8_t v) { return static_cast<int8_t>(static_cast<uint8_t>(3 * static_cast<int>(v))); }
// la misma aritmética que el núcleo
inline void b3_trits(int8_t z, int8_t* t5) {
    int8_t v = z;
    for (int i = 0; i < 5; ++i) {
        t5[i] = static_cast<int8_t>((v > -43) + (v > 42) - 1);
        v = b3_triplicar(v);
    }
}

// ----------------------------------------------------------------------------- pesos
struct PesosB3 {
    int filas = 0, K = 0, bloques = 0;  // K múltiplo de 160
    std::vector<int8_t> z;              // [fila][bloque][32]
    std::vector<int32_t> sd;            // Σ d (d = t + 1) por fila
    // t: filas × K, fila mayor, valores −1, 0, 1
    void desde_trits(int f, int k, const int8_t* t) {
        filas = f, K = k, bloques = k / 160;
        z.assign(static_cast<size_t>(f) * bloques * 32, 0);
        sd.assign(f, 0);
        for (int r = 0; r < f; ++r)
            for (int b = 0; b < bloques; ++b)
                for (int j = 0; j < 32; ++j) {
                    int8_t t5[5];
                    for (int i = 0; i < 5; ++i) t5[i] = t[static_cast<size_t>(r) * k + b * 160 + 32 * i + j], sd[r] += t5[i] + 1;
                    z[(static_cast<size_t>(r) * bloques + b) * 32 + j] = b3_byte(t5);
                }
    }
    int trit(int r, int k) const {
        const int b = k / 160, o = k % 160;
        int8_t t5[5];
        b3_trits(z[(static_cast<size_t>(r) * bloques + b) * 32 + o % 32], t5);
        return t5[o / 32];
    }
    size_t bytes() const { return z.size(); }
};
// 9 niveles n ∈ {−4…4} = 3·t1 + t2 (proposición 19 de docs/05): dos planos ternarios
struct PesosB9 {
    PesosB3 p1, p2;
    std::vector<int32_t> su;  // Σ u (u = n + 4 = 3·d1 + d2) por fila
    void desde_niveles(int f, int k, const int8_t* n) {
        std::vector<int8_t> t1(static_cast<size_t>(f) * k), t2(t1.size());
        for (size_t x = 0; x < t1.size(); ++x) {
            const int u = n[x] + 4;
            t1[x] = static_cast<int8_t>(u / 3 - 1), t2[x] = static_cast<int8_t>(u % 3 - 1);
        }
        p1.desde_trits(f, k, t1.data()), p2.desde_trits(f, k, t2.data());
        su.assign(f, 0);
        for (int r = 0; r < f; ++r) su[r] = 3 * p1.sd[r] + p2.sd[r];
    }
    size_t bytes() const { return p1.bytes() + p2.bytes(); }
};

// ----------------------------------------------------------------------------- activaciones
struct ActB3 {
    int M = 0, K = 0;
    std::vector<int8_t> x8;     // [M][K]
    std::vector<uint8_t> xu;    // x8 + 128
    std::vector<int32_t> suma;  // Σ x8 por vector
    std::vector<float> esc;     // x ≈ esc·x8
    void desde_enteros(int m, int k, const int8_t* x) {
        M = m, K = k;
        x8.assign(x, x + static_cast<size_t>(m) * k);
        xu.resize(x8.size()), suma.assign(m, 0), esc.assign(m, 1.f);
        const __m256i s80 = _mm256_set1_epi8(static_cast<char>(0x80));
        for (int a = 0; a < m; ++a) {  // xu = x8 ^ 0x80 = x8 + 128; Σ x8 = Σ xu − 128·k (Σ xu con psadbw)
            const size_t o = static_cast<size_t>(a) * k;
            __m256i sa = _mm256_setzero_si256();
            int i = 0;
            for (; i + 32 <= k; i += 32) {
                const __m256i u = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&x8[o + i])), s80);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(&xu[o + i]), u);
                sa = _mm256_add_epi64(sa, _mm256_sad_epu8(u, _mm256_setzero_si256()));
            }
            alignas(32) int64_t s4[4];
            _mm256_store_si256(reinterpret_cast<__m256i*>(s4), sa);
            int64_t su = s4[0] + s4[1] + s4[2] + s4[3];
            for (; i < k; ++i) xu[o + i] = static_cast<uint8_t>(x8[o + i] + 128), su += xu[o + i];
            suma[a] = static_cast<int32_t>(su - 128LL * k);
        }
    }
    void desde(int m, int k, const float* x) {  // escala por vector: máx|x|/127, al más cercano
        std::vector<int8_t> q(static_cast<size_t>(m) * k);
        std::vector<float> e(m);
        for (int a = 0; a < m; ++a) {
            float mx = 0.f;
            for (int i = 0; i < k; ++i) mx = std::max(mx, std::fabs(x[static_cast<size_t>(a) * k + i]));
            e[a] = mx > 0 ? mx / 127.f : 1.f;
            const float ie = 1.f / e[a];
            for (int i = 0; i < k; ++i) q[static_cast<size_t>(a) * k + i] = static_cast<int8_t>(std::nearbyint(x[static_cast<size_t>(a) * k + i] * ie));
        }
        desde_enteros(m, k, q.data());
        esc = e;
    }
};

// ----------------------------------------------------------------------------- un token: descodificar en registro
inline int32_t b3_suma8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
// R filas a la vez (comparten las cargas de x). out[r] = Σ xu·(−d) = −Σ d·(x8 + 128)
template <int R>
inline void b3_filas(const int8_t* z0, size_t paso, const uint8_t* xu, int bloques, int32_t* out) {
    const __m256i c1 = _mm256_set1_epi8(-43), c2 = _mm256_set1_epi8(42), uno = _mm256_set1_epi16(1);
    __m256i a32[R], a16[R];
    for (int r = 0; r < R; ++r) a32[r] = a16[r] = _mm256_setzero_si256();
    int cuenta = 0;
    for (int b = 0; b < bloques; ++b) {
        __m256i v[R];
        for (int r = 0; r < R; ++r) v[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z0 + r * paso + static_cast<size_t>(b) * 32));
        const uint8_t* x = xu + static_cast<size_t>(b) * 160;
        for (int i = 0; i < 5; ++i) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32 * i));
            for (int r = 0; r < R; ++r) {
                const __m256i e = _mm256_add_epi8(_mm256_cmpgt_epi8(v[r], c1), _mm256_cmpgt_epi8(v[r], c2));
                a16[r] = _mm256_add_epi16(a16[r], _mm256_maddubs_epi16(xv, e));
                if (i < 4) v[r] = _mm256_add_epi8(_mm256_add_epi8(v[r], v[r]), v[r]);
            }
        }
        if (++cuenta == 6) {  // 30 productos de pares ≥ −1020 cada uno: ≥ −30600, cabe en int16
            for (int r = 0; r < R; ++r) a32[r] = _mm256_add_epi32(a32[r], _mm256_madd_epi16(a16[r], uno)), a16[r] = _mm256_setzero_si256();
            cuenta = 0;
        }
    }
    for (int r = 0; r < R; ++r) out[r] = b3_suma8(_mm256_add_epi32(a32[r], _mm256_madd_epi16(a16[r], uno)));
}
// y[r] = Σ_k t_rk·x8_k (exacto) para el vector m de A
inline void b3_gemv(const PesosB3& P, const ActB3& A, int m, int32_t* y, int hilos = 1) {
    const uint8_t* xu = A.xu.data() + static_cast<size_t>(m) * A.K;
    const size_t paso = static_cast<size_t>(P.bloques) * 32;
    const int grupos = P.filas / 4;
    piscina().ejecutar(std::min(hilos, std::max(1, grupos / 16)), [&](int th, int nt) {
        int g0, g1;
        tramo(grupos, th, nt, g0, g1);
        for (int g = g0; g < g1; ++g) {
            int32_t o[4];
            b3_filas<4>(P.z.data() + static_cast<size_t>(g) * 4 * paso, paso, xu, P.bloques, o);
            for (int r = 0; r < 4; ++r) y[g * 4 + r] = -o[r] - 128 * P.sd[g * 4 + r] - A.suma[m];
        }
    });
    for (int r = grupos * 4; r < P.filas; ++r) {
        int32_t o;
        b3_filas<1>(P.z.data() + static_cast<size_t>(r) * paso, paso, xu, P.bloques, &o);
        y[r] = -o - 128 * P.sd[r] - A.suma[m];
    }
}
// 9 niveles: e = 3·e1 + e2 ∈ [−8, 0] = −u, un solo maddubs por 32 pesos
template <int R>
inline void b9_filas(const int8_t* z1, const int8_t* z2, size_t paso, const uint8_t* xu, int bloques, int32_t* out) {
    const __m256i c1 = _mm256_set1_epi8(-43), c2 = _mm256_set1_epi8(42), uno = _mm256_set1_epi16(1);
    __m256i a32[R];
    for (int r = 0; r < R; ++r) a32[r] = _mm256_setzero_si256();
    for (int b = 0; b < bloques; ++b) {
        __m256i v1[R], v2[R], a16[R];
        for (int r = 0; r < R; ++r) {
            v1[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z1 + r * paso + static_cast<size_t>(b) * 32));
            v2[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z2 + r * paso + static_cast<size_t>(b) * 32));
            a16[r] = _mm256_setzero_si256();
        }
        const uint8_t* x = xu + static_cast<size_t>(b) * 160;
        for (int i = 0; i < 5; ++i) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32 * i));
            for (int r = 0; r < R; ++r) {
                const __m256i e1 = _mm256_add_epi8(_mm256_cmpgt_epi8(v1[r], c1), _mm256_cmpgt_epi8(v1[r], c2));
                const __m256i e2 = _mm256_add_epi8(_mm256_cmpgt_epi8(v2[r], c1), _mm256_cmpgt_epi8(v2[r], c2));
                const __m256i e = _mm256_add_epi8(_mm256_add_epi8(_mm256_add_epi8(e1, e1), e1), e2);
                a16[r] = _mm256_add_epi16(a16[r], _mm256_maddubs_epi16(xv, e));  // 5 pares ≥ −4080: ≥ −20400
                if (i < 4) v1[r] = _mm256_add_epi8(_mm256_add_epi8(v1[r], v1[r]), v1[r]), v2[r] = _mm256_add_epi8(_mm256_add_epi8(v2[r], v2[r]), v2[r]);
            }
        }
        for (int r = 0; r < R; ++r) a32[r] = _mm256_add_epi32(a32[r], _mm256_madd_epi16(a16[r], uno));
    }
    for (int r = 0; r < R; ++r) out[r] = b3_suma8(a32[r]);
}
// y[r] = Σ_k n_rk·x8_k, n ∈ {−4…4}
inline void b9_gemv(const PesosB9& P, const ActB3& A, int m, int32_t* y, int hilos = 1) {
    const uint8_t* xu = A.xu.data() + static_cast<size_t>(m) * A.K;
    const size_t paso = static_cast<size_t>(P.p1.bloques) * 32;
    const int grupos = P.p1.filas / 2;
    piscina().ejecutar(std::min(hilos, std::max(1, grupos / 32)), [&](int th, int nt) {
        int g0, g1;
        tramo(grupos, th, nt, g0, g1);
        for (int g = g0; g < g1; ++g) {
            int32_t o[2];
            b9_filas<2>(P.p1.z.data() + static_cast<size_t>(g) * 2 * paso, P.p2.z.data() + static_cast<size_t>(g) * 2 * paso, paso, xu, P.p1.bloques, o);
            for (int r = 0; r < 2; ++r) y[g * 2 + r] = -o[r] - 128 * P.su[g * 2 + r] - 4 * A.suma[m];
        }
    });
    for (int r = grupos * 2; r < P.p1.filas; ++r) {
        int32_t o;
        b9_filas<1>(P.p1.z.data() + static_cast<size_t>(r) * paso, P.p2.z.data() + static_cast<size_t>(r) * paso, paso, xu, P.p1.bloques, &o);
        y[r] = -o - 128 * P.su[r] - 4 * A.suma[m];
    }
}

// ----------------------------------------------------------------------------- 27 niveles: tres planos
// n ∈ {−13…13} = 9·t1 + 3·t2 + t3; e = 9·e1 + 3·e2 + e3 ∈ [−26, 0]: un maddubs por 32 pesos (pares ≥ −13260: se
// pasa a 32 bits tras cada uno)
struct PesosB27 {
    PesosB3 p[3];
    std::vector<int32_t> su;  // Σ u (u = n + 13)
    void desde_niveles(int f, int k, const int8_t* n) {
        std::vector<int8_t> t[3];
        for (auto& v : t) v.resize(static_cast<size_t>(f) * k);
        for (size_t x = 0; x < t[0].size(); ++x) {
            const int u = n[x] + 13;
            t[0][x] = static_cast<int8_t>(u / 9 - 1), t[1][x] = static_cast<int8_t>((u / 3) % 3 - 1), t[2][x] = static_cast<int8_t>(u % 3 - 1);
        }
        for (int j = 0; j < 3; ++j) p[j].desde_trits(f, k, t[j].data());
        su.assign(f, 0);
        for (int r = 0; r < f; ++r) su[r] = 9 * p[0].sd[r] + 3 * p[1].sd[r] + p[2].sd[r];
    }
    size_t bytes() const { return p[0].bytes() * 3; }
};
inline void b27_gemv(const PesosB27& P, const ActB3& A, int m, int32_t* y, int hilos = 1) {
    const uint8_t* xu = A.xu.data() + static_cast<size_t>(m) * A.K;
    const size_t paso = static_cast<size_t>(P.p[0].bloques) * 32;
    const int NB = P.p[0].bloques;
    piscina().ejecutar(std::min(hilos, std::max(1, P.p[0].filas / 64)), [&](int th, int nt) {
    int r0, r1;
    tramo(P.p[0].filas, th, nt, r0, r1);
    for (int r = r0; r < r1; ++r) {
        const __m256i c1 = _mm256_set1_epi8(-43), c2 = _mm256_set1_epi8(42), uno = _mm256_set1_epi16(1);
        __m256i a32 = _mm256_setzero_si256();
        for (int b = 0; b < NB; ++b) {
            __m256i v[3];
            for (int j = 0; j < 3; ++j) v[j] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(P.p[j].z.data() + r * paso + static_cast<size_t>(b) * 32));
            const uint8_t* x = xu + static_cast<size_t>(b) * 160;
            for (int i = 0; i < 5; ++i) {
                __m256i e[3];
                for (int j = 0; j < 3; ++j) e[j] = _mm256_add_epi8(_mm256_cmpgt_epi8(v[j], c1), _mm256_cmpgt_epi8(v[j], c2));
                const __m256i e3 = _mm256_add_epi8(_mm256_add_epi8(e[0], e[0]), e[0]);                       // 3·e1
                const __m256i e9 = _mm256_add_epi8(_mm256_add_epi8(_mm256_add_epi8(e3, e3), e3), _mm256_add_epi8(_mm256_add_epi8(e[1], e[1]), e[1]));  // 9e1 + 3e2
                const __m256i ee = _mm256_add_epi8(e9, e[2]);
                a32 = _mm256_add_epi32(a32, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32 * i)), ee), uno));
                if (i < 4)
                    for (int j = 0; j < 3; ++j) v[j] = _mm256_add_epi8(_mm256_add_epi8(v[j], v[j]), v[j]);
            }
        }
        y[r] = -b3_suma8(a32) - 128 * P.su[r] - 13 * A.suma[m];
    }
    });
}

// ----------------------------------------------------------------------------- atípicos (SpQR) en CSR
// Los pesos sacados de la rejilla se guardan por fila como (columna 16 bits, valor 16 bits) con el valor en unidades
// de paso/256 de su fila: v = redondeo(256·w/paso). Así y = 256·Σ t·x + Σ v·x es exacto en enteros (int64) y la
// escala de la fila (paso/256) se aplica fuera, como siempre.
struct AtipicosB3 {
    int filas = 0;
    std::vector<uint32_t> ptr;  // filas + 1
    std::vector<uint16_t> col;
    std::vector<int16_t> val;
    // (fila, columna, valor) ya ordenados por fila
    void desde(int f, const std::vector<int>& fila, const std::vector<int>& c, const std::vector<int16_t>& v) {
        filas = f;
        ptr.assign(f + 1, 0);
        for (int r : fila) ++ptr[r + 1];
        for (int r = 0; r < f; ++r) ptr[r + 1] += ptr[r];
        col.resize(c.size()), val.resize(v.size());
        std::vector<uint32_t> pos(ptr.begin(), ptr.end() - 1);
        for (size_t i = 0; i < c.size(); ++i) col[pos[fila[i]]] = static_cast<uint16_t>(c[i]), val[pos[fila[i]]++] = v[i];
    }
    size_t bytes() const { return col.size() * 4 + ptr.size() * 4; }
};
// y[r] = 256·yb[r] + Σ v·x8 (int64)
inline void b3_atipicos(const AtipicosB3& S, const ActB3& A, int m, const int32_t* yb, int64_t* y, int hilos = 1) {
    const int8_t* x = A.x8.data() + static_cast<size_t>(m) * A.K;
    piscina().ejecutar(std::min(hilos, std::max(1, S.filas / 256)), [&](int th, int nt) {
        int r0, r1;
        tramo(S.filas, th, nt, r0, r1);
        for (int r = r0; r < r1; ++r) {
            int64_t s = 0;
            for (uint32_t p = S.ptr[r]; p < S.ptr[r + 1]; ++p) s += S.val[p] * x[S.col[p]];
            y[r] = 256 * static_cast<int64_t>(yb[r]) + s;
        }
    });
}

// ----------------------------------------------------------------------------- lotes: tablas de 16 bits
// Para un lote de L tokens (L = 16: un registro de 16 int16 por entrada), la ranura j de un bloque junta las 5
// activaciones x[32i + j]; su tabla tiene en la posición q = z + 128 la suma Σ t_i(q)·x_i de los L tokens
// (|·| ≤ 5·127 = 635). Una carga + una suma de 16 bits = 5 pesos × 16 tokens. Las 32 ranuras de un bloque ocupan
// 32·256·32 B = 256 KB (en L2); se construyen una vez por bloque y por tanda de filas, con sumas de vectores.
// Orden: tanda de filas (≤ 2048) por fuera, bloques, filas: cada peso se lee de memoria una vez.
namespace detalle {
struct MapaQ {
    uint8_t q[243];
    MapaQ() {
        for (int b = 0; b < 243; ++b) q[b] = static_cast<uint8_t>((256 * b + 242) / 243);
    }
};
inline const MapaQ& mapa_q() {
    static const MapaQ m;
    return m;
}
// construye las tablas de las 32 ranuras del bloque b: tab[j][q][16]
inline void construir_bloque(const int16_t* XT, int b, int16_t* tab) {
    const uint8_t* mq = mapa_q().q;
    for (int j = 0; j < 32; ++j) {
        __m256i a[5];
        for (int i = 0; i < 5; ++i) a[i] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(XT + (static_cast<size_t>(b) * 160 + 32 * i + j) * 16));
        __m256i v[5][3];
        for (int i = 0; i < 5; ++i) v[i][0] = _mm256_sub_epi16(_mm256_setzero_si256(), a[i]), v[i][1] = _mm256_setzero_si256(), v[i][2] = a[i];
        int16_t* T = tab + static_cast<size_t>(j) * 256 * 16;
        int idx = 0;
        for (int d0 = 0; d0 < 3; ++d0) {
            const __m256i s0 = v[0][d0];
            for (int d1 = 0; d1 < 3; ++d1) {
                const __m256i s1 = _mm256_add_epi16(s0, v[1][d1]);
                for (int d2 = 0; d2 < 3; ++d2) {
                    const __m256i s2 = _mm256_add_epi16(s1, v[2][d2]);
                    for (int d3 = 0; d3 < 3; ++d3) {
                        const __m256i s3 = _mm256_add_epi16(s2, v[3][d3]);
                        for (int d4 = 0; d4 < 3; ++d4)
                            _mm256_store_si256(reinterpret_cast<__m256i*>(T + static_cast<size_t>(mq[idx++]) * 16), _mm256_add_epi16(s3, v[4][d4]));
                    }
                }
            }
        }
    }
}
inline void acumular32(int32_t* y32, __m256i a16) {  // y32[0..15] += a16 (int16 → int32)
    __m256i lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16)), hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16, 1));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y32), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y32)), lo));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y32 + 8), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y32 + 8)), hi));
}
inline __m256i buscar32(const int8_t* zr, const int16_t* tab) {  // 32 ranuras de un bloque de una fila
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (int j = 0; j < 32; j += 4) {
        const unsigned q0 = static_cast<uint8_t>(zr[j]) ^ 0x80u, q1 = static_cast<uint8_t>(zr[j + 1]) ^ 0x80u;
        const unsigned q2 = static_cast<uint8_t>(zr[j + 2]) ^ 0x80u, q3 = static_cast<uint8_t>(zr[j + 3]) ^ 0x80u;
        a0 = _mm256_add_epi16(a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(tab + ((j + 0) * 256 + q0) * 16)));
        a1 = _mm256_add_epi16(a1, _mm256_load_si256(reinterpret_cast<const __m256i*>(tab + ((j + 1) * 256 + q1) * 16)));
        a2 = _mm256_add_epi16(a2, _mm256_load_si256(reinterpret_cast<const __m256i*>(tab + ((j + 2) * 256 + q2) * 16)));
        a3 = _mm256_add_epi16(a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(tab + ((j + 3) * 256 + q3) * 16)));
    }
    return _mm256_add_epi16(_mm256_add_epi16(a0, a1), _mm256_add_epi16(a2, a3));  // 32 × 635 = 20320: cabe
}
struct Tablas {  // alineadas a 32
    std::vector<int16_t> mem;
    int16_t* p;
    Tablas() : mem(32 * 256 * 16 + 16), p(reinterpret_cast<int16_t*>((reinterpret_cast<uintptr_t>(mem.data()) + 31) & ~uintptr_t(31))) {}
};
}  // namespace detalle

// Y[m][r] = Σ_k t_rk·X8[m][k] (exacto), m < M; tokens de 16 en 16
inline void b3_gemm(const PesosB3& P, const ActB3& A, int32_t* Y, int hilos = 1) {
    const int K = P.K, F = P.filas, NB = P.bloques;
    const size_t paso = static_cast<size_t>(NB) * 32;
    for (int m0 = 0; m0 < A.M; m0 += 16) {
        const int vm = std::min(16, A.M - m0);
        std::vector<int16_t> XT(static_cast<size_t>(K) * 16, 0);  // traspuesta: [k][16]
        for (int m = 0; m < vm; ++m)
            for (int k = 0; k < K; ++k) XT[static_cast<size_t>(k) * 16 + m] = A.x8[static_cast<size_t>(m0 + m) * K + k];
        const int nh = std::max(1, std::min(hilos, F / 64));
        piscina().ejecutar(nh, [&](int th, int nt) {
            int f0, f1;
            tramo(F, th, nt, f0, f1);
            detalle::Tablas T;
            std::vector<int32_t> y32(static_cast<size_t>(f1 - f0) * 16);
            for (int a0 = f0; a0 < f1; a0 += 2048) {  // tanda de filas
                const int a1 = std::min(f1, a0 + 2048);
                std::fill(y32.begin() + static_cast<size_t>(a0 - f0) * 16, y32.begin() + static_cast<size_t>(a1 - f0) * 16, 0);
                for (int b = 0; b < NB; ++b) {
                    detalle::construir_bloque(XT.data(), b, T.p);
                    for (int r = a0; r < a1; ++r) detalle::acumular32(&y32[static_cast<size_t>(r - f0) * 16], detalle::buscar32(P.z.data() + r * paso + static_cast<size_t>(b) * 32, T.p));
                }
            }
            for (int r = f0; r < f1; ++r)
                for (int m = 0; m < vm; ++m) Y[static_cast<size_t>(m0 + m) * F + r] = y32[static_cast<size_t>(r - f0) * 16 + m];
        });
    }
}
// 9 niveles por lotes: la misma tabla para los dos planos, y = 3·Σ t1 x + Σ t2 x
inline void b9_gemm(const PesosB9& P, const ActB3& A, int32_t* Y, int hilos = 1) {
    const int K = P.p1.K, F = P.p1.filas, NB = P.p1.bloques;
    const size_t paso = static_cast<size_t>(NB) * 32;
    for (int m0 = 0; m0 < A.M; m0 += 16) {
        const int vm = std::min(16, A.M - m0);
        std::vector<int16_t> XT(static_cast<size_t>(K) * 16, 0);
        for (int m = 0; m < vm; ++m)
            for (int k = 0; k < K; ++k) XT[static_cast<size_t>(k) * 16 + m] = A.x8[static_cast<size_t>(m0 + m) * K + k];
        const int nh = std::max(1, std::min(hilos, F / 64));
        piscina().ejecutar(nh, [&](int th, int nt) {
            int f0, f1;
            tramo(F, th, nt, f0, f1);
            detalle::Tablas T;
            std::vector<int32_t> y1(static_cast<size_t>(f1 - f0) * 16), y2(y1.size());
            for (int a0 = f0; a0 < f1; a0 += 2048) {
                const int a1 = std::min(f1, a0 + 2048);
                std::fill(y1.begin() + static_cast<size_t>(a0 - f0) * 16, y1.begin() + static_cast<size_t>(a1 - f0) * 16, 0);
                std::fill(y2.begin() + static_cast<size_t>(a0 - f0) * 16, y2.begin() + static_cast<size_t>(a1 - f0) * 16, 0);
                for (int b = 0; b < NB; ++b) {
                    detalle::construir_bloque(XT.data(), b, T.p);
                    for (int r = a0; r < a1; ++r) {
                        detalle::acumular32(&y1[static_cast<size_t>(r - f0) * 16], detalle::buscar32(P.p1.z.data() + r * paso + static_cast<size_t>(b) * 32, T.p));
                        detalle::acumular32(&y2[static_cast<size_t>(r - f0) * 16], detalle::buscar32(P.p2.z.data() + r * paso + static_cast<size_t>(b) * 32, T.p));
                    }
                }
            }
            for (int r = f0; r < f1; ++r)
                for (int m = 0; m < vm; ++m)
                    Y[static_cast<size_t>(m0 + m) * F + r] = 3 * y1[static_cast<size_t>(r - f0) * 16 + m] + y2[static_cast<size_t>(r - f0) * 16 + m];
        });
    }
}

// ----------------------------------------------------------------------------- lotes: descodificar una vez, NT tokens
// Las tablas cuestan casi lo mismo con 1 token que con 16 (32 lecturas al azar por fila y bloque en 256 KB, fuera de
// L1). Aquí, en cambio, los trits de 32 pesos se descodifican UNA vez (2 comparaciones + 2 sumas por dígito) y se
// aplican a NT ≤ 8 tokens con un maddubs + una suma cada uno: la descodificación se reparte entre los tokens.
// Orden: tanda de filas (512: sus pesos en L2) → trozo de K (12 bloques = 1920: x de 8 tokens = 15 KB, en L1) →
// grupo de 8 tokens → filas. Acumuladores de 16 bits por token, a 32 bits cada 6 bloques (ternario) o cada bloque
// (9 niveles).
namespace detalle {
constexpr int kTrozo = 12, kTanda = 512;
template <int NT>
inline void b3_tokens(const int8_t* zr, const uint8_t* xu, size_t K, int b0, int b1, int32_t* acc) {
    const __m256i c1 = _mm256_set1_epi8(-43), c2 = _mm256_set1_epi8(42), uno = _mm256_set1_epi16(1);
    __m256i a16[NT], a32[NT];
    for (int t = 0; t < NT; ++t) a16[t] = a32[t] = _mm256_setzero_si256();
    int cuenta = 0;
    for (int b = b0; b < b1; ++b) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(zr + static_cast<size_t>(b) * 32));
        const uint8_t* x = xu + static_cast<size_t>(b) * 160;
        for (int i = 0; i < 5; ++i) {
            const __m256i e = _mm256_add_epi8(_mm256_cmpgt_epi8(v, c1), _mm256_cmpgt_epi8(v, c2));
            for (int t = 0; t < NT; ++t)
                a16[t] = _mm256_add_epi16(a16[t], _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + t * K + 32 * i)), e));
            if (i < 4) v = _mm256_add_epi8(_mm256_add_epi8(v, v), v);
        }
        if (++cuenta == 6) {
            for (int t = 0; t < NT; ++t) a32[t] = _mm256_add_epi32(a32[t], _mm256_madd_epi16(a16[t], uno)), a16[t] = _mm256_setzero_si256();
            cuenta = 0;
        }
    }
    for (int t = 0; t < NT; ++t) acc[t] += b3_suma8(_mm256_add_epi32(a32[t], _mm256_madd_epi16(a16[t], uno)));
}
template <int NT>
inline void b9_tokens(const int8_t* z1, const int8_t* z2, const uint8_t* xu, size_t K, int b0, int b1, int32_t* acc) {
    const __m256i c1 = _mm256_set1_epi8(-43), c2 = _mm256_set1_epi8(42), uno = _mm256_set1_epi16(1);
    __m256i a32[NT];
    for (int t = 0; t < NT; ++t) a32[t] = _mm256_setzero_si256();
    for (int b = b0; b < b1; ++b) {
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z1 + static_cast<size_t>(b) * 32));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z2 + static_cast<size_t>(b) * 32));
        __m256i a16[NT];
        for (int t = 0; t < NT; ++t) a16[t] = _mm256_setzero_si256();
        const uint8_t* x = xu + static_cast<size_t>(b) * 160;
        for (int i = 0; i < 5; ++i) {
            const __m256i e1 = _mm256_add_epi8(_mm256_cmpgt_epi8(v1, c1), _mm256_cmpgt_epi8(v1, c2));
            const __m256i e2 = _mm256_add_epi8(_mm256_cmpgt_epi8(v2, c1), _mm256_cmpgt_epi8(v2, c2));
            const __m256i e = _mm256_add_epi8(_mm256_add_epi8(_mm256_add_epi8(e1, e1), e1), e2);
            for (int t = 0; t < NT; ++t)
                a16[t] = _mm256_add_epi16(a16[t], _mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + t * K + 32 * i)), e));
            if (i < 4) v1 = _mm256_add_epi8(_mm256_add_epi8(v1, v1), v1), v2 = _mm256_add_epi8(_mm256_add_epi8(v2, v2), v2);
        }
        for (int t = 0; t < NT; ++t) a32[t] = _mm256_add_epi32(a32[t], _mm256_madd_epi16(a16[t], uno));
    }
    for (int t = 0; t < NT; ++t) acc[t] += b3_suma8(a32[t]);
}
template <class F>
inline void por_nt(int nt, F&& f) {  // f(std::integral_constant<int, NT>)
    switch (nt) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        default: f(std::integral_constant<int, 8>{}); break;
    }
}
// recorrido común: planos = 1 (ternario) o 2 (9 niveles)
template <int PLANOS>
inline void gemm_dec(const PesosB3& P1, const PesosB3* P2, const ActB3& A, int32_t* Y, int hilos) {
    const int F = P1.filas, NB = P1.bloques, M = A.M;
    const size_t K = static_cast<size_t>(P1.K), paso = static_cast<size_t>(NB) * 32;
    const long long trabajo = static_cast<long long>(F) * NB * M;
    const int nh = std::max(1, std::min<int>(hilos, static_cast<int>(trabajo / 20000)));
    piscina().ejecutar(nh, [&](int th, int nt) {
        int f0, f1;
        tramo(F, th, nt, f0, f1);
        // acumuladores de una tanda de filas × un bloque de ≤ 64 tokens (128 KB), reutilizados entre llamadas: con M
        // grande, un acumulador filas × M se reservaba y ponía a cero en cada llamada (1 MB con M = 512)
        constexpr int kTok = 64;
        thread_local std::vector<int32_t> acc;
        acc.resize(static_cast<size_t>(kTanda) * kTok);
        for (int mb = 0; mb < M; mb += kTok) {
            const int nm = std::min(kTok, M - mb);
            for (int a0 = f0; a0 < f1; a0 += kTanda) {
                const int a1 = std::min(f1, a0 + kTanda);
                std::fill(acc.begin(), acc.begin() + static_cast<size_t>(a1 - a0) * kTok, 0);
                for (int b0 = 0; b0 < NB; b0 += kTrozo) {
                    const int b1 = std::min(NB, b0 + kTrozo);
                    for (int m0 = 0; m0 < nm; m0 += 8) {
                        const uint8_t* xu = A.xu.data() + static_cast<size_t>(mb + m0) * K;
                        por_nt(std::min(8, nm - m0), [&](auto c) {
                            constexpr int NT = decltype(c)::value;
                            for (int r = a0; r < a1; ++r) {
                                int32_t* ac = &acc[static_cast<size_t>(r - a0) * kTok + m0];
                                if constexpr (PLANOS == 1) b3_tokens<NT>(P1.z.data() + r * paso, xu, K, b0, b1, ac);
                                else b9_tokens<NT>(P1.z.data() + r * paso, P2->z.data() + r * paso, xu, K, b0, b1, ac);
                            }
                        });
                    }
                }
                for (int r = a0; r < a1; ++r) {
                    const int32_t base = PLANOS == 1 ? -128 * P1.sd[r] : -128 * (3 * P1.sd[r] + P2->sd[r]);
                    for (int m = 0; m < nm; ++m)
                        Y[static_cast<size_t>(mb + m) * F + r] = base - acc[static_cast<size_t>(r - a0) * kTok + m] - (PLANOS == 1 ? 1 : 4) * A.suma[mb + m];
                }
            }
        }
    });
}
}  // namespace detalle

// Y[m][r] = Σ_k t_rk·X8[m][k], descodificando una vez para cada 8 tokens
inline void b3_gemm_dec(const PesosB3& P, const ActB3& A, int32_t* Y, int hilos = 1) { detalle::gemm_dec<1>(P, nullptr, A, Y, hilos); }
inline void b9_gemm_dec(const PesosB9& P, const ActB3& A, int32_t* Y, int hilos = 1) { detalle::gemm_dec<2>(P.p1, &P.p2, A, Y, hilos); }

// ----------------------------------------------------------------------------- selector (docs/09 §8, medido)
// Ternario: 1 token → descodificar en registro; 2…12 → descodificar una vez para 8 tokens; ≥ 13 → tablas (empatan
// con la descodificación compartida a partir de 16). 9 niveles: la descodificación compartida gana siempre a las tablas.
inline void b3_mult(const PesosB3& P, const ActB3& A, int32_t* Y, int hilos = 1) {
    if (A.M == 1) b3_gemv(P, A, 0, Y, hilos);
    else if (A.M <= 12) b3_gemm_dec(P, A, Y, hilos);
    else b3_gemm(P, A, Y, hilos);
}
inline void b9_mult(const PesosB9& P, const ActB3& A, int32_t* Y, int hilos = 1) {
    if (A.M == 1) b9_gemv(P, A, 0, Y, hilos);
    else b9_gemm_dec(P, A, Y, hilos);
}

// ----------------------------------------------------------------------------- paso por grupo (docs/09 §12)
// La prensa con TEXTO_GRUPO=g (docs/05 §11) da un paso por grupo de g entradas seguidas de la fila (base girada).
// Con la disposición de arriba (el byte j del bloque guarda los pesos j + 32·i), el dígito i de los 32 bytes de un
// bloque son 32 pesos SEGUIDOS: un grupo de 32 es exactamente un maddubs, y uno de 16 su mitad de 128 bits. Por eso
// g = 32 y g = 16 caen solos en el registro (y 40 u 80, que caerían en límite de byte con 5 pesos seguidos por byte,
// aquí no: cruzan planos de dígito).
//
// Paso de un grupo = esc[fila]·m(δ), con δ ∈ [0, 255] (8 bits por grupo, +8/g bits por peso) y
//   m(δ) = round(2^13·2^(−δ/32)) ∈ [33, 8192]   (el código logarítmico de la prensa, s_col·2^(k/32), con δ = kmáx − k).
// El producto sigue siendo EXACTO en enteros: y[r] = Σ_g m(δ_g)·Σ_{k∈g} n_k·x8_k (int64), y la escala real es
// esc[fila]·esc_x, fuera. El paso entra sin coste de multiplicación: el madd que pasa los pares de 16 bits a 32 se
// hace con m(δ) en lugar de con 1 (_mm256_madd_epi16(p, m)), una vez por grupo.
// Para que no haga falta Σ x por grupo, el operando de pesos es −n (no −u = −(n + 4) como arriba):
//   maddubs(x + 128, −n) = −Σ n·x − 128·Σ n, y 128·Σ_g m_g·Σ_{k∈g} n_k es una constante de los pesos (corr).
// Cotas: pares |p| ≤ 2·255·4 = 2040 (9 niveles) o 510 (ternario); por carril y grupo |madd| ≤ 2·2040·8192 =
// 33 423 360, así que 60 grupos (12 bloques) caben en int32; el ternario, 255 grupos (51 bloques). Luego, a int64.
namespace detalle {
constexpr int kMantGrupo = 13;
struct MultGrupo {
    int32_t m[256];   // m(δ)
    int32_t m2[256];  // m | m << 16: un vpbroadcastd da 16 int16 iguales a m
    MultGrupo() {
        for (int d = 0; d < 256; ++d) {
            m[d] = static_cast<int32_t>(std::lround(std::ldexp(std::exp2(-d / 32.0), kMantGrupo)));
            m2[d] = m[d] | (m[d] << 16);
        }
    }
};
inline const MultGrupo& mult_grupo() {
    static const MultGrupo t;
    return t;
}
}  // namespace detalle
inline int b3_mult_grupo(int d) { return detalle::mult_grupo().m[d]; }

// Pasos de una fila (ngr valores > 0, o 0 en un grupo vacío) → esc de la fila y códigos δ (el más cercano en valor).
// Si se da `ajustados`, devuelve los pasos que usa el motor (esc·m(δ)): son con los que hay que redondear los pesos.
inline void b3_codificar_pasos(int ngr, const double* pasos, double& esc, uint8_t* d, double* ajustados = nullptr) {
    double mx = 0;
    for (int i = 0; i < ngr; ++i) mx = std::max(mx, pasos[i]);
    esc = mx > 0 ? mx / (1 << detalle::kMantGrupo) : 1.0;
    for (int i = 0; i < ngr; ++i) {
        int mejor = 255;
        if (pasos[i] > 0) {
            const int c = static_cast<int>(std::lround(-32.0 * std::log2(pasos[i] / mx)));
            double emin = 1e300;
            for (int dd = std::max(0, c - 1); dd <= std::min(255, c + 1); ++dd) {
                const double e = std::fabs(esc * b3_mult_grupo(dd) - pasos[i]);
                if (e < emin) emin = e, mejor = dd;
            }
        }
        d[i] = static_cast<uint8_t>(mejor);
        if (ajustados) ajustados[i] = esc * b3_mult_grupo(mejor);
    }
}

// Los pasos por grupo de una matriz, aparte de los pesos: el mismo PesosB3 / PesosB9 sirve con y sin grupos.
struct PasosGrupoB3 {
    int filas = 0, K = 0, g = 0, ngr = 0;  // g = 16 o 32; ngr = K/g grupos por fila
    std::vector<uint8_t> d;                // códigos δ: [fila][grupo], grupo = k/g
    std::vector<int64_t> corr;             // 128·Σ_g m(δ_g)·Σ_{k∈g} n_k por fila
    std::vector<double> esc;               // paso de la fila: el del grupo es esc·m(δ) (no lo usa el núcleo)
    // n: los niveles guardados (filas × K, fila mayor): trits para PesosB3, −4…4 para PesosB9
    bool desde(int f, int k, const int8_t* n, int gg, const uint8_t* codigos, const double* esc_fila = nullptr) {
        if ((gg != 16 && gg != 32) || k % 160 != 0) return false;
        filas = f, K = k, g = gg, ngr = k / gg;
        d.assign(codigos, codigos + static_cast<size_t>(f) * ngr);
        corr.assign(f, 0);
        esc.assign(f, 1.0);
        for (int r = 0; r < f; ++r) {
            if (esc_fila) esc[r] = esc_fila[r];
            for (int q = 0; q < ngr; ++q) {
                int64_t s = 0;
                for (int i = 0; i < g; ++i) s += n[static_cast<size_t>(r) * k + q * g + i];
                corr[r] += 128LL * b3_mult_grupo(d[static_cast<size_t>(r) * ngr + q]) * s;
            }
        }
        return true;
    }
    int mult(int r, int k) const { return b3_mult_grupo(d[static_cast<size_t>(r) * ngr + k / g]); }  // m del peso (r, k)
    double paso(int r, int q) const { return esc[r] * b3_mult_grupo(d[static_cast<size_t>(r) * ngr + q]); }
    size_t bytes() const { return d.size(); }
};

namespace detalle {
inline int64_t suma4_64(__m256i v) {
    const __m128i s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return _mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1);
}
inline __m256i a64_mas(__m256i a64, __m256i a32) {  // a64 (4 × int64) += los 8 int32 de a32
    return _mm256_add_epi64(_mm256_add_epi64(a64, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(a32))), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(a32, 1)));
}
inline int64_t suma8_64(__m256i a32) { return suma4_64(a64_mas(_mm256_setzero_si256(), a32)); }
// multiplicador del grupo del dígito i de un bloque; dr apunta a los códigos de la fila en ese bloque
// (t = mult_grupo().m2, sacado por quien llama: la guarda del static local dentro del bucle impedía desenrollarlo)
template <int G>
inline __m256i mult_vec(const int32_t* t, const uint8_t* dr, int i) {
    if constexpr (G == 32) return _mm256_set1_epi32(t[dr[i]]);
    else return _mm256_set_m128i(_mm_set1_epi32(t[dr[2 * i + 1]]), _mm_set1_epi32(t[dr[2 * i]]));  // bytes 0–15 | 16–31
}
// −n del dígito actual: ternario e + 1 (e = −d); 9 niveles 3·e1 + e2 + 4
template <int PLANOS>
inline __m256i menos_n(__m256i v1, __m256i v2, __m256i c1, __m256i c2, __m256i kw) {
    const __m256i e1 = _mm256_add_epi8(_mm256_cmpgt_epi8(v1, c1), _mm256_cmpgt_epi8(v1, c2));
    if constexpr (PLANOS == 1) {
        (void)v2;
        return _mm256_add_epi8(e1, kw);
    } else {
        const __m256i e2 = _mm256_add_epi8(_mm256_cmpgt_epi8(v2, c1), _mm256_cmpgt_epi8(v2, c2));
        return _mm256_add_epi8(_mm256_add_epi8(_mm256_add_epi8(_mm256_add_epi8(e1, e1), e1), e2), kw);
    }
}
inline __m256i triplicar(__m256i v) { return _mm256_add_epi8(_mm256_add_epi8(v, v), v); }
// un token, R filas a la vez: out[r] = Σ_g m_g·Σ (x8 + 128)·(−n)
template <int PLANOS, int G, int R>
inline void bg_filas(const int8_t* z1, const int8_t* z2, size_t paso, const uint8_t* d0, size_t ngr, const uint8_t* xu, int bloques, int64_t* out, const int32_t* lut) {
    constexpr int kVac = PLANOS == 1 ? 51 : 12;  // bloques entre pasos a int64 (cotas arriba)
    constexpr int GB = 160 / G;                  // grupos por bloque
    const __m256i c1 = _mm256_set1_epi8(-43), c2 = _mm256_set1_epi8(42), kw = _mm256_set1_epi8(PLANOS == 1 ? 1 : 4);
    __m256i a32[R], a64[R];
    for (int r = 0; r < R; ++r) a32[r] = a64[r] = _mm256_setzero_si256();
    int cuenta = 0;
    for (int b = 0; b < bloques; ++b) {
        __m256i v1[R], v2[R];
        for (int r = 0; r < R; ++r) {
            v1[r] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z1 + r * paso + static_cast<size_t>(b) * 32));
            v2[r] = PLANOS == 1 ? v1[r] : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z2 + r * paso + static_cast<size_t>(b) * 32));
        }
        const uint8_t* x = xu + static_cast<size_t>(b) * 160;
#pragma GCC unroll 5
        for (int i = 0; i < 5; ++i) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + 32 * i));
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r) {
                const __m256i w = menos_n<PLANOS>(v1[r], v2[r], c1, c2, kw);
                const __m256i mv = mult_vec<G>(lut, d0 + r * ngr + static_cast<size_t>(b) * GB, i);
                a32[r] = _mm256_add_epi32(a32[r], _mm256_madd_epi16(_mm256_maddubs_epi16(xv, w), mv));
                if (i < 4) {
                    v1[r] = triplicar(v1[r]);
                    if constexpr (PLANOS == 2) v2[r] = triplicar(v2[r]);
                }
            }
        }
        if (++cuenta == kVac) {
            for (int r = 0; r < R; ++r) a64[r] = a64_mas(a64[r], a32[r]), a32[r] = _mm256_setzero_si256();
            cuenta = 0;
        }
    }
    for (int r = 0; r < R; ++r) out[r] = suma4_64(a64_mas(a64[r], a32[r]));
}
template <int PLANOS, int G>
inline void bg_gemv(const PesosB3& P1, const PesosB3* P2, const PasosGrupoB3& S, const ActB3& A, int m, int64_t* y, int hilos) {
    constexpr int R = PLANOS == 1 ? 4 : 2;
    const uint8_t* xu = A.xu.data() + static_cast<size_t>(m) * A.K;
    const size_t paso = static_cast<size_t>(P1.bloques) * 32, ngr = static_cast<size_t>(S.ngr);
    const int8_t* z2 = PLANOS == 2 ? P2->z.data() : nullptr;
    const int grupos = P1.filas / R;
    const int32_t* lut = mult_grupo().m2;
    piscina().ejecutar(std::min(hilos, std::max(1, grupos / (PLANOS == 1 ? 16 : 32))), [&](int th, int nt) {
        int g0, g1;
        tramo(grupos, th, nt, g0, g1);
        for (int g = g0; g < g1; ++g) {
            int64_t o[R];
            const size_t f0 = static_cast<size_t>(g) * R;
            bg_filas<PLANOS, G, R>(P1.z.data() + f0 * paso, z2 ? z2 + f0 * paso : nullptr, paso, S.d.data() + f0 * ngr, ngr, xu, P1.bloques, o, lut);
            for (int r = 0; r < R; ++r) y[f0 + r] = -o[r] - S.corr[f0 + r];
        }
    });
    for (int r = grupos * R; r < P1.filas; ++r) {
        int64_t o;
        const size_t f0 = static_cast<size_t>(r);
        bg_filas<PLANOS, G, 1>(P1.z.data() + f0 * paso, z2 ? z2 + f0 * paso : nullptr, paso, S.d.data() + f0 * ngr, ngr, xu, P1.bloques, &o, lut);
        y[r] = -o - S.corr[r];
    }
}
// lotes: los trits y −n de 32 pesos se sacan UNA vez, y el multiplicador del grupo también; por token, un maddubs,
// un madd y una suma. b1 − b0 ≤ kTrozo = 12 bloques = 60 grupos: cabe en int32 sin pasos intermedios.
static_assert(kTrozo * 5LL * 2 * 2040 * (1 << kMantGrupo) < 2147483648LL, "el trozo de K no cabe en int32 con grupos");
template <int PLANOS, int G, int NT>
inline void bg_tokens(const int8_t* z1, const int8_t* z2, const uint8_t* dr, const uint8_t* xu, size_t K, int b0, int b1, int64_t* acc, const int32_t* lut) {
    constexpr int GB = 160 / G;
    const __m256i c1 = _mm256_set1_epi8(-43), c2 = _mm256_set1_epi8(42), kw = _mm256_set1_epi8(PLANOS == 1 ? 1 : 4);
    __m256i a32[NT];
    for (int t = 0; t < NT; ++t) a32[t] = _mm256_setzero_si256();
    for (int b = b0; b < b1; ++b) {
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z1 + static_cast<size_t>(b) * 32));
        __m256i v2 = PLANOS == 1 ? v1 : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(z2 + static_cast<size_t>(b) * 32));
        const uint8_t* x = xu + static_cast<size_t>(b) * 160;
        const uint8_t* db = dr + static_cast<size_t>(b) * GB;
        // desenrollar a la fuerza: ternario −5…−10 %, 9 niveles +2…+6 % (medido, docs/09 §12): sólo en el ternario
        if constexpr (PLANOS == 1) {
#pragma GCC unroll 5
            for (int i = 0; i < 5; ++i) {
                const __m256i w = menos_n<PLANOS>(v1, v2, c1, c2, kw), mv = mult_vec<G>(lut, db, i);
#pragma GCC unroll 8
                for (int t = 0; t < NT; ++t)
                    a32[t] = _mm256_add_epi32(a32[t], _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + t * K + 32 * i)), w), mv));
                if (i < 4) v1 = triplicar(v1);
            }
        } else {
            for (int i = 0; i < 5; ++i) {
                const __m256i w = menos_n<PLANOS>(v1, v2, c1, c2, kw), mv = mult_vec<G>(lut, db, i);
                for (int t = 0; t < NT; ++t)
                    a32[t] = _mm256_add_epi32(a32[t], _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + t * K + 32 * i)), w), mv));
                if (i < 4) v1 = triplicar(v1), v2 = triplicar(v2);
            }
        }
    }
    for (int t = 0; t < NT; ++t) acc[t] += suma8_64(a32[t]);
}
// el recorrido de gemm_dec (tanda de filas → trozo de K → bloque de 64 tokens → 8 tokens → filas), con int64
template <int PLANOS, int G>
inline void bg_gemm_dec(const PesosB3& P1, const PesosB3* P2, const PasosGrupoB3& S, const ActB3& A, int64_t* Y, int hilos) {
    const int F = P1.filas, NB = P1.bloques, M = A.M;
    const size_t K = static_cast<size_t>(P1.K), paso = static_cast<size_t>(NB) * 32, ngr = static_cast<size_t>(S.ngr);
    const int8_t* z2 = PLANOS == 2 ? P2->z.data() : nullptr;
    const long long trabajo = static_cast<long long>(F) * NB * M;
    const int nh = std::max(1, std::min<int>(hilos, static_cast<int>(trabajo / 20000)));
    const int32_t* lut = mult_grupo().m2;
    piscina().ejecutar(nh, [&](int th, int nt) {
        int f0, f1;
        tramo(F, th, nt, f0, f1);
        constexpr int kTok = 64;
        thread_local std::vector<int64_t> acc;
        acc.resize(static_cast<size_t>(kTanda) * kTok);
        for (int mb = 0; mb < M; mb += kTok) {
            const int nm = std::min(kTok, M - mb);
            for (int a0 = f0; a0 < f1; a0 += kTanda) {
                const int a1 = std::min(f1, a0 + kTanda);
                std::fill(acc.begin(), acc.begin() + static_cast<size_t>(a1 - a0) * kTok, 0);
                for (int b0 = 0; b0 < NB; b0 += kTrozo) {
                    const int b1 = std::min(NB, b0 + kTrozo);
                    for (int m0 = 0; m0 < nm; m0 += 8) {
                        const uint8_t* xu = A.xu.data() + static_cast<size_t>(mb + m0) * K;
                        por_nt(std::min(8, nm - m0), [&](auto c) {
                            constexpr int NT = decltype(c)::value;
                            for (int r = a0; r < a1; ++r)
                                bg_tokens<PLANOS, G, NT>(P1.z.data() + r * paso, z2 ? z2 + r * paso : nullptr, S.d.data() + r * ngr, xu, K, b0, b1,
                                                         &acc[static_cast<size_t>(r - a0) * kTok + m0], lut);
                        });
                    }
                }
                for (int r = a0; r < a1; ++r)
                    for (int m = 0; m < nm; ++m) Y[static_cast<size_t>(mb + m) * F + r] = -acc[static_cast<size_t>(r - a0) * kTok + m] - S.corr[r];
            }
        }
    });
}
}  // namespace detalle

// y[r] = Σ_g m(δ_g)·Σ_{k∈g} n_rk·x8_k, exacto (int64). Real: y·esc[r]·esc_x. Grupos de 16 o 32 (S.g).
inline void b3g_gemv(const PesosB3& P, const PasosGrupoB3& S, const ActB3& A, int m, int64_t* y, int hilos = 1) {
    if (S.g == 16) detalle::bg_gemv<1, 16>(P, nullptr, S, A, m, y, hilos);
    else detalle::bg_gemv<1, 32>(P, nullptr, S, A, m, y, hilos);
}
inline void b9g_gemv(const PesosB9& P, const PasosGrupoB3& S, const ActB3& A, int m, int64_t* y, int hilos = 1) {
    if (S.g == 16) detalle::bg_gemv<2, 16>(P.p1, &P.p2, S, A, m, y, hilos);
    else detalle::bg_gemv<2, 32>(P.p1, &P.p2, S, A, m, y, hilos);
}
// Y[m][r], descodificando una vez para cada 8 tokens. (Las tablas no sirven con grupos: cada entrada suma 5 pesos de
// 5 grupos distintos.)
inline void b3g_gemm_dec(const PesosB3& P, const PasosGrupoB3& S, const ActB3& A, int64_t* Y, int hilos = 1) {
    if (S.g == 16) detalle::bg_gemm_dec<1, 16>(P, nullptr, S, A, Y, hilos);
    else detalle::bg_gemm_dec<1, 32>(P, nullptr, S, A, Y, hilos);
}
inline void b9g_gemm_dec(const PesosB9& P, const PasosGrupoB3& S, const ActB3& A, int64_t* Y, int hilos = 1) {
    if (S.g == 16) detalle::bg_gemm_dec<2, 16>(P.p1, &P.p2, S, A, Y, hilos);
    else detalle::bg_gemm_dec<2, 32>(P.p1, &P.p2, S, A, Y, hilos);
}
// selector: 1 token → en registro; si no, una vez para 8 tokens
inline void b3g_mult(const PesosB3& P, const PasosGrupoB3& S, const ActB3& A, int64_t* Y, int hilos = 1) {
    if (A.M == 1) b3g_gemv(P, S, A, 0, Y, hilos);
    else b3g_gemm_dec(P, S, A, Y, hilos);
}
inline void b9g_mult(const PesosB9& P, const PasosGrupoB3& S, const ActB3& A, int64_t* Y, int hilos = 1) {
    if (A.M == 1) b9g_gemv(P, S, A, 0, Y, hilos);
    else b9g_gemm_dec(P, S, A, Y, hilos);
}

}  // namespace ng
