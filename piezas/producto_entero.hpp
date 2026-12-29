// Nex Gen (Claude) — piezas/producto_entero.hpp  (pieza desacoplable; docs/73)
// El CONTRATO que cumple cualquier acelerador (GPU u otro) y su comprobación. No depende del motor.
//
// Contrato («producto entero por bloques»), sobre el formato de nucleo/q4.hpp (pesos de 4 bits en bloques de 64):
//     S[t][n][k] = Σ_{j<64} c[n][64k+j] · xq[t][64k+j]      c ∈ [−8, 7] (nibble − 8),  xq int16,  S int32
// Es EXACTO: |S| ≤ 64·8·32767 < 2²⁵. No hay redondeo, así que dos máquinas distintas tienen que dar los MISMOS bits.
// La parte en coma flotante (escala del bloque) NO entra en el contrato: se hace después, en la CPU (epilogo()).
//
// Por qué así y no «los mismos bits que el núcleo oficial» (docs/73 §2): el núcleo oficial (q4::fila_x16) convierte a
// float los 8 carriles de pmaddwd por separado y acumula con FMA carril a carril. Reproducir esos bits obliga al
// acelerador a devolver 8 enteros por bloque (32 bytes: lo mismo que pesan los pesos del bloque) y no ahorra nada.
// Con la suma entera del bloque (4 bytes) el acelerador devuelve 8 veces menos y el resultado es MÁS exacto (la suma
// se hace entera antes de pasar a float); a cambio difiere del oficial en el redondeo (medido en gpu_check).
//
// Certificado (Freivalds modular; R. Freivalds 1977): con r al azar en Z_p^N, p = 2⁶¹ − 1, y u_j = Σ_n r_n·c[n][j] mod p
// (una vez por matriz, en la CPU), para cada bloque k se comprueba
//     Σ_n r_n·S[n][k]  ≡  Σ_{j∈k} u_j·xq[j]   (mod p)
// en O(N·B + K) en vez de O(N·K). Si S tiene CUALQUIER error en el bloque, la comprobación lo deja pasar con
// probabilidad exactamente 1/p ≈ 4,3·10⁻¹⁹ (r uniforme e independiente del error). Es aritmética exacta: no hay
// tolerancia que ajustar, a diferencia del Freivalds en coma flotante de nucleo/freivalds.hpp (docs/30 §1).
// Idea de ABFT (Huang y Abraham 1984: sumas de comprobación para productos en hardware que falla) llevada a un cuerpo primo.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

namespace ng::piezas {

struct MatrizQ4 {            // vista de una matriz en el formato de nucleo/q4.hpp
    int N = 0, K = 0;        // filas, columnas (K múltiplo de 64)
    const uint8_t* cod = nullptr;  // N·K/2 bytes
    int B() const { return K / 64; }
    // el código del elemento j de la fila n: byte i del bloque lleva el elemento i (nibble bajo) y el i+32 (alto)
    int c(int n, int j) const {
        const int k = j / 64, i = j % 64;
        const uint8_t b = cod[static_cast<size_t>(n) * (K / 2) + 32 * k + (i & 31)];
        return static_cast<int>(i < 32 ? (b & 15) : (b >> 4)) - 8;
    }
};

// Referencia: lo más simple posible (la que define el contrato)
inline void producto_ref(const MatrizQ4& M, const int16_t* xq, int T, int32_t* S) {
    const int B = M.B();
    for (int t = 0; t < T; ++t)
        for (int n = 0; n < M.N; ++n) {
            const uint8_t* fila = M.cod + static_cast<size_t>(n) * (M.K / 2);
            for (int k = 0; k < B; ++k) {
                const uint8_t* cb = fila + 32 * k;
                const int16_t* xb = xq + static_cast<size_t>(t) * M.K + 64 * k;
                int32_t s = 0;
                for (int i = 0; i < 32; ++i) s += (static_cast<int>(cb[i] & 15) - 8) * xb[i] + (static_cast<int>(cb[i] >> 4) - 8) * xb[i + 32];
                S[(static_cast<size_t>(t) * M.N + n) * B + k] = s;
            }
        }
}

// La parte en coma flotante, definida UNA vez para cualquier acelerador: y[n] = Σ_k float(S[n][k])·(e[n][k]·fx[k]),
// con una FMA por bloque, en orden creciente de k. Determinista: mismos S → mismos bits en cualquier máquina IEEE.
inline void epilogo(const int32_t* S, const float* e, const float* fx, int N, int B, float* y) {
    for (int n = 0; n < N; ++n) {
        float acc = 0;
        for (int k = 0; k < B; ++k) acc = __builtin_fmaf(static_cast<float>(S[static_cast<size_t>(n) * B + k]), e[static_cast<size_t>(n) * B + k] * fx[k], acc);
        y[n] = acc;
    }
}

// ---------------------------------------------------------------------------------------------- certificado modular
struct CertificadoProducto {
    static constexpr uint64_t P = (1ull << 61) - 1;
    static uint64_t reducir(unsigned __int128 x) {  // x mod 2⁶¹ − 1
        uint64_t r = static_cast<uint64_t>(x & P) + static_cast<uint64_t>((x >> 61) & P) + static_cast<uint64_t>(x >> 122);
        r = (r & P) + (r >> 61);
        return r >= P ? r - P : r;
    }
    int N = 0, K = 0;
    std::vector<uint64_t> r, u;  // r: N valores en [0, p); u_j = Σ_n r_n·c[n][j] mod p
    // una pasada por la matriz (O(N·K)), una sola vez. La semilla debe ser imprevisible para quien pueda manipular S.
    void preparar(const MatrizQ4& M, uint64_t semilla) {
        N = M.N, K = M.K;
        r.resize(static_cast<size_t>(N)), u.assign(static_cast<size_t>(K), 0);
        uint64_t z = semilla;
        auto azar = [&] {
            z += 0x9E3779B97F4A7C15ull;
            uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull, x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            return x ^ (x >> 31);
        };
        for (auto& v : r) {
            do v = azar() & P; while (v == P);  // uniforme en [0, p)
        }
        std::vector<unsigned __int128> acc(static_cast<size_t>(K), 0);  // Σ r_n·(c + 8) < 2⁶¹·15·N: cabe de sobra
        uint64_t sr = 0;
        for (int n = 0; n < N; ++n) {
            const uint8_t* fila = M.cod + static_cast<size_t>(n) * (K / 2);
            const uint64_t rn = r[static_cast<size_t>(n)];
            sr = reducir(static_cast<unsigned __int128>(sr) + rn);
            for (int k = 0; k < K / 64; ++k)
                for (int i = 0; i < 32; ++i) {
                    const uint8_t b = fila[32 * k + i];
                    acc[static_cast<size_t>(64 * k + i)] += static_cast<unsigned __int128>(rn) * (b & 15);
                    acc[static_cast<size_t>(64 * k + i + 32)] += static_cast<unsigned __int128>(rn) * (b >> 4);
                }
        }
        const uint64_t ocho_sr = reducir(static_cast<unsigned __int128>(sr) * 8);  // Σ r_n·8
        for (int j = 0; j < K; ++j) {
            const uint64_t a = reducir(acc[static_cast<size_t>(j)]);
            u[static_cast<size_t>(j)] = a >= ocho_sr ? a - ocho_sr : a + P - ocho_sr;  // Σ r_n·(nibble − 8)
        }
    }
    // comprueba S (N × B) de UN vector xq; devuelve el primer bloque que no cuadra, o −1 si todos cuadran
    int comprobar(const int32_t* S, const int16_t* xq) const {
        const int B = K / 64;
        std::vector<__int128> izq(static_cast<size_t>(B), 0);  // |Σ r_n·S| < 2⁶¹·2²⁵·N: cabe
        for (int n = 0; n < N; ++n) {
            const __int128 rn = static_cast<__int128>(r[static_cast<size_t>(n)]);
            const int32_t* s = S + static_cast<size_t>(n) * B;
            for (int k = 0; k < B; ++k) izq[static_cast<size_t>(k)] += rn * s[k];
        }
        for (int k = 0; k < B; ++k) {
            __int128 der = 0;
            for (int i = 0; i < 64; ++i) der += static_cast<__int128>(u[static_cast<size_t>(64 * k + i)]) * xq[64 * k + i];
            if (mod(izq[static_cast<size_t>(k)]) != mod(der)) return k;
        }
        return -1;
    }
    static uint64_t mod(__int128 x) {  // con signo
        if (x >= 0) return reducir(static_cast<unsigned __int128>(x));
        const uint64_t m = reducir(static_cast<unsigned __int128>(-x));
        return m ? P - m : 0;
    }
};

}  // namespace ng::piezas
