// Nex Gen (Claude) — nucleo/q9.hpp
// Pesos de 9 niveles para matrices grandes (los expertos del Qwen4-35B, docs/16): giro de Hadamard en el índice de
// entrada, paso de mínimo error por fila, redondeo (RTN) o GPTQ por bloques en float con AVX2, y el archivo .q9.
//
//   · Rejilla: k·paso, k = −4…4 (los 9 valores de dos trits equilibrados, docs/05 §7).
//   · Giro: y = H·(D⊙w)/√n por fila (D: signos de una semilla). Es ortogonal: w·x = y·x' con x' = H·(D⊙x)/√n, así
//     que basta girar la ENTRADA una vez por capa (todos los expertos de una capa comparten D) y usar los pesos
//     girados tal cual; nunca hace falta deshacer el giro de los pesos.
//   · GPTQ (Frantar et al. 2022): por cada entrada i, en orden, se redondea la columna i y su error se reparte sobre
//     las entradas que faltan con U, el factor de Cholesky superior de H⁻¹ (H⁻¹ = UᵀU). Igual que
//     mediciones/texto.cpp (gptq) pero por bloques de 128 entradas: dentro del bloque fila a fila (las filas son
//     independientes), y el resto con un producto de matrices. U sale sin invertir H entera dos veces: con J la
//     inversión del orden, chol(J H J) = L̃ ⇒ H = V Vᵀ con V = J L̃ J (superior) ⇒ U = V⁻¹ = J L̃⁻¹ J.
//   · Archivo .q9: cabecera de 4096 B y un registro por (capa, experto), alineado a 4096, en el orden del cálculo
//     (capa a capa). Cada fila: paso (float) + niveles de 5 en 5 en palabras de 16 bits (9⁵ = 59049 < 65536):
//     3,2 bits por peso, lo mismo que el motor base 3 a 2 trits por peso y 5 trits por byte.
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace ng::q9 {

inline void para(int n, int hilos, const std::function<void(int, int)>& f) {
    const int h = std::min(hilos, std::max(1, n));
    if (h == 1) { f(0, n); return; }
    std::vector<std::thread> th;
    for (int i = 0; i < h; ++i) th.emplace_back(f, static_cast<int>(static_cast<int64_t>(n) * i / h), static_cast<int>(static_cast<int64_t>(n) * (i + 1) / h));
    for (auto& t : th) t.join();
}

// ----------------------------------------------------------------------------- giro
inline void fwht(float* x, int n) {
    for (int l = 1; l < n; l <<= 1)
        for (int i = 0; i < n; i += 2 * l)
            for (int j = i; j < i + l; ++j) {
                const float a = x[j], b = x[j + l];
                x[j] = a + b, x[j + l] = a - b;
            }
}
// signos ±1 de la semilla (splitmix64)
inline std::vector<float> signos(uint64_t semilla, int n) {
    std::vector<float> d(n);
    uint64_t s = semilla * 0x9E3779B97F4A7C15ull + 1;
    for (int i = 0; i < n; ++i) {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull, z = (z ^ (z >> 27)) * 0x94D049BB133111EBull, z ^= z >> 31;
        d[i] = (z >> 63) ? -1.f : 1.f;
    }
    return d;
}
// semilla de cada capa y matriz: 0 = gate_up (entrada 2048), 1 = down (entrada 512)
inline uint64_t semilla(int capa, int matriz) { return 0x51A9000ull + 2ull * static_cast<uint64_t>(capa) + static_cast<uint64_t>(matriz); }
// semilla de los signos de una matriz densa por su nombre (FNV-1a de 64 bits; formato q9fila de nxlm2, docs/19)
inline uint64_t semilla_nombre(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}
// v ← H·(D⊙v)/√n
inline void girar(float* v, int n, const float* D) {
    for (int i = 0; i < n; ++i) v[i] *= D[i];
    fwht(v, n);
    const float s = 1.f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) v[i] *= s;
}

// ----------------------------------------------------------------------------- rejilla de 9 niveles
constexpr int L = 4;
inline int nivel(float w, float paso) {
    if (paso <= 0) return 0;
    const float t = std::nearbyint(w / paso);
    return static_cast<int>(std::max(-4.f, std::min(4.f, t)));
}
// paso de mínimo error cuadrático de la fila: 71 candidatos entre 0,3 y 1,0 de máx/4 (como texto.cpp)
inline float paso_min_error(const float* w, int n) {
    float mx = 0;
    for (int i = 0; i < n; ++i) mx = std::max(mx, std::fabs(w[i]));
    if (mx == 0) return 0;
    float mejor = mx / L;
    double emin = 1e300;
    for (int k = 0; k <= 70; ++k) {
        const float p = (0.3f + 0.01f * k) * mx / L, ip = 1.f / p;
        const __m256 vp = _mm256_set1_ps(p), vip = _mm256_set1_ps(ip), lo = _mm256_set1_ps(-4.f), hi = _mm256_set1_ps(4.f);
        __m256 acc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 x = _mm256_loadu_ps(w + i);
            __m256 t = _mm256_round_ps(_mm256_mul_ps(x, vip), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            t = _mm256_max_ps(lo, _mm256_min_ps(hi, t));
            const __m256 d = _mm256_fnmadd_ps(t, vp, x);
            acc = _mm256_fmadd_ps(d, d, acc);
        }
        float buf[8];
        _mm256_storeu_ps(buf, acc);
        double e = 0;
        for (float b : buf) e += b;
        for (; i < n; ++i) { const float d = w[i] - nivel(w[i], p) * p; e += static_cast<double>(d) * d; }
        if (e < emin) emin = e, mejor = p;
    }
    return mejor;
}

// ----------------------------------------------------------------------------- álgebra para GPTQ (double)
// Cholesky inferior en el sitio, por filas (productos escalares contiguos), con hilos. false si no es definida positiva.
inline bool cholesky(std::vector<double>& A, int n, int hilos) {
    for (int j = 0; j < n; ++j) {
        double* Aj = &A[static_cast<size_t>(j) * n];
        double s = Aj[j];
        for (int k = 0; k < j; ++k) s -= Aj[k] * Aj[k];
        if (!(s > 0)) return false;
        const double d = std::sqrt(s);
        Aj[j] = d;
        const int resto = n - j - 1;
        auto fila = [&](int a, int b) {
            for (int i = j + 1 + a; i < j + 1 + b; ++i) {
                double* Ai = &A[static_cast<size_t>(i) * n];
                double t = Ai[j];
                for (int k = 0; k < j; ++k) t -= Ai[k] * Aj[k];
                Ai[j] = t / d;
            }
        };
        if (resto > 256 && hilos > 1) para(resto, hilos, fila);
        else fila(0, resto);
    }
    for (int i = 0; i < n; ++i)
        for (int k = i + 1; k < n; ++k) A[static_cast<size_t>(i) * n + k] = 0.0;
    return true;
}
// U (superior, H⁻¹ = UᵀU) en float, por filas: U[i*n + j], j ≥ i. H entra ya amortiguada. false si falla.
inline bool factor_inverso(const std::vector<double>& H, int n, std::vector<float>& U, int hilos) {
    std::vector<double> A(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) A[static_cast<size_t>(i) * n + j] = H[static_cast<size_t>(n - 1 - i) * n + (n - 1 - j)];  // J H J
    if (!cholesky(A, n, hilos)) return false;
    // X = L̃⁻¹ (inferior), por columnas c guardadas como filas de Y = Xᵀ: X_ic = (δ_ic − Σ_{k=c}^{i−1} L̃_ik X_kc) / L̃_ii
    std::vector<double> Y(static_cast<size_t>(n) * n, 0.0);
    para(n, hilos, [&](int c0, int c1) {
        for (int c = c0; c < c1; ++c) {
            double* y = &Y[static_cast<size_t>(c) * n];
            for (int i = c; i < n; ++i) {
                const double* Li = &A[static_cast<size_t>(i) * n];
                double s = (i == c) ? 1.0 : 0.0;
                for (int k = c; k < i; ++k) s -= Li[k] * y[k];
                y[i] = s / Li[i];
            }
        }
    });
    // U = J X J: U_ij = X_{n−1−i, n−1−j} = Y[(n−1−j)][(n−1−i)]
    U.assign(static_cast<size_t>(n) * n, 0.f);
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) U[static_cast<size_t>(i) * n + j] = static_cast<float>(Y[static_cast<size_t>(n - 1 - j) * n + (n - 1 - i)]);
    return true;
}
// H ← R H Rᵀ (R = giro de Hadamard con signos D), en el sitio (n×n, double)
inline void girar_hessiana(std::vector<double>& H, int n, const float* D) {
    std::vector<float> v(n);
    const double s = 1.0 / std::sqrt(static_cast<double>(n));
    for (int pasada = 0; pasada < 2; ++pasada) {  // filas, luego columnas (H es simétrica: girar filas y trasponer)
        for (int r = 0; r < n; ++r) {
            double* h = &H[static_cast<size_t>(r) * n];
            for (int i = 0; i < n; ++i) v[i] = static_cast<float>(h[i]) * D[i];
            fwht(v.data(), n);
            for (int i = 0; i < n; ++i) h[i] = v[i] * s;
        }
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) std::swap(H[static_cast<size_t>(i) * n + j], H[static_cast<size_t>(j) * n + i]);
    }
}
// amortiguación: entradas muertas → 1 (y su peso no importa), y + 1 % de la media de la diagonal
inline void amortiguar(std::vector<double>& H, int n, double frac = 0.01) {
    double md = 0;
    for (int i = 0; i < n; ++i) md += H[static_cast<size_t>(i) * n + i];
    md = std::max(md / n, 1e-30);
    for (int i = 0; i < n; ++i) {
        double& h = H[static_cast<size_t>(i) * n + i];
        if (h <= 1e-12 * md) h = md;
        h += frac * md;
    }
}

// ----------------------------------------------------------------------------- cuantizar una matriz
// W: filas × n (filas = salidas), YA girada. Sale: niveles (filas × n, −4…4) y paso por fila; W queda con los valores
// de la rejilla (paso·nivel). U vacía → redondeo al más cercano (RTN); si no, GPTQ con ese factor.
inline void cuantizar(float* W, int filas, int n, const std::vector<float>& U, int8_t* niv, float* paso, int hilos) {
    para(filas, hilos, [&](int a, int b) {
        for (int r = a; r < b; ++r) paso[r] = paso_min_error(W + static_cast<size_t>(r) * n, n);
    });
    if (U.empty()) {
        para(filas, hilos, [&](int a, int b) {
            for (int r = a; r < b; ++r) {
                float* w = W + static_cast<size_t>(r) * n;
                int8_t* q = niv + static_cast<size_t>(r) * n;
                for (int i = 0; i < n; ++i) q[i] = static_cast<int8_t>(nivel(w[i], paso[r])), w[i] = q[i] * paso[r];
            }
        });
        return;
    }
    constexpr int B = 128;
    std::vector<float> E(static_cast<size_t>(filas) * B), Ut;
    for (int b0 = 0; b0 < n; b0 += B) {
        const int b1 = std::min(n, b0 + B), nb = b1 - b0;
        // dentro del bloque, fila a fila
        para(filas, hilos, [&](int a, int b) {
            for (int r = a; r < b; ++r) {
                float* w = W + static_cast<size_t>(r) * n;
                int8_t* q = niv + static_cast<size_t>(r) * n;
                float* e = &E[static_cast<size_t>(r) * B];
                for (int i = b0; i < b1; ++i) {
                    const float* Ui = &U[static_cast<size_t>(i) * n];
                    const int k = nivel(w[i], paso[r]);
                    const float qq = k * paso[r], err = (w[i] - qq) / Ui[i];
                    q[i] = static_cast<int8_t>(k), w[i] = qq, e[i - b0] = err;
                    for (int j = i + 1; j < b1; ++j) w[j] -= Ui[j] * err;
                }
            }
        });
        // el resto: W[:, b1:] −= E · U[b0:b1, b1:]
        const int resto = n - b1;
        if (resto <= 0) continue;
        Ut.assign(static_cast<size_t>(resto) * nb, 0.f);  // Ut[j][i] = U[b0+i][b1+j]
        for (int i = 0; i < nb; ++i)
            for (int j = 0; j < resto; ++j) Ut[static_cast<size_t>(j) * nb + i] = U[static_cast<size_t>(b0 + i) * n + b1 + j];
        para(filas, hilos, [&](int a, int b) {
            for (int r = a; r < b; ++r) {
                float* w = W + static_cast<size_t>(r) * n + b1;
                const float* e = &E[static_cast<size_t>(r) * B];
                for (int j = 0; j < resto; ++j) {
                    const float* u = &Ut[static_cast<size_t>(j) * nb];
                    __m256 acc = _mm256_setzero_ps();
                    int i = 0;
                    for (; i + 8 <= nb; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(e + i), _mm256_loadu_ps(u + i), acc);
                    float buf[8];
                    _mm256_storeu_ps(buf, acc);
                    float s = buf[0] + buf[1] + buf[2] + buf[3] + buf[4] + buf[5] + buf[6] + buf[7];
                    for (; i < nb; ++i) s += e[i] * u[i];
                    w[j] -= s;
                }
            }
        });
    }
}

// ----------------------------------------------------------------------------- archivo .q9
constexpr uint32_t MAGIA = 0x39514E47;  // "GNQ9"
inline int palabras(int n) { return (n + 4) / 5; }
inline size_t bytes_fila(int n) { return 4 + 2 * static_cast<size_t>(palabras(n)); }
struct Forma {
    int capas = 40, expertos = 256, D = 2048, I = 512;  // gate_up: 2I × D; down: D × I
    size_t bytes_gu() const { return static_cast<size_t>(2 * I) * bytes_fila(D); }
    size_t bytes_dn() const { return static_cast<size_t>(D) * bytes_fila(I); }
    size_t registro() const { return (bytes_gu() + bytes_dn() + 4095) / 4096 * 4096; }
    uint64_t desplazamiento(int l, int e) const { return 4096 + (static_cast<uint64_t>(l) * expertos + e) * registro(); }
};
struct Cabecera {
    uint32_t magia = MAGIA, version = 1;
    int32_t capas, expertos, D, I;
    uint64_t registro;
    char metodo[64] = {};
};
// una matriz (filas × n) de niveles y pasos → bytes
inline void empaquetar(const int8_t* niv, const float* paso, int filas, int n, uint8_t* sal) {
    const int P = palabras(n);
    for (int r = 0; r < filas; ++r) {
        uint8_t* f = sal + static_cast<size_t>(r) * bytes_fila(n);
        std::memcpy(f, &paso[r], 4);
        uint16_t* w = reinterpret_cast<uint16_t*>(f + 4);
        for (int p = 0; p < P; ++p) {
            uint32_t v = 0;
            for (int k = 4; k >= 0; --k) {
                const int i = 5 * p + k;
                v = v * 9 + static_cast<uint32_t>((i < n ? niv[static_cast<size_t>(r) * n + i] : 0) + 4);
            }
            std::memcpy(&w[p], &v, 2);
        }
    }
}
// tabla de descompresión: palabra → 5 niveles (−4…4) en float
// Las 65 536 palabras posibles: una palabra ≥ 59049 sólo sale de un .q9 dañado y da NaN (lo delatan Freivalds y el
// certificado) en lugar de leer fuera de la tabla (nota de Gemini 2026-12-08 §10). Las páginas de más no se tocan.
struct Tabla {
    std::vector<float> t;  // 65536 × 8 (5 usados)
    Tabla() : t(65536 * 8, std::numeric_limits<float>::quiet_NaN()) {
        for (size_t i = 0; i < static_cast<size_t>(59049) * 8; ++i) t[i] = 0.f;
        for (int v = 0; v < 59049; ++v) {
            int x = v;
            for (int k = 0; k < 5; ++k) t[static_cast<size_t>(v) * 8 + k] = static_cast<float>(x % 9 - 4), x /= 9;
        }
    }
};
inline const Tabla& tabla() { static const Tabla T; return T; }
// producto SIN desempaquetar (docs/18): y[m][r] = paso_r · Σ_k nivel_rk · x[m][k] para NT ≤ 4 vectores, filas r0…r1−1.
// Por palabra de 16 bits, una carga de 8 floats de la tabla (5 niveles + 3 ceros) y una FMA por vector contra
// x[5p … 5p+7]: x debe llevar ≥ 8 floats de relleno (finitos) tras n, de paso `ldx`. Nada de escribir los pesos en float.
template <int NT>
inline void producto(const uint8_t* ent, int r0, int r1, int n, const float* x, size_t ldx, float* y, size_t ldy) {
    const float* T = tabla().t.data();
    const int P = palabras(n);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* f = ent + static_cast<size_t>(r) * bytes_fila(n);
        float paso;
        std::memcpy(&paso, f, 4);
        const uint16_t* w = reinterpret_cast<const uint16_t*>(f + 4);
        __m256 a[NT], b[NT];
        for (int m = 0; m < NT; ++m) a[m] = _mm256_setzero_ps(), b[m] = _mm256_setzero_ps();
        int p = 0;
        for (; p + 2 <= P; p += 2) {
            uint16_t u, v;
            std::memcpy(&u, &w[p], 2), std::memcpy(&v, &w[p + 1], 2);
            const __m256 tu = _mm256_loadu_ps(T + static_cast<size_t>(u) * 8), tv = _mm256_loadu_ps(T + static_cast<size_t>(v) * 8);
            for (int m = 0; m < NT; ++m) {
                const float* xm = x + m * ldx + 5 * p;
                a[m] = _mm256_fmadd_ps(tu, _mm256_loadu_ps(xm), a[m]);
                b[m] = _mm256_fmadd_ps(tv, _mm256_loadu_ps(xm + 5), b[m]);
            }
        }
        if (p < P) {
            uint16_t u;
            std::memcpy(&u, &w[p], 2);
            const __m256 tu = _mm256_loadu_ps(T + static_cast<size_t>(u) * 8);
            for (int m = 0; m < NT; ++m) a[m] = _mm256_fmadd_ps(tu, _mm256_loadu_ps(x + m * ldx + 5 * p), a[m]);
        }
        for (int m = 0; m < NT; ++m) {
            __m256 s = _mm256_add_ps(a[m], b[m]);
            __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
            h = _mm_add_ps(h, _mm_movehl_ps(h, h));
            h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
            y[m * ldy + r] = paso * _mm_cvtss_f32(h);
        }
    }
}
inline void producto(int nt, const uint8_t* ent, int r0, int r1, int n, const float* x, size_t ldx, float* y, size_t ldy) {
    switch (nt) {
        case 1: producto<1>(ent, r0, r1, n, x, ldx, y, ldy); break;
        case 2: producto<2>(ent, r0, r1, n, x, ldx, y, ldy); break;
        case 3: producto<3>(ent, r0, r1, n, x, ldx, y, ldy); break;
        default: producto<4>(ent, r0, r1, n, x, ldx, y, ldy); break;
    }
}
// ---------------------------------------------------------------------------------------------------------------------
// docs/46 (P6 de docs/41, «c41» de docs/45): producto con activaciones en int16 y los dígitos sacados en registro, sin
// tabla. Cada vector se cuantiza por separado: x ≈ esc·xq, esc = máx|x| / 32 767, xq = redondeo al par más cercano.
// Los niveles salen de la palabra con divisiones exactas por mulhi (constantes comprobadas en los 59 049 códigos:
// mediciones/lut_q9.cpp y base9_q9.cpp; 729 no existe en 16 bits → (v/81)/9). Σ n·xq = Σ u·xq − 4·Σ xq es EXACTO en
// int32 (|Σ u·xq| ≤ 8·32 767·K < 2³¹ para K ≤ 8 191). y = paso · esc · Σ. Una palabra ≥ 59 049 (archivo dañado) da NaN,
// como la tabla (docs/43).
// Planos: X_k[p] = xq[5p + k], k = 0…4, cada plano de Pp = múltiplo de 16 ≥ palabras(n) int16 (ceros de relleno).
inline int planos_paso(int n) { return (palabras(n) + 15) / 16 * 16; }
// cuantiza x (n floats) a planos (5 × Pp int16); devuelve esc, o NaN si x tiene algo no finito (el llamador vuelve a
// float). xr (opcional): x redondeada (esc·xq), lo que el producto ve de verdad.
inline float planos_i16(const float* x, int n, int16_t* X, int32_t& sx, float* xr = nullptr) {
    const int Pp = planos_paso(n);
    float mx = 0.f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        if (!(a <= std::numeric_limits<float>::max())) return std::numeric_limits<float>::quiet_NaN();
        mx = a > mx ? a : mx;
    }
    std::memset(X, 0, static_cast<size_t>(5) * Pp * 2);
    const float esc = mx > 0.f ? mx / 32767.f : 1.f, inv = mx > 0.f ? 32767.f / mx : 0.f;
    int32_t s = 0;
    for (int i = 0; i < n; ++i) {
        const int q = std::max(-32767, std::min(32767, static_cast<int>(std::nearbyint(x[i] * inv))));
        X[static_cast<size_t>(i % 5) * Pp + i / 5] = static_cast<int16_t>(q), s += q;
        if (xr) xr[i] = esc * static_cast<float>(q);
    }
    sx = s;
    return esc;
}
// alto + bajo (docs/46, control de precisión): x ≈ esc1·q1 + esc2·q2, con q2 el redondeo del resto x − esc1·q1 a su
// propia escala (error ≈ 10⁻⁹ relativo: más fino que el float). Dos juegos de planos; el producto es la suma de dos
// producto_i16. tmp: 2n floats. xr (puede ser x): esc1·q1 + esc2·q2. Devuelve esc1 (NaN si x no es finita).
inline float planos_i16_al(const float* x, int n, int16_t* X1, int32_t& s1, int16_t* X2, int32_t& s2, float& esc2, float* tmp, float* xr = nullptr) {
    float* hi = tmp;
    float* lo = tmp + n;
    const float esc1 = planos_i16(x, n, X1, s1, hi);
    if (esc1 != esc1) return esc1;
    for (int i = 0; i < n; ++i) lo[i] = x[i] - hi[i];
    esc2 = planos_i16(lo, n, X2, s2, lo);
    if (xr)
        for (int i = 0; i < n; ++i) xr[i] = hi[i] + lo[i];
    return esc1;
}
template <int NT>
inline void producto_i16(const uint8_t* ent, int r0, int r1, int n, const int16_t* X, size_t ldX, const int32_t* sx, const float* esc, float* y,
                         size_t ldy) {
    const int P = palabras(n), Pp = planos_paso(n);
    const size_t R = bytes_fila(n);
    const __m256i m9 = _mm256_set1_epi16(static_cast<short>(58255)), m81 = _mm256_set1_epi16(static_cast<short>(25891));
    const __m256i m6561 = _mm256_set1_epi16(static_cast<short>(20457)), nueve = _mm256_set1_epi16(9);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* f = ent + static_cast<size_t>(r) * R;
        float paso;
        std::memcpy(&paso, f, 4);
        const uint16_t* w = reinterpret_cast<const uint16_t*>(f + 4);
        __m256i acc[NT], vmax = _mm256_setzero_si256();
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_si256();
        auto paso16 = [&](__m256i v, int p) {
            vmax = _mm256_max_epu16(vmax, v);
            const __m256i q1 = _mm256_srli_epi16(_mm256_mulhi_epu16(v, m9), 3), q2 = _mm256_srli_epi16(_mm256_mulhi_epu16(v, m81), 5);
            const __m256i q3 = _mm256_srli_epi16(_mm256_mulhi_epu16(q2, m9), 3), q4 = _mm256_srli_epi16(_mm256_mulhi_epu16(v, m6561), 11);
            const __m256i d0 = _mm256_sub_epi16(v, _mm256_mullo_epi16(q1, nueve)), d1 = _mm256_sub_epi16(q1, _mm256_mullo_epi16(q2, nueve));
            const __m256i d2 = _mm256_sub_epi16(q2, _mm256_mullo_epi16(q3, nueve)), d3 = _mm256_sub_epi16(q3, _mm256_mullo_epi16(q4, nueve));
            for (int t = 0; t < NT; ++t) {
                const int16_t* Xt = X + t * ldX + p;
                const __m256i a = _mm256_add_epi32(_mm256_madd_epi16(d0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Xt))),
                                                   _mm256_madd_epi16(d1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Xt + Pp))));
                const __m256i b = _mm256_add_epi32(_mm256_madd_epi16(d2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Xt + 2 * Pp))),
                                                   _mm256_madd_epi16(d3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Xt + 3 * Pp))));
                const __m256i c = _mm256_madd_epi16(q4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Xt + 4 * Pp)));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_add_epi32(_mm256_add_epi32(a, b), c));
            }
        };
        int p = 0;
        for (; p + 16 <= P; p += 16) paso16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + p)), p);
        if (p < P) {  // cola: sin leer fuera de la fila
            alignas(32) uint16_t tmp[16] = {};
            std::memcpy(tmp, w + p, static_cast<size_t>(P - p) * 2);
            paso16(_mm256_load_si256(reinterpret_cast<const __m256i*>(tmp)), p);
        }
        alignas(32) uint16_t mx[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(mx), vmax);
        bool danada = false;
        for (int j = 0; j < 16; ++j) danada |= mx[j] >= 59049;
        for (int t = 0; t < NT; ++t) {
            __m128i a = _mm_add_epi32(_mm256_castsi256_si128(acc[t]), _mm256_extracti128_si256(acc[t], 1));
            a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
            a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1));
            const int32_t S = _mm_cvtsi128_si32(a) - 4 * sx[t];
            y[t * ldy + r] = danada ? std::numeric_limits<float>::quiet_NaN() : paso * esc[t] * static_cast<float>(S);
        }
    }
}
inline void producto_i16(int nt, const uint8_t* ent, int r0, int r1, int n, const int16_t* X, size_t ldX, const int32_t* sx, const float* esc, float* y,
                         size_t ldy) {
    switch (nt) {
        case 1: producto_i16<1>(ent, r0, r1, n, X, ldX, sx, esc, y, ldy); break;
        case 2: producto_i16<2>(ent, r0, r1, n, X, ldX, sx, esc, y, ldy); break;
        case 3: producto_i16<3>(ent, r0, r1, n, X, ldX, sx, esc, y, ldy); break;
        default: producto_i16<4>(ent, r0, r1, n, X, ldX, sx, esc, y, ldy); break;
    }
}

// docs/33 §2: el producto TRASPUESTO sin desempaquetar, para la pasada hacia atrás: acc8 += Σ_r g[r]·paso_r·niveles_r
// (filas r0…r1−1). acc8 tiene un hueco de 8 floats por palabra (palabras(n) × 8): la palabra p suma sus 5 niveles (y 3
// ceros de la tabla) en su hueco, sin solaparse con la siguiente (en la disposición de x, de 5 en 5, cada escritura de
// 8 pisaría la lectura siguiente). Filas con g[r] = 0 se saltan. compactar() deja y[5p + k] = acc8[8p + k].
inline void producto_t(const uint8_t* ent, int r0, int r1, int n, const float* g, float* acc8) {
    const float* T = tabla().t.data();
    const int P = palabras(n);
    for (int r = r0; r < r1; ++r) {
        if (g[r] == 0.f) continue;
        const uint8_t* f = ent + static_cast<size_t>(r) * bytes_fila(n);
        float paso;
        std::memcpy(&paso, f, 4);
        const __m256 s = _mm256_set1_ps(g[r] * paso);
        const uint16_t* w = reinterpret_cast<const uint16_t*>(f + 4);
        for (int p = 0; p < P; ++p) {
            uint16_t u;
            std::memcpy(&u, &w[p], 2);
            float* a = acc8 + static_cast<size_t>(p) * 8;
            _mm256_storeu_ps(a, _mm256_fmadd_ps(s, _mm256_loadu_ps(T + static_cast<size_t>(u) * 8), _mm256_loadu_ps(a)));
        }
    }
}
// docs/34 §1: B canales a la vez (cada palabra se descodifica una vez para todos): acc8 (B × palabras(n)·8) +=
// Σ_r g[b·ldg + r]·paso_r·niveles_r. Cada canal se salta las filas donde su g es 0.
inline void producto_tB(const uint8_t* ent, int r0, int r1, int n, int B, const float* g, size_t ldg, float* acc8) {
    const float* T = tabla().t.data();
    const int P = palabras(n);
    const size_t P8 = static_cast<size_t>(P) * 8;
    std::vector<int> act;
    std::vector<float> sc;
    act.reserve(B), sc.reserve(B);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* f = ent + static_cast<size_t>(r) * bytes_fila(n);
        float paso;
        std::memcpy(&paso, f, 4);
        act.clear(), sc.clear();
        for (int b = 0; b < B; ++b) {
            const float gb = g[static_cast<size_t>(b) * ldg + r];
            if (gb != 0.f) act.push_back(b), sc.push_back(gb * paso);
        }
        if (act.empty()) continue;
        const uint16_t* w = reinterpret_cast<const uint16_t*>(f + 4);
        const int na = static_cast<int>(act.size());
        for (int p = 0; p < P; ++p) {
            uint16_t u;
            std::memcpy(&u, &w[p], 2);
            const __m256 t = _mm256_loadu_ps(T + static_cast<size_t>(u) * 8);
            for (int k = 0; k < na; ++k) {
                float* a = acc8 + static_cast<size_t>(act[k]) * P8 + static_cast<size_t>(p) * 8;
                _mm256_storeu_ps(a, _mm256_fmadd_ps(_mm256_set1_ps(sc[k]), t, _mm256_loadu_ps(a)));
            }
        }
    }
}
inline void compactar(const float* acc8, int n, float* y) {
    for (int i = 0; i < n; ++i) y[i] = acc8[static_cast<size_t>(i / 5) * 8 + i % 5];
}

// bytes → float (filas × n), en la base girada
inline void desempaquetar(const uint8_t* ent, int filas, int n, float* W) {
    const auto& T = tabla().t;
    const int P = palabras(n);
    for (int r = 0; r < filas; ++r) {
        const uint8_t* f = ent + static_cast<size_t>(r) * bytes_fila(n);
        float paso;
        std::memcpy(&paso, f, 4);
        const __m256 vp = _mm256_set1_ps(paso);
        const uint16_t* w = reinterpret_cast<const uint16_t*>(f + 4);
        float* o = W + static_cast<size_t>(r) * n;
        int p = 0;
        for (; p < P && 5 * p + 8 <= n; ++p) {  // escribe 8, avanza 5
            uint16_t v;
            std::memcpy(&v, &w[p], 2);
            _mm256_storeu_ps(o + 5 * p, _mm256_mul_ps(_mm256_loadu_ps(&T[static_cast<size_t>(v) * 8]), vp));
        }
        for (; p < P; ++p) {
            uint16_t v;
            std::memcpy(&v, &w[p], 2);
            for (int k = 0; k < 5 && 5 * p + k < n; ++k) o[5 * p + k] = T[static_cast<size_t>(v) * 8 + k] * paso;
        }
    }
}

}  // namespace ng::q9
