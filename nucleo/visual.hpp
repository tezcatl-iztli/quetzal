// Nex Gen (Claude) — nucleo/visual.hpp
// docs/69: la torre visual del Qwen4-35B-A3B (la misma familia que la del Qwen3.8-27B: 27 bloques de ancho 1152,
// 16 cabezas de 72, parches de 16 px, fusión 2×2; sólo cambia la salida: 2048 en el Qwen4, 5120 en el 27B), con
// código propio. Los pesos van en bf16 SIN tocar (como vienen en el original) en un archivo NGV1 propio:
//   "NGV1" | u32 n | n × {u16 largo, nombre, u8 ndim, u64 dims[ndim], u64 pos, u64 bytes, u32 CRC32C} | datos a 4096
// y se leen bloque a bloque del disco (≈ 33 MB por bloque): la torre no se queda en la RAM del motor.
//
// La cuenta (la de Qwen3-VL, sin «deepstack»):
//   parches de 3×2×16×16 (el fotograma se repite: los dos cortes temporales del Conv3d se suman) en el orden de la
//   fusión (bloques de 2×2 seguidos) → proyección + sesgo + posición aprendida (rejilla 48×48, interpolación bilineal)
//   → 27 × [x += proj(atención(LN1 x)) con RoPE 2D (fila, columna) en las 72 dimensiones; x += fc2(gelu_tanh(fc1(LN2 x)))]
//   → LN → 4 parches seguidos = 4608 → fc1 → GELU (erf) → fc2 → salida (2048): un token por cada 2×2 parches.
#pragma once
#include "mates.hpp"  // docs/128: mismos bits en Windows y Linux
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace ng::visual {

inline uint32_t crc32c_v(const void* d, size_t n, uint32_t c = 0) {
    const auto* p = static_cast<const uint8_t*>(d);
    c = ~c;
    while (n >= 8) {
        uint64_t x;
        std::memcpy(&x, p, 8);
        c = static_cast<uint32_t>(_mm_crc32_u64(c, x));
        p += 8, n -= 8;
    }
    while (n--) c = _mm_crc32_u8(c, *p++);
    return ~c;
}
inline float bf16_a_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Pieza {
    std::string nombre;
    std::vector<uint64_t> dims;
    uint64_t pos = 0, bytes = 0;
    uint32_t crc = 0;
    uint64_t elementos() const {
        uint64_t e = 1;
        for (auto d : dims) e *= d;
        return e;
    }
};

// ----------------------------------------------------------------------------- el archivo NGV1
struct Archivo {
    std::string ruta;
    std::vector<Pieza> piezas;
    std::map<std::string, size_t> idx;

    bool abrir(const std::string& r, std::string& err) {
        ruta = r, piezas.clear(), idx.clear();
        std::ifstream f(r, std::ios::binary);
        if (!f) { err = "no se puede abrir " + r; return false; }
        char m[4];
        uint32_t n = 0;
        f.read(m, 4), f.read(reinterpret_cast<char*>(&n), 4);
        if (!f || std::memcmp(m, "NGV1", 4) || n == 0 || n > 100000) { err = r + ": no es un archivo NGV1"; return false; }
        for (uint32_t i = 0; i < n; ++i) {
            Pieza p;
            uint16_t L = 0;
            uint8_t nd = 0;
            f.read(reinterpret_cast<char*>(&L), 2);
            p.nombre.resize(L);
            f.read(p.nombre.data(), L);
            f.read(reinterpret_cast<char*>(&nd), 1);
            p.dims.resize(nd);
            for (auto& d : p.dims) f.read(reinterpret_cast<char*>(&d), 8);
            f.read(reinterpret_cast<char*>(&p.pos), 8), f.read(reinterpret_cast<char*>(&p.bytes), 8), f.read(reinterpret_cast<char*>(&p.crc), 4);
            if (!f || p.bytes != 2 * p.elementos()) { err = r + ": tabla rota en la pieza " + std::to_string(i); return false; }
            idx[p.nombre] = piezas.size();
            piezas.push_back(std::move(p));
        }
        return true;
    }
    const Pieza* buscar(const std::string& n) const {
        auto it = idx.find(n);
        return it == idx.end() ? nullptr : &piezas[it->second];
    }
    // la pieza en float (comprueba el CRC32C de sus bytes)
    bool leer(const std::string& n, std::vector<float>& out, std::string& err) const {
        const Pieza* p = buscar(n);
        if (!p) { err = "falta " + n; return false; }
        std::vector<uint16_t> b(p->elementos());
        std::ifstream f(ruta, std::ios::binary);
        f.seekg(static_cast<std::streamoff>(p->pos));
        f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(p->bytes));
        if (!f) { err = "no se pudo leer " + n; return false; }
        if (crc32c_v(b.data(), p->bytes) != p->crc) { err = "CRC distinto en " + n; return false; }
        out.resize(b.size());
        for (size_t i = 0; i < b.size(); ++i) out[i] = bf16_a_f32(b[i]);
        return true;
    }
};

// escribe un NGV1 con las piezas dadas (bytes bf16 en crudo); orden de llegada
struct Escritor {
    struct E {
        Pieza p;
        std::vector<uint8_t> datos;
    };
    std::vector<E> es;
    void poner(const std::string& nombre, const std::vector<uint64_t>& dims, std::vector<uint8_t> datos) {
        E e;
        e.p.nombre = nombre, e.p.dims = dims, e.p.bytes = datos.size(), e.p.crc = crc32c_v(datos.data(), datos.size());
        e.datos = std::move(datos);
        es.push_back(std::move(e));
    }
    bool escribir(const std::string& r, std::string& err) {
        uint64_t cab = 8;
        for (const auto& e : es) cab += 2 + e.p.nombre.size() + 1 + 8 * e.p.dims.size() + 8 + 8 + 4;
        uint64_t pos = (cab + 4095) / 4096 * 4096;
        for (auto& e : es) e.p.pos = pos, pos = (pos + e.p.bytes + 4095) / 4096 * 4096;
        const std::string tmp = r + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) { err = "no se puede escribir " + tmp; return false; }
            const uint32_t n = static_cast<uint32_t>(es.size());
            f.write("NGV1", 4), f.write(reinterpret_cast<const char*>(&n), 4);
            for (const auto& e : es) {
                const uint16_t L = static_cast<uint16_t>(e.p.nombre.size());
                const uint8_t nd = static_cast<uint8_t>(e.p.dims.size());
                f.write(reinterpret_cast<const char*>(&L), 2), f.write(e.p.nombre.data(), L), f.write(reinterpret_cast<const char*>(&nd), 1);
                for (auto d : e.p.dims) f.write(reinterpret_cast<const char*>(&d), 8);
                f.write(reinterpret_cast<const char*>(&e.p.pos), 8), f.write(reinterpret_cast<const char*>(&e.p.bytes), 8), f.write(reinterpret_cast<const char*>(&e.p.crc), 4);
            }
            std::vector<char> cero(4096, 0);
            uint64_t aqui = cab;
            for (const auto& e : es) {
                f.write(cero.data(), static_cast<std::streamsize>(e.p.pos - aqui));
                f.write(reinterpret_cast<const char*>(e.datos.data()), static_cast<std::streamsize>(e.datos.size()));
                aqui = e.p.pos + e.p.bytes;
            }
            if (!f) { err = "fallo al escribir " + tmp; return false; }
        }
        std::remove(r.c_str());
        if (std::rename(tmp.c_str(), r.c_str())) { err = "no se pudo renombrar " + tmp; return false; }
        return true;
    }
};

// ----------------------------------------------------------------------------- cuentas
// en paralelo: f(i0, i1) sobre [0, n) en trozos
inline void en_paralelo(int n, int hilos, const std::function<void(int, int)>& f) {
    hilos = std::max(1, std::min(hilos, n));
    if (hilos == 1) { f(0, n); return; }
    std::vector<std::thread> v;
    for (int h = 0; h < hilos; ++h) {
        const int a = static_cast<int>(static_cast<int64_t>(n) * h / hilos), b = static_cast<int>(static_cast<int64_t>(n) * (h + 1) / hilos);
        if (a < b) v.emplace_back(f, a, b);
    }
    for (auto& t : v) t.join();
}
inline float suma8(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}
// C[n][m] = Σ_k A[n][k]·B[m][k] (+ sesgo[m]); A: N×K (paso lda), B: M×K (paso ldb), C: N×M (paso ldc)
inline void producto(const float* A, int lda, int N, int K, const float* B, int ldb, int M, const float* sesgo, float* C, int ldc, int hilos) {
    const int K8 = K / 8 * 8;
    en_paralelo((N + 1) / 2, hilos, [&](int p0, int p1) {
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mm = std::min(4, M - m0);
            for (int pp = p0; pp < p1; ++pp) {
                const int n0 = 2 * pp, nn = std::min(2, N - n0);
                __m256 acc[2][4];
                for (auto& r : acc)
                    for (auto& a : r) a = _mm256_setzero_ps();
                const float* a0 = A + static_cast<size_t>(n0) * lda;
                const float* a1 = nn > 1 ? a0 + lda : a0;
                const float* b[4];
                for (int j = 0; j < 4; ++j) b[j] = B + static_cast<size_t>(m0 + std::min(j, mm - 1)) * ldb;
                for (int k = 0; k < K8; k += 8) {
                    const __m256 x0 = _mm256_loadu_ps(a0 + k), x1 = _mm256_loadu_ps(a1 + k);
                    for (int j = 0; j < 4; ++j) {
                        const __m256 w = _mm256_loadu_ps(b[j] + k);
                        acc[0][j] = _mm256_fmadd_ps(x0, w, acc[0][j]);
                        acc[1][j] = _mm256_fmadd_ps(x1, w, acc[1][j]);
                    }
                }
                for (int i = 0; i < nn; ++i)
                    for (int j = 0; j < mm; ++j) {
                        float s = suma8(acc[i][j]);
                        const float* ai = i ? a1 : a0;
                        for (int k = K8; k < K; ++k) s += ai[k] * b[j][k];
                        if (sesgo) s += sesgo[m0 + j];
                        C[static_cast<size_t>(n0 + i) * ldc + m0 + j] = s;
                    }
            }
        }
    });
}
inline void capa_norma(float* x, int N, int D, const float* w, const float* b) {  // LayerNorm, eps 1e-6
    for (int n = 0; n < N; ++n) {
        float* r = x + static_cast<size_t>(n) * D;
        double m = 0, v = 0;
        for (int i = 0; i < D; ++i) m += r[i];
        m /= D;
        for (int i = 0; i < D; ++i) v += (r[i] - m) * (r[i] - m);
        const float inv = static_cast<float>(1.0 / std::sqrt(v / D + 1e-6)), mf = static_cast<float>(m);
        for (int i = 0; i < D; ++i) r[i] = (r[i] - mf) * inv * w[i] + b[i];
    }
}
inline float gelu_tanh(float x) { return 0.5f * x * (1.f + ng::mates::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
inline float gelu_erf(float x) { return 0.5f * x * (1.f + ng::mates::erf(x * 0.7071067811865476f)); }

struct Medida {
    double s_leer = 0, s_calc = 0;
    int parches = 0, tokens = 0;
};

// rgb: W×H×3 (8 bits), W y H múltiplos de 32. Salida: (H/32)·(W/32) filas de «out» floats, en orden de filas
// (fila de la rejilla fusionada, luego columna), que es el orden de los tokens de imagen en el modelo de lenguaje.
inline bool codificar(const Archivo& A, const uint8_t* rgb, int W, int H, std::vector<float>& salida, int& gh2, int& gw2, std::string& err, int hilos = 8,
                      Medida* med = nullptr, const char* pre = "model.visual.") {
    using reloj = std::chrono::steady_clock;
    auto ahora = [] { return std::chrono::duration<double>(reloj::now().time_since_epoch()).count(); };
    const std::string P = pre;
    if (W % 32 || H % 32 || W <= 0 || H <= 0) { err = "la imagen debe medir múltiplos de 32 px"; return false; }
    const Pieza* pe = A.buscar(P + "patch_embed.proj.weight");
    const Pieza* f2 = A.buscar(P + "merger.linear_fc2.weight");
    const Pieza* pz = A.buscar(P + "pos_embed.weight");
    if (!pe || !f2 || !pz || pe->dims.size() != 5) { err = "faltan piezas de la torre visual"; return false; }
    const int D = static_cast<int>(pe->dims[0]), CANALES = static_cast<int>(pe->dims[1]), TP = static_cast<int>(pe->dims[2]), PS = static_cast<int>(pe->dims[3]);
    const int SALIDA_D = static_cast<int>(f2->dims[0]), REJ = static_cast<int>(std::lround(std::sqrt(static_cast<double>(pz->dims[0]))));
    const int CABEZAS = 16, HD = D / CABEZAS;
    int CAPAS = 0;
    while (A.buscar(P + "blocks." + std::to_string(CAPAS) + ".norm1.weight")) ++CAPAS;
    if (CANALES != 3 || PS != 16 || D % CABEZAS || CAPAS == 0) { err = "forma de la torre visual inesperada"; return false; }
    const int gh = H / PS, gw = W / PS, N = gh * gw;
    gh2 = gh / 2, gw2 = gw / 2;
    if (med) med->parches = N, med->tokens = gh2 * gw2;
    double t = ahora();
    std::vector<float> w, b;
    // 1. parches en el orden de la fusión, con los dos cortes temporales sumados (el fotograma se repite)
    if (!A.leer(P + "patch_embed.proj.weight", w, err) || !A.leer(P + "patch_embed.proj.bias", b, err)) return false;
    const int KP = CANALES * PS * PS;
    std::vector<float> wp(static_cast<size_t>(D) * KP);
    for (int o = 0; o < D; ++o)
        for (int c = 0; c < CANALES; ++c)
            for (int q = 0; q < PS * PS; ++q) {
                float s = 0;
                for (int tt = 0; tt < TP; ++tt) s += w[((static_cast<size_t>(o) * CANALES + c) * TP + tt) * PS * PS + q];
                wp[static_cast<size_t>(o) * KP + c * PS * PS + q] = s;
            }
    std::vector<int> fila(N), col(N);
    std::vector<float> parches(static_cast<size_t>(N) * KP);
    {
        int n = 0;
        for (int bh = 0; bh < gh2; ++bh)
            for (int bw = 0; bw < gw2; ++bw)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx, ++n) {
                        const int py = 2 * bh + dy, px = 2 * bw + dx;
                        fila[n] = py, col[n] = px;
                        float* r = &parches[static_cast<size_t>(n) * KP];
                        for (int c = 0; c < CANALES; ++c)
                            for (int y = 0; y < PS; ++y)
                                for (int x = 0; x < PS; ++x)
                                    r[c * PS * PS + y * PS + x] = rgb[(static_cast<size_t>(py * PS + y) * W + px * PS + x) * 3 + c] / 127.5f - 1.f;
                    }
    }
    if (med) med->s_leer += ahora() - t, t = ahora();
    std::vector<float> X(static_cast<size_t>(N) * D);
    producto(parches.data(), KP, N, KP, wp.data(), KP, D, b.data(), X.data(), D, hilos);
    // 2. posición aprendida, interpolada a la rejilla gh × gw
    if (!A.leer(P + "pos_embed.weight", w, err)) return false;
    {
        auto lin = [&](int n, int i) { return n == 1 ? 0.0 : static_cast<double>(i) * (REJ - 1) / (n - 1); };
        for (int k = 0; k < N; ++k) {
            const double hi = lin(gh, fila[k]), wi = lin(gw, col[k]);
            const int hf = static_cast<int>(hi), wf = static_cast<int>(wi), hc = std::min(hf + 1, REJ - 1), wc = std::min(wf + 1, REJ - 1);
            const float dh = static_cast<float>(hi - hf), dw = static_cast<float>(wi - wf);
            const float c00 = (1 - dh) * (1 - dw), c01 = (1 - dh) * dw, c10 = dh * (1 - dw), c11 = dh * dw;
            const float* e00 = &w[static_cast<size_t>(hf * REJ + wf) * D];
            const float* e01 = &w[static_cast<size_t>(hf * REJ + wc) * D];
            const float* e10 = &w[static_cast<size_t>(hc * REJ + wf) * D];
            const float* e11 = &w[static_cast<size_t>(hc * REJ + wc) * D];
            float* x = &X[static_cast<size_t>(k) * D];
            for (int i = 0; i < D; ++i) x[i] += c00 * e00[i] + c01 * e01[i] + c10 * e10[i] + c11 * e11[i];
        }
    }
    // RoPE 2D: en cada cabeza de 72, las dimensiones d < 36 giran con (fila, columna) y forman pareja con d + 36
    const int MIT = HD / 2, NF = MIT / 2;
    std::vector<float> cs(static_cast<size_t>(N) * MIT), sn(static_cast<size_t>(N) * MIT);
    for (int k = 0; k < N; ++k)
        for (int d = 0; d < MIT; ++d) {
            const double inv = 1.0 / ng::mates::pow(10000.0, 2.0 * (d % NF) / MIT);
            const double ang = (d < NF ? fila[k] : col[k]) * inv;
            cs[static_cast<size_t>(k) * MIT + d] = static_cast<float>(ng::mates::cos(ang)), sn[static_cast<size_t>(k) * MIT + d] = static_cast<float>(ng::mates::sin(ang));
        }
    if (med) med->s_calc += ahora() - t, t = ahora();
    // 3. los bloques
    std::vector<float> Y(static_cast<size_t>(N) * D), QKV(static_cast<size_t>(N) * 3 * D), O(static_cast<size_t>(N) * D);
    std::vector<float> n1w, n1b, n2w, n2b, qkvw, qkvb, pw, pb, f1w, f1b, f2w, f2b;
    for (int l = 0; l < CAPAS; ++l) {
        const std::string pl = P + "blocks." + std::to_string(l) + ".";
        if (!A.leer(pl + "norm1.weight", n1w, err) || !A.leer(pl + "norm1.bias", n1b, err) || !A.leer(pl + "norm2.weight", n2w, err) ||
            !A.leer(pl + "norm2.bias", n2b, err) || !A.leer(pl + "attn.qkv.weight", qkvw, err) || !A.leer(pl + "attn.qkv.bias", qkvb, err) ||
            !A.leer(pl + "attn.proj.weight", pw, err) || !A.leer(pl + "attn.proj.bias", pb, err) || !A.leer(pl + "mlp.linear_fc1.weight", f1w, err) ||
            !A.leer(pl + "mlp.linear_fc1.bias", f1b, err) || !A.leer(pl + "mlp.linear_fc2.weight", f2w, err) || !A.leer(pl + "mlp.linear_fc2.bias", f2b, err))
            return false;
        const int I = static_cast<int>(f1b.size());
        if (med) med->s_leer += ahora() - t, t = ahora();
        // atención
        Y = X;
        capa_norma(Y.data(), N, D, n1w.data(), n1b.data());
        producto(Y.data(), D, N, D, qkvw.data(), D, 3 * D, qkvb.data(), QKV.data(), 3 * D, hilos);
        en_paralelo(N, hilos, [&](int a, int z) {
            for (int k = a; k < z; ++k)
                for (int part = 0; part < 2; ++part)
                    for (int h = 0; h < CABEZAS; ++h) {
                        float* r = &QKV[static_cast<size_t>(k) * 3 * D + part * D + h * HD];
                        for (int d = 0; d < MIT; ++d) {
                            const float c = cs[static_cast<size_t>(k) * MIT + d], s = sn[static_cast<size_t>(k) * MIT + d];
                            const float x1 = r[d], x2 = r[d + MIT];
                            r[d] = x1 * c - x2 * s, r[d + MIT] = x2 * c + x1 * s;
                        }
                    }
        });
        const float esc = 1.f / std::sqrt(static_cast<float>(HD));
        en_paralelo(CABEZAS, std::min(hilos, CABEZAS), [&](int h0, int h1) {
            std::vector<float> S(static_cast<size_t>(N) * N), Vt(static_cast<size_t>(HD) * N), q(static_cast<size_t>(N) * HD), kk(static_cast<size_t>(N) * HD), o(static_cast<size_t>(N) * HD);
            for (int h = h0; h < h1; ++h) {
                for (int k = 0; k < N; ++k)
                    for (int d = 0; d < HD; ++d) {
                        const size_t base = static_cast<size_t>(k) * 3 * D + h * HD + d;
                        q[static_cast<size_t>(k) * HD + d] = QKV[base] * esc, kk[static_cast<size_t>(k) * HD + d] = QKV[base + D], Vt[static_cast<size_t>(d) * N + k] = QKV[base + 2 * D];
                    }
                producto(q.data(), HD, N, HD, kk.data(), HD, N, nullptr, S.data(), N, 1);
                for (int k = 0; k < N; ++k) {
                    float* r = &S[static_cast<size_t>(k) * N];
                    float mx = r[0];
                    for (int j = 1; j < N; ++j) mx = std::max(mx, r[j]);
                    double z = 0;
                    for (int j = 0; j < N; ++j) r[j] = ng::mates::exp(r[j] - mx), z += r[j];
                    const float iz = static_cast<float>(1.0 / z);
                    for (int j = 0; j < N; ++j) r[j] *= iz;
                }
                producto(S.data(), N, N, N, Vt.data(), N, HD, nullptr, o.data(), HD, 1);
                for (int k = 0; k < N; ++k) std::copy_n(&o[static_cast<size_t>(k) * HD], HD, &O[static_cast<size_t>(k) * D + h * HD]);
            }
        });
        producto(O.data(), D, N, D, pw.data(), D, D, pb.data(), Y.data(), D, hilos);
        for (size_t i = 0; i < X.size(); ++i) X[i] += Y[i];
        // MLP
        Y = X;
        capa_norma(Y.data(), N, D, n2w.data(), n2b.data());
        std::vector<float> Hm(static_cast<size_t>(N) * I);
        producto(Y.data(), D, N, D, f1w.data(), D, I, f1b.data(), Hm.data(), I, hilos);
        en_paralelo(N, hilos, [&](int a, int z) {
            for (size_t i = static_cast<size_t>(a) * I; i < static_cast<size_t>(z) * I; ++i) Hm[i] = gelu_tanh(Hm[i]);
        });
        producto(Hm.data(), I, N, I, f2w.data(), I, D, f2b.data(), Y.data(), D, hilos);
        for (size_t i = 0; i < X.size(); ++i) X[i] += Y[i];
        if (med) med->s_calc += ahora() - t, t = ahora();
    }
    // 4. fusión 2×2: LN por parche, 4 parches seguidos → 4·D → fc1 → GELU → fc2
    if (!A.leer(P + "merger.norm.weight", n1w, err) || !A.leer(P + "merger.norm.bias", n1b, err) || !A.leer(P + "merger.linear_fc1.weight", f1w, err) ||
        !A.leer(P + "merger.linear_fc1.bias", f1b, err) || !A.leer(P + "merger.linear_fc2.weight", f2w, err) || !A.leer(P + "merger.linear_fc2.bias", f2b, err))
        return false;
    if (med) med->s_leer += ahora() - t, t = ahora();
    capa_norma(X.data(), N, D, n1w.data(), n1b.data());
    const int NT = N / 4, D4 = 4 * D;
    std::vector<float> Hm(static_cast<size_t>(NT) * D4);
    producto(X.data(), D4, NT, D4, f1w.data(), D4, D4, f1b.data(), Hm.data(), D4, hilos);
    for (auto& v : Hm) v = gelu_erf(v);
    salida.assign(static_cast<size_t>(NT) * SALIDA_D, 0.f);
    producto(Hm.data(), D4, NT, D4, f2w.data(), D4, SALIDA_D, f2b.data(), salida.data(), SALIDA_D, hilos);
    if (med) med->s_calc += ahora() - t;
    return true;
}

// tamaño para la torre (como smart_resize de Qwen: múltiplos de 32, entre min y max píxeles, sin deformar)
inline void medida_para(int W, int H, int& w2, int& h2, long long min_px = 65536, long long max_px = 262144) {
    const int F = 32;
    double w = std::max(F, static_cast<int>(std::lround(static_cast<double>(W) / F)) * F), h = std::max(F, static_cast<int>(std::lround(static_cast<double>(H) / F)) * F);
    if (w * h > static_cast<double>(max_px)) {
        const double b = std::sqrt(static_cast<double>(W) * H / static_cast<double>(max_px));
        w = std::max(F, static_cast<int>(std::floor(W / b / F)) * F), h = std::max(F, static_cast<int>(std::floor(H / b / F)) * F);
    } else if (w * h < static_cast<double>(min_px)) {
        const double b = std::sqrt(static_cast<double>(min_px) / (static_cast<double>(W) * H));
        w = std::ceil(W * b / F) * F, h = std::ceil(H * b / F) * F;
    }
    w2 = static_cast<int>(w), h2 = static_cast<int>(h);
}
// cambio de tamaño por área (promedio de los píxeles que cubre cada píxel nuevo; si se agranda, bilineal)
inline std::vector<uint8_t> redimensionar(const uint8_t* rgb, int W, int H, int w2, int h2) {
    std::vector<uint8_t> o(static_cast<size_t>(w2) * h2 * 3);
    const double sx = static_cast<double>(W) / w2, sy = static_cast<double>(H) / h2;
    for (int y = 0; y < h2; ++y)
        for (int x = 0; x < w2; ++x) {
            double acc[3] = {0, 0, 0}, peso = 0;
            if (sx <= 1 && sy <= 1) {
                const double fx = std::clamp((x + 0.5) * sx - 0.5, 0.0, W - 1.0), fy = std::clamp((y + 0.5) * sy - 0.5, 0.0, H - 1.0);
                const int x0 = static_cast<int>(fx), y0 = static_cast<int>(fy), x1 = std::min(x0 + 1, W - 1), y1 = std::min(y0 + 1, H - 1);
                const double ax = fx - x0, ay = fy - y0;
                for (int c = 0; c < 3; ++c)
                    acc[c] = (1 - ay) * ((1 - ax) * rgb[(static_cast<size_t>(y0) * W + x0) * 3 + c] + ax * rgb[(static_cast<size_t>(y0) * W + x1) * 3 + c]) +
                             ay * ((1 - ax) * rgb[(static_cast<size_t>(y1) * W + x0) * 3 + c] + ax * rgb[(static_cast<size_t>(y1) * W + x1) * 3 + c]);
                peso = 1;
            } else {
                const double x0 = x * sx, x1 = (x + 1) * sx, y0 = y * sy, y1 = (y + 1) * sy;
                for (int yy = static_cast<int>(y0); yy < std::min(H, static_cast<int>(std::ceil(y1))); ++yy)
                    for (int xx = static_cast<int>(x0); xx < std::min(W, static_cast<int>(std::ceil(x1))); ++xx) {
                        const double p = (std::min(x1, xx + 1.0) - std::max(x0, static_cast<double>(xx))) * (std::min(y1, yy + 1.0) - std::max(y0, static_cast<double>(yy)));
                        if (p <= 0) continue;
                        for (int c = 0; c < 3; ++c) acc[c] += p * rgb[(static_cast<size_t>(yy) * W + xx) * 3 + c];
                        peso += p;
                    }
            }
            for (int c = 0; c < 3; ++c) o[(static_cast<size_t>(y) * w2 + x) * 3 + c] = static_cast<uint8_t>(std::clamp(std::lround(acc[c] / std::max(peso, 1e-9)), 0L, 255L));
        }
    return o;
}

}  // namespace ng::visual
