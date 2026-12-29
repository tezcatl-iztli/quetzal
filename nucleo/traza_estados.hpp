// Nex Gen (Claude) — nucleo/traza_estados.hpp
// Traza de estados para bisecar (docs/32 §2; F2 de docs/31). Por cada paso de la generación y cada punto del motor
// (entrada de la atención y del MoE de cada capa, y la salida final: 2·40 + 1 = 81 puntos) se guardan:
//   · una huella de 64 bits de TODOS los bits del estado (T × 2048 floats): ¿son iguales dos corridas aquí?;
//   · un BOSQUEJO de Johnson–Lindenstrauss de la última fila: s = R·x/√k con R de ±1 fijo (k = 16). Es lineal, así
//     que s(x) − s(x') = s(x − x') y ‖s − s'‖² estima ‖x − x'‖² sin sesgo (error típico √(2/k) ≈ 35 % en el
//     cuadrado, ≈ 18 % en la norma); con su ‖x‖² exacto da la distancia RELATIVA entre dos corridas en cada punto;
//   · y por paso, el token elegido y una CADENA c_k = mezcla(c_{k−1}, paso, T, token, huellas del paso): dos trazas
//     con la misma c_k son iguales en todos los pasos ≤ k, así que el primer paso distinto se encuentra por bisección
//     comparando O(log n) cadenas (la idea de la delegación arbitrada de Canetti–Riva–Rothblum; aquí sirve para
//     depurar: dos compilaciones, dos opciones o dos máquinas).
// 72 bytes por punto (5,8 KB por paso), frente a los 8 KB por punto de guardar la fila.
// La huella NO es criptográfica (detecta diferencias accidentales, no a quien falsifica: para eso F1, docs/31 §3.1).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ng::traza {

constexpr uint32_t MAGIA = 0x4554474Eu;  // "NGTE"
constexpr int KB = 16;                   // dimensión del bosquejo

inline uint64_t mezcla(uint64_t v) {  // el final de splitmix64: biyectiva y con buena avalancha
    v ^= v >> 30, v *= 0xBF58476D1CE4E5B9ull;
    v ^= v >> 27, v *= 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}
inline uint64_t huella(const float* x, size_t n) {
    uint64_t h = 0x6A09E667F3BCC908ull ^ n;
    const auto* p = reinterpret_cast<const unsigned char*>(x);
    const size_t bytes = 4 * n;
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = mezcla(h ^ w) + 0x9E3779B97F4A7C15ull;
    }
    if (i < bytes) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, bytes - i);
        h = mezcla(h ^ w);
    }
    return mezcla(h);
}

struct Punto {
    uint64_t h = 0;
    float s[KB] = {};
    float n2 = 0;  // ‖x‖² de la última fila
};
struct Paso {
    uint32_t paso = 0, T = 0, token = 0, P = 0;
    std::vector<Punto> p;
    uint64_t cadena = 0;
};

// los signos de R (k × D), fijos: iguales en todas las corridas
struct Bosquejo {
    int D = 0;
    std::vector<float> R;
    explicit Bosquejo(int d = 0) : D(d), R(static_cast<size_t>(KB) * d) {
        for (int j = 0; j < KB; ++j)
            for (int i = 0; i < d; ++i) R[static_cast<size_t>(j) * d + i] = (mezcla((static_cast<uint64_t>(j) << 32) ^ static_cast<uint64_t>(i) ^ 0x5EEDull) & 1) ? 1.f : -1.f;
    }
    Punto punto(const float* X, int T) const {  // X: T × D
        Punto q;
        q.h = huella(X, static_cast<size_t>(T) * D);
        const float* x = X + static_cast<size_t>(T - 1) * D;
        const double c = 1.0 / std::sqrt(static_cast<double>(KB));
        double n2 = 0;
        for (int i = 0; i < D; ++i) n2 += static_cast<double>(x[i]) * x[i];
        for (int j = 0; j < KB; ++j) {
            double s = 0;
            const float* r = &R[static_cast<size_t>(j) * D];
            for (int i = 0; i < D; ++i) s += static_cast<double>(r[i]) * x[i];
            q.s[j] = static_cast<float>(s * c);
        }
        q.n2 = static_cast<float>(n2);
        return q;
    }
};

inline uint64_t cadena(uint64_t antes, const Paso& p) {
    uint64_t c = mezcla(antes ^ (static_cast<uint64_t>(p.paso) << 32 | p.T));
    c = mezcla(c ^ p.token);
    for (const auto& q : p.p) c = mezcla(c ^ q.h);
    return c;
}

// archivo: MAGIA, KB, luego pasos {paso, T, token, P, P × (h, s[KB], n2), cadena}
struct Escritor {
    FILE* f = nullptr;
    uint64_t ultima = 0;
    bool abrir(const std::string& ruta) {
        f = std::fopen(ruta.c_str(), "wb");
        if (!f) return false;
        const uint32_t cab[2] = {MAGIA, static_cast<uint32_t>(KB)};
        return std::fwrite(cab, 4, 2, f) == 2;
    }
    bool escribir(Paso& p) {
        p.P = static_cast<uint32_t>(p.p.size());
        p.cadena = ultima = cadena(ultima, p);
        const uint32_t c[4] = {p.paso, p.T, p.token, p.P};
        bool ok = std::fwrite(c, 4, 4, f) == 4;
        for (const auto& q : p.p) ok = ok && std::fwrite(&q.h, 8, 1, f) == 1 && std::fwrite(q.s, 4, KB, f) == static_cast<size_t>(KB) && std::fwrite(&q.n2, 4, 1, f) == 1;
        ok = ok && std::fwrite(&p.cadena, 8, 1, f) == 1;
        std::fflush(f);
        return ok;
    }
    ~Escritor() {
        if (f) std::fclose(f);
    }
};
inline bool leer(const std::string& ruta, std::vector<Paso>& v) {
    FILE* f = std::fopen(ruta.c_str(), "rb");
    if (!f) return false;
    uint32_t cab[2];
    if (std::fread(cab, 4, 2, f) != 2 || cab[0] != MAGIA || cab[1] != static_cast<uint32_t>(KB)) { std::fclose(f); return false; }
    v.clear();
    for (;;) {
        Paso p;
        uint32_t c[4];
        if (std::fread(c, 4, 4, f) != 4) break;
        p.paso = c[0], p.T = c[1], p.token = c[2], p.P = c[3];
        p.p.resize(p.P);
        bool ok = true;
        for (auto& q : p.p) ok = ok && std::fread(&q.h, 8, 1, f) == 1 && std::fread(q.s, 4, KB, f) == static_cast<size_t>(KB) && std::fread(&q.n2, 4, 1, f) == 1;
        ok = ok && std::fread(&p.cadena, 8, 1, f) == 1;
        if (!ok) break;
        v.push_back(std::move(p));
    }
    std::fclose(f);
    return true;
}

}  // namespace ng::traza
