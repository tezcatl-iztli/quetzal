// Nex Gen (Claude) — piezas/registro.hpp  (pieza desacoplable; docs/34 §3, F1 de docs/31)
// Registro que no se puede manipular sin que se note: cada paso de la generación es una hoja de un árbol de Merkle
// (RFC 6962 / RFC 9162, el de Certificate Transparency); quien guarde la raíz de n pasos puede comprobar después
//   · que un paso concreto está en el registro (prueba de inclusión, ⌈log₂ n⌉ hashes),
//   · que el registro de n' > n pasos EXTIENDE al de n sin cambiar nada (prueba de consistencia, O(log n) hashes).
// Referencias (sólo como punto de partida): FIPS 180-4 (SHA-256), RFC 6962 §2.1, RFC 9162 §2.1.3–2.1.4.
// Lo propio:
//   1. Doble árbol: cada hoja-paso lleva la raíz de un SUBÁRBOL con los hashes de los 2·40 + 1 estados intermedios de
//      ese paso (entrada de la atención y del MoE de cada capa, y la salida). Se puede probar el hash de UN estado
//      (capa, punto) de UN paso contra la raíz publicada sin enseñar ningún otro: inclusión en el subárbol + inclusión
//      de la hoja en el registro.
//   2. Bisección con pruebas (docs/32 §2 con criptografía): dos registros del mismo tamaño se comparan bajando por el
//      árbol; el primer paso distinto sale con 2·⌈log₂ n⌉ hashes intercambiados, y dentro de él el primer estado
//      distinto con 2·⌈log₂ 81⌉ = 14 más. La huella de docs/32 es de 64 bits y no criptográfica; ésta no se puede
//      fabricar sin romper SHA-256.
// Todo es determinista y sin dependencias (SHA-256 propio, comprobado con los vectores de FIPS 180-4 en
// pruebas/prueba_registro.cpp).
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ng::piezas {

using Hash = std::array<uint8_t, 32>;

// ---- SHA-256 (FIPS 180-4) ----
class Sha256 {
public:
    Sha256() { reiniciar(); }
    void reiniciar() {
        static const uint32_t H0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
        std::memcpy(h_, H0, sizeof h_);
        n_ = 0, lleno_ = 0;
    }
    void poner(const void* datos, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(datos);
        n_ += n;
        if (lleno_) {
            const size_t c = std::min(n, 64 - lleno_);
            std::memcpy(buf_ + lleno_, p, c);
            lleno_ += c, p += c, n -= c;
            if (lleno_ == 64) bloque(buf_), lleno_ = 0;
        }
        for (; n >= 64; p += 64, n -= 64) bloque(p);
        if (n) std::memcpy(buf_, p, n), lleno_ = n;
    }
    Hash final() {
        const uint64_t bits = n_ * 8;
        const uint8_t uno = 0x80, cero = 0;
        poner(&uno, 1);
        while (lleno_ != 56) poner(&cero, 1);
        uint8_t l[8];
        for (int i = 0; i < 8; ++i) l[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        poner(l, 8);
        Hash r;
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) r[4 * i + j] = static_cast<uint8_t>(h_[i] >> (24 - 8 * j));
        reiniciar();
        return r;
    }
    static Hash de(const void* d, size_t n) {
        Sha256 s;
        s.poner(d, n);
        return s.final();
    }

private:
    uint32_t h_[8];
    uint64_t n_ = 0;
    uint8_t buf_[64];
    size_t lleno_ = 0;
    static uint32_t rot(uint32_t x, int r) { return (x >> r) | (x << (32 - r)); }
    void bloque(const uint8_t* p) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74,
            0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d,
            0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e,
            0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
            0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = static_cast<uint32_t>(p[4 * i]) << 24 | static_cast<uint32_t>(p[4 * i + 1]) << 16 | static_cast<uint32_t>(p[4 * i + 2]) << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rot(w[i - 15], 7) ^ rot(w[i - 15], 18) ^ (w[i - 15] >> 3), s1 = rot(w[i - 2], 17) ^ rot(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rot(e, 6) ^ rot(e, 11) ^ rot(e, 25), ch = (e & f) ^ (~e & g), t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rot(a, 2) ^ rot(a, 13) ^ rot(a, 22), mj = (a & b) ^ (a & c) ^ (b & c), t2 = S0 + mj;
            h = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h_[0] += a, h_[1] += b, h_[2] += c, h_[3] += d, h_[4] += e, h_[5] += f, h_[6] += g, h_[7] += h;
    }
};

inline std::string hex(const Hash& h) {
    static const char* x = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) s[2 * i] = x[h[i] >> 4], s[2 * i + 1] = x[h[i] & 15];
    return s;
}

// ---- árbol de Merkle de RFC 6962: hoja = H(0x00 ‖ datos), nodo = H(0x01 ‖ izq ‖ der) ----
inline Hash hash_hoja(const void* d, size_t n) {
    Sha256 s;
    const uint8_t z = 0;
    s.poner(&z, 1), s.poner(d, n);
    return s.final();
}
inline Hash hash_nodo(const Hash& a, const Hash& b) {
    Sha256 s;
    const uint8_t u = 1;
    s.poner(&u, 1), s.poner(a.data(), 32), s.poner(b.data(), 32);
    return s.final();
}
inline size_t potencia_menor(size_t n) {  // la mayor potencia de 2 < n (n ≥ 2)
    size_t k = 1;
    while (k * 2 < n) k *= 2;
    return k;
}

class Arbol {
public:
    std::vector<Hash> hojas;  // hashes de hoja (ya con el 0x00)
    void agregar(const void* d, size_t n) { hojas.push_back(hash_hoja(d, n)); }
    void agregar_hash(const Hash& h) { hojas.push_back(h); }
    size_t tam() const { return hojas.size(); }
    // MTH(D[a:b]) (memorizado: las raíces de los subárboles no cambian al añadir hojas detrás)
    Hash mth(size_t a, size_t b) const {
        if (b == a) return Sha256::de("", 0);
        if (b - a == 1) return hojas[a];
        const auto it = memo_.find({a, b});
        if (it != memo_.end()) return it->second;
        const size_t k = potencia_menor(b - a);
        const Hash h = hash_nodo(mth(a, a + k), mth(a + k, b));
        memo_[{a, b}] = h;
        return h;
    }
    Hash raiz(size_t n) const { return mth(0, n); }
    Hash raiz() const { return mth(0, hojas.size()); }
    // PATH(m, D[n]) de RFC 6962 §2.1.1
    std::vector<Hash> inclusion(size_t m, size_t n) const {
        std::vector<Hash> p;
        camino(m, 0, n, p);
        return p;
    }
    // PROOF(m, D[n]) de RFC 6962 §2.1.2
    std::vector<Hash> consistencia(size_t m, size_t n) const {
        std::vector<Hash> p;
        if (m > 0 && m < n) subprueba(m, 0, n, true, p);
        return p;
    }

private:
    mutable std::map<std::pair<size_t, size_t>, Hash> memo_;
    void camino(size_t m, size_t a, size_t b, std::vector<Hash>& p) const {
        if (b - a <= 1) return;
        const size_t k = potencia_menor(b - a);
        if (m < k) camino(m, a, a + k, p), p.push_back(mth(a + k, b));
        else camino(m - k, a + k, b, p), p.push_back(mth(a, a + k));
    }
    void subprueba(size_t m, size_t a, size_t b, bool completo, std::vector<Hash>& p) const {
        const size_t n = b - a;
        if (m == n) {
            if (!completo) p.push_back(mth(a, b));
            return;
        }
        const size_t k = potencia_menor(n);
        if (m <= k) subprueba(m, a, a + k, completo, p), p.push_back(mth(a + k, b));
        else subprueba(m - k, a + k, b, false, p), p.push_back(mth(a, a + k));
    }
};

// RFC 9162 §2.1.3.2: ¿la hoja h (índice i) está en el árbol de n hojas con raíz r?
inline bool verificar_inclusion(size_t i, size_t n, const Hash& h, const std::vector<Hash>& p, const Hash& r) {
    if (i >= n) return false;
    size_t fn = i, sn = n - 1;
    Hash x = h;
    for (const Hash& c : p) {
        if (sn == 0) return false;
        if ((fn & 1) || fn == sn) {
            x = hash_nodo(c, x);
            if (!(fn & 1))
                while (!(fn & 1) && fn != 0) fn >>= 1, sn >>= 1;
        } else
            x = hash_nodo(x, c);
        fn >>= 1, sn >>= 1;
    }
    return sn == 0 && x == r;
}
// RFC 9162 §2.1.4.2: ¿el árbol de n2 hojas (raíz r2) extiende al de n1 (raíz r1)?
inline bool verificar_consistencia(size_t n1, size_t n2, const Hash& r1, const Hash& r2, std::vector<Hash> p) {
    if (n1 > n2) return false;
    if (n1 == n2) return p.empty() && r1 == r2;
    if (n1 == 0) return p.empty() && r1 == Sha256::de("", 0);  // el árbol vacío tiene una sola raíz (nota de Gemini §4)
    if (p.empty()) return false;
    if ((n1 & (n1 - 1)) == 0) p.insert(p.begin(), r1);
    size_t fn = n1 - 1, sn = n2 - 1;
    while (fn & 1) fn >>= 1, sn >>= 1;
    Hash fr = p[0], sr = p[0];
    for (size_t j = 1; j < p.size(); ++j) {
        const Hash& c = p[j];
        if (sn == 0) return false;
        if ((fn & 1) || fn == sn) {
            fr = hash_nodo(c, fr), sr = hash_nodo(c, sr);
            if (!(fn & 1))
                while (!(fn & 1) && fn != 0) fn >>= 1, sn >>= 1;
        } else
            sr = hash_nodo(sr, c);
        fn >>= 1, sn >>= 1;
    }
    return fr == r1 && sr == r2 && sn == 0;
}

// ---- lo propio 2: la primera hoja distinta entre dos árboles de n hojas, bajando por el árbol: en cada nivel se
// piden las raíces de las dos mitades (izquierda primero). Devuelve n si son iguales; *pedidos = hashes pedidos a
// CADA parte (2 por nivel; las raíces, aparte).
inline size_t primera_diferencia(const Arbol& A, const Arbol& B, size_t n, int* pedidos = nullptr) {
    int q = 0;
    size_t a = 0, b = n;
    if (A.raiz(n) == B.raiz(n)) {
        if (pedidos) *pedidos = 0;
        return n;
    }
    while (b - a > 1) {
        const size_t k = potencia_menor(b - a);
        q += 2;
        if (A.mth(a, a + k) != B.mth(a, a + k)) b = a + k;  // la izquierda difiere: ahí está la primera
        else a = a + k;
    }
    if (pedidos) *pedidos = q;
    return a;
}

// ---- lo propio 1: el registro de pasos. Cada paso: datos del paso (serializados por quien llama) + la raíz del
// subárbol de estados. La hoja del registro es H(0x00 ‖ datos ‖ raíz_estados).
struct Bytes {
    std::vector<uint8_t> b;
    void u8(uint8_t v) { b.push_back(v); }
    void u16(uint16_t v) { for (int i = 0; i < 2; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i))); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i))); }
    void f32(float v) { uint32_t u; std::memcpy(&u, &v, 4); u32(u); }
    void hash(const Hash& h) { b.insert(b.end(), h.begin(), h.end()); }
    void bytes(const void* p, size_t n) { const uint8_t* q = static_cast<const uint8_t*>(p); b.insert(b.end(), q, q + n); }
};
struct PasoRegistro {
    std::vector<uint8_t> datos;       // lo del paso (token, top-5, expertos, veredictos…)
    std::vector<Hash> estados;        // hashes de los estados intermedios (hoja del subárbol: H(0x00 ‖ bytes))
    Hash raiz_estados() const {
        Arbol t;
        for (const Hash& h : estados) t.agregar_hash(h);
        return t.raiz();
    }
    Hash hoja() const {
        Sha256 s;
        const uint8_t z = 0;
        const Hash r = raiz_estados();
        s.poner(&z, 1), s.poner(datos.data(), datos.size()), s.poner(r.data(), 32);
        return s.final();
    }
};

// archivo: [u32 bytes de datos][datos][u32 estados][estados × 32] por paso. Leer devuelve los pasos tal cual.
inline bool escribir_paso(std::FILE* f, const PasoRegistro& p) {
    const uint32_t nd = static_cast<uint32_t>(p.datos.size()), ne = static_cast<uint32_t>(p.estados.size());
    if (std::fwrite(&nd, 4, 1, f) != 1 || (nd && std::fwrite(p.datos.data(), 1, nd, f) != nd) || std::fwrite(&ne, 4, 1, f) != 1) return false;
    for (const Hash& h : p.estados)
        if (std::fwrite(h.data(), 1, 32, f) != 32) return false;
    return std::fflush(f) == 0;
}
inline bool leer_registro(const char* ruta, std::vector<PasoRegistro>& v) {
    std::FILE* f = std::fopen(ruta, "rb");
    if (!f) return false;
    v.clear();
    uint32_t nd = 0;
    bool ok = true;
    for (;;) {
        // una cabecera cortada (1–3 bytes) es un archivo dañado, no el final; datos de más de 16 MB por paso, también
        const size_t leidos = std::fread(&nd, 1, 4, f);
        if (leidos == 0) break;
        if (leidos != 4 || nd > (1u << 24)) { ok = false; break; }
        PasoRegistro p;
        p.datos.resize(nd);
        uint32_t ne = 0;
        if ((nd && std::fread(p.datos.data(), 1, nd, f) != nd) || std::fread(&ne, 4, 1, f) != 1 || ne > (1u << 20)) { ok = false; break; }
        p.estados.resize(ne);
        for (auto& h : p.estados)
            if (std::fread(h.data(), 1, 32, f) != 32) { ok = false; break; }
        if (!ok) break;
        v.push_back(std::move(p));
    }
    std::fclose(f);
    return ok;
}

}  // namespace ng::piezas
