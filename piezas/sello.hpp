// Nex Gen (Claude) — piezas/sello.hpp  (pieza desacoplable; docs/114 §4: lo del usuario no viaja a otro equipo)
// La instalación queda SELLADA al equipo donde se ejecutó por primera vez:
//   · huella del equipo = SHA-256("quetzal-equipo-v1" ‖ procesador ‖ UUID de la placa ‖ id del sistema) (nucleo/perfil_equipo.hpp).
//     No hay número de serie del procesador (Intel lo quitó en el Pentium III; AMD nunca lo tuvo): cuentan la placa y el sistema.
//   · clave de la instalación: 32 bytes al azar del sistema, guardados en <datos>/sello.bin:
//       Windows: protegidos con DPAPI (CryptProtectData) con la huella como entropía: sólo los abre ESTA cuenta en ESTE equipo;
//       Linux y macOS: cifrados con una clave derivada de la huella (HKDF-SHA256) y el archivo sólo legible por el usuario (0600).
//   · lo del usuario (pláticas, memoria, aprobaciones) se guarda cifrado con esa clave: ChaCha20-Poly1305 (RFC 8439), con el
//     nombre del archivo como dato asociado (no se pueden cambiar de sitio dos archivos sin que se note).
// Copiada a otro equipo, la instalación ARRANCA (el programa y los pesos son públicos) pero como una nueva: lo cifrado no se
// abre, ninguna aprobación vale y el perfil del equipo se rehace. Nada se borra: la pieza sólo dice «otro equipo».
// Lo que NO hace: impedir copiar el programa o los pesos (son públicos; un candado en código abierto se quita borrando una
// línea), ni proteger de quien ya es administrador de este equipo, ni de otro usuario root en Linux/macOS.
// ChaCha20, Poly1305 (forma «donna» de 26 bits, válida en 32 bits) y HKDF escritos aquí y comprobados con los vectores de
// RFC 8439 y RFC 5869 (pruebas/prueba_sello.cpp). SHA-256 de piezas/registro.hpp.
// Windows: enlazar con -lcrypt32 -lbcrypt.
#pragma once
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "registro.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <wincrypt.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ng::piezas::sello {

using Bytes = std::vector<uint8_t>;

// ---------------------------------------------------------------- ChaCha20 (RFC 8439 §2.3–2.4)
namespace detalle {
inline uint32_t rotl(uint32_t v, int c) { return (v << c) | (v >> (32 - c)); }
inline uint32_t le32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
inline void pon32(uint8_t* p, uint32_t v) { p[0] = uint8_t(v), p[1] = uint8_t(v >> 8), p[2] = uint8_t(v >> 16), p[3] = uint8_t(v >> 24); }
inline void cuarto(uint32_t* x, int a, int b, int c, int d) {
    x[a] += x[b], x[d] ^= x[a], x[d] = rotl(x[d], 16);
    x[c] += x[d], x[b] ^= x[c], x[b] = rotl(x[b], 12);
    x[a] += x[b], x[d] ^= x[a], x[d] = rotl(x[d], 8);
    x[c] += x[d], x[b] ^= x[c], x[b] = rotl(x[b], 7);
}
}  // namespace detalle

inline void chacha20_bloque(const uint8_t clave[32], uint32_t contador, const uint8_t nonce[12], uint8_t sal[64]) {
    using namespace detalle;
    uint32_t e[16] = {0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u};
    for (int i = 0; i < 8; ++i) e[4 + i] = le32(clave + 4 * i);
    e[12] = contador, e[13] = le32(nonce), e[14] = le32(nonce + 4), e[15] = le32(nonce + 8);
    uint32_t x[16];
    std::memcpy(x, e, sizeof x);
    for (int i = 0; i < 10; ++i) {
        cuarto(x, 0, 4, 8, 12), cuarto(x, 1, 5, 9, 13), cuarto(x, 2, 6, 10, 14), cuarto(x, 3, 7, 11, 15);
        cuarto(x, 0, 5, 10, 15), cuarto(x, 1, 6, 11, 12), cuarto(x, 2, 7, 8, 13), cuarto(x, 3, 4, 9, 14);
    }
    for (int i = 0; i < 16; ++i) pon32(sal + 4 * i, x[i] + e[i]);
}
inline void chacha20_xor(const uint8_t clave[32], uint32_t contador, const uint8_t nonce[12], const uint8_t* ent, uint8_t* sal, size_t n) {
    uint8_t b[64];
    for (size_t i = 0; i < n; i += 64, ++contador) {
        chacha20_bloque(clave, contador, nonce, b);
        const size_t k = n - i < 64 ? n - i : 64;
        for (size_t j = 0; j < k; ++j) sal[i + j] = ent[i + j] ^ b[j];
    }
}

// ---------------------------------------------------------------- Poly1305 (RFC 8439 §2.5), limbs de 26 bits
class Poly1305 {
public:
    explicit Poly1305(const uint8_t clave[32]) {
        using detalle::le32;
        r_[0] = le32(clave) & 0x3ffffff, r_[1] = (le32(clave + 3) >> 2) & 0x3ffff03, r_[2] = (le32(clave + 6) >> 4) & 0x3ffc0ff;
        r_[3] = (le32(clave + 9) >> 6) & 0x3f03fff, r_[4] = (le32(clave + 12) >> 8) & 0x00fffff;
        for (int i = 0; i < 4; ++i) pad_[i] = le32(clave + 16 + 4 * i);
    }
    void poner(const uint8_t* m, size_t n) {
        if (lleno_) {
            const size_t k = n < 16 - lleno_ ? n : 16 - lleno_;
            std::memcpy(buf_ + lleno_, m, k), lleno_ += k, m += k, n -= k;
            if (lleno_ < 16) return;
            bloque(buf_, 1u << 24), lleno_ = 0;
        }
        for (; n >= 16; m += 16, n -= 16) bloque(m, 1u << 24);
        if (n) std::memcpy(buf_, m, n), lleno_ = n;
    }
    std::array<uint8_t, 16> final() {
        if (lleno_) {
            buf_[lleno_] = 1;
            for (size_t i = lleno_ + 1; i < 16; ++i) buf_[i] = 0;
            bloque(buf_, 0);
        }
        uint32_t h0 = h_[0], h1 = h_[1], h2 = h_[2], h3 = h_[3], h4 = h_[4], c;
        c = h1 >> 26, h1 &= 0x3ffffff, h2 += c, c = h2 >> 26, h2 &= 0x3ffffff, h3 += c, c = h3 >> 26, h3 &= 0x3ffffff;
        h4 += c, c = h4 >> 26, h4 &= 0x3ffffff, h0 += c * 5, c = h0 >> 26, h0 &= 0x3ffffff, h1 += c;
        uint32_t g0 = h0 + 5, g1, g2, g3, g4;
        c = g0 >> 26, g0 &= 0x3ffffff, g1 = h1 + c, c = g1 >> 26, g1 &= 0x3ffffff, g2 = h2 + c, c = g2 >> 26, g2 &= 0x3ffffff;
        g3 = h3 + c, c = g3 >> 26, g3 &= 0x3ffffff, g4 = h4 + c - (1u << 26);
        uint32_t m = (g4 >> 31) - 1;  // sin préstamo (h ≥ p): se queda g
        g0 &= m, g1 &= m, g2 &= m, g3 &= m, g4 &= m, m = ~m;
        h0 = (h0 & m) | g0, h1 = (h1 & m) | g1, h2 = (h2 & m) | g2, h3 = (h3 & m) | g3, h4 = (h4 & m) | g4;
        h0 = h0 | (h1 << 26), h1 = (h1 >> 6) | (h2 << 20), h2 = (h2 >> 12) | (h3 << 14), h3 = (h3 >> 18) | (h4 << 8);
        uint64_t f = uint64_t(h0) + pad_[0];
        h0 = uint32_t(f), f = uint64_t(h1) + pad_[1] + (f >> 32), h1 = uint32_t(f);
        f = uint64_t(h2) + pad_[2] + (f >> 32), h2 = uint32_t(f), f = uint64_t(h3) + pad_[3] + (f >> 32), h3 = uint32_t(f);
        std::array<uint8_t, 16> t;
        detalle::pon32(&t[0], h0), detalle::pon32(&t[4], h1), detalle::pon32(&t[8], h2), detalle::pon32(&t[12], h3);
        return t;
    }

private:
    void bloque(const uint8_t* m, uint32_t alto) {
        using detalle::le32;
        const uint32_t r0 = r_[0], r1 = r_[1], r2 = r_[2], r3 = r_[3], r4 = r_[4];
        const uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
        uint32_t h0 = h_[0] + (le32(m) & 0x3ffffff), h1 = h_[1] + ((le32(m + 3) >> 2) & 0x3ffffff), h2 = h_[2] + ((le32(m + 6) >> 4) & 0x3ffffff);
        uint32_t h3 = h_[3] + ((le32(m + 9) >> 6) & 0x3ffffff), h4 = h_[4] + ((le32(m + 12) >> 8) | alto);
        using u64 = uint64_t;
        u64 d0 = u64(h0) * r0 + u64(h1) * s4 + u64(h2) * s3 + u64(h3) * s2 + u64(h4) * s1;
        u64 d1 = u64(h0) * r1 + u64(h1) * r0 + u64(h2) * s4 + u64(h3) * s3 + u64(h4) * s2;
        u64 d2 = u64(h0) * r2 + u64(h1) * r1 + u64(h2) * r0 + u64(h3) * s4 + u64(h4) * s3;
        u64 d3 = u64(h0) * r3 + u64(h1) * r2 + u64(h2) * r1 + u64(h3) * r0 + u64(h4) * s4;
        u64 d4 = u64(h0) * r4 + u64(h1) * r3 + u64(h2) * r2 + u64(h3) * r1 + u64(h4) * r0;
        uint32_t c = uint32_t(d0 >> 26);
        h0 = uint32_t(d0) & 0x3ffffff, d1 += c, c = uint32_t(d1 >> 26), h1 = uint32_t(d1) & 0x3ffffff;
        d2 += c, c = uint32_t(d2 >> 26), h2 = uint32_t(d2) & 0x3ffffff, d3 += c, c = uint32_t(d3 >> 26), h3 = uint32_t(d3) & 0x3ffffff;
        d4 += c, c = uint32_t(d4 >> 26), h4 = uint32_t(d4) & 0x3ffffff, h0 += c * 5, c = h0 >> 26, h0 &= 0x3ffffff, h1 += c;
        h_[0] = h0, h_[1] = h1, h_[2] = h2, h_[3] = h3, h_[4] = h4;
    }
    uint32_t r_[5]{}, h_[5]{}, pad_[4]{};
    uint8_t buf_[16]{};
    size_t lleno_ = 0;
};

// ---------------------------------------------------------------- AEAD ChaCha20-Poly1305 (RFC 8439 §2.8)
namespace detalle {
inline std::array<uint8_t, 16> etiqueta(const uint8_t clave[32], const uint8_t nonce[12], const uint8_t* aad, size_t na, const uint8_t* ct, size_t nc) {
    uint8_t otk[64];
    chacha20_bloque(clave, 0, nonce, otk);
    Poly1305 p(otk);
    static const uint8_t ceros[16] = {};
    p.poner(aad, na), p.poner(ceros, (16 - na % 16) % 16);
    p.poner(ct, nc), p.poner(ceros, (16 - nc % 16) % 16);
    uint8_t l[16];
    for (int i = 0; i < 8; ++i) l[i] = uint8_t(uint64_t(na) >> (8 * i)), l[8 + i] = uint8_t(uint64_t(nc) >> (8 * i));
    p.poner(l, 16);
    return p.final();
}
}  // namespace detalle
// texto cifrado ‖ etiqueta de 16
inline Bytes aead_cifrar(const uint8_t clave[32], const uint8_t nonce[12], const Bytes& aad, const Bytes& claro) {
    Bytes s(claro.size() + 16);
    chacha20_xor(clave, 1, nonce, claro.data(), s.data(), claro.size());
    const auto t = detalle::etiqueta(clave, nonce, aad.data(), aad.size(), s.data(), claro.size());
    std::memcpy(s.data() + claro.size(), t.data(), 16);
    return s;
}
inline bool aead_descifrar(const uint8_t clave[32], const uint8_t nonce[12], const Bytes& aad, const Bytes& cifrado, Bytes& claro) {
    if (cifrado.size() < 16) return false;
    const size_t n = cifrado.size() - 16;
    const auto t = detalle::etiqueta(clave, nonce, aad.data(), aad.size(), cifrado.data(), n);
    uint8_t d = 0;
    for (int i = 0; i < 16; ++i) d |= t[i] ^ cifrado[n + i];  // tiempo constante
    if (d) return false;
    claro.resize(n);
    chacha20_xor(clave, 1, nonce, cifrado.data(), claro.data(), n);
    return true;
}

// ---------------------------------------------------------------- HMAC-SHA256 y HKDF (RFC 2104, RFC 5869)
inline Hash hmac(const uint8_t* k, size_t nk, const uint8_t* m, size_t nm) {
    uint8_t kk[64] = {};
    if (nk > 64) { const Hash h = Sha256::de(k, nk); std::memcpy(kk, h.data(), 32); }
    else std::memcpy(kk, k, nk);
    uint8_t ip[64], op[64];
    for (int i = 0; i < 64; ++i) ip[i] = kk[i] ^ 0x36, op[i] = kk[i] ^ 0x5c;
    Sha256 s;
    s.poner(ip, 64), s.poner(m, nm);
    const Hash in = s.final();
    s.poner(op, 64), s.poner(in.data(), in.size());
    return s.final();
}
inline Bytes hkdf(const Bytes& ikm, const Bytes& sal, const Bytes& info, size_t largo) {
    const Hash prk = hmac(sal.data(), sal.size(), ikm.data(), ikm.size());
    Bytes okm, t;
    for (uint8_t i = 1; okm.size() < largo; ++i) {
        Bytes m = t;
        m.insert(m.end(), info.begin(), info.end());
        m.push_back(i);
        const Hash h = hmac(prk.data(), prk.size(), m.data(), m.size());
        t.assign(h.begin(), h.end());
        okm.insert(okm.end(), t.begin(), t.end());
    }
    okm.resize(largo);
    return okm;
}

// ---------------------------------------------------------------- azar del sistema
inline bool azar(uint8_t* p, size_t n) {
#ifdef _WIN32
    return BCryptGenRandom(nullptr, p, static_cast<ULONG>(n), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#else
    const int fd = ::open("/dev/urandom", O_RDONLY);
    if (fd < 0) return false;
    size_t k = 0;
    while (k < n) { const ssize_t r = ::read(fd, p + k, n - k); if (r <= 0) break; k += size_t(r); }
    ::close(fd);
    return k == n;
#endif
}

// ---------------------------------------------------------------- huella del equipo
inline Hash huella_equipo(const std::string& cpu_firma, const std::string& id_placa, const std::string& id_sistema) {
    Sha256 s;
    const std::string t = std::string("quetzal-equipo-v1") + '\0' + cpu_firma + '\0' + id_placa + '\0' + id_sistema;
    s.poner(t.data(), t.size());
    return s.final();
}

// ---------------------------------------------------------------- la clave de la instalación
enum class Estado { nueva, este_equipo, otro_equipo, error };
inline const char* nombre(Estado e) {
    return e == Estado::nueva ? "instalación nueva en este equipo" : e == Estado::este_equipo ? "este equipo" : e == Estado::otro_equipo ? "copiada de otro equipo" : "error";
}

namespace detalle {
// la ruta llega en UTF-8; en Windows un std::string se abriria con la codificacion del sistema y fallaria con acentos (docs/128)
inline std::filesystem::path ruta_de(const std::string& r) { return std::filesystem::path(std::u8string(r.begin(), r.end())); }
inline bool leer_todo(const std::string& r, Bytes& b) {
    std::ifstream f(ruta_de(r), std::ios::binary);
    if (!f) return false;
    b.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}
inline bool escribir_todo(const std::string& r, const Bytes& b) {
#ifndef _WIN32
    const int fd = ::open(r.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);  // sólo el usuario; nunca sobrescribe
    if (fd < 0) return false;
    size_t k = 0;
    while (k < b.size()) { const ssize_t w = ::write(fd, b.data() + k, b.size() - k); if (w <= 0) break; k += size_t(w); }
    const bool bien = k == b.size() && ::fsync(fd) == 0;
    ::close(fd);
    if (!bien) ::unlink(r.c_str());  // docs/128: una clave a medias se tomaría por la de otro equipo
    return bien;
#else
    if (std::ifstream(ruta_de(r))) return false;  // nunca sobrescribe
    std::ofstream f(ruta_de(r), std::ios::binary);
    f.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    f.close();  // docs/128: con el disco lleno el fallo sale al vaciar
    Bytes v;
    if (f && leer_todo(r, v) && v == b) return true;
    std::error_code ec;
    std::filesystem::remove(ruta_de(r), ec);
    return false;
#endif
}
static const char cabecera[4] = {'Q', 'Z', 'S', '1'};
// protege la clave para este equipo (y, en Windows, esta cuenta)
inline bool proteger(const uint8_t clave[32], const Hash& equipo, Bytes& sal) {
#ifdef _WIN32
    DATA_BLOB en{32, const_cast<BYTE*>(clave)}, ent{32, const_cast<BYTE*>(equipo.data())}, s{};
    if (!CryptProtectData(&en, L"Quetzal", &ent, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &s)) return false;
    sal.assign(cabecera, cabecera + 4);
    sal.push_back('W');
    sal.insert(sal.end(), s.pbData, s.pbData + s.cbData);
    LocalFree(s.pbData);
    return true;
#else
    uint8_t salt[16], nonce[12];
    if (!azar(salt, 16) || !azar(nonce, 12)) return false;
    const Bytes k = hkdf(Bytes(equipo.begin(), equipo.end()), Bytes(salt, salt + 16), Bytes{'s', 'e', 'l', 'l', 'o'}, 32);
    const Bytes c = aead_cifrar(k.data(), nonce, Bytes(cabecera, cabecera + 4), Bytes(clave, clave + 32));
    sal.assign(cabecera, cabecera + 4);
    sal.push_back('P');
    sal.insert(sal.end(), salt, salt + 16), sal.insert(sal.end(), nonce, nonce + 12), sal.insert(sal.end(), c.begin(), c.end());
    return true;
#endif
}
inline bool desproteger(const Bytes& b, const Hash& equipo, uint8_t clave[32]) {
    if (b.size() < 5 || std::memcmp(b.data(), cabecera, 4) != 0) return false;
#ifdef _WIN32
    if (b[4] != 'W') return false;
    DATA_BLOB en{static_cast<DWORD>(b.size() - 5), const_cast<BYTE*>(b.data() + 5)}, ent{32, const_cast<BYTE*>(equipo.data())}, s{};
    if (!CryptUnprotectData(&en, nullptr, &ent, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &s)) return false;
    const bool ok = s.cbData == 32;
    if (ok) std::memcpy(clave, s.pbData, 32);
    SecureZeroMemory(s.pbData, s.cbData);
    LocalFree(s.pbData);
    return ok;
#else
    if (b[4] != 'P' || b.size() != 5 + 16 + 12 + 32 + 16) return false;
    const Bytes k = hkdf(Bytes(equipo.begin(), equipo.end()), Bytes(b.begin() + 5, b.begin() + 21), Bytes{'s', 'e', 'l', 'l', 'o'}, 32);
    Bytes claro;
    if (!aead_descifrar(k.data(), b.data() + 21, Bytes(cabecera, cabecera + 4), Bytes(b.begin() + 33, b.end()), claro)) return false;
    std::memcpy(clave, claro.data(), 32);
    return true;
#endif
}
}  // namespace detalle

class Sello {
public:
    // carpeta: la de los datos del usuario (quetzal_datos); equipo: huella_equipo(...)
    Estado abrir(const std::string& carpeta, const Hash& equipo) {
        ruta_ = carpeta + "/sello.bin";
        Bytes b;
        if (!detalle::leer_todo(ruta_, b)) {
            if (!azar(clave_.data(), 32)) return estado_ = Estado::error;
            Bytes p;
            if (!detalle::proteger(clave_.data(), equipo, p) || !detalle::escribir_todo(ruta_, p)) return estado_ = Estado::error;
            return estado_ = Estado::nueva;
        }
        return estado_ = detalle::desproteger(b, equipo, clave_.data()) ? Estado::este_equipo : Estado::otro_equipo;
    }
    Estado estado() const { return estado_; }
    bool abierta() const { return estado_ == Estado::nueva || estado_ == Estado::este_equipo; }
    // "QZC1" ‖ nonce(12) ‖ cifrado ‖ etiqueta(16); nombre = dato asociado (la ruta relativa del archivo)
    bool cifrar(const std::string& nombre, const Bytes& claro, Bytes& sal) const {
        if (!abierta()) return false;
        uint8_t nonce[12];
        if (!azar(nonce, 12)) return false;
        const Bytes c = aead_cifrar(clave_.data(), nonce, Bytes(nombre.begin(), nombre.end()), claro);
        sal.assign({'Q', 'Z', 'C', '1'});
        sal.insert(sal.end(), nonce, nonce + 12), sal.insert(sal.end(), c.begin(), c.end());
        return true;
    }
    bool descifrar(const std::string& nombre, const Bytes& b, Bytes& claro) const {
        if (!abierta() || b.size() < 4 + 12 + 16 || std::memcmp(b.data(), "QZC1", 4) != 0) return false;
        return aead_descifrar(clave_.data(), b.data() + 4, Bytes(nombre.begin(), nombre.end()), Bytes(b.begin() + 16, b.end()), claro);
    }
    static bool es_cifrado(const Bytes& b) { return b.size() >= 4 && std::memcmp(b.data(), "QZC1", 4) == 0; }
    ~Sello() {
        volatile uint8_t* p = clave_.data();
        for (size_t i = 0; i < clave_.size(); ++i) p[i] = 0;
    }

private:
    std::string ruta_;
    std::array<uint8_t, 32> clave_{};
    Estado estado_ = Estado::error;
};

}  // namespace ng::piezas::sello
