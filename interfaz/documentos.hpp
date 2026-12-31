// Nex Gen (Claude) — interfaz/documentos.hpp  (docs/69)
// Texto de documentos con código propio, sin bibliotecas de terceros:
//   · inflar: deflate (RFC 1951) y zlib (RFC 1950) — los ZIP de Office y los flujos FlateDecode de los PDF.
//   · zip: directorio central, «stored» y «deflate»; cada miembro se comprueba con su CRC-32.
//   · DOCX (word/document.xml), XLSX (cadenas compartidas + hojas en el orden del libro), PPTX (diapositivas en orden),
//     ODT/ODS/ODP (content.xml), EPUB (el «spine» del .opf, XHTML → texto).
//   · PDF: objetos sueltos y en flujos de objetos (PDF 1.5+), árbol de páginas con recursos heredados, fuentes con
//     ToUnicode (bfchar/bfrange, 1 o 2 bytes), codificaciones WinAnsi/MacRoman/Differences, anchos (/Widths, /W) para
//     saber dónde van los espacios y los saltos de línea (como pdftotext, en pequeño), formularios (Do) anidados.
//     PDF cifrados: no (se avisa).
// Uso: std::string t, err; documentos::a_texto(bytes, ".pdf", t, err)  → true si sacó texto.
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
// docs/116: fuera de Windows, las dos páginas de código que se usan aquí (1252 y 10000 = MacRoman), con los valores
// que da MultiByteToWideChar(…, MB_ERR_INVALID_CHARS, …) en Windows 10 para 128…255 (0: Windows lo rechaza), sacados
// del propio Windows; 0…127 es ASCII en las dos (comprobado: 0 distintos de 32 a 127).
#include <cstdint>
using UINT = unsigned;
constexpr unsigned MB_ERR_INVALID_CHARS = 8;
inline int MultiByteToWideChar(UINT cp, unsigned, const char* s, int n, wchar_t* w, int nw) {
    static const uint16_t cp1252[128] = {
        0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x008D, 0x017D, 0x008F,
        0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
        0x00A0, 0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7, 0x00A8, 0x00A9, 0x00AA, 0x00AB, 0x00AC, 0x00AD, 0x00AE, 0x00AF,
        0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5, 0x00B6, 0x00B7, 0x00B8, 0x00B9, 0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF,
        0x00C0, 0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7, 0x00C8, 0x00C9, 0x00CA, 0x00CB, 0x00CC, 0x00CD, 0x00CE, 0x00CF,
        0x00D0, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6, 0x00D7, 0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x00DE, 0x00DF,
        0x00E0, 0x00E1, 0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7, 0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC, 0x00ED, 0x00EE, 0x00EF,
        0x00F0, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7, 0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF};
    static const uint16_t cp10000[128] = {
        0x00C4, 0x00C5, 0x00C7, 0x00C9, 0x00D1, 0x00D6, 0x00DC, 0x00E1, 0x00E0, 0x00E2, 0x00E4, 0x00E3, 0x00E5, 0x00E7, 0x00E9, 0x00E8,
        0x00EA, 0x00EB, 0x00ED, 0x00EC, 0x00EE, 0x00EF, 0x00F1, 0x00F3, 0x00F2, 0x00F4, 0x00F6, 0x00F5, 0x00FA, 0x00F9, 0x00FB, 0x00FC,
        0x2020, 0x00B0, 0x00A2, 0x00A3, 0x00A7, 0x2022, 0x00B6, 0x00DF, 0x00AE, 0x00A9, 0x2122, 0x00B4, 0x00A8, 0x2260, 0x00C6, 0x00D8,
        0x221E, 0x00B1, 0x2264, 0x2265, 0x00A5, 0x00B5, 0x2202, 0x2211, 0x220F, 0x03C0, 0x222B, 0x00AA, 0x00BA, 0x2126, 0x00E6, 0x00F8,
        0x00BF, 0x00A1, 0x00AC, 0x221A, 0x0192, 0x2248, 0x2206, 0x00AB, 0x00BB, 0x2026, 0x00A0, 0x00C0, 0x00C3, 0x00D5, 0x0152, 0x0153,
        0x2013, 0x2014, 0x201C, 0x201D, 0x2018, 0x2019, 0x00F7, 0x25CA, 0x00FF, 0x0178, 0x2044, 0x20AC, 0x2039, 0x203A, 0xFB01, 0xFB02,
        0x2021, 0x00B7, 0x201A, 0x201E, 0x2030, 0x00C2, 0x00CA, 0x00C1, 0x00CB, 0x00C8, 0x00CD, 0x00CE, 0x00CF, 0x00CC, 0x00D3, 0x00D4,
        0x0000, 0x00D2, 0x00DA, 0x00DB, 0x00D9, 0x0131, 0x02C6, 0x02DC, 0x00AF, 0x02D8, 0x02D9, 0x02DA, 0x00B8, 0x02DD, 0x02DB, 0x02C7};
    if (n != 1 || nw < 1 || (cp != 1252 && cp != 10000)) return 0;  // aquí sólo se usa de byte en byte
    const unsigned char c = static_cast<unsigned char>(*s);
    const unsigned u = c < 128 ? c : (cp == 1252 ? cp1252 : cp10000)[c - 128];
    if (!u) return 0;
    *w = static_cast<wchar_t>(u);
    return 1;
}
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace documentos {

// ============================================================================ inflar (RFC 1951)
namespace inflar {
struct Bits {
    const uint8_t* p;
    size_t n, i = 0;
    uint32_t buf = 0;
    int cnt = 0;
    bool mal = false;
    int bits(int k) {
        uint32_t v = buf;
        while (cnt < k) {
            if (i >= n) { mal = true; return 0; }
            v |= static_cast<uint32_t>(p[i++]) << cnt;
            cnt += 8;
        }
        buf = v >> k, cnt -= k;
        return static_cast<int>(v & ((1u << k) - 1));
    }
};
struct Huff {
    uint16_t cuenta[16] = {};
    std::vector<uint16_t> simbolo;
};
// códigos canónicos a partir de las longitudes; false si el conjunto está sobresuscrito
inline bool construir(Huff& h, const uint8_t* largo, int n) {
    std::fill(std::begin(h.cuenta), std::end(h.cuenta), 0);
    for (int s = 0; s < n; ++s) ++h.cuenta[largo[s]];
    if (h.cuenta[0] == n) { h.simbolo.assign(n, 0); return true; }
    int libres = 1;
    for (int l = 1; l < 16; ++l) {
        libres <<= 1, libres -= h.cuenta[l];
        if (libres < 0) return false;
    }
    uint16_t desde[16];
    desde[1] = 0;
    for (int l = 1; l < 15; ++l) desde[l + 1] = desde[l] + h.cuenta[l];
    h.simbolo.assign(n, 0);
    for (int s = 0; s < n; ++s)
        if (largo[s]) h.simbolo[desde[largo[s]]++] = static_cast<uint16_t>(s);
    return true;
}
inline int descodificar(Bits& b, const Huff& h) {
    int codigo = 0, primero = 0, indice = 0;
    for (int l = 1; l < 16; ++l) {
        codigo |= b.bits(1);
        if (b.mal) return -1;
        const int c = h.cuenta[l];
        if (codigo - c < primero) return h.simbolo[indice + (codigo - primero)];
        indice += c, primero += c, primero <<= 1, codigo <<= 1;
    }
    return -1;
}
// deflate crudo → out; false si el flujo está roto (out tiene lo que se pudo sacar). tope: bytes máximos de salida
inline bool crudo(const uint8_t* p, size_t n, std::string& out, size_t tope = 512u << 20, size_t* usados = nullptr) {
    static const uint16_t LB[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const uint8_t LE[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const uint16_t DB[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const uint8_t DE[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    static const uint8_t ORDEN[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    Bits b{p, n};
    Huff fl, fd;
    {
        uint8_t l[320];
        int s = 0;
        for (; s < 144; ++s) l[s] = 8;
        for (; s < 256; ++s) l[s] = 9;
        for (; s < 280; ++s) l[s] = 7;
        for (; s < 288; ++s) l[s] = 8;
        construir(fl, l, 288);
        for (s = 0; s < 30; ++s) l[s] = 5;
        construir(fd, l, 30);
    }
    auto bloque = [&](const Huff& hl, const Huff& hd) -> bool {
        for (;;) {
            int s = descodificar(b, hl);
            if (s < 0) return false;
            if (s < 256) {
                if (out.size() >= tope) return false;
                out += static_cast<char>(s);
                continue;
            }
            if (s == 256) return true;
            s -= 257;
            if (s >= 29) return false;
            const int largo = LB[s] + b.bits(LE[s]);
            const int ds = descodificar(b, hd);
            if (ds < 0 || ds >= 30 || b.mal) return false;
            const size_t dist = static_cast<size_t>(DB[ds] + b.bits(DE[ds]));
            if (b.mal || dist > out.size() || out.size() + largo > tope) return false;
            const size_t a = out.size() - dist;
            for (int k = 0; k < largo; ++k) out += out[a + k];
        }
    };
    for (bool ultimo = false; !ultimo;) {
        ultimo = b.bits(1);
        const int tipo = b.bits(2);
        if (b.mal) return false;
        if (tipo == 0) {
            b.buf = 0, b.cnt = 0;  // al byte
            if (b.i + 4 > n) return false;
            const unsigned len = p[b.i] | (p[b.i + 1] << 8), nlen = p[b.i + 2] | (p[b.i + 3] << 8);
            b.i += 4;
            if ((len ^ 0xFFFF) != nlen || b.i + len > n || out.size() + len > tope) return false;
            out.append(reinterpret_cast<const char*>(p + b.i), len), b.i += len;
        } else if (tipo == 1) {
            if (!bloque(fl, fd)) return false;
        } else if (tipo == 2) {
            const int nl = b.bits(5) + 257, nd = b.bits(5) + 1, nc = b.bits(4) + 4;
            if (b.mal || nl > 286 || nd > 30) return false;
            uint8_t l[320] = {};
            for (int k = 0; k < nc; ++k) l[ORDEN[k]] = static_cast<uint8_t>(b.bits(3));
            Huff hc;
            if (b.mal || !construir(hc, l, 19)) return false;
            uint8_t ls[320] = {};
            for (int k = 0; k < nl + nd;) {
                int s = descodificar(b, hc);
                if (s < 0) return false;
                if (s < 16) { ls[k++] = static_cast<uint8_t>(s); continue; }
                int rep = 0, v = 0;
                if (s == 16) {
                    if (!k) return false;
                    v = ls[k - 1], rep = 3 + b.bits(2);
                } else if (s == 17) rep = 3 + b.bits(3);
                else rep = 11 + b.bits(7);
                if (b.mal || k + rep > nl + nd) return false;
                while (rep--) ls[k++] = static_cast<uint8_t>(v);
            }
            if (ls[256] == 0) return false;
            Huff hl, hd;
            if (!construir(hl, ls, nl) || !construir(hd, ls + nl, nd)) return false;
            if (!bloque(hl, hd)) return false;
        } else return false;
    }
    if (usados) *usados = b.i;
    return true;
}
// zlib (cabecera de 2 bytes + deflate); sin cabecera, se intenta como deflate crudo
inline bool zlib(const std::string& in, std::string& out, size_t tope = 512u << 20) {
    out.clear();
    const auto* p = reinterpret_cast<const uint8_t*>(in.data());
    if (in.size() >= 2 && (p[0] & 0x0F) == 8 && ((p[0] << 8) | p[1]) % 31 == 0) return crudo(p + 2, in.size() - 2, out, tope);
    return crudo(p, in.size(), out, tope);
}
}  // namespace inflar

inline uint32_t crc32(const std::string& s) {
    static uint32_t T[256];
    static bool hecho = false;
    if (!hecho) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            T[i] = c;
        }
        hecho = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (unsigned char b : s) c = T[(c ^ b) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

// ============================================================================ zip
struct Zip {
    struct Miembro {
        std::string nombre;
        uint16_t metodo = 0, banderas = 0;
        uint32_t crc = 0, comp = 0, tam = 0, local = 0;
    };
    const std::string* d = nullptr;
    std::vector<Miembro> ms;
    uint64_t crc_bien = 0, crc_mal = 0;
    static uint32_t u32(const std::string& s, size_t i) { return static_cast<uint8_t>(s[i]) | (static_cast<uint8_t>(s[i + 1]) << 8) | (static_cast<uint8_t>(s[i + 2]) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 3])) << 24); }
    static uint16_t u16(const std::string& s, size_t i) { return static_cast<uint16_t>(static_cast<uint8_t>(s[i]) | (static_cast<uint8_t>(s[i + 1]) << 8)); }
    bool abrir(const std::string& datos) {
        d = &datos;
        if (datos.size() < 22) return false;
        size_t e = std::string::npos;
        for (size_t i = datos.size() - 22, fin = datos.size() > 65557 ? datos.size() - 65557 : 0;; --i) {
            if (u32(datos, i) == 0x06054b50u) { e = i; break; }
            if (i == fin) break;
        }
        if (e == std::string::npos) return false;
        const size_t n = u16(datos, e + 10), cd = u32(datos, e + 16);
        size_t p = cd;
        for (size_t k = 0; k < n; ++k) {
            if (p + 46 > datos.size() || u32(datos, p) != 0x02014b50u) return !ms.empty();
            Miembro m;
            m.banderas = u16(datos, p + 8), m.metodo = u16(datos, p + 10), m.crc = u32(datos, p + 16), m.comp = u32(datos, p + 20), m.tam = u32(datos, p + 24);
            const size_t ln = u16(datos, p + 28), le = u16(datos, p + 30), lc = u16(datos, p + 32);
            m.local = u32(datos, p + 42);
            if (p + 46 + ln > datos.size()) return !ms.empty();
            m.nombre = datos.substr(p + 46, ln);
            ms.push_back(m);
            p += 46 + ln + le + lc;
        }
        return true;
    }
    const Miembro* buscar(const std::string& nombre) const {
        for (const auto& m : ms)
            if (m.nombre == nombre) return &m;
        // sin distinguir mayúsculas (algunos EPUB)
        std::string b = nombre;
        for (auto& c : b) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (const auto& m : ms) {
            std::string a = m.nombre;
            for (auto& c : a) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (a == b) return &m;
        }
        return nullptr;
    }
    bool leer(const Miembro& m, std::string& out) {
        out.clear();
        const std::string& s = *d;
        if (m.banderas & 1) return false;  // cifrado
        if (m.local + 30 > s.size() || u32(s, m.local) != 0x04034b50u) return false;
        const size_t ini = m.local + 30 + u16(s, m.local + 26) + u16(s, m.local + 28);
        if (ini + m.comp > s.size()) return false;
        bool ok;
        if (m.metodo == 0) out = s.substr(ini, m.tam), ok = true;
        else if (m.metodo == 8) ok = inflar::crudo(reinterpret_cast<const uint8_t*>(s.data() + ini), m.comp, out, std::max<size_t>(m.tam, 1) + 16);
        else return false;
        if (!ok || out.size() != m.tam || crc32(out) != m.crc) { ++crc_mal; return false; }
        ++crc_bien;
        return true;
    }
    bool leer(const std::string& nombre, std::string& out) {
        const Miembro* m = buscar(nombre);
        return m && leer(*m, out);
    }
};

// ============================================================================ texto UTF-8 y XML
inline void cp_utf8(std::string& o, uint32_t c) {
    if (c < 0x80) o += static_cast<char>(c);
    else if (c < 0x800) o += static_cast<char>(0xC0 | (c >> 6)), o += static_cast<char>(0x80 | (c & 63));
    else if (c < 0x10000) o += static_cast<char>(0xE0 | (c >> 12)), o += static_cast<char>(0x80 | ((c >> 6) & 63)), o += static_cast<char>(0x80 | (c & 63));
    else if (c < 0x110000) o += static_cast<char>(0xF0 | (c >> 18)), o += static_cast<char>(0x80 | ((c >> 12) & 63)), o += static_cast<char>(0x80 | ((c >> 6) & 63)), o += static_cast<char>(0x80 | (c & 63));
}
// entidades XML y las de HTML más comunes (EPUB)
inline std::string entidades(std::string_view s) {
    static const std::unordered_map<std::string, uint32_t> N = {
        {"amp", '&'}, {"lt", '<'}, {"gt", '>'}, {"quot", '"'}, {"apos", '\''}, {"nbsp", 0xA0}, {"iexcl", 0xA1}, {"copy", 0xA9}, {"laquo", 0xAB}, {"reg", 0xAE},
        {"deg", 0xB0}, {"middot", 0xB7}, {"raquo", 0xBB}, {"iquest", 0xBF}, {"Aacute", 0xC1}, {"Eacute", 0xC9}, {"Iacute", 0xCD}, {"Ntilde", 0xD1},
        {"Oacute", 0xD3}, {"Uacute", 0xDA}, {"Uuml", 0xDC}, {"aacute", 0xE1}, {"agrave", 0xE0}, {"acirc", 0xE2}, {"auml", 0xE4}, {"ccedil", 0xE7},
        {"eacute", 0xE9}, {"egrave", 0xE8}, {"ecirc", 0xEA}, {"euml", 0xEB}, {"iacute", 0xED}, {"igrave", 0xEC}, {"icirc", 0xEE}, {"iuml", 0xEF},
        {"ntilde", 0xF1}, {"oacute", 0xF3}, {"ograve", 0xF2}, {"ocirc", 0xF4}, {"ouml", 0xF6}, {"uacute", 0xFA}, {"ugrave", 0xF9}, {"ucirc", 0xFB},
        {"uuml", 0xFC}, {"ndash", 0x2013}, {"mdash", 0x2014}, {"lsquo", 0x2018}, {"rsquo", 0x2019}, {"ldquo", 0x201C}, {"rdquo", 0x201D},
        {"bull", 0x2022}, {"hellip", 0x2026}, {"euro", 0x20AC}, {"shy", 0xAD}, {"times", 0xD7}, {"ordf", 0xAA}, {"ordm", 0xBA}};
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '&') { o += s[i]; continue; }
        const size_t f = s.find(';', i);
        if (f == std::string_view::npos || f - i > 10) { o += '&'; continue; }
        const std::string_view e = s.substr(i + 1, f - i - 1);
        uint32_t c = 0;
        if (!e.empty() && e[0] == '#') c = e.size() > 1 && (e[1] == 'x' || e[1] == 'X') ? std::strtoul(std::string(e.substr(2)).c_str(), nullptr, 16) : std::strtoul(std::string(e.substr(1)).c_str(), nullptr, 10);
        else if (auto it = N.find(std::string(e)); it != N.end()) c = it->second;
        if (!c) { o += '&'; continue; }
        if (c == 0xAD) { i = f; continue; }  // guion blando
        cp_utf8(o, c == 0xA0 ? ' ' : c), i = f;
    }
    return o;
}
// recorre las etiquetas: et(nombre sin espacio de nombres ni '/', es_cierre, autocierre, atributos); tx(texto crudo)
inline void recorrer_xml(std::string_view x, const std::function<void(std::string_view, bool, bool, std::string_view)>& et, const std::function<void(std::string_view)>& tx) {
    size_t i = 0;
    while (i < x.size()) {
        const size_t a = x.find('<', i);
        if (a == std::string_view::npos) { tx(x.substr(i)); break; }
        if (a > i) tx(x.substr(i, a - i));
        if (x.compare(a, 4, "<!--") == 0) { const size_t f = x.find("-->", a); i = f == std::string_view::npos ? x.size() : f + 3; continue; }
        if (x.compare(a, 9, "<![CDATA[") == 0) {
            const size_t f = x.find("]]>", a);
            const std::string_view c = x.substr(a + 9, (f == std::string_view::npos ? x.size() : f) - a - 9);
            std::string esc;  // el texto de CDATA ya es literal: se escapa '&' para que entidades() lo deje igual
            for (char ch : c) esc += ch == '&' ? std::string("&amp;") : std::string(1, ch);
            tx(esc);
            i = f == std::string_view::npos ? x.size() : f + 3;
            continue;
        }
        if (x.compare(a, 2, "<?") == 0 || x.compare(a, 2, "<!") == 0) { const size_t f = x.find('>', a); i = f == std::string_view::npos ? x.size() : f + 1; continue; }
        // fin de la etiqueta (respetando comillas)
        size_t f = a + 1;
        char q = 0;
        for (; f < x.size(); ++f) {
            if (q) { if (x[f] == q) q = 0; }
            else if (x[f] == '"' || x[f] == '\'') q = x[f];
            else if (x[f] == '>') break;
        }
        std::string_view t = x.substr(a + 1, f - a - 1);
        i = f + 1;
        const bool cierre = !t.empty() && t[0] == '/';
        if (cierre) t.remove_prefix(1);
        const bool solo = !t.empty() && t.back() == '/';
        if (solo) t.remove_suffix(1);
        size_t e = 0;
        while (e < t.size() && !std::isspace(static_cast<unsigned char>(t[e]))) ++e;
        std::string_view nombre = t.substr(0, e);
        const size_t dp = nombre.find(':');
        if (dp != std::string_view::npos) nombre.remove_prefix(dp + 1);
        et(nombre, cierre, solo, t.substr(e));
    }
}
inline std::string atributo(std::string_view attrs, std::string_view k) {
    for (size_t p = 0; (p = attrs.find(k, p)) != std::string_view::npos; p += k.size()) {
        if (p > 0 && !std::isspace(static_cast<unsigned char>(attrs[p - 1])) && attrs[p - 1] != ':') continue;
        size_t q = p + k.size();
        while (q < attrs.size() && std::isspace(static_cast<unsigned char>(attrs[q]))) ++q;
        if (q >= attrs.size() || attrs[q] != '=') continue;
        ++q;
        while (q < attrs.size() && std::isspace(static_cast<unsigned char>(attrs[q]))) ++q;
        if (q >= attrs.size() || (attrs[q] != '"' && attrs[q] != '\'')) continue;
        const char c = attrs[q];
        const size_t f = attrs.find(c, q + 1);
        if (f == std::string_view::npos) return "";
        return entidades(attrs.substr(q + 1, f - q - 1));
    }
    return "";
}
// líneas en blanco de más fuera; espacios a los lados de cada línea fuera
inline std::string ordenar(const std::string& t) {
    std::string o;
    size_t i = 0;
    int vacias = 0;
    while (i <= t.size()) {
        size_t e = t.find('\n', i);
        if (e == std::string::npos) e = t.size();
        std::string l = t.substr(i, e - i);
        while (!l.empty() && (l.back() == ' ' || l.back() == '\r' || l.back() == '\t')) l.pop_back();
        size_t k = 0;
        while (k < l.size() && l[k] == ' ') ++k;
        l.erase(0, k);
        if (l.empty()) {
            if (++vacias <= 1 && !o.empty()) o += '\n';
        } else vacias = 0, o += l + '\n';
        if (e == t.size()) break;
        i = e + 1;
    }
    while (!o.empty() && o.back() == '\n') o.pop_back();
    return o.empty() ? o : o + '\n';
}

// ---------------------------------------------------------------------------- formatos de Office y abiertos
inline std::string docx(const std::string& xml) {
    std::string o;
    bool en_t = false, borrado = false;
    recorrer_xml(xml, [&](std::string_view n, bool c, bool s, std::string_view) {
        if (n == "t") en_t = !c && !s;
        else if (n == "delText" || n == "instrText") borrado = !c && !s;
        else if ((n == "tab" || n == "ptab") && (s || !c)) o += '\t';
        else if ((n == "br" || n == "cr") && (s || !c)) o += '\n';
        else if (n == "p" && c) o += '\n';
        else if (n == "tc" && c) o += '\t';
        else if (n == "tr" && c) o += '\n';
    }, [&](std::string_view t) { if (en_t && !borrado) o += entidades(t); });
    return o;
}
inline std::string pptx_diapositiva(const std::string& xml) {
    std::string o;
    bool en_t = false;
    recorrer_xml(xml, [&](std::string_view n, bool c, bool s, std::string_view) {
        if (n == "t") en_t = !c && !s;
        else if (n == "p" && c) o += '\n';
        else if (n == "br" && (s || !c)) o += '\n';
        else if (n == "tc" && c) o += '\t';
        else if (n == "tr" && c) o += '\n';
    }, [&](std::string_view t) { if (en_t) o += entidades(t); });
    return o;
}
inline std::string odf(const std::string& xml) {
    std::string o;
    int en_cuerpo = 0;
    recorrer_xml(xml, [&](std::string_view n, bool c, bool s, std::string_view a) {
        if (n == "body") en_cuerpo += c ? -1 : 1;
        else if ((n == "p" || n == "h") && (c || s)) o += '\n';
        else if (n == "tab" && (s || !c)) o += '\t';
        else if (n == "line-break" && (s || !c)) o += '\n';
        else if (n == "s" && (s || !c)) {
            const std::string k = atributo(a, "c");
            o += std::string(k.empty() ? 1 : std::max(1, std::min(64, std::atoi(k.c_str()))), ' ');
        } else if (n == "table-cell" && (c || s)) o += '\t';
        else if (n == "table-row" && c) o += '\n';
    }, [&](std::string_view t) { if (en_cuerpo > 0) o += entidades(t); });
    return o;
}
inline int columna(std::string_view ref) {  // «BC12» → 54
    int c = 0;
    for (char ch : ref) {
        if (ch >= 'A' && ch <= 'Z') c = c * 26 + (ch - 'A' + 1);
        else if (ch >= 'a' && ch <= 'z') c = c * 26 + (ch - 'a' + 1);
        else break;
    }
    return c - 1;
}
// XHTML → texto (EPUB)
inline std::string html(const std::string& x) {
    static const std::set<std::string> BLOQUE = {"p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "blockquote", "section", "article", "pre", "dd", "dt", "table", "ul", "ol", "hr"};
    std::string o;
    int saltar = 0;
    recorrer_xml(x, [&](std::string_view n, bool c, bool s, std::string_view) {
        std::string m(n);
        for (auto& ch : m) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (m == "script" || m == "style" || m == "head") { if (!s) saltar += c ? -1 : 1; return; }
        if (m == "br") o += '\n';
        else if (m == "td" || m == "th") { if (c) o += '\t'; }
        else if (BLOQUE.count(m)) o += '\n';
    }, [&](std::string_view t) {
        if (saltar > 0) return;
        std::string u = entidades(t);
        for (auto& ch : u)
            if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
        o += u;
    });
    return o;
}
inline std::string dir_de(const std::string& r) { const size_t p = r.rfind('/'); return p == std::string::npos ? "" : r.substr(0, p + 1); }
inline std::string unir_ruta(const std::string& base, std::string rel) {
    std::string d;
    for (size_t i = 0; i < rel.size(); ++i)  // %20…
        if (rel[i] == '%' && i + 2 < rel.size()) d += static_cast<char>(std::strtol(rel.substr(i + 1, 2).c_str(), nullptr, 16)), i += 2;
        else d += rel[i];
    const size_t h = d.find('#');
    if (h != std::string::npos) d.resize(h);
    std::vector<std::string> partes;
    std::string todo = d.rfind('/', 0) == 0 ? d.substr(1) : base + d, p;
    for (size_t i = 0; i <= todo.size(); ++i)
        if (i == todo.size() || todo[i] == '/') {
            if (p == "..") { if (!partes.empty()) partes.pop_back(); }
            else if (!p.empty() && p != ".") partes.push_back(p);
            p.clear();
        } else p += todo[i];
    std::string r;
    for (size_t i = 0; i < partes.size(); ++i) r += (i ? "/" : "") + partes[i];
    return r;
}

inline bool de_zip(const std::string& b, const std::string& ext, std::string& t, std::string& err) {
    Zip z;
    if (!z.abrir(b)) { err = "no es un ZIP válido"; return false; }
    std::string x;
    if (ext == ".docx" || ext == ".docm") {
        if (!z.leer("word/document.xml", x)) { err = "falta word/document.xml (o su CRC no cuadra)"; return false; }
        t = docx(x);
    } else if (ext == ".pptx" || ext == ".pptm") {
        std::vector<std::pair<int, std::string>> v;
        for (const auto& m : z.ms)
            if (m.nombre.rfind("ppt/slides/slide", 0) == 0 && m.nombre.size() > 20 && m.nombre.substr(m.nombre.size() - 4) == ".xml")
                v.emplace_back(std::atoi(m.nombre.c_str() + 16), m.nombre);
        std::sort(v.begin(), v.end());
        for (const auto& [k, n] : v)
            if (z.leer(n, x)) t += "## Diapositiva " + std::to_string(k) + "\n" + pptx_diapositiva(x) + "\n";
    } else if (ext == ".xlsx" || ext == ".xlsm") {
        std::vector<std::string> comp;
        if (z.leer("xl/sharedStrings.xml", x)) {
            std::string cur;
            bool en_si = false, en_t = false;
            recorrer_xml(x, [&](std::string_view n, bool c, bool s, std::string_view) {
                if (n == "si") { if (c) comp.push_back(cur), en_si = false; else if (!s) cur.clear(), en_si = true; else comp.push_back(""); }
                else if (n == "t") en_t = !c && !s;
                else if (n == "rPh") en_t = false;  // fonética (japonés): no
            }, [&](std::string_view s) { if (en_si && en_t) cur += entidades(s); });
        }
        // hojas en el orden del libro, con su nombre y su archivo (por las relaciones)
        std::map<std::string, std::string> rel;
        if (z.leer("xl/_rels/workbook.xml.rels", x))
            recorrer_xml(x, [&](std::string_view n, bool, bool, std::string_view a) { if (n == "Relationship") rel[atributo(a, "Id")] = atributo(a, "Target"); }, [](std::string_view) {});
        std::vector<std::pair<std::string, std::string>> hojas;
        if (z.leer("xl/workbook.xml", x))
            recorrer_xml(x, [&](std::string_view n, bool c, bool, std::string_view a) {
                if (n != "sheet" || c) return;
                std::string r = rel[atributo(a, "r:id")];
                if (r.empty()) r = rel[atributo(a, "id")];
                if (!r.empty()) hojas.emplace_back(atributo(a, "name"), r.rfind("/", 0) == 0 ? r.substr(1) : "xl/" + r);
            }, [](std::string_view) {});
        for (const auto& [nombre, archivo] : hojas) {
            if (!z.leer(archivo, x)) continue;
            t += "## Hoja «" + nombre + "»\n";
            std::vector<std::string> fila;
            std::string tipo, valor;
            int col = -1, filas = 0;
            bool en_v = false;
            auto cerrar_fila = [&] {
                while (!fila.empty() && fila.back().empty()) fila.pop_back();
                if (!fila.empty()) {
                    for (size_t k = 0; k < fila.size(); ++k) t += (k ? "\t" : "") + fila[k];
                    t += "\n", ++filas;
                }
                fila.clear();
            };
            recorrer_xml(x, [&](std::string_view n, bool c, bool s, std::string_view a) {
                if (n == "row") { if (c || s) cerrar_fila(); }
                else if (n == "c") {
                    if (!c) {
                        tipo = atributo(a, "t"), valor.clear();
                        const std::string r = atributo(a, "r");
                        col = r.empty() ? static_cast<int>(fila.size()) : columna(r);
                    }
                    if (c || s) {
                        if (col >= 0 && col < 16384) {
                            std::string v = valor;
                            if (tipo == "s") { const size_t k = std::strtoul(valor.c_str(), nullptr, 10); v = k < comp.size() ? comp[k] : ""; }
                            else if (tipo == "b") v = valor == "1" ? "VERDADERO" : "FALSO";
                            for (auto& ch : v)
                                if (ch == '\t' || ch == '\n' || ch == '\r') ch = ' ';
                            if (static_cast<int>(fila.size()) <= col) fila.resize(col + 1);
                            fila[col] = v;
                        }
                        col = -1;
                    }
                } else if (n == "v" || n == "t") en_v = !c && !s;
            }, [&](std::string_view s) { if (en_v && col >= 0) valor += entidades(s); });
            cerrar_fila();
            t += "\n";
            if (t.size() > (8u << 20)) break;
        }
    } else if (ext == ".odt" || ext == ".ods" || ext == ".odp") {
        if (!z.leer("content.xml", x)) { err = "falta content.xml"; return false; }
        t = odf(x);
    } else if (ext == ".epub") {
        std::string opf;
        if (z.leer("META-INF/container.xml", x))
            recorrer_xml(x, [&](std::string_view n, bool, bool, std::string_view a) { if (n == "rootfile" && opf.empty()) opf = atributo(a, "full-path"); }, [](std::string_view) {});
        if (opf.empty() || !z.leer(opf, x)) { err = "EPUB sin .opf"; return false; }
        std::map<std::string, std::string> man;
        std::vector<std::string> orden;
        recorrer_xml(x, [&](std::string_view n, bool c, bool, std::string_view a) {
            if (c) return;
            if (n == "item") man[atributo(a, "id")] = atributo(a, "href");
            else if (n == "itemref") orden.push_back(atributo(a, "idref"));
        }, [](std::string_view) {});
        const std::string base = dir_de(opf);
        for (const auto& id : orden) {
            auto it = man.find(id);
            if (it == man.end()) continue;
            if (z.leer(unir_ruta(base, it->second), x)) t += html(x) + "\n";
            if (t.size() > (16u << 20)) break;
        }
    } else { err = "formato ZIP desconocido"; return false; }
    t = ordenar(t);
    if (z.crc_mal) err = std::to_string(z.crc_mal) + " miembros con CRC distinto";
    return !t.empty();
}

// ============================================================================ PDF
namespace pdf {
struct Obj;
using P = std::shared_ptr<Obj>;
struct Obj {
    enum T { nulo, booleano, num, cad, nombre, arr, dict, ref, op } t = nulo;
    double n = 0;
    std::string s;                                // cadena, nombre u operador
    std::vector<P> a;                             // arreglo
    std::vector<std::pair<std::string, P>> d;     // diccionario
    int id = 0;                                   // referencia
    std::shared_ptr<std::string> flujo;           // bytes crudos del flujo (sin decodificar)
    const Obj* get(const std::string& k) const {
        for (const auto& [kk, v] : d)
            if (kk == k) return v.get();
        return nullptr;
    }
};
inline bool blanco(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t' || c == '\f' || c == '\0'; }
inline bool delim(char c) { return c == '(' || c == ')' || c == '<' || c == '>' || c == '[' || c == ']' || c == '{' || c == '}' || c == '/' || c == '%'; }
struct Lexico {
    std::string_view s;
    size_t i = 0;
    void blancos() {
        while (i < s.size()) {
            if (blanco(s[i])) ++i;
            else if (s[i] == '%') { while (i < s.size() && s[i] != '\n' && s[i] != '\r') ++i; }
            else break;
        }
    }
    P valor(int prof = 0) {
        blancos();
        auto o = std::make_shared<Obj>();
        if (i >= s.size() || prof > 64) return o;
        const char c = s[i];
        if (c == '/') {
            ++i;
            o->t = Obj::nombre;
            while (i < s.size() && !blanco(s[i]) && !delim(s[i])) {
                if (s[i] == '#' && i + 2 < s.size()) o->s += static_cast<char>(std::strtol(std::string(s.substr(i + 1, 2)).c_str(), nullptr, 16)), i += 3;
                else o->s += s[i++];
            }
        } else if (c == '(') {
            ++i;
            o->t = Obj::cad;
            int nivel = 1;
            while (i < s.size()) {
                char ch = s[i++];
                if (ch == '\\' && i < s.size()) {
                    char e = s[i++];
                    switch (e) {
                        case 'n': o->s += '\n'; break;
                        case 'r': o->s += '\r'; break;
                        case 't': o->s += '\t'; break;
                        case 'b': o->s += '\b'; break;
                        case 'f': o->s += '\f'; break;
                        case '\r': if (i < s.size() && s[i] == '\n') ++i; break;
                        case '\n': break;
                        default:
                            if (e >= '0' && e <= '7') {
                                int v = e - '0';
                                for (int k = 0; k < 2 && i < s.size() && s[i] >= '0' && s[i] <= '7'; ++k) v = v * 8 + (s[i++] - '0');
                                o->s += static_cast<char>(v & 0xFF);
                            } else o->s += e;
                    }
                    continue;
                }
                if (ch == '(') ++nivel;
                else if (ch == ')' && --nivel == 0) break;
                o->s += ch;
            }
        } else if (c == '<' && i + 1 < s.size() && s[i + 1] == '<') {
            i += 2;
            o->t = Obj::dict;
            for (;;) {
                blancos();
                if (i >= s.size()) break;
                if (s[i] == '>' && i + 1 < s.size() && s[i + 1] == '>') { i += 2; break; }
                P k = valor(prof + 1);
                if (k->t != Obj::nombre) { if (k->t == Obj::nulo && i >= s.size()) break; continue; }
                P v = valor(prof + 1);
                o->d.emplace_back(k->s, v);
            }
        } else if (c == '<') {
            ++i;
            o->t = Obj::cad;
            std::string h;
            while (i < s.size() && s[i] != '>') { if (std::isxdigit(static_cast<unsigned char>(s[i]))) h += s[i]; ++i; }
            if (i < s.size()) ++i;
            if (h.size() % 2) h += '0';
            for (size_t k = 0; k < h.size(); k += 2) o->s += static_cast<char>(std::strtol(h.substr(k, 2).c_str(), nullptr, 16));
        } else if (c == '[') {
            ++i;
            o->t = Obj::arr;
            for (;;) {
                blancos();
                if (i >= s.size()) break;
                if (s[i] == ']') { ++i; break; }
                o->a.push_back(valor(prof + 1));
            }
        } else if (c == ']' || c == '>' || c == ')' || c == '{' || c == '}') {
            ++i;  // suelto: se ignora
        } else if (c == '+' || c == '-' || c == '.' || (c >= '0' && c <= '9')) {
            const size_t a = i;
            ++i;
            while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '.')) ++i;
            o->t = Obj::num, o->n = std::strtod(std::string(s.substr(a, i - a)).c_str(), nullptr);
            // ¿«N G R»?
            const bool entero = s.substr(a, i - a).find('.') == std::string_view::npos && c != '-' && c != '+';
            if (entero) {
                const size_t guarda = i;
                blancos();
                const size_t b = i;
                while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
                if (i > b) {
                    blancos();
                    if (i < s.size() && s[i] == 'R' && (i + 1 >= s.size() || blanco(s[i + 1]) || delim(s[i + 1]))) {
                        ++i;
                        o->t = Obj::ref, o->id = static_cast<int>(o->n);
                        return o;
                    }
                }
                i = guarda;
            }
        } else {
            const size_t a = i;
            while (i < s.size() && !blanco(s[i]) && !delim(s[i])) ++i;
            if (i == a) { ++i; return o; }
            const std::string_view w = s.substr(a, i - a);
            if (w == "true" || w == "false") o->t = Obj::booleano, o->n = w == "true";
            else if (w == "null") o->t = Obj::nulo;
            else o->t = Obj::op, o->s = std::string(w);
        }
        return o;
    }
};
inline double num(const Obj* o, double d = 0) { return o && o->t == Obj::num ? o->n : d; }

struct Doc {
    std::string datos;
    std::unordered_map<int, P> objs;
    P raiz;
    bool cifrado = false;
    const Obj* R(const Obj* o, int prof = 0) const {
        while (o && o->t == Obj::ref && prof++ < 32) {
            auto it = objs.find(o->id);
            o = it == objs.end() ? nullptr : it->second.get();
        }
        return o;
    }
    const Obj* get(const Obj* d, const std::string& k) const { d = R(d); return d && d->t == Obj::dict ? R(d->get(k)) : nullptr; }
    // aplica los filtros (FlateDecode, con predictor PNG; ASCIIHex); otros filtros → false
    bool decodificar(const Obj* o, std::string& out) const {
        o = R(o);
        if (!o || !o->flujo) return false;
        out = *o->flujo;
        const Obj* f = get(o, "Filter");
        const Obj* dp = get(o, "DecodeParms");
        std::vector<std::pair<const Obj*, const Obj*>> fs;
        if (f && f->t == Obj::nombre) fs.emplace_back(f, dp);
        else if (f && f->t == Obj::arr)
            for (size_t k = 0; k < f->a.size(); ++k) fs.emplace_back(R(f->a[k].get()), dp && dp->t == Obj::arr && k < dp->a.size() ? R(dp->a[k].get()) : nullptr);
        for (const auto& [fi, pa] : fs) {
            if (!fi || fi->t != Obj::nombre) return false;
            std::string r;
            if (fi->s == "FlateDecode" || fi->s == "Fl") {
                if (!inflar::zlib(out, r, 256u << 20) && r.empty()) return false;
                const int pred = static_cast<int>(num(get(pa, "Predictor"), 1));
                if (pred >= 10) {
                    const int cols = static_cast<int>(num(get(pa, "Columns"), 1)), col = static_cast<int>(num(get(pa, "Colors"), 1)), bpc = static_cast<int>(num(get(pa, "BitsPerComponent"), 8));
                    if (cols < 1 || cols > (1 << 20) || col < 1 || col > 32 || bpc < 1 || bpc > 16) return false;  // docs/128
                    const size_t bpp = std::max(1, col * bpc / 8), fila = static_cast<size_t>((cols * col * bpc + 7) / 8);
                    std::string o2, prev(fila, '\0');
                    for (size_t p = 0; p + 1 + fila <= r.size(); p += 1 + fila) {
                        const int tipo = static_cast<uint8_t>(r[p]);
                        std::string cur = r.substr(p + 1, fila);
                        for (size_t k = 0; k < fila; ++k) {
                            const int a = k >= bpp ? static_cast<uint8_t>(cur[k - bpp]) : 0, b = static_cast<uint8_t>(prev[k]), c = k >= bpp ? static_cast<uint8_t>(prev[k - bpp]) : 0;
                            int x = static_cast<uint8_t>(cur[k]);
                            if (tipo == 1) x += a;
                            else if (tipo == 2) x += b;
                            else if (tipo == 3) x += (a + b) / 2;
                            else if (tipo == 4) { const int pp = a + b - c, pa2 = std::abs(pp - a), pb = std::abs(pp - b), pc = std::abs(pp - c); x += pa2 <= pb && pa2 <= pc ? a : pb <= pc ? b : c; }
                            cur[k] = static_cast<char>(x & 0xFF);
                        }
                        o2 += cur, prev = cur;
                    }
                    r = o2;
                }
            } else if (fi->s == "ASCIIHexDecode" || fi->s == "AHx") {
                std::string h;
                for (char ch : out) { if (ch == '>') break; if (std::isxdigit(static_cast<unsigned char>(ch))) h += ch; }
                if (h.size() % 2) h += '0';
                for (size_t k = 0; k < h.size(); k += 2) r += static_cast<char>(std::strtol(h.substr(k, 2).c_str(), nullptr, 16));
            } else return false;
            out.swap(r);
        }
        return true;
    }
    // todos los «N G obj» del archivo (los posteriores ganan: actualizaciones incrementales) y los de los flujos de objetos
    bool cargar(std::string& err) {
        const std::string_view s(datos);
        if (s.substr(0, 5) != "%PDF-" && s.find("%PDF-") > 1024) { err = "no es un PDF"; return false; }
        std::vector<P> trailers;
        for (size_t p = 0; (p = s.find("obj", p)) != std::string_view::npos; p += 3) {
            if (p + 3 < s.size() && !blanco(s[p + 3]) && !delim(s[p + 3])) continue;
            // hacia atrás: «id gen »
            size_t q = p;
            while (q > 0 && blanco(s[q - 1])) --q;
            size_t g = q;
            while (g > 0 && std::isdigit(static_cast<unsigned char>(s[g - 1]))) --g;
            if (g == q) continue;
            size_t q2 = g;
            while (q2 > 0 && blanco(s[q2 - 1])) --q2;
            if (q2 == g) continue;
            size_t a = q2;
            while (a > 0 && std::isdigit(static_cast<unsigned char>(s[a - 1]))) --a;
            if (a == q2 || (a > 0 && !blanco(s[a - 1]) && !delim(s[a - 1]))) continue;
            const int id = std::atoi(std::string(s.substr(a, q2 - a)).c_str());
            Lexico L{s, p + 3};
            P o = L.valor();
            L.blancos();
            if (L.s.compare(L.i, 6, "stream") == 0) {
                size_t b = L.i + 6;
                if (b < s.size() && s[b] == '\r') ++b;
                if (b < s.size() && s[b] == '\n') ++b;
                const Obj* lo = o->get("Length");
                size_t len = lo && lo->t == Obj::num ? static_cast<size_t>(lo->n) : std::string_view::npos;
                bool ok = len != std::string_view::npos && b + len <= s.size();
                if (ok) {
                    size_t e = b + len;
                    while (e < s.size() && blanco(s[e])) ++e;
                    ok = s.compare(e, 9, "endstream") == 0;
                }
                if (!ok) {
                    const size_t e = s.find("endstream", b);
                    len = (e == std::string_view::npos ? s.size() : e) - b;
                    while (len > 0 && (s[b + len - 1] == '\n' || s[b + len - 1] == '\r')) --len;
                }
                o->flujo = std::make_shared<std::string>(s.substr(b, len));
                p = b + len;
            }
            if (const Obj* ty = o->get("Type"); ty && ty->t == Obj::nombre && ty->s == "XRef") trailers.push_back(o);
            objs[id] = o;
        }
        // flujos de objetos
        std::vector<P> stms;
        for (const auto& [id, o] : objs)
            if (const Obj* ty = o->get("Type"); ty && ty->t == Obj::nombre && ty->s == "ObjStm") stms.push_back(o);
        for (const auto& o : stms) {
            std::string d;
            if (!decodificar(o.get(), d)) continue;
            const int n = static_cast<int>(num(get(o.get(), "N"))), primero = static_cast<int>(num(get(o.get(), "First")));
            Lexico L{d, 0};
            std::vector<std::pair<int, size_t>> v;
            for (int k = 0; k < n; ++k) {
                P a = L.valor(), b = L.valor();
                if (a->t != Obj::num || b->t != Obj::num) break;
                v.emplace_back(static_cast<int>(a->n), static_cast<size_t>(b->n));
            }
            auto guardar = std::make_shared<std::string>(std::move(d));
            for (const auto& [id, off] : v) {
                if (objs.count(id)) continue;
                Lexico M{*guardar, static_cast<size_t>(primero) + off};
                objs[id] = M.valor();
            }
        }
        // el trailer: el último «trailer <<…>>» o el último flujo XRef con /Root
        for (size_t p = s.size(); (p = s.rfind("trailer", p == s.size() ? std::string_view::npos : p - 1)) != std::string_view::npos;) {
            Lexico L{s, p + 7};
            P t = L.valor();
            if (t->t == Obj::dict && t->get("Root")) { trailers.push_back(t); break; }
            if (p == 0) break;
        }
        for (auto it = trailers.rbegin(); it != trailers.rend(); ++it)
            if (const Obj* r = (*it)->get("Root")) {
                if ((*it)->get("Encrypt")) cifrado = true;
                auto o = std::make_shared<Obj>(*r);
                raiz = o;
                break;
            }
        if (!raiz)  // sin trailer: el catálogo a mano
            for (const auto& [id, o] : objs)
                if (const Obj* ty = o->get("Type"); ty && ty->t == Obj::nombre && ty->s == "Catalog") raiz = o;
        if (cifrado) { err = "el PDF está cifrado"; return false; }
        if (!raiz) { err = "PDF sin catálogo"; return false; }
        return true;
    }
};

// ---- fuentes
inline uint32_t glifo(const std::string& n) {
    static const std::unordered_map<std::string, uint32_t> G = {
        {"space", ' '}, {"exclam", '!'}, {"quotedbl", '"'}, {"numbersign", '#'}, {"dollar", '$'}, {"percent", '%'}, {"ampersand", '&'}, {"quotesingle", '\''},
        {"quoteright", 0x2019}, {"parenleft", '('}, {"parenright", ')'}, {"asterisk", '*'}, {"plus", '+'}, {"comma", ','}, {"hyphen", '-'}, {"period", '.'},
        {"slash", '/'}, {"zero", '0'}, {"one", '1'}, {"two", '2'}, {"three", '3'}, {"four", '4'}, {"five", '5'}, {"six", '6'}, {"seven", '7'}, {"eight", '8'},
        {"nine", '9'}, {"colon", ':'}, {"semicolon", ';'}, {"less", '<'}, {"equal", '='}, {"greater", '>'}, {"question", '?'}, {"at", '@'},
        {"bracketleft", '['}, {"backslash", '\\'}, {"bracketright", ']'}, {"asciicircum", '^'}, {"underscore", '_'}, {"grave", '`'}, {"quoteleft", 0x2018},
        {"braceleft", '{'}, {"bar", '|'}, {"braceright", '}'}, {"asciitilde", '~'}, {"exclamdown", 0xA1}, {"questiondown", 0xBF}, {"guillemotleft", 0xAB},
        {"guillemotright", 0xBB}, {"quotedblleft", 0x201C}, {"quotedblright", 0x201D}, {"quotedblbase", 0x201E}, {"quotesinglbase", 0x201A},
        {"endash", 0x2013}, {"emdash", 0x2014}, {"bullet", 0x2022}, {"ellipsis", 0x2026}, {"degree", 0xB0}, {"ordfeminine", 0xAA}, {"ordmasculine", 0xBA},
        {"periodcentered", 0xB7}, {"middot", 0xB7}, {"copyright", 0xA9}, {"registered", 0xAE}, {"trademark", 0x2122}, {"Euro", 0x20AC}, {"section", 0xA7},
        {"paragraph", 0xB6}, {"dagger", 0x2020}, {"daggerdbl", 0x2021}, {"minus", 0x2212}, {"multiply", 0xD7}, {"divide", 0xF7}, {"nbspace", ' '},
        {"Aacute", 0xC1}, {"Agrave", 0xC0}, {"Acircumflex", 0xC2}, {"Adieresis", 0xC4}, {"Atilde", 0xC3}, {"Aring", 0xC5}, {"Ccedilla", 0xC7},
        {"Eacute", 0xC9}, {"Egrave", 0xC8}, {"Ecircumflex", 0xCA}, {"Edieresis", 0xCB}, {"Iacute", 0xCD}, {"Igrave", 0xCC}, {"Icircumflex", 0xCE},
        {"Idieresis", 0xCF}, {"Ntilde", 0xD1}, {"Oacute", 0xD3}, {"Ograve", 0xD2}, {"Ocircumflex", 0xD4}, {"Odieresis", 0xD6}, {"Otilde", 0xD5},
        {"Oslash", 0xD8}, {"Uacute", 0xDA}, {"Ugrave", 0xD9}, {"Ucircumflex", 0xDB}, {"Udieresis", 0xDC}, {"aacute", 0xE1}, {"agrave", 0xE0},
        {"acircumflex", 0xE2}, {"adieresis", 0xE4}, {"atilde", 0xE3}, {"aring", 0xE5}, {"ccedilla", 0xE7}, {"eacute", 0xE9}, {"egrave", 0xE8},
        {"ecircumflex", 0xEA}, {"edieresis", 0xEB}, {"iacute", 0xED}, {"igrave", 0xEC}, {"icircumflex", 0xEE}, {"idieresis", 0xEF}, {"dotlessi", 0x131},
        {"ntilde", 0xF1}, {"oacute", 0xF3}, {"ograve", 0xF2}, {"ocircumflex", 0xF4}, {"odieresis", 0xF6}, {"otilde", 0xF5}, {"oslash", 0xF8},
        {"uacute", 0xFA}, {"ugrave", 0xF9}, {"ucircumflex", 0xFB}, {"udieresis", 0xFC}, {"ydieresis", 0xFF}, {"germandbls", 0xDF}, {"AE", 0xC6},
        {"ae", 0xE6}, {"OE", 0x152}, {"oe", 0x153}, {"fi", 0xFB01}, {"fl", 0xFB02}, {"ff", 0xFB00}, {"ffi", 0xFB03}, {"ffl", 0xFB04}};
    if (n.size() == 1 && std::isalpha(static_cast<unsigned char>(n[0]))) return static_cast<unsigned char>(n[0]);
    if (auto it = G.find(n); it != G.end()) return it->second;
    if (n.size() == 7 && n.rfind("uni", 0) == 0) return std::strtoul(n.c_str() + 3, nullptr, 16);
    if (n.size() >= 5 && n[0] == 'u' && std::isxdigit(static_cast<unsigned char>(n[1]))) return std::strtoul(n.c_str() + 1, nullptr, 16);
    const size_t punto = n.find('.');  // «a.sc», «one.oldstyle»
    if (punto != std::string::npos && punto > 0) return glifo(n.substr(0, punto));
    return 0;
}
struct Fuente {
    int bytes = 1;                                     // 2 en las Type0 (Identity-H)
    std::unordered_map<uint32_t, std::string> uni;     // ToUnicode
    std::array<std::string, 256> simple;               // código → UTF-8 (fuentes simples sin ToUnicode)
    std::unordered_map<uint32_t, double> ancho;        // en milésimas
    double ancho_def = 500;
    bool espacio32 = true;                             // el código 32 es el espacio (para Tw)
};
inline void utf16be(const std::string& b, std::string& o) {
    for (size_t k = 0; k + 1 < b.size(); k += 2) {
        uint32_t c = (static_cast<uint8_t>(b[k]) << 8) | static_cast<uint8_t>(b[k + 1]);
        if (c >= 0xD800 && c < 0xDC00 && k + 3 < b.size()) {
            const uint32_t c2 = (static_cast<uint8_t>(b[k + 2]) << 8) | static_cast<uint8_t>(b[k + 3]);
            c = 0x10000 + ((c - 0xD800) << 10) + (c2 - 0xDC00), k += 2;
        }
        cp_utf8(o, c);
    }
}
inline uint32_t codigo(const std::string& b) { uint32_t c = 0; for (unsigned char ch : b) c = (c << 8) | ch; return c; }
inline void tounicode(const std::string& cm, Fuente& F) {
    Lexico L{cm, 0};
    std::vector<P> pila;
    int bytes_cs = 0;
    while (L.i < cm.size()) {
        P v = L.valor();
        if (v->t != Obj::op) { pila.push_back(v); if (pila.size() > 100000) pila.clear(); continue; }
        const std::string& o = v->s;
        if (o == "begincodespacerange" || o == "beginbfchar" || o == "beginbfrange") pila.clear();
        else if (o == "endcodespacerange") {
            for (const auto& x : pila)
                if (x->t == Obj::cad) bytes_cs = std::max(bytes_cs, static_cast<int>(x->s.size()));
            pila.clear();
        } else if (o == "endbfchar") {
            for (size_t k = 0; k + 1 < pila.size(); k += 2)
                if (pila[k]->t == Obj::cad && pila[k + 1]->t == Obj::cad) {
                    std::string u;
                    utf16be(pila[k + 1]->s, u);
                    F.uni[codigo(pila[k]->s)] = u;
                    if (!bytes_cs) bytes_cs = static_cast<int>(pila[k]->s.size());
                }
            pila.clear();
        } else if (o == "endbfrange") {
            for (size_t k = 0; k + 2 < pila.size(); k += 3) {
                if (pila[k]->t != Obj::cad || pila[k + 1]->t != Obj::cad) continue;
                const uint32_t lo = codigo(pila[k]->s), hi = codigo(pila[k + 1]->s);
                if (hi < lo || hi - lo > 65535) continue;
                if (!bytes_cs) bytes_cs = static_cast<int>(pila[k]->s.size());
                if (pila[k + 2]->t == Obj::cad) {
                    std::string d = pila[k + 2]->s;
                    for (uint32_t c = lo; c <= hi; ++c) {
                        std::string u;
                        utf16be(d, u);
                        F.uni[c] = u;
                        for (size_t q = d.size(); q-- > 0;) { if (++reinterpret_cast<uint8_t&>(d[q]) != 0) break; }  // el último código +1
                    }
                } else if (pila[k + 2]->t == Obj::arr)
                    for (uint32_t c = lo; c <= hi && c - lo < pila[k + 2]->a.size(); ++c)
                        if (pila[k + 2]->a[c - lo]->t == Obj::cad) {
                            std::string u;
                            utf16be(pila[k + 2]->a[c - lo]->s, u);
                            F.uni[c] = u;
                        }
            }
            pila.clear();
        }
    }
    if (bytes_cs) F.bytes = bytes_cs;
}
inline std::shared_ptr<Fuente> fuente(const Doc& D, const Obj* f) {
    auto F = std::make_shared<Fuente>();
    f = D.R(f);
    if (!f || f->t != Obj::dict) return F;
    const Obj* sub = D.get(f, "Subtype");
    const bool t0 = sub && sub->t == Obj::nombre && sub->s == "Type0";
    if (t0) F->bytes = 2;
    // codificación simple: WinAnsi por omisión, MacRoman, y /Differences encima
    std::string base = "WinAnsiEncoding";
    const Obj* enc = D.get(f, "Encoding");
    if (enc && enc->t == Obj::nombre) base = enc->s;
    else if (enc && enc->t == Obj::dict)
        if (const Obj* b = D.get(enc, "BaseEncoding"); b && b->t == Obj::nombre) base = b->s;
    const UINT cp = base == "MacRomanEncoding" ? 10000 : 1252;
    for (int c = 0; c < 256; ++c) {
        if (c < 32) continue;
        const char ch = static_cast<char>(c);
        wchar_t w = 0;
        if (MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, &ch, 1, &w, 1) == 1 && w) cp_utf8(F->simple[c], w);
    }
    if (enc && enc->t == Obj::dict)
        if (const Obj* dif = D.get(enc, "Differences"); dif && dif->t == Obj::arr) {
            int c = 0;
            for (const auto& x : dif->a) {
                const Obj* y = D.R(x.get());
                if (!y) continue;
                if (y->t == Obj::num) c = static_cast<int>(y->n);
                else if (y->t == Obj::nombre && c >= 0 && c < 256) {
                    const uint32_t u = glifo(y->s);
                    F->simple[c].clear();
                    if (u) cp_utf8(F->simple[c], u);
                    if (c == 32 && u != ' ') F->espacio32 = false;
                    ++c;
                }
            }
        }
    if (const Obj* tu = D.get(f, "ToUnicode"); tu && tu->flujo) {
        std::string cm;
        if (D.decodificar(tu, cm)) tounicode(cm, *F);
        if (t0) F->bytes = 2;  // Identity-H: siempre 2 (la ToUnicode puede declarar 1 por error)
    }
    // anchos
    if (t0) {
        const Obj* df = D.get(f, "DescendantFonts");
        const Obj* d0 = df && df->t == Obj::arr && !df->a.empty() ? D.R(df->a[0].get()) : nullptr;
        F->ancho_def = num(D.get(d0, "DW"), 1000);
        if (const Obj* w = D.get(d0, "W"); w && w->t == Obj::arr)
            for (size_t k = 0; k < w->a.size();) {
                const Obj* a = D.R(w->a[k].get());
                const Obj* b = k + 1 < w->a.size() ? D.R(w->a[k + 1].get()) : nullptr;
                if (!a || !b) break;
                if (b->t == Obj::arr) {
                    uint32_t c = static_cast<uint32_t>(num(a));
                    for (const auto& x : b->a) F->ancho[c++] = num(D.R(x.get()), F->ancho_def);
                    k += 2;
                } else {
                    const Obj* v = k + 2 < w->a.size() ? D.R(w->a[k + 2].get()) : nullptr;
                    const uint32_t c1 = static_cast<uint32_t>(num(a)), c2 = static_cast<uint32_t>(num(b));
                    for (uint32_t c = c1; c <= c2 && c - c1 < 65536; ++c) F->ancho[c] = num(v, F->ancho_def);
                    k += 3;
                }
            }
    } else {
        const int fc = static_cast<int>(num(D.get(f, "FirstChar")));
        if (const Obj* w = D.get(f, "Widths"); w && w->t == Obj::arr)
            for (size_t k = 0; k < w->a.size(); ++k) F->ancho[static_cast<uint32_t>(fc + static_cast<int>(k))] = num(D.R(w->a[k].get()), 500);
        double s = 0;
        int n = 0;
        for (const auto& [c, a] : F->ancho) if (a > 0) s += a, ++n;
        F->ancho_def = n ? s / n : 500;
    }
    return F;
}

// ---- contenido de las páginas
struct Interprete {
    const Doc& D;
    std::string& o;
    Interprete(const Doc& d, std::string& salida) : D(d), o(salida) {}
    std::unordered_map<const Obj*, std::shared_ptr<Fuente>> cache;
    double tm[6] = {1, 0, 0, 1, 0, 0}, tlm[6] = {1, 0, 0, 1, 0, 0};
    double tfs = 12, tc = 0, tw = 0, th = 1, tl = 0;
    std::shared_ptr<Fuente> F = std::make_shared<Fuente>();
    double fin_x = 0, fin_y = 0;
    bool hay = false;
    void nueva_linea() { if (!o.empty() && o.back() != '\n') o += '\n'; }
    double escala() const { return std::max(1e-6, std::sqrt(tm[2] * tm[2] + tm[3] * tm[3])) * tfs; }
    void mostrar(const std::string& b) {
        // ¿dónde empieza? salto de línea o espacio según la distancia al final de lo anterior
        const double x = tm[4], y = tm[5], h = escala();
        if (hay) {
            if (std::fabs(y - fin_y) > 0.5 * h) nueva_linea();
            else if (x - fin_x > 0.18 * h || x < fin_x - 4 * h) { if (!o.empty() && o.back() != ' ' && o.back() != '\n') o += ' '; }
        }
        const size_t paso = static_cast<size_t>(std::max(1, F->bytes));
        for (size_t k = 0; k + paso <= b.size(); k += paso) {
            const uint32_t c = codigo(b.substr(k, paso));
            auto it = F->uni.find(c);
            if (it != F->uni.end()) o += it->second;
            else if (paso == 1) o += F->simple[c & 0xFF];
            const auto wa = F->ancho.find(c);
            const double w = wa == F->ancho.end() ? F->ancho_def : wa->second;
            const double tx = (w / 1000.0 * tfs + tc + (paso == 1 && c == 32 && F->espacio32 ? tw : 0)) * th;
            tm[4] += tx * tm[0], tm[5] += tx * tm[1];
        }
        fin_x = tm[4], fin_y = tm[5], hay = true;
    }
    void ajustar(double n) {  // número de TJ: desplazamiento en milésimas
        const double tx = -n / 1000.0 * tfs * th;
        tm[4] += tx * tm[0], tm[5] += tx * tm[1];
        if (n < -180 && !o.empty() && o.back() != ' ' && o.back() != '\n') o += ' ', fin_x = tm[4];
    }
    void td(double x, double y) {
        const double e = x * tlm[0] + y * tlm[2] + tlm[4], f = x * tlm[1] + y * tlm[3] + tlm[5];
        tlm[4] = e, tlm[5] = f;
        std::copy(tlm, tlm + 6, tm);
    }
    void ejecutar(const std::string& cs, const Obj* recursos, int prof) {
        if (prof > 4) return;
        const Obj* fuentes = D.get(recursos, "Font");
        const Obj* xobjs = D.get(recursos, "XObject");
        Lexico L{cs, 0};
        std::vector<P> pila;
        while (L.i < cs.size()) {
            P v = L.valor();
            if (v->t != Obj::op) { pila.push_back(v); if (pila.size() > 4096) pila.clear(); continue; }
            const std::string& op = v->s;
            auto n = [&](size_t k) { return k < pila.size() ? num(pila[pila.size() - 1 - k].get()) : 0.0; };  // desde el final
            if (op == "BT") { std::fill(tm, tm + 6, 0.0), tm[0] = tm[3] = 1, std::copy(tm, tm + 6, tlm); }
            else if (op == "ET") {}
            else if (op == "Tf" && pila.size() >= 2) {
                tfs = n(0);
                const Obj* nm = pila[pila.size() - 2].get();
                const Obj* f = nm->t == Obj::nombre ? D.get(fuentes, nm->s) : nullptr;
                auto it = cache.find(f);
                F = it != cache.end() ? it->second : (cache[f] = fuente(D, f));
            } else if (op == "Tc") tc = n(0);
            else if (op == "Tw") tw = n(0);
            else if (op == "Tz") th = n(0) / 100.0;
            else if (op == "TL") tl = n(0);
            else if (op == "Td") td(n(1), n(0));
            else if (op == "TD") tl = -n(0), td(n(1), n(0));
            else if (op == "T*") td(0, -tl);
            else if (op == "Tm" && pila.size() >= 6) {
                for (int k = 0; k < 6; ++k) tm[k] = tlm[k] = n(5 - k);
            } else if (op == "Tj" && !pila.empty() && pila.back()->t == Obj::cad) mostrar(pila.back()->s);
            else if ((op == "'" || op == "\"") && !pila.empty() && pila.back()->t == Obj::cad) {
                if (op == "\"" && pila.size() >= 3) tw = n(2), tc = n(1);
                td(0, -tl), mostrar(pila.back()->s);
            } else if (op == "TJ" && !pila.empty() && pila.back()->t == Obj::arr) {
                for (const auto& x : pila.back()->a) {
                    if (x->t == Obj::cad) mostrar(x->s);
                    else if (x->t == Obj::num) ajustar(x->n);
                }
            } else if (op == "Do" && !pila.empty() && pila.back()->t == Obj::nombre) {
                const Obj* x = D.get(xobjs, pila.back()->s);
                const Obj* st = x ? D.get(x, "Subtype") : nullptr;
                if (st && st->t == Obj::nombre && st->s == "Form") {
                    std::string sub;
                    if (D.decodificar(x, sub)) {
                        const Obj* r2 = D.get(x, "Resources");
                        Interprete I2{D, o};
                        I2.ejecutar(sub, r2 ? r2 : recursos, prof + 1);
                        nueva_linea();
                    }
                }
            } else if (op == "BI") {  // imagen en línea: se salta hasta «EI»
                const size_t id = cs.find("ID", L.i);
                size_t e = id == std::string::npos ? cs.size() : id + 2;
                for (; e + 2 <= cs.size(); ++e)
                    if (cs.compare(e, 2, "EI") == 0 && blanco(cs[e - 1]) && (e + 2 == cs.size() || blanco(cs[e + 2]))) break;
                L.i = std::min(cs.size(), e + 2);
            }
            pila.clear();
        }
    }
};
inline void paginas(const Doc& D, const Obj* nodo, const Obj* recursos, std::vector<std::pair<const Obj*, const Obj*>>& v, std::set<const Obj*>& vistos, int prof = 0) {
    nodo = D.R(nodo);
    if (!nodo || nodo->t != Obj::dict || prof > 64 || !vistos.insert(nodo).second || v.size() > 20000) return;
    if (const Obj* r = D.get(nodo, "Resources")) recursos = r;
    const Obj* kids = D.get(nodo, "Kids");
    if (kids && kids->t == Obj::arr) {
        for (const auto& k : kids->a) paginas(D, k.get(), recursos, v, vistos, prof + 1);
        return;
    }
    v.emplace_back(nodo, recursos);
}
inline bool a_texto(const std::string& b, std::string& t, std::string& err, int* n_paginas = nullptr) {
    Doc D;
    D.datos = b;
    if (!D.cargar(err)) return false;
    const Obj* pags = D.get(D.raiz.get(), "Pages");
    std::vector<std::pair<const Obj*, const Obj*>> v;
    std::set<const Obj*> vistos;
    paginas(D, pags, nullptr, v, vistos);
    if (n_paginas) *n_paginas = static_cast<int>(v.size());
    if (v.empty()) { err = "PDF sin páginas"; return false; }
    std::string o;
    int con_texto = 0;
    for (size_t k = 0; k < v.size(); ++k) {
        const size_t antes = o.size();
        o += "\n[página " + std::to_string(k + 1) + "]\n";
        const size_t cab = o.size();
        const Obj* c = D.get(v[k].first, "Contents");
        std::string cs, parte;
        if (c && c->t == Obj::arr) {
            for (const auto& x : c->a)
                if (D.decodificar(x.get(), parte)) cs += parte + "\n";
        } else if (c && D.decodificar(c, parte)) cs = parte;
        Interprete I{D, o};
        I.ejecutar(cs, v[k].second, 0);
        if (o.size() > cab) ++con_texto;
        else o.resize(antes);  // página sin texto (escaneada): sólo la marca no
        if (o.size() > (16u << 20)) break;
    }
    // tabuladores y controles dentro del texto (texto justificado): un solo espacio
    std::string o2;
    o2.reserve(o.size());
    for (char ch : o) {
        if (ch == '\t' || ch == '\r' || ch == '\f' || ch == '\v') ch = ' ';
        if (ch == ' ' && !o2.empty() && o2.back() == ' ') continue;
        o2 += ch;
    }
    t = ordenar(o2);
    if (!con_texto) { err = "el PDF no tiene texto (¿páginas escaneadas? haría falta OCR)"; return false; }
    return true;
}
}  // namespace pdf

// ============================================================================ entrada
inline bool es_documento(std::string ext) {
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    static const std::set<std::string> E = {".pdf", ".docx", ".docm", ".xlsx", ".xlsm", ".pptx", ".pptm", ".odt", ".ods", ".odp", ".epub"};
    return E.count(ext) > 0;
}
inline bool a_texto_(const std::string& bytes, std::string ext, std::string& t, std::string& err);
// docs/128: un documento roto no tira el programa
inline bool a_texto(const std::string& bytes, std::string ext, std::string& t, std::string& err) {
    try {
        return a_texto_(bytes, std::move(ext), t, err);
    } catch (const std::exception& e) {
        err = std::string("el documento está dañado o es demasiado grande (") + e.what() + ")";
        return false;
    }
}
inline bool a_texto_(const std::string& bytes, std::string ext, std::string& t, std::string& err) {
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    t.clear(), err.clear();
    if (ext == ".pdf") return pdf::a_texto(bytes, t, err);
    return de_zip(bytes, ext, t, err);
}

}  // namespace documentos
