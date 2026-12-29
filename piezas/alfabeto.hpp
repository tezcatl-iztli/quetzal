#pragma once
// docs/106 §15 (bloque B): saltos de alfabeto. Una respuesta en español que de pronto sigue en otra escritura (los
// «这次这一次…» que pegó el usuario) se evita sin tocar nada más: las escrituras que no salen en el contexto (mensajes del
// usuario, del sistema y de las herramientas) no se pueden escribir en la respuesta.
//
// Siempre se permiten: latín (con sus extensiones y diacríticos), griego (fórmulas), puntuación, símbolos, flechas,
// operadores, letras matemáticas, emojis. Las demás escrituras sólo si alguno de sus caracteres está en el contexto:
// CJK (chino, japonés, ancho completo) como un solo grupo, hangul como otro, y el resto por bloques de 128 puntos.
//
// Trabaja sobre BYTES: un token de un BPE por bytes puede traer medio carácter. Por eso se mira lo pendiente (los bytes
// del final que aún no forman un carácter) más los bytes del candidato; un carácter a medias vale si alguna forma de
// terminarlo da un carácter permitido (se decide al llegar el resto).
#include <algorithm>
#include <cstdint>
#include <set>
#include <string>

namespace ng::piezas::alfabeto {

constexpr uint32_t SIEMPRE = 0, CJK = 1, HANGUL = 2, NO_VALE = 3;

// el grupo de un punto de código (SIEMPRE = permitido sin mirar el contexto)
inline uint32_t grupo(uint32_t cp) {
    if (cp < 0x0400) return SIEMPRE;  // ASCII, latín 1, latín extendido A/B, AFI, modificadores, diacríticos, griego
    if (cp >= 0x1D00 && cp <= 0x1DFF) return SIEMPRE;  // extensiones fonéticas y diacríticos
    if (cp >= 0x1AB0 && cp <= 0x1AFF) return SIEMPRE;
    if (cp >= 0x1E00 && cp <= 0x1FFF) return SIEMPRE;  // latín adicional y griego extendido
    if (cp >= 0x2000 && cp <= 0x2BFF) return SIEMPRE;  // puntuación, índices, monedas, letras y números, flechas, operadores, cajas, formas, símbolos
    if (cp >= 0x2C60 && cp <= 0x2C7F) return SIEMPRE;  // latín extendido C
    if (cp >= 0x2E00 && cp <= 0x2E7F) return SIEMPRE;  // puntuación suplementaria
    if (cp >= 0xA720 && cp <= 0xA7FF) return SIEMPRE;  // latín extendido D
    if (cp >= 0xAB30 && cp <= 0xAB6F) return SIEMPRE;  // latín extendido E
    if (cp >= 0xFB00 && cp <= 0xFB06) return SIEMPRE;  // ligaduras latinas
    if (cp >= 0xFE00 && cp <= 0xFE0F) return SIEMPRE;  // selectores de variante (emojis)
    if (cp >= 0xFE20 && cp <= 0xFE2F) return SIEMPRE;
    if (cp >= 0x1D400 && cp <= 0x1D7FF) return SIEMPRE;  // letras y cifras matemáticas
    if (cp >= 0x1F000 && cp <= 0x1FAFF) return SIEMPRE;  // emojis y símbolos
    if (cp >= 0xE0000 && cp <= 0xE007F) return SIEMPRE;  // etiquetas (banderas)
    if ((cp >= 0x2E80 && cp <= 0x2FFF) || (cp >= 0x3000 && cp <= 0x312F) || (cp >= 0x3190 && cp <= 0x31FF) || (cp >= 0x3200 && cp <= 0x4DBF) ||
        (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0xFE30 && cp <= 0xFE4F) || (cp >= 0xFF00 && cp <= 0xFFEF) ||
        (cp >= 0x20000 && cp <= 0x3FFFF))
        return CJK;
    if ((cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F) || (cp >= 0xA960 && cp <= 0xA97F) || (cp >= 0xAC00 && cp <= 0xD7FF)) return HANGUL;
    if ((cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF || (cp >= 0xE000 && cp <= 0xF8FF) || cp == 0xFFFD) return NO_VALE;  // sustitutos, privados, roto
    return 0x1000 + (cp >> 7);  // cualquier otra escritura, por bloques de 128
}

// lee un carácter en s[i..]; devuelve los bytes que ocupa (0 si está a medias al final, -1 si los bytes no son UTF-8)
inline int leer(const std::string& s, size_t i, uint32_t& cp) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = b(i);
    int n;
    if (c < 0x80) return cp = c, 1;
    if (c >= 0xC2 && c <= 0xDF) n = 2, cp = c & 0x1F;
    else if (c >= 0xE0 && c <= 0xEF) n = 3, cp = c & 0x0F;
    else if (c >= 0xF0 && c <= 0xF4) n = 4, cp = c & 0x07;
    else return -1;
    for (int k = 1; k < n; ++k) {
        if (i + static_cast<size_t>(k) >= s.size()) return 0;
        const unsigned char d = b(i + static_cast<size_t>(k));
        if ((d & 0xC0) != 0x80) return -1;
        cp = cp << 6 | (d & 0x3F);
    }
    return n;
}

// bytes del final de s que forman un carácter a medias (0, 1, 2 o 3)
inline size_t a_medias(const std::string& s) {
    for (size_t atras = 1; atras <= 3 && atras <= s.size(); ++atras) {
        const unsigned char c = static_cast<unsigned char>(s[s.size() - atras]);
        if ((c & 0xC0) == 0x80) continue;  // continuación: seguir hacia atrás
        if (c < 0x80) return 0;
        uint32_t cp;
        return leer(s, s.size() - atras, cp) == 0 ? atras : 0;
    }
    return 0;
}

struct Permitidos {
    std::set<uint32_t> grupos;  // los grupos que salen en el contexto
    void anadir(const std::string& texto) {
        for (size_t i = 0; i < texto.size();) {
            uint32_t cp;
            const int n = leer(texto, i, cp);
            if (n <= 0) { ++i; continue; }
            if (const uint32_t g = grupo(cp); g != SIEMPRE && g != NO_VALE) grupos.insert(g);
            i += static_cast<size_t>(n);
        }
    }
    bool vale(uint32_t cp) const {
        const uint32_t g = grupo(cp);
        return g == SIEMPRE || (g != NO_VALE && grupos.count(g) > 0);
    }
    // ¿algún carácter entre lo y hi vale? (para uno a medias; los saltos van de bloque en bloque)
    bool vale_alguno(uint32_t lo, uint32_t hi) const {
        for (uint64_t cp = lo; cp <= hi; cp += 0x80) {
            const uint32_t a = static_cast<uint32_t>(cp);
            if (vale(a) || vale(std::min<uint32_t>(hi, a | 0x7F))) return true;
        }
        // un bloque de 128 puede mezclar (p. ej. 0x2E80 en medio de lo permitido): mirar punto a punto si es corto
        if (hi - lo < 0x1000)
            for (uint32_t cp = lo; cp <= hi; ++cp)
                if (vale(cp)) return true;
        return false;
    }
};

// ¿valen los bytes «pendiente + pieza»? pendiente = los bytes a medias que ya se escribieron (a_medias), pieza = los del
// candidato. Los caracteres completos deben valer; si al final queda uno a medias, alguna forma de terminarlo debe valer.
inline bool vale_cola(const std::string& bytes, const Permitidos& P) {
    for (size_t i = 0; i < bytes.size();) {
        uint32_t cp = 0;
        const int n = leer(bytes, i, cp);
        if (n < 0) return false;  // bytes que no pueden ser UTF-8
        if (n == 0) {             // a medias: el rango de lo que puede salir
            const size_t tiene = bytes.size() - i;
            const unsigned char c = static_cast<unsigned char>(bytes[i]);
            const int total = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
            const int faltan = total - static_cast<int>(tiene);
            const uint32_t lo = cp << (6 * faltan), hi = lo | ((1u << (6 * faltan)) - 1);
            return P.vale_alguno(lo, std::min<uint32_t>(hi, 0x10FFFF));
        }
        if (!P.vale(cp)) return false;
        i += static_cast<size_t>(n);
    }
    return true;
}

}  // namespace ng::piezas::alfabeto
