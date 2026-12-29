// Nex Gen (Claude) — piezas/bucles.hpp  (docs/106, A4: cortar una respuesta que entró en un bucle)
// La cola de lo generado es un mismo trozo de p tokens (1 ≤ p ≤ 16) repetido al menos 8 veces seguidas y 32 tokens
// o más en total. Si el trozo es sólo de cifras y separadores («000 », « 000», «0»), hace falta mucho más (256 tokens):
// un número escrito con separadores de miles es legítimo (docs/106 §10: «1 000 000 000 000 000 000 000 000 057»
// cortado por el motor 106 en la tanda 1). No cambia ningún token: sólo dice dónde parar.
#pragma once
#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace ng::piezas::bucles {

// ¿sólo cifras y separadores? (espacio, tabulador, salto, . , ' _ \ y los espacios finos y duros de UTF-8)
inline bool solo_cifras(const std::string& s) {
    bool alguna = false;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= '0' && c <= '9') { alguna = true, ++i; continue; }
        if (c == ' ' || c == '\t' || c == '\n' || c == '.' || c == ',' || c == '\'' || c == '_' || c == '\\') { ++i; continue; }
        if (s.compare(i, 2, "\xC2\xA0") == 0) { i += 2; continue; }                                       // espacio duro
        if (s.compare(i, 3, "\xE2\x80\x89") == 0 || s.compare(i, 3, "\xE2\x80\xAF") == 0) { i += 3; continue; }  // finos
        return false;
    }
    return alguna;
}

inline bool cola_repetida(const std::vector<int>& g, size_t p, size_t L) {
    if (g.size() < L) return false;
    for (size_t i = g.size() - L + p; i < g.size(); ++i)
        if (g[i] != g[i - p]) return false;
    return true;
}

// el largo del trozo repetido (0 si no hay bucle). texto(desde, hasta) descodifica gen[desde, hasta).
template <class Texto>
inline int bucle(const std::vector<int>& gen, Texto&& texto, size_t min_veces = 8, size_t min_tokens = 32, size_t min_cifras = 256) {
    const size_t g = gen.size();
    for (size_t p = 1; p <= 16; ++p) {
        const size_t L = p * std::max(min_veces, (min_tokens + p - 1) / p);
        if (!cola_repetida(gen, p, L)) continue;
        if (solo_cifras(texto(g - p, g))) {
            const size_t Ln = p * std::max(min_veces, (min_cifras + p - 1) / p);
            if (!cola_repetida(gen, p, Ln)) continue;
        }
        return static_cast<int>(p);
    }
    return 0;
}

}  // namespace ng::piezas::bucles
