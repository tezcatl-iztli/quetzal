// Nex Gen (Claude) — nucleo/bpe.hpp
// Tokenizador BPE a nivel de byte que lee un tokenizer.json (el vocabulario de la serie Qwen3.5/Qwen4: 248 320 ids).
//   · vocab (cadena → id), merges («a b», el orden es la prioridad), tokens añadidos (<|im_start|>…: se reconocen
//     literalmente en el texto).
//   · Pretokenizador: la expresión regular de Qwen escrita a mano sobre puntos de código:
//       (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*' |
//       \s*[\r\n]+ | \s+(?!\S) | \s+
//     Las categorías Unicode (L letra, M marca, N número, espacio) se aproximan por rangos: exactas en ASCII y
//     Latin-1 (español), por bloques en el resto. Un texto con escrituras raras puede partirse algo distinto que con
//     la biblioteca de referencia (sigue siendo una codificación válida, sólo no la canónica).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ng {

class TokenizadorBPE {
public:
    bool cargar(const std::string& ruta, std::string* error = nullptr) {
        std::ifstream f(ruta, std::ios::binary);
        if (!f) return fallo(error, "no se pudo abrir " + ruta);
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string j = ss.str();
        preparar_bytes();
        // vocab
        size_t p = j.find("\"vocab\"");
        if (p == std::string::npos) return fallo(error, "sin vocab");
        p = j.find('{', p) + 1;
        for (;;) {
            p = saltar(j, p);
            if (j[p] == '}') break;
            if (j[p] == ',') { ++p; continue; }
            std::string k;
            p = cadena(j, p, k);
            p = saltar(j, p);
            if (j[p] != ':') return fallo(error, "vocab mal formado");
            p = saltar(j, p + 1);
            const long id = std::strtol(j.c_str() + p, nullptr, 10);
            while (p < j.size() && (std::isdigit(static_cast<unsigned char>(j[p])) || j[p] == '-')) ++p;
            vocab_[k] = static_cast<int>(id);
        }
        // merges
        p = j.find("\"merges\"");
        if (p == std::string::npos) return fallo(error, "sin merges");
        p = j.find('[', p) + 1;
        int rango = 0;
        for (;;) {
            p = saltar(j, p);
            if (j[p] == ']') break;
            if (j[p] == ',') { ++p; continue; }
            std::string a, b;
            if (j[p] == '"') {  // «a b»
                std::string m;
                p = cadena(j, p, m);
                const size_t e = m.find(' ');
                a = m.substr(0, e), b = m.substr(e + 1);
            } else if (j[p] == '[') {  // ["a", "b"]
                p = saltar(j, p + 1);
                p = cadena(j, p, a);
                p = saltar(j, p);
                p = saltar(j, p + 1);  // la coma
                p = cadena(j, p, b);
                p = saltar(j, p);
                ++p;  // ]
            } else
                return fallo(error, "merges mal formados");
            fusion_[a + '\x01' + b] = rango++;
        }
        // tokens añadidos
        p = j.find("\"added_tokens\"");
        if (p != std::string::npos) {
            // fin de la lista por profundidad de corchetes, fuera de cadenas (un contenido como «[CLS]» no la corta;
            // nota de Gemini, bpe.hpp:79)
            size_t fin = j.size();
            {
                int prof = 0;
                bool en_cadena = false;
                for (size_t k = j.find('[', p); k < j.size(); ++k) {
                    const char ch = j[k];
                    if (en_cadena) {
                        if (ch == '\\') ++k;
                        else if (ch == '"') en_cadena = false;
                    } else if (ch == '"') en_cadena = true;
                    else if (ch == '[') ++prof;
                    else if (ch == ']' && --prof == 0) { fin = k; break; }
                }
            }
            for (size_t q = j.find("\"id\"", p); q != std::string::npos && q < fin; q = j.find("\"id\"", q + 1)) {
                const int id = static_cast<int>(std::strtol(j.c_str() + saltar(j, j.find(':', q) + 1), nullptr, 10));
                const size_t c = j.find("\"content\"", q);
                std::string s;
                cadena(j, saltar(j, j.find(':', c) + 1), s);
                especiales_.push_back({s, id});
                vocab_[s] = id;
            }
            std::sort(especiales_.begin(), especiales_.end(), [](auto& x, auto& y) { return x.first.size() > y.first.size(); });
            for (auto& e : especiales_)
                if (!e.first.empty()) primer_byte_[static_cast<unsigned char>(e.first[0])] = true;
        }
        inverso_.assign(0, {});
        for (auto& [k, v] : vocab_) {
            if (v >= static_cast<int>(inverso_.size())) inverso_.resize(v + 1);
            inverso_[v] = k;
        }
        return true;
    }
    size_t tam_vocab() const { return inverso_.size(); }
    size_t merges() const { return fusion_.size(); }

    std::vector<int> codificar(const std::string& texto) const {
        std::vector<int> ids;
        size_t i = 0, ini = 0;
        while (i <= texto.size()) {
            const std::pair<std::string, int>* esp = nullptr;
            if (i < texto.size() && primer_byte_[static_cast<unsigned char>(texto[i])])  // cualquier especial, no sólo «<…» (bpe.hpp:105)
                for (auto& e : especiales_)
                    if (texto.compare(i, e.first.size(), e.first) == 0) { esp = &e; break; }
            if (esp || i == texto.size()) {
                codificar_trozo(texto.substr(ini, i - ini), ids);
                if (!esp) break;
                ids.push_back(esp->second);
                i += esp->first.size(), ini = i;
            } else
                ++i;
        }
        return ids;
    }
    std::string descodificar(const std::vector<int>& ids) const {
        std::string s;
        for (int id : ids) s += descodificar(id);
        return s;
    }
    std::string descodificar(int id) const {
        if (id < 0 || id >= static_cast<int>(inverso_.size())) return "";
        const std::string& t = inverso_[id];
        for (auto& e : especiales_)
            if (e.second == id) return t;
        std::string s;
        for (size_t i = 0; i < t.size();) {
            const uint32_t cp = leer_cp(t, i);
            auto it = de_unicode_.find(cp);
            if (it != de_unicode_.end()) s += static_cast<char>(it->second);
        }
        return s;
    }

private:
    std::unordered_map<std::string, int> vocab_;
    std::unordered_map<std::string, int> fusion_;
    std::vector<std::pair<std::string, int>> especiales_;
    bool primer_byte_[256] = {};  // bytes con que empieza algún token añadido
    std::vector<std::string> inverso_;
    std::string a_unicode_[256];
    std::unordered_map<uint32_t, int> de_unicode_;

    static bool fallo(std::string* e, const std::string& m) {
        if (e) *e = m;
        return false;
    }
    static size_t saltar(const std::string& j, size_t p) {
        while (p < j.size() && std::isspace(static_cast<unsigned char>(j[p]))) ++p;
        return p;
    }
    static void poner_utf8(std::string& s, uint32_t cp) {
        if (cp < 0x80) s += static_cast<char>(cp);
        else if (cp < 0x800) s += static_cast<char>(0xC0 | (cp >> 6)), s += static_cast<char>(0x80 | (cp & 63));
        else if (cp < 0x10000)
            s += static_cast<char>(0xE0 | (cp >> 12)), s += static_cast<char>(0x80 | ((cp >> 6) & 63)), s += static_cast<char>(0x80 | (cp & 63));
        else
            s += static_cast<char>(0xF0 | (cp >> 18)), s += static_cast<char>(0x80 | ((cp >> 12) & 63)), s += static_cast<char>(0x80 | ((cp >> 6) & 63)),
                s += static_cast<char>(0x80 | (cp & 63));
    }
    static uint32_t leer_cp(const std::string& s, size_t& i) {
        const unsigned char c = s[i];
        uint32_t cp;
        int n;
        if (c < 0x80) cp = c, n = 1;
        else if ((c >> 5) == 6) cp = c & 31, n = 2;
        else if ((c >> 4) == 14) cp = c & 15, n = 3;
        else cp = c & 7, n = 4;
        for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 63);
        i += n;
        return cp;
    }
    // cadena JSON en p (comillas incluidas) → s en UTF-8; devuelve la posición tras la comilla final
    static size_t cadena(const std::string& j, size_t p, std::string& s) {
        ++p;  // "
        while (p < j.size() && j[p] != '"') {
            if (j[p] != '\\') { s += j[p++]; continue; }
            const char e = j[p + 1];
            p += 2;
            switch (e) {
                case 'n': s += '\n'; break;
                case 't': s += '\t'; break;
                case 'r': s += '\r'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'u': {
                    uint32_t cp = static_cast<uint32_t>(std::strtoul(j.substr(p, 4).c_str(), nullptr, 16));
                    p += 4;
                    if (cp >= 0xD800 && cp < 0xDC00 && j[p] == '\\' && j[p + 1] == 'u') {
                        const uint32_t lo = static_cast<uint32_t>(std::strtoul(j.substr(p + 2, 4).c_str(), nullptr, 16));
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        p += 6;
                    }
                    poner_utf8(s, cp);
                    break;
                }
                default: s += e;
            }
        }
        return p + 1;
    }
    // el mapa byte → carácter de GPT-2
    void preparar_bytes() {
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool directo = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const uint32_t cp = directo ? b : 256 + n++;
            a_unicode_[b].clear();
            poner_utf8(a_unicode_[b], cp);
            de_unicode_[cp] = b;
        }
    }
    // ---- categorías (aproximadas fuera de Latin-1)
    static bool es_espacio(uint32_t c) {
        return c == ' ' || (c >= 9 && c <= 13) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 ||
               c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
    }
    static bool es_marca(uint32_t c) {
        return (c >= 0x300 && c <= 0x36F) || (c >= 0x483 && c <= 0x489) || (c >= 0x591 && c <= 0x5BD) || (c >= 0x610 && c <= 0x61A) ||
               (c >= 0x64B && c <= 0x65F) || (c >= 0x900 && c <= 0x903) || (c >= 0x93A && c <= 0x94F) || (c >= 0x1AB0 && c <= 0x1AFF) ||
               (c >= 0x1DC0 && c <= 0x1DFF) || (c >= 0x20D0 && c <= 0x20FF) || (c >= 0xFE00 && c <= 0xFE0F) || (c >= 0xFE20 && c <= 0xFE2F);
    }
    static bool es_numero(uint32_t c) {
        return (c >= '0' && c <= '9') || c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE) || (c >= 0x660 && c <= 0x669) ||
               (c >= 0x6F0 && c <= 0x6F9) || (c >= 0x966 && c <= 0x96F) || (c >= 0x2070 && c <= 0x2079) || (c >= 0x2080 && c <= 0x2089) ||
               (c >= 0x2150 && c <= 0x2189) || (c >= 0x2460 && c <= 0x249B) || (c >= 0xFF10 && c <= 0xFF19);
    }
    static bool es_letra(uint32_t c) {
        if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        if (c < 0x100) return c == 0xAA || c == 0xB5 || c == 0xBA || (c >= 0xC0 && c != 0xD7 && c != 0xF7);
        if (es_marca(c) || es_numero(c) || es_espacio(c)) return false;
        if (c >= 0x2000 && c <= 0x2BFF) return false;  // puntuación general, símbolos, flechas, formas
        if (c >= 0x3000 && c <= 0x303F) return false;  // puntuación CJK
        if (c >= 0xFF00 && c <= 0xFF20) return false;  // puntuación de ancho completo
        if (c >= 0x1F000) return false;               // emojis y símbolos
        if (c >= 0xE000 && c <= 0xF8FF) return false;  // uso privado
        if (c == 0x37E || c == 0x387 || (c >= 0x55A && c <= 0x55F) || c == 0x589 || c == 0x5BE || c == 0x5C0 || c == 0x5C3 ||
            c == 0x60C || c == 0x61B || c == 0x61F || c == 0x6D4 || c == 0x964 || c == 0x965)
            return false;
        return true;
    }
    static bool letra_o_marca(uint32_t c) { return es_letra(c) || es_marca(c); }

    // la expresión regular, a mano: trozos (índices de bytes) del texto
    void pretokenizar(const std::string& s, std::vector<std::string>& out) const {
        std::vector<uint32_t> cp;
        std::vector<size_t> pos;
        for (size_t i = 0; i < s.size();) pos.push_back(i), cp.push_back(leer_cp(s, i));
        pos.push_back(s.size());
        const size_t n = cp.size();
        auto low = [&](size_t k) { return k < n ? (cp[k] < 128 ? static_cast<uint32_t>(std::tolower(static_cast<int>(cp[k]))) : cp[k]) : 0u; };
        size_t i = 0;
        while (i < n) {
            size_t e = 0;
            const uint32_t c = cp[i];
            // 1. contracciones
            if (c == '\'') {
                const uint32_t a = low(i + 1), b = low(i + 2);
                if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2;
                else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3;
            }
            // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (!e) {
                size_t k = i;
                if (!letra_o_marca(c) && c != '\r' && c != '\n' && !es_letra(c) && !es_numero(c) && i + 1 < n && letra_o_marca(cp[i + 1])) k = i + 1;
                if (letra_o_marca(cp[k])) {
                    while (k < n && letra_o_marca(cp[k])) ++k;
                    e = k;
                }
            }
            // 3. \p{N}
            if (!e && es_numero(c)) e = i + 1;
            // 4. ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
            if (!e) {
                size_t k = i;
                auto otro = [&](uint32_t x) { return !es_espacio(x) && !letra_o_marca(x) && !es_numero(x); };
                if (c == ' ' && i + 1 < n && otro(cp[i + 1])) k = i + 1;
                if (otro(cp[k])) {
                    while (k < n && otro(cp[k])) ++k;
                    while (k < n && (cp[k] == '\r' || cp[k] == '\n')) ++k;
                    e = k;
                }
            }
            if (!e && es_espacio(c)) {
                size_t fin = i;
                while (fin < n && es_espacio(cp[fin])) ++fin;
                // 5. \s*[\r\n]+  → hasta el último salto de línea del tramo de espacios
                size_t ult = 0;
                for (size_t k = i; k < fin; ++k)
                    if (cp[k] == '\r' || cp[k] == '\n') ult = k + 1;
                if (ult) e = ult;
                // 6. \s+(?!\S)   7. \s+
                else if (fin == n || fin - i == 1) e = fin;
                else e = fin - 1;
            }
            if (!e) e = i + 1;
            out.push_back(s.substr(pos[i], pos[e] - pos[i]));
            i = e;
        }
    }
    void codificar_trozo(const std::string& texto, std::vector<int>& ids) const {
        if (texto.empty()) return;
        std::vector<std::string> trozos;
        pretokenizar(texto, trozos);
        for (const std::string& t : trozos) {
            std::vector<std::string> sim;
            for (unsigned char b : t) sim.push_back(a_unicode_[b]);
            // fusionar siempre el par de menor rango
            for (;;) {
                int mejor = -1, r = 1 << 30;
                for (size_t k = 0; k + 1 < sim.size(); ++k) {
                    auto it = fusion_.find(sim[k] + '\x01' + sim[k + 1]);
                    if (it != fusion_.end() && it->second < r) r = it->second, mejor = static_cast<int>(k);
                }
                if (mejor < 0) break;
                sim[mejor] += sim[mejor + 1];
                sim.erase(sim.begin() + mejor + 1);
            }
            for (const std::string& x : sim) {
                auto it = vocab_.find(x);
                if (it != vocab_.end()) ids.push_back(it->second);
                else  // no debería pasar con un BPE a nivel de byte completo: byte a byte
                    for (unsigned char b : x) {
                        auto jt = vocab_.find(a_unicode_[b]);
                        if (jt != vocab_.end()) ids.push_back(jt->second);
                    }
            }
        }
    }
};

}  // namespace ng
