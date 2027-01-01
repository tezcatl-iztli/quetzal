// Nex Gen (Claude) — nucleo/json.hpp
// Lector JSON mínimo y propio (RFC 8259) para config.json, model.safetensors.index.json y la cabecera de cada
// .safetensors (docs/23). Árbol de valores; los números guardan además su texto (los enteros de 64 bits, como los
// desplazamientos de safetensors, no pasan por double). Sin dependencias.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace ng::json {

struct Valor {
    enum class Tipo { nulo, booleano, numero, cadena, lista, objeto } tipo = Tipo::nulo;
    bool b = false;
    double num = 0;
    std::string texto;  // cadena (UTF-8) o el texto del número
    std::vector<Valor> lista;
    std::vector<std::pair<std::string, Valor>> objeto;  // en el orden del archivo

    bool es_objeto() const { return tipo == Tipo::objeto; }
    bool es_lista() const { return tipo == Tipo::lista; }
    bool es_numero() const { return tipo == Tipo::numero; }
    bool es_cadena() const { return tipo == Tipo::cadena; }
    const Valor* operator[](const std::string& clave) const {
        if (tipo != Tipo::objeto) return nullptr;
        for (const auto& [k, v] : objeto)
            if (k == clave) return &v;
        return nullptr;
    }
    int64_t entero(int64_t defecto = 0) const {
        if (tipo == Tipo::booleano) return b ? 1 : 0;
        if (tipo != Tipo::numero) return defecto;
        if (texto.find_first_of(".eE") == std::string::npos) return std::strtoll(texto.c_str(), nullptr, 10);
        return num >= -9.2e18 && num <= 9.2e18 ? static_cast<int64_t>(num) : defecto;  // fuera de rango, la conversión no está definida
    }
    uint64_t natural(uint64_t defecto = 0) const {
        if (tipo != Tipo::numero || (!texto.empty() && texto[0] == '-')) return defecto;
        if (texto.find_first_of(".eE") == std::string::npos) return std::strtoull(texto.c_str(), nullptr, 10);
        return num >= 0 && num <= 1.8e19 ? static_cast<uint64_t>(num) : defecto;
    }
    // texto «plano» de un valor escalar (para los metadatos clave=valor)
    std::string plano() const {
        switch (tipo) {
            case Tipo::nulo: return "null";
            case Tipo::booleano: return b ? "true" : "false";
            case Tipo::numero: return texto;
            case Tipo::cadena: return texto;
            default: return "";
        }
    }
};

namespace detalle_json {
struct Lector {
    const char* p;
    const char* fin;
    std::string error;
    int profundidad = 0;
    void blancos() {
        while (p < fin && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    bool mal(const char* m) {
        if (error.empty()) error = m;
        return false;
    }
    static void utf8(uint32_t c, std::string& s) {
        if (c < 0x80) s += static_cast<char>(c);
        else if (c < 0x800) s += static_cast<char>(0xC0 | (c >> 6)), s += static_cast<char>(0x80 | (c & 0x3F));
        else if (c < 0x10000) s += static_cast<char>(0xE0 | (c >> 12)), s += static_cast<char>(0x80 | ((c >> 6) & 0x3F)), s += static_cast<char>(0x80 | (c & 0x3F));
        else
            s += static_cast<char>(0xF0 | (c >> 18)), s += static_cast<char>(0x80 | ((c >> 12) & 0x3F)), s += static_cast<char>(0x80 | ((c >> 6) & 0x3F)),
                s += static_cast<char>(0x80 | (c & 0x3F));
    }
    bool hex4(uint32_t& c) {
        if (fin - p < 4) return mal("\\u cortado");
        c = 0;
        for (int i = 0; i < 4; ++i, ++p) {
            const char h = *p;
            c <<= 4;
            if (h >= '0' && h <= '9') c |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') c |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') c |= static_cast<uint32_t>(h - 'A' + 10);
            else return mal("\\u con un carácter que no es hexadecimal");
        }
        return true;
    }
    bool cadena(std::string& s) {
        if (p >= fin || *p != '"') return mal("se esperaba una cadena");
        ++p;
        while (p < fin && *p != '"') {
            if (static_cast<unsigned char>(*p) < 0x20) return mal("carácter de control dentro de una cadena");
            if (*p != '\\') { s += *p++; continue; }
            if (++p >= fin) return mal("escape cortado");
            const char e = *p++;
            switch (e) {
                case '"': s += '"'; break;
                case '\\': s += '\\'; break;
                case '/': s += '/'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case 'u': {
                    uint32_t c;
                    if (!hex4(c)) return false;
                    if (c >= 0xD800 && c < 0xDC00) {  // par sustituto
                        uint32_t d = 0;
                        const char* antes = p;
                        if (fin - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            if (!hex4(d)) return false;
                        }
                        if (d >= 0xDC00 && d < 0xE000) c = 0x10000 + ((c - 0xD800) << 10) + (d - 0xDC00);
                        else p = antes, c = 0xFFFD;
                    } else if (c >= 0xDC00 && c < 0xE000) c = 0xFFFD;  // docs/130: medio emoji suelto (un texto cortado): «�», nunca UTF-8 roto
                    utf8(c, s);
                    break;
                }
                default: return mal("escape desconocido");
            }
        }
        if (p >= fin) return mal("cadena sin cerrar");
        ++p;
        return true;
    }
    bool valor(Valor& v) {
        if (++profundidad > 256) return mal("anidamiento de más de 256 niveles");
        blancos();
        if (p >= fin) return mal("fin inesperado");
        bool ok = true;
        if (*p == '{') {
            v.tipo = Valor::Tipo::objeto, ++p, blancos();
            if (p < fin && *p == '}') ++p;
            else
                for (;;) {
                    std::string k;
                    blancos();
                    if (!cadena(k)) return false;
                    blancos();
                    if (p >= fin || *p != ':') return mal("se esperaba ':'");
                    ++p;
                    v.objeto.emplace_back(std::move(k), Valor{});
                    if (!valor(v.objeto.back().second)) return false;
                    blancos();
                    if (p < fin && *p == ',') { ++p; continue; }
                    if (p < fin && *p == '}') { ++p; break; }
                    return mal("se esperaba ',' o '}'");
                }
        } else if (*p == '[') {
            v.tipo = Valor::Tipo::lista, ++p, blancos();
            if (p < fin && *p == ']') ++p;
            else
                for (;;) {
                    v.lista.emplace_back();
                    if (!valor(v.lista.back())) return false;
                    blancos();
                    if (p < fin && *p == ',') { ++p; continue; }
                    if (p < fin && *p == ']') { ++p; break; }
                    return mal("se esperaba ',' o ']'");
                }
        } else if (*p == '"') {
            v.tipo = Valor::Tipo::cadena;
            ok = cadena(v.texto);
        } else if (fin - p >= 4 && std::string(p, 4) == "true") v.tipo = Valor::Tipo::booleano, v.b = true, p += 4;
        else if (fin - p >= 5 && std::string(p, 5) == "false") v.tipo = Valor::Tipo::booleano, v.b = false, p += 5;
        else if (fin - p >= 4 && std::string(p, 4) == "null") v.tipo = Valor::Tipo::nulo, p += 4;
        else if (*p == '-' || (*p >= '0' && *p <= '9')) {
            const char* a = p;
            if (*p == '-') ++p;
            auto cifras = [&] {
                const char* q = p;
                while (p < fin && *p >= '0' && *p <= '9') ++p;
                return p > q;
            };
            if (p < fin && *p == '0') ++p;  // docs/130: la gramática de RFC 8259 («01», «1.» y «1e» no son números)
            else if (!cifras()) return mal("número sin cifras");
            if (p < fin && *p >= '0' && *p <= '9') return mal("número con ceros delante");
            if (p < fin && *p == '.' && (++p, !cifras())) return mal("número sin decimales tras el punto");
            if (p < fin && (*p == 'e' || *p == 'E')) {
                if (++p < fin && (*p == '+' || *p == '-')) ++p;
                if (!cifras()) return mal("número sin exponente");
            }
            v.tipo = Valor::Tipo::numero, v.texto.assign(a, p);
            char* e = nullptr;
            v.num = std::strtod(v.texto.c_str(), &e);
            if (!e || *e) return mal("número mal formado");
        } else return mal("valor desconocido");
        --profundidad;
        return ok;
    }
};
}  // namespace detalle_json

// Lee un documento JSON entero (n bytes). false y el motivo (con la posición) si no es JSON válido.
inline bool leer(const char* datos, size_t n, Valor& v, std::string* error = nullptr) {
    detalle_json::Lector L{datos, datos + n, {}};
    v = Valor{};
    bool ok = L.valor(v);
    if (ok) {
        L.blancos();
        if (L.p != L.fin) ok = L.mal("sobra texto tras el valor");
    }
    if (!ok && error) *error = L.error + " (byte " + std::to_string(L.p - datos) + ")";
    return ok;
}
inline bool leer(const std::string& s, Valor& v, std::string* error = nullptr) { return leer(s.data(), s.size(), v, error); }

}  // namespace ng::json
