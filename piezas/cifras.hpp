// Nex Gen (Claude) — piezas/cifras.hpp  (docs/106, A6: certificado de cifras)
// Las cifras de una respuesta que NO salen de ninguna fuente (el mensaje del usuario o lo que devolvieron las
// herramientas). No dice si una cifra es falsa: dice que nadie la dio; el lector sabe qué comprobar.
//
//  · Una cifra: dígitos con separadores internos «.» o «,» seguidos de dígito, con signo «-» si va suelto delante.
//    No cuentan: las de un solo dígito, las pegadas a letras («utf8», «x86», «F300»), los marcadores de lista al
//    principio de una línea («3. », «2) ») y lo que va en código (``` … ``` o `…`).
//  · Respaldo: el mismo texto de dígitos (con el signo) que una cifra de las fuentes, o el mismo valor redondeado a
//    los decimales con que se escribió («3,1416» sale de 3.14159265). «1.234» es ambiguo (miles o decimales): vale
//    cualquiera de las dos lecturas.
#pragma once
#include <cmath>
#include <set>
#include <string>
#include <vector>

namespace ng::piezas::cifras {

struct Lectura {
    std::string entera, fraccion;  // sin separadores ni signo
};
struct Cifra {
    std::string texto;   // como se escribió
    std::string digitos; // sólo dígitos, con «-» delante si es negativa
    bool negativa = false;
    std::vector<Lectura> lecturas;
};

inline bool es_digito(char c) { return c >= '0' && c <= '9'; }
inline bool es_letra(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c >= 0x80; }

// el largo del separador de miles que empieza en k (0 si no hay): espacio, espacio duro, espacio fino o «\,» de TeX
inline size_t sep_miles(const std::string& s, size_t k) {
    if (k >= s.size()) return 0;
    if (s[k] == ' ') return 1;
    if (s.compare(k, 2, "\xC2\xA0") == 0 || s.compare(k, 2, "\\,") == 0) return 2;
    if (s.compare(k, 3, "\xE2\x80\x89") == 0 || s.compare(k, 3, "\xE2\x80\xAF") == 0) return 3;
    return 0;
}
// ¿s[a, b) son sólo dígitos?
inline bool c_sin_sep(const std::string& s, size_t a, size_t b) {
    for (size_t k = a; k < b; ++k) if (!es_digito(s[k])) return false;
    return true;
}

// las lecturas posibles de un número escrito con separadores (ver arriba)
inline std::vector<Lectura> lecturas(const std::string& t) {
    std::vector<size_t> seps;
    bool punto = false, coma = false;
    for (size_t i = 0; i < t.size(); ++i)
        if (t[i] == '.' || t[i] == ',') seps.push_back(i), punto |= t[i] == '.', coma |= t[i] == ',';
    auto solo = [](const std::string& s) {
        std::string r;
        for (char c : s) if (es_digito(c)) r += c;
        return r;
    };
    if (seps.empty()) return {{solo(t), ""}};
    if (punto && coma) {  // el último separador es el decimal
        const size_t d = seps.back();
        return {{solo(t.substr(0, d)), solo(t.substr(d + 1))}};
    }
    if (seps.size() > 1) return {{solo(t), ""}};  // un solo tipo, varias veces: miles
    const size_t d = seps[0];
    const std::string fr = solo(t.substr(d + 1));
    if (fr.size() == 3) return {{solo(t), ""}, {solo(t.substr(0, d)), fr}};  // ambiguo
    return {{solo(t.substr(0, d)), fr}};
}

// las cifras de un texto (sin las de los bloques de código ni los marcadores de lista)
inline std::vector<Cifra> extraer(const std::string& s) {
    std::vector<Cifra> v;
    bool en_bloque = false, en_linea = false;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 3, "```") == 0) { en_bloque = !en_bloque, i += 3; continue; }
        if (!en_bloque && s[i] == '`') { en_linea = !en_linea, ++i; continue; }
        if (s[i] == '\n') en_linea = false;
        if (en_bloque || en_linea || !es_digito(s[i])) { ++i; continue; }
        const size_t ini = i;
        if (ini > 0 && (es_letra(static_cast<unsigned char>(s[ini - 1])) || es_digito(s[ini - 1]))) {  // pegada a letras
            while (i < s.size() && (es_digito(s[i]) || es_letra(static_cast<unsigned char>(s[i])))) ++i;
            continue;
        }
        size_t j = i;
        while (j < s.size() && (es_digito(s[j]) || ((s[j] == '.' || s[j] == ',') && j + 1 < s.size() && es_digito(s[j + 1])))) ++j;
        // grupos de miles separados por espacio, espacio duro o fino, o «\,» de TeX: «11 692 175», «1 229», «11\,692\,175»
        // (el primer grupo de 1 a 3 cifras sin separadores, cada grupo siguiente de 3 exactas)
        if (j - ini <= 3 && c_sin_sep(s, ini, j))
            for (;;) {
                const size_t sl = sep_miles(s, j);
                const size_t k = j + sl;
                if (!sl || k + 3 > s.size() || !es_digito(s[k]) || !es_digito(s[k + 1]) || !es_digito(s[k + 2])) break;
                if (k + 3 < s.size() && (es_digito(s[k + 3]) || (es_letra(static_cast<unsigned char>(s[k + 3])) && static_cast<unsigned char>(s[k + 3]) < 0x80))) break;
                j = k + 3;
            }
        const bool pegada_detras = j < s.size() && es_letra(static_cast<unsigned char>(s[j])) && static_cast<unsigned char>(s[j]) < 0x80;
        i = j;
        if (pegada_detras) {
            while (i < s.size() && (es_digito(s[i]) || es_letra(static_cast<unsigned char>(s[i])))) ++i;
            continue;
        }
        Cifra c;
        c.texto = s.substr(ini, j - ini);
        size_t ld = ini;  // ¿marcador de lista? sólo espacios desde el principio de la línea y luego «. » o «) »
        while (ld > 0 && (s[ld - 1] == ' ' || s[ld - 1] == '\t')) --ld;
        const bool al_principio = ld == 0 || s[ld - 1] == '\n';
        const bool sin_separador = c.texto.find_first_of(".,") == std::string::npos;
        if (al_principio && sin_separador && j < s.size() && (s[j] == '.' || s[j] == ')') && (j + 1 >= s.size() || s[j + 1] == ' ')) continue;
        c.negativa = ini > 0 && s[ini - 1] == '-' && (ini < 2 || s[ini - 2] == ' ' || s[ini - 2] == '(' || s[ini - 2] == '\n' || s[ini - 2] == '=');
        for (char ch : c.texto) if (es_digito(ch)) c.digitos += ch;
        if (c.digitos.size() < 2) continue;  // las de un dígito no cuentan
        if (c.negativa) c.digitos = "-" + c.digitos;
        std::string sin_grupos;  // los separadores de miles de arriba no son decimales
        for (size_t k = 0; k < c.texto.size();) {
            const size_t sl = sep_miles(c.texto, k);
            if (sl) { k += sl; continue; }
            sin_grupos += c.texto[k++];
        }
        c.lecturas = lecturas(sin_grupos);
        v.push_back(std::move(c));
    }
    return v;
}

inline long double valor(const Lectura& l, bool neg) {
    long double x = 0;
    for (char c : l.entera) x = x * 10 + (c - '0');
    long double f = 0, p = 1;
    for (char c : l.fraccion) p /= 10, f += (c - '0') * p;
    return neg ? -(x + f) : x + f;
}

// ¿la cifra a sale de la cifra s? mismo texto de dígitos, o s redondeada a los decimales de a
inline bool respalda(const Cifra& s, const Cifra& a) {
    if (s.digitos == a.digitos) return true;
    for (const auto& la : a.lecturas)
        for (const auto& ls : s.lecturas) {
            if (la.entera.size() + la.fraccion.size() > 18 || ls.entera.size() + ls.fraccion.size() > 18) continue;  // sin precisión: sólo el texto
            if (ls.fraccion.size() < la.fraccion.size()) continue;  // a no puede tener más decimales que su fuente
            const long double va = valor(la, a.negativa), vs = valor(ls, s.negativa);
            const long double tol = 0.5L * std::pow(10.0L, -static_cast<long double>(la.fraccion.size())) * (1 + 1e-12L);
            if (std::fabs(vs - va) <= tol && (la.fraccion.size() > 0 || ls.fraccion.size() > 0)) return true;
        }
    return false;
}

// las cifras de la respuesta que no salen de ninguna fuente (sin repetir, en el orden en que aparecen)
inline std::vector<std::string> sin_respaldo(const std::string& respuesta, const std::vector<std::string>& fuentes) {
    std::vector<Cifra> fs;
    for (const auto& f : fuentes)
        for (auto& c : extraer(f)) fs.push_back(std::move(c));
    std::vector<std::string> r;
    std::set<std::string> vistas;
    for (const auto& a : extraer(respuesta)) {
        bool ok = false;
        for (const auto& s : fs)
            if ((ok = respalda(s, a))) break;
        if (!ok) {  // con grupos de miles: también vale si cada grupo de 2 cifras o más sale de las fuentes («12 345» con 12 y 345 dados)
            std::vector<std::string> grupos(1);
            for (size_t k = 0; k < a.texto.size();) {
                if (const size_t sl = sep_miles(a.texto, k)) { grupos.emplace_back(), k += sl; continue; }
                grupos.back() += a.texto[k++];
            }
            if (grupos.size() > 1) {
                int vistos = 0;
                ok = true;
                for (const auto& gtexto : grupos) {
                    if (gtexto.size() < 2) continue;
                    ++vistos;
                    bool este = false;
                    for (const auto& s : fs) if ((este = s.digitos == gtexto)) break;
                    ok = ok && este;
                }
                ok = ok && vistos > 0;
            }
        }
        if (!ok && vistas.insert(a.texto).second) r.push_back((a.negativa ? "-" : "") + a.texto);
    }
    return r;
}

}  // namespace ng::piezas::cifras
