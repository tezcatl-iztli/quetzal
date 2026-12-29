// Nex Gen (Claude) — piezas/dudas.hpp  (pieza desacoplable; docs/108 §5)
// Las dudas reales de una respuesta: en qué palabras el modelo estuvo más cerca de escribir otra, y cuál.
//
// El motor conoce, de cada token que elige, el margen con el segundo (docs/71) y, cuando el segundo es uno de los
// candidatos de la cabeza en dos etapas, cuál es (motor 114: `ultimo_segundo`; en ese caso el margen es exacto). Esta
// pieza convierte esos apuntes (por token) en algo que se puede leer (por palabra):
//   elegido  la palabra entera que quedó escrita (el token dudoso puede ser sólo un trozo de ella)
//   otro     la que habría empezado a salir en su lugar: lo ya escrito de la palabra + el token alternativo. Del otro
//            camino sólo se conoce ese token: si la alternativa era el principio de una palabra más larga, sale el trozo
//            («hú» por «húmedos»). Motor 117 (--dudas-completar): el motor sigue ese otro camino hasta que la palabra
//            cierra y aquí llega entera (Completada)
//   antes    las palabras que la preceden, para situarla
//   claridad Φ(margen/σ₀): la probabilidad de que el modelo sin cuantizar hubiera elegido lo mismo (0,5 = empate)
// Sólo cuentan los tokens NO firmes (margen < λ) y con algo de palabra: una duda entre dos signos de puntuación no sale.
//
// Lo que NO hace: decir por qué dudó, ni si la alternativa habría sido mejor. Sin apuntes no devuelve nada.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace ng::piezas::dudas {

struct Apunte {
    size_t i = 0;       // índice del token entre los generados
    double margen = 0;  // logit del elegido − logit del segundo (nats)
    int segundo = -1;   // id del segundo
};
struct Duda {
    std::string elegido, otro, antes;
    double claridad = 0, margen = 0;
    size_t token = 0;
    // motor 117: 0 = del otro camino sólo se conoce su primer token (`otro` puede ser el principio de una palabra más
    // larga); 1 = `otro` es la palabra entera; 2 = se siguió el otro camino hasta el tope sin que cerrara (`otro` acaba en «…»)
    int completa = 0;
};
// motor 117 (docs/108 §10): lo que el modelo habría escrito por el otro camino desde un token dudoso, seguido hasta
// que la palabra cierra. Lo calcula el motor (pasadas de verdad por el otro camino); aquí sólo se usa.
struct Completada {
    size_t i = 0;         // índice del token dudoso (el de su Apunte)
    std::string texto;    // el token alternativo y lo que siguió, cortado donde cierra la palabra
    bool entera = false;  // false: se llegó al tope de pasadas sin que cerrara
};

inline bool separa(unsigned char c) {  // separador ASCII de palabras (los signos de varios bytes se pelan después)
    return c == ' ' || c == '\n' || c == '\t' || c == '\r' || c == '.' || c == ',' || c == ';' || c == ':' || c == '!' || c == '?' || c == '(' || c == ')' || c == '[' ||
           c == ']' || c == '{' || c == '}' || c == '"' || c == '*' || c == '`' || c == '/' || c == '|' || c == '<' || c == '>' || c == '=';
}
inline bool bien_utf8(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!n || i + n > s.size()) return false;
        for (size_t k = 1; k < n; ++k)
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return false;
        i += n;
    }
    return true;
}
// quita de los extremos los signos de varios bytes que rodean una palabra: « » ¿ ¡ — – … “ ” ‘ ’
inline std::string pelar(std::string s) {
    static const char* const SIGNOS[] = {"\xC2\xAB", "\xC2\xBB", "\xC2\xBF", "\xC2\xA1", "\xE2\x80\x94", "\xE2\x80\x93", "\xE2\x80\xA6",
                                         "\xE2\x80\x9C", "\xE2\x80\x9D", "\xE2\x80\x98", "\xE2\x80\x99", "'", "-"};
    for (bool algo = true; algo;) {
        algo = false;
        for (const char* g : SIGNOS) {
            const std::string q = g;
            if (s.size() >= q.size() && s.compare(0, q.size(), q) == 0) s.erase(0, q.size()), algo = true;
            if (s.size() >= q.size() && s.compare(s.size() - q.size(), q.size(), q) == 0) s.erase(s.size() - q.size()), algo = true;
        }
    }
    return s;
}
inline size_t cabeza_sep(const std::string& s) {  // cuántos separadores lleva delante
    size_t n = 0;
    while (n < s.size() && separa(static_cast<unsigned char>(s[n]))) ++n;
    return n;
}
inline std::string palabra_desde(const std::string& s, size_t p) {  // desde p hasta el primer separador
    size_t f = p;
    while (f < s.size() && !separa(static_cast<unsigned char>(s[f]))) ++f;
    return s.substr(p, f - p);
}
// motor 117: largo en bytes del signo de varios bytes que hay en s[p] (« » ¿ ¡ — – … “ ”), o 0. No cuentan ' - ‘ ’:
// pueden ir dentro de una palabra.
inline size_t signo_en(const std::string& s, size_t p) {
    static const char* const SIGNOS[] = {"\xC2\xAB", "\xC2\xBB", "\xC2\xBF", "\xC2\xA1", "\xE2\x80\x94", "\xE2\x80\x93", "\xE2\x80\xA6", "\xE2\x80\x9C", "\xE2\x80\x9D"};
    if (p >= s.size()) return 0;
    for (const char* g : SIGNOS) {
        const size_t n = std::char_traits<char>::length(g);
        if (s.compare(p, n, g) == 0) return n;
    }
    return 0;
}
// motor 117: dónde cierra la primera palabra de s (saltando los separadores y signos que lleve delante): el índice del
// separador o signo que la cierra. npos si s se acaba antes: la palabra puede seguir en el token siguiente, o todavía
// no ha empezado.
inline size_t cierre_palabra(const std::string& s) {
    size_t p = 0;
    for (;;) {
        if (p < s.size() && separa(static_cast<unsigned char>(s[p]))) { ++p; continue; }
        if (const size_t g = signo_en(s, p)) { p += g; continue; }
        break;
    }
    for (size_t f = p; f < s.size(); ++f)
        if (separa(static_cast<unsigned char>(s[f])) || signo_en(s, f)) return f;
    return std::string::npos;
}
inline bool solo_separadores(const std::string& s) { return cabeza_sep(s) == s.size(); }  // un signo ASCII, un espacio o un salto
// texto: la respuesta entera; [a, b): los bytes del token dudoso; alt: el texto del token alternativo.
// false si el token no tiene nada de palabra, o si no sale algo legible.
inline bool palabras(const std::string& texto, size_t a, size_t b, const std::string& alt, std::string& elegido, std::string& otro, std::string& antes) {
    if (a >= b || b > texto.size()) return false;
    const std::string tok = texto.substr(a, b - a);
    const size_t lead = cabeza_sep(tok);
    if (lead == tok.size()) return false;  // sólo espacios o signos
    size_t ini = a + lead;                  // dónde empieza la palabra
    if (lead == 0)
        while (ini > 0 && !separa(static_cast<unsigned char>(texto[ini - 1]))) --ini;
    elegido = pelar(palabra_desde(texto, ini));
    const std::string prefijo = lead == 0 ? texto.substr(ini, a - ini) : std::string();  // lo ya escrito de la palabra
    const size_t al = cabeza_sep(alt);
    const std::string aw = palabra_desde(alt, al);
    if (aw.empty()) {  // la alternativa era un signo o un salto: la palabra habría terminado ahí
        std::string v;
        for (char ch : alt) v += ch == '\n' ? std::string("\xE2\x8F\x8E") : std::string(1, ch);  // ⏎
        while (!v.empty() && v.front() == ' ') v.erase(0, 1);
        while (!v.empty() && v.back() == ' ') v.pop_back();
        otro = pelar(prefijo) + v;
    } else if (lead > 0 && al == 0) {  // el elegido abría palabra y la alternativa alargaba la anterior
        size_t p = a;
        while (p > 0 && !separa(static_cast<unsigned char>(texto[p - 1]))) --p;
        otro = pelar(texto.substr(p, a - p) + aw);
    } else if (lead == 0 && al > 0 && !prefijo.empty()) otro = pelar(prefijo) + " " + pelar(aw);  // cortaba la palabra y abría otra
    else otro = pelar(prefijo + aw);
    // las (hasta) cuatro palabras de antes, en una línea
    size_t f = ini;
    while (f > 0 && (texto[f - 1] == ' ' || texto[f - 1] == '\n' || texto[f - 1] == '\t' || texto[f - 1] == '\r')) --f;
    size_t p = f;
    for (int espacios = 0; p > 0 && f - p < 60; --p) {
        const char ch = texto[p - 1];
        if (ch == '\n') break;
        if (ch == ' ' && ++espacios == 4) break;
    }
    while (p < f && (static_cast<unsigned char>(texto[p]) & 0xC0) == 0x80) ++p;  // no empezar a media letra
    antes = texto.substr(p, f - p);
    return !elegido.empty() && !otro.empty() && elegido != otro && bien_utf8(elegido) && bien_utf8(otro) && bien_utf8(antes);
}

inline double fi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

// De los apuntes de una respuesta, las n dudas mayores (menor margen primero). bytes_hasta(k) = bytes del texto de los
// k primeros tokens generados; texto_de(id) = el texto de un token. Una palabra sale una sola vez.
// motor 117: `hechas` = los otros caminos que el motor siguió hasta cerrar la palabra. Con uno, `otro` sale de él (la
// palabra entera) y no del token suelto. Si la palabra completada resulta ser la misma que la elegida (el otro camino
// sólo la partía de otra manera), no era una duda entre palabras y no sale.
template <class Hasta, class Texto>
std::vector<Duda> elegir(std::vector<Apunte> ap, const std::string& texto, double sigma0, double lambda, size_t n, Hasta&& bytes_hasta, Texto&& texto_de,
                         const std::vector<Completada>& hechas = {}) {
    std::vector<Duda> r;
    if (!(sigma0 > 0)) return r;
    std::stable_sort(ap.begin(), ap.end(), [](const Apunte& x, const Apunte& y) { return x.margen < y.margen; });
    std::vector<std::string> vistas;
    for (const Apunte& q : ap) {
        if (r.size() >= n) break;
        if (!(q.margen < lambda) || q.segundo < 0) continue;
        Duda d;
        const size_t a = bytes_hasta(q.i), b = bytes_hasta(q.i + 1);
        const Completada* h = nullptr;
        for (const Completada& c : hechas)
            if (c.i == q.i) { h = &c; break; }
        if (!palabras(texto, a, b, h ? h->texto : texto_de(q.segundo), d.elegido, d.otro, d.antes)) continue;
        const std::string clave = d.antes + "\n" + d.elegido;
        if (std::find(vistas.begin(), vistas.end(), clave) != vistas.end()) continue;
        vistas.push_back(clave);
        d.margen = std::max(0.0, q.margen), d.claridad = fi(d.margen / sigma0), d.token = q.i;
        d.completa = !h ? 0 : h->entera ? 1 : 2;
        if (d.completa == 2) d.otro += "\xE2\x80\xA6";  // …
        r.push_back(std::move(d));
    }
    return r;
}

// motor 117: ¿merece este token que se siga su otro camino? Mientras se genera no se sabe cuáles serán las n dudas
// mayores de la respuesta; se sigue el de las que, en ese momento, están entre las n de menor margen. `menores` guarda
// esos n márgenes (ordenados); devuelve true si el margen entra y lo apunta.
inline bool entra_entre_menores(std::vector<double>& menores, size_t n, double margen) {
    if (n == 0) return false;
    if (menores.size() >= n && !(margen < menores.back())) return false;
    menores.insert(std::upper_bound(menores.begin(), menores.end(), margen), margen);
    if (menores.size() > n) menores.pop_back();
    return true;
}

}  // namespace ng::piezas::dudas
