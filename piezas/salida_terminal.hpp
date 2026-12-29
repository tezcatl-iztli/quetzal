// Nex Gen (Claude) — piezas/salida_terminal.hpp  (pieza desacoplable; docs/76)
// Qué líneas de la salida de un comando se le enseñan al modelo cuando no cabe entera.
//
// Hoy la interfaz recorta a «el principio y el final» (2500 bytes). Si el error está en medio de 5000 líneas iguales,
// se pierde. Leer cuesta ≈ 0,3 s por token, así que tampoco se puede enseñar todo. Aquí se elige con una medida:
//
// (1) BITS. La salida se modela con sus propias palabras (los números van enmascarados como «#»): una palabra que
//     sale mucho en esta salida cuesta pocos bits, una que sale una vez cuesta log2(total). La información de una línea
//     es la suma de los bits de sus palabras. No hay lista de palabras clave («error», «fail»): una línea rara lo es
//     porque está hecha de palabras que el resto de la salida no usa.
// (2) CLASES. Las líneas que quedan iguales tras enmascarar los números son una clase (una plantilla: la idea de
//     Drain, He et al. 2017, reducida a su caso exacto). Enseñar una representante con su cuenta «(×N)» transmite la
//     forma (los bits de una línea) y la cuenta (log2 N bits), y cuesta una línea. Es el criterio de longitud mínima
//     de descripción (Rissanen) con su contabilidad: lo que el resumen NO transmite son los números de cada repetición,
//     así que 5000 líneas iguales valen poco más que una, y una línea única hecha de palabras raras vale mucho.
// (3) ELECCIÓN. Mochila por bits transmitidos por byte (piezas/mochila.hpp), con la cota de Dantzig como certificado:
//     «se transmite el X % de la información de la salida; con estos bytes ninguna elección pasaba del Y %».
//     Siempre entran las primeras `cabeza` y las últimas `cola` líneas (el final de una salida es su resultado). Una
//     línea que contiene una palabra de la consulta (el comando y lo que pidió el usuario) que en esta salida es rara
//     multiplica su valor: es lo que se estaba buscando.
// (4) NADA SE PIERDE. Cada línea sale con su número y cada hueco se dice («… 4812 líneas omitidas …»): quien llama
//     guarda la salida entera y el modelo puede pedir cualquier tramo. Sin esa vía de vuelta, comprimir sale caro: el
//     agente repite el comando (medido por otros: docs/76 §1).
// Lo que NO hace: entender el error; si todas las líneas son distintas y ninguna destaca por sus palabras, lo que
// queda es el principio, el final y un muestreo — como hoy, pero diciendo dónde están los huecos.
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "mochila.hpp"

namespace ng::piezas::salida {

struct Opciones {
    bool activa = false;        // interruptor: apagada, quien llama recorta como hoy
    size_t presupuesto = 2500;  // bytes de lo que se enseña
    int cabeza = 3, cola = 6;   // líneas del principio y del final que entran siempre (si caben)
    double peso_consulta = 8;   // por cada palabra de la consulta, rara en esta salida, que tenga la línea: valor × (1 + esto)
};

struct Resumen {
    std::string texto;            // lo que se enseña (con números de línea y huecos marcados); la salida entera si cabía
    bool entera = false;          // cabía entera: no se tocó
    int lineas = 0, mostradas = 0, clases = 0;
    double bits = 0;              // información de toda la salida
    double explicados = 0;        // la de las líneas enseñadas o representadas por una enseñada
    double cota = 0;              // con esos bytes, ninguna elección explicaba más que esto
    std::vector<int> elegidas;    // números de línea (desde 1) que salen
};

namespace detalle {
// las palabras de una línea: alfanuméricos y '_' en minúsculas; cada tirada de cifras es «#»
template <class F>
void palabras(std::string_view s, F&& f) {
    std::string w;
    auto cerrar = [&] { if (!w.empty()) f(w); w.clear(); };
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isdigit(c)) {
            if (w.empty() || w.back() != '#') w += '#';
        } else if (c >= 0x80 || std::isalpha(c) || c == '_') w += static_cast<char>(c < 0x80 ? std::tolower(c) : c);
        else cerrar();
    }
    cerrar();
}
// la plantilla: la línea sin blancos de los extremos y con cada tirada de cifras hecha «#»
inline std::string plantilla(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    std::string r;
    for (size_t i = a; i < b; ++i) {
        if (std::isdigit(static_cast<unsigned char>(s[i]))) {
            if (r.empty() || r.back() != '#') r += '#';
        } else r += s[i];
    }
    return r;
}
inline size_t cifras(int n) { size_t c = 1; while (n >= 10) n /= 10, ++c; return c; }
}  // namespace detalle

// salida: el texto entero; consulta: el comando y lo que pidió el usuario (puede ir vacía)
inline Resumen resumir(const std::string& salida_entera, const std::string& consulta, const Opciones& O) {
    Resumen R;
    // líneas
    struct Linea { size_t pos, bytes; int clase; double bits; bool consulta; };
    std::vector<Linea> ls;
    for (size_t i = 0; i < salida_entera.size();) {
        size_t e = salida_entera.find('\n', i);
        if (e == std::string::npos) e = salida_entera.size();
        size_t fin = e;
        if (fin > i && salida_entera[fin - 1] == '\r') --fin;
        ls.push_back({i, fin - i, -1, 0.0, false});
        i = e + 1;
    }
    R.lineas = static_cast<int>(ls.size());
    if (salida_entera.size() <= O.presupuesto || ls.size() <= static_cast<size_t>(O.cabeza + O.cola)) {
        R.texto = salida_entera, R.entera = true, R.mostradas = R.lineas;
        return R;
    }
    auto texto = [&](size_t i) { return std::string_view(salida_entera).substr(ls[i].pos, ls[i].bytes); };
    // (1) bits de cada palabra con la estadística de la propia salida
    std::unordered_map<std::string, double> cuenta;
    double total = 0;
    for (size_t i = 0; i < ls.size(); ++i) detalle::palabras(texto(i), [&](const std::string& w) { ++cuenta[w], ++total; });
    std::unordered_map<std::string, char> de_consulta;
    detalle::palabras(consulta, [&](const std::string& w) { if (w.size() >= 3 && w != "#") de_consulta[w] = 1; });
    // (2) clases por plantilla
    struct Clase { int primera, ultima, n; double bits; int consulta; };  // bits: los de su primera línea; consulta: palabras raras de la consulta que tiene
    std::vector<Clase> cs;
    std::unordered_map<std::string, int> id;
    const double rara = std::max(3.0, 0.01 * static_cast<double>(ls.size()));  // una palabra de la consulta cuenta si sale como mucho en tantas líneas
    for (size_t i = 0; i < ls.size(); ++i) {
        double b = 0;
        int q = 0;
        detalle::palabras(texto(i), [&](const std::string& w) {
            const double n = cuenta[w];
            b += -std::log2(n / total);
            if (n <= rara && de_consulta.count(w)) ++q;
        });
        ls[i].bits = b, ls[i].consulta = q > 0;
        const auto [it, nueva] = id.try_emplace(detalle::plantilla(texto(i)), static_cast<int>(cs.size()));
        if (nueva) cs.push_back({static_cast<int>(i), static_cast<int>(i), 0, b, 0});
        Clase& c = cs[static_cast<size_t>(it->second)];
        ls[i].clase = it->second, c.ultima = static_cast<int>(i), ++c.n, c.consulta = std::max(c.consulta, q);
    }
    R.clases = static_cast<int>(cs.size());
    // (3) mochila sobre las clases: lo que transmite enseñar su representante = su forma + su cuenta
    const size_t nC = cs.size();
    std::vector<double> info(nC), valor(nC), coste(nC);
    const double MARCA = 48;  // lo que puede costar la marca de hueco que una línea suelta trae consigo
    for (size_t c = 0; c < nC; ++c) {
        const Clase& k = cs[c];
        info[c] = ls[static_cast<size_t>(k.primera)].bytes == 0 ? 0.0 : k.bits + std::log2(static_cast<double>(k.n));  // la línea en blanco no dice nada
        valor[c] = info[c] * (1.0 + O.peso_consulta * k.consulta);
        coste[c] = static_cast<double>(ls[static_cast<size_t>(k.primera)].bytes + detalle::cifras(k.primera + 1) + 3 + (k.n > 1 ? 44 + detalle::cifras(k.n) + detalle::cifras(k.ultima + 1) : 0)) + MARCA;
        R.bits += info[c];
    }
    struct Costes {
        const std::vector<double>& c;
        double marginal(int i) const { return c[static_cast<size_t>(i)]; }
        void anadir(int) {}
    } C{coste};
    auto hueco = [&](int desde, int hasta) {  // líneas [desde, hasta) sin enseñar
        if (hasta <= desde) return;
        R.texto += "… " + std::to_string(hasta - desde) + (hasta - desde == 1 ? " línea omitida (la " : " líneas omitidas (de la ") + std::to_string(desde + 1) +
                   (hasta - desde == 1 ? ")" : " a la " + std::to_string(hasta) + ")") + " …\n";
    };
    // si el texto se pasa (las marcas de hueco no se conocen hasta armarlo), se repite con menos presupuesto
    double B = static_cast<double>(O.presupuesto);
    for (int intento = 0; intento < 8; ++intento) {
        // el principio y el final entran siempre: sus clases quedan fijas (se cobra su coste del presupuesto)
        std::vector<char> fija(nC, 0), sale(nC, 0);
        std::vector<int> cand;
        double gastado = 0;
        auto fijar = [&](int linea) {
            const size_t c = static_cast<size_t>(ls[static_cast<size_t>(linea)].clase);
            if (fija[c] || gastado + coste[c] > B * 0.6) return;
            fija[c] = 1, gastado += coste[c];
        };
        for (int i = 0; i < O.cabeza && i < R.lineas; ++i) fijar(i);
        for (int i = std::max(0, R.lineas - O.cola); i < R.lineas; ++i) fijar(i);
        for (size_t c = 0; c < nC; ++c)
            if (!fija[c] && valor[c] > 0) cand.push_back(static_cast<int>(c));
        const double queda = std::max(0.0, B - gastado);
        const ng::piezas::Eleccion E = ng::piezas::elegir(valor, coste, cand, queda, std::numeric_limits<double>::infinity(), C);
        R.explicados = 0;
        double fijo = 0;
        for (size_t c = 0; c < nC; ++c)
            if (fija[c]) sale[c] = 1, fijo += info[c];
        R.explicados = fijo;
        for (int c : E.elegidos) sale[static_cast<size_t>(c)] = 1, R.explicados += info[static_cast<size_t>(c)];
        // la cota: lo fijo más lo mejor que se podía con el resto (en información, sin el peso de la consulta)
        R.cota = std::max(R.explicados, fijo + ng::piezas::cota_dantzig(info, coste, cand, queda));
        // (4) el texto: en orden, con números; una clase sale en su primera línea (y, si es del final, también en la última)
        std::vector<int> orden;
        for (size_t c = 0; c < nC; ++c)
            if (sale[c]) {
                orden.push_back(cs[c].primera);
                if (cs[c].ultima != cs[c].primera && cs[c].ultima >= R.lineas - O.cola && fija[c]) orden.push_back(cs[c].ultima);
            }
        std::sort(orden.begin(), orden.end());
        orden.erase(std::unique(orden.begin(), orden.end()), orden.end());
        R.texto.clear(), R.elegidas.clear();
        int previa = -1;
        for (int i : orden) {
            hueco(previa + 1, i);
            const Clase& k = cs[static_cast<size_t>(ls[static_cast<size_t>(i)].clase)];
            R.texto += std::to_string(i + 1) + ": ", R.texto += texto(static_cast<size_t>(i));
            if (k.n > 1 && i == k.primera) R.texto += "   (×" + std::to_string(k.n) + " con esta forma; la última, la " + std::to_string(k.ultima + 1) + ")";
            R.texto += "\n";
            R.elegidas.push_back(i + 1), previa = i;
        }
        hueco(previa + 1, R.lineas);
        R.mostradas = static_cast<int>(orden.size());
        if (R.texto.size() <= O.presupuesto) break;
        B -= static_cast<double>(R.texto.size() - O.presupuesto) + 40;
        if (B < 120) { B = 120; }
    }
    if (R.texto.size() > O.presupuesto) {  // ni así (líneas larguísimas): se corta, diciéndolo
        size_t n = O.presupuesto > 40 ? O.presupuesto - 40 : 0;
        while (n > 0 && (static_cast<unsigned char>(R.texto[n]) & 0xC0) == 0x80) --n;
        R.texto.resize(n), R.texto += "\n… (cortado aquí) …\n";
    }
    return R;
}

}  // namespace ng::piezas::salida
