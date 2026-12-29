// Nex Gen (Claude) — piezas/conectores.hpp  (pieza desacoplable; docs/94 C1, C2 y C5)
// Herramientas que se AÑADEN sin compilar: cada conector es una carpeta con un manifiesto (conector.json), su programa
// y sus pruebas (pruebas.jsonl). Lo que puede hacer lo impone Windows, no su buena fe.
//
// C1 · Formato y caja.
//   - Manifiesto: nombre, versión, descripción corta (≤ 160 bytes) y larga, programa (dentro de su carpeta), intérprete
//     («» = .exe, «powershell» = .ps1), dominios de red, herramientas (nombre, descripción, parámetros con tipo y lista
//     cerrada opcional, efectos) y, opcional, el autómata de orden (C5).
//   - Huella: raíz de Merkle (RFC 6962, piezas/registro.hpp) de las hojas «ruta relativa ‖ 0 ‖ SHA-256 del archivo»,
//     ordenadas por ruta. Cambia un byte de cualquier archivo → cambia la huella → el conector deja de estar aprobado.
//   - Protocolo: JSON-RPC 2.0 por la entrada y la salida estándar, con el subconjunto de MCP (initialize,
//     notifications/initialized, tools/list, tools/call). Una llamada = un proceso: se escribe la petición entera, el
//     conector ve fin de archivo, contesta y termina. Sin estado entre llamadas (el estado de C5 lo guarda la interfaz).
//   - Caja: un AppContainer PROPIO por conector (no ve las carpetas de otros), con lectura y ejecución —no escritura— de
//     su carpeta, sin red salvo que declare efecto «red» (capacidad internetClient), entorno mínimo, Job con tope de
//     memoria y de procesos, y plazo. Lo declarado ⊇ lo hecho lo impone el sistema para: escribir, leer lo del usuario
//     y la red sí/no. LÍMITE: la lista de dominios NO la impone Windows (filtrar por dominio pide reglas del cortafuegos
//     y administrador); se exige en la interfaz (el argumento de la llamada) y en el propio conector.
// C2 · Catálogo bajo presupuesto: BM25 de la pregunta contra las líneas del catálogo y mochila 0/1 por bytes
//     (piezas/mochila.hpp, con su cota de Dantzig). El texto de sistema no crece con el número de conectores.
// C5 · Orden de pasos: autómata (estado, herramienta) → estado. Las herramientas que no aparecen en ninguna transición
//     son libres. Una llamada fuera de orden se rechaza ANTES de llegar al conector.
#pragma once
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00  // AppContainer (Windows 8 o posterior)
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../nucleo/json.hpp"
#include "confinamiento.hpp"
#include "llamadas.hpp"
#include "mochila.hpp"
#include "registro.hpp"

namespace ng::piezas::conectores {
namespace fs = std::filesystem;

// los mismos bits que ng::monitor::ef (piezas/monitor_agente.hpp)
enum : uint32_t { LEE = 1u << 0, ESCRIBE = 1u << 1, BORRA = 1u << 2, EJECUTA = 1u << 3, RED = 1u << 4, SISTEMA = 1u << 5, FUERA = 1u << 6 };
inline const std::vector<std::pair<std::string, uint32_t>>& efectos_validos() {
    static const std::vector<std::pair<std::string, uint32_t>> v = {{"lee", LEE}, {"escribe", ESCRIBE}, {"borra", BORRA}, {"ejecuta", EJECUTA}, {"red", RED}};
    return v;  // «sistema» y «fuera» no se pueden declarar: un conector nunca los tiene
}
inline std::vector<std::string> nombres_efecto(uint32_t m) {
    std::vector<std::string> r;
    for (const auto& [n, b] : efectos_validos())
        if (m & b) r.push_back(n);
    return r;
}

struct Herramienta {
    std::string nombre, descripcion;
    llamadas::Firma firma;                  // nombre completo «conector.herramienta» y los parámetros
    std::vector<std::string> desc_params;   // descripción de cada parámetro (mismo orden)
    uint32_t efecto = 0;
};
struct Transicion {
    std::string de, herramienta, a;
};
struct Conector {
    std::string nombre, version, descripcion, descripcion_larga, programa, interprete;
    std::vector<std::string> dominios;
    std::vector<Herramienta> herramientas;
    std::string estado_inicial;
    std::vector<Transicion> transiciones;
    fs::path carpeta;
    std::string huella;  // la de ahora (se calcula al leer)
    uint32_t efectos() const {
        uint32_t m = 0;
        for (const auto& h : herramientas) m |= h.efecto;
        return m;
    }
    const Herramienta* buscar(const std::string& h) const {
        for (const auto& x : herramientas)
            if (x.nombre == h) return &x;
        return nullptr;
    }
};

// ----------------------------------------------------------------------------- utilidades
inline std::string cadena_json(const std::string& s) {
    std::string r = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n"; break;
            case '\r': r += "\\r"; break;
            case '\t': r += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    r += b;
                } else r += static_cast<char>(c);
        }
    }
    return r + "\"";
}
inline bool nombre_valido(const std::string& s, size_t max = 32) {
    if (s.empty() || s.size() > max) return false;
    for (char c : s)
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return false;
    return true;
}
inline std::string leer_todo(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
inline std::string u8(const fs::path& p) { const auto s = p.u8string(); return std::string(s.begin(), s.end()); }
inline fs::path ruta(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }
inline std::string cad(const json::Valor* v) { return v && v->es_cadena() ? v->texto : std::string(); }

// ----------------------------------------------------------------------------- huella (C1)
// raíz de Merkle de «ruta relativa (con /) ‖ 0x00 ‖ SHA-256 del contenido»; los archivos en orden de ruta.
// Un enlace o punto de reanálisis dentro de la carpeta la invalida (podría apuntar fuera).
inline bool huella_carpeta(const fs::path& dir, std::string& huella, std::string& error, size_t* archivos = nullptr) {
    std::vector<std::pair<std::string, fs::path>> v;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(dir, fs::directory_options::none, ec), fin; !ec && it != fin; it.increment(ec)) {
        const auto st = it->symlink_status(ec);
        if (ec) break;
        if (fs::is_symlink(st)) { error = "hay un enlace dentro de la carpeta: " + u8(it->path()); return false; }
        if (fs::is_directory(st)) continue;
        if (!fs::is_regular_file(st)) { error = "archivo especial: " + u8(it->path()); return false; }
        v.emplace_back(u8(fs::relative(it->path(), dir, ec).generic_string()), it->path());
    }
    if (ec) { error = "no se pudo recorrer la carpeta: " + ec.message(); return false; }
    std::sort(v.begin(), v.end());
    Arbol A;
    for (const auto& [rel, p] : v) {
        std::ifstream f(p, std::ios::binary);
        if (!f) { error = "no se pudo leer " + rel; return false; }
        Sha256 s;
        std::vector<char> b(1 << 16);
        while (f.read(b.data(), static_cast<std::streamsize>(b.size())) || f.gcount() > 0) s.poner(b.data(), static_cast<size_t>(f.gcount()));
        const Hash h = s.final();
        std::string hoja = rel;
        hoja.push_back('\0');
        hoja.append(reinterpret_cast<const char*>(h.data()), h.size());
        A.agregar(hoja.data(), hoja.size());
    }
    if (archivos) *archivos = v.size();
    huella = hex(A.raiz());
    return true;
}

// ----------------------------------------------------------------------------- manifiesto (C1, C5)
inline bool leer_manifiesto(const fs::path& dir, Conector& C, std::string& error) {
    C = Conector{};
    C.carpeta = dir;
    json::Valor v;
    std::string e;
    if (!json::leer(leer_todo(dir / "conector.json"), v, &e) || !v.es_objeto()) { error = "conector.json no se puede leer: " + e; return false; }
    C.nombre = cad(v["nombre"]), C.version = cad(v["version"]), C.descripcion = cad(v["descripcion"]), C.descripcion_larga = cad(v["descripcion_larga"]);
    C.programa = cad(v["programa"]), C.interprete = cad(v["interprete"]);
    if (!nombre_valido(C.nombre)) { error = "nombre no válido (a-z, 0-9 y _, hasta 32)"; return false; }
    if (u8(dir.filename()) != C.nombre) { error = "la carpeta debe llamarse como el conector («" + C.nombre + "»)"; return false; }
    if (C.descripcion.empty() || C.descripcion.size() > 160) { error = "la descripción corta debe tener de 1 a 160 bytes"; return false; }
    if (C.interprete != "" && C.interprete != "powershell") { error = "intérprete no admitido: «" + C.interprete + "» (sólo .exe o powershell)"; return false; }
    {
        const fs::path p = ruta(C.programa);
        if (C.programa.empty() || p.is_absolute() || p.has_root_name() || C.programa.find("..") != std::string::npos) { error = "el programa debe estar dentro de la carpeta del conector"; return false; }
        std::error_code ec;
        if (!fs::is_regular_file(dir / p, ec)) { error = "no existe el programa " + C.programa; return false; }
        const std::string ext = u8(p.extension());
        if (C.interprete.empty() && ext != ".exe") { error = "sin intérprete el programa debe ser .exe"; return false; }
        if (C.interprete == "powershell" && ext != ".ps1") { error = "con powershell el programa debe ser .ps1"; return false; }
    }
    if (const json::Valor* r = v["red"]; r && r->es_lista())
        for (const auto& d : r->lista) {
            const std::string s = d.es_cadena() ? d.texto : "";
            if (s.empty() || s.find_first_of("/:@ *") != std::string::npos) { error = "dominio no válido en «red»: " + s; return false; }
            C.dominios.push_back(s);
        }
    const json::Valor* hs = v["herramientas"];
    if (!hs || !hs->es_lista() || hs->lista.empty()) { error = "faltan las herramientas"; return false; }
    std::set<std::string> vistos;
    for (const auto& h : hs->lista) {
        Herramienta H;
        H.nombre = cad(h["nombre"]), H.descripcion = cad(h["descripcion"]);
        if (!nombre_valido(H.nombre) || !vistos.insert(H.nombre).second) { error = "nombre de herramienta no válido o repetido: «" + H.nombre + "»"; return false; }
        if (H.descripcion.empty() || H.descripcion.size() > 400) { error = H.nombre + ": la descripción debe tener de 1 a 400 bytes"; return false; }
        H.firma.nombre = C.nombre + "." + H.nombre;
        if (const json::Valor* ef = h["efecto"]; ef && ef->es_lista())
            for (const auto& x : ef->lista) {
                uint32_t b = 0;
                for (const auto& [n, bit] : efectos_validos())
                    if (x.es_cadena() && x.texto == n) b = bit;
                if (!b) { error = H.nombre + ": efecto desconocido o no permitido: «" + (x.es_cadena() ? x.texto : "?") + "»"; return false; }
                H.efecto |= b;
            }
        std::set<std::string> pv;
        if (const json::Valor* ps = h["parametros"]; ps && ps->es_lista())
            for (const auto& p : ps->lista) {
                llamadas::Param P;
                P.nombre = cad(p["nombre"]);
                if (!nombre_valido(P.nombre) || !pv.insert(P.nombre).second) { error = H.nombre + ": parámetro no válido o repetido: «" + P.nombre + "»"; return false; }
                const std::string t = cad(p["tipo"]);
                if (t == "cadena" || t.empty()) P.tipo = llamadas::Tipo::cadena;
                else if (t == "entero") P.tipo = llamadas::Tipo::entero;
                else if (t == "numero") P.tipo = llamadas::Tipo::numero;
                else if (t == "booleano") P.tipo = llamadas::Tipo::booleano;
                else { error = H.nombre + "." + P.nombre + ": tipo desconocido «" + t + "»"; return false; }
                P.requerido = p["requerido"] && p["requerido"]->entero(0) != 0;
                if (p["max_bytes"]) P.max_bytes = static_cast<size_t>(std::clamp<int64_t>(p["max_bytes"]->entero(4096), 1, 60000));
                else P.max_bytes = 4096;
                if (const json::Valor* vs = p["valores"]; vs && vs->es_lista())
                    for (const auto& x : vs->lista)
                        if (x.es_cadena() && !x.texto.empty()) P.valores.push_back(x.texto);
                // docs/104 §8.5 (1): el valor es un texto de ese lenguaje; el motor lo comprueba si tiene su oráculo
                P.gramatica = cad(p["gramatica"]);
                if (!P.gramatica.empty() && (!nombre_valido(P.gramatica) || P.tipo != llamadas::Tipo::cadena)) {
                    error = H.nombre + "." + P.nombre + ": «gramatica» sólo con tipo cadena y un nombre simple";
                    return false;
                }
                H.firma.params.push_back(P);
                H.desc_params.push_back(cad(p["descripcion"]));
            }
        C.herramientas.push_back(std::move(H));
    }
    if ((C.efectos() & RED) && C.dominios.empty()) { error = "una herramienta tiene efecto «red» pero el conector no declara dominios"; return false; }
    if (!(C.efectos() & RED) && !C.dominios.empty()) { error = "declara dominios pero ninguna herramienta tiene efecto «red»"; return false; }
    // docs/96: un parámetro «dominio» sólo puede tomar dominios declarados (lista cerrada): así la interfaz lo comprueba
    // antes de llamar, lo enseña en la tarjeta y el permiso «en esta plática» queda atado a ese dominio
    for (const auto& H : C.herramientas)
        for (const auto& P : H.firma.params) {
            if (P.nombre != "dominio") continue;
            if (P.valores.empty()) { error = H.nombre + ": el parámetro «dominio» debe tener «valores» (los de «red»)"; return false; }
            for (const auto& x : P.valores)
                if (std::find(C.dominios.begin(), C.dominios.end(), x) == C.dominios.end()) { error = H.nombre + ": el dominio «" + x + "» no está en «red»"; return false; }
        }
    if (const json::Valor* es = v["estado"]; es && es->es_objeto()) {  // C5
        C.estado_inicial = cad((*es)["inicial"]);
        if (C.estado_inicial.empty()) { error = "estado: falta «inicial»"; return false; }
        if (const json::Valor* ts = (*es)["transiciones"]; ts && ts->es_lista())
            for (const auto& t : ts->lista) {
                Transicion T{cad(t["de"]), cad(t["herramienta"]), cad(t["a"])};
                if (T.de.empty() || T.a.empty() || !C.buscar(T.herramienta)) { error = "estado: transición mal formada (de, herramienta existente, a)"; return false; }
                for (const auto& o : C.transiciones)
                    if (o.de == T.de && o.herramienta == T.herramienta) { error = "estado: dos transiciones desde «" + T.de + "» con «" + T.herramienta + "»"; return false; }
                C.transiciones.push_back(T);
            }
    }
    return huella_carpeta(dir, C.huella, error);
}

// ----------------------------------------------------------------------------- argumentos y orden (C1, C5)
inline bool validar_args(const Herramienta& H, const std::vector<std::pair<std::string, std::string>>& args, std::string& error) {
    std::vector<char> usado(H.firma.params.size(), 0);
    for (const auto& [k, v] : args) {
        size_t i = 0;
        while (i < H.firma.params.size() && H.firma.params[i].nombre != k) ++i;
        if (i == H.firma.params.size()) { error = "parámetro desconocido «" + k + "»"; return false; }
        if (usado[i]) { error = "parámetro repetido «" + k + "»"; return false; }
        usado[i] = 1;
        if (!llamadas::detalle::valor_viable(H.firma.params[i], v, true)) { error = "valor no válido para «" + k + "»"; return false; }
    }
    for (size_t i = 0; i < usado.size(); ++i)
        if (H.firma.params[i].requerido && !usado[i]) { error = "falta el parámetro «" + H.firma.params[i].nombre + "»"; return false; }
    return true;
}
// C5: estado vacío = el inicial. Devuelve false (con motivo) si la herramienta participa y no hay transición.
inline bool transitar(const Conector& C, const std::string& estado, const std::string& herramienta, std::string& siguiente, std::string& error) {
    const std::string e = estado.empty() ? C.estado_inicial : estado;
    siguiente = e;
    bool participa = false;
    for (const auto& t : C.transiciones) {
        if (t.herramienta != herramienta) continue;
        participa = true;
        if (t.de == e) { siguiente = t.a; return true; }
    }
    if (!participa) return true;
    std::string desde;
    for (const auto& t : C.transiciones)
        if (t.de == e) desde += (desde.empty() ? "" : ", ") + t.herramienta;
    error = "«" + herramienta + "» no se puede usar en el estado «" + e + "»" + (desde.empty() ? "" : "; ahora sólo: " + desde);
    return false;
}

// ----------------------------------------------------------------------------- catálogo (C2)
struct Linea {
    int conector = 0, herramienta = 0;
    std::string texto;  // «calculadora.evaluar(expresion: cadena) — …»
};
inline std::string firma_corta(const Herramienta& H) {
    std::string s = H.firma.nombre + "(";
    for (size_t i = 0; i < H.firma.params.size(); ++i) {
        const auto& p = H.firma.params[i];
        s += (i ? ", " : "") + p.nombre + (p.requerido ? "" : "?");
    }
    return s + ")";
}
inline std::vector<Linea> lineas_catalogo(const std::vector<Conector>& cs) {
    std::vector<Linea> v;
    for (size_t c = 0; c < cs.size(); ++c)
        for (size_t h = 0; h < cs[c].herramientas.size(); ++h) {
            const auto& H = cs[c].herramientas[h];
            const auto ef = nombres_efecto(H.efecto);
            std::string e;
            for (const auto& x : ef) e += (e.empty() ? " [" : ", ") + x;
            if (!e.empty()) e += "]";
            v.push_back({static_cast<int>(c), static_cast<int>(h), firma_corta(H) + " — " + H.descripcion + e});
        }
    return v;
}
// palabras en minúsculas, sin acentos (á→a…, ñ→n), de 3 letras o más, sin las vacías y cortadas a 5 letras
inline std::vector<std::string> palabras(const std::string& s) {
    std::vector<std::string> r;
    std::string w;
    static const std::set<std::string> VACIAS = {"que", "los", "las", "del", "una", "uno", "por", "con", "para", "como", "mas", "pero", "sus", "esta", "este",
                                                 "eso", "esto", "hay", "muy", "sin", "sobre", "entre", "cuando", "donde", "quien", "cual", "tambien", "puede", "hace"};
    // raíz tosca: las 5 primeras letras (dividir/dividido → divid, elevar/elevado → eleva); medir antes de afinar (docs/95)
    auto cerrar = [&] { if (w.size() >= 3 && !VACIAS.count(w)) r.push_back(w.substr(0, 5)); w.clear(); };
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == 0xC3 && i + 1 < s.size()) {
            const unsigned char d = static_cast<unsigned char>(s[++i]);
            static const char* const M = "aaaaaaaceeeeiiiidnooooo_ouuuuyty";  // 0x80…0x9F → minúsculas; 0xA0…0xBF igual
            const unsigned char k = d & 0x1F;
            const char m = (d >= 0x80 && d <= 0xBF) ? M[k] : 0;
            if (m && m != '_') w.push_back(m);
            else cerrar();
            continue;
        }
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) w.push_back(static_cast<char>(c));
        else if (c >= 'A' && c <= 'Z') w.push_back(static_cast<char>(c - 'A' + 'a'));
        else cerrar();
    }
    cerrar();
    return r;
}
// BM25 (k1 = 1,2; b = 0,75) de la pregunta contra cada línea (más la descripción larga de su conector)
inline std::vector<double> puntuar(const std::vector<Conector>& cs, const std::vector<Linea>& L, const std::string& pregunta) {
    std::vector<std::vector<std::string>> docs;
    double largo_medio = 0;
    for (const auto& l : L) {
        auto d = palabras(l.texto + " " + cs[static_cast<size_t>(l.conector)].descripcion + " " + cs[static_cast<size_t>(l.conector)].descripcion_larga);
        largo_medio += static_cast<double>(d.size());
        docs.push_back(std::move(d));
    }
    const double N = static_cast<double>(L.size());
    if (N == 0) return {};
    largo_medio /= N;
    std::set<std::string> q;
    for (const auto& w : palabras(pregunta)) q.insert(w);
    std::vector<double> s(L.size(), 0.0);
    for (const auto& w : q) {
        double df = 0;
        for (const auto& d : docs) df += std::find(d.begin(), d.end(), w) != d.end() ? 1 : 0;
        if (df == 0) continue;
        const double idf = std::log(1 + (N - df + 0.5) / (df + 0.5));
        for (size_t i = 0; i < docs.size(); ++i) {
            const double tf = static_cast<double>(std::count(docs[i].begin(), docs[i].end(), w));
            if (tf == 0) continue;
            s[i] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * static_cast<double>(docs[i].size()) / std::max(1.0, largo_medio)));
        }
    }
    return s;
}
// las líneas que entran en `presupuesto` bytes: valor = parte de la puntuación total (mochila 0/1 con cota de Dantzig)
struct Seleccion {
    std::vector<int> lineas;
    size_t bytes = 0;
    double valor = 0, cota = 0;  // valor/cota: cuánto se pudo dejar fuera, como mucho
};
inline Seleccion elegir_catalogo(const std::vector<Conector>& cs, const std::vector<Linea>& L, const std::string& pregunta, size_t presupuesto, double umbral = 0.8) {
    Seleccion S;
    const auto p = puntuar(cs, L, pregunta);
    double tot = 0;
    for (double x : p) tot += x;
    if (tot <= 0) return S;
    std::vector<double> valor(L.size()), coste(L.size());
    std::vector<int> cand;
    for (size_t i = 0; i < L.size(); ++i) {
        valor[i] = p[i] / tot, coste[i] = static_cast<double>(L[i].texto.size() + 3);
        if (p[i] > 0) cand.push_back(static_cast<int>(i));
    }
    struct Aditivo {
        const std::vector<double>& c;
        double marginal(int i) const { return c[static_cast<size_t>(i)]; }
        void anadir(int) {}
    } A{coste};
    const Eleccion E = elegir(valor, coste, cand, static_cast<double>(presupuesto), umbral, A);  // umbral: parar al cubrir esa parte de la puntuación
    S.lineas = E.elegidos;
    std::sort(S.lineas.begin(), S.lineas.end(), [&](int a, int b) { return p[static_cast<size_t>(a)] > p[static_cast<size_t>(b)]; });
    for (int i : S.lineas) S.bytes += static_cast<size_t>(coste[static_cast<size_t>(i)]);
    S.valor = E.valor, S.cota = E.cota;
    return S;
}
// lo que devuelve la herramienta «conectores» con accion=describir
inline std::string describir(const Conector& C) {
    std::string s = C.nombre + " (versión " + C.version + "): " + C.descripcion;
    if (!C.descripcion_larga.empty()) s += "\n" + C.descripcion_larga;
    if (!C.dominios.empty()) {
        s += "\nRed: sólo";
        for (const auto& d : C.dominios) s += " " + d;
    }
    for (const auto& H : C.herramientas) {
        s += "\n- " + firma_corta(H) + ": " + H.descripcion;
        const auto ef = nombres_efecto(H.efecto);
        s += ef.empty() ? " (sin efectos)" : " (efectos:";
        for (size_t i = 0; i < ef.size(); ++i) s += " " + ef[i];
        if (!ef.empty()) s += ")";
        for (size_t i = 0; i < H.firma.params.size(); ++i) {
            const auto& P = H.firma.params[i];
            static const char* const T[] = {"texto", "entero", "número", "true o false"};
            s += "\n    " + P.nombre + (P.requerido ? "" : " (opcional)") + ": " + T[static_cast<int>(P.tipo)];
            if (!P.valores.empty()) {
                s += ", uno de:";
                for (const auto& x : P.valores) s += " " + x;
            }
            if (!H.desc_params[i].empty()) s += " — " + H.desc_params[i];
        }
    }
    for (const auto& t : C.transiciones) s += "\nOrden: en «" + t.de + "», " + t.herramienta + " lleva a «" + t.a + "»";
    if (!C.transiciones.empty()) s += "\nEstado inicial: «" + C.estado_inicial + "».";
    return s;
}

// ----------------------------------------------------------------------------- protocolo (C1)
inline std::string peticion(const std::string& metodo, const std::string& params_json) {
    return "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{},\"clientInfo\":{\"name\":\"quetzal\",\"version\":\"94\"}}}\n"
           "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n"
           "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"" + metodo + "\",\"params\":" + params_json + "}\n";
}
inline std::string peticion_llamada(const Herramienta& H, const std::vector<std::pair<std::string, std::string>>& args) {
    std::string a = "{";
    for (size_t i = 0; i < args.size(); ++i) {
        const auto& [k, v] = args[i];
        const llamadas::Param* P = nullptr;
        for (const auto& p : H.firma.params)
            if (p.nombre == k) P = &p;
        const bool crudo = P && P->valores.empty() && P->tipo != llamadas::Tipo::cadena;  // ya validado: número o booleano
        a += (i ? "," : "") + cadena_json(k) + ":" + (crudo ? v : cadena_json(v));
    }
    a += "}";
    return peticion("tools/call", "{\"name\":" + cadena_json(H.nombre) + ",\"arguments\":" + a + "}");
}
// la respuesta con id 2 de la salida (una por línea); texto = sus content[].text juntos
inline bool leer_respuesta(const std::string& salida, std::string& texto, bool& es_error, std::string& error, json::Valor* resultado = nullptr) {
    std::istringstream in(salida);
    for (std::string l; std::getline(in, l);) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        json::Valor v;
        if (l.empty() || !json::leer(l, v) || !v.es_objeto()) continue;
        if (!v["id"] || v["id"]->entero(-1) != 2) continue;
        if (const json::Valor* e = v["error"]; e && e->es_objeto()) { error = "el conector respondió con error: " + cad((*e)["message"]); return false; }
        const json::Valor* r = v["result"];
        if (!r || !r->es_objeto()) { error = "respuesta sin «result»"; return false; }
        if (resultado) *resultado = *r;
        es_error = (*r)["isError"] && (*r)["isError"]->entero(0) != 0;
        texto.clear();
        if (const json::Valor* c = (*r)["content"]; c && c->es_lista())
            for (const auto& x : c->lista)
                if (cad(x["type"]) == "text") texto += (texto.empty() ? "" : "\n") + cad(x["text"]);
        return true;
    }
    error = "el conector no contestó (o no en JSON-RPC)";
    return false;
}

// ----------------------------------------------------------------------------- la caja (C1)
struct Corrida {
    bool bien = false;
    std::string texto, error, salida_error;
    bool es_error = false;
    double ms = 0;
    json::Valor resultado;
};
// Corre el conector con la entrada dada, en su AppContainer. huella_aprobada: la de la aprobación (si no coincide con la de
// ahora, no corre). plazo en ms.
inline Corrida correr(const Conector& C, const std::string& huella_aprobada, const std::string& entrada, int plazo_ms = 30000) {
    Corrida R;
    std::string h, e;
    if (!huella_carpeta(C.carpeta, h, e)) { R.error = e; return R; }
    if (h != huella_aprobada || h != C.huella) { R.error = "la carpeta del conector cambió desde que se aprobó: hay que volver a aprobarlo"; return R; }
#ifndef _WIN32
    (void)entrada, (void)plazo_ms;
    R.error = "los conectores corren en un AppContainer de Windows: no disponibles en Linux (docs/116)";
    return R;
#else
    std::wstring perfil = L"Quetzal.conector.";
    for (char c : C.nombre) perfil += static_cast<wchar_t>(c == '_' ? '-' : c);
    PSID sid = ::confin::perfil_contenedor(perfil.c_str(), e);
    if (!sid) { R.error = e; return R; }
    const std::wstring dir = fs::absolute(C.carpeta).wstring();
    if (!::confin::conceder_contenedor(dir, sid, true, e, FILE_GENERIC_READ | FILE_GENERIC_EXECUTE)) { FreeSid(sid); R.error = e; return R; }
    ::confin::Confinamiento k;
    k.activa = true, k.contenedor = sid, k.red = (C.efectos() & RED) != 0, k.entorno_minimo = true, k.error_aparte = true;
    k.carpeta = dir, k.entrada = entrada, k.plazo = std::chrono::milliseconds(plazo_ms), k.max_memoria = 512ull << 20, k.max_procesos = 8;
    k.tope_bytes = 1u << 20;
    const std::wstring prog = (fs::absolute(C.carpeta) / ruta(C.programa)).wstring();
    const std::wstring linea = C.interprete == "powershell" ? L"powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" + prog + L"\"" : L"\"" + prog + L"\"";
    const ::confin::Resultado r = ::confin::lanzar(linea, k);
    FreeSid(sid);
    R.ms = r.ms, R.salida_error = r.salida_error;
    if (!r.arranco) { R.error = "el conector no arrancó (" + r.donde + ", error " + std::to_string(r.error) + ")"; return R; }
    if (r.agotado) { R.error = "el conector pasó del plazo de " + std::to_string(plazo_ms / 1000) + " s"; return R; }
    if (!leer_respuesta(r.salida, R.texto, R.es_error, R.error, &R.resultado)) {
        if (!r.salida_error.empty()) R.error += " — " + r.salida_error.substr(0, 300);
        return R;
    }
    R.bien = true;
    return R;
#endif
}

// ----------------------------------------------------------------------------- aprobación (C1)
// huellas.json: {"calculadora": "<huella>", …}
// docs/114: si quien usa la pieza pone estos ganchos (la interfaz con --sello si), huellas.json se lee y se guarda con
// ellos (cifrado con la clave de la instalación); sin ganchos, igual que antes.
inline std::function<std::string(const fs::path&)> leer_aprobadas_con;
inline std::function<bool(const fs::path&, const std::string&)> guardar_aprobadas_con;
inline std::map<std::string, std::string> leer_aprobadas(const fs::path& archivo) {
    std::map<std::string, std::string> m;
    json::Valor v;
    if (json::leer(leer_aprobadas_con ? leer_aprobadas_con(archivo) : leer_todo(archivo), v) && v.es_objeto())
        for (const auto& [k, x] : v.objeto)
            if (x.es_cadena()) m[k] = x.texto;
    return m;
}
inline bool guardar_aprobadas(const fs::path& archivo, const std::map<std::string, std::string>& m) {
    std::string s = "{";
    bool primero = true;
    for (const auto& [k, h] : m) s += std::string(primero ? "\n  " : ",\n  ") + cadena_json(k) + ": " + cadena_json(h), primero = false;
    s += "\n}\n";
    if (guardar_aprobadas_con) return guardar_aprobadas_con(archivo, s);
    const fs::path tmp = fs::path(archivo).concat(".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!(f << s)) return false;
    }
    std::error_code ec;
    fs::rename(tmp, archivo, ec);
    return !ec;
}
// Antes de aprobar: (1) lo que el programa dice de sí (tools/list) coincide con el manifiesto; (2) pasan sus pruebas.
// Cada línea de pruebas.jsonl: {"herramienta": "evaluar", "args": {"expresion": "1/3+1/6"}, "espera": "1/2"} o "contiene".
inline bool probar(const Conector& C, std::string& informe) {
    bool ok = true;
    auto anota = [&](bool b, const std::string& s) { informe += (b ? "  bien  " : "  MAL   ") + s + "\n"; ok = ok && b; };
    Corrida L = correr(C, C.huella, peticion("tools/list", "{}"));
    if (!L.bien) anota(false, "tools/list: " + L.error);
    else {
        std::set<std::string> dice, declara;
        if (const json::Valor* ts = L.resultado["tools"]; ts && ts->es_lista())
            for (const auto& t : ts->lista) {
                std::string n = cad(t["name"]);
                std::set<std::string> ps;
                if (const json::Valor* sc = t["inputSchema"]; sc && sc->es_objeto())
                    if (const json::Valor* pr = (*sc)["properties"]; pr && pr->es_objeto())
                        for (const auto& [k, x] : pr->objeto) (void)x, ps.insert(k);
                for (const auto& p : ps) n += "|" + p;
                dice.insert(n);
            }
        for (const auto& H : C.herramientas) {
            std::set<std::string> ps;
            for (const auto& p : H.firma.params) ps.insert(p.nombre);
            std::string n = H.nombre;
            for (const auto& p : ps) n += "|" + p;
            declara.insert(n);
        }
        anota(dice == declara, "tools/list coincide con el manifiesto (" + std::to_string(dice.size()) + " herramientas)");
    }
    std::ifstream f(C.carpeta / "pruebas.jsonl", std::ios::binary);
    int n = 0;
    for (std::string l; std::getline(f, l);) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (l.empty()) continue;
        json::Valor v;
        if (!json::leer(l, v) || !v.es_objeto()) { anota(false, "línea de prueba mal formada"); continue; }
        const Herramienta* H = C.buscar(cad(v["herramienta"]));
        if (!H) { anota(false, "prueba con herramienta desconocida «" + cad(v["herramienta"]) + "»"); continue; }
        std::vector<std::pair<std::string, std::string>> args;
        if (const json::Valor* a = v["args"]; a && a->es_objeto())
            for (const auto& [k, x] : a->objeto) args.emplace_back(k, x.plano());
        std::string e;
        if (!validar_args(*H, args, e)) { anota(false, H->nombre + ": " + e); continue; }
        const Corrida R = correr(C, C.huella, peticion_llamada(*H, args));
        ++n;
        if (!R.bien) { anota(false, H->nombre + ": " + R.error); continue; }
        const std::string espera = cad(v["espera"]), contiene = cad(v["contiene"]);
        const bool b = !R.es_error && (espera.empty() || R.texto == espera) && (contiene.empty() || R.texto.find(contiene) != std::string::npos);
        anota(b, H->nombre + " → «" + R.texto.substr(0, 120) + "»" + (b ? "" : " (se esperaba «" + (espera.empty() ? contiene : espera) + "»)") + " en " + std::to_string(static_cast<int>(R.ms)) + " ms");
    }
    if (n == 0) anota(false, "no hay pruebas (pruebas.jsonl): un conector sin pruebas no se aprueba");
    return ok;
}

}  // namespace ng::piezas::conectores
