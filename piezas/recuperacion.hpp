// Nex Gen (Claude) — piezas/recuperacion.hpp  (pieza desacoplable; docs/75)
// Qué líneas de los documentos entran en el mensaje, cuántas, y con qué garantía.
//
// El RAG de docs/68 parte los documentos en trozos fijos de ~800 bytes, los ordena con BM25 y mete los primeros hasta
// 2500 bytes si pasan una regla hecha a mano («BM25 ≥ 2 y el 40 % de las palabras»). Leer cuesta ≈ 0,3 s por token:
// esos 2500 bytes son 3–4 minutos. Aquí el pasaje no existe antes de la pregunta; se arma línea a línea:
//
// (1) EVIDENCIA EN BITS. Cada línea se mira en cuatro escalas (la línea, su ventana de ±radio líneas, su sección, su
//     documento) y por tres canales:
//       · palabras y n-gramas de caracteres (éstos hacen de lematizador sin diccionario: McNamee y Mayfield 2004,
//         2008). La evidencia de un término presente es cuántos bits más frecuente es ahí que en el corpus, con
//         suavizado de Dirichlet (Zhai y Lafferty 2001):
//             Σ_{w presente} q_w · log2( (tf_w/p_C(w) + μ) / (largo + μ) )
//         Una palabra corriente tiene p_C alta y no aporta: no hace falta lista de palabras vacías. μ es el largo
//         medio de la escala (sale de los datos). Un término ausente no resta.
//       · sentido (opcional): coseno entre la consulta y el texto, con vectores de palabra sacados de la tabla de
//         embeddings del propio modelo (media de sus tokens, ponderada a/(a + p_C): Arora, Liang y Ma 2017). Sin
//         vectores, el canal vale cero y lo demás funciona igual.
// (2) POSTERIOR. P(la respuesta está en la línea i | consulta) = softmax de θ·rasgos(i) sobre todas las líneas, más una
//     alternativa «nada viene al caso» (logit θ₀ + ln N: un factor de Bayes contra el corpus entero). Es el logit
//     condicional de McFadden (1974); θ se ajusta por máxima verosimilitud (problema cóncavo) con preguntas de
//     respuesta conocida. No hay umbrales puestos a mano: la decisión de no añadir nada es P(nada) > max_nada.
// (3) ELECCIÓN. Con probabilidades excluyentes, P(respuesta ∈ S) = Σ_{i∈S} p_i: mochila con costes marginales
//     (piezas/mochila.hpp) y cota de Dantzig como certificado por consulta. Las líneas idénticas cuentan una vez.
// (4) PARADA. Se deja de añadir cuando (a) no cabe más, (b) la masa elegida llega a `masa` (umbral que sale de un
//     cuantil conforme: piezas/conforme.hpp), o (c) lo siguiente da menos probabilidad por byte que lo que vale el
//     tiempo de leerlo: densidad < s_por_byte / valor_s («una respuesta acertada vale valor_s segundos de espera»).
//
// Lo que NO hace: entender el sentido (una pregunta sin ninguna palabra ni raíz en común con la respuesta no la
// encuentra); la masa es una estimación calibrada en media, no una garantía caso a caso; θ viene de un corpus de
// informes técnicos en español y hay que volver a medir con otro tipo de documentos.
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#include "mochila.hpp"

namespace ng::piezas::rec {

constexpr int CANALES = 2;  // canales léxicos: 0 palabras, 1 n-gramas de caracteres
constexpr int NIVELES = 4;  // 0 línea, 1 ventana, 2 sección, 3 documento
// léxicos y sentido por nivel; luego log2(bytes), «es fila de tabla» y (docs/81) el tipo de respuesta que se pide:
// «pide una cifra» × «la línea tiene cifras» y «pide un nombre» × «la línea tiene un identificador» (Li y Roth 2002, reducido a dos clases)
constexpr int R_BYTES = (CANALES + 1) * NIVELES, R_TABLA = R_BYTES + 1, R_CIFRA = R_BYTES + 2, R_NOMBRE = R_BYTES + 3;
constexpr int RASGOS = R_BYTES + 4;

// Vectores de palabra para el canal de sentido (vacío = canal apagado). La clave es la palabra normalizada.
struct Sentido {
    int dim = 0;
    std::unordered_map<std::string, int> fila;
    std::vector<float> v;  // filas × dim
    const float* de(const std::string& palabra) const {
        auto it = fila.find(palabra);
        return it == fila.end() ? nullptr : &v[static_cast<size_t>(it->second) * static_cast<size_t>(dim)];
    }
};

inline size_t utf8_largo(const std::string& s, size_t fin, size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) return 1;
    const size_t l = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
    if (!l || i + l > fin || (l == 2 && c < 0xC2)) return 0;
    for (size_t k = 1; k < l; ++k)
        if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return 0;
    return l;
}

// palabras de s[a, b): minúsculas y sin tildes (la normalización del BM25 de docs/68), SIN lista de palabras vacías.
// partir_nombre: además corta en '_' (para nombres de archivo).
template <class F>
void cada_palabra(const std::string& s, size_t a, size_t b, bool partir_nombre, F&& f) {
    std::string w;
    auto cerrar = [&] {
        if (w.size() >= 2 || (!w.empty() && std::isdigit(static_cast<unsigned char>(w[0])))) f(w);
        w.clear();
    };
    for (size_t i = a; i < b; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            if (std::isalnum(c) || (c == '_' && !partir_nombre)) w += static_cast<char>(std::tolower(c));
            else cerrar();
            continue;
        }
        const size_t l = utf8_largo(s, b, i);
        if (!l) { cerrar(); continue; }
        if (l == 2 && c == 0xC3) {
            const unsigned char d = static_cast<unsigned char>(s[i + 1]) & 0xDF;
            const char m = d <= 0x85 ? 'a' : d == 0x87 ? 'c' : d <= 0x8B && d >= 0x88 ? 'e' : d <= 0x8F && d >= 0x8C ? 'i' : d == 0x91 ? 'n'
                         : d >= 0x92 && d <= 0x96 ? 'o' : d >= 0x99 && d <= 0x9C ? 'u' : 0;
            if (m) w += m;
            else w.append(s, i, l);
        } else if (l == 3 && c == 0xE2) cerrar();
        else w.append(s, i, l);
        i += l - 1;
    }
    cerrar();
}
// los términos de una palabra en el canal c
template <class F>
void cada_termino(const std::string& w, int canal, int n, F&& f) {
    if (canal == 0) { f(std::string_view(w)); return; }
    const std::string p = "_" + w + "_";
    if (p.size() <= static_cast<size_t>(n)) { f(std::string_view(p)); return; }
    for (size_t i = 0; i + static_cast<size_t>(n) <= p.size(); ++i) f(std::string_view(p).substr(i, static_cast<size_t>(n)));
}

struct Indice {
    struct Doc {
        std::string nombre, texto;
        int l0 = 0, l1 = 0;  // sus líneas: [l0, l1); la l0 es la postiza del nombre
    };
    struct Linea {
        int doc = 0, num = 0;  // número de línea en el documento, desde 1 (0: la postiza del nombre)
        uint32_t pos = 0, bytes = 0;
        int seccion = -1, cabecera = -1, gemela = -1;
        uint8_t clase = 0;  // 0 texto, 1 título, 2 fila de tabla, 3 no cuenta (vacía, valla de código, separador), 4 nombre
    };
    struct Seccion {
        int doc = 0, titulo = -1;
    };
    struct Canal {
        std::unordered_map<std::string, int> id;
        std::vector<std::vector<std::pair<int, uint16_t>>> post;  // término → (línea, veces), por línea creciente
        std::vector<double> cf;
        double total = 0;
        std::vector<float> largo, largo_ventana, largo_seccion, largo_doc;
        double mu[NIVELES] = {1, 1, 1, 1};
    };
    std::vector<Doc> docs;
    std::vector<Linea> lineas;
    std::vector<Seccion> secciones;
    Canal canal[CANALES];
    int radio = 2, n = 4, candidatas = 0;
    std::unordered_map<std::string, int> primera;  // texto de línea → la primera que lo tiene
    const Sentido* sentido = nullptr;              // poner antes de cerrar()
    std::vector<float> vec[NIVELES], norma[NIVELES];  // vectores de sentido (unitarios) por línea, ventana, sección y documento
    static constexpr double A_SIF = 1e-3;

    bool candidata(int i) const { const uint8_t c = lineas[static_cast<size_t>(i)].clase; return c == 0 || c == 2; }
    std::string_view texto(int i) const {
        const Linea& L = lineas[static_cast<size_t>(i)];
        return std::string_view(docs[static_cast<size_t>(L.doc)].texto).substr(L.pos, L.bytes);
    }
    std::string titulo(int sec) const {
        const int t = secciones[static_cast<size_t>(sec)].titulo;
        if (t < 0) return "";
        std::string_view v = texto(t);
        size_t a = 0;
        while (a < v.size() && (v[a] == '#' || v[a] == ' ' || v[a] == '\t')) ++a;
        size_t b = v.size();
        while (b > a && (v[b - 1] == ' ' || v[b - 1] == '\r' || v[b - 1] == '#')) --b;
        if (b - a > 90) {
            b = a + 90;
            while (b > a && (static_cast<unsigned char>(v[b]) & 0xC0) == 0x80) --b;
        }
        return std::string(v.substr(a, b - a));
    }

    void indexar(int linea, const std::string& s, size_t a, size_t b, bool nombre) {
        std::unordered_map<std::string, int> tf[CANALES];
        cada_palabra(s, a, b, nombre, [&](const std::string& w) {
            for (int c = 0; c < CANALES; ++c) cada_termino(w, c, n, [&](std::string_view t) { ++tf[c][std::string(t)]; });
        });
        for (int c = 0; c < CANALES; ++c) {
            Canal& K = canal[c];
            float largo = 0;
            for (const auto& [t, v] : tf[c]) {
                auto [it, nuevo] = K.id.try_emplace(t, static_cast<int>(K.post.size()));
                if (nuevo) K.post.emplace_back(), K.cf.push_back(0);
                K.post[static_cast<size_t>(it->second)].emplace_back(linea, static_cast<uint16_t>(std::min(v, 65535)));
                K.cf[static_cast<size_t>(it->second)] += v, K.total += v, largo += static_cast<float>(v);
            }
            K.largo.push_back(largo);
        }
    }

    void anadir(const std::string& nombre, std::string texto_doc) {
        const int d = static_cast<int>(docs.size());
        docs.emplace_back();
        docs.back().nombre = nombre, docs.back().texto = std::move(texto_doc), docs.back().l0 = static_cast<int>(lineas.size());
        const std::string& t = docs.back().texto;
        {  // la línea postiza del nombre: sus palabras cuentan en la escala del documento
            Linea L;
            L.doc = d, L.clase = 4;
            lineas.push_back(L);
            indexar(static_cast<int>(lineas.size()) - 1, nombre, 0, nombre.size(), true);
        }
        bool hay_titulos = false;
        for (size_t i = 0; i < t.size();) {
            size_t e = t.find('\n', i);
            if (e == std::string::npos) e = t.size();
            size_t a = i;
            while (a < e && (t[a] == ' ' || t[a] == '\t')) ++a;
            if (a < e && t[a] == '#') {
                size_t h = a;
                while (h < e && t[h] == '#') ++h;
                if (h < e && t[h] == ' ' && h - a <= 6) { hay_titulos = true; break; }
            }
            i = e + 1;
        }
        int sec = -1, ini_tabla = -1, num = 0;
        bool valla = false, tras_blanco = true;
        for (size_t i = 0; i <= t.size();) {
            if (i == t.size() && (t.empty() || t.back() == '\n')) break;
            size_t e = t.find('\n', i);
            if (e == std::string::npos) e = t.size();
            size_t fin = e;
            if (fin > i && t[fin - 1] == '\r') --fin;
            ++num;
            Linea L;
            L.doc = d, L.num = num, L.pos = static_cast<uint32_t>(i), L.bytes = static_cast<uint32_t>(fin - i);
            size_t a = i;
            while (a < fin && (t[a] == ' ' || t[a] == '\t')) ++a;
            const bool vacia = a == fin;
            bool es_valla = !vacia && fin - a >= 3 && t.compare(a, 3, "```") == 0;
            if (vacia || es_valla) L.clase = 3;
            else if (!valla && t[a] == '|') {
                bool sep = true;
                for (size_t k = a; k < fin; ++k)
                    if (t[k] != '|' && t[k] != '-' && t[k] != ':' && t[k] != ' ') { sep = false; break; }
                L.clase = sep ? 3 : 2;
            } else if (!valla && t[a] == '#') {
                size_t h = a;
                while (h < fin && t[h] == '#') ++h;
                if (h < fin && t[h] == ' ' && h - a <= 6) L.clase = 1;
            }
            if (es_valla) valla = !valla;
            const int yo = static_cast<int>(lineas.size());
            // sección: la abre un título; sin títulos en el documento, cada bloque separado por una línea en blanco
            if (L.clase == 1 || sec < 0 || (!hay_titulos && tras_blanco && !vacia)) {
                Seccion S;
                S.doc = d, S.titulo = L.clase == 1 ? yo : -1;
                secciones.push_back(S);
                sec = static_cast<int>(secciones.size()) - 1;
            }
            L.seccion = sec;
            if (L.clase == 2) {
                if (ini_tabla < 0) ini_tabla = yo;
                else L.cabecera = ini_tabla;
            } else if (!(L.clase == 3 && !vacia && !es_valla)) ini_tabla = -1;  // el separador |---| no corta la tabla
            tras_blanco = vacia;
            if (L.clase == 0 || L.clase == 2) {
                const auto [it, nuevo] = primera.try_emplace(std::string(t, a, fin - a), yo);
                if (!nuevo && fin - a >= 16) L.gemela = it->second;
                ++candidatas;
            }
            lineas.push_back(L);
            if (L.clase <= 2) indexar(yo, t, i, fin, false);
            else for (int c = 0; c < CANALES; ++c) canal[c].largo.push_back(0);
            i = e + 1;
        }
        docs.back().l1 = static_cast<int>(lineas.size());
    }

    // tras añadir todos los documentos: largos por escala y μ
    void cerrar() {
        const size_t N = lineas.size();
        for (int c = 0; c < CANALES; ++c) {
            Canal& K = canal[c];
            K.largo_ventana.assign(N, 0), K.largo_seccion.assign(secciones.size(), 0), K.largo_doc.assign(docs.size(), 0);
            for (size_t d = 0; d < docs.size(); ++d) {
                const int l0 = docs[d].l0, l1 = docs[d].l1;
                K.largo_doc[d] += K.largo[static_cast<size_t>(l0)];
                for (int i = l0 + 1; i < l1; ++i) {
                    const float v = K.largo[static_cast<size_t>(i)];
                    K.largo_doc[d] += v, K.largo_seccion[static_cast<size_t>(lineas[static_cast<size_t>(i)].seccion)] += v;
                    for (int j = std::max(l0 + 1, i - radio); j <= std::min(l1 - 1, i + radio); ++j) K.largo_ventana[static_cast<size_t>(j)] += v;
                }
            }
            double s[NIVELES] = {0, 0, 0, 0}, m[NIVELES] = {0, 0, 0, 0};
            for (size_t i = 0; i < N; ++i)
                if (candidata(static_cast<int>(i))) s[0] += K.largo[i], ++m[0], s[1] += K.largo_ventana[i], ++m[1];
            for (float v : K.largo_seccion)
                if (v > 0) s[2] += v, ++m[2];
            for (float v : K.largo_doc)
                if (v > 0) s[3] += v, ++m[3];
            for (int k = 0; k < NIVELES; ++k) K.mu[k] = m[k] > 0 ? std::max(1.0, s[k] / m[k]) : 1.0;
        }
        for (int k = 0; k < NIVELES; ++k) vec[k].clear(), norma[k].clear();
        if (!sentido || sentido->dim <= 0) return;
        // canal de sentido: Σ de los vectores de las palabras, con peso a/(a + p_C), por línea y de ahí hacia arriba
        const size_t D = static_cast<size_t>(sentido->dim);
        const size_t n_unidades[NIVELES] = {N, N, secciones.size(), docs.size()};
        for (int k = 0; k < NIVELES; ++k) vec[k].assign(n_unidades[k] * D, 0.0f), norma[k].assign(n_unidades[k], 0.0f);
        const Canal& K = canal[0];
        for (const auto& [palabra, id] : K.id) {
            const float* v = sentido->de(palabra);
            if (!v) continue;
            const double peso = A_SIF / (A_SIF + K.cf[static_cast<size_t>(id)] / K.total);
            for (const auto& [l, tf] : K.post[static_cast<size_t>(id)]) {
                float* u = &vec[0][static_cast<size_t>(l) * D];
                const float w = static_cast<float>(peso * tf);
                for (size_t j = 0; j < D; ++j) u[j] += w * v[j];
            }
        }
        for (size_t d = 0; d < docs.size(); ++d) {
            const int l0 = docs[d].l0, l1 = docs[d].l1;
            float* ud = &vec[3][d * D];
            for (int i = l0; i < l1; ++i) {
                const float* u = &vec[0][static_cast<size_t>(i) * D];
                for (size_t j = 0; j < D; ++j) ud[j] += u[j];
                if (i == l0) continue;  // la línea postiza del nombre sólo cuenta en el documento
                float* us = &vec[2][static_cast<size_t>(lineas[static_cast<size_t>(i)].seccion) * D];
                for (size_t j = 0; j < D; ++j) us[j] += u[j];
                for (int w = std::max(l0 + 1, i - radio); w <= std::min(l1 - 1, i + radio); ++w) {
                    float* uv = &vec[1][static_cast<size_t>(w) * D];
                    for (size_t j = 0; j < D; ++j) uv[j] += u[j];
                }
            }
        }
        for (int k = 0; k < NIVELES; ++k)
            for (size_t i = 0; i < n_unidades[k]; ++i) {
                double s = 0;
                const float* u = &vec[k][i * D];
                for (size_t j = 0; j < D; ++j) s += static_cast<double>(u[j]) * u[j];
                norma[k][i] = static_cast<float>(std::sqrt(s));
            }
    }
};

// rasgos de todas las líneas para una consulta: F[línea·RASGOS + r]. Devuelve cuántos términos de la consulta conoce
// ¿qué tipo de respuesta pide la consulta? (palabras normalizadas: minúsculas, sin tildes; español e inglés)
inline void tipo_pedido(const std::string& consulta, bool& cifra, bool& nombre) {
    static const char* const CIFRA[] = {"cuanto", "cuanta", "cuantos", "cuantas", "porcentaje", "cifra", "numero", "valor", "tamano", "cantidad", "veces", "ms", "mb", "gb", "kb",
                                        "bytes", "segundos", "minutos", "horas", "tokens", "puntos", "many", "much", "percentage", "percent", "number", "value", "size", "ratio", "seconds", "times"};
    static const char* const NOMBRE[] = {"nombre", "llama", "llaman", "llamado", "llamada", "archivo", "funcion", "variable", "opcion", "comando", "herramienta", "pieza", "formato",
                                         "name", "named", "called", "file", "function", "option", "command", "flag", "tool", "format"};
    cifra = nombre = false;
    cada_palabra(consulta, 0, consulta.size(), false, [&](const std::string& w) {
        for (const char* c : CIFRA) cifra = cifra || w == c;
        for (const char* c : NOMBRE) nombre = nombre || w == c;
    });
}
// el índice (palabras). Las líneas no candidatas quedan a cero.
inline int rasgos(const Indice& I, const std::string& consulta, std::vector<float>& F) {
    const size_t N = I.lineas.size(), S = I.secciones.size(), D = I.docs.size();
    F.assign(N * RASGOS, 0.0f);
    std::vector<float> a0(N), a1(N), s2(S), d3(D), tfv(N, 0.0f), tfs(S, 0.0f), tfd(D, 0.0f);
    std::vector<int> tv, ts, td;
    int conocidas = 0;
    for (int c = 0; c < CANALES; ++c) {
        const Indice::Canal& K = I.canal[c];
        std::unordered_map<int, int> q;
        cada_palabra(consulta, 0, consulta.size(), false, [&](const std::string& w) {
            cada_termino(w, c, I.n, [&](std::string_view t) {
                auto it = K.id.find(std::string(t));
                if (it != K.id.end()) ++q[it->second];
            });
        });
        if (q.empty()) continue;
        double nq = 0;
        for (const auto& [id, v] : q) nq += v;
        (void)nq;
        if (c == 0) conocidas = static_cast<int>(q.size());
        std::fill(a0.begin(), a0.end(), 0.0f), std::fill(a1.begin(), a1.end(), 0.0f), std::fill(s2.begin(), s2.end(), 0.0f), std::fill(d3.begin(), d3.end(), 0.0f);
        // bits por encima del azar de un término presente tf veces en una unidad de ese largo
        auto bits = [](double tf, double pc, double largo, double mu) { return std::log2((tf / pc + mu) / (largo + mu)); };
        for (const auto& [id, qtf] : q) {
            const double pc = K.cf[static_cast<size_t>(id)] / K.total;
            for (const auto& [l, tf] : K.post[static_cast<size_t>(id)]) {
                const Indice::Linea& L = I.lineas[static_cast<size_t>(l)];
                const Indice::Doc& Dc = I.docs[static_cast<size_t>(L.doc)];
                if (L.clase != 4) {
                    a0[static_cast<size_t>(l)] += static_cast<float>(qtf * bits(tf, pc, K.largo[static_cast<size_t>(l)], K.mu[0]));
                    for (int j = std::max(Dc.l0 + 1, l - I.radio); j <= std::min(Dc.l1 - 1, l + I.radio); ++j) {
                        if (tfv[static_cast<size_t>(j)] == 0) tv.push_back(j);
                        tfv[static_cast<size_t>(j)] += tf;
                    }
                    if (tfs[static_cast<size_t>(L.seccion)] == 0) ts.push_back(L.seccion);
                    tfs[static_cast<size_t>(L.seccion)] += tf;
                }
                if (tfd[static_cast<size_t>(L.doc)] == 0) td.push_back(L.doc);
                tfd[static_cast<size_t>(L.doc)] += tf;
            }
            for (int j : tv) a1[static_cast<size_t>(j)] += static_cast<float>(qtf * bits(tfv[static_cast<size_t>(j)], pc, K.largo_ventana[static_cast<size_t>(j)], K.mu[1])), tfv[static_cast<size_t>(j)] = 0;
            for (int j : ts) s2[static_cast<size_t>(j)] += static_cast<float>(qtf * bits(tfs[static_cast<size_t>(j)], pc, K.largo_seccion[static_cast<size_t>(j)], K.mu[2])), tfs[static_cast<size_t>(j)] = 0;
            for (int j : td) d3[static_cast<size_t>(j)] += static_cast<float>(qtf * bits(tfd[static_cast<size_t>(j)], pc, K.largo_doc[static_cast<size_t>(j)], K.mu[3])), tfd[static_cast<size_t>(j)] = 0;
            tv.clear(), ts.clear(), td.clear();
        }
        for (size_t i = 0; i < N; ++i) {
            if (!I.candidata(static_cast<int>(i))) continue;
            const Indice::Linea& L = I.lineas[i];
            float* f = &F[i * RASGOS + static_cast<size_t>(c) * NIVELES];
            f[0] = a0[i], f[1] = a1[i], f[2] = s2[static_cast<size_t>(L.seccion)], f[3] = d3[static_cast<size_t>(L.doc)];
        }
    }
    // canal de sentido: coseno de la consulta con la línea, su ventana, su sección y su documento
    if (I.sentido && I.sentido->dim > 0 && !I.vec[0].empty()) {
        const size_t Dm = static_cast<size_t>(I.sentido->dim);
        std::vector<float> qv(Dm, 0.0f);
        const Indice::Canal& K = I.canal[0];
        bool alguna = false;
        cada_palabra(consulta, 0, consulta.size(), false, [&](const std::string& w) {
            const float* v = I.sentido->de(w);
            if (!v) return;
            auto it = K.id.find(w);
            const double pc = it == K.id.end() ? 0.0 : K.cf[static_cast<size_t>(it->second)] / K.total;
            const float peso = static_cast<float>(Indice::A_SIF / (Indice::A_SIF + pc));
            for (size_t j = 0; j < Dm; ++j) qv[j] += peso * v[j];
            alguna = true;
        });
        double nqv = 0;
        for (float x : qv) nqv += static_cast<double>(x) * x;
        nqv = std::sqrt(nqv);
        if (alguna && nqv > 0) {
            auto coseno = [&](int k, size_t u) {
                const float nu = I.norma[k][u];
                if (nu <= 0) return 0.0f;
                const float* x = &I.vec[k][u * Dm];
                double s = 0;
                for (size_t j = 0; j < Dm; ++j) s += static_cast<double>(qv[j]) * x[j];
                return static_cast<float>(s / (nqv * nu));
            };
            std::vector<float> cs(S), cd(D);
            for (size_t u = 0; u < S; ++u) cs[u] = coseno(2, u);
            for (size_t u = 0; u < D; ++u) cd[u] = coseno(3, u);
            for (size_t i = 0; i < N; ++i) {
                if (!I.candidata(static_cast<int>(i))) continue;
                const Indice::Linea& L = I.lineas[i];
                float* f = &F[i * RASGOS + static_cast<size_t>(CANALES) * NIVELES];
                f[0] = coseno(0, i), f[1] = coseno(1, i), f[2] = cs[static_cast<size_t>(L.seccion)], f[3] = cd[static_cast<size_t>(L.doc)];
            }
        }
    }
    bool pide_cifra = false, pide_nombre = false;  // docs/81
    tipo_pedido(consulta, pide_cifra, pide_nombre);
    for (size_t i = 0; i < N; ++i) {
        if (!I.candidata(static_cast<int>(i))) continue;
        F[i * RASGOS + R_BYTES] = static_cast<float>(std::log2(1.0 + I.lineas[i].bytes));
        F[i * RASGOS + R_TABLA] = I.lineas[i].clase == 2 ? 1.0f : 0.0f;
        if (pide_cifra || pide_nombre) {
            const std::string_view tx = I.texto(static_cast<int>(i));
            bool d = false, id = false;
            for (size_t k = 0; k < tx.size(); ++k) {
                const char c = tx[k];
                d = d || (c >= '0' && c <= '9');
                id = id || c == '`' || (c == '_' && k && std::isalnum(static_cast<unsigned char>(tx[k - 1]))) || (c == '-' && k + 1 < tx.size() && tx[k + 1] == '-');
            }
            F[i * RASGOS + R_CIFRA] = pide_cifra && d ? 1.0f : 0.0f;
            F[i * RASGOS + R_NOMBRE] = pide_nombre && id ? 1.0f : 0.0f;
        }
    }
    return conocidas;
}

// ¿De qué habla la consulta? Fracción de su información (bits = −log2 de la frecuencia de cada palabra en el corpus) que
// aparece JUNTA en la sección que más cubre. Una palabra que el corpus no conoce pesa como la más rara posible y no se
// cubre nunca: un mensaje ajeno a los documentos se queda bajo aunque comparta palabras corrientes. Es una razón, así
// que no depende del largo de la pregunta (la evidencia total sí, y por eso no sirve de puerta: docs/75 §5).
// estado[i] = 1: esa línea no cuenta.
struct Cobertura {
    double palabras = 0, gramas = 0;  // por canal
    int seccion = -1;                 // la que más cubre (canal de palabras)
};
inline Cobertura cobertura(const Indice& I, const std::string& consulta, const std::vector<char>* estado = nullptr) {
    Cobertura R;
    const size_t S = I.secciones.size();
    std::vector<float> acum(S);
    std::vector<int> marca(S);
    for (int c = 0; c < CANALES; ++c) {
        const Indice::Canal& K = I.canal[c];
        std::unordered_map<std::string, int> q;
        cada_palabra(consulta, 0, consulta.size(), false, [&](const std::string& w) { cada_termino(w, c, I.n, [&](std::string_view t) { ++q[std::string(t)]; }); });
        if (q.empty()) continue;
        std::fill(acum.begin(), acum.end(), 0.0f), std::fill(marca.begin(), marca.end(), -1);
        double total = 0;
        int k = 0;
        for (const auto& [t, veces] : q) {
            (void)veces;
            auto it = K.id.find(t);
            const double b = it == K.id.end() ? std::log2(K.total) + 1.0 : -std::log2(K.cf[static_cast<size_t>(it->second)] / K.total);
            total += b;
            if (it != K.id.end())
                for (const auto& [l, tf] : K.post[static_cast<size_t>(it->second)]) {
                    const Indice::Linea& L = I.lineas[static_cast<size_t>(l)];
                    if (L.clase == 4 || (estado && (*estado)[static_cast<size_t>(l)] == 1)) continue;
                    if (marca[static_cast<size_t>(L.seccion)] != k) marca[static_cast<size_t>(L.seccion)] = k, acum[static_cast<size_t>(L.seccion)] += static_cast<float>(b);
                }
            ++k;
        }
        size_t mejor = 0;
        for (size_t s = 1; s < S; ++s)
            if (acum[s] > acum[mejor]) mejor = s;
        const double v = total > 0 && S ? acum[mejor] / total : 0.0;
        if (c == 0) R.palabras = v, R.seccion = S ? static_cast<int>(mejor) : -1;
        else R.gramas = v;
    }
    return R;
}

struct Pesos {
    double w[RASGOS] = {};
    double nada = -1e9;  // logit de una alternativa «nada viene al caso» (más ln del nº de candidatas); −1e9 = sin ella
};
// Los de docs/75: ajustados por máxima verosimilitud con herramientas/rag/rag_banco.cpp sobre las 53 preguntas literales
// de respuesta conocida (75 informes del proyecto) más sus recortes a 3 y a 2 palabras (159 casos), con la evidencia
// obligada a no restar. Las paráfrasis y las preguntas en inglés NO entran en el ajuste: un canal léxico no puede
// encontrarlas, y con ellas dentro el ajuste aprende a apostar por líneas largas (docs/75 §5). El canal de sentido va
// a cero: con la tabla cruda de embeddings del modelo no aportó nada (docs/75 §4).
inline Pesos pesos_por_defecto() {
    Pesos P;
    const double w[RASGOS] = {0.10552763911136304,  0.32196533275638806, 0.29806382807366383, 0.25668481986179287,  // palabras: línea, ventana, sección, documento
                              0.016973387486090976, 0,                   0,                   0.05272924625187983,  // 4-gramas
                              0,                    0,                   0,                   0,                    // sentido
                              0.63499786865311758,  -1.0381118465771768,                                            // log2(bytes), fila de tabla
                              0,                    0};                                                             // docs/81: cifra, nombre
    for (int r = 0; r < RASGOS; ++r) P.w[r] = w[r];
    P.nada = -1e9;  // sin alternativa «nada»: la puerta es la cobertura
    return P;
}
// un archivo de pesos: una cifra por línea (los RASGOS y luego «nada»); '#' abre un comentario
inline bool leer_pesos(const std::string& texto, Pesos& P) {
    std::vector<double> v;
    for (size_t i = 0; i < texto.size();) {
        size_t e = texto.find('\n', i);
        if (e == std::string::npos) e = texto.size();
        size_t a = i;
        while (a < e && (texto[a] == ' ' || texto[a] == '\t')) ++a;
        if (a < e && texto[a] != '#' && texto[a] != '\r') {
            char* fin = nullptr;
            const std::string l = texto.substr(a, e - a);
            const double x = std::strtod(l.c_str(), &fin);
            if (fin == l.c_str() || !std::isfinite(x)) return false;
            v.push_back(x);
        }
        i = e + 1;
    }
    if (v.size() != static_cast<size_t>(RASGOS) + 1) return false;
    for (int r = 0; r < RASGOS; ++r) P.w[r] = v[static_cast<size_t>(r)];
    P.nada = v[static_cast<size_t>(RASGOS)];
    return true;
}

// P(línea | consulta) para todas las líneas y P(nada). estado[i]: 0 normal, 1 fuera de la colección (no cuenta).
inline double posterior(const Indice& I, const std::vector<float>& F, const Pesos& P, const std::vector<char>* estado, std::vector<double>& p) {
    const size_t N = I.lineas.size();
    p.assign(N, 0.0);
    double mx = -std::numeric_limits<double>::infinity();
    size_t nc = 0;
    for (size_t i = 0; i < N; ++i) {
        if (!I.candidata(static_cast<int>(i)) || (estado && (*estado)[i] == 1)) { p[i] = -std::numeric_limits<double>::infinity(); continue; }
        double z = 0;
        const float* f = &F[i * RASGOS];
        for (int r = 0; r < RASGOS; ++r) z += P.w[r] * f[r];
        p[i] = z, mx = std::max(mx, z), ++nc;
    }
    if (!nc) { std::fill(p.begin(), p.end(), 0.0); return 1.0; }
    const double zn = P.nada + std::log(static_cast<double>(nc));
    mx = std::max(mx, zn);
    double suma = std::exp(zn - mx);
    for (size_t i = 0; i < N; ++i)
        if (p[i] != -std::numeric_limits<double>::infinity()) p[i] = std::exp(p[i] - mx), suma += p[i];
        else p[i] = 0;
    for (double& v : p) v /= suma;
    return std::exp(zn - mx) / suma;
}

struct Opciones {
    bool activa = false;         // interruptor: apagada, quien llama sigue con el BM25 de docs/68
    size_t presupuesto = 900;    // bytes del contexto entero (con cabeceras); docs/75: 900 iguala o supera a los 2500 de trozos
    double masa = 1.0;           // parar cuando la masa elegida llegue aquí (1 = no parar por masa)
    double min_cobertura = 0.4865;  // la puerta: no añadir nada si la cobertura no pasa de esto (cuantil conforme: ≤ 20 % de mensajes ajenos pasan)
    double max_nada = 1.0;       // sólo con pesos que traigan la alternativa «nada»: no añadir si P(nada) pasa de esto
    bool condicional = true;     // con esa alternativa: las probabilidades se condicionan a «algo viene al caso», p / (1 − P(nada))
    double s_por_byte = 0.084;   // segundos de lectura por byte (0,3 s por token, 3,6 bytes por token)
    double valor_s = 0;          // > 0: precio. Se deja de añadir cuando la probabilidad por byte no paga la lectura, valiendo la respuesta tantos segundos
    bool mejor_al_final = false; // el grupo con más masa, pegado a lo que venga después del contexto
    double reparto_tabla = 0;    // docs/82: fracción de la masa de una línea que presenta una tabla que pasa a sus filas (0 = no)
};

struct Hallazgo {
    std::string contexto;              // listo para el mensaje (vacío: no se añade nada)
    std::vector<std::string> fuentes;  // archivo:línea–línea
    std::vector<int> lineas;           // las elegidas (índices del índice)
    double masa = 0;                   // probabilidad estimada de que la respuesta esté dentro (si algo viene al caso)
    double cobertura = 0;              // fracción de la información de la consulta que aparece junta en una sección
    double p_nada = 0;                 // con la alternativa «nada» en los pesos: su probabilidad
    double cota = 0;                   // con esos bytes, ninguna elección pasaba de esta masa
    int conocidas = 0;                 // palabras de la consulta que el índice conoce
    const char* paro = "";             // por qué dejó de añadir
};

inline const char* PREAMBULO = "Fragmentos de los documentos que pueden venir al caso (cita el archivo y las líneas si los usas):";

namespace detalle {
inline size_t cifras(int n) { size_t c = 1; while (n >= 10) n /= 10, ++c; return c; }
struct Costes {
    const Indice& I;
    std::vector<char> abierta, puesta;
    std::vector<uint32_t> cab;  // bytes de la cabecera de cada sección (0: sin calcular)
    explicit Costes(const Indice& i) : I(i), abierta(i.secciones.size(), 0), puesta(i.lineas.size(), 0), cab(i.secciones.size(), 0) {}
    size_t linea(int i) const { const auto& L = I.lineas[static_cast<size_t>(i)]; return L.bytes + cifras(L.num) + 3; }  // «num: texto\n»
    size_t cabecera(int sec) {
        if (!cab[static_cast<size_t>(sec)]) {
            const std::string t = I.titulo(sec);
            cab[static_cast<size_t>(sec)] = static_cast<uint32_t>(6 + I.docs[static_cast<size_t>(I.secciones[static_cast<size_t>(sec)].doc)].nombre.size() + (t.empty() ? 0 : 4 + t.size()));
        }
        return cab[static_cast<size_t>(sec)];
    }
    double marginal(int i) {
        const auto& L = I.lineas[static_cast<size_t>(i)];
        if (puesta[static_cast<size_t>(i)]) return 0;
        size_t c = linea(i);
        if (!abierta[static_cast<size_t>(L.seccion)]) c += cabecera(L.seccion);
        if (L.cabecera >= 0 && !puesta[static_cast<size_t>(L.cabecera)]) c += linea(L.cabecera);
        return static_cast<double>(c);
    }
    void anadir(int i) {
        const auto& L = I.lineas[static_cast<size_t>(i)];
        abierta[static_cast<size_t>(L.seccion)] = 1, puesta[static_cast<size_t>(i)] = 1;
        if (L.cabecera >= 0) puesta[static_cast<size_t>(L.cabecera)] = 1;
    }
};
}  // namespace detalle

// La elección para una consulta ya puntuada (p de `posterior`). orden: si no es nulo, recibe las líneas en el orden en
// que entraron (para calibrar el umbral de masa).
inline Hallazgo elegir(const Indice& I, const std::vector<double>& p, double p_nada, const Opciones& O, std::vector<int>* orden = nullptr) {
    Hallazgo H;
    H.p_nada = p_nada;
    if (orden) orden->clear();
    if (p_nada > O.max_nada) { H.paro = "nada viene al caso"; return H; }
    const size_t N = I.lineas.size();
    // las líneas idénticas cuentan una vez: su masa va a la primera
    std::vector<double> valor(N, 0.0), cmin(N, 1.0);
    const double escala = O.condicional && p_nada < 1.0 ? 1.0 / (1.0 - p_nada) : 1.0;
    for (size_t i = 0; i < N; ++i) {
        if (p[i] <= 0) continue;
        const int g = I.lineas[i].gemela;
        valor[g >= 0 && p[static_cast<size_t>(g)] > 0 ? static_cast<size_t>(g) : i] += p[i] * escala;
    }
    // docs/82: una línea que presenta una tabla («Tiempos (ms; …):» y la tabla debajo) suele no llevar la respuesta: la
    // llevan sus filas. Con O.reparto_tabla > 0, esa fracción de su masa pasa a repartirse entre las filas (medido con el
    // modelo real: con 900 bytes entraba el título de la tabla de la GPU y no sus cifras).
    if (O.reparto_tabla > 0)
        for (size_t i = 0; i < N; ++i) {
            if (valor[i] <= 0 || I.lineas[i].clase != 0) continue;
            std::string_view tx = I.texto(static_cast<int>(i));
            while (!tx.empty() && (tx.back() == ' ' || tx.back() == '\r' || tx.back() == '*')) tx.remove_suffix(1);
            if (tx.empty() || tx.back() != ':') continue;
            size_t j = i + 1;
            while (j < N && I.lineas[j].doc == I.lineas[i].doc && I.lineas[j].clase == 3 && I.lineas[j].bytes == 0) ++j;  // líneas en blanco
            std::vector<size_t> filas;
            for (size_t k = j; k < N && I.lineas[k].doc == I.lineas[i].doc && (I.lineas[k].clase == 2 || I.lineas[k].clase == 3) && I.lineas[k].bytes > 0; ++k)
                if (I.lineas[k].clase == 2 && I.lineas[k].cabecera >= 0) filas.push_back(k);  // filas con datos (no la cabecera)
            if (filas.empty()) continue;
            const double pasa = valor[i] * O.reparto_tabla;
            valor[i] -= pasa;
            for (size_t k : filas) valor[k] += pasa / static_cast<double>(filas.size());
        }
    detalle::Costes C(I);
    std::vector<int> cand;
    for (size_t i = 0; i < N; ++i)
        if (valor[i] > 0) cand.push_back(static_cast<int>(i)), cmin[i] = static_cast<double>(C.linea(static_cast<int>(i)));
    const double fijo = static_cast<double>(std::char_traits<char>::length(PREAMBULO)), B = static_cast<double>(O.presupuesto) - fijo;
    const double dmin = O.valor_s > 0 ? O.s_por_byte / O.valor_s : 0;
    double gastado = 0;
    std::vector<char> dentro(N, 0);
    H.paro = "presupuesto";
    for (;;) {
        if (H.masa >= O.masa) { H.paro = "masa"; break; }
        int mejor = -1;
        double dm = 0, cm = 0;
        bool cabia = false;
        for (int i : cand) {
            if (dentro[static_cast<size_t>(i)]) continue;
            const double c = C.marginal(i);
            if (gastado + c > B) continue;
            cabia = true;
            const double d = valor[static_cast<size_t>(i)] / std::max(1.0, c);
            if (mejor < 0 || d > dm) mejor = i, dm = d, cm = c;
        }
        if (mejor < 0) { H.paro = cabia ? "presupuesto" : (cand.empty() ? "sin candidatas" : "presupuesto"); break; }
        if (dm < dmin && !H.lineas.empty()) { H.paro = "precio"; break; }
        if (dm < dmin && H.lineas.empty() && valor[static_cast<size_t>(mejor)] * O.valor_s < cm * O.s_por_byte) { H.paro = "precio"; break; }
        C.anadir(mejor), dentro[static_cast<size_t>(mejor)] = 1;
        H.lineas.push_back(mejor), H.masa += valor[static_cast<size_t>(mejor)], gastado += cm;
        if (orden) orden->push_back(mejor);
    }
    H.cota = std::max(H.masa, ng::piezas::cota_dantzig(valor, cmin, cand, std::max(gastado, 1.0)));
    if (H.lineas.empty()) return H;
    // el texto: por sección (la de más masa primero, o al final), cada línea con su número
    struct Grupo { int sec; double masa; std::vector<int> ls; };
    std::vector<Grupo> gs;
    std::unordered_map<int, size_t> donde;
    std::vector<char> sale(N, 0);
    for (int i : H.lineas) {
        const auto& L = I.lineas[static_cast<size_t>(i)];
        auto [it, nuevo] = donde.try_emplace(L.seccion, gs.size());
        if (nuevo) gs.push_back({L.seccion, 0.0, {}});
        Grupo& g = gs[it->second];
        g.masa += valor[static_cast<size_t>(i)];
        if (L.cabecera >= 0 && !sale[static_cast<size_t>(L.cabecera)]) sale[static_cast<size_t>(L.cabecera)] = 1, g.ls.push_back(L.cabecera);
        if (!sale[static_cast<size_t>(i)]) sale[static_cast<size_t>(i)] = 1, g.ls.push_back(i);
    }
    std::stable_sort(gs.begin(), gs.end(), [&](const Grupo& a, const Grupo& b) { return O.mejor_al_final ? a.masa < b.masa : a.masa > b.masa; });
    H.contexto = PREAMBULO;
    for (Grupo& g : gs) {
        std::sort(g.ls.begin(), g.ls.end());
        const std::string& nombre = I.docs[static_cast<size_t>(I.secciones[static_cast<size_t>(g.sec)].doc)].nombre;
        const std::string t = I.titulo(g.sec);
        H.contexto += "\n### " + nombre + (t.empty() ? "" : " · " + t) + "\n";
        for (int i : g.ls) H.contexto += std::to_string(I.lineas[static_cast<size_t>(i)].num) + ": ", H.contexto += I.texto(i), H.contexto += "\n";
        const int a = I.lineas[static_cast<size_t>(g.ls.front())].num, b = I.lineas[static_cast<size_t>(g.ls.back())].num;
        H.fuentes.push_back(nombre + ":" + std::to_string(a) + (b != a ? "–" + std::to_string(b) : ""));
    }
    return H;
}

// todo junto: rasgos → posterior → elección
inline Hallazgo buscar(const Indice& I, const std::string& consulta, const Pesos& P, const Opciones& O, const std::vector<char>* estado = nullptr) {
    std::vector<float> F;
    std::vector<double> p;
    Hallazgo H;
    const Cobertura C = cobertura(I, consulta, estado);
    H.cobertura = C.palabras;
    if (!(C.palabras > O.min_cobertura)) { H.paro = "nada viene al caso"; return H; }
    const int con = rasgos(I, consulta, F);
    if (!con) { H.paro = "ninguna palabra conocida"; return H; }
    const double pn = posterior(I, F, P, estado, p);
    H = elegir(I, p, pn, O);
    H.conocidas = con, H.cobertura = C.palabras;
    return H;
}

}  // namespace ng::piezas::rec
