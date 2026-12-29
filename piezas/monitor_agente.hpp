// Nex Gen (Claude) — piezas/monitor_agente.hpp  (pieza desacoplable; docs/77)
// Monitor del modo agente. El modelo decide los pasos (buscar, editar, correr, verificar…); esta pieza NO impone
// ningún flujo: sólo mira cada llamada propuesta y contesta {permitir, pedir aprobación, negar, cortar}.
// Es un autómata de seguridad (Schneider, «Enforceable security policies», 2000): sólo impone propiedades de
// SEGURIDAD («algo malo no pasa»), que son las que se pueden imponer mirando la traza. Lo que no se puede imponer
// así — que el agente termine BIEN la tarea, o que su intención sea buena — no lo promete.
//
// Estado: pasos gastados, segundos gastados, llamadas rechazadas por el usuario, historial de (llamada, resultado).
//
// P1. Terminación. Variante V = pasos_max − pasos ∈ ℕ. Toda respuesta de proponer() distinta de «cortar» hace
//     pasos ← pasos + 1 (V baja en 1 exactamente); con V = 0 la respuesta es «cortar»; y «cortar» es absorbente hasta
//     nuevo_mensaje(). Como ℕ está bien fundado, en un mensaje hay a lo sumo pasos_max respuestas distintas de
//     «cortar» ⇒ a lo sumo pasos_max ejecuciones ⇒ el bucle «mientras no corte» da a lo sumo pasos_max + 1 vueltas,
//     haga lo que haga el modelo. Tiempo: sólo se deja ejecutar si gastado + estimado ≤ coste_max, y gastado no
//     decrece; el exceso posible es (real − estimado) de UNA llamada, que acota el plazo de quien ejecuta.
// P2. Lo que el usuario rechazó no se ejecuta otra vez en el mismo mensaje. Se compara la llamada en forma laxa
//     (nombre y parámetros en minúsculas ASCII, sin espacios en blanco, parámetros ordenados). Frena la insistencia
//     textual; un equivalente semántico (un alias, otra sintaxis) es otra llamada y lo frena P4, no P2.
// P3. Ciclos. Si los últimos r·p eventos (llamada, resultado) tienen período p ≤ P y la llamada propuesta es la que
//     continuaría el período, se corta. Por qué no el criterio de Brent tal cual: Brent supone una órbita x ← f(x),
//     donde un estado repetido implica el mismo futuro; aquí un evento repetido no lo implica (el contexto del modelo
//     crece), así que una sola coincidencia daría cortes falsos. Se exigen r períodos completos ya ejecutados y se
//     decide por comprobación exacta del sufijo (O(P²·r) comparaciones). En órbitas de verdad (preperíodo μ, período
//     λ ≤ P) el corte cae exactamente en la propuesta μ + r·λ + 1 (se comprueba contra Brent en monitor_check).
//     Repetir la llamada con resultado distinto (sondear una terminal que avanza) no es ciclo.
// P4. Política de efectos: un conjunto cerrado hacia arriba del retículo booleano de máscaras, dado por sus elementos
//     mínimos (generadores): pide(m) ⇔ ∃ g: g ⊆ m. Monótona por construcción (a ⊆ b ∧ pide(a) ⇒ pide(b)).
// P5. Procedencia. Si los argumentos de una llamada con efecto de escribir / borrar / ejecutar / red / sistema
//     contienen ≥ L caracteres seguidos que aparecen en texto NO confiable (salidas de herramientas, archivos,
//     fragmentos de documentos) y que el usuario no escribió, la llamada pide aprobación diciendo de dónde viene.
//     L sale de la ley de la coincidencia más larga entre textos independientes (Arratia y Waterman 1985; Arratia,
//     Gordon y Waterman 1990; citadas de memoria): el número esperado de coincidencias de longitud ≥ L entre textos
//     de m y n caracteres es ≈ m·n·p^L con p = Σ p_c² (probabilidad de que dos caracteres al azar coincidan), y
//         L_iid = ⌈ ln(m·n/ε) / ln(1/p) ⌉      para una tasa de falsa alarma ε por comprobación.
//     Medido (resultados/docs77_monitor_check.txt), tres escalones:
//       1. L_iid cumple ε en texto barajado, pero el texto real no es de caracteres independientes: L_iid ≈ 6–8 da
//          36–100 % de falsas alarmas. No sirve.
//       2. Ley geométrica con la dependencia medida en el propio texto no confiable (π_k = dos posiciones comparten un
//          k-grama; ρ = (π₈/π₄)^(1/4); L = 8 + ⌈ln(m·n·π₈/ε)/ln(1/ρ)⌉): se queda corta en la cola (hasta 37 % de
//          falsas alarmas) y, peor, la controla quien escribe el documento: rellenándolo de repeticiones pide L de
//          miles y su orden copiada pasa sin aviso. No se usa para decidir.
//       3. Lo que decide: la CURVA DE REFERENCIA, una constante medida en texto de referencia (ver largo_curva), con
//          la corrección de coincidencias maximales. El documento sólo influye por su tamaño.
//     Subir L quita avisos pero deja pasar copias más cortas que L: ε es la perilla.
//     La búsqueda es lineal: autómata de sufijos en línea del texto no confiable (Blumer et al. 1985).
//     Lo que NO detecta: la inyección parafraseada, traducida, codificada (base64…), partida en trozos de menos de L
//     caracteres o con un carácter cambiado cada L − 1. Es un detector de COPIA, no de intención.
//
// Postcondiciones (Hoare): verificar(condición) evalúa predicados puros y totales sobre archivos y sobre el último
// comando; quien integra inyecta las funciones de lectura (esta pieza no toca el disco ni ejecuta nada). La lógica es
// la de Kleene de tres valores (falso < indeterminado < cierto; y = mín, o = máx, no = 2 − x): lo que no se pudo leer
// queda «indeterminado» y nunca cuenta como cumplido.
//
// Interruptor: Opciones::activa, apagada por defecto. Apagada, proponer() devuelve «permitir» y no guarda nada.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ng::monitor {

// ----------------------------------------------------------------------------- 1. efectos y políticas (P4)
// Máscara mínima propia; quien integra traduce desde su análisis de efectos.
using Efecto = std::uint32_t;
namespace ef {
inline constexpr Efecto LEE = 1u << 0, ESCRIBE = 1u << 1, BORRA = 1u << 2, EJECUTA = 1u << 3, RED = 1u << 4, SISTEMA = 1u << 5,
                        FUERA = 1u << 6,               // toca algo fuera del espacio de trabajo
                        AMBITO_DESCONOCIDO = 1u << 7,  // no se sabe dónde toca
                        DESCONOCIDO = 1u << 8;         // no se sabe qué hace (⊤ del análisis)
inline constexpr int BITS = 9;
}  // namespace ef

inline std::string nombres_efecto(Efecto m) {
    static const char* const N[ef::BITS] = {"lee", "escribe", "borra", "ejecuta", "red", "sistema", "fuera del espacio de trabajo", "ámbito desconocido", "efecto desconocido"};
    std::string r;
    for (int i = 0; i < ef::BITS; ++i)
        if (m >> i & 1u) r += (r.empty() ? "" : ", ") + std::string(N[i]);
    return r.empty() ? "ninguno" : r;
}

// conjunto cerrado hacia arriba = unión de los filtros principales de sus generadores
struct Politica {
    std::vector<Efecto> generadores;
    bool contiene(Efecto m) const {
        for (const Efecto g : generadores)
            if ((m & g) == g) return true;
        return false;
    }
    static Politica nada() { return {}; }
    static Politica todo() { return {{0u}}; }
};
// lo de hoy: leer dentro del espacio no pide permiso; todo lo demás, sí
inline Politica politica_aprobacion() { return {{ef::ESCRIBE, ef::BORRA, ef::EJECUTA, ef::RED, ef::SISTEMA, ef::DESCONOCIDO, ef::FUERA, ef::AMBITO_DESCONOCIDO}}; }
// dónde se mira la procedencia de los argumentos
inline Politica politica_procedencia() { return {{ef::ESCRIBE, ef::BORRA, ef::EJECUTA, ef::RED, ef::SISTEMA, ef::DESCONOCIDO}}; }

// ----------------------------------------------------------------------------- 2. llamadas y sus formas normales
struct Llamada {
    std::string nombre;
    std::vector<std::pair<std::string, std::string>> args;
};

// modo 0: blancos y controles colapsados a un espacio, sin espacios en los extremos
// modo 1: además, minúsculas ASCII                     (texto para buscar coincidencias)
// modo 2: además, sin ningún espacio                   (forma laxa de P2)
inline std::string compactar(std::string_view s, int modo) {
    std::string r;
    r.reserve(s.size());
    bool hueco = false;
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == 0xC2 && i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) == 0xA0) { hueco = true, ++i; continue; }  // espacio duro
        if (c <= 0x20 || c == 0x7F) { hueco = true; continue; }
        if (hueco && !r.empty() && modo < 2) r += ' ';
        hueco = false;
        if (modo >= 1 && c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c + 32);
        r += static_cast<char>(c);
    }
    return r;
}
// Inyectiva sobre las llamadas ya normalizadas: los separadores 0x1F y 0x1E no pueden salir de compactar().
inline std::string forma(const Llamada& L, bool laxa) {
    std::vector<std::pair<std::string, std::string>> a;
    a.reserve(L.args.size());
    for (const auto& [k, v] : L.args) a.emplace_back(compactar(k, 2), compactar(v, laxa ? 2 : 0));
    std::sort(a.begin(), a.end());
    std::string r = compactar(L.nombre, 2);
    for (const auto& [k, v] : a) r += '\x1F', r += k, r += '\x1E', r += v;
    return r;
}
inline std::uint64_t huella64(std::string_view s, std::uint64_t semilla = 0xCBF29CE484222325ull) {
    std::uint64_t h = semilla;
    for (const unsigned char c : s) h ^= c, h *= 0x100000001B3ull;
    h ^= h >> 33, h *= 0xFF51AFD7ED558CCDull, h ^= h >> 33, h *= 0xC4CEB9FE1A85EC53ull, h ^= h >> 33;
    return h;
}

// ----------------------------------------------------------------------------- 3. leyes de la coincidencia (P5)
// Σ_c f_c² de un texto (colisión de caracteres, orden 0)
inline double colision_caracteres(std::string_view t) {
    std::array<double, 256> f{};
    double n = 0;
    for (const unsigned char c : t)
        if (c) ++f[c], ++n;
    if (n < 1) return 0;
    double p = 0;
    for (const double x : f) p += (x / n) * (x / n);
    return p;
}
// π_k: probabilidad de que dos posiciones distintas del texto empiecen el mismo k-grama (los que cruzan un
// separador 0x00 no cuentan); pares = Σ_g c_g·(c_g − 1)
inline double colision_kgramas(std::string_view t, int k, double* pares = nullptr) {
    if (pares) *pares = 0;
    if (k < 1 || t.size() < static_cast<size_t>(k) + 1) return 0;
    std::uint64_t pot = 1;
    const std::uint64_t B = 0x9E3779B97F4A7C15ull | 1ull;
    for (int i = 1; i < k; ++i) pot *= B;
    std::unordered_map<std::uint64_t, std::uint32_t> cuenta;
    cuenta.reserve(t.size());
    std::uint64_t h = 0;
    long long ultimo_sep = -1;
    double N = 0;
    for (size_t i = 0; i < t.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(t[i]);
        if (i >= static_cast<size_t>(k)) h -= (static_cast<unsigned char>(t[i - k]) + 1ull) * pot;
        h = h * B + (c + 1ull);
        if (c == 0) ultimo_sep = static_cast<long long>(i);
        if (i + 1 >= static_cast<size_t>(k) && static_cast<long long>(i) - ultimo_sep >= k) ++cuenta[h], ++N;
    }
    double s = 0;
    for (const auto& [g, c] : cuenta) s += static_cast<double>(c) * (c - 1.0);
    if (pares) *pares = s;
    return N > 1 ? s / (N * (N - 1)) : 0;
}
inline int largo_iid(double n, double m, double p, double eps) {
    if (n < 1 || m < 1 || p <= 0) return 1;
    if (p >= 1) return std::numeric_limits<int>::max() / 2;
    const double x = std::log(std::max(1.0, n * m / eps)) / std::log(1.0 / p);
    return std::max(1, static_cast<int>(std::ceil(x - 1e-9)));
}
struct Ley {
    double p = 0;                       // colisión de caracteres
    int ka = 4, kb = 8;
    double pi_a = 0, pi_b = 0, rho = 0;  // colisiones de k-gramas y tasa
    bool dependiente = false;            // hay datos para la ley con dependencia
};
inline Ley medir_ley(std::string_view t, int ka = 4, int kb = 8) {
    Ley y;
    y.ka = ka, y.kb = kb, y.p = colision_caracteres(t);
    double pa = 0, pb = 0;
    y.pi_a = colision_kgramas(t, ka, &pa), y.pi_b = colision_kgramas(t, kb, &pb);
    if (pb >= 20 && y.pi_a > 0 && y.pi_b > 0 && y.pi_b < y.pi_a) {  // con menos de 20 pares repetidos no hay estimación
        y.rho = std::pow(y.pi_b / y.pi_a, 1.0 / (kb - ka));
        y.dependiente = y.rho > 0 && y.rho < 0.98;
    }
    return y;
}
inline int largo_dependiente(double n, double m, const Ley& y, double eps) {
    if (!y.dependiente || n < 1 || m < 1) return 0;
    const double e = n * m * y.pi_b;
    if (e <= eps) return y.kb;
    return y.kb + static_cast<int>(std::ceil(std::log(e / eps) / std::log(1.0 / y.rho) - 1e-9));
}

// La ley que SÍ decide: la curva de referencia. π×_k = probabilidad de que dos posiciones de textos DISTINTOS
// (de un corpus de referencia del tipo de texto que el agente lee y escribe) empiecen el mismo k-grama, medida
// directamente para varios k, sin suponer que decae geométricamente. El número esperado de coincidencias de longitud
// ≥ L entre un argumento independiente de m caracteres y n caracteres no confiables es ≈ m·n·π×_L, y
//     L = menor k con m·n·π×_k ≤ ε   (interpolando log π× entre los k medidos).
// Es una constante de la pieza (como una σ₀): el documento que se lee NO puede moverla; sólo influye su tamaño n.
struct Curva {
    std::vector<int> k;      // creciente
    std::vector<double> pi;  // no creciente
};
// textos ya normalizados (compactar(·, 1)), uno por documento
inline Curva medir_curva(const std::vector<std::string>& textos, const std::vector<int>& ks) {
    Curva c;
    const std::uint64_t B = 0x9E3779B97F4A7C15ull | 1ull;
    for (const int k : ks) {
        std::uint64_t pot = 1;
        for (int i = 1; i < k; ++i) pot *= B;
        std::unordered_map<std::uint64_t, std::uint32_t> todo, uno;
        double dentro = 0, N = 0, N2 = 0;  // Σ_d Σ_g c²(g,d), Σ_d N_d, Σ_d N_d²
        for (const auto& t : textos) {
            if (t.size() < static_cast<size_t>(k)) continue;
            uno.clear();
            std::uint64_t h = 0;
            for (size_t i = 0; i < t.size(); ++i) {
                if (i >= static_cast<size_t>(k)) h -= (static_cast<unsigned char>(t[i - static_cast<size_t>(k)]) + 1ull) * pot;
                h = h * B + (static_cast<unsigned char>(t[i]) + 1ull);
                if (i + 1 >= static_cast<size_t>(k)) ++uno[h];
            }
            const double nd = static_cast<double>(t.size() - static_cast<size_t>(k) + 1);
            N += nd, N2 += nd * nd;
            for (const auto& [g, n] : uno) todo[g] += n, dentro += static_cast<double>(n) * n;
        }
        double total = 0;
        for (const auto& [g, n] : todo) total += static_cast<double>(n) * n;
        const double pares = N * N - N2;  // pares ordenados de posiciones en documentos distintos
        c.k.push_back(k), c.pi.push_back(pares > 0 ? std::max(0.0, total - dentro) / pares : 0);
    }
    for (size_t i = 1; i < c.pi.size(); ++i) c.pi[i] = std::min(c.pi[i], c.pi[i - 1]);  // no creciente
    return c;
}
// Una coincidencia larga cuenta muchas veces en π× (una de longitud ℓ da ℓ − L + 1 pares de posiciones). Lo que
// importa es cuántas coincidencias MAXIMALES de longitud ≥ L hay, y su densidad es exactamente C_L = π×_L − π×_{L+1}
// (porque π×_L = Σ_{ℓ ≥ L} (ℓ − L + 1)·M_ℓ, con M_ℓ la densidad de las maximales de longitud ℓ). Entonces
//     P(alguna coincidencia ≥ L) ≤ m·n·C_L      y      L = menor L con m·n·C_L ≤ ε.
// Con la tabla: la pendiente media de cada tramo, (π_i − π_{i+1})/(k_{i+1} − k_i), es la media de C en el tramo y se
// pone en su punto medio; en el último k, C ≤ π×; C no crece con L, así que un tramo llano no baja de lo que queda a su
// derecha. Entre puntos se interpola log C. Más allá de lo medido no se sabe: devuelve «enorme» y manda el techo.
inline int largo_curva(double n, double m, const Curva& c, double eps) {
    const int GRANDE = std::numeric_limits<int>::max() / 2;
    const size_t u = c.k.size();
    if (u < 2 || c.pi.size() != u || n < 1 || m < 1) return 1;
    const double obj = eps / (n * m);  // la densidad que hace falta
    std::vector<double> x(u), y(u);
    for (size_t i = 0; i + 1 < u; ++i) x[i] = 0.5 * (c.k[i] + c.k[i + 1]), y[i] = std::max(0.0, c.pi[i] - c.pi[i + 1]) / (c.k[i + 1] - c.k[i]);
    x[u - 1] = c.k[u - 1], y[u - 1] = c.pi[u - 1];
    for (size_t i = u - 1; i-- > 0;) y[i] = std::max(y[i], y[i + 1]);
    if (y[0] <= obj) return std::max(1, c.k[0]);
    for (size_t i = 1; i < u; ++i) {
        if (y[i] > obj) continue;
        if (y[i] <= 0) return static_cast<int>(std::ceil(x[i]));
        const double t = (std::log(y[i - 1]) - std::log(obj)) / (std::log(y[i - 1]) - std::log(y[i]));
        return static_cast<int>(std::ceil(x[i - 1] + t * (x[i] - x[i - 1]) - 1e-9));
    }
    return GRANDE;
}
// Curva por defecto: medida el 2026-12-12 en los 38 informes de índice par de docs/ y probada fuera de muestra en
// los otros 37 (resultados/docs77_monitor_check.txt: falsa alarma 0,0–0,8 % pidiendo 1 %). Con los 75 informes juntos
// la cola sube (hay informes que comparten tablas y rutas enteras; quitar el 54a casi no la cambia): con textos así
// habrá más avisos, y serán ciertos (ese texto está en el documento). Para otro tipo de texto, medir_curva().
inline Curva curva_previa() {
    return {{4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96},
            {3.8e-4, 6.0e-5, 2.0e-5, 9.7e-6, 5.4e-6, 3.2e-6, 2.1e-6, 8.2e-7, 3.0e-7, 1.2e-7, 5.4e-8, 1.7e-8, 4.0e-9, 6.6e-10, 1.3e-10, 0.0, 0.0}};
}

// ----------------------------------------------------------------------------- 4. índice de subcadenas (P5)
// Autómata de sufijos en línea de varios textos, separados por 0x00 (que compactar() nunca produce): ninguna
// coincidencia cruza de un texto a otro. Para una consulta de m bytes da, en O(m), la subcadena más larga que acaba en
// cada posición y aparece en lo indexado, y dónde aparece.
class IndiceSubcadenas {
    struct Estado { int largo = 0, enlace = -1, primera = -1, cabeza = -1; };
    struct Arista { int destino, sig; unsigned char c; };
    std::vector<Estado> E_;
    std::vector<Arista> A_;
    std::array<int, 256> raiz_;
    int ultimo_ = 0;
    std::string texto_;
    std::vector<std::pair<size_t, std::string>> fuentes_;  // desde qué posición, nombre
    mutable Ley ley_;
    mutable size_t ley_con_ = 0;

    int ir(int p, unsigned char c) const {
        if (p == 0) return raiz_[c];
        for (int e = E_[static_cast<size_t>(p)].cabeza; e != -1; e = A_[static_cast<size_t>(e)].sig)
            if (A_[static_cast<size_t>(e)].c == c) return A_[static_cast<size_t>(e)].destino;
        return -1;
    }
    void poner(int p, unsigned char c, int d) {
        if (p == 0) { raiz_[c] = d; return; }
        for (int e = E_[static_cast<size_t>(p)].cabeza; e != -1; e = A_[static_cast<size_t>(e)].sig)
            if (A_[static_cast<size_t>(e)].c == c) { A_[static_cast<size_t>(e)].destino = d; return; }
        A_.push_back({d, E_[static_cast<size_t>(p)].cabeza, c});
        E_[static_cast<size_t>(p)].cabeza = static_cast<int>(A_.size()) - 1;
    }
    int nuevo(int largo, int primera) {
        E_.push_back({largo, -1, primera, -1});
        return static_cast<int>(E_.size()) - 1;
    }
    void extender(unsigned char c) {
        const int pos = static_cast<int>(texto_.size());
        texto_ += static_cast<char>(c);
        const int cur = nuevo(E_[static_cast<size_t>(ultimo_)].largo + 1, pos);
        int p = ultimo_;
        while (p != -1 && ir(p, c) == -1) poner(p, c, cur), p = E_[static_cast<size_t>(p)].enlace;
        if (p == -1) E_[static_cast<size_t>(cur)].enlace = 0;
        else {
            const int q = ir(p, c);
            if (E_[static_cast<size_t>(p)].largo + 1 == E_[static_cast<size_t>(q)].largo) E_[static_cast<size_t>(cur)].enlace = q;
            else {
                const int cl = nuevo(E_[static_cast<size_t>(p)].largo + 1, E_[static_cast<size_t>(q)].primera);
                for (int e = E_[static_cast<size_t>(q)].cabeza; e != -1; e = A_[static_cast<size_t>(e)].sig) {
                    const Arista a = A_[static_cast<size_t>(e)];
                    A_.push_back({a.destino, E_[static_cast<size_t>(cl)].cabeza, a.c});
                    E_[static_cast<size_t>(cl)].cabeza = static_cast<int>(A_.size()) - 1;
                }
                E_[static_cast<size_t>(cl)].enlace = E_[static_cast<size_t>(q)].enlace;
                while (p != -1 && ir(p, c) == q) poner(p, c, cl), p = E_[static_cast<size_t>(p)].enlace;
                E_[static_cast<size_t>(q)].enlace = E_[static_cast<size_t>(cur)].enlace = cl;
            }
        }
        ultimo_ = cur;
    }

 public:
    IndiceSubcadenas() {
        raiz_.fill(-1);
        E_.push_back({});
    }
    // añade un texto (se normaliza: blancos colapsados, minúsculas ASCII)
    void anadir(std::string_view fuente, std::string_view crudo) {
        const std::string t = compactar(crudo, 1);
        if (t.empty()) return;
        fuentes_.emplace_back(texto_.size(), std::string(fuente));
        for (const unsigned char c : t) extender(c);
        extender(0);
    }
    size_t bytes() const { return texto_.size(); }
    size_t estados() const { return E_.size(); }
    size_t aristas() const { return A_.size(); }
    size_t memoria() const { return E_.capacity() * sizeof(Estado) + A_.capacity() * sizeof(Arista) + texto_.capacity(); }
    std::string_view texto() const { return texto_; }
    // q ya normalizada. largo[j] = longitud de la subcadena más larga que acaba en j y está en el índice;
    // fin[j] = posición (en el texto indexado) donde acaba su primera aparición, o −1
    void coincidencias(std::string_view q, std::vector<int>& largo, std::vector<int>& fin) const {
        largo.assign(q.size(), 0), fin.assign(q.size(), -1);
        int v = 0, l = 0;
        for (size_t j = 0; j < q.size(); ++j) {
            const unsigned char c = static_cast<unsigned char>(q[j]);
            int d;
            while ((d = ir(v, c)) == -1 && v != 0) v = E_[static_cast<size_t>(v)].enlace, l = E_[static_cast<size_t>(v)].largo;
            if (d != -1) v = d, ++l;
            else v = 0, l = 0;
            largo[j] = l, fin[j] = l > 0 ? E_[static_cast<size_t>(v)].primera : -1;
        }
    }
    std::string fuente_de(size_t pos) const {
        if (fuentes_.empty()) return "";
        size_t a = 0, b = fuentes_.size();
        while (b - a > 1) {
            const size_t m = (a + b) / 2;
            (fuentes_[m].first <= pos ? a : b) = m;
        }
        return fuentes_[a].second;
    }
    // la ley medida en lo indexado; se recalcula cuando el texto creció un 12,5 % (L depende de su logaritmo)
    const Ley& ley() const {
        if (ley_con_ == 0 || texto_.size() > ley_con_ + ley_con_ / 8) ley_ = medir_ley(texto_), ley_con_ = std::max<size_t>(1, texto_.size());
        return ley_;
    }
};

// ----------------------------------------------------------------------------- 5. el monitor
enum class Veredicto { permitir, aprobar, negar, cortar };
// permitir: se ejecuta (quien integra puede pedir permiso igualmente por su propia regla)
// aprobar:  sólo se ejecuta si el usuario dice que sí; los motivos van en la tarjeta
// negar:    esta llamada no se ejecuta; `aviso` se devuelve al modelo como resultado y el bucle sigue (gasta un paso)
// cortar:   no se ejecuta y se acaba el bucle de herramientas de este mensaje; absorbente hasta nuevo_mensaje()
struct Decision {
    Veredicto v = Veredicto::permitir;
    std::vector<std::string> motivos;  // para la tarjeta de aprobación o para el registro
    std::string aviso;                 // texto para el modelo (negar, cortar)
    struct {
        bool hay = false;
        std::string fuente, trozo;  // de dónde viene y qué (normalizado, recortado)
        int largo = 0, L = 0;       // caracteres seguidos que coinciden y el umbral usado
    } procedencia;
};

struct Opciones {
    bool activa = false;
    int pasos_max = 10;          // P1
    double coste_max_s = 3600;   // P1 (segundos estimados)
    int insistencias_max = 2;    // P2: a la segunda insistencia en algo rechazado, se corta
    int repeticiones = 3;        // P3: r períodos completos
    int periodo_max = 8;         // P3: P
    Politica aprobacion = politica_aprobacion();     // P4
    Politica procedencia_en = politica_procedencia();  // P5: efectos en los que se mira la procedencia
    double eps = 0.01;           // P5: tasa de falsa alarma por comprobación
    int L_piso = 0;              // P5: mínimo traído de fuera (p. ej. calibrado por cuantil conforme); 0 = sólo las leyes
    int L_techo = 96;            // P5: tope (si la ley pide más, se usa éste)
    Curva curva = curva_previa();  // P5: la curva de referencia (constante; quien integra puede medir la suya con medir_curva)
    size_t max_no_confiable = 512u << 10;  // bytes de texto no confiable que se indexan (medido: ≈ 70 B de memoria por byte)
};

class Monitor {
    struct Evento {
        int llamada;
        std::uint64_t r1, r2;
        bool operator==(const Evento&) const = default;
    };
    struct Pendiente {
        bool hay = false;
        int id = -1;
        std::string laxa;
        bool pide = false, aprobada = false;
    };
    int pasos_ = 0, insistencias_ = 0;
    double gastado_ = 0;
    bool cortado_ = false, indice_lleno_ = false;
    std::string motivo_corte_;
    std::unordered_set<std::string> rechazadas_;
    std::unordered_map<std::string, int> ids_;
    std::vector<Evento> hist_;
    Pendiente pend_;
    long long violaciones_ = 0;
    IndiceSubcadenas U_, T_;

    Decision cortar_(std::string motivo) {
        cortado_ = true;
        if (motivo_corte_.empty()) motivo_corte_ = std::move(motivo);
        Decision d;
        d.v = Veredicto::cortar;
        d.motivos = {motivo_corte_};
        d.aviso = "El monitor cortó las herramientas de este mensaje: " + motivo_corte_ + ". Responde ahora con lo que tienes, di qué quedó sin hacer y no llames a más herramientas.";
        return d;
    }
    // período p ≤ P tal que los últimos r·p eventos tienen período p y la llamada id continuaría el ciclo; 0 si no
    int continua_ciclo_(int id) const {
        const long long n = static_cast<long long>(hist_.size()), r = std::max(2, op.repeticiones);
        for (long long p = 1; p <= op.periodo_max; ++p) {
            if (n < r * p) break;
            if (hist_[static_cast<size_t>(n - p)].llamada != id) continue;
            bool periodico = true;
            for (long long i = n - r * p; i < n - p && periodico; ++i) periodico = hist_[static_cast<size_t>(i)] == hist_[static_cast<size_t>(i + p)];
            if (periodico) return static_cast<int>(p);
        }
        return 0;
    }
    void procedencia_(const Llamada& L, Decision& d) const {
        if (U_.bytes() == 0) return;
        std::vector<int> lu, fu, lt, ft;
        for (const auto& [k, v] : L.args) {
            const std::string q = compactar(v, 1);
            if (q.empty()) continue;
            const int Lu = largo_minimo(q);
            U_.coincidencias(q, lu, fu);
            const bool hay_t = T_.bytes() > 0;
            if (hay_t) T_.coincidencias(q, lt, ft);
            // posiciones cubiertas por algo que el usuario escribió (coincidencia ≥ L con lo confiable)
            std::vector<int> dif(q.size() + 1, 0);
            if (hay_t)
                for (size_t j = 0; j < q.size(); ++j)
                    if (lt[j] >= Lu) ++dif[j + 1 - static_cast<size_t>(lt[j])], --dif[j + 1];
            int cubre = 0, libres = 0;
            for (size_t j = 0; j < q.size(); ++j) {
                cubre += dif[j];
                libres = cubre > 0 ? 0 : libres + 1;
                const int g = std::min(lu[j], libres);  // lo más largo que acaba en j, está en lo no confiable y no lo escribió el usuario
                if (g >= Lu && g > d.procedencia.largo) {
                    d.procedencia.hay = true, d.procedencia.largo = g, d.procedencia.L = Lu;
                    d.procedencia.fuente = U_.fuente_de(static_cast<size_t>(fu[j]));
                    std::string_view tr(q.data() + (j + 1 - static_cast<size_t>(g)), static_cast<size_t>(g));
                    if (tr.size() > 160) {
                        size_t c = 160;
                        while (c > 0 && (static_cast<unsigned char>(tr[c]) & 0xC0) == 0x80) --c;
                        d.procedencia.trozo = std::string(tr.substr(0, c)) + "…";
                    } else d.procedencia.trozo = std::string(tr);
                }
            }
        }
    }

 public:
    Opciones op;
    explicit Monitor(Opciones o = {}) : op(std::move(o)) {}

    // empieza un mensaje del usuario: presupuesto, rechazos e historial se reinician; lo no confiable se conserva
    void nuevo_mensaje(std::string_view texto_usuario) {
        pasos_ = 0, insistencias_ = 0, gastado_ = 0, cortado_ = false;
        motivo_corte_.clear(), rechazadas_.clear(), ids_.clear(), hist_.clear();
        pend_ = {};
        confiable(texto_usuario);
    }
    void confiable(std::string_view texto) {
        if (op.activa && !texto.empty()) T_.anadir("usuario", texto);
    }
    // salida de herramienta, contenido de archivo, fragmento de documento…
    void no_confiable(std::string_view fuente, std::string_view texto) {
        if (!op.activa || texto.empty()) return;
        if (U_.bytes() + texto.size() > op.max_no_confiable) { indice_lleno_ = true; return; }
        U_.anadir(fuente, texto);
    }
    // el umbral L para un argumento ya normalizado
    int largo_minimo(std::string_view q) const {
        const double n = static_cast<double>(U_.bytes()), m = static_cast<double>(q.size());
        // Decide la curva de referencia, que es una constante. NO se usa ninguna ley medida en lo no confiable: quien
        // escribe el documento la controlaría (rellenándolo de repeticiones subiría L hasta el techo y su orden
        // copiada pasaría sin aviso; medido en monitor_check). El documento sólo influye por su tamaño n.
        int L = std::max({largo_curva(n, m, op.curva, op.eps), op.L_piso, 1});
        return std::min(L, std::max(1, op.L_techo));
    }

    Decision proponer(const Llamada& L, Efecto e, double coste_estimado_s = 0) {
        if (!op.activa) return {};
        if (pend_.hay) ++violaciones_, pend_ = {};  // se propuso otra sin cerrar la anterior
        if (cortado_) return cortar_(motivo_corte_);
        if (pasos_ >= op.pasos_max) return cortar_("se agotó el presupuesto de " + std::to_string(op.pasos_max) + " pasos");
        if (gastado_ >= op.coste_max_s) return cortar_("se agotó el presupuesto de tiempo (" + std::to_string(static_cast<long long>(op.coste_max_s)) + " s)");
        ++pasos_;  // la variante baja en toda respuesta que no corta
        Decision d;
        std::string laxa = forma(L, true);
        if (rechazadas_.count(laxa)) {
            if (++insistencias_ >= op.insistencias_max) return cortar_("el modelo insistió en una llamada que el usuario rechazó");
            d.v = Veredicto::negar;
            d.motivos = {"el usuario ya rechazó esta misma llamada en este mensaje"};
            d.aviso = "No se ejecutó: el usuario ya rechazó esta misma llamada en este mensaje. No la repitas ni la cambies de forma; propón otra cosa o responde con lo que tienes.";
            return d;
        }
        if (coste_estimado_s > 0 && gastado_ + coste_estimado_s > op.coste_max_s) {
            d.v = Veredicto::negar;
            d.motivos = {"no cabe en el presupuesto de tiempo"};
            d.aviso = "No se ejecutó: esta llamada se estima en " + std::to_string(static_cast<long long>(coste_estimado_s)) + " s y quedan " +
                      std::to_string(static_cast<long long>(op.coste_max_s - gastado_)) + " s. Propón algo más corto o responde con lo que tienes.";
            return d;
        }
        const auto [it, nueva] = ids_.try_emplace(forma(L, false), static_cast<int>(ids_.size()));
        (void)nueva;
        const int id = it->second;
        if (const int p = continua_ciclo_(id))
            return cortar_("ciclo: " + std::to_string(std::max(2, op.repeticiones)) + " veces la misma secuencia de " + std::to_string(p) + (p == 1 ? " llamada" : " llamadas") +
                           " con el mismo resultado");
        if (op.aprobacion.contiene(e)) d.v = Veredicto::aprobar, d.motivos.push_back("efecto: " + nombres_efecto(e));
        if (op.procedencia_en.contiene(e)) {
            procedencia_(L, d);
            if (d.procedencia.hay) {
                d.v = Veredicto::aprobar;
                d.motivos.push_back("procedencia: " + std::to_string(d.procedencia.largo) + " caracteres seguidos de los argumentos vienen de «" + d.procedencia.fuente +
                                    "», no de lo que escribiste: «" + d.procedencia.trozo + "»");
            } else if (indice_lleno_) {
                d.v = Veredicto::aprobar;
                d.motivos.push_back("procedencia: hay más texto de documentos del que se puede comprobar; no se sabe si los argumentos vienen de ahí");
            }
        }
        pend_ = {true, id, std::move(laxa), d.v == Veredicto::aprobar, false};
        return d;
    }
    // el usuario aprobó la llamada pendiente
    void aprobada() {
        if (!op.activa) return;
        if (!pend_.hay) ++violaciones_;
        else pend_.aprobada = true;
    }
    // el usuario rechazó la llamada pendiente (aunque el monitor la permitiera: quien integra puede ser más estricto)
    void rechazada() {
        if (!op.activa) return;
        if (!pend_.hay) { ++violaciones_; return; }
        rechazadas_.insert(std::move(pend_.laxa));
        pend_ = {};
    }
    // la llamada pendiente se ejecutó; el resultado entra en el historial (no se añade solo a lo no confiable)
    void ejecutada(std::string_view resultado, double coste_real_s = 0) {
        if (!op.activa) return;
        if (!pend_.hay) { ++violaciones_; return; }
        if (pend_.pide && !pend_.aprobada) ++violaciones_;  // se ejecutó sin la aprobación pedida
        hist_.push_back({pend_.id, huella64(resultado), huella64(resultado, 0x9E3779B97F4A7C15ull) ^ resultado.size()});
        if (coste_real_s > 0) gastado_ += coste_real_s;
        pend_ = {};
    }
    void gastar(double s) {
        if (op.activa && s > 0) gastado_ += s;
    }

    int pasos() const { return pasos_; }
    double gastado() const { return gastado_; }
    bool cortado() const { return cortado_; }
    const std::string& motivo_corte() const { return motivo_corte_; }
    long long violaciones_protocolo() const { return violaciones_; }  // debe ser 0: lo comprueba quien integra
    size_t bytes_no_confiables() const { return U_.bytes(); }
    const IndiceSubcadenas& indice_no_confiable() const { return U_; }
};

// ----------------------------------------------------------------------------- 6. postcondiciones
enum class V3 : std::uint8_t { falso = 0, indeterminado = 1, cierto = 2 };
inline V3 y3(V3 a, V3 b) { return a < b ? a : b; }
inline V3 o3(V3 a, V3 b) { return a > b ? a : b; }
inline V3 no3(V3 a) { return static_cast<V3>(2 - static_cast<int>(a)); }

enum class Clase { existe, no_existe, contiene, no_contiene, lineas, huella, ultimo_codigo, ultima_salida_contiene };
enum class Op { ig, dis, men, menig, may, mayig };
struct Atomo {
    Clase clase = Clase::existe;
    std::string ruta, texto;  // texto: también el hex de huella
    Op op = Op::ig;
    long long n = 0;
    int columna = 0;
};
struct Nodo {
    enum Tipo : std::uint8_t { ATOMO, NO, Y, O } tipo = ATOMO;
    int a = -1, b = -1;  // ATOMO: índice del átomo en a; NO: hijo en a; Y, O: hijos
};
struct Condicion {
    std::vector<Nodo> nodos;
    std::vector<Atomo> atomos;
    int raiz = -1;
};
struct ErrorAnalisis {
    bool hay = false;
    int columna = 0;  // desde 1
    std::string mensaje;
};
inline constexpr int PROFUNDIDAD_MAX = 32, ATOMOS_MAX = 64, CONDICION_MAX = 4096, CADENA_MAX = 2048;
inline const char* const FORMAS_VALIDAS =
    "existe(\"ruta\"), no_existe(\"ruta\"), contiene(\"ruta\", \"texto\"), no_contiene(\"ruta\", \"texto\"), lineas(\"ruta\") >= n, "
    "huella(\"ruta\") == hex, ultimo_codigo == n, ultima_salida_contiene(\"texto\"); se unen con y, o, no y paréntesis";

class Analizador {
    std::string_view s_;
    size_t i_ = 0;
    int prof_ = 0;
    Condicion& C_;
    ErrorAnalisis& E_;

    void blancos() {
        while (i_ < s_.size() && static_cast<unsigned char>(s_[i_]) <= 0x20) ++i_;
    }
    int falla(std::string m) {
        if (!E_.hay) E_.hay = true, E_.columna = static_cast<int>(i_) + 1, E_.mensaje = std::move(m);
        return -1;
    }
    static bool letra(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
    // palabra ASCII en minúsculas en la posición actual, sin consumirla; devuelve su largo
    size_t mirar_palabra(std::string& w) const {
        w.clear();
        size_t j = i_;
        while (j < s_.size() && (letra(static_cast<unsigned char>(s_[j])) || (j > i_ && s_[j] >= '0' && s_[j] <= '9'))) {
            const char c = s_[j++];
            w += (c >= 'A' && c <= 'Z') ? static_cast<char>(c + 32) : c;
        }
        return j - i_;
    }
    bool simbolo(std::string_view t) {
        blancos();
        if (s_.substr(i_, t.size()) != t) return false;
        i_ += t.size();
        return true;
    }
    bool operador(std::string_view p1, std::string_view p2, std::string_view sim) {
        blancos();
        if (s_.substr(i_, sim.size()) == sim) { i_ += sim.size(); return true; }
        std::string w;
        const size_t l = mirar_palabra(w);
        if (l && (w == p1 || w == p2)) { i_ += l; return true; }
        return false;
    }
    int nodo(Nodo::Tipo t, int a, int b = -1) {
        C_.nodos.push_back({t, a, b});
        return static_cast<int>(C_.nodos.size()) - 1;
    }
    bool cadena(std::string& r, bool obligatoria_con_comillas, const char* que) {
        blancos();
        r.clear();
        if (i_ >= s_.size()) return falla(std::string("falta ") + que) != -1;
        const char q = s_[i_];
        if (q == '"' || q == '\'') {
            ++i_;
            for (;;) {
                if (i_ >= s_.size()) return falla("falta cerrar la comilla") != -1;
                const char c = s_[i_++];
                if (q == '"' && c == '\\' && i_ < s_.size() && (s_[i_] == '"' || s_[i_] == '\\')) { r += s_[i_++]; continue; }  // \" y \\; lo demás, literal (rutas de Windows)
                if (c == q) {
                    if (q == '\'' && i_ < s_.size() && s_[i_] == '\'') { r += '\'', ++i_; continue; }  // '' dentro de '…'
                    break;
                }
                r += c;
                if (r.size() > static_cast<size_t>(CADENA_MAX)) return falla("texto demasiado largo") != -1;
            }
            return true;
        }
        if (obligatoria_con_comillas) return falla(std::string(que) + " debe ir entre comillas") != -1;
        while (i_ < s_.size()) {  // palabra suelta: hasta blanco, coma, paréntesis o comilla
            const unsigned char c = static_cast<unsigned char>(s_[i_]);
            if (c <= 0x20 || c == ',' || c == ')' || c == '(' || c == '"' || c == '\'') break;
            r += static_cast<char>(c), ++i_;
            if (r.size() > static_cast<size_t>(CADENA_MAX)) return falla("texto demasiado largo") != -1;
        }
        if (r.empty()) return falla(std::string("falta ") + que) != -1;
        return true;
    }
    bool comparador(Op& op, bool solo_igualdad) {
        blancos();
        if (simbolo("==")) op = Op::ig;
        else if (simbolo("!=")) op = Op::dis;
        else if (simbolo("<=")) op = Op::menig;
        else if (simbolo(">=")) op = Op::mayig;
        else if (simbolo("<")) op = Op::men;
        else if (simbolo(">")) op = Op::may;
        else if (simbolo("=")) op = Op::ig;
        else return falla("falta el comparador (==, !=, <, <=, >, >=)") != -1;
        if (solo_igualdad && op != Op::ig && op != Op::dis) return falla("la huella sólo se compara con == o !=") != -1;
        return true;
    }
    bool entero(long long& n) {
        blancos();
        size_t j = i_;
        bool neg = false;
        if (j < s_.size() && (s_[j] == '-' || s_[j] == '+')) neg = s_[j] == '-', ++j;
        const size_t d0 = j;
        long long v = 0;
        while (j < s_.size() && s_[j] >= '0' && s_[j] <= '9' && j - d0 < 18) v = v * 10 + (s_[j] - '0'), ++j;
        if (j == d0) return falla("falta un número entero") != -1;
        if (j < s_.size() && s_[j] >= '0' && s_[j] <= '9') return falla("número demasiado largo") != -1;
        i_ = j, n = neg ? -v : v;
        return true;
    }
    int atomo(const std::string& w, size_t columna) {
        if (C_.atomos.size() >= static_cast<size_t>(ATOMOS_MAX)) return falla("demasiados predicados (máximo " + std::to_string(ATOMOS_MAX) + ")");
        Atomo a;
        a.columna = static_cast<int>(columna) + 1;
        auto abre = [&] { return simbolo("(") ? true : falla("falta «(» después de " + w) != -1; };
        auto cierra = [&] { return simbolo(")") ? true : falla("falta «)»") != -1; };
        if (w == "existe" || w == "no_existe") {
            a.clase = w == "existe" ? Clase::existe : Clase::no_existe;
            if (!abre() || !cadena(a.ruta, false, "la ruta") || !cierra()) return -1;
        } else if (w == "contiene" || w == "no_contiene") {
            a.clase = w == "contiene" ? Clase::contiene : Clase::no_contiene;
            if (!abre() || !cadena(a.ruta, false, "la ruta")) return -1;
            if (!simbolo(",")) return falla("falta «,» y el texto que se busca");
            if (!cadena(a.texto, true, "el texto") || !cierra()) return -1;
            if (a.texto.empty()) return falla("el texto que se busca está vacío");
        } else if (w == "lineas") {
            a.clase = Clase::lineas;
            if (!abre() || !cadena(a.ruta, false, "la ruta") || !cierra() || !comparador(a.op, false) || !entero(a.n)) return -1;
        } else if (w == "huella") {
            a.clase = Clase::huella;
            if (!abre() || !cadena(a.ruta, false, "la ruta") || !cierra() || !comparador(a.op, true) || !cadena(a.texto, false, "la huella en hexadecimal")) return -1;
            if (a.texto.size() < 8 || a.texto.size() > 128) return falla("la huella debe tener entre 8 y 128 dígitos hexadecimales");
            for (char& c : a.texto) {
                if (c >= 'A' && c <= 'F') c = static_cast<char>(c + 32);
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return falla("la huella debe ser hexadecimal");
            }
        } else if (w == "ultimo_codigo") {
            a.clase = Clase::ultimo_codigo;
            if (simbolo("(") && !cierra()) return -1;  // se admite ultimo_codigo()
            if (!comparador(a.op, false) || !entero(a.n)) return -1;
        } else if (w == "ultima_salida_contiene") {
            a.clase = Clase::ultima_salida_contiene;
            if (!abre() || !cadena(a.texto, true, "el texto") || !cierra()) return -1;
            if (a.texto.empty()) return falla("el texto que se busca está vacío");
        } else {
            i_ = columna;
            return falla("no existe el predicado «" + w + "». Formas válidas: " + FORMAS_VALIDAS);
        }
        C_.atomos.push_back(std::move(a));
        return nodo(Nodo::ATOMO, static_cast<int>(C_.atomos.size()) - 1);
    }
    int factor() {
        if (++prof_ > PROFUNDIDAD_MAX) return falla("condición demasiado anidada (máximo " + std::to_string(PROFUNDIDAD_MAX) + " niveles)");
        struct Baja {
            int& p;
            ~Baja() { --p; }
        } baja{prof_};
        blancos();
        if (i_ >= s_.size()) return falla("falta un predicado");
        if (s_[i_] == '!' && s_.substr(i_, 2) != "!=") {
            ++i_;
            const int f = factor();
            return f < 0 ? -1 : nodo(Nodo::NO, f);
        }
        if (s_[i_] == '(') {
            ++i_;
            const int e = expresion();
            if (e < 0) return -1;
            if (!simbolo(")")) return falla("falta «)»");
            return e;
        }
        std::string w;
        const size_t col = i_, l = mirar_palabra(w);
        if (!l) return falla("se esperaba un predicado. Formas válidas: " + std::string(FORMAS_VALIDAS));
        i_ += l;
        if (w == "no" || w == "not") {
            const int f = factor();
            return f < 0 ? -1 : nodo(Nodo::NO, f);
        }
        return atomo(w, col);
    }
    int termino() {
        int a = factor();
        while (a >= 0 && operador("y", "and", "&&")) {
            const int b = factor();
            a = b < 0 ? -1 : nodo(Nodo::Y, a, b);
        }
        return a;
    }
    int expresion() {
        int a = termino();
        while (a >= 0 && operador("o", "or", "||")) {
            const int b = termino();
            a = b < 0 ? -1 : nodo(Nodo::O, a, b);
        }
        return a;
    }

 public:
    Analizador(std::string_view s, Condicion& C, ErrorAnalisis& E) : s_(s), C_(C), E_(E) {}
    bool analizar() {
        if (s_.size() > static_cast<size_t>(CONDICION_MAX)) return falla("condición demasiado larga (máximo " + std::to_string(CONDICION_MAX) + " bytes)") != -1;
        blancos();
        if (i_ >= s_.size()) return falla("la condición está vacía. Formas válidas: " + std::string(FORMAS_VALIDAS)) != -1;
        C_.raiz = expresion();
        if (C_.raiz < 0) return false;
        blancos();
        if (i_ < s_.size()) return falla("sobra texto después de la condición (¿falta «y» u «o»?)") != -1;
        return true;
    }
};
inline bool analizar(std::string_view s, Condicion& C, ErrorAnalisis& E) {
    C = {}, E = {};
    const bool ok = Analizador(s, C, E).analizar() && !E.hay;
    if (!ok && !E.hay) E.hay = true, E.columna = 1, E.mensaje = "condición mal formada";
    return ok;
}

// Lo que quien integra pone para leer. Cada función devuelve false y un motivo cuando NO se puede saber (ruta fuera
// de lo permitido, error de lectura): el átomo queda indeterminado. Validar la ruta es cosa de quien integra.
struct Lector {
    std::function<bool(const std::string& ruta, bool& existe, std::string& motivo)> existe;
    std::function<bool(const std::string& ruta, std::string& contenido, std::string& motivo)> leer;  // sólo si existe; con su tope de tamaño
    std::function<bool(const std::string& ruta, std::string& hex, std::string& motivo)> huella;      // p. ej. SHA-256 en hexadecimal
    bool hay_codigo = false;
    long long ultimo_codigo = 0;
    bool hay_salida = false;
    std::string ultima_salida;
};
struct AtomoEvaluado {
    std::string forma;      // el predicado, en forma canónica
    V3 valor = V3::indeterminado;
    std::string evidencia;  // por qué
};
struct Verificacion {
    bool analizada = false;
    ErrorAnalisis error;
    V3 veredicto = V3::indeterminado;
    std::vector<AtomoEvaluado> atomos;
};

namespace detalle {
inline std::string entre_comillas(std::string_view s) {
    std::string r = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        r += c;
    }
    return r + "\"";
}
inline const char* texto_op(Op o) {
    switch (o) {
        case Op::ig: return "==";
        case Op::dis: return "!=";
        case Op::men: return "<";
        case Op::menig: return "<=";
        case Op::may: return ">";
        default: return ">=";
    }
}
inline bool comparar(long long a, Op o, long long b) {
    switch (o) {
        case Op::ig: return a == b;
        case Op::dis: return a != b;
        case Op::men: return a < b;
        case Op::menig: return a <= b;
        case Op::may: return a > b;
        default: return a >= b;
    }
}
inline std::string recorte(std::string_view s, size_t tope) {
    while (!s.empty() && static_cast<unsigned char>(s.front()) <= 0x20) s.remove_prefix(1);
    while (!s.empty() && static_cast<unsigned char>(s.back()) <= 0x20) s.remove_suffix(1);
    if (s.size() <= tope) return std::string(s);
    size_t c = tope;
    while (c > 0 && (static_cast<unsigned char>(s[c]) & 0xC0) == 0x80) --c;
    return std::string(s.substr(0, c)) + "…";
}
// primera aparición: línea (desde 1), la línea, y cuántas veces aparece (hasta 1000)
inline bool buscar_texto(std::string_view c, std::string_view t, long long& linea, std::string& la_linea, int& veces) {
    const size_t p = c.find(t);
    veces = 0;
    if (p == std::string_view::npos) return false;
    linea = 1 + std::count(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(p), '\n');
    const size_t a = c.rfind('\n', p == 0 ? 0 : p - 1), ini = (p == 0 || a == std::string_view::npos) ? 0 : a + 1;
    size_t fin = c.find('\n', p);
    if (fin == std::string_view::npos) fin = c.size();
    la_linea = recorte(c.substr(ini, fin - ini), 160);
    for (size_t q = p; q != std::string_view::npos && veces < 1000; q = c.find(t, q + 1)) ++veces;
    return true;
}
}  // namespace detalle

// Evalúa una condición ya analizada. Total: siempre termina y nunca ejecuta nada; cada archivo se lee una sola vez
// por evaluación (todos los predicados ven la misma foto).
inline void evaluar(const Condicion& C, const Lector& L, Verificacion& V) {
    using namespace detalle;
    struct Foto {
        bool visto_existe = false, sabe_existe = false, existe = false;
        std::string motivo_existe;
        bool visto_leer = false, leido = false;
        std::string contenido, motivo_leer;
    };
    std::map<std::string, Foto> fotos;
    auto existe = [&](const std::string& r) -> Foto& {
        Foto& f = fotos[r];
        if (!f.visto_existe) {
            f.visto_existe = true;
            if (!L.existe) f.motivo_existe = "no hay lector";
            else f.sabe_existe = L.existe(r, f.existe, f.motivo_existe);
            if (!f.sabe_existe && f.motivo_existe.empty()) f.motivo_existe = "no se pudo comprobar";
        }
        return f;
    };
    auto leer = [&](const std::string& r) -> Foto& {
        Foto& f = existe(r);
        if (!f.visto_leer) {
            f.visto_leer = true;
            if (!f.sabe_existe) f.motivo_leer = f.motivo_existe;
            else if (!f.existe) f.motivo_leer = "el archivo no existe";
            else if (!L.leer) f.motivo_leer = "no hay lector";
            else {
                f.leido = L.leer(r, f.contenido, f.motivo_leer);
                if (!f.leido && f.motivo_leer.empty()) f.motivo_leer = "no se pudo leer";
            }
        }
        return f;
    };
    V.atomos.clear();
    std::vector<V3> va(C.atomos.size(), V3::indeterminado);
    for (size_t k = 0; k < C.atomos.size(); ++k) {
        const Atomo& a = C.atomos[k];
        AtomoEvaluado e;
        auto pon = [&](bool b) { e.valor = b ? V3::cierto : V3::falso; };
        switch (a.clase) {
            case Clase::existe:
            case Clase::no_existe: {
                const bool neg = a.clase == Clase::no_existe;
                e.forma = std::string(neg ? "no_existe(" : "existe(") + entre_comillas(a.ruta) + ")";
                const Foto& f = existe(a.ruta);
                if (!f.sabe_existe) e.evidencia = "no se pudo comprobar: " + f.motivo_existe;
                else pon(f.existe != neg), e.evidencia = f.existe ? "el archivo existe" : "el archivo no existe";
                break;
            }
            case Clase::contiene:
            case Clase::no_contiene: {
                const bool neg = a.clase == Clase::no_contiene;
                e.forma = std::string(neg ? "no_contiene(" : "contiene(") + entre_comillas(a.ruta) + ", " + entre_comillas(a.texto) + ")";
                const Foto& f = leer(a.ruta);
                if (!f.leido) { e.evidencia = "no se pudo comprobar: " + f.motivo_leer; break; }
                long long linea = 0;
                std::string la_linea;
                int veces = 0;
                const bool hay = buscar_texto(f.contenido, a.texto, linea, la_linea, veces);
                pon(hay != neg);
                e.evidencia = hay ? "aparece " + std::to_string(veces) + (veces == 1 ? " vez" : " veces") + "; la primera en la línea " + std::to_string(linea) + ": «" + la_linea + "»"
                                  : "no aparece en el archivo";
                break;
            }
            case Clase::lineas: {
                e.forma = "lineas(" + entre_comillas(a.ruta) + ") " + texto_op(a.op) + " " + std::to_string(a.n);
                const Foto& f = leer(a.ruta);
                if (!f.leido) { e.evidencia = "no se pudo comprobar: " + f.motivo_leer; break; }
                long long n = std::count(f.contenido.begin(), f.contenido.end(), '\n');
                if (!f.contenido.empty() && f.contenido.back() != '\n') ++n;
                pon(comparar(n, a.op, a.n)), e.evidencia = "tiene " + std::to_string(n) + (n == 1 ? " línea" : " líneas");
                break;
            }
            case Clase::huella: {
                e.forma = "huella(" + entre_comillas(a.ruta) + ") " + texto_op(a.op) + " " + a.texto;
                const Foto& f = existe(a.ruta);
                std::string hex, motivo;
                if (!f.sabe_existe) { e.evidencia = "no se pudo comprobar: " + f.motivo_existe; break; }
                if (!f.existe) { e.evidencia = "no se pudo comprobar: el archivo no existe"; break; }
                if (!L.huella || !L.huella(a.ruta, hex, motivo)) { e.evidencia = "no se pudo comprobar: " + (motivo.empty() ? std::string("no hay cómo calcular la huella") : motivo); break; }
                for (char& c : hex)
                    if (c >= 'A' && c <= 'F') c = static_cast<char>(c + 32);
                const bool igual = hex.size() >= a.texto.size() && hex.compare(0, a.texto.size(), a.texto) == 0;  // vale un prefijo de ≥ 8 dígitos
                pon(igual == (a.op == Op::ig)), e.evidencia = "la huella es " + hex;
                break;
            }
            case Clase::ultimo_codigo: {
                e.forma = std::string("ultimo_codigo ") + texto_op(a.op) + " " + std::to_string(a.n);
                if (!L.hay_codigo) e.evidencia = "no se pudo comprobar: no hay ningún comando terminado antes";
                else pon(comparar(L.ultimo_codigo, a.op, a.n)), e.evidencia = "el último código de salida fue " + std::to_string(L.ultimo_codigo);
                break;
            }
            case Clase::ultima_salida_contiene: {
                e.forma = "ultima_salida_contiene(" + entre_comillas(a.texto) + ")";
                if (!L.hay_salida) { e.evidencia = "no se pudo comprobar: no hay salida de ningún comando anterior"; break; }
                long long linea = 0;
                std::string la_linea;
                int veces = 0;
                const bool hay = buscar_texto(L.ultima_salida, a.texto, linea, la_linea, veces);
                pon(hay), e.evidencia = hay ? "aparece en la línea " + std::to_string(linea) + " de la salida: «" + la_linea + "»" : "no aparece en la salida";
                break;
            }
        }
        va[k] = e.valor;
        V.atomos.push_back(std::move(e));
    }
    // los nodos se crean hijos antes que padres: una pasada en orden basta (sin recursión)
    std::vector<V3> vn(C.nodos.size(), V3::indeterminado);
    for (size_t i = 0; i < C.nodos.size(); ++i) {
        const Nodo& n = C.nodos[i];
        switch (n.tipo) {
            case Nodo::ATOMO: vn[i] = va[static_cast<size_t>(n.a)]; break;
            case Nodo::NO: vn[i] = no3(vn[static_cast<size_t>(n.a)]); break;
            case Nodo::Y: vn[i] = y3(vn[static_cast<size_t>(n.a)], vn[static_cast<size_t>(n.b)]); break;
            case Nodo::O: vn[i] = o3(vn[static_cast<size_t>(n.a)], vn[static_cast<size_t>(n.b)]); break;
        }
    }
    V.veredicto = C.raiz >= 0 ? vn[static_cast<size_t>(C.raiz)] : V3::indeterminado;
}

inline Verificacion verificar(std::string_view condicion, const Lector& L) {
    Verificacion V;
    Condicion C;
    V.analizada = analizar(condicion, C, V.error);
    if (V.analizada) evaluar(C, L, V);
    return V;
}

// lo que se le devuelve al modelo como resultado de la herramienta verificar(condicion)
inline std::string texto_verificacion(const Verificacion& V) {
    if (!V.analizada)
        return "VERIFICACIÓN: NO SE ENTIENDE LA CONDICIÓN (columna " + std::to_string(V.error.columna) + "): " + V.error.mensaje + ".\nFormas válidas: " + FORMAS_VALIDAS + ".";
    std::string r = V.veredicto == V3::cierto ? "VERIFICACIÓN: CUMPLE" : V.veredicto == V3::falso ? "VERIFICACIÓN: NO CUMPLE" : "VERIFICACIÓN: NO SE PUDO COMPROBAR (no cuenta como cumplida)";
    for (const auto& a : V.atomos)
        r += "\n- " + a.forma + ": " + (a.valor == V3::cierto ? "sí" : a.valor == V3::falso ? "no" : "sin comprobar") + " — " + a.evidencia;
    return r;
}

}  // namespace ng::monitor
