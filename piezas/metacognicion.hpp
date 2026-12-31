// Nex Gen (Claude) — piezas/metacognicion.hpp  (pieza desacoplable, con interruptor; docs/71)
// Metacognición: lo que el motor puede afirmar sobre sus propias decisiones, y con qué garantía.
// DESACOPLADA: no depende del motor (sólo de piezas/conforme.hpp); sirve en cualquier programa que tenga el margen entre
// sus dos primeros logits. INTERRUPTOR: `EnMarcha::activa` (apagada por defecto). Apagada no calcula nada, no cambia
// ningún token y no cuesta; encendida sólo OBSERVA (confianza por token y resumen por respuesta): tampoco cambia tokens.
// La calibración (σ₀ y umbrales) va en un archivo de texto aparte; sin archivo no se enciende.
//
// Híbrido de cuatro capas:
//   0. Certeza dura (ya estaba): nucleo/certificado.hpp (cota de redondeo de Higham: el argmax es el de la aritmética exacta)
//      y nucleo/cabeza2.hpp (lm_head en dos etapas con certificado). No se repite aquí.
//   1. Modelo físico del ruido (nuevo): los logits del motor cuantizado son los de la referencia más un ruido. Si d es el
//      ruido de la DIFERENCIA entre los dos primeros (medido contra la referencia una vez, como una constante del modelo),
//      la probabilidad de que la referencia elija lo mismo es P(d < m), con m el margen propio: fi((m − μ)/σ) si d es
//      gaussiano, o la función de distribución empírica de d. No se ajusta con las etiquetas de acuerdo.
//   2. Garantía estadística (híbrido): predicción conforme. El cuantil con pesos es el de Barber, Candès, Ramdas y Tibshirani
//      (2023), la idea de `NonExchangeableConformalZ` de Gemini (conformal_nonexchangeable_z.hpp), aquí en double y con la
//      masa del punto nuevo en +inf. Lo que su versión no tenía (nota para Gemini, Conformal-Z: «sin garantía» con tokens
//      dependientes) se resuelve calibrando por BLOQUES = respuestas enteras, que sí son intercambiables entre sí.
//   3. Control con riesgo certificado (nuevo): el umbral de margen más bajo cuya tasa de error tiene cota superior de
//      Clopper–Pearson ≤ ε, elegido por prueba en secuencia fija (controla el error de toda la familia al nivel δ).
// Comprobaciones: herramientas/metacognicion/metacog.cpp (--simular: cada pieza contra su teorema; analizar: datos reales).
#pragma once
#include "../nucleo/mates.hpp"  // docs/128: mismos bits en Windows y Linux
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "conforme.hpp"

namespace ng::meta {

inline constexpr double INF = std::numeric_limits<double>::infinity();
inline double fi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }  // distribución normal acumulada

struct Punto { double s = 0; int y = 0; };  // señal (mayor = más confianza) y acierto (1/0)

// ---------------------------------------------------------------------------------------------- medidas
// AUROC = P(señal de un acierto > señal de un fallo) + ½ P(empate) (Mann–Whitney). NaN si falta una clase.
inline double auroc(std::vector<Punto> v) {
    std::sort(v.begin(), v.end(), [](const Punto& a, const Punto& b) { return a.s < b.s; });
    double suma_pos = 0;
    size_t n1 = 0;
    for (size_t i = 0; i < v.size();) {
        size_t j = i;
        while (j < v.size() && v[j].s == v[i].s) ++j;
        const double rango = 0.5 * (static_cast<double>(i + 1) + static_cast<double>(j));  // rango medio del empate
        for (size_t k = i; k < j; ++k)
            if (v[k].y) suma_pos += rango, ++n1;
        i = j;
    }
    const size_t n0 = v.size() - n1;
    if (!n1 || !n0) return std::nan("");
    return (suma_pos - 0.5 * static_cast<double>(n1) * static_cast<double>(n1 + 1)) / (static_cast<double>(n1) * static_cast<double>(n0));
}
inline double brier(const std::vector<double>& p, const std::vector<int>& y) {
    double s = 0;
    for (size_t i = 0; i < p.size(); ++i) s += (p[i] - y[i]) * (p[i] - y[i]);
    return p.empty() ? std::nan("") : s / static_cast<double>(p.size());
}
// error de calibración esperado con cajas de igual masa: Σ (n_b/n)·|confianza media − acierto medio|
inline double ece(const std::vector<double>& p, const std::vector<int>& y, int cajas = 10) {
    const size_t n = p.size();
    if (!n) return std::nan("");
    std::vector<size_t> o(n);
    for (size_t i = 0; i < n; ++i) o[i] = i;
    std::sort(o.begin(), o.end(), [&](size_t a, size_t b) { return p[a] < p[b]; });
    double e = 0;
    for (int b = 0; b < cajas; ++b) {
        const size_t i0 = n * static_cast<size_t>(b) / static_cast<size_t>(cajas), i1 = n * static_cast<size_t>(b + 1) / static_cast<size_t>(cajas);
        if (i1 <= i0) continue;
        double sp = 0, sy = 0;
        for (size_t i = i0; i < i1; ++i) sp += p[o[i]], sy += y[o[i]];
        e += std::fabs(sp - sy) / static_cast<double>(n);
    }
    return e;
}

// ---------------------------------------------------------------------------------------------- calibración isotónica
// La función no decreciente de la señal que minimiza el error cuadrático (PAV: proyección sobre el cono monótono).
// Sin parámetros. Señales iguales reciben el mismo valor.
struct Isotonica {
    std::vector<double> tope, valor;  // señales ≤ tope[i] (y > tope[i−1]) → valor[i]
    void ajustar(std::vector<Punto> v) {
        tope.clear(), valor.clear();
        std::sort(v.begin(), v.end(), [](const Punto& a, const Punto& b) { return a.s < b.s; });
        struct B { double suma, n, tope; };
        std::vector<B> pila;
        for (size_t i = 0; i < v.size();) {
            size_t j = i;
            double s = 0;
            while (j < v.size() && v[j].s == v[i].s) s += v[j].y, ++j;
            pila.push_back({s, static_cast<double>(j - i), v[i].s});
            while (pila.size() >= 2 && pila[pila.size() - 2].suma * pila.back().n >= pila.back().suma * pila[pila.size() - 2].n) {
                B b = pila.back();
                pila.pop_back();
                pila.back().suma += b.suma, pila.back().n += b.n, pila.back().tope = b.tope;
            }
            i = j;
        }
        for (const B& b : pila) tope.push_back(b.tope), valor.push_back(b.suma / b.n);
    }
    double operator()(double s) const {
        if (valor.empty()) return 0.5;
        const size_t i = static_cast<size_t>(std::lower_bound(tope.begin(), tope.end(), s) - tope.begin());
        return valor[std::min(i, valor.size() - 1)];
    }
};

// ---------------------------------------------------------------------------------------------- capa 1: modelo del ruido
struct Ruido {
    double media = 0, sigma = 1;
    double sigma0 = 1;          // raíz de la media de d² (ruido centrado en 0)
    std::vector<double> orden;  // las diferencias de ruido medidas, ordenadas (distribución empírica)
    std::vector<double> abs_orden;  // |d| ordenadas
    void medir(std::vector<double> d) {
        orden = std::move(d);
        std::sort(orden.begin(), orden.end());
        double s = 0, s2 = 0, q = 0;
        for (double x : orden) s += x, q += x * x;
        media = orden.empty() ? 0 : s / static_cast<double>(orden.size());
        for (double x : orden) s2 += (x - media) * (x - media);
        sigma = orden.size() > 1 ? std::sqrt(s2 / static_cast<double>(orden.size() - 1)) : 1;
        sigma0 = orden.empty() ? 1 : std::sqrt(q / static_cast<double>(orden.size()));
        abs_orden.clear();
        for (double x : orden) abs_orden.push_back(std::fabs(x));
        std::sort(abs_orden.begin(), abs_orden.end());
    }
    // LA CAPA 1. Con margen 0 el orden propio entre los dos primeros es arbitrario, así que P(coincidir) = ½ por simetría:
    // el ruido de la diferencia se toma centrado en 0 (la media medida, −0,26 nats en O4, es que la cuantización comprime
    // los márgenes; no entra). Un número medido, forma cerrada, coste nulo al generar: fi(m/σ₀).
    double centrada(double m) const { return fi(m / sigma0); }
    // lo mismo sin suponer normalidad (el ruido tiene colas: curtosis 6–9): ½ + ½·P(|d| < m)
    double simetrica(double m) const {
        if (abs_orden.empty()) return 0.5;
        const double k = static_cast<double>(std::lower_bound(abs_orden.begin(), abs_orden.end(), m) - abs_orden.begin());
        return 0.5 + 0.5 * (k + 0.5) / (static_cast<double>(abs_orden.size()) + 1.0);
    }
    // todos los rivales, no sólo el segundo: producto de simetrica(caída_k) (aproximación de independencia)
    template <class It>
    double producto(It primero, It ultimo) const {
        double p = 1;
        for (It i = primero; i != ultimo; ++i) p *= simetrica(static_cast<double>(*i));
        return p;
    }
    double sigma_robusta() const {  // 1,4826 × mediana de |d − mediana|
        if (orden.empty()) return 1;
        const double med = orden[orden.size() / 2];
        std::vector<double> a;
        for (double x : orden) a.push_back(std::fabs(x - med));
        std::nth_element(a.begin(), a.begin() + static_cast<long>(a.size() / 2), a.end());
        return 1.4826 * a[a.size() / 2];
    }
    double gauss(double m) const { return fi((m - media) / sigma); }            // P(d < m) con d normal
    double empirica(double m) const {                                            // P(d < m) con la distribución medida
        const double k = static_cast<double>(std::lower_bound(orden.begin(), orden.end(), m) - orden.begin());
        return (k + 0.5) / (static_cast<double>(orden.size()) + 1.0);
    }
};
// Probit por el origen con UN parámetro, ajustado con las etiquetas (para comparar con el ruido medido): P = fi(m/s)
inline double ajustar_s(const std::vector<Punto>& v) {
    auto nll = [&](double s) {
        double t = 0;
        for (const Punto& p : v) {
            const double q = std::clamp(fi(p.s / s), 1e-12, 1 - 1e-12);
            t -= p.y ? ng::mates::log(q) : ng::mates::log(1 - q);
        }
        return t;
    };
    double mejor = 1e300, sm = 1;
    for (int i = 0; i <= 240; ++i) {  // rejilla en log s de 1e−3 a 1e3 y después sección áurea alrededor
        const double s = std::pow(10.0, -3 + 6.0 * i / 240.0), f = nll(s);
        if (f < mejor) mejor = f, sm = s;
    }
    double a = ng::mates::log(sm) - 0.06, b = ng::mates::log(sm) + 0.06;
    const double g = 0.6180339887498949;
    for (int it = 0; it < 60; ++it) {
        const double c = b - g * (b - a), d = a + g * (b - a);
        if (nll(ng::mates::exp(c)) < nll(ng::mates::exp(d))) b = d;
        else a = c;
    }
    return ng::mates::exp(0.5 * (a + b));
}

// ---------------------------------------------------------------------------------------------- capa 2: conforme
// Cuantil conforme: el ⌈(n+1)(1−α)⌉-ésimo menor de n puntuaciones (o +inf). Con puntos intercambiables, la puntuación nueva
// queda por debajo con probabilidad ≥ 1−α (y ≤ 1−α+1/(n+1) sin empates): garantía de muestra finita, sin distribución.
// (es piezas/conforme.hpp::umbral_conforme, de docs/30 §5: aquí sólo se le da el nombre que usa esta pieza)
inline double cuantil_conforme(std::vector<double> s, double alfa) { return ng::piezas::umbral_conforme(std::move(s), alfa); }
// Cuantil conforme PONDERADO (Barber et al. 2023): pesos w_i en los puntos de calibración y w_nuevo en el punto nuevo, cuya
// masa va en +inf. Cobertura ≥ 1−α − Σ w̃_i·d_TV(i): el segundo término NO se conoce (lo que Conformal-Z de Gemini omite).
// Con todos los pesos iguales coincide con cuantil_conforme.
inline double cuantil_ponderado(std::vector<std::pair<double, double>> sw, double w_nuevo, double alfa) {
    std::sort(sw.begin(), sw.end());
    double total = w_nuevo;
    for (const auto& x : sw) total += x.second;
    const double meta = (1.0 - alfa) * total - 1e-12 * total;
    double acum = 0;
    for (const auto& x : sw) {
        acum += x.second;
        if (acum >= meta) return x.first;
    }
    return INF;
}

// ---------------------------------------------------------------------------------------------- capa 3: riesgo certificado
inline double binom_acum(int k, int n, double p) {  // P(X ≤ k), X ~ Binomial(n, p)
    if (k >= n) return 1;
    if (p <= 0) return 1;
    if (p >= 1) return 0;
    const double lp = ng::mates::log(p), lq = ng::mates::log1p(-p);
    double s = 0;
    for (int i = 0; i <= k; ++i)
        s += ng::mates::exp(std::lgamma(n + 1.0) - std::lgamma(i + 1.0) - std::lgamma(n - i + 1.0) + i * lp + (n - i) * lq);
    return std::min(1.0, s);
}
// Cota superior de Clopper–Pearson de la tasa verdadera con k fallos en n (exacta para binomial): P(tasa > cota) ≤ δ
inline double cp_superior(int k, int n, double delta) {
    if (n <= 0 || k >= n) return 1;
    double a = static_cast<double>(k) / n, b = 1;
    for (int it = 0; it < 80; ++it) {
        const double c = 0.5 * (a + b);
        if (binom_acum(k, n, c) > delta) a = c;
        else b = c;
    }
    return b;
}
struct Umbral { bool hay = false; double lambda = INF, cota = 1; int n = 0, k = 0; };
// Se acepta un token si su señal ≥ λ. Prueba en secuencia fija de λ decreciente (cada vez se aceptan más): se avanza
// mientras la cota de Clopper–Pearson del riesgo sea ≤ ε y se para en el primer fallo. P(riesgo verdadero de la λ elegida
// > ε) ≤ δ si los tokens son independientes (con dependencia dentro de la respuesta, ver docs/71 §5).
inline Umbral umbral_riesgo(std::vector<Punto> v, double eps, double delta, int pasos = 100) {
    Umbral u;
    std::sort(v.begin(), v.end(), [](const Punto& a, const Punto& b) { return a.s > b.s; });
    const int N = static_cast<int>(v.size());
    const int nmin = static_cast<int>(std::ceil(ng::mates::log(delta) / ng::mates::log1p(-eps)));  // con menos, ni con 0 fallos se certifica
    if (N < nmin) return u;
    std::vector<int> fallos(static_cast<size_t>(N) + 1, 0);
    for (int i = 0; i < N; ++i) fallos[static_cast<size_t>(i) + 1] = fallos[static_cast<size_t>(i)] + (v[static_cast<size_t>(i)].y ? 0 : 1);
    for (int j = 0; j <= pasos; ++j) {
        int n = nmin + static_cast<int>(static_cast<long long>(N - nmin) * j / pasos);
        while (n < N && v[static_cast<size_t>(n)].s == v[static_cast<size_t>(n) - 1].s) ++n;  // los empates entran juntos
        const int k = fallos[static_cast<size_t>(n)];
        const double c = cp_superior(k, n, delta);
        if (c > eps) break;
        u.hay = true, u.lambda = v[static_cast<size_t>(n) - 1].s, u.cota = c, u.n = n, u.k = k;
        if (n == N) break;
    }
    return u;
}

// ---------------------------------------------------------------------------------------------- en marcha (interruptor)
// La calibración de un modelo cuantizado frente a su referencia: se mide una vez (metacog calibrar) y se guarda aparte.
struct Calibracion {
    double sigma0 = 0;      // ruido de la diferencia entre los dos primeros logits (nats)
    double lambda = INF;    // margen desde el que el desacuerdo con la referencia está certificado ≤ eps
    double eps = 0, delta = 0;
    long tokens = 0;        // con cuántos tokens se midió
    std::string origen;     // de dónde salió (texto libre)
    bool valida() const { return sigma0 > 0 && std::isfinite(sigma0); }
};
inline bool escribir_calibracion(const std::string& ruta, const Calibracion& c) {
    std::FILE* f = std::fopen(ruta.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "# Nex Gen — calibración de la metacognición (piezas/metacognicion.hpp, docs/71)\n");
    std::fprintf(f, "sigma0 %.17g\nlambda %.17g\neps %.17g\ndelta %.17g\ntokens %ld\norigen %s\n", c.sigma0, c.lambda, c.eps, c.delta, c.tokens, c.origen.c_str());
    return std::fclose(f) == 0;
}
inline bool leer_calibracion(const std::string& ruta, Calibracion& c) {
    std::FILE* f = std::fopen(ruta.c_str(), "rb");
    if (!f) return false;
    char l[512];
    while (std::fgets(l, sizeof l, f)) {
        if (l[0] == '#') continue;
        char* v = std::strchr(l, ' ');
        if (!v) continue;
        *v++ = 0;
        for (size_t n = std::strlen(v); n && (v[n - 1] == '\n' || v[n - 1] == '\r'); --n) v[n - 1] = 0;
        if (!std::strcmp(l, "sigma0")) c.sigma0 = std::atof(v);
        else if (!std::strcmp(l, "lambda")) c.lambda = !std::strcmp(v, "inf") ? INF : std::atof(v);
        else if (!std::strcmp(l, "eps")) c.eps = std::atof(v);
        else if (!std::strcmp(l, "delta")) c.delta = std::atof(v);
        else if (!std::strcmp(l, "tokens")) c.tokens = std::atol(v);
        else if (!std::strcmp(l, "origen")) c.origen = v;
    }
    std::fclose(f);
    return c.valida();
}
// Lo que el motor lleva encima. Con activa = false, paso() devuelve NaN sin tocar nada.
struct EnMarcha {
    bool activa = false;
    Calibracion cal;
    int tokens = 0, firmes = 0;      // firmes: margen ≥ lambda (desacuerdo certificado ≤ eps)
    double suma_log = 0, minima = 1;
    bool encender(const Calibracion& c) { cal = c, activa = c.valida(); return activa; }
    void apagar() { activa = false; }
    void nueva_respuesta() { tokens = firmes = 0, suma_log = 0, minima = 1; }
    // margen: (logit del elegido) − (logit del segundo), o una cota INFERIOR suya; devuelve la confianza fi(m/σ₀)
    double paso(double margen) {
        if (!activa) return std::nan("");
        const double c = fi(std::max(0.0, margen) / cal.sigma0);
        ++tokens, firmes += margen >= cal.lambda, suma_log += ng::mates::log(std::max(c, 1e-300)), minima = std::min(minima, c);
        return c;
    }
    struct Resumen { int tokens = 0; double media = std::nan(""), minima = std::nan(""), firmes = std::nan(""); };
    Resumen resumen() const {  // media geométrica de la confianza, la mínima y la fracción de tokens firmes
        Resumen r;
        if (!activa || !tokens) return r;
        r.tokens = tokens, r.media = ng::mates::exp(suma_log / tokens), r.minima = minima, r.firmes = static_cast<double>(firmes) / tokens;
        return r;
    }
};

}  // namespace ng::meta
