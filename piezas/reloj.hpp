// Nex Gen (Claude) — piezas/reloj.hpp  (pieza desacoplable; docs/78)
// El tiempo real para el modelo: qué se le dice, dónde, con cuántos tokens, y cuándo una pausa es «otra sesión».
//
// El modelo no percibe el tiempo: lo que no esté escrito en su contexto no existe para él (docs/70: sin reloj contesta
// «no lo sé»; con un reloj que da la vuelta cada 100 s contesta «0 segundos»; con el tiempo bien dado, «2 minutos y 10
// segundos»). Esta pieza es el sentido del tiempo que le pone la interfaz. Tres decisiones, con su porqué:
//
// (1) DÓNDE. Una regla fija en el sistema (no cambia nunca: la foto del sistema sigue valiendo) y una línea por turno
//     pegada al principio del mensaje nuevo del usuario, GUARDADA con él. Así el prefijo de los turnos anteriores no
//     cambia y el motor los reutiliza. Reescribir después los relojes viejos (p. ej. quitarlos para ahorrar) cambiaría
//     ese prefijo y obligaría a volver a leer toda la plática: no se hace.
// (2) QUÉ. Lo que el modelo no puede calcular bien, ya calculado (ninguna resta ni calendario a su cargo): el día de la
//     semana, la fecha y la hora; la pausa; lo que lleva la sesión. La pausa es el tiempo que el usuario estuvo fuera:
//     desde el ÚLTIMO mensaje de la plática (normalmente la respuesta de Quetzal), no desde su mensaje anterior. Con este
//     motor una respuesta tarda minutos: medida de usuario a usuario, la pausa mezcla la lentitud del modelo con la
//     ausencia de la persona (docs/78 §3).
//     Las duraciones van con dos unidades como mucho y truncadas («19 h 58 min»): el error relativo es < 1/60 de la
//     unidad mayor y nunca se dice más tiempo del que pasó.
// (3) CUÁNDO ES OTRA SESIÓN. No con un umbral fijo: las pausas de una persona son una mezcla de dos poblaciones (dentro
//     de una sesión; entre sesiones) que en escala logarítmica se parecen a dos normales. Se ajusta esa mezcla con EM y
//     una previa conjugada (máximo a posteriori), con las pausas que ya hay. Sin datos, la previa sola da ≈ 27 min (el
//     orden del umbral clásico de 25,5 min de Catledge y Pitkow, 1995). El umbral es donde las dos posteriores se igualan.
//
// Lo que NO hace: decidir si el modelo debe hablar del tiempo (eso lo dice la regla y se mide con el modelo); saber
// la hora si el reloj del equipo está mal.
#pragma once
#include <algorithm>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>

namespace ng::piezas::reloj {

// ----------------------------------------------------------------------------- textos
inline constexpr const char* REGLA =
    "Tiempo real: cada mensaje del usuario empieza con una línea [reloj · …] que pone el programa, no el usuario: día, fecha y "
    "hora local y la pausa desde el último mensaje (o cuánto tiempo pasó hasta que el usuario volvió), ya calculados. Úsala en silencio para saber si algo "
    "sigue vigente o ya terminó. No hables de la hora, la fecha ni del tiempo pasado salvo que te lo pregunten o que haga falta "
    "para avisar de algo caducado; si te lo preguntan, contesta con esas cifras tal cual.";
// docs/92: con --reloj-respuesta la línea dice también lo que tardó la respuesta anterior de Quetzal (con este motor,
// minutos). Sin ese dato el modelo afirmaba «entre tu mensaje y mi respuesta no hay duración».
inline constexpr const char* REGLA_CON_RESPUESTA =
    "Tiempo real: cada mensaje del usuario empieza con una línea [reloj · …] que pone el programa, no el usuario: día, fecha y "
    "hora local, lo que tardaste en escribir tu respuesta anterior (con lo que midió el motor de ella: cuántos tokens y qué tan clara fue la elección de cada palabra, de 0,5 = al azar entre dos a 1 = sin duda) y la pausa desde el último mensaje (o cuánto tiempo pasó hasta que el usuario volvió), "
    "ya calculados. Úsala en silencio para saber si algo sigue vigente o ya terminó. No hables de la hora, la fecha ni del tiempo pasado salvo que te lo "
    "pregunten o que haga falta para avisar de algo caducado; si te lo preguntan, contesta con esas cifras tal cual.";
inline constexpr const char* ETIQUETA = "[reloj";

// d: segundos (≥ 0). Dos unidades como mucho, truncadas: «45 s», «14 min 20 s», «19 h 58 min», «4 d 2 h».
inline std::string duracion(double d) {
    long long s = d < 0 ? 0 : static_cast<long long>(std::floor(d));
    auto dos = [](long long a, const char* ua, long long b, const char* ub) {
        return std::to_string(a) + " " + ua + (b ? " " + std::to_string(b) + " " + ub : std::string());
    };
    if (s < 60) return std::to_string(s) + " s";
    if (s < 3600) return dos(s / 60, "min", s % 60, "s");
    if (s < 86400) return dos(s / 3600, "h", (s % 3600) / 60, "min");
    return dos(s / 86400, "d", (s % 86400) / 3600, "h");
}

inline std::string fecha_local(long long t) {
    static const char* const DIAS[7] = {"domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"};
    const std::time_t tt = static_cast<std::time_t>(t);
    std::tm l{};
#ifdef _WIN32
    localtime_s(&l, &tt);
#else
    localtime_r(&tt, &l);
#endif
    char b[32];
    std::strftime(b, sizeof b, "%Y-%m-%d %H:%M", &l);
    return std::string(DIAS[l.tm_wday]) + " " + b;
}

struct Turno {
    long long ahora = 0;      // segundos de época
    double pausa = -1;        // < 0: no hay mensaje anterior en ninguna plática
    bool otra_platica = false;  // la pausa se mide desde otra plática (ésta empieza)
    bool nueva_sesion = false;
    double sesion = 0;        // lo que lleva la sesión (0 si empieza)
    double respuesta = -1;    // docs/92: lo que tardó la respuesta anterior (< 0: no se dice)
    std::string detalle;      // docs/93: lo que midió el motor de esa respuesta (tokens, confianza); vacío: no se dice
};
// «[reloj · domingo 2026-12-13 01:10 · vuelves tras 19 h 58 min]»
inline std::string linea(const Turno& T) {
    std::string r = std::string(ETIQUETA) + " · " + fecha_local(T.ahora);
    // docs/82: con «sesión nueva» el modelo dudaba de si había hablado antes; «vuelves tras X» dice las dos cosas a la vez
    if (T.pausa < 0) r += " · primera vez";
    else if (T.nueva_sesion) r += " · vuelves tras " + duracion(T.pausa) + (T.otra_platica ? " (en otra plática)" : "");
    else r += (T.respuesta >= 0 ? " · tu respuesta anterior tardó " + duracion(T.respuesta) + (T.detalle.empty() ? std::string() : " (" + T.detalle + ")") : std::string()) + " · pausa " + duracion(T.pausa) + (T.otra_platica ? " (desde otra plática)" : "") + " · sesión " + duracion(T.sesion);
    return r + "]";
}
// Lo que escribe el usuario (o devuelve una herramienta) no puede fingir la línea del reloj: «[reloj» pasa a «(reloj».
inline std::string neutralizar(std::string s) {
    for (size_t i = 0; (i = s.find(ETIQUETA, i)) != std::string::npos; i += 6) s[i] = '(';
    for (size_t i = 0; (i = s.find("[Reloj", i)) != std::string::npos; i += 6) s[i] = '(';
    for (size_t i = 0; (i = s.find("[RELOJ", i)) != std::string::npos; i += 6) s[i] = '(';
    return s;
}

// ----------------------------------------------------------------------------- dónde acaba una sesión
// Mezcla de dos normales sobre x = ln(pausa en s), con previa conjugada normal–gamma inversa en cada componente y
// Dirichlet en los pesos. Las previas son pseudo-observaciones: con pocas pausas manda la previa; con muchas, los datos.
struct Mezcla {
    double pi[2] = {0.8, 0.2}, mu[2] = {std::log(60.0), std::log(8 * 3600.0)}, var[2] = {1.0, 1.0};
};
struct Previa {
    double mu[2] = {std::log(60.0), std::log(8 * 3600.0)};  // dentro: ~1 min; entre: ~8 h
    double kappa = 4;     // fuerza de la previa de la media (pseudo-observaciones)
    double var = 1.0;     // varianza previa de cada componente (en ln s): un factor e ≈ 2,7 a cada lado
    double nu = 4;        // fuerza de la previa de la varianza
    double alfa[2] = {8, 2};  // Dirichlet de los pesos
};
inline double normal(double x, double m, double v) { return std::exp(-0.5 * (x - m) * (x - m) / v) / std::sqrt(2 * 3.14159265358979323846 * v); }

inline Mezcla ajustar(const std::vector<double>& pausas_s, const Previa& P = {}, int iter = 200) {
    Mezcla M;
    for (int k = 0; k < 2; ++k) M.mu[k] = P.mu[k], M.var[k] = P.var, M.pi[k] = P.alfa[k] / (P.alfa[0] + P.alfa[1]);
    std::vector<double> x;
    for (double p : pausas_s) x.push_back(std::log(std::max(1.0, p)));
    const size_t n = x.size();
    std::vector<double> r(n);
    for (int it = 0; it < iter; ++it) {
        double N0 = 0, S0 = 0, Q0 = 0, N1 = 0, S1 = 0, Q1 = 0;
        for (size_t i = 0; i < n; ++i) {
            const double a = M.pi[0] * normal(x[i], M.mu[0], M.var[0]), b = M.pi[1] * normal(x[i], M.mu[1], M.var[1]);
            r[i] = a + b > 0 ? a / (a + b) : (x[i] < 0.5 * (M.mu[0] + M.mu[1]) ? 1.0 : 0.0);
            N0 += r[i], S0 += r[i] * x[i], Q0 += r[i] * x[i] * x[i];
            N1 += 1 - r[i], S1 += (1 - r[i]) * x[i], Q1 += (1 - r[i]) * x[i] * x[i];
        }
        Mezcla Nw = M;
        const double Nk[2] = {N0, N1}, Sk[2] = {S0, S1}, Qk[2] = {Q0, Q1};
        for (int k = 0; k < 2; ++k) {
            const double m = (P.kappa * P.mu[k] + Sk[k]) / (P.kappa + Nk[k]);
            // dispersión alrededor de la media nueva + la de la previa de la media + la previa de la varianza
            const double ss = Qk[k] - 2 * m * Sk[k] + Nk[k] * m * m + P.kappa * (P.mu[k] - m) * (P.mu[k] - m) + P.nu * P.var;
            Nw.mu[k] = m, Nw.var[k] = std::max(0.05, ss / (Nk[k] + P.nu));
            Nw.pi[k] = (Nk[k] + P.alfa[k] - 1) / (static_cast<double>(n) + P.alfa[0] + P.alfa[1] - 2);
        }
        if (Nw.mu[0] > Nw.mu[1]) std::swap(Nw.mu[0], Nw.mu[1]), std::swap(Nw.var[0], Nw.var[1]), std::swap(Nw.pi[0], Nw.pi[1]);
        const bool quieto = std::fabs(Nw.mu[0] - M.mu[0]) + std::fabs(Nw.mu[1] - M.mu[1]) < 1e-9;
        M = Nw;
        if (quieto) break;
    }
    return M;
}
// P(otra sesión | pausa)
inline double prob_otra(const Mezcla& M, double pausa_s) {
    const double x = std::log(std::max(1.0, pausa_s));
    const double a = M.pi[0] * normal(x, M.mu[0], M.var[0]), b = M.pi[1] * normal(x, M.mu[1], M.var[1]);
    return a + b > 0 ? b / (a + b) : (x > 0.5 * (M.mu[0] + M.mu[1]) ? 1.0 : 0.0);
}
// la pausa (s) a partir de la cual es más probable otra sesión: la raíz de π₀N₀ = π₁N₁ entre las dos medias
inline double umbral(const Mezcla& M) {
    double lo = M.mu[0], hi = M.mu[1];
    if (prob_otra(M, std::exp(lo)) >= 0.5) return std::exp(lo);
    if (prob_otra(M, std::exp(hi)) < 0.5) return std::exp(hi);
    for (int i = 0; i < 100; ++i) {
        const double m = 0.5 * (lo + hi);
        (prob_otra(M, std::exp(m)) < 0.5 ? lo : hi) = m;
    }
    return std::exp(0.5 * (lo + hi));
}
// Separación de dos componentes (Ashman, Bird y Zepf 1994): D = |μ₁ − μ₀|·√2 / √(σ₀² + σ₁²); con D < 2 no se separan
// limpiamente y la mezcla ajustada no es de fiar.
inline double separacion(const Mezcla& M) { return std::fabs(M.mu[1] - M.mu[0]) * std::sqrt(2.0) / std::sqrt(M.var[0] + M.var[1]); }
// El umbral que usa la interfaz: el de la mezcla ajustada si hay al menos `minimo` pausas, sus grupos se separan
// (D ≥ 2) y el de las sesiones largas tiene al menos 3 pausas de peso; si no, el de la previa sola (≈ 30 min).
// Medido en docs/78 §3: con grupos solapados y 20–60 pausas el ajuste se equivocaba hasta el doble que un umbral fijo,
// aunque D pasara de 2; con 300 pausas, nunca más de 0,01 por encima. El mínimo de 300 se eligió viendo esa tabla.
inline double umbral_seguro(const std::vector<double>& pausas_s, const Previa& P = {}, size_t minimo = 300) {
    if (pausas_s.size() < minimo) return umbral(ajustar({}, P));
    const Mezcla M = ajustar(pausas_s, P);
    double largas = 0;
    for (double p : pausas_s) largas += prob_otra(M, p);
    if (separacion(M) < 2 || largas < 3) return umbral(ajustar({}, P));
    return umbral(M);
}

}  // namespace ng::piezas::reloj
