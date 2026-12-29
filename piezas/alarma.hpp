// Nex Gen (Claude) — piezas/alarma.hpp  (pieza desacoplable; docs/34 §4, F5 de docs/31)
// Alarmas con garantía sobre un flujo de puntuaciones (una por token: sorpresa, entropía, novedad de las rutas…):
//   · p-valor conforme EN LÍNEA (Vovk, Gammerman y Shafer, «Algorithmic Learning in a Random World», cap. 2 y 7): el
//     del punto n se calcula contra la bolsa de TODO lo anterior (calibración + flujo), con desempate al azar:
//         p_n = (#{i < n : s_i > s_n} + θ_n·(#{i < n : s_i = s_n} + 1)) / n_bolsa+1.
//     Si las puntuaciones son intercambiables, p_1, p_2, … son independientes y uniformes en (0, 1).
//   · martingala de apuestas de mezcla: M_n = ∫₀¹ Π_{i ≤ n} ε·p_i^(ε−1) dε (en una rejilla de ε, en logaritmos). Es
//     una martingala no negativa con M_0 = 1: por la desigualdad de Ville, P(alguna vez M_n ≥ c) ≤ 1/c. Una alarma
//     con c = 100 salta en un flujo sin cambios con probabilidad ≤ 1 %, mire uno el flujo cuantas veces quiera.
//   · detector CUSUM de mezcla: C_n^ε = máx(1, C_{n−1}^ε)·ε·p_n^(ε−1) y D_n = media_ε C_n^ε. Cada C^ε está por debajo
//     del Shiryaev–Roberts R_n^ε = Σ_j Π_{i=j..n}, y R_n^ε − n es martingala: D es un e-detector (Shin, Ramdas y
//     Rinaldo, 2023) y la alarma D_n ≥ c tiene, sin cambios, un tiempo medio hasta la falsa alarma ≥ c. A diferencia
//     de M, se rehace en cuanto llega el cambio (no arrastra lo acumulado antes).
// Lo propio (docs/34 §4):
//   · la puntuación de NOVEDAD DE LAS RUTAS: Σ_capas Σ_elegidos −log f_l(e), con f_l la frecuencia (con suavizado)
//     de cada experto en cada capa sobre un texto de referencia. Mira dentro del modelo, no sólo su salida;
//   · combinar varias puntuaciones sin perder la garantía: una función FIJA de ellas (suma de puntuaciones tipificadas
//     con media y desviación de una parte de la referencia que no entra en la calibración) da un único p-valor
//     válido; lanzar k alarmas separadas costaría una cota k/c (Bonferroni);
//   · azar del desempate por contador (splitmix64 de semilla y n): reproducible, sin estado.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ng::piezas {

namespace detalle_alarma {
inline uint64_t mezcla64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline double uniforme(uint64_t semilla, uint64_t n) {  // en (0, 1)
    return (static_cast<double>(mezcla64(semilla ^ mezcla64(n)) >> 11) + 0.5) * 0x1.0p-53;
}
inline double logsumexp(const std::vector<double>& v) {
    double m = -INFINITY;
    for (double x : v) m = std::max(m, x);
    if (!std::isfinite(m)) return m;
    double s = 0;
    for (double x : v) s += std::exp(x - m);
    return m + std::log(s);
}
}  // namespace detalle_alarma

// p-valores conformes en línea: «más alto = más raro»
class PValorConforme {
public:
    explicit PValorConforme(uint64_t semilla = 0x5EEDA1A4ull) : semilla_(semilla) {}
    void calibrar(const std::vector<double>& s) {
        bolsa_ = s;
        std::sort(bolsa_.begin(), bolsa_.end());
    }
    // el p-valor de s y, si `agregar`, s entra en la bolsa (en línea: lo que garantiza la independencia)
    double p(double s, bool agregar = true) {
        if (std::isnan(s)) return 0.0;  // una puntuación NaN es la anomalía máxima y no entra en la bolsa (rompería el orden)
        const auto lo = std::lower_bound(bolsa_.begin(), bolsa_.end(), s), hi = std::upper_bound(bolsa_.begin(), bolsa_.end(), s);
        const double mayores = static_cast<double>(bolsa_.end() - hi), iguales = static_cast<double>(hi - lo);
        const double th = detalle_alarma::uniforme(semilla_, n_++);
        const double pv = (mayores + th * (iguales + 1)) / (static_cast<double>(bolsa_.size()) + 1);
        if (agregar) bolsa_.insert(hi, s);
        return pv;
    }
    size_t tam() const { return bolsa_.size(); }

private:
    std::vector<double> bolsa_;
    uint64_t semilla_, n_ = 0;
};

// martingala de mezcla y detector CUSUM de mezcla sobre p-valores
class Alarma {
public:
    explicit Alarma(int rejilla = 50) {
        for (int i = 0; i < rejilla; ++i) eps_.push_back((i + 0.5) / rejilla);
        logM_.assign(eps_.size(), 0.0), logC_.assign(eps_.size(), 0.0);
    }
    // un p-valor más; devuelve log M_n
    double poner(double p) {
        if (!(p > 1e-300)) p = 1e-300;  // también NaN (std::max(NaN, x) devolvía NaN y dejaba log M en NaN para siempre)
        const double lp = std::log(p);
        for (size_t i = 0; i < eps_.size(); ++i) {
            const double lf = std::log(eps_[i]) + (eps_[i] - 1) * lp;
            logM_[i] += lf;
            logC_[i] = std::max(0.0, logC_[i]) + lf;
        }
        ++n_;
        lM_ = detalle_alarma::logsumexp(logM_) - std::log(static_cast<double>(eps_.size()));
        lD_ = detalle_alarma::logsumexp(logC_) - std::log(static_cast<double>(eps_.size()));
        maxlM_ = std::max(maxlM_, lM_);
        return lM_;
    }
    double log_martingala() const { return lM_; }
    double log_detector() const { return lD_; }
    double max_log_martingala() const { return maxlM_; }
    long n() const { return n_; }
    void reiniciar_detector() { std::fill(logC_.begin(), logC_.end(), 0.0), lD_ = 0; }

private:
    std::vector<double> eps_, logM_, logC_;
    double lM_ = 0, lD_ = 0, maxlM_ = 0;
    long n_ = 0;
};

// lo propio: la novedad de las rutas. frec[l][e] con suavizado de Laplace sobre la referencia; la puntuación de un
// token es Σ_l Σ_j −log f_l(e_lj) (en nats)
class NovedadRutas {
public:
    int capas = 0, expertos = 0, activos = 0;
    std::vector<double> menos_log;  // capas × expertos
    // rutas: n_tokens × capas × activos (índices de experto)
    void ajustar(const int16_t* rutas, size_t n_tokens, int c, int e, int a, double alfa = 0.5) {
        capas = c, expertos = e, activos = a;
        std::vector<double> cuenta(static_cast<size_t>(c) * e, alfa);
        for (size_t t = 0; t < n_tokens; ++t)
            for (int l = 0; l < c; ++l)
                for (int j = 0; j < a; ++j) cuenta[static_cast<size_t>(l) * e + rutas[(t * c + l) * a + j]] += 1;
        menos_log.resize(cuenta.size());
        for (int l = 0; l < c; ++l) {
            double s = 0;
            for (int x = 0; x < e; ++x) s += cuenta[static_cast<size_t>(l) * e + x];
            for (int x = 0; x < e; ++x) menos_log[static_cast<size_t>(l) * e + x] = -std::log(cuenta[static_cast<size_t>(l) * e + x] / s);
        }
    }
    double puntuar(const int16_t* r) const {  // capas × activos
        double s = 0;
        for (int l = 0; l < capas; ++l)
            for (int j = 0; j < activos; ++j) s += menos_log[static_cast<size_t>(l) * expertos + r[l * activos + j]];
        return s;
    }
};

}  // namespace ng::piezas
