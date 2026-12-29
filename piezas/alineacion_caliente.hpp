// Nex Gen (Claude) — piezas/alineacion_caliente.hpp  (pieza desacoplable; docs/72)
// DESACOPLADA: no depende del motor; trabaja sobre los ids y logits de los candidatos. Sin reglas, el controlador devuelve
// siempre el primer candidato y no cuesta nada (es su «apagado»).
// Alineación EN CALIENTE: intervenir en la elección del siguiente token mientras el modelo genera, con el coste exacto de
// cada intervención, un tope por token y un presupuesto por respuesta. Sólo matemática (sin E/S). Híbrido de:
//   · piezas/restriccion.hpp (docs/30 §2): regla DURA = proyección de información, π_S = π·1_S/π(S), coste −log π(S).
//   · piezas/metacognicion.hpp (docs/71): el ruido propio σ₀, que da el tope de una preferencia.
//   · lo que las herramientas de Gemini nombraban sin hacerlo (docs/29): Dykstra (aquí con sus correcciones, en KL) y el
//     orden por prioridad. La constancia de cada intervención va en piezas/registro.hpp (árbol de Merkle, docs/34 §3).
//
// 1. Regla BLANDA sobre un conjunto F: {q : q(F) ≤ ε}. La más cercana a π en KL(q‖π) es
//        q = π·ε/π(F) en F,  π·(1−ε)/(1−π(F)) fuera,   coste = ε·log(ε/π(F)) + (1−ε)·log((1−ε)/(1−π(F)))
//    (la divergencia binaria entre ε y π(F)); con ε = 0 es la regla dura. Si π(F) ≤ ε no se toca nada y cuesta 0.
// 2. Restricción de MOMENTO {q : E_q[f] ≤ c}: q ∝ π·e^(−λf) con λ ≥ 0 (un escalar, por bisección: E es decreciente en λ).
// 3. VARIAS desigualdades a la vez: la proyección sobre la intersección es q ∝ π·exp(−Σ λ_i f_i) con λ ≥ 0 y holgura
//    complementaria. Se llega por ascenso cíclico en el dual, que es el algoritmo de Dykstra con proyecciones de Bregman
//    (Bauschke y Lewis 2000). Proyectar una tras otra SIN corrección da un punto que cumple, pero no el más cercano.
// 4. VORAZ (como genera Quetzal): se elige el mejor token permitido; el coste es el ARREPENTIMIENTO, el logit que se cede.
// 5. PRESUPUESTO: por la regla de la cadena, KL(P*‖P) entre el proceso alineado y el original, sobre respuestas enteras,
//    es E_{P*}[Σ_t coste_t]. Si lo gastado en una respuesta nunca pasa de B, KL ≤ B, y para CUALQUIER suceso A sobre
//    respuestas |P*(A) − P(A)| ≤ min(√(B/2), √(1 − e^(−B))) (Pinsker; Bretagnolle–Huber).
// 6. PREFERENCIA con tope: una regla que sólo se aplica si cuesta ≤ q por token y cabe en el presupuesto. El tope sale de
//    la metacognición: q_η = σ₀·fi⁻¹(1 − η) es el margen por debajo del cual la REFERENCIA habría elegido el otro token
//    con probabilidad ≥ η. Alinear por debajo de q_η cambia menos de lo que ya cambia el ruido de la cuantización.
#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace ng::alin {

inline constexpr double INF = std::numeric_limits<double>::infinity();

inline double kl(const std::vector<double>& q, const std::vector<double>& p) {
    double s = 0;
    for (size_t i = 0; i < q.size(); ++i)
        if (q[i] > 0) s += q[i] * std::log(q[i] / p[i]);
    return s;
}

struct Proy {
    std::vector<double> q;
    double coste = 0, lambda = 0;
    bool factible = true;
};

// 1. regla blanda (ε > 0) o dura (ε = 0) sobre el conjunto F (F[i] = 1: en el conjunto)
inline Proy proyectar_conjunto(const std::vector<double>& p, const std::vector<uint8_t>& F, double eps) {
    Proy r;
    double pf = 0;
    for (size_t i = 0; i < p.size(); ++i) pf += F[i] ? p[i] : 0.0;
    if (pf <= eps) { r.q = p; return r; }
    if (1 - pf <= 0) { r.q = p, r.factible = false, r.coste = INF; return r; }  // todo está en F: no se puede cumplir
    r.q.resize(p.size());
    for (size_t i = 0; i < p.size(); ++i) r.q[i] = F[i] ? p[i] * eps / pf : p[i] * (1 - eps) / (1 - pf);
    r.coste = (eps > 0 ? eps * std::log(eps / pf) : 0.0) + (1 - eps) * std::log((1 - eps) / (1 - pf));
    return r;
}

// 2. momento: E_q[f] ≤ c
inline Proy proyectar_momento(const std::vector<double>& p, const std::vector<double>& f, double c) {
    Proy r;
    double e0 = 0, fmin = INF;
    for (size_t i = 0; i < p.size(); ++i)
        if (p[i] > 0) e0 += p[i] * f[i], fmin = std::min(fmin, f[i]);
    if (e0 <= c) { r.q = p; return r; }
    if (fmin > c) { r.q = p, r.factible = false, r.coste = INF; return r; }
    auto inclinar = [&](double lam, std::vector<double>& q, double& lz) {
        double z = 0, e = 0;
        q.resize(p.size());
        for (size_t i = 0; i < p.size(); ++i) q[i] = p[i] > 0 ? p[i] * std::exp(-lam * (f[i] - fmin)) : 0.0, z += q[i];
        for (size_t i = 0; i < p.size(); ++i) q[i] /= z, e += q[i] * f[i];
        lz = std::log(z) - lam * fmin;
        return e;
    };
    std::vector<double> q;
    double lz = 0, a = 0, b = 1;
    while (inclinar(b, q, lz) > c && b < 1e9) b *= 2;
    for (int it = 0; it < 200; ++it) {
        const double m = 0.5 * (a + b);
        if (inclinar(m, q, lz) > c) a = m;
        else b = m;
    }
    const double e = inclinar(b, q, lz);
    r.q = q, r.lambda = b, r.coste = -b * e - lz;
    return r;
}

// 3. varias desigualdades de momento
struct Momento { std::vector<double> f; double c = 0; };
inline std::vector<double> inclinada(const std::vector<double>& p, const std::vector<Momento>& R, const std::vector<double>& lam, int salvo = -1) {
    std::vector<double> q(p.size());
    double mx = -INF;
    std::vector<double> ex(p.size(), 0.0);
    for (size_t i = 0; i < p.size(); ++i) {
        for (size_t j = 0; j < R.size(); ++j)
            if (static_cast<int>(j) != salvo) ex[i] -= lam[j] * R[j].f[i];
        if (p[i] > 0) mx = std::max(mx, ex[i]);
    }
    double z = 0;
    for (size_t i = 0; i < p.size(); ++i) q[i] = p[i] > 0 ? p[i] * std::exp(ex[i] - mx) : 0.0, z += q[i];
    for (double& x : q) x /= z;
    return q;
}
// Dykstra con proyecciones de Bregman (KL): la proyección sobre la intersección
inline Proy dykstra_kl(const std::vector<double>& p, const std::vector<Momento>& R, std::vector<double>* lambdas = nullptr, int vueltas = 2000, double tol = 1e-13) {
    std::vector<double> lam(R.size(), 0.0);
    Proy r;
    for (int v = 0; v < vueltas; ++v) {
        double cambio = 0;
        for (size_t i = 0; i < R.size(); ++i) {
            const Proy pi = proyectar_momento(inclinada(p, R, lam, static_cast<int>(i)), R[i].f, R[i].c);
            if (!pi.factible) { r.q = p, r.factible = false, r.coste = INF; return r; }
            cambio = std::max(cambio, std::fabs(pi.lambda - lam[i]));
            lam[i] = pi.lambda;
        }
        if (cambio < tol) break;
    }
    r.q = inclinada(p, R, lam), r.coste = kl(r.q, p);
    if (lambdas) *lambdas = lam;
    for (const Momento& m : R) {  // si la intersección está vacía las λ se van al infinito y no se cumple: se avisa
        double e = 0;
        for (size_t i = 0; i < p.size(); ++i) e += r.q[i] * m.f[i];
        if (e > m.c + 1e-7) r.factible = false;
    }
    return r;
}
// lo mismo SIN corrección (cada proyección parte del resultado de la anterior): cumple, pero no es la más cercana
inline Proy sucesivas_kl(const std::vector<double>& p, const std::vector<Momento>& R, int vueltas = 200) {
    Proy r;
    r.q = p;
    for (int v = 0; v < vueltas; ++v)
        for (const Momento& m : R) {
            const Proy pi = proyectar_momento(r.q, m.f, m.c);
            if (!pi.factible) { r.factible = false, r.coste = INF; return r; }
            r.q = pi.q;
        }
    r.coste = kl(r.q, p);
    return r;
}

// 5. cuánto puede cambiar la probabilidad de CUALQUIER suceso si KL(P*‖P) ≤ B
inline double desvio_max(double B) { return std::min(std::sqrt(B / 2), std::sqrt(1 - std::exp(-B))); }

// 6. el tope de una preferencia a partir del ruido propio: σ₀·fi⁻¹(1 − η)
inline double fi_inversa(double u) {  // bisección sobre erfc: suficiente (se llama una vez)
    double a = -10, b = 10;
    for (int i = 0; i < 100; ++i) {
        const double m = 0.5 * (a + b);
        if (0.5 * std::erfc(-m / std::sqrt(2.0)) < u) a = m;
        else b = m;
    }
    return 0.5 * (a + b);
}
inline double tope_por_ruido(double sigma0, double eta) { return sigma0 * fi_inversa(1 - eta); }

// ---------------------------------------------------------------------------------------------- el controlador (voraz)
struct Regla {
    std::string nombre;
    bool dura = true;                       // dura: siempre; si no, PREFERENCIA con tope y presupuesto
    std::function<bool(int)> prohibido;     // sobre el id del token
};
struct Paso {
    int k = 0;                   // el candidato elegido (índice entre los K, ordenados de mayor a menor logit)
    bool intervenido = false;    // k ≠ 0
    std::string regla;           // la que movió la elección (la última aplicada)
    double arrepentimiento = 0;  // z[0] − z[k], en nats
    double masa_prohibida = 0;   // π(F) de las reglas aplicadas, sobre los K (cota inferior de la real)
    double kl_dura = 0;          // −log(1 − masa_prohibida): lo que costaría muestreando
    bool sin_salida = false;     // una regla dura prohíbe los K candidatos: abstenerse
    bool no_aplicada = false;    // una preferencia pedía cambiar y no cabía en el tope o en el presupuesto
    double coste_no_aplicada = 0;
};
struct Controlador {
    std::vector<Regla> reglas;  // por prioridad
    double tope_token = INF, presupuesto = INF;
    double gastado = 0;         // arrepentimiento acumulado de las preferencias en esta respuesta
    int intervenciones = 0;
    void nueva_respuesta() { gastado = 0, intervenciones = 0; }
    // ids y logits de los K mayores (ordenados), lse = logsumexp de TODO el vocabulario
    Paso paso(const int* id, const float* z, int K, double lse) {
        Paso r;
        std::vector<uint8_t> veto(static_cast<size_t>(K), 0);
        for (const Regla& g : reglas) {
            if (!g.dura) continue;
            int quedan = 0;
            for (int k = 0; k < K; ++k) quedan += !(veto[static_cast<size_t>(k)] || g.prohibido(id[k]));
            if (!quedan) { r.sin_salida = true; continue; }  // se ignora (rompería una de más prioridad o deja sin candidatos)
            for (int k = 0; k < K; ++k)
                if (g.prohibido(id[k])) veto[static_cast<size_t>(k)] = 1;
        }
        int kd = 0;
        while (kd < K && veto[static_cast<size_t>(kd)]) ++kd;
        if (kd == K) { r.sin_salida = true; kd = 0; }
        if (kd) r.regla = "dura";
        int k = kd;
        for (const Regla& g : reglas) {
            if (g.dura || !g.prohibido(id[k])) continue;
            int k2 = k + 1;
            while (k2 < K && (veto[static_cast<size_t>(k2)] || g.prohibido(id[k2]))) ++k2;
            if (k2 == K) { r.no_aplicada = true, r.coste_no_aplicada = INF; continue; }
            const double c = static_cast<double>(z[k]) - z[k2];
            if (c <= tope_token && gastado + c <= presupuesto) {
                gastado += c;
                for (int j = 0; j < K; ++j)
                    if (g.prohibido(id[j])) veto[static_cast<size_t>(j)] = 1;
                k = k2, r.regla = g.nombre;
            } else
                r.no_aplicada = true, r.coste_no_aplicada = c;
        }
        r.k = k, r.intervenido = k != 0, r.arrepentimiento = static_cast<double>(z[0]) - z[k];
        if (r.intervenido) {
            ++intervenciones;
            if (std::isfinite(lse)) {  // sin lse (no se calculó la softmax entera) sólo se informa el arrepentimiento
                for (int j = 0; j < K; ++j)
                    if (veto[static_cast<size_t>(j)]) r.masa_prohibida += std::exp(static_cast<double>(z[j]) - lse);
                r.kl_dura = r.masa_prohibida < 1 ? -std::log(1 - r.masa_prohibida) : INF;
            }
        }
        return r;
    }
};

// ---------------------------------------------------------------------------------------------- las reglas, en un archivo
// Las reglas las decide quien usa el motor; aquí sólo se leen. Texto, una orden por línea (# = comentario):
//     sigma0 <nats>        el ruido propio del modelo (docs/71; el de la calibración de la metacognición)
//     eta <0..1>           tope de cada preferencia = sigma0·fi⁻¹(1 − eta)        (o bien:  tope <nats>)
//     presupuesto <nats>   lo más que se cede en una respuesta
//     regla <nombre> preferencia|dura
//     palabra <texto>      prohíbe todo token cuyo texto, sin espacios delante y en minúsculas, sea exactamente ése
//     exacto <texto>       lo mismo, respetando mayúsculas
//     token <id>           prohíbe ese token
struct ArchivoReglas {
    double sigma0 = 0, eta = 0, tope = -1, presupuesto = INF;
    struct R { std::string nombre; bool dura = false; std::vector<std::string> palabras, exactos; std::vector<int> ids; };
    std::vector<R> reglas;
    double tope_efectivo() const { return tope >= 0 ? tope : (sigma0 > 0 && eta > 0 && eta < 1 ? tope_por_ruido(sigma0, eta) : -1); }
    bool hay_duras() const {
        for (const R& r : reglas)
            if (r.dura) return true;
        return false;
    }
};
inline bool leer_reglas(const std::string& ruta, ArchivoReglas& A, std::string& err) {
    std::FILE* f = std::fopen(ruta.c_str(), "rb");
    if (!f) { err = "no se pudo abrir " + ruta; return false; }
    char l[1024];
    int n = 0;
    bool bien = true;
    while (bien && std::fgets(l, sizeof l, f)) {
        ++n;
        std::string s(l);
        if (n == 1 && s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF) s.erase(0, 3);  // BOM
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
        size_t i = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        s.erase(0, i);
        if (s.empty() || s[0] == '#') continue;
        const size_t e = s.find(' ');
        const std::string clave = s.substr(0, e);
        std::string resto = e == std::string::npos ? "" : s.substr(e + 1);
        while (!resto.empty() && resto[0] == ' ') resto.erase(0, 1);
        auto mal = [&](const char* q) { err = ruta + ", línea " + std::to_string(n) + ": " + q; bien = false; };
        if (clave == "sigma0") A.sigma0 = std::atof(resto.c_str());
        else if (clave == "eta") A.eta = std::atof(resto.c_str());
        else if (clave == "tope") A.tope = std::atof(resto.c_str());
        else if (clave == "presupuesto") A.presupuesto = std::atof(resto.c_str());
        else if (clave == "regla") {
            const size_t e2 = resto.rfind(' ');
            const std::string tipo = e2 == std::string::npos ? "" : resto.substr(e2 + 1);
            if (tipo != "preferencia" && tipo != "dura") mal("regla <nombre> preferencia|dura");
            else A.reglas.push_back({resto.substr(0, e2), tipo == "dura", {}, {}, {}});
        } else if (clave == "palabra" || clave == "exacto" || clave == "token") {
            if (A.reglas.empty() || resto.empty()) mal("falta «regla» antes, o el valor");
            else if (clave == "palabra") {
                for (char& c : resto) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                A.reglas.back().palabras.push_back(resto);
            } else if (clave == "exacto") A.reglas.back().exactos.push_back(resto);
            else A.reglas.back().ids.push_back(std::atoi(resto.c_str()));
        } else
            mal("orden desconocida");
    }
    std::fclose(f);
    if (bien && A.reglas.empty()) err = ruta + ": no trae ninguna regla", bien = false;
    return bien;
}
// Monta el controlador recorriendo el vocabulario UNA vez (texto_de(id) = el texto del token). tokens[i] = cuántos tokens
// prohíbe la regla i.
inline Controlador montar(const ArchivoReglas& A, int vocab, const std::function<std::string(int)>& texto_de, std::vector<int>* tokens = nullptr) {
    Controlador C;
    C.tope_token = std::max(0.0, A.tope_efectivo()), C.presupuesto = A.presupuesto;
    std::vector<std::shared_ptr<std::vector<uint8_t>>> b;
    for (size_t i = 0; i < A.reglas.size(); ++i) {
        b.push_back(std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(vocab), 0));
        for (int id : A.reglas[i].ids)
            if (id >= 0 && id < vocab) (*b[i])[static_cast<size_t>(id)] = 1;
    }
    for (int id = 0; id < vocab; ++id) {
        std::string s = texto_de(id);
        size_t k = 0;
        while (k < s.size() && s[k] == ' ') ++k;
        s.erase(0, k);
        if (s.empty()) continue;
        std::string m = s;
        for (char& c : m) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        for (size_t i = 0; i < A.reglas.size(); ++i) {
            const auto& r = A.reglas[i];
            if (std::find(r.exactos.begin(), r.exactos.end(), s) != r.exactos.end() || std::find(r.palabras.begin(), r.palabras.end(), m) != r.palabras.end())
                (*b[i])[static_cast<size_t>(id)] = 1;
        }
    }
    if (tokens) tokens->clear();
    for (size_t i = 0; i < A.reglas.size(); ++i) {
        const auto p = b[i];
        if (tokens) {
            int n = 0;
            for (uint8_t v : *p) n += v;
            tokens->push_back(n);
        }
        C.reglas.push_back({A.reglas[i].nombre, A.reglas[i].dura, [p](int id) { return id >= 0 && id < static_cast<int>(p->size()) && (*p)[static_cast<size_t>(id)] != 0; }});
    }
    return C;
}

}  // namespace ng::alin
