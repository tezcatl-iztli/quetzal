// Nex Gen (Claude) — nucleo/qwen4.hpp
// Pasada hacia delante del Qwen4-35B-A3B leyendo el .nexllm v2 con nuestro lector (nxlm2.hpp). Ecuaciones copiadas del
// código de referencia publicado (transformers, models/qwen4_moe/modeling_qwen4_moe.py; config.json del modelo); ver
// docs/15. Todo en float32 (la referencia corre en bf16: diferencias del orden de su redondeo).
//   · Estado de 4 corrientes (4 × 2048): al empezar, la incrustación repetida 4 veces.
//   · Cada capa: [PLE en la capa 1] → conexión «hiper» (norma por corriente, mezcla de rango 256, inyección) →
//     atención lineal Gated DeltaNet (30 capas) o atención completa con puerta (10 capas, l % 4 == 3) → conexión
//     «hiper» → MoE (8 de 256 expertos + experto compartido con puerta).
//   · Al final, el mezclador «hiper» (sin inyección) y lm_head (sin norma aparte).
//   · Atención completa: con menos de 2048 tokens el indexador de la atención dispersa elige TODOS los anteriores
//     (512 grupos de 4 de presupuesto + la cola): es atención causal densa, y es lo que se calcula aquí.
//   · Estado entre llamadas (Estado): historial de tokens, convoluciones, matrices de la regla delta, claves y valores.
//     El mismo código procesa el texto de entrada entero o un token nuevo.
//   · Para medir (docs/16): rutas y pesos del enrutador por capa; `al_moe` entrega la entrada del MoE (calibración);
//     `fuente_expertos` sustituye la lectura de los expertos (9 niveles, base de Hadamard de q9.hpp); `memoria` pone
//     la Kalman diagonal en lugar de la delta en las capas que se diga, y `sombra` la calcula al lado sin usarla.
#pragma once
#include "mates.hpp"  // docs/128: mismos bits en Windows y Linux
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cabeza2.hpp"
#include "certificado.hpp"
#include "freivalds.hpp"
#include "hilos.hpp"
#include "nxlm2.hpp"
#include "q9.hpp"
#include "q4.hpp"
#include "q4e.hpp"
#include "motor/calculo.hpp"
#include "../piezas/toroide/qrope_qwen.hpp"  // docs/99: el núcleo del toroide del usuario (copia) colocando las posiciones

#include "../familias/qwen4/forma.hpp"  // docs/112: la forma del modelo, fuera del núcleo

namespace ng::qwen4 {

// docs/91: giros de RoPE «exactos», a la manera del núcleo del toroide (fase entera): la frecuencia i es una fracción de
// vuelta de 64 bits, c_i = round(2^64 · θ^(−2i/64) / 2π), y la fase de la posición p es p·c_i mod 2^64 (una sola
// multiplicación entera, sin redondeo acumulado); el ángulo y su coseno/seno se calculan en long double y se redondean a
// float al final. Sin la opción (por defecto) los giros son los de siempre: invf en float, p·invf en float, cos/sin float.
inline bool rope_exacto = false;
// docs/99: --rope toroide: los giros los hace el núcleo del toroide del usuario (piezas/toroide: copia literal de
// qrope_exacto.hpp + adaptador): cada cuaternión v' = e^{iα} v e^{jβ} lleva dos planos de Qwen, fase entera mod 2^64, rotación
// en double con un solo redondeo a float. Apagado por defecto (sin él, la huella no cambia). Gana a rope_exacto si están los dos.
inline bool rope_toroide = false;
// docs/100: --kv8: lo que se guarda de K y V (atención completa, ya girado) pasa por 8 bits: por fila de 256 (un token, una
// cabeza kv) escala = máx|x|/127 y q = redondeo(x·127/máx) en [−127, 127]; el valor es escala·q. Motores 97–98: se guardaba
// escala·q en float (kv8_filas, para medir la calidad). Motor 99: se guarda q en int8 y la escala aparte (kv8_guardar,
// Estado::K8/V8/Ke/Ve): ¼ de la memoria y los mismos bits. Apagado por defecto.
inline bool kv8 = false;
inline int kv8_grupo = HD;  // --kv8-g64: una escala por cada 64 números (4 por fila; 272 bytes por fila en vez de 1024)
inline void kv8_filas(float* x, size_t filas, int n) {
    for (size_t f = 0; f < filas; ++f) {
        float* r = x + f * static_cast<size_t>(n);
        float m = 0.f;
        for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(r[i]));
        if (!(m > 0.f) || !std::isfinite(m)) continue;  // fila nula (o con Inf/NaN): se deja tal cual
        const float inv = 127.f / m, esc = m / 127.f;
        for (int i = 0; i < n; ++i) r[i] = esc * static_cast<float>(static_cast<int>(std::nearbyint(r[i] * inv)));
    }
}
// lo mismo, pero guardando q (int8) y la escala de cada grupo al final de q8 y esc (el formato real de --kv8).
// Grupo nulo: escala 0. Grupo con Inf/NaN: escala NaN (todo el grupo sale NaN; kv8_filas lo dejaba tal cual).
inline void kv8_guardar(const float* x, size_t grupos, int n, std::vector<int8_t>& q8, std::vector<float>& esc) {
    const size_t q0 = q8.size(), e0 = esc.size();
    q8.resize(q0 + grupos * static_cast<size_t>(n)), esc.resize(e0 + grupos);
    for (size_t f = 0; f < grupos; ++f) {
        const float* r = x + f * static_cast<size_t>(n);
        int8_t* q = &q8[q0 + f * static_cast<size_t>(n)];
        float m = 0.f;
        for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(r[i]));
        if (!(m > 0.f) || !std::isfinite(m)) {
            esc[e0 + f] = m == 0.f ? 0.f : std::numeric_limits<float>::quiet_NaN();
            std::fill_n(q, n, int8_t{0});
            continue;
        }
        const float inv = 127.f / m;
        esc[e0 + f] = m / 127.f;
        for (int i = 0; i < n; ++i) q[i] = static_cast<int8_t>(static_cast<int>(std::nearbyint(r[i] * inv)));
    }
}
inline void giro_exacto(int pos, int i, float& c, float& s) {
    static const std::array<uint64_t, ROT / 2> C = [] {
        std::array<uint64_t, ROT / 2> r{};
        const long double dos_pi = 6.283185307179586476925286766559L;
        for (int k = 0; k < ROT / 2; ++k)
            r[k] = static_cast<uint64_t>(std::llroundl(std::ldexp(static_cast<long double>(ng::mates::pow(TETA, -2.0 * k / ROT)) / dos_pi, 62))) << 2;
        return r;
    }();
    const uint64_t ph = static_cast<uint64_t>(static_cast<int64_t>(pos)) * C[i];                     // mod 2^64: la vuelta exacta
    const double a = static_cast<double>(std::ldexp(static_cast<long double>(ph), -64) * 6.283185307179586476925286766559L);
    c = static_cast<float>(ng::mates::cos(a)), s = static_cast<float>(ng::mates::sin(a));
}

// docs/112: los núcleos de cálculo genéricos viven en nucleo/motor/calculo.hpp (ng::calculo); aquí se ven como antes
using namespace ng::calculo;
inline float punto_hd(const float* a, const float* b) { return punto_n<HD>(a, b); }
inline float punto_hd_q8(const float* a, const int8_t* q, const float* esc, int G) { return punto_n_q8<HD>(a, q, esc, G); }
inline void sumar_hd(float* o, float p, const float* v) { sumar_n<HD>(o, p, v); }
inline void sumar_hd_q8(float* o, float p, const int8_t* q, const float* esc, int G) { sumar_n_q8<HD>(o, p, q, esc, G); }

// RMSNorm de Qwen4 (x·rsqrt(media(x²)+ε)·(1+w)), por grupos de `g` dentro de cada fila de `n`
inline void rmsnorm_1w(float* x, int filas, int n, int g, const float* w) {
    for (int f = 0; f < filas; ++f)
        for (int a = 0; a < n; a += g) {
            float* v = x + static_cast<size_t>(f) * n + a;
            double s = 0;
            for (int i = 0; i < g; ++i) s += static_cast<double>(v[i]) * v[i];
            const float r = 1.f / std::sqrt(static_cast<float>(s / g) + EPS);
            for (int i = 0; i < g; ++i) v[i] = v[i] * r * (1.f + w[a + i]);
        }
}

// ----------------------------------------------------------------------------- n-gramas (Engram, «ple»)
inline uint64_t splitmix64(uint64_t v) {
    v += 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}
inline std::vector<int64_t> multiplicadores(int64_t semilla = 1234, int ple_indice = 0) {
    const uint64_t max_long = (1ull << 63) - 1, mmax = max_long / VOCAB, mitad = std::max<uint64_t>(1, mmax / 2);
    const uint64_t base = static_cast<uint64_t>(semilla + 10007ll * ple_indice);
    std::vector<int64_t> m;
    for (int i = 0; i < 3; ++i) m.push_back(static_cast<int64_t>(2 * (splitmix64(base + 0x9E3779B97F4A7C15ull * (i + 1)) % mitad) + 1));
    return m;
}
inline bool es_primo(int64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (int64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}
inline std::vector<int64_t> tamanos_cabezas(int cabezas = 16, int64_t base = 10000000) {
    std::vector<int64_t> t;
    int64_t p = base - 1;
    for (int h = 0; h < cabezas; ++h) {
        ++p;
        while (!es_primo(p)) ++p;
        t.push_back(p);
    }
    return t;
}

// ----------------------------------------------------------------------------- el modelo
constexpr int KC_PASO = 32;  // números por cabeza de la Kalman consistente (ver paso_memoria, modos 4–6, y paso_banco, modo 7)
struct Estado {
    std::vector<int> historia;                 // todos los tokens vistos
    std::vector<std::vector<float>> conv;      // atención lineal: las 3 últimas filas qkv (3 × 8192)
    std::vector<std::vector<float>> S;         // atención lineal: 32 × 128 × 128
    std::vector<std::vector<float>> K, V;      // atención completa: pos × 512 (vacías con --kv8)
    // docs/100 --kv8: K y V en 8 bits de verdad: q (pos × 512 int8) y una escala por grupo de kv8_grupo números; el valor
    // es escala·q, el mismo float que daba kv8_filas (mismos bits). Con --kv8 se usan éstas y K, V quedan vacías.
    std::vector<std::vector<int8_t>> K8, V8;
    std::vector<std::vector<float>> Ke, Ve;
    std::vector<float> ple_conv;               // PLE: las 9 últimas filas normalizadas (9 × 8192)
    std::vector<std::vector<float>> PI;        // Kalman diagonal: incertidumbre por dimensión de clave (32 × 128)
    std::vector<std::vector<float>> S_sombra[2], PI_sombra[2];  // memorias «sombra» (modos 1 y 2), sólo para medir
    std::vector<std::vector<double>> KC;       // docs/44: Kalman consistente, KC_PASO números por cabeza (modos 4, 5 y 6)
    // docs/69: posición del RoPE = índice en la historia + desfase. Con sólo texto vale 0 (los mismos bits de siempre);
    // una imagen de gh × gw tokens ocupa max(gh, gw) posiciones (M-RoPE), así que el texto de después se desplaza
    int desfase = 0;
    void iniciar() {
        historia.clear();
        desfase = 0;
        conv.assign(CAPAS, std::vector<float>(3 * LQKV, 0.f));
        S.assign(CAPAS, {});
        K.assign(CAPAS, {}), V.assign(CAPAS, {});
        K8.assign(CAPAS, {}), V8.assign(CAPAS, {}), Ke.assign(CAPAS, {}), Ve.assign(CAPAS, {});
        PI.assign(CAPAS, {});
        for (int m = 0; m < 2; ++m) S_sombra[m].assign(CAPAS, {}), PI_sombra[m].assign(CAPAS, {});
        KC.assign(CAPAS, {});
        for (int l = 0; l < CAPAS; ++l)
            if (!capa_completa(l))
                S[l].assign(static_cast<size_t>(LV) * LKD * LVD, 0.f), PI[l].assign(static_cast<size_t>(LV) * LKD, 1.f),
                    KC[l].assign(static_cast<size_t>(LV) * KC_PASO, 0.0);
        ple_conv.assign(9 * DH, 0.f);
    }
};

// motor 117 (docs/108 §10): marca para DESHACER unas pocas pasadas hacia delante (seguir otro camino un par de tokens y
// volver al punto de partida). K y V sólo crecen por el final, así que basta su tamaño; lo recurrente (la memoria S de la
// atención lineal, 30 capas × 32 × 128 × 128 floats ≈ 63 MB, y conv, PI, KC, PLE) se copia entero. volver() deja el
// estado con los mismos bits que tenía al marcar: lo que se genera después no cambia.
struct Marca {
    size_t historia = 0;
    int desfase = 0;
    std::vector<std::vector<float>> conv, S, PI;
    std::vector<std::vector<float>> S_sombra[2], PI_sombra[2];
    std::vector<std::vector<double>> KC;
    std::vector<float> ple_conv;
    std::vector<size_t> nK, nV, nK8, nV8, nKe, nVe;
};
inline void marcar(const Estado& E, Marca& m) {
    m.historia = E.historia.size(), m.desfase = E.desfase;
    m.conv = E.conv, m.S = E.S, m.PI = E.PI, m.KC = E.KC, m.ple_conv = E.ple_conv;
    for (int k = 0; k < 2; ++k) m.S_sombra[k] = E.S_sombra[k], m.PI_sombra[k] = E.PI_sombra[k];
    auto tam = [](const auto& v, std::vector<size_t>& n) {
        n.resize(v.size());
        for (size_t l = 0; l < v.size(); ++l) n[l] = v[l].size();
    };
    tam(E.K, m.nK), tam(E.V, m.nV), tam(E.K8, m.nK8), tam(E.V8, m.nV8), tam(E.Ke, m.nKe), tam(E.Ve, m.nVe);
}
inline void volver(Estado& E, const Marca& m) {
    E.historia.resize(m.historia), E.desfase = m.desfase;
    E.conv = m.conv, E.S = m.S, E.PI = m.PI, E.KC = m.KC, E.ple_conv = m.ple_conv;
    for (int k = 0; k < 2; ++k) E.S_sombra[k] = m.S_sombra[k], E.PI_sombra[k] = m.PI_sombra[k];
    auto rec = [](auto& v, const std::vector<size_t>& n) {
        for (size_t l = 0; l < v.size() && l < n.size(); ++l) v[l].resize(n[l]);
    };
    rec(E.K, m.nK), rec(E.V, m.nV), rec(E.K8, m.nK8), rec(E.V8, m.nV8), rec(E.Ke, m.nKe), rec(E.Ve, m.nVe);
}
// para comprobarlo: ¿son dos estados iguales bit a bit? (los floats se comparan por sus bytes)
inline bool mismo_estado(const Estado& a, const Estado& b) {
    auto ig = [](const auto& x, const auto& y) {
        if (x.size() != y.size()) return false;
        for (size_t l = 0; l < x.size(); ++l)
            if (x[l].size() != y[l].size() || (!x[l].empty() && std::memcmp(x[l].data(), y[l].data(), x[l].size() * sizeof(x[l][0])) != 0)) return false;
        return true;
    };
    if (a.historia != b.historia || a.desfase != b.desfase) return false;
    if (a.ple_conv.size() != b.ple_conv.size() || (!a.ple_conv.empty() && std::memcmp(a.ple_conv.data(), b.ple_conv.data(), a.ple_conv.size() * sizeof(float)) != 0)) return false;
    for (int k = 0; k < 2; ++k)
        if (!ig(a.S_sombra[k], b.S_sombra[k]) || !ig(a.PI_sombra[k], b.PI_sombra[k])) return false;
    return ig(a.conv, b.conv) && ig(a.S, b.S) && ig(a.PI, b.PI) && ig(a.KC, b.KC) && ig(a.K, b.K) && ig(a.V, b.V) && ig(a.K8, b.K8) && ig(a.V8, b.V8) && ig(a.Ke, b.Ke) && ig(a.Ve, b.Ve);
}

// docs/100: posiciones guardadas en la capa l (float o --kv8)
inline size_t kv_posiciones(const Estado& E, int l) {
    return kv8 ? E.Ke[l].size() / (static_cast<size_t>(NKV) * (HD / kv8_grupo)) : E.K[l].size() / (static_cast<size_t>(NKV) * HD);
}
// K y V de la capa l en float (para las pasadas hacia atrás): con --kv8 se reconstruyen en kf/vf (escala·q, los mismos
// floats que usa la atención); sin él, punteros a lo guardado
inline void kv_float(const Estado& E, int l, std::vector<float>& kf, std::vector<float>& vf, const float*& Kc, const float*& Vc) {
    if (!kv8) { Kc = E.K[l].data(), Vc = E.V[l].data(); return; }
    const size_t n = E.K8[l].size();
    kf.resize(n), vf.resize(n);
    for (size_t i = 0; i < n; ++i)
        kf[i] = E.Ke[l][i / kv8_grupo] * static_cast<float>(E.K8[l][i]), vf[i] = E.Ve[l][i / kv8_grupo] * static_cast<float>(E.V8[l][i]);
    Kc = kf.data(), Vc = vf.data();
}

struct Medidas {
    double s_leer = 0, s_calc = 0;
    double s_expertos = 0, s_ngramas = 0;  // partes de s_leer: expertos (con su desempaquetado) y tablas de n-gramas
    double s_rec = 0;                      // parte de s_calc: la recurrencia de la memoria de las capas lineales
    uint64_t expertos_leidos = 0;
    uint64_t adelantadas = 0, adelanto_roto = 0;  // piezas densas tomadas de la lectura adelantada; veces que se paró (docs/19)
    // docs/20: el hilo lector, tiempo leyendo y tiempo esperando sitio en la cola; piezas servidas desde la RAM fija;
    // vectores pequeños (normas, conv1d…) servidos desde la RAM
    double s_lector = 0, s_lector_lleno = 0;
    uint64_t residentes = 0, pequenos = 0;
    double s_verificar = 0;  // docs/30 §1: la comprobación de Freivalds de los logits (fuera de s_calc)
    double s_certificar = 0; // docs/32 §4: el certificado de la decisión (fuera de s_calc)
    double s_atras = 0;      // docs/33 §2: la pasada hacia atrás (todo incluido)
};

// Un paso de la memoria de una cabeza de valor (docs/16 §3). S: 128 × 128 ([i clave][j valor]); km, g: 128 de trabajo;
// o: la lectura Sᵀq. Devuelve ‖e‖², el error de predicción de v ANTES de escribir (e = v − dec·S k).
//   modo 0: la regla delta del modelo (S ← dec·S + β k eᵀ), con las operaciones en el mismo orden que antes.
//   modo 1: Kalman diagonal (nucleo/kalman.hpp, KDiagRapida) con los MISMOS α = dec y β del modelo y sin parámetros
//           nuevos: r = (1 − β)/β y ρ = 1 − α², π₀ = 1. Con π ≡ 1 es exactamente la delta; π baja en las direcciones
//           ya escritas. π' = α²π + ρ; p = π'⊙k; s = r + kᵀp; g = p/s; S ← αS + g eᵀ; π ← π' − p⊙p/s.
//   modo 2: igual, pero la fuerza es la de la delta: g = β·p/(kᵀp) (sólo cambia la DIRECCIÓN de la escritura).
//   modo 3: control: la delta con β multiplicada por una constante c (variable de entorno QWEN4_BETA_ESC).
//   modo 4 (docs/44): Kalman diagonal CONSISTENTE. Si el filtro está bien especificado, la innovación ν = v − αSk
//           cumple E[‖ν‖²/d_v] = σ²·(x + κ·r), con x = kᵀπ'k (lo que ya se sabe de esa dirección) y r = (1 − β)/β el
//           ruido que dice el modelo en cada token. σ² y κ se estiman por cabeza con mínimos cuadrados ponderados
//           (pesos 1/(x + κr)²: la varianza de un χ² crece con el cuadrado de su media) sobre todos los pasos vistos,
//           y se escribe con r' = κ·r. Sin constantes elegidas a mano: sustituye la perilla global β·c de docs/17 por un
//           κ por cabeza que sale de los datos (16 pasos de arranque con κ = 1; κ ∈ [1/16, 16]).
//   modo 5: igual que el 1 (κ = 1 al escribir), pero estima κ: diagnóstico de cuánto le pide la consistencia a cada cabeza.
//   modo 6 (docs/44 §6): α Y κ CONSISTENTES. Además del ruido de lectura (κ), estima la escala del ruido de proceso η por
//           cabeza: α_ef² = 1 − η(1 − α²) (η = 1 es el modelo; a primer orden η = γ de la perilla α^γ de docs/17, porque
//           1 − α^(2γ) ≈ γ(1 − α²)). Con π' = α_ef²π + (1 − α_ef²), la varianza prevista de la innovación es
//           x = a + η·b, a = kᵀπk (π antes del paso), b = (1 − α²)·kᵀ(1 − π)k; y E[‖ν‖²/d_v] = σ²(a + η b + κ r).
//           (σ², σ²η, σ²κ) por mínimos cuadrados ponderados 3 × 3, pesos 1/(a + ηb + κr)²; η, κ ∈ [1/16, 16]. El
//           mismo α_ef decae S (la media) y π (la incertidumbre), como en un filtro bien especificado.
//   st (modos 4–6): KC_PASO números por cabeza. Modos 4 y 5: sumas ponderadas xx, xr, rr, xy, ry en st[0..4]. Todos: pasos
//           st[5], κ actual st[6]. Modo 6: η actual st[7]; sumas aa, ab, ar, bb, br, rr, ay, by, ry, yy en st[8..17]; errores
//           típicos de η y κ en st[18], st[19]. Con claves densas η tiene poca palanca (b ≪ a); por eso η y κ se contraen
//           hacia 1 con su propio error típico: x ← 1 + (x̂ − 1)·máx(0, 1 − e.t.²/(x̂ − 1)²) (James–Stein de parte positiva).
inline float escala_beta() {
    static const float c = std::getenv("QWEN4_BETA_ESC") ? static_cast<float>(std::atof(std::getenv("QWEN4_BETA_ESC"))) : 1.f;
    return c;
}
inline double paso_memoria(int modo, float* S, float* pi, const float* q, const float* k, const float* v, float beta, float dec, float* km, float* g,
                           float* o, double* st = nullptr) {
    const double rho_m = 1.0 - static_cast<double>(dec) * dec;  // ρ del modelo (antes de η)
    if (modo == 6 && st) dec = static_cast<float>(std::sqrt(std::max(0.0, 1.0 - (st[5] > 0 ? st[7] : 1.0) * rho_m)));
    std::fill(km, km + LVD, 0.f);
    for (int i = 0; i < LKD; ++i) {
        float* Si = S + static_cast<size_t>(i) * LVD;
        for (int j = 0; j < LVD; ++j) Si[j] *= dec, km[j] += Si[j] * k[i];
    }
    double e2 = 0;
    for (int j = 0; j < LVD; ++j) { const float e = v[j] - km[j]; e2 += static_cast<double>(e) * e; }
    if (modo == 3) beta *= escala_beta(), modo = 0;  // control: la delta con β·c (QWEN4_BETA_ESC)
    if (modo == 0) {
        for (int j = 0; j < LVD; ++j) km[j] = (v[j] - km[j]) * beta;
        for (int i = 0; i < LKD; ++i) g[i] = k[i];
    } else {
        for (int j = 0; j < LVD; ++j) km[j] = v[j] - km[j];
        const float a2 = dec * dec, rho = 1.f - a2;
        float r = (1.f - beta) / std::max(beta, 1e-6f);
        double pk = 0, pa = 0, kk = 0;
        if (modo == 6 && st)
            for (int i = 0; i < LKD; ++i) { const double k2 = static_cast<double>(k[i]) * k[i]; pa += pi[i] * k2, kk += k2; }
        for (int i = 0; i < LKD; ++i) pi[i] = a2 * pi[i] + rho, g[i] = pi[i] * k[i], pk += static_cast<double>(g[i]) * k[i];
        if (modo == 6 && st) {
            const double y = e2 / LVD, xa = pa, xb = rho_m * std::max(0.0, kk - pa), rr = r;
            double eta = st[5] > 0 ? st[7] : 1.0, kap = st[5] > 0 ? st[6] : 1.0;
            const double den = xa + eta * xb + kap * rr, w = 1.0 / std::max(den * den, 1e-30);
            double* M = st + 8;  // aa ab ar bb br rr ay by ry
            M[0] += w * xa * xa, M[1] += w * xa * xb, M[2] += w * xa * rr, M[3] += w * xb * xb, M[4] += w * xb * rr, M[5] += w * rr * rr;
            M[6] += w * xa * y, M[7] += w * xb * y, M[8] += w * rr * y, M[9] += w * y * y, st[5] += 1;
            const double c00 = M[3] * M[5] - M[4] * M[4], c01 = M[2] * M[4] - M[1] * M[5], c02 = M[1] * M[4] - M[2] * M[3],
                         c11 = M[0] * M[5] - M[2] * M[2], c12 = M[1] * M[2] - M[0] * M[4], c22 = M[0] * M[3] - M[1] * M[1];
            const double det = M[0] * c00 + M[1] * c01 + M[2] * c02;
            if (st[5] >= 16 && det > 1e-9 * M[0] * M[3] * M[5]) {
                const double A = (c00 * M[6] + c01 * M[7] + c02 * M[8]) / det, B = (c01 * M[6] + c11 * M[7] + c12 * M[8]) / det,
                             C = (c02 * M[6] + c12 * M[7] + c22 * M[8]) / det;
                if (A > 0) {
                    // error típico de η = B/A y κ = C/A (método delta; varianza residual medida, no supuesta χ²), y contracción
                    // de parte positiva hacia el modelo (η = κ = 1): sólo se aparta de 1 lo que los datos sostienen
                    const double s2 = std::max(0.0, M[9] - (A * M[6] + B * M[7] + C * M[8])) / std::max(1.0, st[5] - 3);
                    const double e0 = B / A, k0 = C / A, iA2 = s2 / (A * A * det);
                    const double ve = iA2 * (c11 - 2 * e0 * c01 + e0 * e0 * c00), vk = iA2 * (c22 - 2 * k0 * c02 + k0 * k0 * c00);
                    auto contraer = [](double x, double v) { const double d = x - 1; return d * d > 0 ? 1 + d * std::max(0.0, 1 - std::max(0.0, v) / (d * d)) : 1.0; };
                    eta = std::clamp(contraer(e0, ve), 1.0 / 16, 16.0), kap = std::clamp(contraer(k0, vk), 1.0 / 16, 16.0);
                    st[18] = std::sqrt(std::max(0.0, ve)), st[19] = std::sqrt(std::max(0.0, vk));
                }
            }
            st[6] = kap, st[7] = eta;
            r = static_cast<float>(kap * rr);
        }
        if ((modo == 4 || modo == 5) && st) {
            const double y = e2 / LVD, x = pk, rr = r;
            double kap = st[5] > 0 ? st[6] : 1.0;
            const double den = x + kap * rr, w = 1.0 / std::max(den * den, 1e-30);
            st[0] += w * x * x, st[1] += w * x * rr, st[2] += w * rr * rr, st[3] += w * x * y, st[4] += w * rr * y, st[5] += 1;
            const double det = st[0] * st[2] - st[1] * st[1];
            if (st[5] >= 16 && det > 1e-9 * st[0] * st[2]) {
                const double A = (st[2] * st[3] - st[1] * st[4]) / det, B = (st[0] * st[4] - st[1] * st[3]) / det;
                if (A > 0 && B > 0) kap = std::clamp(B / A, 1.0 / 16, 16.0);
            }
            st[6] = kap;
            if (modo == 4) r = static_cast<float>(kap * rr);
        }
        const double s = r + pk;
        const float f = static_cast<float>(modo != 2 ? 1.0 / std::max(s, 1e-30) : beta / std::max(pk, 1e-30));
        for (int i = 0; i < LKD; ++i) {
            const float p = g[i];
            pi[i] = std::max(0.f, pi[i] - static_cast<float>(p * static_cast<double>(p) / std::max(s, 1e-30)));
            g[i] = p * f;
        }
    }
    std::fill(o, o + LVD, 0.f);
    for (int i = 0; i < LKD; ++i) {
        float* Si = S + static_cast<size_t>(i) * LVD;
        for (int j = 0; j < LVD; ++j) Si[j] += g[i] * km[j], o[j] += Si[j] * q[i];
    }
    return e2;
}

// modo 7 (docs/44 §6.3): α por SELECCIÓN PREDICTIVA. Banco de BANCO filtros por cabeza, cada uno la Kalman consistente en κ
// (modo 4) con α_m² = 1 − η_m(1 − α²); cada token se lee del filtro con menor error de predicción acumulado Σ‖ν‖² (método
// del error de predicción, robusto a que π diagonal no describa bien el error real; filtros múltiples de Magill). Todos
// escriben en cada token. S[m], pi[m]: estado de cada filtro; st: 8 números (modo 4) por filtro en st[8m..], pérdidas en
// st[24+m], η elegido en st[27]. Empates: gana el modelo (η = 1). Devuelve ‖ν‖² del filtro leído.
constexpr int BANCO = 3;
constexpr double BANCO_ETA[BANCO] = {0.5, 1.0, 2.0};
inline double paso_banco(float* const* S, float* const* pi, const float* q, const float* k, const float* v, float beta, float dec, float* km,
                         float* g, float* o, float* o_aux, double* st) {
    int mejor = 1;
    for (int m = 0; m < BANCO; ++m)
        if (st[24 + m] < st[24 + mejor]) mejor = m;
    const double rho = 1.0 - static_cast<double>(dec) * dec;
    double e_mejor = 0;
    for (int m = 0; m < BANCO; ++m) {
        const float dm = static_cast<float>(std::sqrt(std::max(0.0, 1.0 - BANCO_ETA[m] * rho)));
        const double e = paso_memoria(4, S[m], pi[m], q, k, v, beta, dm, km, g, m == mejor ? o : o_aux, st + 8 * m);
        st[24 + m] += e;
        if (m == mejor) e_mejor = e;
    }
    st[27] = BANCO_ETA[mejor];
    return e_mejor;
}

class Modelo {
public:
    explicit Modelo(nxlm2::Modelo& M) : M_(M) {}
    ~Modelo() {
        esperar_ngramas();
        parar_adelanto();
        liberar_residentes();
    }
    Modelo(const Modelo&) = delete;
    Modelo& operator=(const Modelo&) = delete;
    Medidas med;
    bool traza = false;
    std::vector<std::vector<int>> rutas;  // expertos elegidos por (capa, token) de la última llamada: [capa][t*8+j]
    std::vector<std::vector<float>> pesos_ruta;  // y sus pesos renormalizados, igual
    // al_moe(capa, x, T): la entrada del MoE (T × 2048) de cada capa, con rutas[capa] ya puestas (calibración)
    std::function<void(int, const std::vector<float>&, int)> al_moe;
    // docs/55 §3 (GPTQ): al_lineal(capa, cual, X, T, K): entrada de in_proj_qkv/z (cual 0, K = 2048) y de out_proj
    // (cual 1, K = 4096) de cada capa lineal, para acumular H = XᵀX
    std::function<void(int, int, const std::vector<float>&, int, int)> al_lineal;
    // docs/110 §18 (sensibilidad, motor 126): al_lineal_atras(capa, cual, G, W, N) en lineal_atras_filas: el gradiente en
    // la SALIDA de in_proj_qkv (cual 0, N = 8192), de in_proj_z (cual 1, N = 4096) y de out_proj (cual 2, N = 2048), W
    // filas. Con al_lineal (las entradas) da g·ΔW·x por fila: la Fisher de cada matriz con el error real. Sin él, nada cambia.
    std::function<void(int, int, const float*, int, int)> al_lineal_atras;
    // docs/36 §1: al_enrutador(capa, x, T, lg, q, esc): la entrada del MoE, los T × 256 logits del enrutador tal como
    // los calculó el núcleo y, si el enrutador está en int8g64, sus enteros (256 × 2048) y escalas (256 × 32); si no, nullptr
    std::function<void(int, const std::vector<float>&, int, const std::vector<float>&, const int8_t*, const float*)> al_enrutador;
    // docs/36 §1: el enrutador (mlp.gate.weight) del .nexllm original (bf16) aunque haya `denso`
    bool enrutador_original = false;
    // docs/36 §2: sesgo sólo de selección. sesgo_ruta(capa, t, b) rellena b[256] para el token t de la llamada (los
    // anteriores ya tienen rutas[capa]) y devuelve true; false = la ruta de siempre (sin tocar: los mismos bits).
    // Los pesos no cambian de fórmula. Cuenta las rutas con sesgo y cuántas cambian frente a la de siempre.
    std::function<bool(int, int, float*)> sesgo_ruta;
    long sesgo_rutas = 0, sesgo_cambios = 0, sesgo_expertos = 0;
    // docs/38: sesgo sumado a los logits del enrutador ([capa][256]; vacío = nada): cambia la elección Y los pesos
    std::vector<std::vector<float>> sesgo_logits;
    // docs/38: al_compartido(capa, h, o, T): h = la activación del experto compartido (T × 512, la entrada de su
    // down_proj) y o su salida (T × 2048, antes de la puerta), que se puede tocar (una edición o un δ de prueba)
    std::function<void(int, const std::vector<float>&, std::vector<float>&, int)> al_compartido;
    // docs/42: al_experto(capa, e, lista, h, ldh, sal): por cada experto enrutado e, lista = (token, peso) de sus nt
    // tokens, h = su activación (nt × 512 con paso ldh, la entrada de su down_proj, girada si girados) y sal su salida
    // (nt × 2048, antes del peso), que se puede tocar (edición repartida entre expertos). Vacío = los mismos bits.
    std::function<void(int, int, const std::vector<std::pair<int, float>>&, const float*, size_t, float*)> al_experto;
    // fuente_expertos(capa, e0, n, gate_up, down): los expertos e0…e0+n−1 en float (n × 1024 × 2048 y n × 2048 × 512)
    // en lugar de leerlos del .nexllm. Con girados = true vienen en la base de Hadamard de nucleo/q9.hpp y se gira la
    // entrada (x una vez por capa; la activación de cada experto antes de down).
    std::function<bool(int, int, int, float*, float*)> fuente_expertos;
    bool girados = false;
    // fuente_empaquetada(capa, e0, n, registros): punteros a los registros .q9 de los expertos e0…e0+n−1 (válidos hasta
    // la llamada siguiente). Con ≤ 16 tokens en la pasada, el MoE multiplica directamente sobre las palabras de 9
    // niveles (q9::producto) en lugar de desempaquetar a float (docs/18). Necesita girados = true.
    std::function<bool(int, int, int, std::vector<const uint8_t*>&)> fuente_empaquetada;
    // docs/110 §8 (motor 118, «autofagia»): experto8(capa, e) = el registro de 8 bits del experto si está PROMOVIDO
    // (nucleo/q4e.hpp, Forma8), o nullptr. Con expertos de 4 bits, el producto directo usa ese registro en lugar del de
    // 4 bits: mismo cálculo, con el doble de bits por peso. Vacío = los mismos bits de siempre.
    std::function<const uint8_t*(int, int)> experto8;
    uint64_t usos8 = 0, usos4 = 0;  // productos (experto, token) hechos con 8 y con 4 bits desde que arrancó
    // docs/110 §4 (motor 119): niveles4 = la tabla de 16 niveles del archivo de expertos de 4 bits (Lloyd–Max), si la
    // trae; el código c vale niveles4[c] en vez de c − 8. nullptr = la rejilla uniforme de siempre, los mismos bits.
    const int8_t* niveles4 = nullptr;
    // docs/110 §8: contador de uso de los expertos. Con uso_masa de CAPAS × EXPERTOS (y uso_veces igual), cada pasada
    // suma la masa Σ w² y las veces de cada experto enrutado. Vacío = no se cuenta.
    std::vector<double> uso_masa;
    std::vector<uint64_t> uso_veces;
    uint64_t uso_tokens = 0;
    // anunciar_expertos(capa, usados): antes de leer los expertos de una capa, la lista entera (en orden) — la caché
    // protege a los que ya tiene (nucleo/cache_expertos.hpp, docs/24 §3). Se llama nada más enrutar, antes del experto
    // compartido, para que quien sirve los expertos pueda pedir ya al disco los que falten (docs/27)
    std::function<void(int, const std::vector<int>&)> anunciar_expertos;
    // docs/28 §1. estado_experto(capa, e): −1 si la capa no está «preparada» (sus expertos pedidos todos al anunciarla,
    // con punteros válidos durante toda la capa), 1 si los bytes de e ya están, 0 si aún se leen. Con él, el producto
    // directo calcula primero los expertos que ya están, guarda cada salida y las suma a y en el orden de siempre:
    // las mismas sumas en el mismo orden, el mismo resultado bit a bit.
    std::function<int(int, int)> estado_experto;
    // docs/120: expertos repartidos con la tarjeta de video, al escribir (un token por pasada, expertos de 4 bits). El modelo no
    // sabe de tarjetas: lo pone el programa. video_elegir(capa, usados, van) dice cuáles van a la tarjeta ANTES de pedir nada
    // al disco; video_empezar los lanza (x ya girada y redondeada) y la CPU hace los demás mientras; video_terminar suma su
    // salida a y. Un false en cualquiera de las dos: esos expertos los hace la CPU. video_visto ofrece el registro de un experto
    // que acaba de pasar por la CPU, y video_cpu lo que tardó la CPU en los suyos (leer y calcular). Vacío = los mismos bits.
    std::function<void(int, const std::vector<int>&, std::vector<int>&)> video_elegir;
    std::function<bool(int, const float*, const std::vector<int>&, const float*)> video_empezar;
    std::function<bool(float*)> video_terminar;
    std::function<void(int, int, const uint8_t*)> video_visto;
    std::function<void(int, double)> video_cpu;
    // docs/28 §2. predecir_expertos(capa destino, distancia, lista): en la capa l, el enrutador de la capa l+d (copia
    // guardada en la pasada anterior) aplicado a la entrada del MoE de la capa l; la lista va ordenada por el puesto
    // (el mejor puesto de los T tokens), hasta 32 por token. Sólo informa: no cambia ninguna cuenta del motor.
    std::function<void(int, int, const std::vector<int>&)> predecir_expertos;
    // docs/30 §1: comprobación de Freivalds de los logits que recibe el muestreador (nucleo/freivalds.hpp). La primera
    // llamada a cabeza acumula s = Wᵀr; desde ahí, cada llamada deja su veredicto. Semilla: la pone quien llama.
    Freivalds* verificar_logits = nullptr;
    uint64_t verificar_semilla = 0x5EED;
    Freivalds::Veredicto veredicto_logits;
    int fallo_fila = -1;      // sólo para probar: se suma fallo_delta al logit de esa fila (todos los tokens)
    float fallo_delta = 0.f;
    // docs/30 §3–4: el estado que entra a la atención (punto 0) y al MoE (punto 1) de cada capa, T × 2048, por
    // referencia: quien lo reciba puede medirlo (ajustar direcciones o borradores) o cambiarlo (aplicarlos). Sin gancho,
    // nada cambia.
    std::function<void(int, int, std::vector<float>&, int)> al_estado;
    // docs/32 §4 (F6): certificado de que el argmax de la ÚLTIMA fila de cada llamada a cabeza no lo cambia el redondeo
    // (nucleo/certificado.hpp). Sin él, nada cambia.
    Certificado* certificar = nullptr;
    Certificado::Veredicto veredicto_decision;
    // docs/32 §3 (F3): atribución directa. Con `atribuir`, cada pasada deja en `componentes` lo que cada pieza sumó a
    // las 4 corrientes en la ÚLTIMA fila: la incrustación, los n-gramas (capa 1), la mezcla de cada capa (atención o
    // DeltaNet), el experto compartido y cada experto (con su peso). La mezcla final es lineal en las corrientes con
    // sus normas y puertas congeladas: logit = Σ_s Σ_i coef_s,i · w_i · H_s,i, y H = Σ componentes (identidad).
    enum TipoComponente { C_INCRUSTACION = 0, C_NGRAMAS = 1, C_MEZCLA = 2, C_COMPARTIDO = 3, C_EXPERTO = 4 };
    struct Componente {
        int capa = -1, tipo = 0, experto = -1;
        std::vector<float> v;              // D (se inyecta con inj en cada corriente) o DH (por corriente)
        float inj[HC] = {1.f, 1.f, 1.f, 1.f};
    };
    bool atribuir = false;
    std::vector<Componente> componentes;
    std::vector<float> coef_final, H_final;  // DH: coeficientes congelados de la mezcla final y estado antes de ella
    // contrafactual (efecto total): en la última fila se resta `factor` veces ese componente (capa, tipo, experto);
    // factor 1 = quitarlo; −1 = nada. Con factor ±ε da la derivada por diferencias centradas (docs/33 §2).
    struct Quitar { int capa = -1, tipo = -1, experto = -1; float factor = 1.f; };
    Quitar quitar;
    bool quita(int l, int tipo, int e = -1) const { return quitar.capa == l && quitar.tipo == tipo && (tipo != C_EXPERTO || quitar.experto == e); }
    // docs/33 §2: la pasada hacia atrás. Con `cinta`, adelante() guarda lo que hace falta de la ÚLTIMA fila; atras()
    // da el gradiente del logit de un token respecto al estado de las 4 corrientes (DH) justo después de cada
    // inyección: así el efecto total de TODOS los componentes, linealizado, sale de una sola pasada:
    //     efecto(c) ≈ Σ_s inj_s·⟨g_punto,s , v_c⟩   (lo que cambia el logit al quitar c, a primer orden).
    // Rutas del MoE fijas (la elección de los 8 es escalonada); los pesos de la ruta sí se derivan. Sólo la memoria
    // delta del modelo sin ajustes (memoria = 0, β y α sin tocar). Sin `cinta`, nada cambia.
    bool cinta = false;
    // docs/37: con cinta, guardar también las W últimas filas de la llamada (W ≥ 2) para atras_filas; 1 = sólo la última
    int cinta_filas = 1;
    // docs/37: prueba por diferencias: tras_moe(capa, H, T) puede tocar H justo después de inyectar el MoE de la capa
    std::function<void(int, std::vector<float>&, int)> tras_moe;
    // docs/122: al acabar una pasada, sus tokens y las 4 corrientes tras la última capa (T × 8192), antes de la mezcla final
    // (es la entrada de la cabeza MTP). Sólo se mira.
    std::function<void(const std::vector<int>&, const std::vector<float>&)> al_final;
    std::function<void()> al_empezar;  // docs/123: antes de cada pasada, sin nada de los expertos en uso (la caché puede cambiar de tamaño)
    struct Gradientes {
        std::vector<float> inicio, ngramas;            // DH: el estado inicial (la incrustación) y tras los n-gramas
        std::vector<std::vector<float>> mezcla, moe;   // [capa] DH: tras inyectar la mezcla y tras inyectar el MoE
        double s = 0;                                  // segundos
    };
    // docs/34 §1: varios canales en UNA pasada (cada peso se lee una vez para todos). Un canal es el logit de tok
    // (capa = −1) o el margen r_a − r_b de los logits del enrutador de una capa (a = el 8.º elegido, b = el mejor de
    // los no elegidos: ruta_ult). El canal de un margen es 0 por encima de su capa y empieza en la entrada de su MoE.
    // al_punto(punto, capa, g): g = B × DH con el gradiente de cada canal justo tras esa inyección; punto 0 = el estado
    // inicial, 1 = tras los n-gramas (capa 1), 2 = tras la mezcla de `capa`, 3 = tras el MoE de `capa`.
    struct Canal { int capa = -1, a = -1, b = -1; };
    bool atras(Estado& E, int tok, const std::vector<Canal>& canales, const std::function<void(int, int, const std::vector<float>&)>& al_punto, double* seg = nullptr) {
        if (!cinta || static_cast<int>(cinta_capas_.size()) != CAPAS || H_final.size() != static_cast<size_t>(DH) || canales.empty()) return false;
        const double t0 = ahora();
        const int B = static_cast<int>(canales.size());
        std::vector<float> gH(static_cast<size_t>(B) * DH, 0.f), gy(static_cast<size_t>(B) * D), gx(static_cast<size_t>(B) * D), ginj(static_cast<size_t>(B) * HC),
            t(static_cast<size_t>(B) * DH);
        {  // los canales del logit empiezan en la mezcla final
            std::vector<float> w, gs(static_cast<size_t>(B) * D, 0.f);
            if (!fila_lm(tok, w)) return false;
            for (int b = 0; b < B; ++b)
                if (canales[b].capa < 0) std::copy(w.begin(), w.end(), &gs[static_cast<size_t>(b) * D]);
            if (!hiper_atras(B, "model.language_model.hyper_connection_mixer.", H_final.data(), gs.data(), nullptr, gH.data())) return false;
        }
        auto inyeccion_atras = [&](const std::vector<float>& y, const float* inj) {
            for (int b = 0; b < B; ++b) {
                const float* g = &gH[static_cast<size_t>(b) * DH];
                for (int i = 0; i < D; ++i) {
                    float s = 0;
                    for (int c = 0; c < HC; ++c) s += inj[c] * g[c * D + i];
                    gy[static_cast<size_t>(b) * D + i] = s;
                }
                for (int c = 0; c < HC; ++c) {
                    double s = 0;
                    for (int i = 0; i < D; ++i) s += static_cast<double>(g[c * D + i]) * y[i];
                    ginj[static_cast<size_t>(b) * HC + c] = static_cast<float>(s);
                }
            }
        };
        std::vector<float> fa, fb;
        for (int l = CAPAS - 1; l >= 0; --l) {
            const auto& C = cinta_capas_[l];
            const std::string pre = "model.language_model.layers." + std::to_string(l) + ".";
            if (al_punto) al_punto(3, l, gH);
            inyeccion_atras(C.y2, C.inj2);
            if (!moe_atras(B, l, pre + "mlp.", gy.data(), gx.data())) return false;
            for (int b = 0; b < B; ++b)  // los márgenes de esta capa empiezan aquí: ∂(r_a − r_b)/∂x = W_a − W_b
                if (canales[b].capa == l) {
                    if (!fila_densa(pre + "mlp.gate.weight", canales[b].a, fa) || !fila_densa(pre + "mlp.gate.weight", canales[b].b, fb)) return false;
                    for (int i = 0; i < D; ++i) gx[static_cast<size_t>(b) * D + i] += fa[i] - fb[i];
                }
            if (!hiper_atras(B, pre + "mlp_hyper_connection.", C.Hm.data(), gx.data(), ginj.data(), gH.data())) return false;
            if (al_punto) al_punto(2, l, gH);
            inyeccion_atras(C.y1, C.inj1);
            if (!(qwen4::capa_completa(l) ? atencion_atras(B, E, l, pre + "self_attn.", gy.data(), gx.data()) : lineal_atras(B, l, pre + "linear_attn.", gy.data(), gx.data())))
                return false;
            if (!hiper_atras(B, pre + "attn_hyper_connection.", C.H0.data(), gx.data(), ginj.data(), gH.data())) return false;
            if (l == 1) {
                if (al_punto) al_punto(1, 1, gH);
                std::fill(t.begin(), t.end(), 0.f);
                if (!ple_atras(B, pre, gH.data(), t.data())) return false;
                for (size_t i = 0; i < gH.size(); ++i) gH[i] += t[i];
            }
        }
        if (al_punto) al_punto(0, 0, gH);
        const double s = ahora() - t0;
        med.s_atras += s;
        if (seg) *seg = s;
        return true;
    }
    // un solo canal (el logit de tok), con los gradientes guardados
    bool atras(Estado& E, int tok, Gradientes& G) {
        G.mezcla.assign(CAPAS, {}), G.moe.assign(CAPAS, {});
        return atras(E, tok, {Canal{}}, [&](int p, int l, const std::vector<float>& g) {
            if (p == 0) G.inicio = g;
            else if (p == 1) G.ngramas = g;
            else if (p == 2) G.mezcla[l] = g;
            else G.moe[l] = g;
        }, &G.s);
    }
    // ---- docs/37: la pasada hacia atrás de VARIAS filas. Con la cinta de las W últimas filas de la llamada
    // (cinta_filas = W ≥ 2), el gradiente de Σ_w ⟨semilla_w, salida_w⟩ (semilla: W × D, sobre la entrada de lm_head de
    // cada fila de la ventana) respecto al estado de las 4 corrientes de cada fila tras cada inyección. Pasa por la
    // atención (claves y valores de las filas de la ventana), por la memoria de las capas lineales en el tiempo (las
    // memorias de la ventana se recalculan desde la de antes de su primera fila), por sus convoluciones y por la de los
    // n-gramas. Las filas de antes de la ventana son constantes; las rutas, fijas como en atras(). al_punto(punto, capa,
    // g): g = W × DH, los mismos puntos que atras() con las filas en lugar de los canales.
    bool atras_filas(Estado& E, const std::vector<float>& semilla, const std::function<void(int, int, const std::vector<float>&)>& al_punto, double* seg = nullptr) {
        const int W = static_cast<int>(cintaW_.size());
        if (!cinta || W < 2 || semilla.size() != static_cast<size_t>(W) * D) return false;
        const double t0 = ahora();
        std::vector<float> gH(static_cast<size_t>(W) * DH, 0.f), gy(static_cast<size_t>(W) * D), gx(static_cast<size_t>(W) * D), ginj(static_cast<size_t>(W) * HC);
        auto filasH = [&](std::vector<float> CintaCapa::*campo, int l) {
            std::vector<const float*> r(W);
            for (int w = 0; w < W; ++w) r[w] = (cintaW_[w].capas[l].*campo).data();
            return r;
        };
        {
            std::vector<const float*> Hf(W);
            for (int w = 0; w < W; ++w) Hf[w] = cintaW_[w].Hfin.data();
            if (!hiper_atras_filas(W, "model.language_model.hyper_connection_mixer.", Hf, semilla.data(), nullptr, gH.data())) return false;
        }
        auto inyeccion_atras = [&](int l, bool del_moe) {
            for (int w = 0; w < W; ++w) {
                const CintaCapa& C = cintaW_[w].capas[l];
                const std::vector<float>& y = del_moe ? C.y2 : C.y1;
                const float* inj = del_moe ? C.inj2 : C.inj1;
                const float* g = &gH[static_cast<size_t>(w) * DH];
                for (int i = 0; i < D; ++i) {
                    float s = 0;
                    for (int c = 0; c < HC; ++c) s += inj[c] * g[c * D + i];
                    gy[static_cast<size_t>(w) * D + i] = s;
                }
                for (int c = 0; c < HC; ++c) {
                    double s = 0;
                    for (int i = 0; i < D; ++i) s += static_cast<double>(g[c * D + i]) * y[i];
                    ginj[static_cast<size_t>(w) * HC + c] = static_cast<float>(s);
                }
            }
        };
        for (int l = CAPAS - 1; l >= 0; --l) {
            const std::string pre = "model.language_model.layers." + std::to_string(l) + ".";
            if (al_punto) al_punto(3, l, gH);
            inyeccion_atras(l, true);
            if (!moe_atras_filas(W, l, pre + "mlp.", gy.data(), gx.data())) return false;
            if (!hiper_atras_filas(W, pre + "mlp_hyper_connection.", filasH(&CintaCapa::Hm, l), gx.data(), ginj.data(), gH.data())) return false;
            if (al_punto) al_punto(2, l, gH);
            inyeccion_atras(l, false);
            if (!(qwen4::capa_completa(l) ? atencion_atras_filas(W, E, l, pre + "self_attn.", gy.data(), gx.data()) : lineal_atras_filas(W, l, pre + "linear_attn.", gy.data(), gx.data())))
                return false;
            if (!hiper_atras_filas(W, pre + "attn_hyper_connection.", filasH(&CintaCapa::H0, l), gx.data(), ginj.data(), gH.data())) return false;
            if (l == 1) {
                if (al_punto) al_punto(1, 1, gH);
                std::vector<float> t(gH.size(), 0.f);
                if (!ple_atras_filas(W, pre, gH.data(), t.data())) return false;
                for (size_t i = 0; i < gH.size(); ++i) gH[i] += t[i];
            }
        }
        if (al_punto) al_punto(0, 0, gH);
        const double s = ahora() - t0;
        med.s_atras += s;
        if (seg) *seg = s;
        return true;
    }
    // docs/37: lo mismo para n filas a la vez (X: n × D, toks: n; peso[r] multiplica la semilla de la fila r) leyendo
    // lm_head dos veces en total; G: n × D, lp: n
    bool semillas_logp(const float* X, int n, const std::vector<int>& toks, const std::vector<float>& peso, std::vector<float>& G, std::vector<double>& lp) {
        const auto& t = nombre("lm_head.weight");
        const int trozo = 4096;
        std::vector<float> z(static_cast<size_t>(n) * trozo);
        std::vector<double> mx(n, -1e300), se(n, 0.0);
        lp.assign(n, 0.0);
        for (int f0 = 0; f0 < VOCAB; f0 += trozo) {  // pasada 1: máximo y suma (en línea) y el logit del token
            const int m = std::min(trozo, VOCAB - f0);
            const Bf w = leer_matriz(t, static_cast<uint64_t>(f0), static_cast<uint64_t>(m));
            if (w.empty()) return false;
            producto(X, n, D, w, m, z.data());
            for (int r = 0; r < n; ++r) {
                const float* zr = &z[static_cast<size_t>(r) * m];
                const double mloc = *std::max_element(zr, zr + m);
                if (mloc > mx[r]) se[r] *= ng::mates::exp(mx[r] - mloc), mx[r] = mloc;
                for (int v = 0; v < m; ++v) se[r] += ng::mates::exp(static_cast<double>(zr[v]) - mx[r]);
                if (toks[r] >= f0 && toks[r] < f0 + m) lp[r] = zr[toks[r] - f0];
            }
        }
        for (int r = 0; r < n; ++r) lp[r] -= mx[r] + ng::mates::log(se[r]);
        G.assign(static_cast<size_t>(n) * D, 0.f);
        std::vector<float> p(static_cast<size_t>(n) * trozo), tmp(static_cast<size_t>(n) * D);
        for (int f0 = 0; f0 < VOCAB; f0 += trozo) {  // pasada 2: −Σ_v p_v·w_v
            const int m = std::min(trozo, VOCAB - f0);
            const Bf w = leer_matriz(t, static_cast<uint64_t>(f0), static_cast<uint64_t>(m));
            if (w.empty()) return false;
            producto(X, n, D, w, m, z.data());
            for (int r = 0; r < n; ++r)
                for (int v = 0; v < m; ++v)
                    p[static_cast<size_t>(r) * m + v] = static_cast<float>(-peso[r] * ng::mates::exp(static_cast<double>(z[static_cast<size_t>(r) * m + v]) - mx[r]) / se[r]);
            producto_t(n, p.data(), w, m, D, tmp.data());
            for (size_t i = 0; i < G.size(); ++i) G[i] += tmp[i];
        }
        std::vector<float> wt;
        for (int r = 0; r < n; ++r) {
            if (!fila_lm(toks[r], wt)) return false;
            for (int i = 0; i < D; ++i) G[static_cast<size_t>(r) * D + i] += peso[r] * wt[i];
        }
        return true;
    }
    // docs/38: de la cinta de varias filas (fila w de la ventana, capa l): la inyección del MoE, la puerta del experto
    // compartido (σ), su activación h (512, la entrada de su down_proj) y su salida o (2048, antes de la puerta)
    bool cinta_compartido(int w, int l, float* inj2, float& a, std::vector<float>& h, std::vector<float>& o) const {
        if (w < 0 || w >= static_cast<int>(cintaW_.size()) || l < 0 || l >= CAPAS) return false;
        const CintaCapa& C = cintaW_[w].capas[l];
        if (C.sh_g.empty() || C.sh_o.empty()) return false;
        for (int c = 0; c < HC; ++c) inj2[c] = C.inj2[c];
        a = sigm(C.sh_sg);
        h.resize(INTER);
        for (int q = 0; q < INTER; ++q) h[q] = silu(C.sh_g[q]) * C.sh_u[q];
        o = C.sh_o;
        return true;
    }
    // docs/42: de la cinta de varias filas (fila w, capa l): los 8 expertos elegidos, sus pesos y sus activaciones
    // (8 × 512, la entrada de su down_proj, giradas como en moe() si los expertos vienen girados)
    bool cinta_expertos(int w, int l, int* sel, float* wsel, std::vector<float>& h) const {
        if (w < 0 || w >= static_cast<int>(cintaW_.size()) || l < 0 || l >= CAPAS) return false;
        const CintaCapa& C = cintaW_[w].capas[l];
        if (C.gh.size() != static_cast<size_t>(ACTIVOS) * 2 * INTER) return false;
        h.assign(static_cast<size_t>(ACTIVOS) * INTER, 0.f);
        const auto Ddn = q9::signos(q9::semilla(l, 1), INTER);
        for (int j = 0; j < ACTIVOS; ++j) {
            sel[j] = C.sel[j], wsel[j] = C.wsel[j];
            float* hj = &h[static_cast<size_t>(j) * INTER];
            const float* g = &C.gh[static_cast<size_t>(j) * 2 * INTER];
            for (int q = 0; q < INTER; ++q) hj[q] = silu(g[q]) * g[INTER + q];
            if (fuente_expertos && girados) q9::girar(hj, INTER, Ddn.data());
        }
        return true;
    }
    // docs/38: si está, atras_filas entrega en cada capa el gradiente de los logits del enrutador de cada fila (W ×
    // 256; sólo los 8 elegidos de cada fila son distintos de 0: pasan por los pesos de la ruta)
    std::function<void(int, const std::vector<float>&)> al_enrutador_atras;
    // docs/37: la semilla de log p(tok) sobre una fila x (entrada de lm_head, D): ∂ log p/∂x = w_tok − Σ_v p_v·w_v
    bool semilla_logp(const float* x, int tok, std::vector<float>& g, double* lp = nullptr) {
        const auto& t = nombre("lm_head.weight");
        const int trozo = 4096;
        std::vector<float> z(VOCAB), tmp(D);
        for (int f0 = 0; f0 < VOCAB; f0 += trozo) {
            const int n = std::min(trozo, VOCAB - f0);
            const Bf w = leer_matriz(t, static_cast<uint64_t>(f0), static_cast<uint64_t>(n));
            if (w.empty()) return false;
            producto(x, 1, D, w, n, &z[f0]);
        }
        const double mx = *std::max_element(z.begin(), z.end());
        double se = 0;
        for (float v : z) se += ng::mates::exp(static_cast<double>(v) - mx);
        std::vector<float> p(VOCAB);
        for (int v = 0; v < VOCAB; ++v) p[v] = static_cast<float>(ng::mates::exp(static_cast<double>(z[v]) - mx) / se);
        g.assign(D, 0.f);
        for (int f0 = 0; f0 < VOCAB; f0 += trozo) {
            const int n = std::min(trozo, VOCAB - f0);
            const Bf w = leer_matriz(t, static_cast<uint64_t>(f0), static_cast<uint64_t>(n));
            if (w.empty()) return false;
            producto_t(1, &p[f0], w, n, D, tmp.data());
            for (int i = 0; i < D; ++i) g[i] -= tmp[i];
        }
        std::vector<float> wt;
        if (!fila_lm(tok, wt)) return false;
        for (int i = 0; i < D; ++i) g[i] += wt[i];
        if (lp) *lp = z[tok] - mx - ng::mates::log(se);
        return true;
    }
    // docs/34 §1: la frontera de la ruta de la última fila en la capa l: a = el 8.º elegido, b = el mejor de los no
    // elegidos, margen = r_a − r_b (logits del enrutador, > 0 salvo empate), wa = peso de a, y el salto que daría
    // cambiar a por b: wa·(E_b(x) − E_a(x)) (con b calculado en la pasada con cinta)
    struct Ruta { int a = -1, b = -1; float margen = 0, wa = 0; std::vector<float> salto; float inj[HC] = {}; };
    bool cinta_nueve = true;  // con cinta: calcular también el 9.º (falso = sólo grabar, p. ej. para leer logit_ruta)
    float logit_ruta(int l, int e) const { return cinta_capas_[l].lg[e]; }  // de la última pasada con cinta
    bool ruta_ult(int l, Ruta& r) const {
        if (l < 0 || l >= static_cast<int>(cinta_capas_.size())) return false;
        const auto& C = cinta_capas_[l];
        if (C.e9 < 0 || C.sal9.empty()) return false;
        r.a = C.sel[ACTIVOS - 1], r.b = C.e9, r.margen = C.lg[r.a] - C.lg[r.b], r.wa = C.wsel[ACTIVOS - 1];
        r.salto.resize(D);
        for (int i = 0; i < D; ++i) r.salto[i] = r.wa * (C.sal9[i] - C.sal[static_cast<size_t>(ACTIVOS - 1) * D + i]);
        for (int s = 0; s < HC; ++s) r.inj[s] = C.inj2[s];
        return true;
    }
    // fila `tok` de lm_head en float (sin pasar por el plan de lo denso)
    bool fila_lm(int tok, std::vector<float>& w) {
        const auto& t = nombre("lm_head.weight");
        const Bf b = leer_matriz(t, static_cast<uint64_t>(tok), 1);
        if (b.empty() || b.q9) return false;
        w.resize(D);
        for (int i = 0; i < D; ++i) w[i] = b.i8 ? static_cast<float>(b.q()[i]) * b.esc()[i / 64] : nxlm2::bf16_a_float(b.data()[i]);
        return true;
    }
    // fila f de una matriz densa en float, como vector de la base original (q9fila: desempaquetada y girada de vuelta)
    bool fila_densa(const std::string& n, int f, std::vector<float>& w) {
        const auto& t = nombre(n);
        const Bf b = leer_matriz(t, static_cast<uint64_t>(f), 1);
        if (b.empty()) return false;
        const int K = static_cast<int>(t.columnas());
        w.resize(K);
        if (b.q9) {
            q9::desempaquetar(b.base(), 1, K, w.data());
            girar_t(w.data(), K, b.signos);
        } else
            for (int i = 0; i < K; ++i) w[i] = b.i8 ? static_cast<float>(b.q()[i]) * b.esc()[i / 64] : nxlm2::bf16_a_float(b.data()[i]);
        return true;
    }
    // logit de tok con la mezcla final VERDADERA (normas y puertas recalculadas) sobre una fila H (DH)
    bool logit_mezcla(const std::vector<float>& Hfila, const std::vector<float>& w, double& z) {
        std::vector<float> s;
        if (!hiper("model.language_model.hyper_connection_mixer.", Hfila, 1, s, nullptr)) return false;
        z = 0;
        for (int i = 0; i < D; ++i) z += static_cast<double>(w[i]) * s[i];
        return true;
    }
    // docs/33 §2: lo mismo para n filas a la vez (n × DH); todas pasan por el mismo núcleo, así que las diferencias
    // entre filas son coherentes (la fila 0 suele ser la de referencia)
    bool logits_mezcla(const std::vector<float>& Hs, int n, const std::vector<float>& w, std::vector<double>& z) {
        std::vector<float> s;
        if (!hiper("model.language_model.hyper_connection_mixer.", Hs, n, s, nullptr)) return false;
        z.assign(n, 0.0);
        for (int r = 0; r < n; ++r)
            for (int i = 0; i < D; ++i) z[r] += static_cast<double>(w[i]) * s[static_cast<size_t>(r) * D + i];
        return true;
    }
    // denso: un segundo archivo NXLM v2 con la parte densa (mediciones/qwen4_denso.cpp, en el NVMe); lo que no esté en
    // él se lee del .nexllm
    nxlm2::Modelo* denso = nullptr;
    // denso_adelanto: otra instancia abierta sobre el MISMO archivo que `denso`; si está, lo denso de cada pasada se lee
    // por adelantado en un hilo aparte siguiendo el orden de la pasada anterior (docs/19, opción 2). NG_ADELANTO_MB
    // (256) = cuánto puede ir por delante; NG_LOTE_MB (32) = bytes por llamada al lector; NG_ADELANTO_MB=0 lo apaga.
    nxlm2::Modelo* denso_adelanto = nullptr;
    // lo denso residente (docs/20): hasta `residente_bytes` de piezas densas se quedan en RAM para siempre. Se eligen y
    // se leen UNA vez al empezar la segunda pasada (cuando ya se conoce el orden de las piezas); el hilo que adelanta
    // lecturas se las salta. residente_orden: 0 = las primeras piezas de la pasada (el cálculo trabaja con ellas
    // mientras el lector va por delante), 1 = las últimas, 2 = repartidas. residente_fijar: VirtualLock, para que
    // Windows no las mande al archivo de paginación. Los bytes son los del archivo: el resultado es el mismo bit a bit.
    size_t residente_bytes = 0;
    int residente_orden = 0;
    bool residente_fijar = true;
    // residente_orden = 3 (docs/23): lo decide el índice (.ngc): residente_filas(t) = cuántas filas del principio de t
    // están en el nivel RAM del contenedor (todas si la serie está entera; un prefijo si es una serie grande repartida;
    // 0 = ninguna); son residentes las piezas que caen dentro, hasta residente_bytes
    std::function<uint64_t(const nxlm2::Tensor&)> residente_filas;
    // vectores pequeños en float (normas, conv1d, A_log…): leídos una vez y guardados (docs/20)
    bool pequenos_en_ram = false;
    struct InfoResidente { size_t bytes = 0, piezas = 0, pequenos_bytes = 0; bool fijado = false; double s_carga = 0; };
    InfoResidente info_residente() const {
        InfoResidente r = res_info_;
        for (const auto& [t, v] : pequenos_) r.pequenos_bytes += 4 * v.size();
        return r;
    }
    // calentar al cargar (docs/26): en cuanto hay una pasada grabada (el prompt), cargar y fijar lo residente YA, en vez
    // de al empezar el primer token generado. Mismos bytes y mismas piezas: mismo resultado bit a bit.
    // docs/123: lo denso fijo que aún no se ha cargado (se carga al acabar la primera pasada)
    size_t residente_pendiente() const { return res_hecho_ || !denso ? 0 : residente_bytes; }
    void calentar_residentes() {
        if (res_hecho_ || !residente_bytes || !denso || grabando_.empty()) return;
        parar_adelanto();
        plan_ = grabando_;  // copia: empezar_pasada la tomará igual que siempre
        hacer_residentes();
    }
    // simular9: lo denso como quedaría a 9 niveles (giro + paso de mínimo error + RTN), para medir la calidad antes de
    // escribir el formato (docs/19, opción 1); error relativo acumulado de los pesos en sim9_e2 / sim9_w2
    bool simular9 = false, simular9_lmhead = false;
    // docs/46 (P6): expertos de 9 niveles con activaciones en int16 (q9::producto_i16). Con T ≤ 16 se usa el núcleo
    // entero; con más tokens, el camino en float ve las MISMAS entradas redondeadas (x de la capa y h de cada experto,
    // esc·xq por vector), así que la perplejidad mide el efecto del int16. Apagado: bit a bit lo de siempre.
    // 1 = una escala por vector (P6); 2 = alto + bajo (q9::planos_i16_al: precisión de float con bits distintos, el
    // control de la medida de perplejidad)
    int expertos_i16 = 0;
    // docs/61: formato de los registros de fuente_empaquetada / fuente_expertos: 9 (q9.hpp) o 4 (q4e.hpp: 4 bits por
    // grupos de 64, activaciones int16 por bloques de 64 con cuantizar_x16, siempre). Con 4, los pasos hacia atrás
    // usan fuente_expertos (pesos en float).
    int bits_expertos = 9;
    std::string simular9_solo;  // si no está vacío: sólo los tensores cuyo nombre lo contenga
    // docs/55: --simular4: las matrices cuyo nombre contenga alguno de `simular4` (separados por comas) se llevan a 4
    // bits por grupos de `simular4_grupo` columnas (escala por grupo = máx|w|/7, niveles −7…7, redondeo al más cercano)
    // y se dejan en bf16; mide cuánto pierde un formato de 4 bits antes de escribirlo. Error acumulado en sim4_*.
    std::vector<std::string> simular4;
    int simular4_grupo = 64;
    std::string simular4_dir;  // docs/55 §3: si no está vacío, los 4 bits se leen de GPTQ en vez de redondear
    const q4::Contenedor* lineal4 = nullptr;  // docs/55 §4: --lineal4 <.q4c>: esas matrices a 4 bits de verdad
    // docs/97: acelerador opcional de las matrices de 4 bits cuando pasan muchos tokens a la vez (la lectura del
    // mensaje). Recibe los códigos, las escalas, x ya en int16 por bloques y su escala, y escribe Y (T × N). false =
    // no hizo nada: sigue la CPU. El modelo no sabe de GPU; lo pone el programa.
    std::function<bool(const uint8_t* cod, const float* esc, int N, int K, const int16_t* xq, const float* fx, int T, float* Y)> acelerador_q4;
    int acelerador_min_t = 128;
    // lo que tardó la CPU en una matriz que el acelerador no hizo (para que el acelerador se compare y se apague solo)
    std::function<void(const uint8_t* cod, int T, double s)> acelerador_cpu;
    double sim4_e2 = 0, sim4_w2 = 0;
    uint64_t sim4_matrices = 0;
    double sim9_e2 = 0, sim9_w2 = 0;
    uint64_t sim9_matrices = 0;
    // ajuste de la memoria (docs/17), igual para todas las memorias y capas lineales: β ← min(c·β, 0,9999) y α ← α^γ
    // (el logaritmo del decaimiento por γ). Con 1 y 1 la pasada es la de siempre, bit a bit.
    float aj_beta = 1.f, aj_alfa = 1.f;
    // lo mismo por capa (docs/19; herramientas/hiperred_perillas): se multiplica por el global. 1 = sin cambio.
    std::vector<float> aj_beta_capa = std::vector<float>(CAPAS, 1.f), aj_alfa_capa = std::vector<float>(CAPAS, 1.f);
    // docs/36 §4: factor de β por token (posición t + aj_beta_base de la llamada); vacío = sin cambio
    std::vector<float> aj_beta_token;
    size_t aj_beta_base = 0;
    // memoria de cada capa lineal: 0 la regla delta del modelo, 1 Kalman diagonal, 2 Kalman diagonal sólo dirección,
    // 3 delta con β·QWEN4_BETA_ESC, 9 la de `memoria_externa` (docs/19; herramientas/cayley)
    std::vector<int> memoria = std::vector<int>(CAPAS, 0);
    // memoria_externa(capa, cabeza, S 128×128 [clave][valor], π 128, q, k (normalizadas), v, β, α, o = lectura):
    // devuelve ‖v − αSk‖² antes de escribir. Se llama desde varios hilos a la vez (una cabeza por llamada).
    std::function<double(int, int, float*, float*, const float*, const float*, const float*, float, float, float*)> memoria_externa;
    // sombra: en las capas con la delta, calcula además los modos 1 y 2 con las mismas entradas (sin usarlos) y apunta
    // por capa el error de predicción de v de cada memoria y la diferencia de la salida normalizada frente a la delta
    bool sombra = false;
    // (beta, logdec, n: sumas de β y de log α por paso de memoria, siempre; docs/19)
    // (kap, nk: suma de κ por paso en los modos 4 y 5; docs/44)
    struct Sombra { double e[3] = {0, 0, 0}, v2 = 0, dif[2] = {0, 0}, o2 = 0, beta = 0, logdec = 0, n = 0, kap = 0, nk = 0; };
    std::vector<Sombra> sombras = std::vector<Sombra>(CAPAS);
    // docs/44: por (capa, cabeza) en los modos 4 y 5: Σβ, Σ log α, pasos, κ al final
    std::vector<std::array<double, 5>> kc_cabezas;

    // T tokens nuevos → logits del ÚLTIMO (si ult != nullptr) y estado final de las 4 corrientes mezclado (T × 2048)
    // docs/69: incr (T × D, opcional) sustituye la incrustación de los tokens de imagen (IMAGEN); pos3 (T × 3, opcional)
    // da la posición (tiempo, fila, columna) de cada token para el M-RoPE intercalado [11, 11, 10]
    static constexpr int IMAGEN = 248056;
    const int* pos3_ = nullptr;
    int desfase_ = 0;
    bool adelante(Estado& E, const std::vector<int>& ids, std::vector<float>& salida, const float* incr = nullptr, const int* pos3 = nullptr) {
        if (al_empezar) al_empezar();  // docs/123
        struct SoltarPos3 { const int*& p; ~SoltarPos3() { p = nullptr; } } soltar_pos3{pos3_};
        pos3_ = pos3;
        desfase_ = E.desfase;
        const int T = static_cast<int>(ids.size());
        const int p0 = static_cast<int>(E.historia.size());
        if (corte_T > 0 && !preparar_corte(E, T)) return false;  // docs/122
        empezar_pasada();
        for (int x : ids) E.historia.push_back(x);
        rutas.assign(CAPAS, {});
        pesos_ruta.assign(CAPAS, {});
        // incrustación → 4 corrientes
        std::vector<float> e(static_cast<size_t>(T) * D);
        {
            std::vector<uint64_t> idx(ids.begin(), ids.end());
            if (!leer_filas(nombre("model.language_model.embed_tokens.weight"), idx, e.data())) return false;
            if (incr)
                for (int t = 0; t < T; ++t)
                    if (ids[static_cast<size_t>(t)] == IMAGEN) std::copy_n(incr + static_cast<size_t>(t) * D, D, &e[static_cast<size_t>(t) * D]);
        }
        // las filas de n-gramas de la capa 1, pedidas ya en otro hilo (después de la incrustación: el lector del
        // .nexllm atiende una llamada a la vez; docs/20)
        if (CAPAS > 1) empezar_ngramas(E, T, p0);
        std::vector<float> H(static_cast<size_t>(T) * DH);
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < HC; ++s) std::copy_n(&e[static_cast<size_t>(t) * D], D, &H[static_cast<size_t>(t) * DH + s * D]);
        std::vector<float> x(static_cast<size_t>(T) * D), inj(static_cast<size_t>(T) * HC), y(static_cast<size_t>(T) * D);
        const size_t ultH = static_cast<size_t>(T - 1) * DH, ultD = static_cast<size_t>(T - 1) * D;
        if (atribuir) {
            componentes.clear();
            Componente c;
            c.tipo = C_INCRUSTACION, c.v.assign(e.begin() + ultD, e.begin() + ultD + D);
            componentes.push_back(std::move(c));
        }
        // los componentes de la última fila que acaba de dejar moe/mezcla, con la inyección de esa conexión
        auto con_inj = [&](size_t desde) {
            for (size_t k = desde; k < componentes.size(); ++k)
                for (int s = 0; s < HC; ++s) componentes[k].inj[s] = inj[static_cast<size_t>(T - 1) * HC + s];
        };
        if (cinta) cinta_capas_.assign(CAPAS, CintaCapa{});
        const int W = ventana(T);
        if (W) {
            cintaW_.assign(static_cast<size_t>(W), CintaFila{});
            for (auto& f : cintaW_) f.capas.assign(CAPAS, CintaCapa{});
            S_ini_.assign(CAPAS, {});
        }
        auto fila_ult = [&](const std::vector<float>& v, size_t desde, size_t n) { return std::vector<float>(v.begin() + desde, v.begin() + desde + n); };
        // docs/37: copia de la fila t de un tensor de T filas de n en la cinta de varias filas
        auto filas_w = [&](int l, const std::vector<float>& v, size_t n, std::vector<float> CintaCapa::*campo) {
            for (int w = 0; w < W; ++w) {
                const size_t t = static_cast<size_t>(T - W + w);
                cintaW_[w].capas[l].*campo = std::vector<float>(v.begin() + t * n, v.begin() + (t + 1) * n);
            }
        };
        auto inj_w = [&](int l, float(CintaCapa::*campo)[HC]) {
            for (int w = 0; w < W; ++w)
                for (int s = 0; s < HC; ++s) (cintaW_[w].capas[l].*campo)[s] = inj[static_cast<size_t>(T - W + w) * HC + s];
        };
        for (int l = 0; l < CAPAS; ++l) {
            const double t0 = ahora();
            const std::string pre = "model.language_model.layers." + std::to_string(l) + ".";
            if (l == 1) {
                std::vector<float> antes;
                if (atribuir || quita(1, C_NGRAMAS) || cinta) antes.assign(H.begin() + ultH, H.begin() + ultH + DH);
                if (cinta) cinta_ple_.H = antes;
                for (int w = 0; w < W; ++w) {
                    const size_t t = static_cast<size_t>(T - W + w);
                    cintaW_[w].ple.H.assign(H.begin() + t * DH, H.begin() + (t + 1) * DH);
                }
                if (!ple(E, pre, ids, p0, H)) return false;
                if (atribuir) {
                    Componente c;
                    c.capa = 1, c.tipo = C_NGRAMAS, c.v.resize(DH);
                    for (int i = 0; i < DH; ++i) c.v[i] = H[ultH + i] - antes[i];
                    componentes.push_back(std::move(c));
                }
                if (quita(1, C_NGRAMAS)) {
                    if (quitar.factor == 1.f) std::copy(antes.begin(), antes.end(), H.begin() + ultH);  // quitarlo: exacto, como antes
                    else
                        for (int i = 0; i < DH; ++i) H[ultH + i] -= quitar.factor * (H[ultH + i] - antes[i]);
                }
            }
            if (cinta) cinta_capas_[l].H0 = fila_ult(H, ultH, DH);
            if (W) filas_w(l, H, DH, &CintaCapa::H0);
            if (!hiper(pre + "attn_hyper_connection.", H, T, x, &inj)) return false;
            if (al_estado) al_estado(l, 0, x, T);
            if (qwen4::capa_completa(l)) {
                if (!atencion(E, l, pre + "self_attn.", x, T, p0, y)) return false;
            } else if (!lineal(E, l, pre + "linear_attn.", x, T, y)) return false;
            if (atribuir) {
                Componente c;
                c.capa = l, c.tipo = C_MEZCLA, c.v.assign(y.begin() + ultD, y.begin() + ultD + D);
                componentes.push_back(std::move(c));
                con_inj(componentes.size() - 1);
            }
            if (quita(l, C_MEZCLA))
                for (int i = 0; i < D; ++i) y[ultD + i] -= quitar.factor * y[ultD + i];
            if (cinta) {
                auto& C = cinta_capas_[l];
                C.y1 = fila_ult(y, ultD, D);
                for (int s = 0; s < HC; ++s) C.inj1[s] = inj[static_cast<size_t>(T - 1) * HC + s];
            }
            if (W) filas_w(l, y, D, &CintaCapa::y1), inj_w(l, &CintaCapa::inj1);
            inyectar(H, y, inj, T);
            if (cinta) cinta_capas_[l].Hm = fila_ult(H, ultH, DH);
            if (W) filas_w(l, H, DH, &CintaCapa::Hm);
            if (!hiper(pre + "mlp_hyper_connection.", H, T, x, &inj)) return false;
            if (al_estado) al_estado(l, 1, x, T);
            const size_t desde = componentes.size();
            if (!moe(l, pre + "mlp.", x, T, y)) return false;
            if (atribuir) con_inj(desde);
            if (cinta) {
                auto& C = cinta_capas_[l];
                C.y2 = fila_ult(y, ultD, D);
                for (int s = 0; s < HC; ++s) C.inj2[s] = inj[static_cast<size_t>(T - 1) * HC + s];
            }
            if (W) filas_w(l, y, D, &CintaCapa::y2), inj_w(l, &CintaCapa::inj2);
            inyectar(H, y, inj, T);
            if (tras_moe) tras_moe(l, H, T);
            if (traza) {
                double s = 0;
                for (size_t i = 0; i < H.size(); ++i) s += static_cast<double>(H[i]) * H[i];
                std::printf("  capa %2d %-8s %6.1f s  rms(estado) %.4g\n", l, qwen4::capa_completa(l) ? "completa" : "lineal", ahora() - t0, std::sqrt(s / H.size()));
                std::fflush(stdout);
            }
        }
        salida.assign(static_cast<size_t>(T) * D, 0.f);
        if (atribuir || cinta) H_final.assign(H.begin() + ultH, H.begin() + ultH + DH);
        for (int w = 0; w < W; ++w) {
            const size_t t = static_cast<size_t>(T - W + w);
            cintaW_[w].Hfin.assign(H.begin() + t * DH, H.begin() + (t + 1) * DH);
        }
        if (al_final) al_final(ids, H);
        return hiper("model.language_model.hyper_connection_mixer.", H, T, salida, nullptr, atribuir ? &coef_final : nullptr);
    }

    // ---- docs/122: punto de retorno a mitad de la pasada ----
    // Con corte_T = c > 0, una pasada de T > c tokens apunta de paso el estado que habría tras los c primeros: lo recurrente se
    // copia dentro del bucle, cabeza a cabeza, cuando ya está en la caché del procesador; de K y V basta el tamaño.
    // volver_corte() deja el estado como si sólo se hubieran pasado esos c tokens, sin rehacer nada. Sólo con la regla de
    // memoria del modelo (modo 0) y sin sombras: con las demás, la pasada devuelve false.
    int corte_T = 0;
    Marca corte_;
    bool preparar_corte(const Estado& E, int T) {
        if (corte_T >= T || sombra || E.desfase != 0) return false;
        for (int m : memoria)
            if (m != 0) return false;
        const size_t c = static_cast<size_t>(corte_T);
        corte_.historia = E.historia.size() + c, corte_.desfase = 0;
        corte_.KC = E.KC;
        for (int k = 0; k < 2; ++k) corte_.S_sombra[k] = E.S_sombra[k], corte_.PI_sombra[k] = E.PI_sombra[k];
        corte_.conv.resize(CAPAS), corte_.S.resize(CAPAS), corte_.PI.resize(CAPAS);
        for (auto* n : {&corte_.nK, &corte_.nV, &corte_.nK8, &corte_.nV8, &corte_.nKe, &corte_.nVe}) n->assign(CAPAS, 0);
        for (int l = 0; l < CAPAS; ++l) {
            corte_.conv[l].resize(E.conv[l].size()), corte_.S[l].resize(E.S[l].size()), corte_.PI[l].resize(E.PI[l].size());
            if (!qwen4::capa_completa(l)) continue;
            corte_.conv[l] = E.conv[l];
            const size_t fila = static_cast<size_t>(NKV) * HD, esc = static_cast<size_t>(NKV) * (HD / kv8_grupo);
            corte_.nK[l] = E.K[l].size() + (kv8 ? 0 : c * fila), corte_.nV[l] = E.V[l].size() + (kv8 ? 0 : c * fila);
            corte_.nK8[l] = E.K8[l].size() + (kv8 ? c * fila : 0), corte_.nV8[l] = E.V8[l].size() + (kv8 ? c * fila : 0);
            corte_.nKe[l] = E.Ke[l].size() + (kv8 ? c * esc : 0), corte_.nVe[l] = E.Ve[l].size() + (kv8 ? c * esc : 0);
        }
        return true;
    }
    void volver_corte(Estado& E) {
        E.historia.resize(corte_.historia);
        std::swap(E.conv, corte_.conv), std::swap(E.S, corte_.S), std::swap(E.PI, corte_.PI), std::swap(E.ple_conv, corte_.ple_conv);
        auto rec = [](auto& v, const std::vector<size_t>& n) { for (size_t l = 0; l < v.size(); ++l) v[l].resize(n[l]); };
        rec(E.K, corte_.nK), rec(E.V, corte_.nV), rec(E.K8, corte_.nK8), rec(E.V8, corte_.nV8), rec(E.Ke, corte_.nKe), rec(E.Ve, corte_.nVe);
    }
    // la incrustación de unos tokens (T × 2048)
    bool incrustar(const std::vector<int>& ids, std::vector<float>& e) {
        e.resize(ids.size() * D);
        return leer_filas(nombre("model.language_model.embed_tokens.weight"), std::vector<uint64_t>(ids.begin(), ids.end()), e.data());
    }

    // ---- docs/122: la cabeza MTP (predice el token que sigue al siguiente) ----
    // Entrada, por posición i: H[i] = las 4 corrientes del modelo tras la última capa (T × 8192) y e[i] = la incrustación del
    // token i+1 (T × 2048). Por corriente s: R_s = fc_hidden·norma(H_s) + fc_embedding·norma(e); luego una capa completa
    // (atención con su propia memoria K/V, y su MoE de 256 expertos) y su mezcla final. salida (T × 2048) va al lm_head del
    // modelo: es la predicción del token i+2. Hsal (opcional): sus 4 corrientes, la H del borrador siguiente.
    // Em es un Estado aparte (se usa su última capa); este Modelo, uno aparte también (su archivo trae los tensores mtp.*).
    int mtp_grupo = D;  // la norma de H: una por corriente (D) o una sobre las 4 (DH). Medido: por corriente acierta lo mismo o más (docs/122)
    // solo_ultima: salida (y Hsal) sólo de la última posición; de las demás basta su K y V, así que no pasan por el MoE.
    bool mtp(Estado& Em, const std::vector<float>& H, const std::vector<float>& e, int T, std::vector<float>& salida, std::vector<float>* Hsal = nullptr, bool solo_ultima = false) {
        constexpr int l = CAPAS - 1;
        static_assert(capa_completa(l));
        if (H.size() != static_cast<size_t>(T) * DH || e.size() != static_cast<size_t>(T) * D) return false;
        empezar_pasada();  // para lo residente: la primera pasada graba las piezas y la segunda las deja en RAM
        rutas.resize(CAPAS), pesos_ruta.resize(CAPAS);
        pos3_ = nullptr, desfase_ = 0;
        const auto wh = cargar("mtp.pre_fc_norm_hidden.weight"), we = cargar("mtp.pre_fc_norm_embedding.weight");
        const auto fh = cargar_bf("mtp.fc_hidden.weight"), fe = cargar_bf("mtp.fc_embedding.weight");
        if (wh.empty() || we.empty() || fh.empty() || fe.empty()) return false;
        std::vector<float> h = H, en = e, R, ee;
        rmsnorm_1w(h.data(), T, DH, mtp_grupo, wh.data());
        rmsnorm_1w(en.data(), T, D, D, we.data());
        mm(h, T * HC, D, fh, D, R);
        mm(en, T, D, fe, D, ee);
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < HC; ++s)
                for (int i = 0; i < D; ++i) R[(static_cast<size_t>(t) * HC + s) * D + i] += ee[static_cast<size_t>(t) * D + i];
        std::vector<float> x, inj, y(static_cast<size_t>(T) * D);
        const std::string pre = "mtp.layers.0.";
        if (!hiper(pre + "attn_hyper_connection.", R, T, x, &inj)) return false;
        if (!atencion(Em, l, pre + "self_attn.", x, T, static_cast<int>(kv_posiciones(Em, l)), y)) return false;
        inyectar(R, y, inj, T);
        if (solo_ultima && T > 1) R.erase(R.begin(), R.begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(T - 1) * DH)), T = 1;
        if (!hiper(pre + "mlp_hyper_connection.", R, T, x, &inj)) return false;
        if (!moe(l, pre + "mlp.", x, T, y)) return false;
        inyectar(R, y, inj, T);
        if (!hiper("mtp.hyper_connection_mixer.", R, T, salida, nullptr)) return false;
        if (Hsal) *Hsal = std::move(R);
        return true;
    }

    // ---- docs/107: lectura por capas ----
    // Pasar una indicación larga tramo a tramo (adelante() con `tramo` tokens cada vez) obliga a leer del disco y
    // desempaquetar casi todos los expertos de las 40 capas en CADA tramo. Aquí se hace al revés: capa a capa. En cada
    // capa, lo de antes del MoE (conexiones hiper, atención o memoria lineal, inyección) va por los mismos tramos y con
    // las mismas posiciones que adelante() (mismas funciones, mismo orden: el estado E avanza igual); el MoE va UNA vez
    // con todos los tokens, así que cada experto se lee una vez por capa. Requiere expertos_directo con 4 bits (su
    // producto da a cada token lo mismo con cualquier agrupación); si no, o con alguna herramienta de medida encendida,
    // se pasa tramo a tramo como siempre. salida: la mezcla final del ÚLTIMO tramo (como la última llamada a adelante),
    // o de todos si `todas` (tramo a tramo, para medir).
    bool adelante_capas(Estado& E, const std::vector<int>& ids, int tramo, std::vector<float>& salida, bool todas = false) {
        const int T = static_cast<int>(ids.size());
        tramo = std::max(1, tramo);
        const bool por_tramos = T <= tramo || !expertos_directo || bits_expertos != 4 || !fuente_empaquetada || !girados || atribuir || cinta || traza ||
                                al_estado || tras_moe || pos3_ || E.desfase != 0 || quitar.capa >= 0;
        if (por_tramos) {
            std::vector<float> s, todo;
            for (int a = 0; a < T; a += tramo) {
                const std::vector<int> tr(ids.begin() + a, ids.begin() + std::min(T, a + tramo));
                if (!adelante(E, tr, s)) return false;
                if (todas) todo.insert(todo.end(), s.begin(), s.end());
            }
            salida = todas ? std::move(todo) : std::move(s);
            return true;
        }
        // el plan de lectura adelantada de lo denso es el de una pasada normal: éste no lo graba (ni lo usa)
        parar_adelanto();
        std::vector<Pieza> plan_guardado = grabando_;
        struct Restaurar { std::vector<Pieza>& g; std::vector<Pieza>& p; ~Restaurar() { g = std::move(p); } } restaurar{grabando_, plan_guardado};
        esperar_ngramas();
        ng_.reset();
        desfase_ = 0, pos3_ = nullptr;
        const int p0 = static_cast<int>(E.historia.size());
        for (int x : ids) E.historia.push_back(x);
        rutas.assign(CAPAS, {});
        pesos_ruta.assign(CAPAS, {});
        std::vector<float> H(static_cast<size_t>(T) * DH);
        {
            std::vector<float> e(static_cast<size_t>(T) * D);
            std::vector<uint64_t> idx(ids.begin(), ids.end());
            if (!leer_filas(nombre("model.language_model.embed_tokens.weight"), idx, e.data())) return false;
            for (int t = 0; t < T; ++t)
                for (int s = 0; s < HC; ++s) std::copy_n(&e[static_cast<size_t>(t) * D], D, &H[static_cast<size_t>(t) * DH + s * D]);
        }
        std::vector<float> X(static_cast<size_t>(T) * D), INJ(static_cast<size_t>(T) * HC), Y;
        std::vector<float> h, x, y, inj;
        double r = ahora();  // docs/107 §6: reloj por parte (capas_s)
        auto marca = [&](int k) { const double b = ahora(); capas_s[k] += b - r; r = b; };
        for (int l = 0; l < CAPAS; ++l) {
            const std::string pre = "model.language_model.layers." + std::to_string(l) + ".";
            for (int a = 0; a < T; a += tramo) {
                const int Tk = std::min(tramo, T - a), pk = p0 + a;
                h.assign(H.begin() + static_cast<size_t>(a) * DH, H.begin() + static_cast<size_t>(a + Tk) * DH);
                marca(5);
                if (l == 1) {
                    const std::vector<int> idk(ids.begin() + a, ids.begin() + a + Tk);
                    if (!ple(E, pre, idk, pk, h)) return false;
                    marca(0);
                }
                if (!hiper(pre + "attn_hyper_connection.", h, Tk, x, &inj)) return false;
                marca(1);
                if (qwen4::capa_completa(l)) {
                    if (!atencion(E, l, pre + "self_attn.", x, Tk, pk, y)) return false;
                    marca(2);
                } else {
                    if (!lineal(E, l, pre + "linear_attn.", x, Tk, y)) return false;
                    marca(3);
                }
                inyectar(h, y, inj, Tk);
                marca(5);
                if (!hiper(pre + "mlp_hyper_connection.", h, Tk, x, &inj)) return false;
                marca(1);
                std::copy(h.begin(), h.end(), H.begin() + static_cast<size_t>(a) * DH);
                std::copy(x.begin(), x.end(), X.begin() + static_cast<size_t>(a) * D);
                std::copy(inj.begin(), inj.end(), INJ.begin() + static_cast<size_t>(a) * HC);
                marca(5);
            }
            if (!moe(l, pre + "mlp.", X, T, Y)) return false;
            marca(4);
            inyectar(H, Y, INJ, T);
            marca(5);
        }
        if (al_final) al_final(ids, H);  // docs/122
        // la mezcla final por tramos, como la haría la última llamada a adelante (o todas)
        salida.clear();
        for (int a = todas ? 0 : (T - 1) / tramo * tramo; a < T; a += tramo) {
            const int Tk = std::min(tramo, T - a);
            h.assign(H.begin() + static_cast<size_t>(a) * DH, H.begin() + static_cast<size_t>(a + Tk) * DH);
            if (!hiper("model.language_model.hyper_connection_mixer.", h, Tk, x, nullptr)) return false;
            salida.insert(salida.end(), x.begin(), x.end());
        }
        return true;
    }
    int cabida_expertos = 0;                       // docs/122: huecos por capa de la caché de expertos (0: sin grupos)
    std::function<bool(int, int)> en_cache;        // docs/122: ¿está ya en la caché el experto e de la capa l?
    bool expertos_directo = false;  // docs/107: producto de 4 bits sobre los expertos empaquetados con cualquier número de tokens
    // docs/107 §6: segundos de adelante_capas por parte: 0 PLE, 1 conexiones hiper, 2 atención completa, 3 memoria lineal,
    // 4 MoE (enrutador, compartido y expertos), 5 copias e inyecciones
    double capas_s[6] = {0, 0, 0, 0, 0, 0};
    bool denso_directo = false;  // docs/107 §6: lo denso de 4 bits con el producto entero también con más de 4 tokens
    // docs/107 §8: con muchos tokens, lo elemento a elemento (normas, sigmoides, silu, giros, redondeos, sumas) repartido
    // por filas entre hilos. Cada fila hace la misma cuenta en el mismo orden que en un hilo: mismos bits. Sin cinta ni
    // atribución (esas escriben por fila en estructuras compartidas).
    bool hilos_elementos = false;
    // docs/107 §8: lectura adelantada de los expertos de la capa (la pone el programa). empezar(l, usados) pide los
    // primeros; tomar(k) da el registro de usados[k] (nullptr si falla) y pide otro; terminar() espera lo que quede.
    std::function<bool(int, const std::vector<int>&)> flujo_empezar;
    std::function<const uint8_t*(int)> flujo_tomar;
    std::function<void()> flujo_terminar;
    bool en_hilos(int T) const { return hilos_elementos && T >= 32 && !cinta && !atribuir; }
    template <class F> void por_filas(int T, F&& f) {
        if (en_hilos(T)) para(T, [&](int a, int b) { for (int t = a; t < b; ++t) f(t); });
        else for (int t = 0; t < T; ++t) f(t);
    }

    // ---- docs/51: lm_head en dos etapas (nucleo/cabeza2.hpp) ----
    // Con `tabla2`, una llamada a cabeza() con UNA fila y sin objetivo (la generación voraz) elige el token con la
    // tabla en RAM y el logit exacto (este mismo núcleo int8: mismos bits) sólo de las filas candidatas, leídas del
    // disco. Si los candidatos pasan de tabla2_max o falla una lectura, se hace la pasada completa de siempre (sin
    // apuntarla en el plan de lectura adelantada). Con probabilidad ≥ 1 − tabla2_delta por token, el elegido es el
    // mismo que con lm_head entero.
    cabeza2::Tabla* tabla2 = nullptr;
    double tabla2_delta = 1e-9;
    int tabla2_max = 4096;
    bool tabla2_comprobar = false;  // además, la pasada completa, y se cuentan los tokens distintos (para verificar)
    struct Med2 {
        uint64_t tokens = 0, completas = 0, candidatos = 0, max_candidatos = 0, distintos = 0;
        double s_tabla = 0, s_filas = 0;
    } med2;
    // docs/53: los logits de TODAS las filas de lm_head para una fila x (D floats), con el mismo núcleo que la pasada
    // completa de cabeza() (mismos bits). Se lee del disco (no entra en el plan de lectura adelantada). Para el híbrido.
    bool logits_todos(const float* x, std::vector<float>& z) {
        const auto& t = nombre("lm_head.weight");
        z.resize(VOCAB);
        const int trozo = 4096;
        for (int f0 = 0; f0 < VOCAB; f0 += trozo) {
            const int n = std::min(trozo, VOCAB - f0);
            const double a = ahora();
            const Bf w = leer_matriz(t, f0, n);
            if (w.empty()) return false;
            const double b = ahora();
            med.s_leer += b - a;
            producto(x, 1, D, w, n, z.data() + f0);
            med.s_calc += ahora() - b;
        }
        return true;
    }
    // docs/56 (lente por capa): la mezcla final (hc_norm por corriente y puertas del hyper_connection_mixer, la misma
    // que cierra adelante()) de n filas H (n × DH) → x (n × D), la entrada de lm_head
    bool mezcla_final(const std::vector<float>& Hs, int n, std::vector<float>& x) {
        return hiper("model.language_model.hyper_connection_mixer.", Hs, n, x, nullptr);
    }
    // docs/56: lm_head por trozos de `trozo` filas sobre n filas X (n × D), con el núcleo de cabeza(): con las mismas n
    // filas, los mismos bits. f(f0, m, z, q, esc): z = n × m logits del trozo (por fila de X); q y esc, los enteros y
    // escalas del trozo si lm_head es int8g64 (si no, nullptr). Se lee del disco (no entra en el plan de lectura).
    bool lm_trozos(const float* X, int n, int trozo, const std::function<void(int, int, const float*, const int8_t*, const float*)>& f) {
        const auto& t = nombre("lm_head.weight");
        std::vector<float> z;
        for (int f0 = 0; f0 < VOCAB; f0 += trozo) {
            const int m = std::min(trozo, VOCAB - f0);
            const double a = ahora();
            const Bf w = leer_matriz(t, static_cast<uint64_t>(f0), static_cast<uint64_t>(m));
            if (w.empty()) return false;
            const double b = ahora();
            med.s_leer += b - a;
            z.resize(static_cast<size_t>(n) * m);
            producto(X, n, D, w, m, z.data());
            med.s_calc += ahora() - b;
            f(f0, m, z.data(), w.i8 ? w.q() : nullptr, w.i8 ? w.esc() : nullptr);
        }
        return true;
    }
    // docs/52: lo denso int8 de las capas con las activaciones en int16 por bloques de 64 (núcleo entero, mm_x16);
    // lm_head no (cabeza usa siempre el núcleo float: la tabla de docs/51 se certifica contra él)
    bool denso_i16 = false;
    // docs/52: perfil del cálculo (con `perfil`): por clase de matriz densa, segundos, pesos y llamadas; y los expertos
    bool perfil = false;
    struct PerfilMm { double s = 0, pesos = 0, s_lectura = 0; uint64_t llamadas = 0; };
    bool perfil_lectura = false;  // además, tras cada producto, una pasada que SÓLO lee los mismos pesos (el techo en el sitio)
    uint64_t perfil_sumidero = 0;
    std::map<std::string, PerfilMm> perfil_mm;
    double perfil_expertos_s = 0;
    uint64_t perfil_expertos = 0;
    // docs/122: el mejor token, sin certificado, para las propuestas: finalistas por la tabla (ids < propuesta_limite y los
    // vistos) y su logit exacto. margen: primero − segundo entre los finalistas. false si no hay tabla
    int propuesta_limite = 32768, propuesta_M = 16;
    bool cabeza_propuesta(const float* x, const std::vector<int>& vistos, int& elegido, double& margen) {
        const auto& t = nombre("lm_head.weight");
        if (!tabla2 || tabla2->c.V != VOCAB || tabla2->c.D != D || t.formato != nxlm2::Formato::int8g64) return false;
        cabeza2::Pregunta q;
        const auto hilos = [](int n, const std::function<void(int, int)>& f) { para(n, f); };
        cabeza2::preparar(*tabla2, x, tabla2_delta, q, hilos);
        const auto cand = cabeza2::finalistas(*tabla2, q, propuesta_limite, vistos, propuesta_M, hilos);
        const size_t K = cand.size();
        constexpr int B = D / 64;
        std::vector<int8_t> qb(K * D);
        std::vector<float> eb(K * B);
        std::vector<nxlm2::Modelo::Pieza> ps(K);
        for (size_t k = 0; k < K; ++k) ps[k] = {&t, static_cast<uint64_t>(cand[k]), 1, qb.data() + k * D, eb.data() + k * B};
        if (!K || !de(t).crudo_varios(ps)) return false;
        float b1 = -1e30f, b2 = -1e30f;
        for (size_t k = 0; k < K; ++k) {
            float z = 0;
            fila_i8(1, qb.data() + k * D, eb.data() + k * B, B, x, D, &z, 1);
            if (z > b1) b2 = b1, b1 = z, elegido = cand[k];
            else if (z > b2) b2 = z;
        }
        margen = static_cast<double>(b1) - b2;
        return true;
    }
    std::vector<float> c2_sup_, c2_inf_, c2_x_;
    // docs/122: los K tokens con mayor logit y sus logits EXACTOS sin leer lm_head entero, con las cotas que cabeza() acaba de
    // calcular para este mismo x. Si L_K es la K-ésima mayor cota INFERIOR, hay K tokens con logit ≥ L_K: los K mayores de
    // verdad tienen cota superior ≥ L_K. Mismo certificado (δ), mismos bits y mismo orden que la pasada completa. false (y no
    // toca nada) si no hay cotas de este x o los candidatos son más de `tope`.
    uint64_t mt_veces = 0, mt_candidatos = 0, mt_no = 0;
    double mt_s = 0;
    bool mayores_tabla(const float* x, int K, std::vector<int>& ids, std::vector<float>& zs, int tope = 4096) {
        const auto& t = nombre("lm_head.weight");
        if (!tabla2 || K < 1 || t.formato != nxlm2::Formato::int8g64 || c2_x_.size() != static_cast<size_t>(D) || c2_sup_.size() != static_cast<size_t>(VOCAB) ||
            std::memcmp(c2_x_.data(), x, D * sizeof(float)) != 0) { ++mt_no; return false; }
        const double a = ahora();
        std::vector<float> o = c2_inf_;
        std::nth_element(o.begin(), o.begin() + (K - 1), o.end(), std::greater<float>());
        const float L = o[static_cast<size_t>(K - 1)];
        std::vector<int> cand;
        for (int v = 0; v < VOCAB; ++v)
            if (c2_sup_[v] >= L) cand.push_back(v);
        const size_t N = cand.size();
        mt_candidatos += N;
        if (N < static_cast<size_t>(K) || N > static_cast<size_t>(tope)) { ++mt_no; return false; }
        constexpr int B = D / 64;
        std::vector<int8_t> qb(N * D);
        std::vector<float> eb(N * B), z(N);
        std::vector<nxlm2::Modelo::Pieza> ps(N);
        for (size_t k = 0; k < N; ++k) ps[k] = {&t, static_cast<uint64_t>(cand[k]), 1, qb.data() + k * D, eb.data() + k * B};
        if (!de(t).crudo_varios(ps)) { ++mt_no; return false; }
        para(static_cast<int>(N), [&](int k0, int k1) { for (int k = k0; k < k1; ++k) fila_i8(1, qb.data() + static_cast<size_t>(k) * D, eb.data() + static_cast<size_t>(k) * B, B, x, D, &z[static_cast<size_t>(k)], 1); });
        std::vector<int> r(N);
        for (size_t k = 0; k < N; ++k) r[k] = static_cast<int>(k);
        std::partial_sort(r.begin(), r.begin() + K, r.end(), [&](int i, int j) { return z[i] > z[j] || (z[i] == z[j] && cand[i] < cand[j]); });
        ids.clear(), zs.clear();
        for (int k = 0; k < K; ++k) ids.push_back(cand[r[k]]), zs.push_back(z[r[k]]);
        ++mt_veces, mt_s += ahora() - a;
        return true;
    }
    bool cabeza2_elegir(const float* x, int& elegido) {
        const auto& t = nombre("lm_head.weight");
        const cabeza2::Tabla& Tb = *tabla2;
        if (t.formato != nxlm2::Formato::int8g64 || Tb.c.V != VOCAB || Tb.c.D != D) return false;
        const double a = ahora();
        ++med2.tokens;
        cabeza2::Pregunta q;
        cabeza2::preparar(Tb, x, tabla2_delta, q, [](int n, const std::function<void(int, int)>& f) { para(n, f); });
        c2_sup_.resize(VOCAB), c2_inf_.resize(VOCAB);
        cabeza2::cotas_todas(Tb, q, c2_sup_.data(), c2_inf_.data(), [](int n, const std::function<void(int, int)>& f) { para(n, f); });
        c2_x_.assign(x, x + D);  // docs/122: las cotas quedan para mayores_tabla
        float L = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < VOCAB; ++v) L = std::max(L, c2_inf_[v]);
        std::vector<int> cand;
        float U2 = -std::numeric_limits<float>::infinity();  // motor 114: la mayor cota SUPERIOR de los que no son candidatos (< L)
        for (int v = 0; v < VOCAB; ++v)
            if (c2_sup_[v] >= L) cand.push_back(v);
            else U2 = std::max(U2, c2_sup_[v]);
        const double b = ahora();
        med2.s_tabla += b - a, med.s_calc += b - a;
        const int K = static_cast<int>(cand.size());
        if (K == 0 || K > tabla2_max) { ++med2.completas; return false; }
        const int B = D / 64;
        std::vector<int8_t> qb(static_cast<size_t>(K) * D);
        std::vector<float> eb(static_cast<size_t>(K) * B);
        std::vector<nxlm2::Modelo::Pieza> ps(K);
        for (int k = 0; k < K; ++k) ps[k] = {&t, static_cast<uint64_t>(cand[k]), 1, qb.data() + static_cast<size_t>(k) * D, eb.data() + static_cast<size_t>(k) * B};
        if (!de(t).crudo_varios(ps)) { ++med2.completas; return false; }
        const double c = ahora();
        med2.s_filas += c - b, med.s_leer += c - b;
        float best = -1e30f, seg = -1e30f;  // seg: el segundo logit exacto entre los candidatos (docs/71; no cambia la elección)
        int seg_id = -1;
        elegido = cand[0];
        for (int k = 0; k < K; ++k) {  // el mismo núcleo y el mismo desempate (primer máximo por índice) que la pasada completa
            float z = 0;
            fila_i8(1, qb.data() + static_cast<size_t>(k) * D, eb.data() + static_cast<size_t>(k) * B, B, x, D, &z, 1);
            if (z > best) seg = best, seg_id = elegido, best = z, elegido = cand[k];
            else if (z > seg) seg = z, seg_id = cand[k];
        }
        if (seg <= -1e30f) seg_id = -1;
        // docs/71: cota INFERIOR del margen entre el elegido y el segundo de todo el vocabulario. Los que no son candidatos
        // tienen cota superior < L, así que su logit es < L: el segundo de verdad es ≤ máx(seg, L).
        // Motor 114: L es la mayor cota INFERIOR, a menudo la del propio elegido, y entonces la cota del margen es sólo la
        // holgura de su tabla (palabras clarísimas contadas como dudosas). Lo que de verdad acota a los no candidatos es su
        // mayor cota SUPERIOR, U2 < L: el segundo es ≤ máx(seg, U2). Sigue siendo una cota válida y nunca menor que la de antes.
        // No cambia la elección (mismos bits). La de antes queda en ultimo_margen_l para compararlas (--medir-margen).
        ultimo_margen_l = static_cast<double>(best) - std::max(static_cast<double>(seg), static_cast<double>(L));
        ultimo_margen = static_cast<double>(best) - std::max(static_cast<double>(seg), static_cast<double>(U2));
        ultimo_segundo = seg >= U2 ? seg_id : -1;  // el segundo, si se sabe cuál es (si no, puede ser uno que no es candidato)
        med.s_calc += ahora() - c;
        med2.candidatos += static_cast<uint64_t>(K), med2.max_candidatos = std::max<uint64_t>(med2.max_candidatos, static_cast<uint64_t>(K));
        return true;
    }

    // log p(objetivo[t] | …) de cada fila de x (T × 2048) por lm_head en trozos; y el argmax de cada fila
    // docs/71: margen (cota inferior) del último token elegido por la cabeza en dos etapas; NaN si no hubo (pasada completa)
    double ultimo_margen = std::numeric_limits<double>::quiet_NaN();
    double ultimo_margen_l = std::numeric_limits<double>::quiet_NaN();  // motor 114: la cota de antes (con L), para comparar
    int ultimo_segundo = -1;                                             // motor 114: el id del segundo, si se sabe
    bool cabeza(const std::vector<float>& x, int T, const std::vector<int>& objetivo, std::vector<double>& logp, std::vector<int>& mejor) {
        ultimo_margen = std::numeric_limits<double>::quiet_NaN(), ultimo_margen_l = std::numeric_limits<double>::quiet_NaN(), ultimo_segundo = -1;
        const auto* t = &nombre("lm_head.weight");
        const int trozo = 4096;
        // docs/51: generación voraz con la tabla
        const bool con_tabla = tabla2 && T == 1 && objetivo.empty() && !verificar_logits && !certificar && !medir_entropia && !(simular9 && simular9_lmhead) && fallo_fila < 0;
        int elegido_c2 = -1;
        if (con_tabla && cabeza2_elegir(x.data(), elegido_c2) && !tabla2_comprobar) {
            mejor.assign(1, elegido_c2), logp.assign(1, 0.0);
            return true;
        }
        std::vector<float> z(static_cast<size_t>(T) * trozo);
        veredicto_logits = Freivalds::Veredicto{};
        if (verificar_logits) {
            if (verificar_logits->N != VOCAB || verificar_logits->K != D) verificar_logits->iniciar(VOCAB, D, verificar_semilla);
            verificar_logits->empezar(T);
        }
        veredicto_decision = Certificado::Veredicto{};
        Certificado* cert = certificar && t->formato != nxlm2::Formato::q9fila && !(simular9 && simular9_lmhead) ? certificar : nullptr;
        std::vector<float> wcert, zcert;  // zcert: los logits de la última fila (docs/33 §1)
        if (cert) {
            if (cert->N != VOCAB || cert->K != D) cert->iniciar(VOCAB, D);
            zcert.resize(VOCAB);
        }
        std::vector<double> mx(T, -1e300), se(T, 0), obj(T, 0), sv(medir_entropia ? T : 0, 0.0);
        std::vector<float> best(T, -1e30f);
        mejor.assign(T, 0);
        for (int f0 = 0; f0 < VOCAB; f0 += trozo) {
            const int n = std::min(trozo, VOCAB - f0);
            const double a = ahora();
            // bf16 o int8 (adelantada si se puede); con la tabla de docs/51, la pasada completa es la excepción y no
            // entra en el plan de lectura adelantada ni en lo residente
            const Bf w = con_tabla ? leer_matriz(*t, f0, n) : simular9 && simular9_lmhead ? simular_9(*t, pieza(*t, f0, n), n) : pieza(*t, f0, n);
            if (w.empty()) return false;
            med.s_leer += ahora() - a;
            const double b = ahora();
            producto(x.data(), T, D, w, n, z.data());
            if (fallo_fila >= f0 && fallo_fila < f0 + n)  // sólo para probar la comprobación (docs/30 §1)
                for (int i = 0; i < T; ++i) z[static_cast<size_t>(i) * n + (fallo_fila - f0)] += fallo_delta;
            double t_ver = 0;
            if (verificar_logits) {  // docs/30 §1: Freivalds sobre ESTOS z, los que van al muestreador
                const double cv = ahora();
                Freivalds& F = *verificar_logits;
                if (!F.completo) {
                    if (w.q9) verificar_logits = nullptr;  // sin pasar a float aquí: no se comprueba
                    else {
                        std::vector<float> fila(D);
                        for (int j = 0; j < n; ++j) {
                            const size_t b = static_cast<size_t>(j) * D;
                            if (w.i8)
                                for (int i = 0; i < D; ++i) fila[i] = static_cast<float>(w.q()[b + i]) * w.esc()[(b + i) / 64];
                            else
                                for (int i = 0; i < D; ++i) fila[i] = nxlm2::bf16_a_float(w.data()[b + i]);
                            F.fila(f0 + j, fila.data());
                        }
                    }
                }
                if (verificar_logits) F.salidas(f0, n, z.data(), n);
                t_ver = ahora() - cv;
                med.s_verificar += t_ver;
            }
            if (cert) {  // docs/32 §4 y docs/33 §1: sobre estos mismos z; las normas de las filas, sólo la primera vez
                const double cc = ahora();
                std::copy_n(&z[static_cast<size_t>(T - 1) * n], n, &zcert[f0]);
                if (!cert->listo) {
                    if (w.i8) cert->normas_i8(f0, n, w.q(), w.esc());
                    else {
                        wcert.resize(static_cast<size_t>(n) * D);
                        for (size_t i = 0; i < wcert.size(); ++i) wcert[i] = nxlm2::bf16_a_float(w.data()[i]);
                        cert->normas_f32(f0, n, wcert.data());
                    }
                }
                const double tc = ahora() - cc;
                med.s_certificar += tc, t_ver += tc;
            }
            for (int i = 0; i < T; ++i)
                for (int j = 0; j < n; ++j) {
                    const double v = z[static_cast<size_t>(i) * n + j];
                    if (medir_entropia) {  // docs/34 §4: sv = Σ e^(v−máx)·(v − máx), reescalado al subir el máximo
                        if (v > mx[i]) sv[i] = (sv[i] + se[i] * (mx[i] - v)) * ng::mates::exp(mx[i] - v);
                        else sv[i] += ng::mates::exp(v - mx[i]) * (v - mx[i]);
                    }
                    if (v > mx[i]) se[i] = se[i] * ng::mates::exp(mx[i] - v) + 1, mx[i] = v;
                    else se[i] += ng::mates::exp(v - mx[i]);
                    if (v > best[i]) best[i] = static_cast<float>(v), mejor[i] = f0 + j;
                    if (!objetivo.empty() && objetivo[i] == f0 + j) obj[i] = v;
                }
            med.s_calc += ahora() - b - t_ver;  // la comprobación va aparte (s_verificar)
        }
        if (con_tabla && tabla2_comprobar && elegido_c2 >= 0 && elegido_c2 != mejor[0]) ++med2.distintos;
        logp.assign(T, 0);
        for (int i = 0; i < T; ++i) logp[i] = obj[i] - mx[i] - ng::mates::log(se[i]);
        if (medir_entropia) {  // H = log Σe^(v−máx) − Σ e^(v−máx)(v−máx) / Σe^(v−máx), en nats
            entropia.assign(T, 0.0);
            for (int i = 0; i < T; ++i) entropia[i] = ng::mates::log(se[i]) - sv[i] / se[i];
        }
        if (verificar_logits) {
            const double c = ahora();
            veredicto_logits = verificar_logits->cerrar(x.data());
            med.s_verificar += ahora() - c;
        }
        if (cert) {  // la profundidad de redondeo del núcleo que se usó (nucleo/certificado.hpp)
            const double c = ahora();
            const int d = t->formato == nxlm2::Formato::int8g64 && T <= 4 ? D / 64 + 8 : D / 8 + 4;
            veredicto_decision = cert->decidir(zcert.data(), &x[static_cast<size_t>(T - 1) * D], d, [&](int f, double* w) { return fila_lm_double(f, w); });
            med.s_certificar += ahora() - c;
            logits_ult = std::move(zcert), x_ult.assign(x.begin() + static_cast<size_t>(T - 1) * D, x.begin() + static_cast<size_t>(T) * D), d_ult = d;
        }
        return true;
    }
    // docs/34 §2: con certificar, los logits de la última fila de la última cabeza (los que van al muestreador), su x
    // y la profundidad de redondeo; cotas_logits da β de todas (nivel 0) y la exacta de `exactas`
    std::vector<float> logits_ult, x_ult;
    int d_ult = 0;
    // docs/34 §4: con medir_entropia, cabeza deja la entropía (nats) de la distribución de cada fila
    bool medir_entropia = false;
    std::vector<double> entropia;
    bool cotas_logits(std::vector<double>& beta, const std::vector<int>& exactas) {
        if (!certificar || logits_ult.size() != static_cast<size_t>(VOCAB)) return false;
        beta.resize(VOCAB);
        if (!certificar->cotas0(x_ult.data(), d_ult, beta.data())) return false;
        std::vector<double> w(D);
        for (int f : exactas) {
            if (!fila_lm_double(f, w.data())) return false;
            beta[f] = std::min(beta[f], certificar->cota_exacta(w.data(), x_ult.data(), d_ult));
        }
        return true;
    }
    bool fila_lm_double(int f, double* w) {
        const Bf b = leer_matriz(nombre("lm_head.weight"), static_cast<uint64_t>(f), 1);
        if (b.empty() || b.q9) return false;
        for (int i = 0; i < D; ++i) w[i] = b.i8 ? static_cast<double>(b.q()[i]) * b.esc()[i / 64] : static_cast<double>(nxlm2::bf16_a_float(b.data()[i]));
        return true;
    }

private:
    nxlm2::Modelo& M_;
    static double ahora() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    // el tensor se busca primero en `denso` (si lo hay) y luego en el .nexllm
    const nxlm2::Tensor& nombre(const std::string& n) {
        const bool original = enrutador_original && n.size() >= 15 && n.compare(n.size() - 15, 15, "mlp.gate.weight") == 0;
        const auto* t = denso && !original ? denso->buscar(n) : nullptr;
        if (!t) t = M_.buscar(n);
        if (!t) { std::printf("falta el tensor %s\n", n.c_str()); std::fflush(stdout); std::abort(); }
        return *t;
    }
    // el archivo al que pertenece un tensor dado por nombre()
    nxlm2::Modelo& de(const nxlm2::Tensor& t) {
        if (denso) {
            const auto& v = denso->tensores();
            if (!v.empty() && &t >= v.data() && &t < v.data() + v.size()) return *denso;
        }
        return M_;
    }
    // matriz en bf16 tal como está en el archivo, en un búfer que se reutiliza (docs/17 §1.4: pedir memoria nueva por
    // tensor costaba ≈ 1,9 s por token y pasar a float ≈ 1 s; así no se hace ninguna de las dos cosas)
    // (en int8 por bloques de 64 — docs/18 — el búfer guarda q y detrás las escalas por bloque)
    // (con cerrojo: el hilo que adelanta lecturas también toma y devuelve búferes; docs/19)
    struct Reserva {
        std::mutex m;
        std::vector<std::vector<uint8_t>> v;
    };
    Reserva reserva_;
    struct Bf {
        std::vector<uint8_t> v;
        size_t n = 0;  // bytes en uso
        bool i8 = false;
        size_t off_esc = 0;
        bool q9 = false;                // q9fila: filas empaquetadas; signos = los del giro del tensor
        const float* signos = nullptr;
        Reserva* reserva = nullptr;
        const uint8_t* ext = nullptr;  // pieza residente (docs/20): los bytes viven en la zona fija, no en v
        const nxlm2::Tensor* t = nullptr;  // de qué tensor es (sólo para el perfil, docs/52)
        bool q4 = false;                   // docs/55 §4: 4 bits del contenedor .q4c (ext = códigos, off_esc = N·K/2)
        q4::Planos planos;                 // docs/110 §17–18: los planos de bits por tramos de filas (n = 0: todo a 4 bits)
        Bf() = default;
        Bf(Bf&& o) noexcept
            : v(std::move(o.v)), n(o.n), i8(o.i8), off_esc(o.off_esc), q9(o.q9), signos(o.signos), reserva(o.reserva), ext(o.ext), t(o.t), q4(o.q4),
              planos(o.planos) {
            o.n = 0, o.reserva = nullptr, o.ext = nullptr;
        }
        Bf(const Bf&) = delete;
        Bf& operator=(const Bf&) = delete;
        ~Bf() {
            if (reserva && !v.empty()) {
                std::lock_guard<std::mutex> g(reserva->m);
                reserva->v.push_back(std::move(v));
            }
        }
        bool empty() const { return n == 0; }
        const uint8_t* base() const { return ext ? ext : v.data(); }
        const uint16_t* data() const { return reinterpret_cast<const uint16_t*>(base()); }
        const int8_t* q() const { return reinterpret_cast<const int8_t*>(base()); }
        const float* esc() const { return reinterpret_cast<const float*>(base() + off_esc); }
    };
    Bf tomar(size_t n) {  // n bytes
        Bf b;
        b.reserva = &reserva_, b.n = n;
        {
            std::lock_guard<std::mutex> g(reserva_.m);
            auto& R = reserva_.v;
            int mejor = -1, mayor = -1;  // el más pequeño que baste; si ninguno basta, el más grande (y se agranda una vez)
            for (int i = 0; i < static_cast<int>(R.size()); ++i) {
                const size_t s = R[i].size();
                if (s >= n && (mejor < 0 || s < R[mejor].size())) mejor = i;
                if (mayor < 0 || s > R[mayor].size()) mayor = i;
            }
            if (mejor < 0) mejor = mayor;
            if (mejor >= 0) {
                b.v = std::move(R[mejor]);
                R.erase(R.begin() + mejor);
            }
        }
        if (b.v.size() < n) b.v.resize(n);
        return b;
    }
    // búfer (vacío) para n filas de t: bf16 → 2·n·C bytes; int8g64 → q (rellenado a 64) y detrás las escalas
    std::mutex signos_m_;
    std::map<const nxlm2::Tensor*, std::vector<float>> signos_;
    const float* signos_de(const nxlm2::Tensor& t) {
        std::lock_guard<std::mutex> g(signos_m_);
        auto& s = signos_[&t];
        if (s.empty()) s = q9::signos(fnv(t.nombre), static_cast<int>(t.columnas()));
        return s.data();
    }
    Bf preparar(const nxlm2::Tensor& t, uint64_t n) {
        const uint64_t e = n * t.columnas();
        if (t.formato == nxlm2::Formato::bf16) return tomar(2 * e);
        if (t.formato == nxlm2::Formato::q9fila) {
            Bf b = tomar(n * nxlm2::bytes_fila_q9(t.columnas()));
            b.q9 = true, b.signos = signos_de(t);
            return b;
        }
        if (t.formato == nxlm2::Formato::int8g64) {
            const size_t off = (e + 63) / 64 * 64;
            Bf b = tomar(off + 4 * (e / 64));
            b.i8 = true, b.off_esc = off;
            return b;
        }
        std::printf("%s: formato no previsto\n", t.nombre.c_str());
        std::fflush(stdout);
        std::abort();
    }
    // filas f0…f0+n−1 de una matriz bf16 o int8g64 en un búfer de la reserva
    Bf leer_matriz(const nxlm2::Tensor& t, uint64_t f0, uint64_t n) {
        Bf b = preparar(t, n);
        const bool ok = b.q9 ? de(t).crudo_q9(t, f0, n, b.v.data())
                        : b.i8 ? de(t).int8_crudo(t, f0, n, reinterpret_cast<int8_t*>(b.v.data()), reinterpret_cast<float*>(b.v.data() + b.off_esc))
                             : de(t).crudo_bf16(t, f0, n, reinterpret_cast<uint16_t*>(b.v.data()));
        if (!ok) b.n = 0;
        return b;
    }

    // ---- lectura adelantada de lo denso (docs/19, opción 2) ----
    // Cada pasada (adelante + cabeza) graba la lista de piezas densas que pide, en orden. En la pasada siguiente, si hay
    // `denso_adelanto` (otra instancia abierta sobre el MISMO archivo denso), un hilo las lee por adelantado en lotes
    // (una llamada al lector por lote, trozos de 1 MB repartidos entre todos los lectores) hasta `presupuesto` bytes por
    // delante del cálculo. Si una pieza pedida no es la que toca, se para el hilo y se sigue leyendo como siempre.
    // Los bytes son los mismos: el resultado es el mismo bit a bit.
    struct Pieza {
        const nxlm2::Tensor* t;
        uint64_t f0, n;
        bool operator==(const Pieza& o) const { return t == o.t && f0 == o.f0 && n == o.n; }
        bool operator<(const Pieza& o) const { return t != o.t ? t < o.t : f0 != o.f0 ? f0 < o.f0 : n < o.n; }
    };
    std::vector<Pieza> plan_, grabando_;
    struct Adelanto {
        std::mutex m;
        std::condition_variable cv;
        std::vector<Pieza> plan;
        std::deque<Bf> cola;
        size_t bytes = 0, tomadas = 0;
        bool parar = false, fin = false;
        std::thread hilo;
    };
    std::unique_ptr<Adelanto> ad_;
    static size_t bytes_pieza(const Pieza& p) {
        const uint64_t e = p.n * p.t->columnas();
        if (p.t->formato == nxlm2::Formato::q9fila) return p.n * nxlm2::bytes_fila_q9(p.t->columnas());
        return p.t->formato == nxlm2::Formato::bf16 ? 2 * e : (e + 63) / 64 * 64 + 4 * (e / 64);
    }
    void adelantar(Adelanto& A, size_t presupuesto, size_t lote) {
        const auto& P = A.plan;
        for (size_t i = 0; i < P.size();) {
            size_t j = i, b = 0;
            while (j < P.size() && (j == i || b + bytes_pieza(P[j]) <= lote)) b += bytes_pieza(P[j]), ++j;
            {
                const double a = ahora();
                std::unique_lock<std::mutex> l(A.m);
                A.cv.wait(l, [&] { return A.parar || A.bytes == 0 || A.bytes + b <= presupuesto; });
                if (A.parar) break;
                med.s_lector_lleno += ahora() - a;
            }
            std::vector<Bf> bs;
            std::vector<nxlm2::Modelo::Pieza> ps;
            bs.reserve(j - i);
            for (size_t k = i; k < j; ++k) {
                bs.push_back(preparar(*P[k].t, P[k].n));
                Bf& x = bs.back();
                ps.push_back({P[k].t, P[k].f0, P[k].n, x.v.data(), x.i8 ? reinterpret_cast<float*>(x.v.data() + x.off_esc) : nullptr});
            }
            const double a = ahora();
            if (!denso_adelanto->crudo_varios(ps)) break;
            {
                std::lock_guard<std::mutex> g(A.m);
                med.s_lector += ahora() - a;
                for (auto& x : bs) A.bytes += x.n, A.cola.push_back(std::move(x));
            }
            A.cv.notify_all();
            i = j;
        }
        {
            std::lock_guard<std::mutex> g(A.m);
            A.fin = true;
        }
        A.cv.notify_all();
    }
    void parar_adelanto() {
        if (!ad_) return;
        {
            std::lock_guard<std::mutex> g(ad_->m);
            ad_->parar = true;
        }
        ad_->cv.notify_all();
        if (ad_->hilo.joinable()) ad_->hilo.join();
        ad_.reset();
    }
    void empezar_pasada() {
        parar_adelanto();
        if (!grabando_.empty()) plan_ = std::move(grabando_);
        grabando_.clear();
        if (!res_hecho_ && residente_bytes && denso && !plan_.empty()) hacer_residentes();
        if (!denso_adelanto || plan_.empty()) return;
        const char* e1 = std::getenv("NG_ADELANTO_MB");
        const char* e2 = std::getenv("NG_LOTE_MB");
        const size_t presupuesto = static_cast<size_t>(e1 ? std::max(1, std::atoi(e1)) : 256) << 20;
        const size_t lote = static_cast<size_t>(e2 ? std::max(1, std::atoi(e2)) : 32) << 20;
        if (e1 && std::atoi(e1) <= 0) return;  // NG_ADELANTO_MB=0: sin adelanto
        ad_ = std::make_unique<Adelanto>();
        if (res_.empty()) ad_->plan = plan_;
        else
            for (const auto& p : plan_)
                if (!res_.count(p)) ad_->plan.push_back(p);  // las residentes no se leen
        ad_->hilo = std::thread([this, presupuesto, lote] {
            fijar_auxiliar();  // docs/25 §2
            adelantar(*ad_, presupuesto, lote);
        });
    }
    // ---- lo denso residente (docs/20) ----
    struct Residente { size_t off = 0, n = 0, off_esc = 0; bool i8 = false, q9 = false; const float* signos = nullptr; };
    std::map<Pieza, Residente> res_;
    uint8_t* res_zona_ = nullptr;
    size_t res_zona_bytes_ = 0;
    bool res_hecho_ = false;
    InfoResidente res_info_;
    std::map<const nxlm2::Tensor*, std::vector<float>> pequenos_;
    Bf vista(const Residente& r) const {  // sin reserva: al destruirse no devuelve nada
        Bf b;
        b.ext = res_zona_ + r.off, b.n = r.n, b.i8 = r.i8, b.off_esc = r.off_esc, b.q9 = r.q9, b.signos = r.signos;
        return b;
    }
    void hacer_residentes() {
        res_hecho_ = true;
        const double a0 = ahora();
        // piezas distintas en el orden de la pasada
        std::vector<Pieza> U;
        {
            std::map<Pieza, bool> visto;
            for (const auto& p : plan_)
                if (!visto[p]) visto[p] = true, U.push_back(p);
        }
        auto tam = [](const Pieza& p) { return (bytes_pieza(p) + 63) / 64 * 64; };
        size_t total = 0;
        for (const auto& p : U) total += tam(p);
        std::vector<Pieza> elegidas;
        size_t usado = 0;
        if (residente_orden == 3 && residente_filas) {  // las del nivel RAM del índice (docs/23)
            for (const auto& p : U)
                if (static_cast<uint64_t>(p.f0) + p.n <= residente_filas(*p.t) && usado + tam(p) <= residente_bytes) elegidas.push_back(p), usado += tam(p);
        } else if (residente_orden == 2) {  // repartidas: lo elegido sigue a la fracción presupuesto/total a lo largo de la pasada
            const double f = std::min(1.0, static_cast<double>(residente_bytes) / std::max<size_t>(1, total));
            size_t acum = 0;
            for (const auto& p : U) {
                acum += tam(p);
                if (usado + tam(p) <= f * acum && usado + tam(p) <= residente_bytes) elegidas.push_back(p), usado += tam(p);
            }
        } else {
            std::vector<Pieza> V = U;
            if (residente_orden == 1) std::reverse(V.begin(), V.end());
            for (const auto& p : V)
                if (usado + tam(p) <= residente_bytes) elegidas.push_back(p), usado += tam(p);
        }
        if (elegidas.empty()) return;
#ifdef _WIN32
        res_zona_ = static_cast<uint8_t*>(VirtualAlloc(nullptr, usado, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (!res_zona_) return;
        res_zona_bytes_ = usado;
        if (residente_fijar) {
            SIZE_T mn = 0, mx = 0;
            HANDLE h = GetCurrentProcess();
            if (GetProcessWorkingSetSize(h, &mn, &mx) && SetProcessWorkingSetSize(h, mn + usado + (64u << 20), mx + usado + (64u << 20)))
                res_info_.fijado = VirtualLock(res_zona_, usado) != 0;
        }
#else
        res_zona_ = static_cast<uint8_t*>(std::aligned_alloc(64, usado));
        if (!res_zona_) return;
        res_zona_bytes_ = usado;
#endif
        // lectura: por lotes de ≈ 64 MB, cada uno con una llamada al lector (trozos repartidos entre todos los lectores)
        size_t off = 0;
        std::vector<nxlm2::Modelo::Pieza> ps;
        std::vector<std::pair<Pieza, Residente>> nuevas;
        size_t lote = 0;
        auto vaciar = [&] {
            if (ps.empty()) return true;
            if (!denso->crudo_varios(ps)) return false;
            for (auto& [p, r] : nuevas) res_.emplace(p, r);
            ps.clear(), nuevas.clear(), lote = 0;
            return true;
        };
        for (const auto& p : elegidas) {
            const auto& t = *p.t;
            Residente r;
            r.off = off, r.n = bytes_pieza(p);
            if (t.formato == nxlm2::Formato::q9fila) r.q9 = true, r.signos = signos_de(t);
            else if (t.formato == nxlm2::Formato::int8g64) r.i8 = true, r.off_esc = (p.n * t.columnas() + 63) / 64 * 64;
            else if (t.formato != nxlm2::Formato::bf16) continue;
            ps.push_back({p.t, p.f0, p.n, res_zona_ + off, r.i8 ? reinterpret_cast<float*>(res_zona_ + off + r.off_esc) : nullptr});
            nuevas.push_back({p, r});
            off += tam(p), lote += tam(p);
            if (lote >= (64u << 20) && !vaciar()) break;
        }
        if (!vaciar()) {  // si falla una lectura, nada residente: todo como antes
            res_.clear();
            liberar_residentes();
            return;
        }
        for (const auto& [p, r] : res_) res_info_.bytes += r.n;
        res_info_.piezas = res_.size();
        res_info_.s_carga = ahora() - a0;
    }
    void liberar_residentes() {
        res_.clear();
        if (!res_zona_) return;
#ifdef _WIN32
        if (res_info_.fijado) VirtualUnlock(res_zona_, res_zona_bytes_);
        VirtualFree(res_zona_, 0, MEM_RELEASE);
#else
        std::free(res_zona_);
#endif
        res_zona_ = nullptr, res_zona_bytes_ = 0;
    }
    // la pieza (t, f0, n): de la cola si es la que toca; si no, leída ahora
    Bf pieza(const nxlm2::Tensor& t, uint64_t f0, uint64_t n) {
        Bf b = pieza_(t, f0, n);
        b.t = &t;
        return b;
    }
    Bf pieza_(const nxlm2::Tensor& t, uint64_t f0, uint64_t n) {
        const bool del_denso = denso && &de(t) == denso;
        if (del_denso) grabando_.push_back({&t, f0, n});
        if (del_denso && !res_.empty()) {
            const auto it = res_.find(Pieza{&t, f0, n});
            if (it != res_.end()) {
                ++med.residentes;
                return vista(it->second);
            }
        }
        if (del_denso && ad_) {
            Adelanto& A = *ad_;
            std::unique_lock<std::mutex> l(A.m);
            if (A.tomadas < A.plan.size() && A.plan[A.tomadas] == Pieza{&t, f0, n}) {
                A.cv.wait(l, [&] { return !A.cola.empty() || A.fin; });
                if (!A.cola.empty()) {
                    Bf b(std::move(A.cola.front()));
                    A.cola.pop_front();
                    A.bytes -= b.n, ++A.tomadas;
                    l.unlock();
                    A.cv.notify_all();
                    ++med.adelantadas;
                    return b;
                }
            }
            l.unlock();
            parar_adelanto();
            ++med.adelanto_roto;
        }
        return leer_matriz(t, f0, n);
    }
    Bf cargar_bf(const std::string& n) {
        if (lineal4)  // docs/55 §4: las matrices del contenedor de 4 bits, fijas en RAM; no se leen ni entran en el plan
            if (const auto* t4 = lineal4->buscar(n)) {
                Bf b;
                b.ext = t4->cod, b.n = t4->bytes(), b.q4 = true, b.off_esc = static_cast<size_t>(t4->bytes_cod() + t4->bytes_plano()), b.t = &nombre(n);
                b.planos = t4->planos();  // docs/110 §17–18 (con 4 bits: n = 0, como antes)
                return b;
            }
        const auto& t = nombre(n);
        const double a = ahora();
        Bf b = pieza(t, 0, t.filas());
        med.s_leer += ahora() - a;
        if (!simular4.empty())
            for (const auto& s : simular4)
                if (t.nombre.find(s) != std::string::npos) return simular_4(t, std::move(b), t.filas());
        if (!simular9) return b;
        return simular_9(t, std::move(b), t.filas());
    }
    // docs/55: la matriz llevada a 4 bits por grupos de G columnas (simétrico, −7…7) y de vuelta a bf16
    Bf simular_4(const nxlm2::Tensor& t, Bf b, uint64_t F) {
        const int C = static_cast<int>(t.columnas()), G = simular4_grupo;
        if (b.empty() || b.q9 || t.ndim != 2 || G <= 0 || C % G) return b;
        Bf o = tomar(2 * F * static_cast<uint64_t>(C));
        std::mutex mx;
        // docs/55 §3: con simular4_dir, los 4 bits vienen de GPTQ (mediciones/gptq4.cpp): <dir>/<nombre>.g<G>.q4 =
        // "GQ4\0", N, K, G (uint32), N·K/2 bytes de códigos (dos por byte, c+8, el bajo primero), N·K/G escalas float
        std::vector<uint8_t> cod;
        std::vector<float> esc4;
        if (!simular4_dir.empty()) {
            const std::string ruta = simular4_dir + "/" + t.nombre + ".g" + std::to_string(G) + ".q4";
            std::FILE* f = std::fopen(ruta.c_str(), "rb");
            uint32_t h[4] = {};
            bool ok = f && std::fread(h, 4, 4, f) == 4 && std::memcmp(h, "GQ4", 4) == 0 && h[1] == F && h[2] == static_cast<uint32_t>(C) &&
                      h[3] == static_cast<uint32_t>(G);
            if (ok) {
                cod.resize(F * static_cast<uint64_t>(C) / 2), esc4.resize(F * static_cast<uint64_t>(C) / G);
                ok = std::fread(cod.data(), 1, cod.size(), f) == cod.size() && std::fread(esc4.data(), 4, esc4.size(), f) == esc4.size();
            }
            if (f) std::fclose(f);
            if (!ok) {
                std::printf("4 bits GPTQ: falta o no cuadra %s\n", ruta.c_str());
                return Bf{};
            }
        }
        para(static_cast<int>(F), [&](int f0, int f1) {
            std::vector<float> w(C);
            double e2 = 0, w2 = 0;
            for (int f = f0; f < f1; ++f) {
                const size_t base = static_cast<size_t>(f) * C;
                if (b.i8)
                    for (int i = 0; i < C; ++i) w[i] = b.q()[base + i] * b.esc()[(base + i) / 64];
                else
                    for (int i = 0; i < C; ++i) w[i] = nxlm2::bf16_a_float(b.data()[base + i]);
                uint16_t* d = reinterpret_cast<uint16_t*>(o.v.data()) + base;
                for (int g0 = 0; g0 < C; g0 += G) {
                    float m = 0;
                    for (int i = g0; i < g0 + G; ++i) m = std::max(m, std::fabs(w[i]));
                    const float s = !cod.empty() ? esc4[(base + g0) / G] : m > 0 ? m / 7.f : 1.f;
                    for (int i = g0; i < g0 + G; ++i) {
                        const float v = !cod.empty() ? s * static_cast<float>(((cod[(base + i) / 2] >> (4 * ((base + i) & 1))) & 15) - 8)
                                                     : s * std::clamp(std::nearbyint(w[i] / s), -7.f, 7.f);
                        uint32_t u;
                        std::memcpy(&u, &v, 4);
                        u += 0x7FFFu + ((u >> 16) & 1u);
                        d[i] = static_cast<uint16_t>(u >> 16);
                        const double dv = static_cast<double>(nxlm2::bf16_a_float(d[i])) - w[i];
                        e2 += dv * dv, w2 += static_cast<double>(w[i]) * w[i];
                    }
                }
            }
            std::lock_guard<std::mutex> g(mx);
            sim4_e2 += e2, sim4_w2 += w2;
        });
        ++sim4_matrices;
        return o;
    }
    // docs/19, opción 1 (medida previa): la matriz como quedaría a 9 niveles — giro de Hadamard en la entrada (signos
    // de una semilla por nombre), paso de mínimo error por fila, redondeo, giro de vuelta — y de nuevo en bf16. Sólo
    // matrices con columnas potencia de 2 (≥ 64) y ≥ 65536 elementos; lm_head sólo con simular9_lmhead.
    static uint64_t fnv(const std::string& s) { return q9::semilla_nombre(s); }
    Bf simular_9(const nxlm2::Tensor& t, Bf b, uint64_t F) {
        const int C = static_cast<int>(t.columnas());
        const bool lm = t.nombre.rfind("lm_head", 0) == 0;
        if (b.empty() || b.q9 || t.ndim != 2 || C < 64 || (C & (C - 1)) || t.elementos < (1u << 16) || (lm && !simular9_lmhead) ||
            (!simular9_solo.empty() && t.nombre.find(simular9_solo) == std::string::npos))
            return b;
        Bf o = tomar(2 * F * static_cast<uint64_t>(C));
        const std::vector<float> Dg = q9::signos(fnv(t.nombre), C);
        std::mutex mx;
        const float s = 1.f / std::sqrt(static_cast<float>(C));
        para(static_cast<int>(F), [&](int f0, int f1) {
            std::vector<float> w(C), r(C);
            double e2 = 0, w2 = 0;
            for (int f = f0; f < f1; ++f) {
                const size_t base = static_cast<size_t>(f) * C;
                if (b.i8) {
                    for (int i = 0; i < C; ++i) w[i] = b.q()[base + i] * b.esc()[(base + i) / 64];
                } else
                    for (int i = 0; i < C; ++i) w[i] = nxlm2::bf16_a_float(b.data()[base + i]);
                r = w;
                q9::girar(r.data(), C, Dg.data());
                const float p = q9::paso_min_error(r.data(), C);
                for (int i = 0; i < C; ++i) r[i] = p * static_cast<float>(q9::nivel(r[i], p));
                q9::fwht(r.data(), C);  // giro inverso: D ⊙ H·r/√n
                uint16_t* d = reinterpret_cast<uint16_t*>(o.v.data()) + base;
                for (int i = 0; i < C; ++i) {
                    const float v = r[i] * s * Dg[i];
                    uint32_t u;
                    std::memcpy(&u, &v, 4);
                    u += 0x7FFFu + ((u >> 16) & 1u);
                    d[i] = static_cast<uint16_t>(u >> 16);
                    const double dv = static_cast<double>(nxlm2::bf16_a_float(d[i])) - w[i];
                    e2 += dv * dv, w2 += static_cast<double>(w[i]) * w[i];
                }
            }
            std::lock_guard<std::mutex> g(mx);
            sim9_e2 += e2, sim9_w2 += w2;
        });
        ++sim9_matrices;
        return o;
    }
    // docs/55 §4: 4 bits con x float (camino de reserva: x no finita, o llamadas sin el búfer del modelo)
    static void matmul_q4_float(const float* X, int T, int K, const uint8_t* C, const float* esc, int N, float* Y, const q4::Planos& P = {}) {
        para_si_grande((N + 15) / 16, static_cast<size_t>(N) * K * T, [&](int b0, int b1) {
            std::vector<float> wf;
            for (int b = b0; b < b1; ++b) {
                const int n0 = b * 16, n1 = std::min(N, n0 + 16);
                wf.resize(static_cast<size_t>(n1 - n0) * K);
                if (P.n)  // docs/110 §17–18: 5 o 6 bits, por tramos; fila a fila con los bits de cada una (mismos valores)
                    for (int r = n0; r < n1; ++r) {
                        const int B = K / 64, x = P.extra_fila(r);
                        float* wr = wf.data() + static_cast<size_t>(r - n0) * K;
                        if (x) q4::filas_a_float_b(C + static_cast<size_t>(r) * K / 2, P.plano_fila(r, B), x, esc + static_cast<size_t>(r) * B, 1, K, wr);
                        else q4::filas_a_float(C + static_cast<size_t>(r) * K / 2, esc + static_cast<size_t>(r) * B, 1, K, wr);
                    }
                else
                    q4::filas_a_float(C + static_cast<size_t>(n0) * K / 2, esc + static_cast<size_t>(n0) * (K / 64), n1 - n0, K, wf.data());
                matmul_bloque(X, T, K, wf.data(), n0, n1, N, Y);
            }
        });
    }
    // x en int16 por bloques (como --denso16): con T ≤ 4, el núcleo entero de q4.hpp; con más, el núcleo float sobre x
    // YA redondeada (lo que verá la generación, salvo el redondeo float)
    std::vector<int16_t> xq4_;
    std::vector<float> fx4_, xr4_;
    std::vector<int32_t> sx4_;  // docs/110 §18: Σx por carril y bloque (núcleo de 5/6 bits)
    void mm_q4(const float* X, int T, int K, const Bf& W, int N, float* Y) {
        const int B = K / 64;
        xq4_.resize(static_cast<size_t>(T) * K), fx4_.resize(static_cast<size_t>(T) * B);
        for (int t = 0; t < T; ++t)
            if (!cuantizar_x16(X + static_cast<size_t>(t) * K, K, &xq4_[static_cast<size_t>(t) * K], &fx4_[static_cast<size_t>(t) * B])) {
                matmul_q4_float(X, T, K, W.base(), W.esc(), N, Y, W.planos);
                return;
            }
        // docs/110 §18: con planos, Σx por carril y bloque una vez por llamada (el núcleo de 5/6 bits no resta el
        // desplazamiento a cada peso; mismos bits)
        if (W.planos.n && (T <= 4 || denso_directo)) sx4_.resize(static_cast<size_t>(T) * B * 8), q4::sumas_x16(xq4_.data(), T, K, sx4_.data());
        if (T <= 4) {
            para_si_grande((N + 15) / 16, static_cast<size_t>(N) * K * T, [&](int b0, int b1) {
                for (int n = b0 * 16; n < std::min(N, b1 * 16); ++n)
                    if (const int x = W.planos.extra_fila(n))  // docs/110 §17–18: 5 o 6 bits (los de la fila)
                        q4::fila_x16(T, W.base() + static_cast<size_t>(n) * K / 2, W.planos.plano_fila(n, B), x, W.esc() + static_cast<size_t>(n) * B, B,
                                     xq4_.data(), fx4_.data(), sx4_.data(), K, Y + n, static_cast<size_t>(N));
                    else
                        q4::fila_x16(T, W.base() + static_cast<size_t>(n) * K / 2, W.esc() + static_cast<size_t>(n) * B, B, xq4_.data(), fx4_.data(), K, Y + n, static_cast<size_t>(N));
            });
            return;
        }
        // docs/107 §6: con denso_directo, también con muchos tokens el producto entero de 4 bits (el de T ≤ 4: cada fila
        // hace con cada token la misma cuenta, con cualquier agrupación), de 4 en 4 tokens por fuera y las filas del hilo
        // por dentro. No da los mismos bits que el núcleo float de abajo.
        if (denso_directo) {
            para((N + 15) / 16, [&](int b0, int b1) {
                const int n0 = b0 * 16, n1 = std::min(N, b1 * 16);
                for (int t0 = 0; t0 < T; t0 += 4) {
                    const int n4 = std::min(4, T - t0);
                    const int16_t* xq = xq4_.data() + static_cast<size_t>(t0) * K;
                    const float* fx = fx4_.data() + static_cast<size_t>(t0) * B;
                    for (int n = n0; n < n1; ++n) {
                        const uint8_t* c = W.base() + static_cast<size_t>(n) * K / 2;
                        const float* e = W.esc() + static_cast<size_t>(n) * B;
                        float* yt = Y + static_cast<size_t>(t0) * N + n;
                        if (const int x = W.planos.extra_fila(n)) {  // docs/110 §17–18: 5 o 6 bits (los de la fila)
                            q4::fila_x16(n4, c, W.planos.plano_fila(n, B), x, e, B, xq, fx, sx4_.data() + static_cast<size_t>(t0) * B * 8, K, yt, static_cast<size_t>(N));
                            continue;
                        }
                        switch (n4) {
                            case 1: q4::fila_x16<1>(c, e, B, xq, fx, K, yt, static_cast<size_t>(N)); break;
                            case 2: q4::fila_x16<2>(c, e, B, xq, fx, K, yt, static_cast<size_t>(N)); break;
                            case 3: q4::fila_x16<3>(c, e, B, xq, fx, K, yt, static_cast<size_t>(N)); break;
                            default: q4::fila_x16<4>(c, e, B, xq, fx, K, yt, static_cast<size_t>(N)); break;
                        }
                    }
                }
            });
            return;
        }
        // docs/97: acelerador opcional (la GPU, puesto por el programa con --gpu si). Si dice false, sigue la CPU.
        if (acelerador_q4 && !W.planos.n && T >= acelerador_min_t && acelerador_q4(W.base(), W.esc(), N, K, xq4_.data(), fx4_.data(), T, Y)) return;
        const double a_cpu = ahora();
        xr4_.resize(static_cast<size_t>(T) * K);
        para(T, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                for (int b = 0; b < B; ++b) {
                    const float f = fx4_[static_cast<size_t>(t) * B + b];
                    for (int i = 0; i < 64; ++i) xr4_[static_cast<size_t>(t) * K + 64 * b + i] = static_cast<float>(xq4_[static_cast<size_t>(t) * K + 64 * b + i]) * f;
                }
        });
        matmul_q4_float(xr4_.data(), T, K, W.base(), W.esc(), N, Y, W.planos);
        if (acelerador_q4 && acelerador_cpu && T >= acelerador_min_t) acelerador_cpu(W.base(), T, ahora() - a_cpu);  // docs/97: para comparar
    }
    static void producto(const float* X, int T, int K, const Bf& W, int N, float* Y) {
        if (W.q4) matmul_q4_float(X, T, K, W.base(), W.esc(), N, Y, W.planos);
        else if (W.q9) matmul_q9(X, T, K, W.base(), W.signos, N, Y);
        else if (W.i8) matmul(X, T, K, W.q(), W.esc(), N, Y);
        else matmul(X, T, K, W.data(), N, Y);
    }
    static std::string clase_tensor(const std::string& n) {  // sin el prefijo ni el número de capa
        std::string s = n.rfind("model.language_model.", 0) == 0 ? n.substr(21) : n, o;
        for (size_t i = 0; i < s.size();) {
            if (std::isdigit(static_cast<unsigned char>(s[i])) && (i == 0 || s[i - 1] == '.')) {
                size_t j = i;
                while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
                if (j == s.size() || s[j] == '.') { o += '#', i = j; continue; }
            }
            o += s[i++];
        }
        return o;
    }
    // docs/52: con denso_i16, las matrices densas int8 de las capas se multiplican con x en int16 por bloques. Con
    // T ≤ 4 (la generación), con el núcleo entero; con más tokens, con el núcleo float sobre x YA redondeada (el mismo
    // número salvo el redondeo de float: la perplejidad mide lo que verá la generación). Si x no es finita, float.
    std::vector<int16_t> xq16_;
    std::vector<float> fx16_, xr16_;
    bool mm_x16(const float* X, int T, int K, const Bf& W, int N, float* Y) {
        if (!W.i8 || K % 64 != 0) return false;
        const int B = K / 64;
        xq16_.resize(static_cast<size_t>(T) * K), fx16_.resize(static_cast<size_t>(T) * B);
        for (int t = 0; t < T; ++t)
            if (!cuantizar_x16(X + static_cast<size_t>(t) * K, K, &xq16_[static_cast<size_t>(t) * K], &fx16_[static_cast<size_t>(t) * B])) return false;
        if (T <= 4) {
            matmul_x16(xq16_.data(), fx16_.data(), T, K, W.q(), W.esc(), N, Y);
            return true;
        }
        xr16_.resize(static_cast<size_t>(T) * K);
        para(T, [&](int t0, int t1) {
            for (int t = t0; t < t1; ++t)
                for (int b = 0; b < B; ++b) {
                    const __m256 f = _mm256_set1_ps(fx16_[static_cast<size_t>(t) * B + b]);
                    const int16_t* q = &xq16_[static_cast<size_t>(t) * K + 64 * b];
                    float* r = &xr16_[static_cast<size_t>(t) * K + 64 * b];
                    for (int i = 0; i < 64; i += 8)
                        _mm256_storeu_ps(r + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + i)))), f));
                }
        });
        matmul(xr16_.data(), T, K, W.q(), W.esc(), N, Y);
        return true;
    }
    void mm(const std::vector<float>& X, int T, int K, const Bf& W, int N, std::vector<float>& Y) {
        Y.resize(static_cast<size_t>(T) * N);
        const double a = ahora();
        if (W.q4) mm_q4(X.data(), T, K, W, N, Y.data());
        else if (!(denso_i16 && mm_x16(X.data(), T, K, W, N, Y.data()))) producto(X.data(), T, K, W, N, Y.data());
        const double dt = ahora() - a;
        med.s_calc += dt;
        if (perfil && W.t) {
            PerfilMm& p = perfil_mm[clase_tensor(W.t->nombre)];
            p.s += dt, p.pesos += static_cast<double>(N) * K, ++p.llamadas;
            if (perfil_lectura && W.i8) {  // los mismos bytes (pesos y escalas), con el mismo reparto, sólo leídos
                const double b = ahora();
                const int8_t* Q = W.q();
                const float* E = W.esc();
                const int Bk = K / 64;
                std::atomic<uint64_t> suma{0};
                para_si_grande((N + 15) / 16, static_cast<size_t>(N) * K * T, [&](int b0, int b1) {
                    const int n0 = b0 * 16, n1 = std::min(N, b1 * 16);
                    __m256i s = _mm256_setzero_si256();
                    const __m256i z = _mm256_setzero_si256();
                    for (int n = n0; n < n1; ++n) {
                        const int8_t* q = Q + static_cast<size_t>(n) * K;
                        for (int k = 0; k < K; k += 32) s = _mm256_add_epi64(s, _mm256_sad_epu8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + k)), z));
                        const float* e = E + static_cast<size_t>(n) * Bk;
                        for (int k = 0; k + 8 <= Bk; k += 8) s = _mm256_add_epi64(s, _mm256_castps_si256(_mm256_loadu_ps(e + k)));
                    }
                    suma.fetch_add(static_cast<uint64_t>(_mm256_extract_epi64(s, 0)));
                });
                perfil_sumidero += suma.load();
                p.s_lectura += ahora() - b;
            }
        }
    }
    // docs/52 §6: varias matrices con la MISMA entrada X en UN reparto entre hilos (en vez de uno por matriz). Cada fila
    // hace exactamente lo mismo que en matmul (fila_i8 con T ≤ 4): mismos bits. Sólo int8 con T ≤ 4 y sin denso_i16;
    // si no, una a una como siempre.
    struct Trabajo { const Bf* W; int N; std::vector<float>* Y; };
    void mm_varios(const std::vector<float>& X, int T, int K, std::initializer_list<Trabajo> ts) {
        bool juntos = !denso_i16 && T <= 4 && K % 64 == 0;
        for (const auto& t : ts) juntos = juntos && t.W->i8;
        if (!juntos) {
            for (const auto& t : ts) mm(X, T, K, *t.W, t.N, *t.Y);
            return;
        }
        std::vector<Trabajo> v(ts);
        std::vector<int> b0(v.size() + 1, 0);
        for (size_t m = 0; m < v.size(); ++m) v[m].Y->resize(static_cast<size_t>(T) * v[m].N), b0[m + 1] = b0[m] + (v[m].N + 15) / 16;
        const int B = K / 64;
        const double a = ahora();
        para(b0.back(), [&](int g0, int g1) {
            size_t m = 0;
            for (int g = g0; g < g1; ++g) {
                while (g >= b0[m + 1]) ++m;
                const Trabajo& t = v[m];
                const int n0 = (g - b0[m]) * 16, n1 = std::min(t.N, n0 + 16);
                const int8_t* Q = t.W->q();
                const float* esc = t.W->esc();
                for (int n = n0; n < n1; ++n)
                    fila_i8(T, Q + static_cast<size_t>(n) * K, esc + static_cast<size_t>(n) * B, B, X.data(), K, t.Y->data() + n, static_cast<size_t>(t.N));
            }
        });
        const double dt = ahora() - a;
        med.s_calc += dt;
        if (perfil) {
            double total = 0;
            for (const auto& t : v) total += static_cast<double>(t.N);
            for (const auto& t : v)
                if (t.W->t) {
                    PerfilMm& p = perfil_mm[clase_tensor(t.W->t->nombre)];
                    p.s += dt * t.N / total, p.pesos += static_cast<double>(t.N) * K, ++p.llamadas;
                }
        }
    }
    std::vector<float> cargar(const std::string& n) {
        const auto& t = nombre(n);
        if (pequenos_en_ram) {
            const auto it = pequenos_.find(&t);
            if (it != pequenos_.end()) {
                ++med.pequenos;
                return it->second;
            }
        }
        std::vector<float> v(t.elementos);
        const double a = ahora();
        if (!de(t).filas(t, 0, t.filas(), v.data())) v.clear();
        med.s_leer += ahora() - a;
        if (pequenos_en_ram && !v.empty()) pequenos_[&t] = v;
        return v;
    }
    bool leer_filas(const nxlm2::Tensor& t, const std::vector<uint64_t>& idx, float* sal) {
        const double a = ahora();
        const bool ok = de(t).filas(t, idx, sal);
        med.s_leer += ahora() - a;
        return ok;
    }
    void mm(const std::vector<float>& X, int T, int K, const std::vector<float>& W, int N, std::vector<float>& Y) {
        Y.resize(static_cast<size_t>(T) * N);
        const double a = ahora();
        matmul(X.data(), T, K, W.data(), N, Y.data());
        med.s_calc += ahora() - a;
    }

    // conexión «hiper»: H (T × 8192) → x (T × 2048) y, si inj, los 4 pesos de inyección
    // coef (docs/32 §3): de la ÚLTIMA fila, σ(u)·r_s·(1+w)/HC — con r_s y σ(u) congelados, x = Σ_s coef_s ⊙ H_s
    bool hiper(const std::string& pre, const std::vector<float>& H, int T, std::vector<float>& x, std::vector<float>* inj,
               std::vector<float>* coef = nullptr) {
        const auto wn = cargar(pre + "hc_norm.weight");
        const auto wd = cargar_bf(pre + "input_mix_weight_down.weight"), wu = cargar_bf(pre + "input_mix_weight_up.weight");
        if (wn.empty() || wd.empty() || wu.empty()) return false;
        std::vector<float> n, d, u, g_inj;
        if (en_hilos(T)) {  // docs/107 §8: copia y norma por filas
            n.resize(H.size());
            para(T, [&](int a, int b) {
                std::copy(H.begin() + static_cast<size_t>(a) * DH, H.begin() + static_cast<size_t>(b) * DH, n.begin() + static_cast<size_t>(a) * DH);
                rmsnorm_1w(n.data() + static_cast<size_t>(a) * DH, b - a, DH, D, wn.data());
            });
        } else {
            n = H;
            rmsnorm_1w(n.data(), T, DH, D, wn.data());
        }
        if (inj) {  // la inyección comparte la entrada n con down: un solo reparto (docs/52 §6)
            const auto wi = cargar_bf(pre + "block_inject_weight.weight");
            if (wi.empty()) return false;
            mm_varios(n, T, DH, {{&wd, BAJO, &d}, {&wi, HC, &g_inj}});
        } else
            mm(n, T, DH, wd, BAJO, d);
        por_filas(T, [&](int t) {
            for (float* v = d.data() + static_cast<size_t>(t) * BAJO, *f = v + BAJO; v < f; ++v) *v = silu(*v / HC);
        });
        mm(d, T, BAJO, wu, DH, u);
        if (coef) {
            coef->resize(DH);
            const size_t b = static_cast<size_t>(T - 1) * DH;
            for (int s = 0; s < HC; ++s) {
                double q = 0;  // como rmsnorm_1w
                for (int i = 0; i < D; ++i) q += static_cast<double>(H[b + s * D + i]) * H[b + s * D + i];
                const float r = 1.f / std::sqrt(static_cast<float>(q / D) + EPS);
                for (int i = 0; i < D; ++i) (*coef)[s * D + i] = sigm(u[b + s * D + i]) * r * (1.f + wn[s * D + i]) / HC;
            }
        }
        x.assign(static_cast<size_t>(T) * D, 0.f);
        por_filas(T, [&](int t) {
            for (int s = 0; s < HC; ++s)
                for (int i = 0; i < D; ++i) {
                    const size_t k = static_cast<size_t>(t) * DH + s * D + i;
                    x[static_cast<size_t>(t) * D + i] += sigm(u[k]) * n[k] / HC;
                }
        });
        if (inj) {
            inj->resize(static_cast<size_t>(T) * HC);
            for (size_t k = 0; k < g_inj.size(); ++k) (*inj)[k] = 2.f * sigm(g_inj[k] / HC);
        }
        return true;
    }
    void inyectar(std::vector<float>& H, const std::vector<float>& y, const std::vector<float>& inj, int T) {
        por_filas(T, [&](int t) {  // docs/107 §8
            for (int s = 0; s < HC; ++s) {
                const float a = inj[static_cast<size_t>(t) * HC + s];
                float* h = &H[static_cast<size_t>(t) * DH + s * D];
                const float* v = &y[static_cast<size_t>(t) * D];
                for (int i = 0; i < D; ++i) h[i] += a * v[i];
            }
        });
    }

    // Gated DeltaNet
    bool lineal(Estado& E, int l, const std::string& pre, const std::vector<float>& x, int T, std::vector<float>& y) {
        std::vector<float> qkv, z, a, b;
        if (al_lineal) al_lineal(l, 0, x, T, D);
        {  // las cuatro proyecciones comparten x: un solo reparto (docs/52 §6)
            const auto wq = cargar_bf(pre + "in_proj_qkv.weight");
            if (wq.empty()) return false;
            const auto wz = cargar_bf(pre + "in_proj_z.weight");
            if (wz.empty()) return false;
            const auto wa = cargar_bf(pre + "in_proj_a.weight"), wb = cargar_bf(pre + "in_proj_b.weight");
            if (wa.empty() || wb.empty()) return false;
            mm_varios(x, T, D, {{&wq, LQKV, &qkv}, {&wz, LV * LVD, &z}, {&wa, LV, &a}, {&wb, LV, &b}});
        }
        const auto cw = cargar(pre + "conv1d.weight"), alog = cargar(pre + "A_log"), dtb = cargar(pre + "dt_bias"), nw = cargar(pre + "norm.weight");
        if (cw.empty() || alog.empty() || dtb.empty() || nw.empty()) return false;
        const double c0 = ahora();
        // convolución causal de 4 (con las 3 filas anteriores del estado) + silu
        std::vector<float> ext(static_cast<size_t>(T + 3) * LQKV);
        std::copy(E.conv[l].begin(), E.conv[l].end(), ext.begin());
        std::copy(qkv.begin(), qkv.end(), ext.begin() + 3 * LQKV);
        std::copy(ext.end() - 3 * LQKV, ext.end(), E.conv[l].begin());
        if (corte_T > 0) std::copy_n(ext.begin() + static_cast<size_t>(corte_T) * LQKV, 3 * LQKV, corte_.conv[l].begin());  // docs/122
        CintaCapa* cc = cinta ? &cinta_capas_[l] : nullptr;
        if (cc) {
            cc->c.resize(LQKV), cc->S0.resize(static_cast<size_t>(LV) * LKD * LVD);
            cc->z.assign(z.begin() + static_cast<size_t>(T - 1) * LV * LVD, z.begin() + static_cast<size_t>(T) * LV * LVD);
            cc->a.assign(a.begin() + static_cast<size_t>(T - 1) * LV, a.begin() + static_cast<size_t>(T) * LV);
            cc->b.assign(b.begin() + static_cast<size_t>(T - 1) * LV, b.begin() + static_cast<size_t>(T) * LV);
        }
        const int Wv = ventana(T);  // docs/37
        if (Wv) S_ini_[l].assign(static_cast<size_t>(LV) * LKD * LVD, 0.f);
        for (int t = T - Wv; t < T && Wv; ++t) {
            CintaCapa* cf = cw_(l, t, T);
            cf->c.resize(LQKV);
            cf->z.assign(z.begin() + static_cast<size_t>(t) * LV * LVD, z.begin() + static_cast<size_t>(t + 1) * LV * LVD);
            cf->a.assign(a.begin() + static_cast<size_t>(t) * LV, a.begin() + static_cast<size_t>(t + 1) * LV);
            cf->b.assign(b.begin() + static_cast<size_t>(t) * LV, b.begin() + static_cast<size_t>(t + 1) * LV);
        }
        por_filas(T, [&](int t) {  // docs/107 §8 (con cinta, en un hilo)
            CintaCapa* cf = Wv && t >= T - Wv ? cw_(l, t, T) : nullptr;
            for (int c = 0; c < LQKV; ++c) {
                float s = 0;
                for (int j = 0; j < 4; ++j) s += cw[c * 4 + j] * ext[static_cast<size_t>(t + j) * LQKV + c];
                if (cc && t == T - 1) cc->c[c] = s;
                if (cf) cf->c[c] = s;
                qkv[static_cast<size_t>(t) * LQKV + c] = silu(s);
            }
        });
        // memoria con compuerta, por cabeza de valor (la cabeza de q/k es h/2): la regla delta o la que diga `memoria`
        std::vector<float> o(static_cast<size_t>(T) * LV * LVD);
        const int modo = memoria[l];
        const bool con_sombra = sombra && modo == 0;
        if (con_sombra || modo == 7)  // modo 7: las sombras guardan los filtros η = ½ y η = 2 del banco (docs/44 §6.3)
            for (int m = 0; m < 2; ++m)
                if (E.S_sombra[m][l].empty())
                    E.S_sombra[m][l].assign(static_cast<size_t>(LV) * LKD * LVD, 0.f), E.PI_sombra[m][l].assign(static_cast<size_t>(LV) * LKD, 1.f);
        std::vector<Sombra> por_cabeza(LV);
        const double r0 = ahora();
        struct FinR { Medidas& m; double a; ~FinR() { m.s_rec += ahora() - a; } };
        {
        FinR fin_r{med, r0};
        para(LV, [&](int h0, int h1) {
            std::vector<float> q(LKD), k(LKD), km(LVD), gg(LKD), os(LVD);
            for (int h = h0; h < h1; ++h) {
                float* S = &E.S[l][static_cast<size_t>(h) * LKD * LVD];  // S[i][j], i clave, j valor
                float* pi = &E.PI[l][static_cast<size_t>(h) * LKD];
                const int hk = h / 2;
                Sombra& sb = por_cabeza[h];
                for (int t = 0; t < T; ++t) {
                    const float* r = &qkv[static_cast<size_t>(t) * LQKV];
                    double sq = 0, sk = 0;
                    for (int i = 0; i < LKD; ++i) {
                        q[i] = r[hk * LKD + i], k[i] = r[LK * LKD + hk * LKD + i];
                        sq += static_cast<double>(q[i]) * q[i], sk += static_cast<double>(k[i]) * k[i];
                    }
                    const float iq = 1.f / std::sqrt(static_cast<float>(sq) + 1e-6f) / std::sqrt(static_cast<float>(LKD)),
                                ik = 1.f / std::sqrt(static_cast<float>(sk) + 1e-6f);
                    for (int i = 0; i < LKD; ++i) q[i] *= iq, k[i] *= ik;
                    const float* v = r + 2 * LK * LKD + h * LVD;
                    float beta = sigm(b[static_cast<size_t>(t) * LV + h]);
                    float cb = aj_beta * aj_beta_capa[l];
                    const float ca = aj_alfa * aj_alfa_capa[l];
                    if (!aj_beta_token.empty()) cb *= aj_beta_token[std::min(static_cast<size_t>(t) + aj_beta_base, aj_beta_token.size() - 1)];
                    if (cb != 1.f) beta = std::min(beta * cb, 0.9999f);
                    float g = -ng::mates::exp(alog[h]) * softplus(a[static_cast<size_t>(t) * LV + h] + dtb[h]);
                    if (ca != 1.f) g *= ca;
                    const float dec = ng::mates::exp(g);
                    sb.beta += beta, sb.logdec += g, sb.n += 1;
                    float* oo = &o[(static_cast<size_t>(t) * LV + h) * LVD];
                    if (cc && t == T - 1) std::copy_n(S, static_cast<size_t>(LKD) * LVD, &cc->S0[static_cast<size_t>(h) * LKD * LVD]);
                    if (Wv && t == T - Wv) std::copy_n(S, static_cast<size_t>(LKD) * LVD, &S_ini_[l][static_cast<size_t>(h) * LKD * LVD]);
                    if (modo == 9) sb.e[0] += memoria_externa(l, h, S, pi, q.data(), k.data(), v, beta, dec, oo);
                    else if (modo == 4 || modo == 5 || modo == 6) {
                        double* st = E.KC[l].empty() ? nullptr : &E.KC[l][static_cast<size_t>(h) * KC_PASO];
                        sb.e[1] += paso_memoria(modo, S, pi, q.data(), k.data(), v, beta, dec, km.data(), gg.data(), oo, st);
                        if (st) sb.kap += st[6], sb.nk += 1;
                    } else if (modo == 7 && !E.KC[l].empty()) {
                        double* st = &E.KC[l][static_cast<size_t>(h) * KC_PASO];
                        float* const Sb[BANCO] = {&E.S_sombra[0][l][static_cast<size_t>(h) * LKD * LVD], S, &E.S_sombra[1][l][static_cast<size_t>(h) * LKD * LVD]};
                        float* const pb[BANCO] = {&E.PI_sombra[0][l][static_cast<size_t>(h) * LKD], pi, &E.PI_sombra[1][l][static_cast<size_t>(h) * LKD]};
                        sb.e[1] += paso_banco(Sb, pb, q.data(), k.data(), v, beta, dec, km.data(), gg.data(), oo, os.data(), st);
                        sb.kap += st[8 * (st[27] < 1 ? 0 : st[27] > 1 ? 2 : 1) + 6], sb.nk += 1;
                    } else
                        sb.e[modo == 3 ? 0 : modo] += paso_memoria(modo, S, pi, q.data(), k.data(), v, beta, dec, km.data(), gg.data(), oo);
                    if (t == corte_T - 1)  // docs/122: la memoria de esta cabeza tras los corte_T primeros tokens
                        std::copy_n(S, static_cast<size_t>(LKD) * LVD, &corte_.S[l][static_cast<size_t>(h) * LKD * LVD]), std::copy_n(pi, LKD, &corte_.PI[l][static_cast<size_t>(h) * LKD]);
                    double v2 = 0, o2 = 0;
                    for (int j = 0; j < LVD; ++j) v2 += static_cast<double>(v[j]) * v[j], o2 += static_cast<double>(oo[j]) * oo[j];
                    sb.v2 += v2;
                    if (!con_sombra) continue;
                    const double ro = 1.0 / std::sqrt(o2 / LVD + EPS);
                    for (int m = 0; m < 2; ++m) {
                        float* S2 = &E.S_sombra[m][l][static_cast<size_t>(h) * LKD * LVD];
                        float* p2 = &E.PI_sombra[m][l][static_cast<size_t>(h) * LKD];
                        sb.e[m + 1] += paso_memoria(m + 1, S2, p2, q.data(), k.data(), v, beta, dec, km.data(), gg.data(), os.data());
                        double s2 = 0;
                        for (int j = 0; j < LVD; ++j) s2 += static_cast<double>(os[j]) * os[j];
                        const double rs = 1.0 / std::sqrt(s2 / LVD + EPS);
                        double d = 0;
                        for (int j = 0; j < LVD; ++j) { const double x = os[j] * rs - oo[j] * ro; d += x * x; }
                        sb.dif[m] += d;
                    }
                    sb.o2 += LVD;  // ‖o normalizada‖² = 128 por (token, cabeza)
                }
            }
        });
        }
        if ((modo == 4 || modo == 5 || modo == 6 || modo == 7) && !E.KC[l].empty()) {  // docs/44: por cabeza, para correlacionar κ (y η) con β y con α
            if (kc_cabezas.empty()) kc_cabezas.assign(static_cast<size_t>(CAPAS) * LV, {0, 0, 0, 1, 0});
            for (int h = 0; h < LV; ++h) {
                auto& c = kc_cabezas[static_cast<size_t>(l) * LV + h];
                const double* st = &E.KC[l][static_cast<size_t>(h) * KC_PASO];
                const int mb = modo != 7 ? 0 : st[27] < 1 ? 0 : st[27] > 1 ? 2 : 1;  // modo 7: el filtro que se lee al final
                c[0] += por_cabeza[h].beta, c[1] += por_cabeza[h].logdec, c[2] += por_cabeza[h].n, c[3] = st[8 * mb + 6];
                c[4] = modo == 6 ? st[7] : modo == 7 ? st[27] : 0;  // η final (0: no se estimó)
            }
        }
        for (const auto& sb : por_cabeza) {
            Sombra& s = sombras[l];
            for (int m = 0; m < 3; ++m) s.e[m] += sb.e[m];
            s.v2 += sb.v2, s.o2 += sb.o2, s.dif[0] += sb.dif[0], s.dif[1] += sb.dif[1];
            s.beta += sb.beta, s.logdec += sb.logdec, s.n += sb.n, s.kap += sb.kap, s.nk += sb.nk;
        }
        if (cc) cc->o.assign(o.begin() + static_cast<size_t>(T - 1) * LV * LVD, o.begin() + static_cast<size_t>(T) * LV * LVD);
        for (int t = T - Wv; t < T && Wv; ++t) cw_(l, t, T)->o.assign(o.begin() + static_cast<size_t>(t) * LV * LVD, o.begin() + static_cast<size_t>(t + 1) * LV * LVD);
        // norma con puerta (por cabeza de 128): w·norm(o)·sigmoid(z)
        por_filas(T, [&](int t) {  // docs/107 §8
            for (size_t f = static_cast<size_t>(t) * LV; f < static_cast<size_t>(t + 1) * LV; ++f) {
                float* v = &o[f * LVD];
                const float* zz = &z[f * LVD];
                double s = 0;
                for (int j = 0; j < LVD; ++j) s += static_cast<double>(v[j]) * v[j];
                const float r = 1.f / std::sqrt(static_cast<float>(s / LVD) + EPS);
                for (int j = 0; j < LVD; ++j) v[j] = nw[j] * (v[j] * r) * sigm(zz[j]);
            }
        });
        med.s_calc += ahora() - c0;
        if (al_lineal) al_lineal(l, 1, o, T, LV * LVD);
        const auto w = cargar_bf(pre + "out_proj.weight");
        if (w.empty()) return false;
        mm(o, T, LV * LVD, w, D, y);
        return true;
    }

    // atención completa con puerta de salida (densa causal: ver la cabecera)
    bool atencion(Estado& E, int l, const std::string& pre, const std::vector<float>& x, int T, int p0, std::vector<float>& y) {
        std::vector<float> qg, k, v;
        {  // q, k y v comparten x: un solo reparto (docs/52 §6)
            const auto wq = cargar_bf(pre + "q_proj.weight");
            if (wq.empty()) return false;
            const auto wk = cargar_bf(pre + "k_proj.weight");
            if (wk.empty()) return false;
            const auto wv = cargar_bf(pre + "v_proj.weight");
            if (wv.empty()) return false;
            mm_varios(x, T, D, {{&wq, NQ * HD * 2, &qg}, {&wk, NKV * HD, &k}, {&wv, NKV * HD, &v}});
        }
        const auto qn = cargar(pre + "q_norm.weight"), kn = cargar(pre + "k_norm.weight");
        if (qn.empty() || kn.empty()) return false;
        const double c0 = ahora();
        std::vector<float> q(static_cast<size_t>(T) * NQ * HD), gate(static_cast<size_t>(T) * NQ * HD);
        por_filas(T, [&](int t) {  // docs/107 §8
            for (int h = 0; h < NQ; ++h) {
                const float* src = &qg[(static_cast<size_t>(t) * NQ + h) * 2 * HD];
                std::copy_n(src, HD, &q[(static_cast<size_t>(t) * NQ + h) * HD]);
                std::copy_n(src + HD, HD, &gate[(static_cast<size_t>(t) * NQ + h) * HD]);
            }
        });
        CintaCapa* cc = cinta ? &cinta_capas_[l] : nullptr;
        if (cc) {
            cc->qr.assign(q.begin() + static_cast<size_t>(T - 1) * NQ * HD, q.end());
            cc->kr.assign(k.begin() + static_cast<size_t>(T - 1) * NKV * HD, k.end());
            cc->gate.assign(gate.begin() + static_cast<size_t>(T - 1) * NQ * HD, gate.end());
        }
        const int Wa = ventana(T);  // docs/37
        for (int t = T - Wa; t < T && Wa; ++t) {
            CintaCapa* cf = cw_(l, t, T);
            cf->qr.assign(q.begin() + static_cast<size_t>(t) * NQ * HD, q.begin() + static_cast<size_t>(t + 1) * NQ * HD);
            cf->kr.assign(k.begin() + static_cast<size_t>(t) * NKV * HD, k.begin() + static_cast<size_t>(t + 1) * NKV * HD);
            cf->gate.assign(gate.begin() + static_cast<size_t>(t) * NQ * HD, gate.begin() + static_cast<size_t>(t + 1) * NQ * HD);
        }
        por_filas(T, [&](int t) {  // docs/107 §8: por token, las mismas filas de HD
            rmsnorm_1w(q.data() + static_cast<size_t>(t) * NQ * HD, NQ, HD, HD, qn.data());
            rmsnorm_1w(k.data() + static_cast<size_t>(t) * NKV * HD, NKV, HD, HD, kn.data());
        });
        // RoPE en las primeras 64 dimensiones de cada cabeza
        float invf[ROT / 2];
        for (int i = 0; i < ROT / 2; ++i) invf[i] = static_cast<float>(1.0 / ng::mates::pow(TETA, 2.0 * i / ROT));
        auto rope = [&](float* r, int pos) {
            if (rope_toroide) { ng::toroide::girar(r, pos); return; }  // docs/99
            for (int i = 0; i < ROT / 2; ++i) {
                float c, s; if (rope_exacto) giro_exacto(pos, i, c, s); else { const float f = static_cast<float>(pos) * invf[i]; c = ng::mates::cos(f), s = ng::mates::sin(f); }  // docs/91
                const float a = r[i], b = r[i + ROT / 2];
                r[i] = a * c - b * s, r[i + ROT / 2] = b * c + a * s;
            }
        };
        if (!pos3_ && desfase_ == 0)
            por_filas(T, [&](int t) {  // docs/107 §8
                for (int h = 0; h < NQ; ++h) rope(&q[(static_cast<size_t>(t) * NQ + h) * HD], p0 + t);
                for (int h = 0; h < NKV; ++h) rope(&k[(static_cast<size_t>(t) * NKV + h) * HD], p0 + t);
            });
        else {
            // docs/69: M-RoPE intercalado (Qwen3-VL / Qwen3.5): la frecuencia i usa la fila si i % 3 == 1 (i < 33), la columna
            // si i % 3 == 2 (i < 30) y el tiempo en las demás; con texto las tres son la misma posición
            auto rope3 = [&](float* r, int pt, int ph, int pw) {
                if (rope_toroide) {  // docs/99: posición por plano, el núcleo junta las dos de cada cuaternión
                    int64_t pp[ROT / 2];
                    for (int i = 0; i < ROT / 2; ++i) pp[i] = (i % 3 == 1 && i < 33) ? ph : (i % 3 == 2 && i < 30) ? pw : pt;
                    ng::toroide::girar(r, pt, pp);
                    return;
                }
                for (int i = 0; i < ROT / 2; ++i) {
                    const int pos = (i % 3 == 1 && i < 33) ? ph : (i % 3 == 2 && i < 30) ? pw : pt;
                    float c, s; if (rope_exacto) giro_exacto(pos, i, c, s); else { const float f = static_cast<float>(pos) * invf[i]; c = ng::mates::cos(f), s = ng::mates::sin(f); }  // docs/91
                    const float a = r[i], b = r[i + ROT / 2];
                    r[i] = a * c - b * s, r[i + ROT / 2] = b * c + a * s;
                }
            };
            for (int t = 0; t < T; ++t) {
                const int base = p0 + t + desfase_;
                const int pt = pos3_ ? pos3_[3 * t] : base, ph = pos3_ ? pos3_[3 * t + 1] : base, pw = pos3_ ? pos3_[3 * t + 2] : base;
                for (int h = 0; h < NQ; ++h) rope3(&q[(static_cast<size_t>(t) * NQ + h) * HD], pt, ph, pw);
                for (int h = 0; h < NKV; ++h) rope3(&k[(static_cast<size_t>(t) * NKV + h) * HD], pt, ph, pw);
            }
        }
        const int G = kv8_grupo, NG = HD / G;  // docs/100: con --kv8, int8 + una escala por grupo de G (NG por cabeza)
        if (kv8) {
            const size_t grupos = static_cast<size_t>(T) * NKV * NG;
            kv8_guardar(k.data(), grupos, G, E.K8[l], E.Ke[l]), kv8_guardar(v.data(), grupos, G, E.V8[l], E.Ve[l]);
        } else {
            E.K[l].insert(E.K[l].end(), k.begin(), k.end());
            E.V[l].insert(E.V[l].end(), v.begin(), v.end());
        }
        const int P = p0 + T;
        std::vector<float> o(static_cast<size_t>(T) * NQ * HD, 0.f);
        if (cc) {
            cc->qp.assign(q.begin() + static_cast<size_t>(T - 1) * NQ * HD, q.end());
            cc->P = P, cc->pos = P - 1;
            cc->p.assign(static_cast<size_t>(NQ) * P, 0.f);
        }
        for (int t = T - Wa; t < T && Wa; ++t) {
            CintaCapa* cf = cw_(l, t, T);
            cf->qp.assign(q.begin() + static_cast<size_t>(t) * NQ * HD, q.begin() + static_cast<size_t>(t + 1) * NQ * HD);
            cf->P = p0 + t + 1, cf->pos = p0 + t;
            cf->p.assign(static_cast<size_t>(NQ) * cf->P, 0.f);
        }
        para(T * NQ, [&](int a0, int a1) {
            std::vector<float> sc(P);
            for (int a = a0; a < a1; ++a) {
                const int t = a / NQ, h = a % NQ, kv = h / (NQ / NKV);
                const float* qq = &q[(static_cast<size_t>(t) * NQ + h) * HD];
                const int hasta = p0 + t + 1;
                float mx = -1e30f;
                if (atencion_simd)  // docs/101
                    for (int j = 0; j < hasta; ++j) {
                        const size_t fila = static_cast<size_t>(j) * NKV + kv;
                        const float s = kv8 ? punto_hd_q8(qq, &E.K8[l][fila * HD], &E.Ke[l][fila * NG], G) : punto_hd(qq, &E.K[l][fila * HD]);
                        sc[j] = s / 16.f, mx = std::max(mx, sc[j]);
                    }
                else if (kv8)  // docs/100: escala·q se forma en float antes de multiplicar (los mismos floats y el mismo orden de suma)
                    for (int j = 0; j < hasta; ++j) {
                        const size_t fila = static_cast<size_t>(j) * NKV + kv;
                        const int8_t* q8 = &E.K8[l][fila * HD];
                        const float* es = &E.Ke[l][fila * NG];
                        float s = 0;
                        for (int g = 0; g < NG; ++g) {
                            const float e = es[g];
                            for (int i = g * G; i < (g + 1) * G; ++i) s += qq[i] * (e * static_cast<float>(q8[i]));
                        }
                        sc[j] = s / 16.f, mx = std::max(mx, sc[j]);
                    }
                else
                    for (int j = 0; j < hasta; ++j) {
                        const float* kk = &E.K[l][(static_cast<size_t>(j) * NKV + kv) * HD];
                        float s = 0;
                        for (int i = 0; i < HD; ++i) s += qq[i] * kk[i];
                        sc[j] = s / 16.f, mx = std::max(mx, sc[j]);
                    }
                double se = 0;
                for (int j = 0; j < hasta; ++j) sc[j] = ng::mates::exp(sc[j] - mx), se += sc[j];
                float* oo = &o[(static_cast<size_t>(t) * NQ + h) * HD];
                CintaCapa* cf = Wa && t >= T - Wa ? cw_(l, t, T) : nullptr;
                for (int j = 0; j < hasta; ++j) {
                    const float p = static_cast<float>(sc[j] / se);
                    if (cc && t == T - 1) cc->p[static_cast<size_t>(h) * P + j] = p;
                    if (cf) cf->p[static_cast<size_t>(h) * cf->P + j] = p;
                    if (atencion_simd) {  // docs/101
                        const size_t fila = static_cast<size_t>(j) * NKV + kv;
                        if (kv8) sumar_hd_q8(oo, p, &E.V8[l][fila * HD], &E.Ve[l][fila * NG], G);
                        else sumar_hd(oo, p, &E.V[l][fila * HD]);
                    } else if (kv8) {  // docs/100
                        const size_t fila = static_cast<size_t>(j) * NKV + kv;
                        const int8_t* q8 = &E.V8[l][fila * HD];
                        const float* es = &E.Ve[l][fila * NG];
                        for (int g = 0; g < NG; ++g) {
                            const float e = es[g];
                            for (int i = g * G; i < (g + 1) * G; ++i) oo[i] += p * (e * static_cast<float>(q8[i]));
                        }
                    } else {
                        const float* vv = &E.V[l][(static_cast<size_t>(j) * NKV + kv) * HD];
                        for (int i = 0; i < HD; ++i) oo[i] += p * vv[i];
                    }
                }
            }
        });
        if (cc) cc->opre.assign(o.begin() + static_cast<size_t>(T - 1) * NQ * HD, o.end());
        for (int t = T - Wa; t < T && Wa; ++t)
            cw_(l, t, T)->opre.assign(o.begin() + static_cast<size_t>(t) * NQ * HD, o.begin() + static_cast<size_t>(t + 1) * NQ * HD);
        por_filas(T, [&](int t) {  // docs/107 §8
            for (size_t i = static_cast<size_t>(t) * NQ * HD; i < static_cast<size_t>(t + 1) * NQ * HD; ++i) o[i] *= sigm(gate[i]);
        });
        med.s_calc += ahora() - c0;
        const auto w = cargar_bf(pre + "o_proj.weight");
        if (w.empty()) return false;
        mm(o, T, NQ * HD, w, D, y);
        return true;
    }

    // MoE: 8 de 256 (softmax sobre los 256, top-8, renormalizado) + compartido con puerta sigmoide
    // ---- predicción de los expertos de capas siguientes (docs/28 §2) ----
    // copia de cada enrutador (int8: 0,5 MB por capa) tomada la primera vez que se carga
    struct Copia { std::vector<uint8_t> v; size_t n = 0, off_esc = 0; bool i8 = false, q9 = false; const float* signos = nullptr; };
    std::vector<Copia> puertas_;
    void guardar_puerta(int l, const Bf& w) {
        if (puertas_.empty()) puertas_.resize(CAPAS);
        Copia& c = puertas_[static_cast<size_t>(l)];
        if (!c.v.empty() || w.empty()) return;
        c.v.assign(w.base(), w.base() + w.n), c.n = w.n, c.off_esc = w.off_esc, c.i8 = w.i8, c.q9 = w.q9, c.signos = w.signos;
    }
    void predecir(int l, const std::vector<float>& x, int T) {
        if (puertas_.empty()) return;
        const double c0 = ahora();
        constexpr int PUESTOS = 32;
        for (int d = 1; d <= 2; ++d) {
            const int m = l + d;
            if (m >= CAPAS || puertas_[static_cast<size_t>(m)].v.empty()) continue;
            const Copia& c = puertas_[static_cast<size_t>(m)];
            Bf w;
            w.ext = c.v.data(), w.n = c.n, w.off_esc = c.off_esc, w.i8 = c.i8, w.q9 = c.q9, w.signos = c.signos;
            std::vector<float> lg(static_cast<size_t>(T) * EXPERTOS);
            producto(x.data(), T, D, w, EXPERTOS, lg.data());
            std::vector<int> puesto(EXPERTOS, PUESTOS), ord(EXPERTOS);
            for (int t = 0; t < T; ++t) {
                const float* r = &lg[static_cast<size_t>(t) * EXPERTOS];
                for (int i = 0; i < EXPERTOS; ++i) ord[i] = i;
                std::partial_sort(ord.begin(), ord.begin() + PUESTOS, ord.end(), [r](int a, int b) { return r[a] > r[b] || (r[a] == r[b] && a < b); });
                for (int j = 0; j < PUESTOS; ++j) puesto[ord[j]] = std::min(puesto[ord[j]], j);
            }
            std::vector<int> lista;
            for (int e = 0; e < EXPERTOS; ++e)
                if (puesto[e] < PUESTOS) lista.push_back(e);
            std::stable_sort(lista.begin(), lista.end(), [&](int a, int b) { return puesto[a] < puesto[b]; });
            predecir_expertos(m, d, lista);
        }
        med.s_calc += ahora() - c0;
    }

    bool moe(int l, const std::string& pre, const std::vector<float>& x, int T, std::vector<float>& y) {
        std::vector<float> lg;
        {
            const auto w = cargar_bf(pre + "gate.weight");
            if (w.empty()) return false;
            mm(x, T, D, w, EXPERTOS, lg);
            if (predecir_expertos) guardar_puerta(l, w);
            if (al_enrutador) al_enrutador(l, x, T, lg, w.i8 ? w.q() : nullptr, w.i8 ? w.esc() : nullptr);
        }
        if (static_cast<int>(sesgo_logits.size()) == CAPAS && sesgo_logits[l].size() == static_cast<size_t>(EXPERTOS))  // docs/38
            for (int t = 0; t < T; ++t)
                for (int e = 0; e < EXPERTOS; ++e) lg[static_cast<size_t>(t) * EXPERTOS + e] += sesgo_logits[l][e];
        std::vector<std::vector<std::pair<int, float>>> por_exp(EXPERTOS);  // (token, peso)
        auto& ruta = rutas[l];
        ruta.assign(static_cast<size_t>(T) * ACTIVOS, 0);
        auto& peso = pesos_ruta[l];
        peso.assign(static_cast<size_t>(T) * ACTIVOS, 0.f);
        std::vector<float> sb(EXPERTOS, 0.f);
        // docs/107 §8: sin sesgo de ruta, la softmax y los 8 mejores de cada token, por filas en hilos; las listas por
        // experto se arman después en el orden de los tokens, como siempre
        const bool ruta_hilos = en_hilos(T) && !sesgo_ruta;
        std::vector<std::pair<float, int>> mejores;
        if (ruta_hilos) {
            mejores.resize(static_cast<size_t>(T) * ACTIVOS);
            para(T, [&](int t0, int t1) {
                std::vector<std::pair<float, int>> pr(EXPERTOS);
                for (int t = t0; t < t1; ++t) {
                    const float* r = &lg[static_cast<size_t>(t) * EXPERTOS];
                    const float mx = *std::max_element(r, r + EXPERTOS);
                    double se = 0;
                    for (int i = 0; i < EXPERTOS; ++i) se += ng::mates::exp(static_cast<double>(r[i] - mx));
                    for (int i = 0; i < EXPERTOS; ++i) pr[i] = {static_cast<float>(ng::mates::exp(static_cast<double>(r[i] - mx)) / se), i};
                    std::partial_sort(pr.begin(), pr.begin() + ACTIVOS, pr.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
                    std::copy_n(pr.begin(), ACTIVOS, mejores.begin() + static_cast<size_t>(t) * ACTIVOS);
                }
            });
        }
        for (int t = 0; t < T; ++t) {
            if (ruta_hilos) {
                const auto* pr = &mejores[static_cast<size_t>(t) * ACTIVOS];
                float s = 0;
                for (int j = 0; j < ACTIVOS; ++j) s += pr[j].first;
                for (int j = 0; j < ACTIVOS; ++j)
                    por_exp[pr[j].second].push_back({t, pr[j].first / s}), ruta[static_cast<size_t>(t) * ACTIVOS + j] = pr[j].second,
                        peso[static_cast<size_t>(t) * ACTIVOS + j] = pr[j].first / s;
                continue;
            }
            float* r = &lg[static_cast<size_t>(t) * EXPERTOS];
            float mx = *std::max_element(r, r + EXPERTOS);
            double se = 0;
            std::vector<std::pair<float, int>> pr(EXPERTOS);
            for (int i = 0; i < EXPERTOS; ++i) se += ng::mates::exp(static_cast<double>(r[i] - mx));
            for (int i = 0; i < EXPERTOS; ++i) pr[i] = {static_cast<float>(ng::mates::exp(static_cast<double>(r[i] - mx)) / se), i};
            if (sesgo_ruta && sesgo_ruta(l, t, sb.data())) {
                // docs/36 §2: sesgo sólo de selección: los 8 se eligen por r + b (b = −∞ poda); los pesos son los de
                // siempre (softmax de r sobre los 256, renormalizado en los elegidos)
                std::vector<std::pair<float, int>> c(EXPERTOS), p0 = pr;
                for (int i = 0; i < EXPERTOS; ++i) c[i] = {r[i] + sb[i], i};
                const auto orden = [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
                std::partial_sort(c.begin(), c.begin() + ACTIVOS, c.end(), orden);
                std::partial_sort(p0.begin(), p0.begin() + ACTIVOS, p0.end(), orden);
                int cambian = 0;
                for (int j = 0; j < ACTIVOS; ++j) {
                    bool esta = false;
                    for (int k = 0; k < ACTIVOS; ++k) esta |= p0[k].second == c[j].second;
                    cambian += !esta;
                }
                sesgo_cambios += cambian > 0, sesgo_expertos += cambian, ++sesgo_rutas;
                for (int j = 0; j < ACTIVOS; ++j) p0[j] = {pr[c[j].second].first, c[j].second};
                pr.swap(p0);
            } else
                std::partial_sort(pr.begin(), pr.begin() + ACTIVOS, pr.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
            float s = 0;
            for (int j = 0; j < ACTIVOS; ++j) s += pr[j].first;
            for (int j = 0; j < ACTIVOS; ++j)
                por_exp[pr[j].second].push_back({t, pr[j].first / s}), ruta[static_cast<size_t>(t) * ACTIVOS + j] = pr[j].second,
                    peso[static_cast<size_t>(t) * ACTIVOS + j] = pr[j].first / s;
        }
        // docs/110 §8: el propio motor cuenta el uso de sus expertos (masa Σ w² y veces). Sólo suma; no cambia ningún bit.
        if (uso_masa.size() == static_cast<size_t>(CAPAS) * EXPERTOS) {
            for (size_t k = 0; k < ruta.size(); ++k) {
                const size_t i = static_cast<size_t>(l) * EXPERTOS + ruta[k];
                uso_masa[i] += static_cast<double>(peso[k]) * peso[k], ++uso_veces[i];
            }
            if (l == 0) uso_tokens += static_cast<uint64_t>(T);
        }
        if (al_moe) al_moe(l, x, T);
        // docs/34 §1: con cinta, el mejor de los no elegidos de la última fila (el 9.º, con el mismo orden que la ruta)
        int e9 = -1;
        if (cinta && cinta_nueve) {
            const float* r = &lg[static_cast<size_t>(T - 1) * EXPERTOS];
            const float mx = *std::max_element(r, r + EXPERTOS);
            double se = 0;
            std::vector<std::pair<float, int>> pr(EXPERTOS);
            for (int i = 0; i < EXPERTOS; ++i) se += ng::mates::exp(static_cast<double>(r[i] - mx));
            for (int i = 0; i < EXPERTOS; ++i) pr[i] = {static_cast<float>(ng::mates::exp(static_cast<double>(r[i] - mx)) / se), i};
            std::partial_sort(pr.begin(), pr.begin() + ACTIVOS + 1, pr.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
            e9 = pr[ACTIVOS].second;
        }
        // la lista de la capa se anuncia ANTES del experto compartido: quien sirve los expertos puede pedir ya al disco
        // todos los que falten (docs/27) y la lectura corre mientras se calcula el compartido
        std::vector<int> usados;
        for (int e = 0; e < EXPERTOS; ++e)
            if (!por_exp[e].empty()) usados.push_back(e);
        std::vector<int> en_video;  // docs/120: los que hará la tarjeta: ni se anuncian ni se leen
        const bool con_video = video_elegir && T == 1 && girados && bits_expertos == 4 && fuente_expertos && fuente_empaquetada && !cinta && !atribuir && !al_experto && !experto8 && quitar.tipo < 0;
        if (con_video) {
            video_elegir(l, usados, en_video);
            if (!en_video.empty())
                usados.erase(std::remove_if(usados.begin(), usados.end(), [&](int e) { return std::find(en_video.begin(), en_video.end(), e) != en_video.end(); }), usados.end());
        }
        med.expertos_leidos += usados.size();
        // docs/122: con pocos tokens (2–16) cuyos expertos no caben a la vez en la caché, por grupos que sí caben: primero los
        // que ya están (antes de que nadie los eche) y los que faltan se piden al disco a la vez, grupo a grupo. La suma va
        // en el orden de siempre: mismos bits.
        std::vector<std::vector<int>> grupos;
        std::vector<int> de_flujo;
        if (cabida_expertos > 0 && T > 1 && T <= 16 && static_cast<int>(usados.size()) > cabida_expertos && en_cache && anunciar_expertos && estado_experto && fuente_empaquetada &&
            fuente_expertos && girados && !cinta) {
            std::vector<int> orden = usados;
            std::stable_partition(orden.begin(), orden.end(), [&](int e) { return en_cache(l, e); });
            for (size_t i = 0; i < orden.size(); i += static_cast<size_t>(cabida_expertos)) {
                grupos.emplace_back(orden.begin() + i, orden.begin() + std::min(orden.size(), i + static_cast<size_t>(cabida_expertos)));
                std::sort(grupos.back().begin(), grupos.back().end());
            }
            anunciar_expertos(l, grupos[0]);
            // los que no caben van al anillo de lectura adelantada (docs/107 §8): se piden YA, detrás de los del primer grupo,
            // y llegan mientras se calculan el compartido y ese grupo
            if (flujo_empezar && flujo_tomar && flujo_terminar && orden.size() - grupos[0].size() <= 16) {
                de_flujo.assign(orden.begin() + cabida_expertos, orden.end());
                std::sort(de_flujo.begin(), de_flujo.end());
                grupos.resize(1);
                if (!flujo_empezar(l, de_flujo)) { flujo_terminar(); return false; }
            }
        } else if (anunciar_expertos) {
            if (e9 >= 0 && por_exp[e9].empty()) {  // el 9.º también se pide (se lee al final de la capa)
                auto lista = usados;
                lista.insert(std::lower_bound(lista.begin(), lista.end(), e9), e9);
                anunciar_expertos(l, lista);
            } else
                anunciar_expertos(l, usados);
        }
        if (predecir_expertos) predecir(l, x, T);  // después: las lecturas de esta capa van delante en la cola
        y.assign(static_cast<size_t>(T) * D, 0.f);
        // experto compartido
        {
            std::vector<float> g, u, h, o, sg;
            const auto wg = cargar_bf(pre + "shared_expert.gate_proj.weight"), wu = cargar_bf(pre + "shared_expert.up_proj.weight"),
                       wd = cargar_bf(pre + "shared_expert.down_proj.weight"), wsg = cargar_bf(pre + "shared_expert_gate.weight");
            if (wg.empty() || wu.empty() || wd.empty() || wsg.empty()) return false;
            mm_varios(x, T, D, {{&wg, INTER, &g}, {&wu, INTER, &u}, {&wsg, 1, &sg}});  // comparten x (docs/52 §6)
            h.resize(g.size());
            por_filas(T, [&](int t) {  // docs/107 §8
                for (size_t i = static_cast<size_t>(t) * INTER; i < static_cast<size_t>(t + 1) * INTER; ++i) h[i] = silu(g[i]) * u[i];
            });
            mm(h, T, INTER, wd, D, o);
            if (al_compartido) al_compartido(l, h, o, T);  // docs/38
            por_filas(T, [&](int t) {  // docs/107 §8 (en hilos sólo sin atribución ni cinta)
                const float a = sigm(sg[t]);
                if (t == T - 1 && atribuir) {
                    Componente c;
                    c.capa = l, c.tipo = C_COMPARTIDO, c.v.resize(D);
                    for (int i = 0; i < D; ++i) c.v[i] = a * o[static_cast<size_t>(t) * D + i];
                    componentes.push_back(std::move(c));
                }
                if (t == T - 1 && cinta) {
                    auto& Cc = cinta_capas_[l];
                    Cc.sh_g.assign(g.begin() + static_cast<size_t>(t) * INTER, g.begin() + static_cast<size_t>(t + 1) * INTER);
                    Cc.sh_u.assign(u.begin() + static_cast<size_t>(t) * INTER, u.begin() + static_cast<size_t>(t + 1) * INTER);
                    Cc.sh_o.assign(o.begin() + static_cast<size_t>(t) * D, o.begin() + static_cast<size_t>(t + 1) * D);
                    Cc.sh_sg = sg[t];
                }
                if (CintaCapa* cf = cw_(l, t, T)) {  // docs/37
                    cf->sh_g.assign(g.begin() + static_cast<size_t>(t) * INTER, g.begin() + static_cast<size_t>(t + 1) * INTER);
                    cf->sh_u.assign(u.begin() + static_cast<size_t>(t) * INTER, u.begin() + static_cast<size_t>(t + 1) * INTER);
                    cf->sh_o.assign(o.begin() + static_cast<size_t>(t) * D, o.begin() + static_cast<size_t>(t + 1) * D);
                    cf->sh_sg = sg[t];
                }
                float aa = a;
                if (t == T - 1 && quita(l, C_COMPARTIDO)) {
                    if (quitar.factor == 1.f) return;
                    aa = a * (1.f - quitar.factor);
                }
                for (int i = 0; i < D; ++i) y[static_cast<size_t>(t) * D + i] += aa * o[static_cast<size_t>(t) * D + i];
            });
        }
        // docs/32 §3: lo que el experto e suma en la última fila (con su peso), y el contrafactual
        auto anotar = [&](int e, const std::vector<std::pair<int, float>>& lista, const float* sal) {
            if (!atribuir) return;
            for (size_t m = 0; m < lista.size(); ++m)
                if (lista[m].first == T - 1) {
                    Componente c;
                    c.capa = l, c.tipo = C_EXPERTO, c.experto = e, c.v.resize(D);
                    for (int q = 0; q < D; ++q) c.v[q] = lista[m].second * sal[m * D + q];
                    componentes.push_back(std::move(c));
                }
        };
        // el factor con el que se suma (1 siempre; en el contrafactual, 0 = quitado o 1 − factor)
        auto se_suma = [&](int e, int token) -> float {
            if (token == T - 1 && quita(l, C_EXPERTO, e)) return quitar.factor == 1.f ? 0.f : 1.f - quitar.factor;
            return 1.f;
        };
        // docs/33 §2: lo que la pasada hacia atrás necesita de cada experto de la última fila (antes de silu y su salida)
        auto grabar = [&](int e, const std::vector<std::pair<int, float>>& lista, const float* ghp, const float* salp) {
            if (!cinta) return;
            for (size_t m = 0; m < lista.size(); ++m) {
                const int t = lista[m].first;
                CintaCapa* cf = t == T - 1 ? &cinta_capas_[l] : nullptr;
                for (int pasada = 0; pasada < 2; ++pasada, cf = cw_(l, t, T)) {  // la de la última fila y la de varias filas
                    if (!cf) continue;
                    for (int j = 0; j < ACTIVOS; ++j)
                        if (cf->sel[j] == e) {
                            std::copy_n(ghp + m * 2 * INTER, 2 * INTER, &cf->gh[static_cast<size_t>(j) * 2 * INTER]);
                            std::copy_n(salp + m * D, D, &cf->sal[static_cast<size_t>(j) * D]);
                        }
                }
            }
        };
        if (cinta) {
            auto& Cc = cinta_capas_[l];
            Cc.lg.assign(lg.begin() + static_cast<size_t>(T - 1) * EXPERTOS, lg.begin() + static_cast<size_t>(T) * EXPERTOS);
            for (int j = 0; j < ACTIVOS; ++j) Cc.sel[j] = ruta[static_cast<size_t>(T - 1) * ACTIVOS + j], Cc.wsel[j] = peso[static_cast<size_t>(T - 1) * ACTIVOS + j];
            Cc.gh.assign(static_cast<size_t>(ACTIVOS) * 2 * INTER, 0.f), Cc.sal.assign(static_cast<size_t>(ACTIVOS) * D, 0.f);
            const int Wm = ventana(T);  // docs/37
            for (int t = T - Wm; t < T && Wm; ++t) {
                CintaCapa* cf = cw_(l, t, T);
                cf->lg.assign(lg.begin() + static_cast<size_t>(t) * EXPERTOS, lg.begin() + static_cast<size_t>(t + 1) * EXPERTOS);
                for (int j = 0; j < ACTIVOS; ++j) cf->sel[j] = ruta[static_cast<size_t>(t) * ACTIVOS + j], cf->wsel[j] = peso[static_cast<size_t>(t) * ACTIVOS + j];
                cf->gh.assign(static_cast<size_t>(ACTIVOS) * 2 * INTER, 0.f), cf->sal.assign(static_cast<size_t>(ACTIVOS) * D, 0.f);
            }
        }
        // expertos elegidos, leídos en tramos de expertos seguidos (≤ 8): el disco lee en orden
        // los tensores bf16 de los expertos sólo hacen falta sin fuente de expertos (un .ngc no los tiene: son series .q9)
        const nxlm2::Tensor* tgu = fuente_expertos ? nullptr : &nombre(pre + "experts.gate_up_proj");
        const nxlm2::Tensor* tdn = fuente_expertos ? nullptr : &nombre(pre + "experts.down_proj");
        // con expertos girados (nucleo/q9.hpp), la entrada se gira una vez por capa
        const bool gir = fuente_expertos && girados;
        std::vector<float> xg, Dgu, Ddn;
        // docs/46: entrada de la capa redondeada a int16 por token (la que ve el núcleo entero); no finita → se deja
        // docs/61: con expertos de 4 bits las activaciones van siempre en int16 por bloques de 64 (cuantizar_x16)
        const bool b4 = gir && bits_expertos == 4;
        // docs/107 §8: con 4 bits y muchos tokens, giro y redondeo de cada token en hilos (cada uno con sus búferes)
        const bool x_hilos = b4 && en_hilos(T);
        if (gir) {
            Dgu = q9::signos(q9::semilla(l, 0), D), Ddn = q9::signos(q9::semilla(l, 1), INTER);
            xg = x;
            if (x_hilos)
                para(T, [&](int t0, int t1) {
                    std::vector<int16_t> xq(D);
                    std::vector<float> fx(D / 64);
                    for (int t = t0; t < t1; ++t) {
                        float* v = &xg[static_cast<size_t>(t) * D];
                        q9::girar(v, D, Dgu.data());
                        if (cuantizar_x16(v, D, xq.data(), fx.data()))
                            for (int i = 0; i < D; ++i) v[i] = static_cast<float>(xq[i]) * fx[i / 64];
                    }
                });
            else
                for (int t = 0; t < T; ++t) q9::girar(&xg[static_cast<size_t>(t) * D], D, Dgu.data());
        }
        const bool i16 = gir && (expertos_i16 > 0 || b4), al = !b4 && expertos_i16 == 2;
        std::vector<int16_t> Xq, Xq2;
        std::vector<float> tmp16(2 * static_cast<size_t>(D));
        std::vector<int16_t> XQ4;  // docs/61: x o h de los nt tokens de un experto, int16 por bloques de 64
        std::vector<float> FX4, wf4;
        // redondea v (n floats) en su sitio como lo ve el núcleo entero (1 o 2 juegos de planos; con 4 bits, por bloques)
        auto redondear = [&](float* v, int n) {
            if (b4) {
                XQ4.resize(n), FX4.resize(n / 64);
                if (cuantizar_x16(v, n, XQ4.data(), FX4.data()))
                    for (int i = 0; i < n; ++i) v[i] = static_cast<float>(XQ4[i]) * FX4[i / 64];
                return;
            }
            int32_t s1, s2;
            float e2;
            Xq.resize(static_cast<size_t>(5) * q9::planos_paso(n)), Xq2.resize(Xq.size()), tmp16.resize(2 * static_cast<size_t>(n));
            if (al) q9::planos_i16_al(v, n, Xq.data(), s1, Xq2.data(), s2, e2, tmp16.data(), v);
            else q9::planos_i16(v, n, Xq.data(), s1, v);
        };
        if (i16 && !x_hilos)
            for (int t = 0; t < T; ++t) redondear(&xg[static_cast<size_t>(t) * D], D);
        const std::vector<float>& xe = gir ? xg : x;
        std::vector<float> gu, dn, xs, gh, hh, oo;
        std::vector<int16_t> Xp, Hp;  // docs/46: planos int16 de x y de h
        std::vector<int32_t> sxp, sxh;
        std::vector<float> escp, esch, lo16;
        // un experto sobre sus 9 niveles empaquetados: salida oo (nt × D) de sus nt tokens; y la suma a y, aparte
        const q9::Forma forma{};
        // docs/110 §8: el registro de 8 bits del experto que se va a multiplicar, si está promovido (lo pone quien llama)
        const uint8_t* reg8 = nullptr;
        auto promovido = [&](int e) { reg8 = b4 && experto8 ? experto8(l, e) : nullptr; };
        auto experto9 = [&](const uint8_t* reg, const std::vector<std::pair<int, float>>& lista, std::vector<float>& sal) {
            const int nt = static_cast<int>(lista.size());
            const size_t ldx = D + 8, ldh = INTER + 8;
            struct Reloj {  // docs/52: tiempo del producto de este experto
                Modelo* M;
                double a;
                ~Reloj() { if (M->perfil) M->perfil_expertos_s += ahora() - a, ++M->perfil_expertos; }
            } reloj{this, perfil ? ahora() : 0.0};
            xs.assign(static_cast<size_t>(nt) * ldx, 0.f);
            for (int m = 0; m < nt; ++m) std::copy_n(&xe[static_cast<size_t>(lista[m].first) * D], D, &xs[static_cast<size_t>(m) * ldx]);
            gh.resize(static_cast<size_t>(nt) * 2 * INTER);
            if (b4) {  // docs/61: 4 bits por grupos de 64 (q4e.hpp), activaciones int16 por bloques
                // F filas × K de la matriz mat contra los nt vectores de src (paso ld) → out (paso ldo); escribir: deja en
                // src lo que ve el núcleo. Con algún vector no finito, en float sobre los pesos desempaquetados.
                const bool eh = en_hilos(T) && nt >= 16;  // docs/107 §8: por vectores en hilos
                auto prod4 = [&](const uint8_t* mat, int F, int K, float* src, size_t ld, bool escribir, float* out, size_t ldo, bool ocho) {
                    const int B = K / 64;
                    XQ4.resize(static_cast<size_t>(nt) * K), FX4.resize(static_cast<size_t>(nt) * B);
                    bool fin = true;
                    if (eh) {  // como el bucle de abajo: se escriben los vectores anteriores al primero no finito
                        std::vector<char> ok(static_cast<size_t>(nt));
                        para(nt, [&](int m0, int m1) {
                            for (int m = m0; m < m1; ++m) ok[m] = cuantizar_x16(src + m * ld, K, &XQ4[static_cast<size_t>(m) * K], &FX4[static_cast<size_t>(m) * B]);
                        });
                        int pm = 0;
                        while (pm < nt && ok[pm]) ++pm;
                        fin = pm == nt;
                        if (escribir)
                            para(pm, [&](int m0, int m1) {
                                for (int m = m0; m < m1; ++m) {
                                    float* v = src + m * ld;
                                    for (int i = 0; i < K; ++i) v[i] = static_cast<float>(XQ4[static_cast<size_t>(m) * K + i]) * FX4[static_cast<size_t>(m) * B + i / 64];
                                }
                            });
                    } else
                    for (int m = 0; m < nt && fin; ++m) {
                        float* v = src + m * ld;
                        fin = cuantizar_x16(v, K, &XQ4[static_cast<size_t>(m) * K], &FX4[static_cast<size_t>(m) * B]);
                        if (fin && escribir)
                            for (int i = 0; i < K; ++i) v[i] = static_cast<float>(XQ4[static_cast<size_t>(m) * K + i]) * FX4[static_cast<size_t>(m) * B + i / 64];
                    }
                    if (fin) {
                        if (ocho) para(F, [&](int r0, int r1) { q4e::producto8(nt, mat, F, K, r0, r1, XQ4.data(), FX4.data(), out, ldo); });  // docs/110 §8
                        else if (niveles4) para(F, [&](int r0, int r1) { q4e::producto_t(nt, mat, F, K, r0, r1, XQ4.data(), FX4.data(), out, ldo, niveles4); });  // docs/110 §4
                        else para(F, [&](int r0, int r1) { q4e::producto(nt, mat, F, K, r0, r1, XQ4.data(), FX4.data(), out, ldo); });
                        return;
                    }
                    wf4.resize(static_cast<size_t>(F) * K);
                    if (ocho) q4e::desempaquetar8(mat, F, K, wf4.data());
                    else if (niveles4) q4e::desempaquetar_t(mat, F, K, wf4.data(), niveles4);
                    else q4e::desempaquetar(mat, F, K, wf4.data());
                    std::vector<float> xc(static_cast<size_t>(nt) * K), yc(static_cast<size_t>(nt) * F);
                    for (int m = 0; m < nt; ++m) std::copy_n(src + m * ld, K, &xc[static_cast<size_t>(m) * K]);
                    matmul(xc.data(), nt, K, wf4.data(), F, yc.data());
                    for (int m = 0; m < nt; ++m) std::copy_n(&yc[static_cast<size_t>(m) * F], F, out + m * ldo);
                };
                const bool ocho = reg8 != nullptr;  // docs/110 §8: experto promovido a 8 bits
                (ocho ? usos8 : usos4) += static_cast<uint64_t>(nt);
                prod4(ocho ? reg8 : reg, 2 * INTER, D, xs.data(), ldx, false, gh.data(), 2 * INTER, ocho);
                hh.assign(static_cast<size_t>(nt) * ldh, 0.f);
                auto fila_h = [&](int m) {
                    float* hm = &hh[static_cast<size_t>(m) * ldh];
                    for (int q = 0; q < INTER; ++q) hm[q] = silu(gh[static_cast<size_t>(m) * 2 * INTER + q]) * gh[static_cast<size_t>(m) * 2 * INTER + INTER + q];
                    q9::girar(hm, INTER, Ddn.data());
                };
                if (eh) para(nt, [&](int m0, int m1) { for (int m = m0; m < m1; ++m) fila_h(m); });
                else for (int m = 0; m < nt; ++m) fila_h(m);
                sal.resize(static_cast<size_t>(nt) * D);
                prod4(ocho ? reg8 + q4e::Forma8{}.bytes_gu() : reg + q4e::Forma{}.bytes_gu(), D, INTER, hh.data(), ldh, true, sal.data(), D, ocho);  // h redondeada en su sitio
                return;
            }
            // docs/46: producto entero de F filas sobre nt vectores (src, paso ld) → out (paso ldo). Planos de cada
            // vector (dos juegos con alto + bajo); escribir: deja en src lo que ve el núcleo. false si algún vector no
            // es finito: el llamador va en float.
            auto prod16 = [&](const uint8_t* ent, int F, int K, float* src, size_t ld, bool escribir, float* out, size_t ldo) -> bool {
                const size_t PK = static_cast<size_t>(5) * q9::planos_paso(K);
                Xp.resize(static_cast<size_t>(nt) * PK), sxp.resize(nt), escp.resize(nt);
                if (al) Hp.resize(static_cast<size_t>(nt) * PK), sxh.resize(nt), esch.resize(nt), lo16.resize(static_cast<size_t>(nt) * F);
                tmp16.resize(2 * static_cast<size_t>(K));
                for (int m = 0; m < nt; ++m) {
                    float* v = src + m * ld;
                    escp[m] = al ? q9::planos_i16_al(v, K, &Xp[m * PK], sxp[m], &Hp[m * PK], sxh[m], esch[m], tmp16.data(), escribir ? v : nullptr)
                                 : q9::planos_i16(v, K, &Xp[m * PK], sxp[m], escribir ? v : nullptr);
                    if (escp[m] != escp[m]) return false;
                }
                para(F, [&](int r0, int r1) {
                    for (int m0 = 0; m0 < nt; m0 += 4) {
                        q9::producto_i16(std::min(4, nt - m0), ent, r0, r1, K, &Xp[m0 * PK], PK, &sxp[m0], &escp[m0], out + m0 * ldo, ldo);
                        if (al) q9::producto_i16(std::min(4, nt - m0), ent, r0, r1, K, &Hp[m0 * PK], PK, &sxh[m0], &esch[m0], &lo16[static_cast<size_t>(m0) * F], F);
                    }
                });
                if (al)
                    for (int m = 0; m < nt; ++m)
                        for (int r = 0; r < F; ++r) out[m * ldo + r] += lo16[static_cast<size_t>(m) * F + r];
                return true;
            };
            if (!(i16 && prod16(reg, 2 * INTER, D, xs.data(), ldx, false, gh.data(), 2 * INTER)))
                para(2 * INTER, [&](int r0, int r1) {  // de 4 en 4 vectores
                    for (int m0 = 0; m0 < nt; m0 += 4)
                        q9::producto(std::min(4, nt - m0), reg, r0, r1, D, &xs[m0 * ldx], ldx, &gh[static_cast<size_t>(m0) * 2 * INTER], 2 * INTER);
                });
            hh.assign(static_cast<size_t>(nt) * ldh, 0.f);
            for (int m = 0; m < nt; ++m) {
                float* hm = &hh[static_cast<size_t>(m) * ldh];
                for (int q = 0; q < INTER; ++q) hm[q] = silu(gh[static_cast<size_t>(m) * 2 * INTER + q]) * gh[static_cast<size_t>(m) * 2 * INTER + INTER + q];
                q9::girar(hm, INTER, Ddn.data());
            }
            sal.resize(static_cast<size_t>(nt) * D);
            const uint8_t* rdn = reg + forma.bytes_gu();
            // h redondeada en su sitio (la que ven los ganchos de docs/42)
            if (!(i16 && prod16(rdn, D, INTER, hh.data(), ldh, true, sal.data(), D)))
                para(D, [&](int r0, int r1) {
                    for (int m0 = 0; m0 < nt; m0 += 4)
                        q9::producto(std::min(4, nt - m0), rdn, r0, r1, INTER, &hh[m0 * ldh], ldh, &sal[static_cast<size_t>(m0) * D], D);
                });
        };
        auto sumar9 = [&](int e, const std::vector<std::pair<int, float>>& lista, const std::vector<float>& sal) {
            anotar(e, lista, sal.data());
            auto sumar_m = [&](size_t m) {
                const float fs = se_suma(e, lista[m].first);
                if (fs == 0.f) return;
                const float wgt = lista[m].second * fs;
                float* yy = &y[static_cast<size_t>(lista[m].first) * D];
                for (int q = 0; q < D; ++q) yy[q] += wgt * sal[m * D + q];
            };
            // docs/107 §8: los tokens de un experto son distintos entre sí (filas de y distintas): en hilos
            if (en_hilos(T) && lista.size() >= 16)
                para(static_cast<int>(lista.size()), [&](int m0, int m1) { for (int m = m0; m < m1; ++m) sumar_m(static_cast<size_t>(m)); });
            else
                for (size_t m = 0; m < lista.size(); ++m) sumar_m(m);
        };
        // docs/34 §1: la salida del 9.º en la última fila (sin peso; no se suma a nada), para el salto de la ruta
        auto nueve = [&]() -> bool {
            if (!cinta) return true;
            auto& Cc = cinta_capas_[l];
            Cc.e9 = e9, Cc.sal9.clear();
            if (e9 < 0) return true;
            const std::vector<std::pair<int, float>> lista{{T - 1, 1.f}};
            const double a = ahora();
            if (gir && fuente_empaquetada && T <= 16) {
                std::vector<const uint8_t*> regs;
                if (!fuente_empaquetada(l, e9, 1, regs) || regs.size() != 1) return false;
                med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
                promovido(e9);
                experto9(regs[0], lista, Cc.sal9);
                return true;
            }
            gu.resize(static_cast<size_t>(2) * INTER * D), dn.resize(static_cast<size_t>(D) * INTER);
            if (fuente_expertos) {
                if (!fuente_expertos(l, e9, 1, gu.data(), dn.data())) return false;
            } else {
                if (!de(*tgu).filas(*tgu, static_cast<uint64_t>(e9) * 2 * INTER, 2 * INTER, gu.data())) return false;
                if (!de(*tdn).filas(*tdn, static_cast<uint64_t>(e9) * D, D, dn.data())) return false;
            }
            med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
            xs.assign(xe.begin() + static_cast<size_t>(T - 1) * D, xe.begin() + static_cast<size_t>(T) * D);
            gh.resize(static_cast<size_t>(2) * INTER);
            matmul(xs.data(), 1, D, gu.data(), 2 * INTER, gh.data());
            hh.resize(INTER);
            for (int q = 0; q < INTER; ++q) hh[q] = silu(gh[q]) * gh[INTER + q];
            if (gir) q9::girar(hh.data(), INTER, Ddn.data());
            if (i16) redondear(hh.data(), INTER);  // docs/46
            Cc.sal9.resize(D);
            matmul(hh.data(), 1, INTER, dn.data(), D, Cc.sal9.data());
            return true;
        };
        // docs/120: la tarjeta empieza con los suyos; `cerrar` recoge su suma (o los hace la CPU si falló) y acaba la capa
        bool video_va = false;
        if (!en_video.empty()) {
            std::vector<float> pv;
            for (const int e : en_video) pv.push_back(por_exp[e][0].second);
            video_va = video_empezar(l, xe.data(), en_video, pv.data());
        }
        const double t_cpu = ahora();
        auto cerrar = [&]() -> bool {
            if (con_video) video_cpu(static_cast<int>(usados.size()), ahora() - t_cpu);
            if (!en_video.empty()) {
                const double c = ahora();
                const bool hecho = video_va && video_terminar(y.data());
                med.s_calc += ahora() - c;
                if (!hecho) {
                    med.expertos_leidos += en_video.size();
                    if (anunciar_expertos) anunciar_expertos(l, en_video);
                    std::vector<const uint8_t*> regs;
                    for (const int e : en_video) {
                        const double a = ahora();
                        if (!fuente_empaquetada(l, e, 1, regs) || regs.size() != 1) return false;
                        med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
                        promovido(e);
                        experto9(regs[0], por_exp[e], oo);
                        sumar9(e, por_exp[e], oo);
                    }
                }
            }
            return nueve();
        };
        if (!grupos.empty()) {  // docs/122
            std::vector<std::vector<float>> sal(EXPERTOS);
            std::vector<const uint8_t*> regs;
            for (size_t g = 0; g < grupos.size(); ++g) {
                if (g) anunciar_expertos(l, grupos[g]);
                std::vector<int> faltan = grupos[g];
                while (!faltan.empty()) {
                    size_t k = 0;
                    while (k < faltan.size() && estado_experto(l, faltan[k]) != 1) ++k;
                    if (k == faltan.size()) k = 0;  // ninguno listo: el primero (espera)
                    const int e = faltan[k];
                    faltan.erase(faltan.begin() + static_cast<std::ptrdiff_t>(k));
                    const double a = ahora();
                    if (!fuente_empaquetada(l, e, 1, regs) || regs.size() != 1) return false;
                    med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
                    const double c = ahora();
                    promovido(e);
                    experto9(regs[0], por_exp[e], sal[e]);
                    if (al_experto) al_experto(l, e, por_exp[e], hh.data(), INTER + 8, sal[e].data());
                    med.s_calc += ahora() - c;
                }
            }
            for (size_t k = 0; k < de_flujo.size(); ++k) {
                const int e = de_flujo[k];
                const double a = ahora();
                const uint8_t* reg = flujo_tomar(static_cast<int>(k));
                med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
                if (!reg) { flujo_terminar(); return false; }
                const double c = ahora();
                promovido(e);
                experto9(reg, por_exp[e], sal[e]);
                if (al_experto) al_experto(l, e, por_exp[e], hh.data(), INTER + 8, sal[e].data());
                med.s_calc += ahora() - c;
            }
            if (!de_flujo.empty()) flujo_terminar();
            const double c = ahora();
            for (int e : usados) sumar9(e, por_exp[e], sal[e]);
            med.s_calc += ahora() - c;
            return cerrar();
        }
        // docs/28 §1: capa preparada → primero los expertos que ya están, cada salida guardada; la suma, en el orden
        // de siempre (usados creciente, el mismo que el de los tramos)
        if (gir && fuente_empaquetada && T <= 16 && estado_experto && !usados.empty() && estado_experto(l, usados[0]) >= 0) {
            const size_t U = usados.size();
            std::vector<std::vector<float>> sal(U);
            std::vector<char> hecho(U, 0);
            std::vector<const uint8_t*> regs;
            for (size_t quedan = U; quedan; --quedan) {
                size_t k = U;
                for (size_t i = 0; i < U && k == U; ++i)
                    if (!hecho[i] && estado_experto(l, usados[i]) == 1) k = i;
                for (size_t i = 0; i < U && k == U; ++i)  // ninguno listo: el primero que falte (espera)
                    if (!hecho[i]) k = i;
                const double a = ahora();
                if (!fuente_empaquetada(l, usados[k], 1, regs) || regs.size() != 1) return false;
                med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
                const double c = ahora();
                promovido(usados[k]);
                experto9(regs[0], por_exp[usados[k]], sal[k]);
                if (con_video) video_visto(l, usados[k], regs[0]);  // docs/120
                if (al_experto) al_experto(l, usados[k], por_exp[usados[k]], hh.data(), INTER + 8, sal[k].data());  // docs/42
                grabar(usados[k], por_exp[usados[k]], gh.data(), sal[k].data());
                hecho[k] = 1;
                med.s_calc += ahora() - c;
            }
            const double c = ahora();
            for (size_t i = 0; i < U; ++i) sumar9(usados[i], por_exp[usados[i]], sal[i]);
            med.s_calc += ahora() - c;
            return cerrar();
        }
        // docs/107 §8: lectura por capas con lectura adelantada: los mismos expertos, en el mismo orden (usados creciente),
        // mientras el disco ya lee los siguientes
        if (gir && b4 && fuente_empaquetada && expertos_directo && T > 16 && en_hilos(T) && flujo_empezar && flujo_tomar && flujo_terminar) {
            if (!flujo_empezar(l, usados)) { flujo_terminar(); return false; }
            for (size_t k = 0; k < usados.size(); ++k) {
                const double a = ahora();
                const uint8_t* reg = flujo_tomar(static_cast<int>(k));
                med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
                if (!reg) { flujo_terminar(); return false; }
                const double c = ahora();
                const auto& lista = por_exp[usados[k]];
                promovido(usados[k]);
                experto9(reg, lista, oo);
                if (al_experto) al_experto(l, usados[k], lista, hh.data(), INTER + 8, oo.data());  // docs/42
                grabar(usados[k], lista, gh.data(), oo.data());
                sumar9(usados[k], lista, oo);
                med.s_calc += ahora() - c;
            }
            flujo_terminar();
            return nueve();
        }
        for (size_t i = 0; i < usados.size();) {
            size_t j = i + 1;
            while (j < usados.size() && usados[j] == usados[j - 1] + 1 && j - i < 8) ++j;
            const int e0 = usados[i], n = static_cast<int>(j - i);
            // docs/107: con expertos_directo también con más de 16 tokens (el producto de 4 bits da a cada token lo mismo
            // con cualquier agrupación: lectura por capas)
            if (gir && fuente_empaquetada && (T <= 16 || (expertos_directo && b4))) {  // producto directo sobre los 9 niveles empaquetados
                std::vector<const uint8_t*> regs;
                const double a = ahora();
                if (!fuente_empaquetada(l, e0, n, regs) || static_cast<int>(regs.size()) != n) return false;
                med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
                const double c = ahora();
                for (size_t k = i; k < j; ++k) {
                    const auto& lista = por_exp[usados[k]];
                    promovido(usados[k]);
                    experto9(regs[static_cast<size_t>(usados[k] - e0)], lista, oo);
                    if (con_video) video_visto(l, usados[k], regs[static_cast<size_t>(usados[k] - e0)]);  // docs/120
                    if (al_experto) al_experto(l, usados[k], lista, hh.data(), INTER + 8, oo.data());  // docs/42
                    grabar(usados[k], lista, gh.data(), oo.data());
                    sumar9(usados[k], lista, oo);
                }
                med.s_calc += ahora() - c;
                i = j;
                continue;
            }
            gu.resize(static_cast<size_t>(n) * 2 * INTER * D), dn.resize(static_cast<size_t>(n) * D * INTER);
            const double a = ahora();
            if (fuente_expertos) {
                if (!fuente_expertos(l, e0, n, gu.data(), dn.data())) return false;
            } else {
                if (!de(*tgu).filas(*tgu, static_cast<uint64_t>(e0) * 2 * INTER, static_cast<uint64_t>(n) * 2 * INTER, gu.data())) return false;
                if (!de(*tdn).filas(*tdn, static_cast<uint64_t>(e0) * D, static_cast<uint64_t>(n) * D, dn.data())) return false;
            }
            med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
            for (size_t k = i; k < j; ++k) {
                const int e = usados[k], r = e - e0;
                const auto& lista = por_exp[e];
                const int nt = static_cast<int>(lista.size());
                xs.resize(static_cast<size_t>(nt) * D);
                for (int m = 0; m < nt; ++m) std::copy_n(&xe[static_cast<size_t>(lista[m].first) * D], D, &xs[static_cast<size_t>(m) * D]);
                const double c = ahora();
                gh.resize(static_cast<size_t>(nt) * 2 * INTER);
                matmul(xs.data(), nt, D, &gu[static_cast<size_t>(r) * 2 * INTER * D], 2 * INTER, gh.data());
                hh.resize(static_cast<size_t>(nt) * INTER);
                for (int m = 0; m < nt; ++m)
                    for (int q = 0; q < INTER; ++q)
                        hh[static_cast<size_t>(m) * INTER + q] = silu(gh[static_cast<size_t>(m) * 2 * INTER + q]) * gh[static_cast<size_t>(m) * 2 * INTER + INTER + q];
                if (gir)
                    for (int m = 0; m < nt; ++m) q9::girar(&hh[static_cast<size_t>(m) * INTER], INTER, Ddn.data());
                if (i16)  // docs/46: h redondeada a int16 por token, como en el núcleo entero
                    for (int m = 0; m < nt; ++m) redondear(&hh[static_cast<size_t>(m) * INTER], INTER);
                oo.resize(static_cast<size_t>(nt) * D);
                matmul(hh.data(), nt, INTER, &dn[static_cast<size_t>(r) * D * INTER], D, oo.data());
                if (al_experto) al_experto(l, e, lista, hh.data(), INTER, oo.data());  // docs/42
                anotar(e, lista, oo.data());
                grabar(e, lista, gh.data(), oo.data());
                for (int m = 0; m < nt; ++m) {
                    const float fs = se_suma(e, lista[m].first);
                    if (fs == 0.f) continue;
                    const float wgt = lista[m].second * fs;
                    float* yy = &y[static_cast<size_t>(lista[m].first) * D];
                    for (int q = 0; q < D; ++q) yy[q] += wgt * oo[static_cast<size_t>(m) * D + q];
                }
                med.s_calc += ahora() - c;
            }
            i = j;
        }
        return cerrar();
    }

    // PLE (capa 1): 16 filas de n-gramas por token → puerta por corriente → convolución dilatada → se suma a H
    // ---- n-gramas (docs/20) ----
    // Las 16·T filas sólo dependen de los tokens: se calculan al empezar la pasada y se piden con UNA llamada al lector
    // (antes, una por trozo: 16 búsquedas seguidas en el disco USB) en otro hilo, mientras corren la incrustación y la
    // capa 0. ple() espera a que lleguen. Las tablas de enteros (tamaños, desplazamientos, multiplicadores) se leen una
    // vez. Los bytes y la conversión son los mismos: el resultado es el mismo bit a bit.
    std::map<std::string, std::vector<int64_t>> enteros_;
    const std::vector<int64_t>& enteros(const std::string& n) {
        auto it = enteros_.find(n);
        if (it != enteros_.end()) return it->second;
        const auto& t = nombre(n);
        auto v = de(t).enteros(t);
        if (v.empty()) {
            static const std::vector<int64_t> nada;
            return nada;
        }
        return enteros_[n] = std::move(v);
    }
    static constexpr const char* PRE_PLE = "model.language_model.layers.1.ple.ple_embedding.";
    // las filas globales de las 16 tablas para los T tokens que acaban en la posición p0 + T − 1 (vacío si falta algo)
    std::vector<uint64_t> filas_ngramas(const Estado& E, int T, int p0) {
        const std::string pe = PRE_PLE;
        const auto& vt = enteros(pe + "ngram_heads_vocab_sizes");
        const auto& vd = enteros(pe + "ngram_heads_offsets");
        const auto& mu = enteros(pe + "layer_multipliers");
        if (vt.size() != 16 || vd.size() != 16 || mu.size() != 3) return {};
        const auto& h = E.historia;
        auto desplazado = [&](int t, int s) -> int64_t {  // t: posición absoluta
            if (t - s < 0) return EOS;
            for (int u = t - s; u < t; ++u)
                if (h[u] == EOS) return EOS;
            return h[t - s];
        };
        std::vector<uint64_t> filas(static_cast<size_t>(T) * 16);
        for (int t = 0; t < T; ++t) {
            const int a = p0 + t;
            const uint64_t s0 = static_cast<uint64_t>(desplazado(a, 0)), s1 = static_cast<uint64_t>(desplazado(a, 1)), s2 = static_cast<uint64_t>(desplazado(a, 2));
            const uint64_t big = (s0 * static_cast<uint64_t>(mu[0])) ^ (s1 * static_cast<uint64_t>(mu[1]));
            const uint64_t tri = big ^ (s2 * static_cast<uint64_t>(mu[2]));
            for (int c = 0; c < 16; ++c) {
                const int64_t mix = static_cast<int64_t>(c < 8 ? big : tri);
                int64_t r = mix % vt[c];
                if (r < 0) r += vt[c];
                filas[static_cast<size_t>(t) * 16 + c] = static_cast<uint64_t>(vd[c] + r);
            }
        }
        return filas;
    }
    // las filas (globales) leídas en emb (filas.size() × 128), con una llamada al lector; las filas se reparten en 128
    // trozos de igual tamaño
    bool leer_ngramas(const std::vector<uint64_t>& filas, float* emb) {
        if (ng_trozos_.empty()) {
            const std::string pe = PRE_PLE;
            for (int k = 0; k < 128; ++k) ng_trozos_.push_back(&nombre(pe + "ngram_embedding.shard_" + std::to_string(k) + ".weight"));
        }
        const auto& tr = ng_trozos_;
        const uint64_t ft = tr[0]->filas();
        std::vector<nxlm2::Modelo::Fila> fs;
        for (const uint64_t f : filas) {
            const auto* t = tr[static_cast<size_t>(f / ft)];
            if (t->columnas() != 128 || &de(*t) != &de(*tr[0])) return false;
            fs.push_back({t, f % ft});
        }
        return de(*tr[0]).filas_varias(fs, emb);
    }
    std::vector<const nxlm2::Tensor*> ng_trozos_;
    struct LecturaNgramas {
        std::thread hilo;
        std::vector<float> emb;
        bool ok = false;
        int T = 0, p0 = 0;
    };
    std::unique_ptr<LecturaNgramas> ng_;
    void esperar_ngramas() {
        if (ng_ && ng_->hilo.joinable()) ng_->hilo.join();
    }
    // al empezar la pasada: calcula las filas (en este hilo) y las pide en otro
    void empezar_ngramas(const Estado& E, int T, int p0) {
        esperar_ngramas();
        ng_.reset();
        auto filas = filas_ngramas(E, T, p0);
        if (filas.empty()) return;
        if (ng_trozos_.empty()) {
            const std::string pe = PRE_PLE;
            for (int k = 0; k < 128; ++k) ng_trozos_.push_back(&nombre(pe + "ngram_embedding.shard_" + std::to_string(k) + ".weight"));
        }
        ng_ = std::make_unique<LecturaNgramas>();
        ng_->T = T, ng_->p0 = p0;
        ng_->emb.assign(static_cast<size_t>(T) * D, 0.f);
        LecturaNgramas* L = ng_.get();
        ng_->hilo = std::thread([this, L, f = std::move(filas)] {
            fijar_auxiliar();  // docs/25 §2
            L->ok = leer_ngramas(f, L->emb.data());
        });
    }
    bool ple(Estado& E, const std::string& pre, const std::vector<int>& ids, int p0, std::vector<float>& H) {
        const int T = static_cast<int>(ids.size());
        std::vector<float> emb;
        {
            const double a0 = ahora();
            // (la espera cuenta como lectura y como n-gramas, como antes: s_ngramas es parte de s_leer)
            struct Fin { Medidas& m; double a; ~Fin() { const double d = ahora() - a; m.s_ngramas += d, m.s_leer += d; } } fin{med, a0};
            if (ng_ && ng_->T == T && ng_->p0 == p0) {  // la lectura empezada con la pasada
                esperar_ngramas();
                if (!ng_->ok) return false;
                emb = std::move(ng_->emb);
                ng_.reset();
            } else {  // (sin lectura empezada: aquí mismo)
                const auto filas = filas_ngramas(E, T, p0);
                if (filas.empty()) return false;
                emb.assign(static_cast<size_t>(T) * D, 0.f);
                if (!leer_ngramas(filas, emb.data())) return false;
            }
        }
        std::vector<float> key, val;
        {
            const auto w = cargar_bf(pre + "ple.key_proj.weight");
            if (w.empty()) return false;
            mm(emb, T, D, w, DH, key);
        }
        {
            const auto w = cargar_bf(pre + "ple.value_proj.weight");
            if (w.empty()) return false;
            mm(emb, T, D, w, D, val);
        }
        const auto nk = cargar(pre + "ple.norm_key.weight"), nq = cargar(pre + "ple.norm_query.weight"), nc = cargar(pre + "ple.norm_conv.weight"),
                   cw = cargar(pre + "ple.conv1d.weight");
        if (nk.empty() || nq.empty() || nc.empty() || cw.empty()) return false;
        rmsnorm_1w(key.data(), T, DH, D, nk.data());
        std::vector<float> qn = H;
        rmsnorm_1w(qn.data(), T, DH, D, nq.data());
        std::vector<float> gv(static_cast<size_t>(T) * DH);
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < HC; ++s) {
                double g = 0;
                for (int i = 0; i < D; ++i) g += static_cast<double>(key[static_cast<size_t>(t) * DH + s * D + i]) * qn[static_cast<size_t>(t) * DH + s * D + i];
                g /= std::sqrt(static_cast<double>(D));
                const double sg = (g > 0) - (g < 0);
                const float gate = static_cast<float>(std::sqrt(std::max(std::fabs(g), 1e-6)) * sg);
                const float a = sigm(gate);
                for (int i = 0; i < D; ++i) gv[static_cast<size_t>(t) * DH + s * D + i] = a * val[static_cast<size_t>(t) * D + i];
            }
        std::vector<float> gn = gv;
        rmsnorm_1w(gn.data(), T, DH, D, nc.data());
        // convolución causal dilatada (núcleo 4, dilatación 3: t−9, t−6, t−3, t) con las 9 filas anteriores
        std::vector<float> ext(static_cast<size_t>(T + 9) * DH);
        std::copy(E.ple_conv.begin(), E.ple_conv.end(), ext.begin());
        std::copy(gn.begin(), gn.end(), ext.begin() + 9 * DH);
        std::copy(ext.end() - 9 * DH, ext.end(), E.ple_conv.begin());
        if (corte_T > 0) corte_.ple_conv.assign(ext.begin() + static_cast<size_t>(corte_T) * DH, ext.begin() + static_cast<size_t>(corte_T + 9) * DH);  // docs/122
        if (cinta) {  // docs/33 §2
            cinta_ple_.key.assign(key.begin() + static_cast<size_t>(T - 1) * DH, key.end());
            cinta_ple_.val.assign(val.begin() + static_cast<size_t>(T - 1) * D, val.end());
            cinta_ple_.gv.assign(gv.begin() + static_cast<size_t>(T - 1) * DH, gv.end());
            cinta_ple_.s.resize(DH);
        }
        for (int t = 0; t < T; ++t) {
            CintaPle* cp = cwp_(t, T);  // docs/37
            if (cp) {
                cp->key.assign(key.begin() + static_cast<size_t>(t) * DH, key.begin() + static_cast<size_t>(t + 1) * DH);
                cp->val.assign(val.begin() + static_cast<size_t>(t) * D, val.begin() + static_cast<size_t>(t + 1) * D);
                cp->gv.assign(gv.begin() + static_cast<size_t>(t) * DH, gv.begin() + static_cast<size_t>(t + 1) * DH);
                cp->s.resize(DH);
            }
            for (int c = 0; c < DH; ++c) {
                float s = 0;
                for (int j = 0; j < 4; ++j) s += cw[c * 4 + j] * ext[static_cast<size_t>(t + 3 * j) * DH + c];
                if (cinta && t == T - 1) cinta_ple_.s[c] = s;
                if (cp) cp->s[c] = s;
                H[static_cast<size_t>(t) * DH + c] += gv[static_cast<size_t>(t) * DH + c] + silu(s);
            }
        }
        return true;
    }

    // ============================================================================ docs/33 §2: hacia atrás
    // La cinta: lo que hace falta de la ÚLTIMA fila de la pasada (el resto de filas y el estado anterior son constantes:
    // quitar un componente de la última fila no cambia nada de las anteriores).
    struct CintaCapa {
        std::vector<float> H0, Hm;              // DH: entrada de la hiper de la mezcla y de la del MoE
        std::vector<float> y1, y2;              // D: lo inyectado por la mezcla y por el MoE
        float inj1[HC] = {}, inj2[HC] = {};
        std::vector<float> c, z, a, b, o, S0;   // DeltaNet: qkv tras la convolución (antes de silu), z, a, b, o antes de la norma, memorias antes del token
        std::vector<float> qr, kr, qp, gate, opre, p;  // atención: q y k antes de su norma, q tras norma y RoPE, puerta, salida antes de la puerta, probabilidades (NQ × P)
        int P = 0, pos = 0;
        std::vector<float> lg;                  // MoE: los 256 logits del enrutador
        int sel[ACTIVOS] = {};
        float wsel[ACTIVOS] = {};
        std::vector<float> gh, sal;             // por experto elegido: gate|up antes de silu (2·INTER) y su salida (D)
        std::vector<float> sh_g, sh_u, sh_o;    // compartido: gate y up (INTER), salida (D)
        float sh_sg = 0;                        // y el logit de su puerta
        int e9 = -1;                            // docs/34 §1: el mejor de los no elegidos (el 9.º) y su salida (D)
        std::vector<float> sal9;
    };
    std::vector<CintaCapa> cinta_capas_;
    struct CintaPle { std::vector<float> H, key, val, gv, s; } cinta_ple_;
    // docs/37: la cinta de las W últimas filas de la llamada (cinta_filas = W ≥ 2): por fila, lo mismo que la de la
    // última; de cada capa lineal, la memoria antes de la primera fila de la ventana (las de después se recalculan)
    struct CintaFila { std::vector<CintaCapa> capas; CintaPle ple; std::vector<float> Hfin; };
    std::vector<CintaFila> cintaW_;
    std::vector<std::vector<float>> S_ini_;
    // la cinta de la fila t (de T) en la capa l, o nullptr si no hay cinta de varias filas o t queda fuera de la ventana
    int ventana(int T) const { return cinta && cinta_filas >= 2 ? std::min(cinta_filas, T) : 0; }
    CintaCapa* cw_(int l, int t, int T) {
        const int W = ventana(T);
        if (!W || t < T - W) return nullptr;
        return &cintaW_[static_cast<size_t>(t - (T - W))].capas[static_cast<size_t>(l)];
    }
    CintaPle* cwp_(int t, int T) {
        const int W = ventana(T);
        if (!W || t < T - W) return nullptr;
        return &cintaW_[static_cast<size_t>(t - (T - W))].ple;
    }

    static float dsilu(float v) {
        const float s = sigm(v);
        return s * (1.f + v * (1.f - s));
    }
    // RMSNorm (x·r·(1+w), r = 1/√(media(x²)+ε)) hacia atrás, un grupo de n: suma a gx
    static void rmsnorm_atras(const float* x, const float* gn, const float* w, int n, float* gx) {
        double s = 0;
        for (int i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
        const double r = 1.0 / std::sqrt(static_cast<double>(static_cast<float>(s / n) + EPS));
        double ax = 0;
        for (int i = 0; i < n; ++i) ax += static_cast<double>(gn[i]) * (1.0 + w[i]) * x[i];
        const double c = r * r * r * ax / n;
        for (int i = 0; i < n; ++i) gx[i] += static_cast<float>(r * gn[i] * (1.0 + w[i]) - c * x[i]);
    }
    // traspuesta del giro de q9 (girar: v ← H·(D⊙v)/√n): v ← D⊙(H·v)/√n
    static void girar_t(float* v, int n, const float* Dg) {
        q9::fwht(v, n);
        const float s = 1.f / std::sqrt(static_cast<float>(n));
        for (int i = 0; i < n; ++i) v[i] *= Dg[i] * s;
    }
    static void axpy(float s, const float* w, float* ac, int K) {
        const __m256 S = _mm256_set1_ps(s);
        int k = 0;
        for (; k + 8 <= K; k += 8) _mm256_storeu_ps(ac + k, _mm256_fmadd_ps(S, _mm256_loadu_ps(w + k), _mm256_loadu_ps(ac + k)));
        for (; k < K; ++k) ac[k] += s * w[k];
    }
    static bool hay(const float* v, size_t n) {
        for (size_t i = 0; i < n; ++i)
            if (v[i] != 0.f) return true;
        return false;
    }
    // B canales: g (B × N) → y (B × K), y_b = Σ_n g_b[n]·W[n][·]. fila(n, f) da la fila n en float (en f o donde
    // esté). Cada fila se lee una vez para todos los canales; cada canal se salta las filas donde su g es 0. Cada hilo
    // suma sus filas en su acumulador y se suman en orden fijo: el resultado no depende del reparto en el tiempo.
    // docs/114: la suma se parte SIEMPRE en hasta 4 trozos (los de antes, con 4 hilos) y los hilos se reparten los trozos:
    // el resultado no depende de cuántos hilos tenga el equipo y es el mismo bit a bit que el de siempre.
    static constexpr int trozos_suma = 4;
    template <class Tramo>
    static void por_trozos(int h, const Tramo& tramo) {
        const int nh = std::min(hilos_calculo(), h);
        if (nh <= 1) { for (int t = 0; t < h; ++t) tramo(t, h); return; }
        piscina().ejecutar(nh, [&](int th, int nt) { for (int t = th; t < h; t += nt) tramo(t, h); });
    }
    template <class Fila>
    void sumar_filas(int B, const float* g, int N, int K, float* y, Fila fila) {
        const int h = std::min(trozos_suma, std::max(1, N));
        const size_t BK = static_cast<size_t>(B) * K;
        std::vector<float> acc(static_cast<size_t>(h) * BK, 0.f);
        auto tramo = [&](int th, int nt) {
            const int a = static_cast<int>(static_cast<int64_t>(N) * th / nt), b = static_cast<int>(static_cast<int64_t>(N) * (th + 1) / nt);
            float* ac = &acc[static_cast<size_t>(th) * BK];
            std::vector<float> f(K);
            for (int n = a; n < b; ++n) {
                const float* w = nullptr;
                for (int c = 0; c < B; ++c) {
                    const float s = g[static_cast<size_t>(c) * N + n];
                    if (s == 0.f) continue;
                    if (!w) w = fila(n, f.data());
                    axpy(s, w, ac + static_cast<size_t>(c) * K, K);
                }
            }
        };
        por_trozos(h, tramo);
        std::copy_n(acc.data(), BK, y);
        for (int t = 1; t < h; ++t)
            for (size_t k = 0; k < BK; ++k) y[k] += acc[static_cast<size_t>(t) * BK + k];
    }
    // filas de 9 niveles empaquetadas (q9fila o un registro de experto), sin desempaquetar (q9::producto_tB); y en la
    // base girada (quien llama aplica girar_t)
    void producto_t_q9(int B, const uint8_t* ent, int N, int K, const float* g, float* y) {
        const double c0 = ahora();
        const int h = std::min(trozos_suma, std::max(1, N));
        const size_t P8 = static_cast<size_t>(q9::palabras(K)) * 8, BP = static_cast<size_t>(B) * P8;
        std::vector<float> acc(static_cast<size_t>(h) * BP, 0.f);
        auto tramo = [&](int th, int nt) {
            const int a = static_cast<int>(static_cast<int64_t>(N) * th / nt), b = static_cast<int>(static_cast<int64_t>(N) * (th + 1) / nt);
            q9::producto_tB(ent, a, b, K, B, g, static_cast<size_t>(N), &acc[static_cast<size_t>(th) * BP]);
        };
        por_trozos(h, tramo);
        for (int t = 1; t < h; ++t)
            for (size_t k = 0; k < BP; ++k) acc[k] += acc[static_cast<size_t>(t) * BP + k];
        for (int c = 0; c < B; ++c) q9::compactar(&acc[static_cast<size_t>(c) * P8], K, y + static_cast<size_t>(c) * K);
        med.s_calc += ahora() - c0;
    }
    // con W en cualquiera de los formatos de Bf (bf16, int8 por bloques de 64, q9fila)
    void producto_t(int B, const float* g, const Bf& W, int N, int K, float* y) {
        if (W.q9) {
            producto_t_q9(B, W.base(), N, K, g, y);
            for (int c = 0; c < B; ++c) girar_t(y + static_cast<size_t>(c) * K, K, W.signos);
            return;
        }
        const double c0 = ahora();
        if (W.i8) {
            const int Bq = K / 64;
            sumar_filas(B, g, N, K, y, [&](int n, float* f) -> const float* {
                const int8_t* q = W.q() + static_cast<size_t>(n) * K;
                const float* e = W.esc() + static_cast<size_t>(n) * Bq;
                for (int b = 0; b < Bq; ++b) {
                    const __m256 es = _mm256_set1_ps(e[b]);
                    for (int i = 0; i < 64; i += 8)
                        _mm256_storeu_ps(f + 64 * b + i,
                                         _mm256_mul_ps(es, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 64 * b + i))))));
                }
                return f;
            });
        } else {
            sumar_filas(B, g, N, K, y, [&](int n, float* f) -> const float* {
                const uint16_t* w = W.data() + static_cast<size_t>(n) * K;
                for (int k = 0; k < K; k += 8) _mm256_storeu_ps(f + k, carga8(w + k));
                return f;
            });
        }
        med.s_calc += ahora() - c0;
    }
    void producto_t(int B, const float* g, const float* W, int N, int K, float* y) {  // W en float
        const double c0 = ahora();
        sumar_filas(B, g, N, K, y, [&](int n, float*) -> const float* { return W + static_cast<size_t>(n) * K; });
        med.s_calc += ahora() - c0;
    }
    bool producto_t(int B, const float* g, const std::string& nombre_w, int N, int K, float* y) {
        const auto w = cargar_bf(nombre_w);
        if (w.empty()) return false;
        producto_t(B, g, w, N, K, y);
        return true;
    }
    static void sumar_a(std::vector<float>& a, const std::vector<float>& b) {
        for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
    }

    // conexión «hiper» hacia atrás para una fila H (DH): con gx (B × D) y ginj (B × HC, o nullptr) SUMA su parte a
    // gH (B × DH)
    bool hiper_atras(int B, const std::string& pre, const float* H, const float* gx, const float* ginj, float* gH) {
        const auto wn = cargar(pre + "hc_norm.weight");
        const auto wd = cargar_bf(pre + "input_mix_weight_down.weight"), wu = cargar_bf(pre + "input_mix_weight_up.weight");
        if (wn.empty() || wd.empty() || wu.empty()) return false;
        std::vector<float> n(H, H + DH);
        rmsnorm_1w(n.data(), 1, DH, D, wn.data());
        std::vector<float> dr(BAJO), d(BAJO), u(DH);
        producto(n.data(), 1, DH, wd, BAJO, dr.data());
        for (int j = 0; j < BAJO; ++j) d[j] = silu(dr[j] / HC);
        producto(d.data(), 1, BAJO, wu, DH, u.data());
        const size_t BDH = static_cast<size_t>(B) * DH;
        std::vector<float> gn(BDH), gu(BDH), t(BDH), gd(static_cast<size_t>(B) * BAJO);
        for (int b = 0; b < B; ++b)
            for (int s = 0; s < HC; ++s)
                for (int i = 0; i < D; ++i) {
                    const int k = s * D + i;
                    const float su = sigm(u[k]), g = gx[static_cast<size_t>(b) * D + i];
                    gn[static_cast<size_t>(b) * DH + k] = g * su / HC, gu[static_cast<size_t>(b) * DH + k] = g * n[k] / HC * su * (1.f - su);
                }
        producto_t(B, gu.data(), wu, DH, BAJO, gd.data());
        for (int b = 0; b < B; ++b)
            for (int j = 0; j < BAJO; ++j) gd[static_cast<size_t>(b) * BAJO + j] *= dsilu(dr[j] / HC) / HC;
        producto_t(B, gd.data(), wd, BAJO, DH, t.data());
        sumar_a(gn, t);
        if (ginj) {
            const auto wi = cargar_bf(pre + "block_inject_weight.weight");
            if (wi.empty()) return false;
            float g[HC];
            producto(n.data(), 1, DH, wi, HC, g);
            std::vector<float> gg(static_cast<size_t>(B) * HC);
            for (int b = 0; b < B; ++b)
                for (int s = 0; s < HC; ++s) {
                    const float sg = sigm(g[s] / HC);
                    gg[static_cast<size_t>(b) * HC + s] = ginj[static_cast<size_t>(b) * HC + s] * 2.f * sg * (1.f - sg) / HC;
                }
            producto_t(B, gg.data(), wi, HC, DH, t.data());
            sumar_a(gn, t);
        }
        for (int b = 0; b < B; ++b)
            for (int s = 0; s < HC; ++s) rmsnorm_atras(H + s * D, &gn[static_cast<size_t>(b) * DH + s * D], &wn[s * D], D, gH + static_cast<size_t>(b) * DH + s * D);
        return true;
    }

    // Gated DeltaNet hacia atrás (última fila; las memorias de antes del token son constantes): gy (B × D) → gx (B × D)
    bool lineal_atras(int B, int l, const std::string& pre, const float* gy, float* gx) {
        const CintaCapa& C = cinta_capas_[l];
        if (memoria[l] != 0 || aj_beta * aj_beta_capa[l] != 1.f || !aj_beta_token.empty() || aj_alfa * aj_alfa_capa[l] != 1.f || C.S0.empty()) return false;
        constexpr int NV = LV * LVD;
        std::vector<float> gon(static_cast<size_t>(B) * NV);
        if (!producto_t(B, gy, pre + "out_proj.weight", D, NV, gon.data())) return false;
        const auto cw = cargar(pre + "conv1d.weight"), alog = cargar(pre + "A_log"), dtb = cargar(pre + "dt_bias"), nw = cargar(pre + "norm.weight");
        if (cw.empty() || alog.empty() || dtb.empty() || nw.empty()) return false;
        std::vector<char> activo(B);
        for (int b = 0; b < B; ++b) activo[b] = hay(gy + static_cast<size_t>(b) * D, D);
        std::vector<float> act(LQKV), gc(static_cast<size_t>(B) * LQKV, 0.f), gz(static_cast<size_t>(B) * NV, 0.f), ga(static_cast<size_t>(B) * LV, 0.f),
            gb(static_cast<size_t>(B) * LV, 0.f);
        for (int c = 0; c < LQKV; ++c) act[c] = silu(C.c[c]);
        const double c0 = ahora();
        para(LK, [&](int k0, int k1) {
            std::vector<double> qh(LKD), kh(LKD), gqh(static_cast<size_t>(B) * LKD), gkh(static_cast<size_t>(B) * LKD), go(LVD), gkm(LVD), km(LVD), e(LVD);
            for (int hk = k0; hk < k1; ++hk) {
                const float *qr = &act[hk * LKD], *kr = &act[LK * LKD + hk * LKD];
                double sq = 0, sk = 0;
                for (int i = 0; i < LKD; ++i) sq += static_cast<double>(qr[i]) * qr[i], sk += static_cast<double>(kr[i]) * kr[i];
                const double rq = 1.0 / std::sqrt(static_cast<double>(static_cast<float>(sq) + 1e-6f)), rk = 1.0 / std::sqrt(static_cast<double>(static_cast<float>(sk) + 1e-6f));
                const double s128 = 1.0 / std::sqrt(static_cast<double>(LKD));
                double kq = 0;
                for (int i = 0; i < LKD; ++i) qh[i] = qr[i] * rq * s128, kh[i] = kr[i] * rk, kq += qh[i] * kh[i];
                std::fill(gqh.begin(), gqh.end(), 0.0), std::fill(gkh.begin(), gkh.end(), 0.0);
                for (int h = 2 * hk; h < 2 * hk + 2; ++h) {
                    const float *o = &C.o[static_cast<size_t>(h) * LVD], *zz = &C.z[static_cast<size_t>(h) * LVD];
                    double so = 0;
                    for (int j = 0; j < LVD; ++j) so += static_cast<double>(o[j]) * o[j];
                    const double r = 1.0 / std::sqrt(static_cast<double>(static_cast<float>(so / LVD) + EPS));
                    // memoria (lo que no depende del canal): S' = dec·S0; km = S'ᵀk̂; e = v − km
                    const double beta = sigm(C.b[h]), gd = -ng::mates::exp(static_cast<double>(alog[h])) * softplus(C.a[h] + dtb[h]), dec = ng::mates::exp(gd);
                    const double dga = -ng::mates::exp(static_cast<double>(alog[h])) * sigm(C.a[h] + dtb[h]);
                    const float* S0 = &C.S0[static_cast<size_t>(h) * LKD * LVD];
                    const float* v = &act[2 * LK * LKD + h * LVD];
                    std::fill(km.begin(), km.end(), 0.0);
                    for (int i = 0; i < LKD; ++i)
                        for (int j = 0; j < LVD; ++j) km[j] += dec * S0[static_cast<size_t>(i) * LVD + j] * kh[i];
                    for (int j = 0; j < LVD; ++j) e[j] = v[j] - km[j];
                    for (int b = 0; b < B; ++b) {
                        if (!activo[b]) continue;
                        // norma con puerta: on = nw·(o·r)·σ(z)
                        const float* gn = &gon[static_cast<size_t>(b) * NV + static_cast<size_t>(h) * LVD];
                        double ao = 0;
                        for (int j = 0; j < LVD; ++j) {
                            const double sz = sigm(zz[j]);
                            gz[static_cast<size_t>(b) * NV + static_cast<size_t>(h) * LVD + j] = static_cast<float>(gn[j] * nw[j] * o[j] * r * sz * (1 - sz));
                            go[j] = gn[j] * nw[j] * sz, ao += go[j] * o[j];
                        }
                        for (int j = 0; j < LVD; ++j) go[j] = r * go[j] - r * r * r * ao / LVD * o[j];
                        // o = (S' + k̂δᵀ)ᵀq̂, δ = βe
                        double dg = 0, gbeta = 0;
                        for (int j = 0; j < LVD; ++j) dg += beta * e[j] * go[j];
                        float* gcb = &gc[static_cast<size_t>(b) * LQKV];
                        for (int j = 0; j < LVD; ++j) {
                            const double gdel = go[j] * kq;
                            gbeta += gdel * e[j];
                            gcb[2 * LK * LKD + h * LVD + j] += static_cast<float>(beta * gdel);  // ∂/∂v
                            gkm[j] = -beta * gdel;
                        }
                        double* gq = &gqh[static_cast<size_t>(b) * LKD];
                        double* gk = &gkh[static_cast<size_t>(b) * LKD];
                        double gdec = 0;
                        for (int i = 0; i < LKD; ++i) {
                            double a1 = 0, a2 = 0;
                            const float* Si = S0 + static_cast<size_t>(i) * LVD;
                            for (int j = 0; j < LVD; ++j) a1 += Si[j] * go[j], a2 += Si[j] * gkm[j];
                            gq[i] += dec * a1 + kh[i] * dg;
                            gk[i] += qh[i] * dg + dec * a2;
                            gdec += qh[i] * a1 + kh[i] * a2;
                        }
                        ga[static_cast<size_t>(b) * LV + h] = static_cast<float>(gdec * dec * dga);  // g = −e^{A}·softplus(a + dt)
                        gb[static_cast<size_t>(b) * LV + h] = static_cast<float>(gbeta * beta * (1 - beta));
                    }
                }
                // normas L2 de q (con 1/√128) y k
                for (int b = 0; b < B; ++b) {
                    if (!activo[b]) continue;
                    const double* gq = &gqh[static_cast<size_t>(b) * LKD];
                    const double* gk = &gkh[static_cast<size_t>(b) * LKD];
                    double pq = 0, pk = 0;
                    for (int i = 0; i < LKD; ++i) pq += qr[i] * gq[i], pk += kr[i] * gk[i];
                    float* gcb = &gc[static_cast<size_t>(b) * LQKV];
                    for (int i = 0; i < LKD; ++i) {
                        gcb[hk * LKD + i] += static_cast<float>(s128 * (rq * gq[i] - rq * rq * rq * qr[i] * pq));
                        gcb[LK * LKD + hk * LKD + i] += static_cast<float>(rk * gk[i] - rk * rk * rk * kr[i] * pk);
                    }
                }
            }
        });
        // silu y la convolución (el token actual entra con el último coeficiente)
        for (int b = 0; b < B; ++b)
            for (int c = 0; c < LQKV; ++c) gc[static_cast<size_t>(b) * LQKV + c] *= dsilu(C.c[c]) * cw[c * 4 + 3];
        med.s_calc += ahora() - c0;
        std::vector<float> t(static_cast<size_t>(B) * D), gxv(static_cast<size_t>(B) * D);
        if (!producto_t(B, gc.data(), pre + "in_proj_qkv.weight", LQKV, D, gx)) return false;
        std::copy_n(gx, gxv.size(), gxv.begin());
        if (!producto_t(B, gz.data(), pre + "in_proj_z.weight", NV, D, t.data())) return false;
        sumar_a(gxv, t);
        if (!producto_t(B, ga.data(), pre + "in_proj_a.weight", LV, D, t.data())) return false;
        sumar_a(gxv, t);
        if (!producto_t(B, gb.data(), pre + "in_proj_b.weight", LV, D, t.data())) return false;
        sumar_a(gxv, t);
        std::copy(gxv.begin(), gxv.end(), gx);
        return true;
    }

    // atención completa hacia atrás (última fila; las claves y valores de antes son constantes): gy (B × D) → gx (B × D)
    bool atencion_atras(int B, Estado& E, int l, const std::string& pre, const float* gy, float* gx) {
        const CintaCapa& C = cinta_capas_[l];
        if (C.qp.empty() || kv_posiciones(E, l) < static_cast<size_t>(C.P)) return false;  // docs/100
        constexpr int NO = NQ * HD;
        std::vector<float> go(static_cast<size_t>(B) * NO);
        if (!producto_t(B, gy, pre + "o_proj.weight", D, NO, go.data())) return false;
        const auto qn = cargar(pre + "q_norm.weight"), kn = cargar(pre + "k_norm.weight");
        if (qn.empty() || kn.empty()) return false;
        const int P = C.P;
        float invf[ROT / 2];
        for (int i = 0; i < ROT / 2; ++i) invf[i] = static_cast<float>(1.0 / ng::mates::pow(TETA, 2.0 * i / ROT));
        auto rope_t = [&](float* r, int pos) {  // la rotación traspuesta (ángulo opuesto)
            if (rope_toroide) { ng::toroide::girar(r, -static_cast<int64_t>(pos)); return; }  // docs/99: −p = giro opuesto exacto
            for (int i = 0; i < ROT / 2; ++i) {
                float c, s; if (rope_exacto) giro_exacto(pos, i, c, s); else { const float f = static_cast<float>(pos) * invf[i]; c = ng::mates::cos(f), s = ng::mates::sin(f); }  // docs/91
                const float a = r[i], b = r[i + ROT / 2];
                r[i] = a * c + b * s, r[i + ROT / 2] = b * c - a * s;
            }
        };
        std::vector<float> gqg(static_cast<size_t>(B) * NO * 2, 0.f), gkp(static_cast<size_t>(B) * NKV * HD, 0.f), gv(static_cast<size_t>(B) * NKV * HD, 0.f),
            gk(static_cast<size_t>(B) * NKV * HD, 0.f);
        const double c0 = ahora();
        std::vector<float> gop(HD), gq(HD), gr(HD);
        std::vector<double> gp(P);
        std::vector<float> kf, vf;  // docs/100: con --kv8, K y V reconstruidas en float
        const float *Kc = nullptr, *Vc = nullptr;
        kv_float(E, l, kf, vf, Kc, Vc);
        for (int b = 0; b < B; ++b) {
            if (!hay(gy + static_cast<size_t>(b) * D, D)) continue;
            const float* gob = &go[static_cast<size_t>(b) * NO];
            float* gqgb = &gqg[static_cast<size_t>(b) * NO * 2];
            float* gkpb = &gkp[static_cast<size_t>(b) * NKV * HD];
            float* gvb = &gv[static_cast<size_t>(b) * NKV * HD];
            for (int h = 0; h < NQ; ++h) {
                const int kv = h / (NQ / NKV);
                const size_t o = static_cast<size_t>(h) * HD;
                for (int i = 0; i < HD; ++i) {
                    const float sg = sigm(C.gate[o + i]);
                    gop[i] = gob[o + i] * sg;
                    gqgb[static_cast<size_t>(h) * 2 * HD + HD + i] = gob[o + i] * C.opre[o + i] * sg * (1.f - sg);
                }
                const float* p = &C.p[static_cast<size_t>(h) * P];
                double m = 0;
                for (int j = 0; j < P; ++j) {
                    const float* vv = Vc + (static_cast<size_t>(j) * NKV + kv) * HD;
                    double s = 0;
                    for (int i = 0; i < HD; ++i) s += static_cast<double>(gop[i]) * vv[i];
                    gp[j] = s, m += p[j] * s;
                }
                std::fill(gq.begin(), gq.end(), 0.f);
                for (int j = 0; j < P; ++j) {
                    const float gs = static_cast<float>(p[j] * (gp[j] - m) / 16.0);
                    const float* kk = Kc + (static_cast<size_t>(j) * NKV + kv) * HD;
                    for (int i = 0; i < HD; ++i) gq[i] += gs * kk[i];
                    if (j == P - 1)
                        for (int i = 0; i < HD; ++i) gkpb[kv * HD + i] += gs * C.qp[o + i];
                }
                for (int i = 0; i < HD; ++i) gvb[kv * HD + i] += p[P - 1] * gop[i];
                rope_t(gq.data(), C.pos);
                std::fill(gr.begin(), gr.end(), 0.f);
                rmsnorm_atras(&C.qr[o], gq.data(), qn.data(), HD, gr.data());
                std::copy_n(gr.data(), HD, &gqgb[static_cast<size_t>(h) * 2 * HD]);
            }
            for (int kv = 0; kv < NKV; ++kv) {
                rope_t(&gkpb[kv * HD], C.pos);
                rmsnorm_atras(&C.kr[kv * HD], &gkpb[kv * HD], kn.data(), HD, &gk[static_cast<size_t>(b) * NKV * HD + kv * HD]);
            }
        }
        med.s_calc += ahora() - c0;
        std::vector<float> t(static_cast<size_t>(B) * D), gxv(static_cast<size_t>(B) * D);
        if (!producto_t(B, gqg.data(), pre + "q_proj.weight", NO * 2, D, gxv.data())) return false;
        if (!producto_t(B, gk.data(), pre + "k_proj.weight", NKV * HD, D, t.data())) return false;
        sumar_a(gxv, t);
        if (!producto_t(B, gv.data(), pre + "v_proj.weight", NKV * HD, D, t.data())) return false;
        sumar_a(gxv, t);
        std::copy(gxv.begin(), gxv.end(), gx);
        return true;
    }

    // MoE hacia atrás (última fila; la elección de los 8 fija, sus pesos derivados): gy (B × D) → gx (B × D)
    bool moe_atras(int B, int l, const std::string& pre, const float* gy, float* gx) {
        const CintaCapa& C = cinta_capas_[l];
        if (C.lg.empty() || C.sh_o.empty()) return false;
        const size_t BD = static_cast<size_t>(B) * D;
        std::fill(gx, gx + BD, 0.f);
        std::vector<float> t(BD);
        auto sumar_gx = [&](const std::vector<float>& v) {
            for (size_t i = 0; i < BD; ++i) gx[i] += v[i];
        };
        // pesos de la ruta: w = softmax de los 8 logits elegidos (la renormalización de la referencia)
        std::vector<float> g256(static_cast<size_t>(B) * EXPERTOS, 0.f);
        for (int b = 0; b < B; ++b) {
            const float* g = gy + static_cast<size_t>(b) * D;
            double gw[ACTIVOS], m = 0;
            for (int j = 0; j < ACTIVOS; ++j) {
                double s = 0;
                for (int i = 0; i < D; ++i) s += static_cast<double>(g[i]) * C.sal[static_cast<size_t>(j) * D + i];
                gw[j] = s, m += C.wsel[j] * s;
            }
            for (int j = 0; j < ACTIVOS; ++j) g256[static_cast<size_t>(b) * EXPERTOS + C.sel[j]] = static_cast<float>(C.wsel[j] * (gw[j] - m));
        }
        if (!producto_t(B, g256.data(), pre + "gate.weight", EXPERTOS, D, t.data())) return false;
        sumar_gx(t);
        // los 8 expertos: sobre los 9 niveles empaquetados, o en float (fuente de expertos o .nexllm)
        const bool gir = fuente_expertos && girados;
        std::vector<float> Dgu, Ddn;
        if (gir) Dgu = q9::signos(q9::semilla(l, 0), D), Ddn = q9::signos(q9::semilla(l, 1), INTER);
        const bool empaquetado = gir && fuente_empaquetada && bits_expertos == 9;  // docs/61: 4 bits → en float
        std::vector<float> gu(empaquetado ? 0 : static_cast<size_t>(2) * INTER * D), dn(empaquetado ? 0 : static_cast<size_t>(D) * INTER), gs(BD),
            gh(static_cast<size_t>(B) * INTER), g2(static_cast<size_t>(B) * 2 * INTER), gxe(BD);
        const q9::Forma forma{};
        for (int j = 0; j < ACTIVOS; ++j) {
            const int e = C.sel[j];
            const double a = ahora();
            const uint8_t* reg = nullptr;
            if (empaquetado) {
                std::vector<const uint8_t*> regs;
                if (!fuente_empaquetada(l, e, 1, regs) || regs.size() != 1) return false;
                reg = regs[0];
            } else if (fuente_expertos) {
                if (!fuente_expertos(l, e, 1, gu.data(), dn.data())) return false;
            } else {
                const auto& tgu = nombre(pre + "experts.gate_up_proj");
                const auto& tdn = nombre(pre + "experts.down_proj");
                if (!de(tgu).filas(tgu, static_cast<uint64_t>(e) * 2 * INTER, 2 * INTER, gu.data())) return false;
                if (!de(tdn).filas(tdn, static_cast<uint64_t>(e) * D, D, dn.data())) return false;
            }
            med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
            for (size_t i = 0; i < BD; ++i) gs[i] = C.wsel[j] * gy[i];
            if (reg) producto_t_q9(B, reg + forma.bytes_gu(), D, INTER, gs.data(), gh.data());
            else producto_t(B, gs.data(), dn.data(), D, INTER, gh.data());
            const float* ghj = &C.gh[static_cast<size_t>(j) * 2 * INTER];
            for (int b = 0; b < B; ++b) {
                float* h = &gh[static_cast<size_t>(b) * INTER];
                if (gir) girar_t(h, INTER, Ddn.data());
                float* g = &g2[static_cast<size_t>(b) * 2 * INTER];
                for (int q = 0; q < INTER; ++q) {
                    const float ga = ghj[q], up = ghj[INTER + q];
                    g[q] = h[q] * up * dsilu(ga), g[INTER + q] = h[q] * silu(ga);
                }
            }
            if (reg) producto_t_q9(B, reg, 2 * INTER, D, g2.data(), gxe.data());
            else producto_t(B, g2.data(), gu.data(), 2 * INTER, D, gxe.data());
            if (gir)
                for (int b = 0; b < B; ++b) girar_t(&gxe[static_cast<size_t>(b) * D], D, Dgu.data());
            sumar_gx(gxe);
        }
        // experto compartido con su puerta
        {
            const float a = sigm(C.sh_sg);
            std::vector<float> gsg(B);
            for (int b = 0; b < B; ++b) {
                double ga = 0;
                for (int i = 0; i < D; ++i) ga += static_cast<double>(gy[static_cast<size_t>(b) * D + i]) * C.sh_o[i];
                gsg[b] = static_cast<float>(ga * a * (1 - a));
            }
            if (!producto_t(B, gsg.data(), pre + "shared_expert_gate.weight", 1, D, t.data())) return false;
            sumar_gx(t);
            for (size_t i = 0; i < BD; ++i) gs[i] = a * gy[i];
            if (!producto_t(B, gs.data(), pre + "shared_expert.down_proj.weight", D, INTER, gh.data())) return false;
            std::vector<float> gg(static_cast<size_t>(B) * INTER), gu2(static_cast<size_t>(B) * INTER);
            for (int b = 0; b < B; ++b)
                for (int q = 0; q < INTER; ++q) {
                    const size_t k = static_cast<size_t>(b) * INTER + q;
                    gg[k] = gh[k] * C.sh_u[q] * dsilu(C.sh_g[q]), gu2[k] = gh[k] * silu(C.sh_g[q]);
                }
            if (!producto_t(B, gg.data(), pre + "shared_expert.gate_proj.weight", INTER, D, t.data())) return false;
            sumar_gx(t);
            if (!producto_t(B, gu2.data(), pre + "shared_expert.up_proj.weight", INTER, D, t.data())) return false;
            sumar_gx(t);
        }
        return true;
    }

    // n-gramas (capa 1) hacia atrás: con gHd = ∂/∂H tras sumar los n-gramas (B × DH), SUMA a gH (B × DH) la parte que
    // pasa por ellos (la puerta mira H; las filas de n-gramas sólo dependen de los tokens)
    bool ple_atras(int B, const std::string& pre, const float* gHd, float* gH) {
        const auto& Pc = cinta_ple_;
        const auto nq = cargar(pre + "ple.norm_query.weight"), nc = cargar(pre + "ple.norm_conv.weight"), cw = cargar(pre + "ple.conv1d.weight");
        if (nq.empty() || nc.empty() || cw.empty() || Pc.s.empty()) return false;
        std::vector<float> qn(Pc.H);
        rmsnorm_1w(qn.data(), 1, DH, D, nq.data());
        std::vector<float> ggn(DH), ggv(DH), gq(D);
        for (int b = 0; b < B; ++b) {
            const float* gd = gHd + static_cast<size_t>(b) * DH;
            if (!hay(gd, DH)) continue;
            std::copy_n(gd, DH, ggv.begin());
            for (int c = 0; c < DH; ++c) ggn[c] = gd[c] * dsilu(Pc.s[c]) * cw[c * 4 + 3];
            for (int s = 0; s < HC; ++s) rmsnorm_atras(&Pc.gv[s * D], &ggn[s * D], &nc[s * D], D, &ggv[s * D]);
            for (int s = 0; s < HC; ++s) {
                double g = 0, ga = 0;
                for (int i = 0; i < D; ++i) g += static_cast<double>(Pc.key[s * D + i]) * qn[s * D + i], ga += static_cast<double>(ggv[s * D + i]) * Pc.val[i];
                g /= std::sqrt(static_cast<double>(D));
                const double sg = (g > 0) - (g < 0);
                const float gate = static_cast<float>(std::sqrt(std::max(std::fabs(g), 1e-6)) * sg);
                const double a = sigm(gate);
                const double gg = std::fabs(g) > 1e-6 ? ga * a * (1 - a) * 0.5 / std::sqrt(std::fabs(g)) : 0.0;
                for (int i = 0; i < D; ++i) gq[i] = static_cast<float>(gg * Pc.key[s * D + i] / std::sqrt(static_cast<double>(D)));
                rmsnorm_atras(&Pc.H[s * D], gq.data(), &nq[s * D], D, gH + static_cast<size_t>(b) * DH + s * D);
            }
        }
        return true;
    }

    // ============================================================================ docs/37: varias filas
    // Las mismas cuentas que las de una fila, con la cinta de cada fila; los productos por las matrices, con las W
    // filas a la vez (cada peso se lee una vez).

    // conexión «hiper» de W filas (Hs[w]: DH): con gx (W × D) y ginj (W × HC, o nullptr) SUMA su parte a gH (W × DH)
    bool hiper_atras_filas(int W, const std::string& pre, const std::vector<const float*>& Hs, const float* gx, const float* ginj, float* gH) {
        const auto wn = cargar(pre + "hc_norm.weight");
        const auto wd = cargar_bf(pre + "input_mix_weight_down.weight"), wu = cargar_bf(pre + "input_mix_weight_up.weight");
        if (wn.empty() || wd.empty() || wu.empty()) return false;
        const size_t BDH = static_cast<size_t>(W) * DH;
        std::vector<float> n(BDH);
        for (int w = 0; w < W; ++w) std::copy_n(Hs[w], DH, &n[static_cast<size_t>(w) * DH]);
        rmsnorm_1w(n.data(), W, DH, D, wn.data());
        std::vector<float> dr(static_cast<size_t>(W) * BAJO), d(dr.size()), u(BDH);
        producto(n.data(), W, DH, wd, BAJO, dr.data());
        for (size_t k = 0; k < dr.size(); ++k) d[k] = silu(dr[k] / HC);
        producto(d.data(), W, BAJO, wu, DH, u.data());
        std::vector<float> gn(BDH), gu(BDH), t(BDH), gd(dr.size());
        for (int w = 0; w < W; ++w)
            for (int s = 0; s < HC; ++s)
                for (int i = 0; i < D; ++i) {
                    const size_t k = static_cast<size_t>(w) * DH + s * D + i;
                    const float su = sigm(u[k]), g = gx[static_cast<size_t>(w) * D + i];
                    gn[k] = g * su / HC, gu[k] = g * n[k] / HC * su * (1.f - su);
                }
        producto_t(W, gu.data(), wu, DH, BAJO, gd.data());
        for (size_t k = 0; k < gd.size(); ++k) gd[k] *= dsilu(dr[k] / HC) / HC;
        producto_t(W, gd.data(), wd, BAJO, DH, t.data());
        sumar_a(gn, t);
        if (ginj) {
            const auto wi = cargar_bf(pre + "block_inject_weight.weight");
            if (wi.empty()) return false;
            std::vector<float> g(static_cast<size_t>(W) * HC), gg(g.size());
            producto(n.data(), W, DH, wi, HC, g.data());
            for (size_t k = 0; k < g.size(); ++k) {
                const float sg = sigm(g[k] / HC);
                gg[k] = ginj[k] * 2.f * sg * (1.f - sg) / HC;
            }
            producto_t(W, gg.data(), wi, HC, DH, t.data());
            sumar_a(gn, t);
        }
        for (int w = 0; w < W; ++w)
            for (int s = 0; s < HC; ++s)
                rmsnorm_atras(Hs[w] + s * D, &gn[static_cast<size_t>(w) * DH + s * D], &wn[s * D], D, gH + static_cast<size_t>(w) * DH + s * D);
        return true;
    }

    // MoE de W filas (cada una con su ruta fija y sus pesos derivados): gy (W × D) → gx (W × D). Cada experto que
    // aparece en la ventana se lee una vez y se multiplica por las filas que lo eligieron.
    bool moe_atras_filas(int W, int l, const std::string& pre, const float* gy, float* gx) {
        const size_t BD = static_cast<size_t>(W) * D;
        std::fill(gx, gx + BD, 0.f);
        std::vector<float> t(BD), g256(static_cast<size_t>(W) * EXPERTOS, 0.f);
        std::map<int, std::vector<std::pair<int, int>>> por_experto;  // experto → (fila, puesto)
        for (int w = 0; w < W; ++w) {
            const CintaCapa& C = cintaW_[w].capas[l];
            if (C.lg.empty() || C.sh_o.empty()) return false;
            const float* g = gy + static_cast<size_t>(w) * D;
            double gw[ACTIVOS], m = 0;
            for (int j = 0; j < ACTIVOS; ++j) {
                double s = 0;
                for (int i = 0; i < D; ++i) s += static_cast<double>(g[i]) * C.sal[static_cast<size_t>(j) * D + i];
                gw[j] = s, m += C.wsel[j] * s;
            }
            for (int j = 0; j < ACTIVOS; ++j) {
                g256[static_cast<size_t>(w) * EXPERTOS + C.sel[j]] = static_cast<float>(C.wsel[j] * (gw[j] - m));
                por_experto[C.sel[j]].push_back({w, j});
            }
        }
        if (al_enrutador_atras) al_enrutador_atras(l, g256);
        if (!producto_t(W, g256.data(), pre + "gate.weight", EXPERTOS, D, t.data())) return false;
        for (size_t i = 0; i < BD; ++i) gx[i] += t[i];
        const bool gir = fuente_expertos && girados;
        std::vector<float> Dgu, Ddn;
        if (gir) Dgu = q9::signos(q9::semilla(l, 0), D), Ddn = q9::signos(q9::semilla(l, 1), INTER);
        const bool empaquetado = gir && fuente_empaquetada && bits_expertos == 9;  // docs/61: 4 bits → en float
        std::vector<float> gu(empaquetado ? 0 : static_cast<size_t>(2) * INTER * D), dn(empaquetado ? 0 : static_cast<size_t>(D) * INTER);
        const q9::Forma forma{};
        for (const auto& [e, filas] : por_experto) {
            const int B = static_cast<int>(filas.size());
            const double a = ahora();
            const uint8_t* reg = nullptr;
            if (empaquetado) {
                std::vector<const uint8_t*> regs;
                if (!fuente_empaquetada(l, e, 1, regs) || regs.size() != 1) return false;
                reg = regs[0];
            } else if (fuente_expertos) {
                if (!fuente_expertos(l, e, 1, gu.data(), dn.data())) return false;
            } else {
                const auto& tgu = nombre(pre + "experts.gate_up_proj");
                const auto& tdn = nombre(pre + "experts.down_proj");
                if (!de(tgu).filas(tgu, static_cast<uint64_t>(e) * 2 * INTER, 2 * INTER, gu.data())) return false;
                if (!de(tdn).filas(tdn, static_cast<uint64_t>(e) * D, D, dn.data())) return false;
            }
            med.s_leer += ahora() - a, med.s_expertos += ahora() - a;
            std::vector<float> gs(static_cast<size_t>(B) * D), gh(static_cast<size_t>(B) * INTER), g2(static_cast<size_t>(B) * 2 * INTER), gxe(static_cast<size_t>(B) * D);
            for (int k = 0; k < B; ++k) {
                const auto [w, j] = filas[k];
                const float ws = cintaW_[w].capas[l].wsel[j];
                for (int i = 0; i < D; ++i) gs[static_cast<size_t>(k) * D + i] = ws * gy[static_cast<size_t>(w) * D + i];
            }
            if (reg) producto_t_q9(B, reg + forma.bytes_gu(), D, INTER, gs.data(), gh.data());
            else producto_t(B, gs.data(), dn.data(), D, INTER, gh.data());
            for (int k = 0; k < B; ++k) {
                const auto [w, j] = filas[k];
                float* h = &gh[static_cast<size_t>(k) * INTER];
                if (gir) girar_t(h, INTER, Ddn.data());
                const float* ghj = &cintaW_[w].capas[l].gh[static_cast<size_t>(j) * 2 * INTER];
                float* g = &g2[static_cast<size_t>(k) * 2 * INTER];
                for (int q = 0; q < INTER; ++q) {
                    const float ga = ghj[q], up = ghj[INTER + q];
                    g[q] = h[q] * up * dsilu(ga), g[INTER + q] = h[q] * silu(ga);
                }
            }
            if (reg) producto_t_q9(B, reg, 2 * INTER, D, g2.data(), gxe.data());
            else producto_t(B, g2.data(), gu.data(), 2 * INTER, D, gxe.data());
            for (int k = 0; k < B; ++k) {
                float* v = &gxe[static_cast<size_t>(k) * D];
                if (gir) girar_t(v, D, Dgu.data());
                float* o = gx + static_cast<size_t>(filas[k].first) * D;
                for (int i = 0; i < D; ++i) o[i] += v[i];
            }
        }
        // experto compartido con su puerta
        std::vector<float> gsg(W), gs(BD), gh(static_cast<size_t>(W) * INTER), gg(gh.size()), gu2(gh.size());
        for (int w = 0; w < W; ++w) {
            const CintaCapa& C = cintaW_[w].capas[l];
            const float a = sigm(C.sh_sg);
            double ga = 0;
            for (int i = 0; i < D; ++i) ga += static_cast<double>(gy[static_cast<size_t>(w) * D + i]) * C.sh_o[i];
            gsg[w] = static_cast<float>(ga * a * (1 - a));
            for (int i = 0; i < D; ++i) gs[static_cast<size_t>(w) * D + i] = a * gy[static_cast<size_t>(w) * D + i];
        }
        if (!producto_t(W, gsg.data(), pre + "shared_expert_gate.weight", 1, D, t.data())) return false;
        for (size_t i = 0; i < BD; ++i) gx[i] += t[i];
        if (!producto_t(W, gs.data(), pre + "shared_expert.down_proj.weight", D, INTER, gh.data())) return false;
        for (int w = 0; w < W; ++w) {
            const CintaCapa& C = cintaW_[w].capas[l];
            for (int q = 0; q < INTER; ++q) {
                const size_t k = static_cast<size_t>(w) * INTER + q;
                gg[k] = gh[k] * C.sh_u[q] * dsilu(C.sh_g[q]), gu2[k] = gh[k] * silu(C.sh_g[q]);
            }
        }
        if (!producto_t(W, gg.data(), pre + "shared_expert.gate_proj.weight", INTER, D, t.data())) return false;
        for (size_t i = 0; i < BD; ++i) gx[i] += t[i];
        if (!producto_t(W, gu2.data(), pre + "shared_expert.up_proj.weight", INTER, D, t.data())) return false;
        for (size_t i = 0; i < BD; ++i) gx[i] += t[i];
        return true;
    }

    // atención de W filas: la consulta de cada fila hacia atrás como en atencion_atras, y además las claves y valores
    // de las filas de la ventana reciben lo de todas las consultas posteriores: gy (W × D) → gx (W × D)
    bool atencion_atras_filas(int W, Estado& E, int l, const std::string& pre, const float* gy, float* gx) {
        constexpr int NO = NQ * HD;
        for (int w = 0; w < W; ++w) {
            const CintaCapa& C = cintaW_[w].capas[l];
            if (C.qp.empty() || kv_posiciones(E, l) < static_cast<size_t>(C.P)) return false;  // docs/100
        }
        std::vector<float> go(static_cast<size_t>(W) * NO);
        if (!producto_t(W, gy, pre + "o_proj.weight", D, NO, go.data())) return false;
        const auto qn = cargar(pre + "q_norm.weight"), kn = cargar(pre + "k_norm.weight");
        if (qn.empty() || kn.empty()) return false;
        float invf[ROT / 2];
        for (int i = 0; i < ROT / 2; ++i) invf[i] = static_cast<float>(1.0 / ng::mates::pow(TETA, 2.0 * i / ROT));
        auto rope_t = [&](float* r, int pos) {
            if (rope_toroide) { ng::toroide::girar(r, -static_cast<int64_t>(pos)); return; }  // docs/99
            for (int i = 0; i < ROT / 2; ++i) {
                float c, s; if (rope_exacto) giro_exacto(pos, i, c, s); else { const float f = static_cast<float>(pos) * invf[i]; c = ng::mates::cos(f), s = ng::mates::sin(f); }  // docs/91
                const float a = r[i], b = r[i + ROT / 2];
                r[i] = a * c + b * s, r[i + ROT / 2] = b * c - a * s;
            }
        };
        const int pos0 = cintaW_[0].capas[l].pos;
        const size_t KV = static_cast<size_t>(NKV) * HD;
        std::vector<float> gqg(static_cast<size_t>(W) * NO * 2, 0.f), gkp(static_cast<size_t>(W) * KV, 0.f), gv(gkp.size(), 0.f), gk(gkp.size(), 0.f);
        std::vector<float> kf, vf;  // docs/100
        const float *Kc = nullptr, *Vc = nullptr;
        kv_float(E, l, kf, vf, Kc, Vc);
        const double c0 = ahora();
        para(NKV, [&](int k0, int k1) {  // cada grupo de claves con sus cabezas de consulta (sin carreras)
            std::vector<float> gop(HD), gq(HD), gr(HD);
            std::vector<double> gp;
            for (int kv = k0; kv < k1; ++kv) {
                for (int h = kv * (NQ / NKV); h < (kv + 1) * (NQ / NKV); ++h)
                    for (int w = 0; w < W; ++w) {
                        if (!hay(gy + static_cast<size_t>(w) * D, D)) continue;
                        const CintaCapa& C = cintaW_[w].capas[l];
                        const int P = C.P;
                        const size_t o = static_cast<size_t>(h) * HD;
                        const float* gob = &go[static_cast<size_t>(w) * NO];
                        float* gqgb = &gqg[static_cast<size_t>(w) * NO * 2];
                        for (int i = 0; i < HD; ++i) {
                            const float sg = sigm(C.gate[o + i]);
                            gop[i] = gob[o + i] * sg;
                            gqgb[static_cast<size_t>(h) * 2 * HD + HD + i] = gob[o + i] * C.opre[o + i] * sg * (1.f - sg);
                        }
                        const float* p = &C.p[static_cast<size_t>(h) * P];
                        gp.assign(P, 0.0);
                        double m = 0;
                        for (int j = 0; j < P; ++j) {
                            const float* vv = Vc + (static_cast<size_t>(j) * NKV + kv) * HD;
                            double s = 0;
                            for (int i = 0; i < HD; ++i) s += static_cast<double>(gop[i]) * vv[i];
                            gp[j] = s, m += p[j] * s;
                        }
                        std::fill(gq.begin(), gq.end(), 0.f);
                        for (int j = 0; j < P; ++j) {
                            const float gs = static_cast<float>(p[j] * (gp[j] - m) / 16.0);
                            const float* kk = Kc + (static_cast<size_t>(j) * NKV + kv) * HD;
                            for (int i = 0; i < HD; ++i) gq[i] += gs * kk[i];
                            if (j >= pos0) {  // la clave y el valor de una fila de la ventana
                                const size_t u = static_cast<size_t>(j - pos0) * KV + static_cast<size_t>(kv) * HD;
                                for (int i = 0; i < HD; ++i) gkp[u + i] += gs * C.qp[o + i], gv[u + i] += p[j] * gop[i];
                            }
                        }
                        rope_t(gq.data(), C.pos);
                        std::fill(gr.begin(), gr.end(), 0.f);
                        rmsnorm_atras(&C.qr[o], gq.data(), qn.data(), HD, gr.data());
                        std::copy_n(gr.data(), HD, &gqgb[static_cast<size_t>(h) * 2 * HD]);
                    }
                for (int u = 0; u < W; ++u) {  // las claves de las filas: RoPE y norma hacia atrás
                    const CintaCapa& Cu = cintaW_[u].capas[l];
                    float* g = &gkp[static_cast<size_t>(u) * KV + static_cast<size_t>(kv) * HD];
                    rope_t(g, Cu.pos);
                    rmsnorm_atras(&Cu.kr[static_cast<size_t>(kv) * HD], g, kn.data(), HD, &gk[static_cast<size_t>(u) * KV + static_cast<size_t>(kv) * HD]);
                }
            }
        });
        med.s_calc += ahora() - c0;
        std::vector<float> t(static_cast<size_t>(W) * D);
        if (!producto_t(W, gqg.data(), pre + "q_proj.weight", NO * 2, D, gx)) return false;
        if (!producto_t(W, gk.data(), pre + "k_proj.weight", NKV * HD, D, t.data())) return false;
        for (size_t i = 0; i < t.size(); ++i) gx[i] += t[i];
        if (!producto_t(W, gv.data(), pre + "v_proj.weight", NKV * HD, D, t.data())) return false;
        for (size_t i = 0; i < t.size(); ++i) gx[i] += t[i];
        return true;
    }

    // Gated DeltaNet de W filas, en el tiempo: las memorias de la ventana se recalculan desde S_ini_ (la de antes de
    // la primera fila) y el gradiente de la memoria pasa de cada fila a la anterior; luego normas, silu y la
    // convolución causal de 4 entre filas: gy (W × D) → gx (W × D)
    bool lineal_atras_filas(int W, int l, const std::string& pre, const float* gy, float* gx) {
        if (memoria[l] != 0 || aj_beta * aj_beta_capa[l] != 1.f || !aj_beta_token.empty() || aj_alfa * aj_alfa_capa[l] != 1.f) return false;
        if (static_cast<int>(S_ini_.size()) != CAPAS || S_ini_[l].empty()) return false;
        constexpr int NV = LV * LVD;
        constexpr size_t SS = static_cast<size_t>(LKD) * LVD;
        std::vector<float> gon(static_cast<size_t>(W) * NV);
        if (al_lineal_atras) al_lineal_atras(l, 2, gy, W, D);
        if (!producto_t(W, gy, pre + "out_proj.weight", D, NV, gon.data())) return false;
        const auto cw = cargar(pre + "conv1d.weight"), alog = cargar(pre + "A_log"), dtb = cargar(pre + "dt_bias"), nw = cargar(pre + "norm.weight");
        if (cw.empty() || alog.empty() || dtb.empty() || nw.empty()) return false;
        std::vector<float> act(static_cast<size_t>(W) * LQKV);
        for (int w = 0; w < W; ++w) {
            const CintaCapa& C = cintaW_[w].capas[l];
            if (C.c.size() != static_cast<size_t>(LQKV) || C.o.empty()) return false;
            for (int c = 0; c < LQKV; ++c) act[static_cast<size_t>(w) * LQKV + c] = silu(C.c[c]);
        }
        std::vector<float> gc(static_cast<size_t>(W) * LQKV, 0.f), gz(static_cast<size_t>(W) * NV, 0.f), ga(static_cast<size_t>(W) * LV, 0.f), gb(ga.size(), 0.f);
        const double c0 = ahora();
        const double s128 = 1.0 / std::sqrt(static_cast<double>(LKD));
        para(LK, [&](int k0, int k1) {
            std::vector<double> qh(static_cast<size_t>(W) * LKD), kh(qh.size()), rq(W), rk(W), gqh(qh.size()), gkh(qh.size());
            std::vector<double> Sb(static_cast<size_t>(W) * SS), S(SS), gS(SS), go(LVD), km(LVD), e(LVD), del(LVD), gdel(LVD), gkm(LVD);
            for (int hk = k0; hk < k1; ++hk) {
                for (int w = 0; w < W; ++w) {
                    const float *qr = &act[static_cast<size_t>(w) * LQKV + hk * LKD], *kr = &act[static_cast<size_t>(w) * LQKV + LK * LKD + hk * LKD];
                    double sq = 0, sk = 0;
                    for (int i = 0; i < LKD; ++i) sq += static_cast<double>(qr[i]) * qr[i], sk += static_cast<double>(kr[i]) * kr[i];
                    rq[w] = 1.0 / std::sqrt(static_cast<double>(static_cast<float>(sq) + 1e-6f)), rk[w] = 1.0 / std::sqrt(static_cast<double>(static_cast<float>(sk) + 1e-6f));
                    for (int i = 0; i < LKD; ++i) qh[static_cast<size_t>(w) * LKD + i] = qr[i] * rq[w] * s128, kh[static_cast<size_t>(w) * LKD + i] = kr[i] * rk[w];
                }
                std::fill(gqh.begin(), gqh.end(), 0.0), std::fill(gkh.begin(), gkh.end(), 0.0);
                for (int h = 2 * hk; h < 2 * hk + 2; ++h) {
                    const double A = ng::mates::exp(static_cast<double>(alog[h]));
                    auto beta_de = [&](int w) { return static_cast<double>(sigm(cintaW_[w].capas[l].b[h])); };
                    auto dec_de = [&](int w) { return ng::mates::exp(-A * softplus(cintaW_[w].capas[l].a[h] + dtb[h])); };
                    // hacia delante: las memorias antes de cada fila
                    const float* S0 = &S_ini_[l][static_cast<size_t>(h) * SS];
                    for (size_t i = 0; i < SS; ++i) S[i] = S0[i];
                    for (int w = 0; w < W; ++w) {
                        std::copy(S.begin(), S.end(), Sb.begin() + static_cast<size_t>(w) * SS);
                        const double beta = beta_de(w), dec = dec_de(w);
                        const float* v = &act[static_cast<size_t>(w) * LQKV + 2 * LK * LKD + h * LVD];
                        const double* k = &kh[static_cast<size_t>(w) * LKD];
                        std::fill(km.begin(), km.end(), 0.0);
                        for (int i = 0; i < LKD; ++i)
                            for (int j = 0; j < LVD; ++j) km[j] += dec * S[static_cast<size_t>(i) * LVD + j] * k[i];
                        for (int j = 0; j < LVD; ++j) del[j] = beta * (v[j] - km[j]);
                        for (int i = 0; i < LKD; ++i)
                            for (int j = 0; j < LVD; ++j) S[static_cast<size_t>(i) * LVD + j] = dec * S[static_cast<size_t>(i) * LVD + j] + k[i] * del[j];
                    }
                    // hacia atrás en el tiempo
                    std::fill(gS.begin(), gS.end(), 0.0);
                    for (int w = W - 1; w >= 0; --w) {
                        const CintaCapa& C = cintaW_[w].capas[l];
                        const double beta = beta_de(w), dec = dec_de(w);
                        const double dga = -A * sigm(C.a[h] + dtb[h]);
                        const double* Sw = &Sb[static_cast<size_t>(w) * SS];
                        const double* q = &qh[static_cast<size_t>(w) * LKD];
                        const double* k = &kh[static_cast<size_t>(w) * LKD];
                        const float* v = &act[static_cast<size_t>(w) * LQKV + 2 * LK * LKD + h * LVD];
                        std::fill(km.begin(), km.end(), 0.0);
                        for (int i = 0; i < LKD; ++i)
                            for (int j = 0; j < LVD; ++j) km[j] += dec * Sw[static_cast<size_t>(i) * LVD + j] * k[i];
                        for (int j = 0; j < LVD; ++j) e[j] = v[j] - km[j], del[j] = beta * e[j];
                        // norma con puerta: on = nw·(o·r)·σ(z)
                        const float *o = &C.o[static_cast<size_t>(h) * LVD], *zz = &C.z[static_cast<size_t>(h) * LVD];
                        const float* gn = &gon[static_cast<size_t>(w) * NV + static_cast<size_t>(h) * LVD];
                        double so = 0, ao = 0;
                        for (int j = 0; j < LVD; ++j) so += static_cast<double>(o[j]) * o[j];
                        const double r = 1.0 / std::sqrt(static_cast<double>(static_cast<float>(so / LVD) + EPS));
                        for (int j = 0; j < LVD; ++j) {
                            const double sz = sigm(zz[j]);
                            gz[static_cast<size_t>(w) * NV + static_cast<size_t>(h) * LVD + j] = static_cast<float>(gn[j] * nw[j] * o[j] * r * sz * (1 - sz));
                            go[j] = gn[j] * nw[j] * sz, ao += go[j] * o[j];
                        }
                        for (int j = 0; j < LVD; ++j) go[j] = r * go[j] - r * r * r * ao / LVD * o[j];
                        // o = S_wᵀ q̂ con S_w = dec·Sb + k̂ δᵀ
                        double dg = 0;
                        for (int j = 0; j < LVD; ++j) dg += del[j] * go[j];
                        double* gq = &gqh[static_cast<size_t>(w) * LKD];
                        double* gk = &gkh[static_cast<size_t>(w) * LKD];
                        for (int i = 0; i < LKD; ++i) {
                            double a1 = 0;
                            const double* Si = Sw + static_cast<size_t>(i) * LVD;
                            for (int j = 0; j < LVD; ++j) a1 += Si[j] * go[j];
                            gq[i] += dec * a1 + k[i] * dg;
                        }
                        for (int i = 0; i < LKD; ++i)  // gS ← gS + q̂ goᵀ (el gradiente de S_w)
                            for (int j = 0; j < LVD; ++j) gS[static_cast<size_t>(i) * LVD + j] += q[i] * go[j];
                        // S_w = dec·Sb + k̂ δᵀ
                        std::fill(gdel.begin(), gdel.end(), 0.0);
                        double gdec = 0;
                        for (int i = 0; i < LKD; ++i) {
                            const double* gSi = &gS[static_cast<size_t>(i) * LVD];
                            const double* Si = Sw + static_cast<size_t>(i) * LVD;
                            double sd = 0;
                            for (int j = 0; j < LVD; ++j) gdel[j] += gSi[j] * k[i], sd += gSi[j] * del[j], gdec += gSi[j] * Si[j];
                            gk[i] += sd;
                        }
                        // δ = β(v − km), km = dec·Sbᵀk̂
                        double gbeta = 0;
                        float* gcw = &gc[static_cast<size_t>(w) * LQKV];
                        for (int j = 0; j < LVD; ++j) {
                            gbeta += gdel[j] * e[j];
                            gcw[2 * LK * LKD + h * LVD + j] += static_cast<float>(beta * gdel[j]);  // ∂/∂v
                            gkm[j] = -beta * gdel[j];
                        }
                        for (int j = 0; j < LVD; ++j) gdec += km[j] / (dec > 0 ? dec : 1) * gkm[j];
                        for (int i = 0; i < LKD; ++i) {
                            double* gSi = &gS[static_cast<size_t>(i) * LVD];
                            const double* Si = Sw + static_cast<size_t>(i) * LVD;
                            double a2 = 0;
                            for (int j = 0; j < LVD; ++j) a2 += Si[j] * gkm[j];
                            gk[i] += dec * a2;
                            for (int j = 0; j < LVD; ++j) gSi[j] = dec * gSi[j] + dec * k[i] * gkm[j];  // gradiente de Sb
                        }
                        ga[static_cast<size_t>(w) * LV + h] = static_cast<float>(gdec * dec * dga);
                        gb[static_cast<size_t>(w) * LV + h] = static_cast<float>(gbeta * beta * (1 - beta));
                    }
                }
                // normas L2 de q (con 1/√128) y k de cada fila
                for (int w = 0; w < W; ++w) {
                    const float *qr = &act[static_cast<size_t>(w) * LQKV + hk * LKD], *kr = &act[static_cast<size_t>(w) * LQKV + LK * LKD + hk * LKD];
                    const double* gq = &gqh[static_cast<size_t>(w) * LKD];
                    const double* gk = &gkh[static_cast<size_t>(w) * LKD];
                    double pq = 0, pk = 0;
                    for (int i = 0; i < LKD; ++i) pq += qr[i] * gq[i], pk += kr[i] * gk[i];
                    float* gcw = &gc[static_cast<size_t>(w) * LQKV];
                    const double a = rq[w], b = rk[w];
                    for (int i = 0; i < LKD; ++i) {
                        gcw[hk * LKD + i] += static_cast<float>(s128 * (a * gq[i] - a * a * a * qr[i] * pq));
                        gcw[LK * LKD + hk * LKD + i] += static_cast<float>(b * gk[i] - b * b * b * kr[i] * pk);
                    }
                }
            }
        });
        // silu; la convolución: la fila r entra en c de las filas r…r+3 con el coeficiente 3 − (t − r)
        for (int w = 0; w < W; ++w)
            for (int c = 0; c < LQKV; ++c) gc[static_cast<size_t>(w) * LQKV + c] *= dsilu(cintaW_[w].capas[l].c[c]);
        std::vector<float> gq(gc.size(), 0.f);
        for (int r = 0; r < W; ++r)
            for (int t = r; t < std::min(W, r + 4); ++t)
                for (int c = 0; c < LQKV; ++c) gq[static_cast<size_t>(r) * LQKV + c] += gc[static_cast<size_t>(t) * LQKV + c] * cw[c * 4 + 3 - (t - r)];
        med.s_calc += ahora() - c0;
        if (al_lineal_atras) al_lineal_atras(l, 0, gq.data(), W, LQKV), al_lineal_atras(l, 1, gz.data(), W, NV);
        std::vector<float> t(static_cast<size_t>(W) * D);
        if (!producto_t(W, gq.data(), pre + "in_proj_qkv.weight", LQKV, D, gx)) return false;
        if (!producto_t(W, gz.data(), pre + "in_proj_z.weight", NV, D, t.data())) return false;
        for (size_t i = 0; i < t.size(); ++i) gx[i] += t[i];
        if (!producto_t(W, ga.data(), pre + "in_proj_a.weight", LV, D, t.data())) return false;
        for (size_t i = 0; i < t.size(); ++i) gx[i] += t[i];
        if (!producto_t(W, gb.data(), pre + "in_proj_b.weight", LV, D, t.data())) return false;
        for (size_t i = 0; i < t.size(); ++i) gx[i] += t[i];
        return true;
    }

    // n-gramas (capa 1) de W filas: como ple_atras, y la convolución dilatada (t−9, t−6, t−3, t) entre filas.
    // SUMA a gH (W × DH) la parte que pasa por ellos
    bool ple_atras_filas(int W, const std::string& pre, const float* gHd, float* gH) {
        const auto nq = cargar(pre + "ple.norm_query.weight"), nc = cargar(pre + "ple.norm_conv.weight"), cw = cargar(pre + "ple.conv1d.weight");
        if (nq.empty() || nc.empty() || cw.empty()) return false;
        for (int w = 0; w < W; ++w)
            if (cintaW_[w].ple.s.empty() || cintaW_[w].ple.H.empty()) return false;
        const size_t BDH = static_cast<size_t>(W) * DH;
        std::vector<float> ggv(gHd, gHd + BDH), ggn(BDH, 0.f);
        for (int t = 0; t < W; ++t)
            for (int c = 0; c < DH; ++c) {
                const float gs = gHd[static_cast<size_t>(t) * DH + c] * dsilu(cintaW_[t].ple.s[c]);
                for (int j = 0; j < 4; ++j) {
                    const int r = t - 9 + 3 * j;
                    if (r >= 0) ggn[static_cast<size_t>(r) * DH + c] += gs * cw[c * 4 + j];
                }
            }
        std::vector<float> gq(D);
        for (int r = 0; r < W; ++r) {
            const CintaPle& Pc = cintaW_[r].ple;
            float* gv = &ggv[static_cast<size_t>(r) * DH];
            for (int s = 0; s < HC; ++s) rmsnorm_atras(&Pc.gv[s * D], &ggn[static_cast<size_t>(r) * DH + s * D], &nc[s * D], D, &gv[s * D]);
            std::vector<float> qn(Pc.H);
            rmsnorm_1w(qn.data(), 1, DH, D, nq.data());
            for (int s = 0; s < HC; ++s) {
                double g = 0, ga = 0;
                for (int i = 0; i < D; ++i) g += static_cast<double>(Pc.key[s * D + i]) * qn[s * D + i], ga += static_cast<double>(gv[s * D + i]) * Pc.val[i];
                g /= std::sqrt(static_cast<double>(D));
                const double sg = (g > 0) - (g < 0);
                const float gate = static_cast<float>(std::sqrt(std::max(std::fabs(g), 1e-6)) * sg);
                const double a = sigm(gate);
                const double gg = std::fabs(g) > 1e-6 ? ga * a * (1 - a) * 0.5 / std::sqrt(std::fabs(g)) : 0.0;
                for (int i = 0; i < D; ++i) gq[i] = static_cast<float>(gg * Pc.key[s * D + i] / std::sqrt(static_cast<double>(D)));
                rmsnorm_atras(&Pc.H[s * D], gq.data(), &nq[s * D], D, gH + static_cast<size_t>(r) * DH + s * D);
            }
        }
        return true;
    }
};

}  // namespace ng::qwen4
