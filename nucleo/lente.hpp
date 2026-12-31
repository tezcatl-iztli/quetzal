// Nex Gen (Claude) — nucleo/lente.hpp  (docs/56)
// Piezas de la lente por capa y del informe por token, sobre lm_head leído por trozos (Modelo::lm_trozos): los 248 320
// logits de una fila nunca se guardan enteros.
//   · Fila: estadística en línea de una fila de logits: log-suma (máximo + Σe^(z−m)), entropía, argmax (el primer
//     máximo, como el núcleo), los 5 mejores, el logit de un token objetivo, cuántos lo superan (rango) y la KL frente a
//     otra fila (la final) con la misma reescala que la entropía.
//   · CertFila: el certificado del argmax de docs/33 §1 (nucleo/certificado.hpp) hecho fila a fila mientras llegan los
//     trozos: el nivel 0 (Hölder con ‖w‖₁, ‖w‖₂) con L* = máx(ẑ − β) en línea y la lista de candidatas podada; el nivel
//     1 (cota exacta en double) sólo si queda alguna rival.
//   · Traductor: la lente ajustada (Belrose et al., arXiv 2303.08112) en su forma lineal: x̃ = x + (x − μ)·B + c sobre
//     la entrada de lm_head de la capa, con B de mínimos cuadrados con cresta hacia la identidad (B = 0 es la lente
//     simple más un sesgo) y el residuo x_final − x como objetivo.
#pragma once
#include "mates.hpp"  // docs/128: mismos bits en Windows y Linux
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

#include "certificado.hpp"

namespace ng::lente {

constexpr int TOP = 5;
constexpr double INF = std::numeric_limits<double>::infinity();

struct Fila {
    double m = -INF, s = 0, sv = 0;  // máximo, Σ e^(z−m), Σ e^(z−m)(z−m)
    int top_id[TOP] = {-1, -1, -1, -1, -1};
    float top_z[TOP] = {};
    int ntop = 0;
    int obj = -1;                      // token objetivo (−1: ninguno)
    double z_obj = std::numeric_limits<double>::quiet_NaN();
    double umbral = INF;               // rango: #{v ≠ obj : z_v > umbral} (umbral = logit de obj en double)
    int64_t encima = 0;
    double mr = -INF, c = 0;           // KL: C = Σ e^(z_r − m_r)(z_r − z) con la fila de referencia r
    bool finita = true;

    void trozo(int f0, int n, const float* z, const float* zr) {
        float tm = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < n; ++v) tm = std::max(tm, z[v]);
        if (!std::isfinite(tm)) { finita = false; return; }
        if (tm > m) {
            if (s > 0) {
                const double f = ng::mates::exp(m - tm);
                sv = (sv + s * (m - tm)) * f, s *= f;
            }
            m = tm;
        }
        double ss = 0, ssv = 0;
        for (int v = 0; v < n; ++v) {
            const double d = static_cast<double>(z[v]) - m, e = ng::mates::exp(d);
            ss += e, ssv += e * d;
            if (ntop < TOP || z[v] > top_z[ntop - 1]) {  // empates: se queda el de índice menor (llegó antes)
                int i = std::min(ntop, TOP - 1);
                while (i > 0 && z[v] > top_z[i - 1]) {
                    if (i < TOP) top_z[i] = top_z[i - 1], top_id[i] = top_id[i - 1];
                    --i;
                }
                top_z[i] = z[v], top_id[i] = f0 + v;
                ntop = std::min(TOP, ntop + 1);
            }
        }
        s += ss, sv += ssv;
        if (obj >= f0 && obj < f0 + n) z_obj = z[obj - f0];
        if (std::isfinite(umbral))
            for (int v = 0; v < n; ++v) encima += f0 + v != obj && static_cast<double>(z[v]) > umbral;
        if (zr) {
            float rm = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < n; ++v) rm = std::max(rm, zr[v]);
            if (rm > mr) {
                if (std::isfinite(mr)) c *= ng::mates::exp(mr - rm);
                mr = rm;
            }
            double cc = 0;
            for (int v = 0; v < n; ++v) cc += ng::mates::exp(static_cast<double>(zr[v]) - mr) * (static_cast<double>(zr[v]) - z[v]);
            c += cc;
        }
    }
    int arg() const { return top_id[0]; }
    double lse() const { return m + ng::mates::log(s); }
    double entropia() const { return ng::mates::log(s) - sv / s; }
    double logp(double z) const { return z - lse(); }
    // KL(r ‖ esta), con r la fila de referencia que se pasó como zr en cada trozo
    double kl(const Fila& r) const { return c / r.s - r.lse() + lse(); }
    int rango() const { return static_cast<int>(encima) + 1; }
};

// el certificado del argmax fila a fila (docs/33 §1, con las normas de Certificado)
struct CertFila {
    double c1 = 0, c2 = 0;  // γ_d·‖x‖_∞ y γ_d·‖x‖₂
    double Lstar = -INF, zmax = -INF, seg = -INF;
    int mejor = -1, segunda = -1;
    bool valida = true;
    std::vector<std::pair<int, float>> cand;  // ẑ + β ≥ L* (el de ese momento: L* sólo crece)
    void preparar(const float* x, int K, int d) {
        double xi = 0, x2 = 0;
        for (int j = 0; j < K; ++j) xi = std::max(xi, std::fabs(static_cast<double>(x[j]))), x2 += static_cast<double>(x[j]) * x[j];
        if (!std::isfinite(x2)) valida = false;
        const double g = Certificado::gamma(d) * (1 + 1e-6);
        c1 = g * xi, c2 = g * std::sqrt(x2) * (1 + 1e-12);
    }
    double beta(const Certificado& C, int f) const { return std::min(static_cast<double>(C.n1[f]) * c1, static_cast<double>(C.n2[f]) * c2); }
    void podar(const Certificado& C) {
        cand.erase(std::remove_if(cand.begin(), cand.end(), [&](const std::pair<int, float>& p) { return p.second + beta(C, p.first) < Lstar; }), cand.end());
    }
    void trozo(int f0, int n, const float* z, const Certificado& C) {
        if (!valida) return;
        for (int v = 0; v < n; ++v) {
            const int f = f0 + v;
            const double zv = z[v], b = beta(C, f);
            if (!std::isfinite(zv) || !std::isfinite(b)) { valida = false; return; }
            Lstar = std::max(Lstar, zv - b);
            if (zv + b >= Lstar) cand.push_back({f, z[v]});
            if (zv > zmax) seg = zmax, segunda = mejor, zmax = zv, mejor = f;
            else if (zv > seg) seg = zv, segunda = f;
        }
        if (cand.size() > 256) podar(C);
    }
    struct Res {
        int estado = -1;  // 1 firme, 0 no, −1 sin comprobar
        double margen = 0, cota = 0;  // ẑ_mejor − ẑ_segunda; β de las dos (la exacta si se calculó)
        int rivales0 = 0, rivales = 0;  // candidatas tras el nivel 0 y tras el exacto
        int nivel = 0;
    };
    // fila(f, w): la fila f de lm_head en double
    Res cerrar(const Certificado& C, const float* x, int K, int d, const std::function<bool(int, double*)>& fila, size_t max_cand = 4096) {
        Res R;
        if (!valida || mejor < 0) return R;
        podar(C);
        R.margen = zmax - seg;
        R.rivales0 = static_cast<int>(cand.size()) - 1;
        R.cota = beta(C, mejor) + (segunda >= 0 ? beta(C, segunda) : 0.0);
        if (R.rivales0 <= 0) { R.estado = 1; return R; }
        if (cand.size() > max_cand) { R.estado = 0; return R; }
        R.nivel = 1;
        std::vector<double> w(K);
        double cb = 0;
        if (!fila(mejor, w.data())) return R;
        cb = C.cota_exacta(w.data(), x, d);
        int rivales = 0;
        double cs = segunda >= 0 ? beta(C, segunda) : 0.0;
        for (const auto& [f, zf] : cand) {
            if (f == mejor) continue;
            if (!fila(f, w.data())) return R;
            const double ci = C.cota_exacta(w.data(), x, d);
            if (f == segunda) cs = ci;
            rivales += zf + ci >= zmax - cb;
        }
        R.rivales = rivales, R.cota = cb + cs, R.estado = rivales == 0 ? 1 : 0;
        return R;
    }
};

// ---- lente ajustada, forma lineal: x̃ = x + (x − μ)·B + c (B: D × D por filas de entrada)
struct Traductor {
    int capa = -1, D = 0;
    std::vector<float> mu, c, B;  // B vacía = sólo el sesgo
    void aplicar(const float* x, float* y) const {
        for (int j = 0; j < D; ++j) y[j] = x[j] + c[j];
        if (B.empty()) return;
        for (int i = 0; i < D; ++i) {
            const float d = x[i] - mu[i];
            if (d == 0) continue;
            const float* b = &B[static_cast<size_t>(i) * D];
            for (int j = 0; j < D; ++j) y[j] += d * b[j];
        }
    }
};

// acumulador de mínimos cuadrados para un traductor (sumas sin centrar, en double)
struct AjusteLineal {
    int D = 0;
    double n = 0;
    std::vector<double> sx, sr, G, XR;  // Σx, Σr, Σx xᵀ, Σx rᵀ
    void iniciar(int d) { D = d, n = 0, sx.assign(D, 0), sr.assign(D, 0), G.assign(static_cast<size_t>(D) * D, 0), XR.assign(static_cast<size_t>(D) * D, 0); }
};

// Cholesky de A (D × D, simétrica definida positiva) en su sitio (triángulo inferior); para(n, f) reparte [0, n)
inline bool cholesky(std::vector<double>& A, int D, const std::function<void(int, const std::function<void(int, int)>&)>& para) {
    for (int j = 0; j < D; ++j) {
        double* aj = &A[static_cast<size_t>(j) * D];
        double s = aj[j];
        for (int k = 0; k < j; ++k) s -= aj[k] * aj[k];
        if (!(s > 0)) return false;
        const double ljj = std::sqrt(s);
        aj[j] = ljj;
        para(D - j - 1, [&](int a, int b) {
            for (int i = j + 1 + a; i < j + 1 + b; ++i) {
                double* ai = &A[static_cast<size_t>(i) * D];
                double t = ai[j];
                for (int k = 0; k < j; ++k) t -= ai[k] * aj[k];
                ai[j] = t / ljj;
            }
        });
    }
    return true;
}
// resuelve L Lᵀ X = R (R: D × m por filas, se sobrescribe con X)
inline void resolver_chol(const std::vector<double>& L, int D, std::vector<double>& R, int m, const std::function<void(int, const std::function<void(int, int)>&)>& para) {
    para(m, [&](int c0, int c1) {
        for (int i = 0; i < D; ++i) {  // L Y = R
            double* ri = &R[static_cast<size_t>(i) * m];
            const double* li = &L[static_cast<size_t>(i) * D];
            for (int k = 0; k < i; ++k) {
                const double l = li[k];
                if (l == 0) continue;
                const double* rk = &R[static_cast<size_t>(k) * m];
                for (int c = c0; c < c1; ++c) ri[c] -= l * rk[c];
            }
            for (int c = c0; c < c1; ++c) ri[c] /= li[i];
        }
        for (int i = D - 1; i >= 0; --i) {  // Lᵀ X = Y
            double* ri = &R[static_cast<size_t>(i) * m];
            for (int k = i + 1; k < D; ++k) {
                const double l = L[static_cast<size_t>(k) * D + i];
                if (l == 0) continue;
                const double* rk = &R[static_cast<size_t>(k) * m];
                for (int c = c0; c < c1; ++c) ri[c] -= l * rk[c];
            }
            const double d = L[static_cast<size_t>(i) * D + i];
            for (int c = c0; c < c1; ++c) ri[c] /= d;
        }
    });
}

}  // namespace ng::lente
