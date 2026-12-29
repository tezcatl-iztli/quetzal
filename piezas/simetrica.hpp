// Nex Gen (Claude) — piezas/simetrica.hpp  (docs/30 §3–4)
// Descomposición de una matriz simétrica real A = V·diag(λ)·Vᵀ (en double): reducción a tridiagonal por reflexiones de
// Householder y QL implícito con desplazamiento de Wilkinson (el par tred2/tql de EISPACK; Golub y Van Loan, cap. 8).
// Coste ≈ (4/3 + 6)·d³ flops; con d = 2048, ≈ 6·10¹⁰ (decenas de segundos): se hace UNA vez al ajustar.
// Con ella, funciones de matriz f(A) = V·diag(f(λ))·Vᵀ (raíz, inversa de la raíz con umbral = pseudoinversa).
// Los vectores propios se guardan por FILAS (vec[i·d + k] = componente k del vector i): cada giro del QL toca dos filas
// contiguas.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <vector>

namespace ng::piezas {

// A (d × d, por filas, simétrica) → valores propios en orden creciente y vectores propios por filas. false si el QL no
// converge (no pasa con matrices simétricas reales salvo NaN/Inf en la entrada).
inline bool propios_simetrica(std::vector<double> a, int n, std::vector<double>& val, std::vector<double>& vec) {
    if (n <= 0 || a.size() < static_cast<size_t>(n) * n) return false;
    auto A = [&](int i, int j) -> double& { return a[static_cast<size_t>(i) * n + j]; };
    std::vector<double> d(n, 0.0), e(n, 0.0);
    // --- tred2: A = Q·T·Qᵀ, T tridiagonal (d diagonal, e subdiagonal), Q queda en a ---
    for (int i = n - 1; i > 0; --i) {
        const int l = i - 1;
        double h = 0, escala = 0;
        if (l > 0) {
            for (int k = 0; k <= l; ++k) escala += std::fabs(A(i, k));
            if (escala == 0.0) e[i] = A(i, l);
            else {
                for (int k = 0; k <= l; ++k) A(i, k) /= escala, h += A(i, k) * A(i, k);
                double f = A(i, l);
                double g = f >= 0 ? -std::sqrt(h) : std::sqrt(h);
                e[i] = escala * g, h -= f * g, A(i, l) = f - g, f = 0;
                for (int j = 0; j <= l; ++j) {
                    A(j, i) = A(i, j) / h;
                    g = 0;
                    for (int k = 0; k <= j; ++k) g += A(j, k) * A(i, k);
                    for (int k = j + 1; k <= l; ++k) g += A(k, j) * A(i, k);
                    e[j] = g / h, f += e[j] * A(i, j);
                }
                const double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) {
                    f = A(i, j), e[j] = g = e[j] - hh * f;
                    for (int k = 0; k <= j; ++k) A(j, k) -= f * e[k] + g * A(i, k);
                }
            }
        } else
            e[i] = A(i, l);
        d[i] = h;
    }
    d[0] = 0, e[0] = 0;
    for (int i = 0; i < n; ++i) {
        const int l = i - 1;
        if (d[i] != 0.0)
            for (int j = 0; j <= l; ++j) {
                double g = 0;
                for (int k = 0; k <= l; ++k) g += A(i, k) * A(k, j);
                for (int k = 0; k <= l; ++k) A(k, j) -= g * A(k, i);
            }
        d[i] = A(i, i), A(i, i) = 1.0;
        for (int j = 0; j <= l; ++j) A(j, i) = A(i, j) = 0.0;
    }
    // Q por filas transpuesta: fila i de Z = columna i de Q (los giros del QL se aplican a filas contiguas)
    std::vector<double> Z(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) Z[static_cast<size_t>(i) * n + k] = A(k, i);
    // --- QL implícito sobre T, acumulando los giros en Z ---
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    if (n > 0) e[n - 1] = 0;
    const double eps = std::numeric_limits<double>::epsilon();
    for (int l = 0; l < n; ++l) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; ++m) {
                const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) <= eps * dd) break;
            }
            if (m != l) {
                if (iter++ == 60) return false;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = std::hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
                double s = 1, c = 1, p = 0;
                int i;
                for (i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    const double b = c * e[i];
                    e[i + 1] = (r = std::hypot(f, g));
                    if (r == 0.0) {
                        d[i + 1] -= p, e[m] = 0;
                        break;
                    }
                    s = f / r, c = g / r, g = d[i + 1] - p, r = (d[i] - g) * s + 2.0 * c * b, d[i + 1] = g + (p = s * r), g = c * r - b;
                    double* zi = &Z[static_cast<size_t>(i) * n];
                    double* zj = &Z[static_cast<size_t>(i + 1) * n];
                    for (int k = 0; k < n; ++k) {
                        f = zj[k];
                        zj[k] = s * zi[k] + c * f;
                        zi[k] = c * zi[k] - s * f;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p, e[l] = g, e[m] = 0;
            }
        } while (m != l);
    }
    // orden creciente
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    std::sort(o.begin(), o.end(), [&](int x, int y) { return d[x] < d[y]; });
    val.resize(n), vec.resize(static_cast<size_t>(n) * n);
    for (int i = 0; i < n; ++i) {
        val[i] = d[o[i]];
        std::copy_n(&Z[static_cast<size_t>(o[i]) * n], n, &vec[static_cast<size_t>(i) * n]);
    }
    return true;
}

// f(A) = Σ_i f(λ_i)·v_i v_iᵀ, con λ y v de propios_simetrica
template <class F>
inline std::vector<double> funcion_matriz(const std::vector<double>& val, const std::vector<double>& vec, int n, F f) {
    std::vector<double> R(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) {
        const double fi = f(val[i]);
        if (fi == 0.0) continue;
        const double* v = &vec[static_cast<size_t>(i) * n];
        for (int a = 0; a < n; ++a) {
            const double va = fi * v[a];
            if (va == 0.0) continue;
            double* r = &R[static_cast<size_t>(a) * n];
            for (int b = 0; b < n; ++b) r[b] += va * v[b];
        }
    }
    return R;
}
// umbral relativo para tratar un valor propio como 0 (pseudoinversa): λ ≤ max(λ)·d·ε·10
inline double umbral_propio(const std::vector<double>& val, int n) {
    const double mx = val.empty() ? 0.0 : std::max(std::fabs(val.front()), std::fabs(val.back()));
    return mx * n * std::numeric_limits<double>::epsilon() * 10.0;
}
inline std::vector<double> raiz_psd(const std::vector<double>& val, const std::vector<double>& vec, int n) {
    const double u = umbral_propio(val, n);
    return funcion_matriz(val, vec, n, [u](double l) { return l > u ? std::sqrt(l) : 0.0; });
}
inline std::vector<double> raiz_inv_psd(const std::vector<double>& val, const std::vector<double>& vec, int n) {  // (A^{1/2})⁺
    const double u = umbral_propio(val, n);
    return funcion_matriz(val, vec, n, [u](double l) { return l > u ? 1.0 / std::sqrt(l) : 0.0; });
}
// C = A·B (a × c por c × b), por filas
inline std::vector<double> producto_matrices(const std::vector<double>& A, const std::vector<double>& B, int a, int c, int b) {
    std::vector<double> C(static_cast<size_t>(a) * b, 0.0);
    for (int i = 0; i < a; ++i) {
        double* ci = &C[static_cast<size_t>(i) * b];
        for (int k = 0; k < c; ++k) {
            const double x = A[static_cast<size_t>(i) * c + k];
            if (x == 0.0) continue;
            const double* bk = &B[static_cast<size_t>(k) * b];
            for (int j = 0; j < b; ++j) ci[j] += x * bk[j];
        }
    }
    return C;
}

// media y covarianza (con co-momentos de Welford, en double) de vectores de dimensión d
struct Momentos {
    int d = 0;
    long long n = 0;
    bool con_cov = true;
    std::vector<double> mu, M2;  // M2 = Σ (x − μ)(x − μ)ᵀ
    void iniciar(int d_, bool cov = true) { d = d_, n = 0, con_cov = cov, mu.assign(d, 0.0), M2.assign(cov ? static_cast<size_t>(d) * d : 0, 0.0); }
    void anadir(const float* x) {
        ++n;
        std::vector<double> dx(d);
        for (int i = 0; i < d; ++i) dx[i] = x[i] - mu[i], mu[i] += dx[i] / static_cast<double>(n);
        if (!con_cov) return;
        for (int i = 0; i < d; ++i) {  // M2 += dx_antes · dx_después ᵀ
            const double a = dx[i];
            double* m = &M2[static_cast<size_t>(i) * d];
            for (int j = 0; j < d; ++j) m[j] += a * (x[j] - mu[j]);
        }
    }
    std::vector<double> covarianza() const {  // 1/n (la de máxima verosimilitud; la que usan las fórmulas cerradas)
        std::vector<double> S(M2);
        for (auto& v : S) v /= static_cast<double>(std::max<long long>(1, n));
        for (int i = 0; i < d; ++i)  // simetrizar (los co-momentos de Welford son simétricos salvo redondeo)
            for (int j = i + 1; j < d; ++j) {
                const double m = 0.5 * (S[static_cast<size_t>(i) * d + j] + S[static_cast<size_t>(j) * d + i]);
                S[static_cast<size_t>(i) * d + j] = S[static_cast<size_t>(j) * d + i] = m;
            }
        return S;
    }
};

}  // namespace ng::piezas
