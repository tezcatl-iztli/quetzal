// Quetzal — nucleo/mates.hpp  (docs/128)
// exp, log, log1p, sin, cos, tanh, erf y pow propias: los MISMOS bits en Windows y en Linux.
// Las del sistema (UCRT en Windows, glibc en Linux) difieren en el último bit y por eso el motor daba una huella distinta en cada
// uno. Aquí sólo hay +, −, ×, ÷ y fma en double, que IEEE 754 fija bit a bit. Cada producto seguido de suma se escribe con fma: así
// el compilador no tiene nada que contraer por su cuenta (-ffp-contract) y da igual la versión de g++.
// La idea (sustituir las funciones del sistema por otras fijadas) viene del proyecto hermano de Gemini; el código es propio.
// Error medido frente a long double: pruebas/prueba_mates.cpp. No es redondeo correcto garantizado; es reproducible.
#pragma once
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ng::mates {
namespace d {
inline constexpr double LN2_A = 0x1.62e42fefa39efp-1, LN2_B = 0x1.abc9e3b39803fp-56;  // ln 2 = A + B
inline constexpr double INV_LN2 = 0x1.71547652b82fep0;
inline constexpr double PI2_A = 0x1.921fb54442d18p0, PI2_B = 0x1.1a62633145c07p-54;  // π/2 = A + B
inline constexpr double INV_PI2 = 0x1.45f306dc9c883p-1;
inline constexpr double INF = std::numeric_limits<double>::infinity(), NANN = std::numeric_limits<double>::quiet_NaN();
inline double f(double a, double b, double c) { return std::fma(a, b, c); }
inline double dos_a(int k) { return std::bit_cast<double>(static_cast<uint64_t>(k + 1023) << 52); }  // 2^k, k en [−1022, 1023]
// seno y coseno de r + rr con |r| ≤ π/4 (Taylor: el primer término que falta es < 2^-60)
inline double sen(double r, double rr) {
    const double z = r * r;
    double p = -1.0 / 1307674368000.0;
    p = f(p, z, 1.0 / 6227020800.0), p = f(p, z, -1.0 / 39916800.0), p = f(p, z, 1.0 / 362880.0), p = f(p, z, -1.0 / 5040.0);
    p = f(p, z, 1.0 / 120.0), p = f(p, z, -1.0 / 6.0);
    return r + f(r * z, p, rr);
}
inline double cose(double r, double rr) {
    const double z = r * r;
    double p = 1.0 / 20922789888000.0;
    p = f(p, z, -1.0 / 87178291200.0), p = f(p, z, 1.0 / 479001600.0), p = f(p, z, -1.0 / 3628800.0), p = f(p, z, 1.0 / 40320.0);
    p = f(p, z, -1.0 / 720.0), p = f(p, z, 1.0 / 24.0);
    const double h = 0.5 * z, u = 1.0 - h;
    return u + f(z * z, p, f(-r, rr, (1.0 - u) - h));
}
inline int cuadrante(double x, double& r, double& rr) {  // |x| < 2^30
    const double k = std::nearbyint(x * INV_PI2);
    const double a = f(-k, PI2_A, x);
    r = f(-k, PI2_B, a), rr = f(-k, PI2_B, a - r);
    return static_cast<int>(static_cast<int64_t>(k) & 3);
}
}  // namespace d

inline double exp(double x) {
    using namespace d;
    if (!(x < 709.78271289338397)) return x != x ? x : INF;
    if (x < -745.13321910194122) return 0.0;
    const double k = std::nearbyint(x * INV_LN2);
    const double a = f(-k, LN2_A, x), r = f(-k, LN2_B, a);
    double p = 1.0 / 6227020800.0;  // Taylor hasta r^13; |r| ≤ 0,3466
    p = f(p, r, 1.0 / 479001600.0), p = f(p, r, 1.0 / 39916800.0), p = f(p, r, 1.0 / 3628800.0), p = f(p, r, 1.0 / 362880.0);
    p = f(p, r, 1.0 / 40320.0), p = f(p, r, 1.0 / 5040.0), p = f(p, r, 1.0 / 720.0), p = f(p, r, 1.0 / 120.0);
    p = f(p, r, 1.0 / 24.0), p = f(p, r, 1.0 / 6.0), p = f(p, r, 0.5);
    const double y = 1.0 + f(r * r, p, r);
    const int n = static_cast<int>(k);
    if (n > 1022) return y * 2.0 * dos_a(n - 1);
    if (n >= -1021) return y * dos_a(n);
    return y * dos_a(n + 200) * 0x1p-200;  // desnormalizados: un solo redondeo
}
// en float bastan 10 términos (error < 2^-41 antes de redondear a 24 bits); es la que más usa el motor
inline float exp(float v) {
    using namespace d;
    const double x = v;
    if (!(x < 88.8)) return x != x ? v : std::numeric_limits<float>::infinity();
    if (x < -104.0) return 0.f;
    const double k = std::nearbyint(x * INV_LN2), r = f(-k, LN2_A, x);
    double p = 1.0 / 3628800.0;
    p = f(p, r, 1.0 / 362880.0), p = f(p, r, 1.0 / 40320.0), p = f(p, r, 1.0 / 5040.0), p = f(p, r, 1.0 / 720.0), p = f(p, r, 1.0 / 120.0);
    p = f(p, r, 1.0 / 24.0), p = f(p, r, 1.0 / 6.0), p = f(p, r, 0.5), p = f(p, r, 1.0);
    return static_cast<float>(f(p, r, 1.0) * dos_a(static_cast<int>(k)));
}

inline double log(double x) {
    using namespace d;
    if (!(x > 0)) return x == 0 ? -INF : NANN;
    if (x == INF) return x;
    int k = 0;
    if (x < 0x1p-1022) x *= 0x1p54, k = -54;
    uint64_t b = std::bit_cast<uint64_t>(x);
    k += static_cast<int>(b >> 52) - 1023;
    double m = std::bit_cast<double>((b & 0xFFFFFFFFFFFFFull) | 0x3FF0000000000000ull);
    if (m > 1.4142135623730951) m *= 0.5, ++k;
    const double g = m - 1.0, s = g / (2.0 + g), z = s * s;  // log m = 2·atanh(s), |s| ≤ 0,1716
    double p = 1.0 / 23.0;
    p = f(p, z, 1.0 / 21.0), p = f(p, z, 1.0 / 19.0), p = f(p, z, 1.0 / 17.0), p = f(p, z, 1.0 / 15.0), p = f(p, z, 1.0 / 13.0);
    p = f(p, z, 1.0 / 11.0), p = f(p, z, 1.0 / 9.0), p = f(p, z, 1.0 / 7.0), p = f(p, z, 1.0 / 5.0), p = f(p, z, 1.0 / 3.0);
    // log(1+g) = g − (h − s·(h + 2zp)) con h = g²/2, sin perder cifras cerca de 1
    const double dk = k, h = 0.5 * g * g, hR = f(2.0 * z, p, h);
    return f(dk, LN2_A, -(f(0.5 * g, g, -f(s, hR, dk * LN2_B)) - g));
}
inline float log(float x) { return static_cast<float>(log(static_cast<double>(x))); }

inline double log1p(double x) {
    if (std::fabs(x) < 1e-3) {  // serie hasta x^6
        const double p = d::f(d::f(d::f(d::f(-1.0 / 6.0, x, 0.2), x, -0.25), x, 1.0 / 3.0), x, -0.5);
        return d::f(x * x, p, x);
    }
    const double u = 1.0 + x;
    if (!(u > 0) || u == d::INF) return log(u);
    return log(u) + (x - (u - 1.0)) / u;  // lo que se perdió al sumar 1
}
inline float log1p(float x) { return static_cast<float>(log1p(static_cast<double>(x))); }

inline double sin(double x) {
    if (!(std::fabs(x) < 0x1p30)) return d::NANN;
    double r, rr;
    switch (d::cuadrante(x, r, rr)) {
        case 0: return d::sen(r, rr);
        case 1: return d::cose(r, rr);
        case 2: return -d::sen(r, rr);
        default: return -d::cose(r, rr);
    }
}
inline double cos(double x) {
    if (!(std::fabs(x) < 0x1p30)) return d::NANN;
    double r, rr;
    switch (d::cuadrante(x, r, rr)) {
        case 0: return d::cose(r, rr);
        case 1: return -d::sen(r, rr);
        case 2: return -d::cose(r, rr);
        default: return d::sen(r, rr);
    }
}
inline float sin(float x) { return static_cast<float>(sin(static_cast<double>(x))); }
inline float cos(float x) { return static_cast<float>(cos(static_cast<double>(x))); }

// b^y con b > 0 (frecuencias de RoPE: |y·ln b| < 20)
inline double pow(double b, double y) { return exp(y * log(b)); }

inline float tanh(float x) {
    if (x != x) return x;
    if (std::fabs(x) > 20.f) return x > 0 ? 1.f : -1.f;
    const double v = x;
    if (std::fabs(v) < 1e-3) return static_cast<float>(d::f(v * v * v, -1.0 / 3.0, v));
    const double e = exp(2.0 * v);
    return static_cast<float>((e - 1.0) / (e + 1.0));
}
inline float erf(float x) {
    if (x != x) return x;
    if (std::fabs(x) > 4.f) return x > 0 ? 1.f : -1.f;  // 1 − erf(4) = 1,5e-8: ya es 1 en float
    const double v = x, z = 2.0 * v * v;
    double t = v, s = v;  // erf = 2/√π · e^{−x²} · Σ 2ⁿ x^{2n+1} / (2n+1)!!  (todos los términos del mismo signo)
    for (int n = 1; n < 90; ++n) {
        t *= z / (2 * n + 1);
        const double a = s;
        s += t;
        if (s == a) break;
    }
    return static_cast<float>(1.1283791670955126 * exp(-v * v) * s);
}
}  // namespace ng::mates
