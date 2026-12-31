// docs/128: nucleo/mates.hpp frente a las funciones en long double del sistema (error en ulp) y la huella de todas sus salidas, que
// tiene que ser LA MISMA en Windows y en Linux. También el tiempo de exp en float (la que más usa el motor).
//   g++ -std=c++20 -O3 -mavx2 -mfma pruebas/prueba_mates.cpp -o build/prueba_mates
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../nucleo/mates.hpp"
namespace M = ng::mates;

static uint64_t huella = 1469598103934665603ull;
template <class T> static void anota(T v) {
    unsigned char b[sizeof v];
    std::memcpy(b, &v, sizeof v);
    for (unsigned char c : b) huella = (huella ^ c) * 1099511628211ull;
}
static uint64_t semilla = 88172645463325252ull;
static double azar() {  // xorshift: la misma sucesión en todas partes
    semilla ^= semilla << 13, semilla ^= semilla >> 7, semilla ^= semilla << 17;
    return static_cast<double>(semilla >> 11) * 0x1p-53;
}
template <class T> static double ulps(T v, long double ref) {
    const T r = static_cast<T>(ref);
    const T u = std::nextafter(std::fabs(r), std::numeric_limits<T>::infinity()) - std::fabs(r);
    return static_cast<double>(std::fabs(static_cast<long double>(v) - ref) / static_cast<long double>(u));
}
static int mal = 0;
static void dice(const char* n, double peor, double tope) {
    std::printf("%-14s peor error %.3f ulp (tope %.2f) %s\n", n, peor, tope, peor <= tope ? "bien" : "MAL");
    mal += !(peor <= tope);
}
static void cierto(const char* n, bool b) {
    std::printf("%-44s %s\n", n, b ? "bien" : "MAL");
    mal += !b;
}

int main() {
    const int N = 1000000;
    double p[10] = {};
    for (int i = 0; i < N; ++i) {
        // con fma escrito a mano: si no, el compilador lo contrae o no según la versión y las entradas ya serían otras
        const double a = std::fma(1400, azar(), -700), b = M::exp(std::fma(80, azar(), -40)), c = std::fma(2000, azar(), -1000), e = std::fma(6, azar(), -3);
        const float af = static_cast<float>(std::fma(174, azar(), -87)), bf = static_cast<float>(b), ef = static_cast<float>(e);
        double v;
        float w;
        v = M::exp(a), anota(v), p[0] = std::max(p[0], ulps(v, std::exp(static_cast<long double>(a))));
        w = M::exp(af), anota(w), p[1] = std::max(p[1], ulps(w, std::exp(static_cast<long double>(af))));
        v = M::log(b), anota(v), p[2] = std::max(p[2], ulps(v, std::log(static_cast<long double>(b))));
        v = M::log(1 + e / 100), anota(v), p[3] = std::max(p[3], ulps(v, std::log(static_cast<long double>(1 + e / 100))));
        w = M::log1p(bf), anota(w), p[4] = std::max(p[4], ulps(w, std::log1p(static_cast<long double>(bf))));
        // sin y cos: error absoluto en unidades de 2^-53 (cerca de los ceros el relativo no dice nada)
        v = M::sin(c), anota(v), p[5] = std::max(p[5], static_cast<double>(std::fabs(v - std::sin(static_cast<long double>(c))) * 0x1p53L));
        v = M::cos(c), anota(v), p[6] = std::max(p[6], static_cast<double>(std::fabs(v - std::cos(static_cast<long double>(c))) * 0x1p53L));
        w = M::tanh(ef), anota(w), p[7] = std::max(p[7], ulps(w, std::tanh(static_cast<long double>(ef))));
        w = M::erf(ef), anota(w), p[8] = std::max(p[8], ulps(w, std::erf(static_cast<long double>(ef))));
        v = M::pow(1e7, -azar()), anota(v);
    }
    dice("exp double", p[0], 1.0), dice("exp float", p[1], 0.501), dice("log double", p[2], 1.0), dice("log cerca de 1", p[3], 1.0);
    dice("log1p float", p[4], 0.501), dice("sin (2^-53)", p[5], 1.25), dice("cos (2^-53)", p[6], 1.25), dice("tanh float", p[7], 0.501), dice("erf float", p[8], 0.501);
    const double INF = M::d::INF;
    cierto("exp: ±inf, NaN, desbordes, 0", M::exp(-INF) == 0 && M::exp(INF) == INF && M::exp(M::d::NANN) != M::exp(M::d::NANN) && M::exp(800.0) == INF && M::exp(-800.0) == 0 && M::exp(0.0) == 1);
    cierto("exp(709,7) finito y exp(-740) desnormalizado", M::exp(709.7) < INF && M::exp(-740.0) > 0 && M::exp(-740.0) < 0x1p-1022);
    cierto("log: 0, negativo, inf, 1", M::log(0.0) == -INF && M::log(-1.0) != M::log(-1.0) && M::log(INF) == INF && M::log(1.0) == 0);
    cierto("sin 0 = 0, cos 0 = 1", M::sin(0.0) == 0 && M::cos(0.0) == 1);
    // tiempo
    std::vector<float> x(4096);
    for (auto& v : x) v = static_cast<float>(-20 + 20 * azar());
    const auto mide = [&](auto fn) {
        double mejor = 1e9;
        float s = 0;
        for (int k = 0; k < 200; ++k) {
            const auto t = std::chrono::steady_clock::now();
            for (float v : x) s += fn(v);
            mejor = std::min(mejor, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
        }
        volatile float z = s;
        (void)z;
        return mejor / static_cast<double>(x.size()) * 1e9;
    };
    std::printf("exp float: propia %.2f ns, del sistema %.2f ns\n", mide([](float v) { return M::exp(v); }), mide([](float v) { return std::exp(v); }));
    std::printf("HUELLA %016llx\n%s\n", static_cast<unsigned long long>(huella), mal ? "MAL" : "todo bien");
    return mal != 0;
}
