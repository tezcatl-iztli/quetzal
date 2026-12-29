// Nex Gen (Claude) — piezas/reparto_video.hpp  (docs/120): quién calcula cada experto, la tarjeta o el procesador.
// Sólo matemática (sin D3D11): se prueba sola en herramientas/gpu/reparto_video_check.cpp.
//
// 1. Reparto. En una capa hay n expertos; r de ellos residen en la tarjeta. Con c = segundos por experto en la CPU (leerlo
//    incluido), f = coste fijo de una ida y vuelta a la tarjeta y g = segundos por experto en ella, y los dos a la vez:
//        T(k) = máx((n − k)·c, f + k·g),  k = 0…r,   con T(0) = n·c.
//    k = 0 siempre es admisible, así que mín T(k) ≤ n·c: con las medidas exactas nunca es más lento que la CPU sola. Con c, f y
//    g medidos con error relativo ≤ ε, lo elegido cuesta a lo sumo (1 + ε)/(1 − ε) · n·c; el margen exige ganar al menos un 3 %.
// 2. Residencia. Subir un experto cuesta u; usarlo en la tarjeta ahorra a. Sin saber el futuro, la regla «alquilar o comprar»
//    sube el experto cuando lo que habría ahorrado ya suma u: sin desalojos, el coste es ≤ 2 veces el del que sí sabe el futuro.
//    Llena la memoria, se desaloja al menos usado de una muestra (cuenta de usos con decaimiento).
// 3. Prueba en marcha. Los tiempos por experto no ven todo (el bus ocupado, el reloj que baja, la memoria que falta), así que
//    manda el token entero: cada cierto tiempo se alternan 12 tokens con la tarjeta y 12 sin ella (orden ABBA, que anula la
//    deriva lineal) y se comparan las medianas. Si con ella no es más rápido, se apaga: en la simulación, tras 28 tokens con
//    ella si pierde un 50 %; si pierde sólo un 5 %, el ruido puede retrasarlo (1 752 tokens en el peor de 3 000 casos).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ng::piezas {

struct RepartoVideo {
    double c = 0, f = 0, g = 0, margen = 0.97;
    double tiempo(int n, int k) const { return k == 0 ? n * c : std::max((n - k) * c, f + k * g); }
    int elegir(int n, int r) const {
        int mejor = 0;
        double t = n * c * margen;
        for (int k = 1; k <= std::min(n, r); ++k)
            if (tiempo(n, k) < t) t = tiempo(n, k), mejor = k;
        return mejor;
    }
    // lo que ahorra, por experto y uso, tener los n en la tarjeta
    double ahorro(int n) const { return n > 0 ? (n * c - tiempo(n, elegir(n, n))) / n : 0; }
};

class PruebaEnMarcha {
public:
    static constexpr int N = 24;
    double con = 0, sin = 0;  // medianas de la última prueba (segundos por token)
    int pruebas = 0;
    bool perdida = false;
    // el token que empieza, ¿usa la tarjeta?
    bool usar() const { return !probando() || con_tarjeta(t_ - espera_); }
    bool probando() const { return t_ >= espera_; }
    // acabó un token (el que decía usar()); false = la tarjeta pierde: apagarla
    bool duro(double s) {
        if (probando()) (con_tarjeta(t_ - espera_) ? a_ : b_).push_back(s);
        if (++t_ < espera_ + N) return true;
        con = mediana(a_), sin = mediana(b_), ++pruebas, t_ = 0;
        if (con < 0.99 * sin) { espera_ = 512, dudas_ = 0; return true; }
        if (con > 1.10 * sin || ++dudas_ == 2) { perdida = true; return false; }
        espera_ = 64;
        return true;
    }

private:
    int t_ = 0, espera_ = 16, dudas_ = 0;
    std::vector<double> a_, b_;
    static bool con_tarjeta(int i) { return i % 4 == 0 || i % 4 == 3; }
    static double mediana(std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        const double m = v.empty() ? 0 : 0.5 * (v[(v.size() - 1) / 2] + v[v.size() / 2]);
        v.clear();
        return m;
    }
};

class ResidenciaVideo {
public:
    void iniciar(int ids, double vida_usos) {
        ranura_.assign(static_cast<size_t>(ids), -1), pri_.assign(static_cast<size_t>(ids), 0.0), duenno_.clear();
        inc_ = 1, crece_ = 1 + 1 / vida_usos, azar_ = 0x9E3779B97F4A7C15ull;
    }
    void sitio(int n) { if (n > static_cast<int>(duenno_.size())) duenno_.resize(static_cast<size_t>(n), -1); }
    int sitios() const { return static_cast<int>(duenno_.size()); }
    int residentes() const { return usados_; }
    int ranura(int id) const { return ranura_[static_cast<size_t>(id)]; }
    double usos(int id) const { return pri_[static_cast<size_t>(id)] / inc_; }
    void usar(int id) { pri_[static_cast<size_t>(id)] += inc_; }
    void pasar_token() {  // decaimiento: en vez de rebajar todas las cuentas, sube el valor del uso nuevo
        if ((inc_ *= crece_) > 1e200) {
            for (auto& p : pri_) p /= inc_;
            inc_ = 1;
        }
    }
    bool lleno() const { return usados_ == static_cast<int>(duenno_.size()); }
    // ¿sube ya? Devuelve la ranura (desaloja si hace falta) o −1. Quien llama hace la copia.
    int admitir(int id, double ahorro, double subida) {
        if (ranura(id) >= 0 || duenno_.empty() || !(ahorro > 0) || usos(id) * ahorro < subida) return -1;
        int s = -1;
        if (!lleno()) s = usados_++;
        else {
            for (int i = 0; i < 32; ++i) {
                azar_ ^= azar_ << 13, azar_ ^= azar_ >> 7, azar_ ^= azar_ << 17;
                const int x = static_cast<int>(azar_ % duenno_.size());
                if (s < 0 || pri(x) < pri(s)) s = x;
            }
            // cambiarlo sólo si el nuevo se usa claramente más y la diferencia paga la subida
            if (pri_[static_cast<size_t>(id)] <= 1.5 * pri(s) || (pri_[static_cast<size_t>(id)] - pri(s)) / inc_ * ahorro < subida) return -1;
            ranura_[static_cast<size_t>(duenno_[static_cast<size_t>(s)])] = -1;
        }
        duenno_[static_cast<size_t>(s)] = id, ranura_[static_cast<size_t>(id)] = s;
        return s;
    }

private:
    double pri(int s) const { return pri_[static_cast<size_t>(duenno_[static_cast<size_t>(s)])]; }
    std::vector<int> ranura_, duenno_;
    std::vector<double> pri_;
    double inc_ = 1, crece_ = 1;
    uint64_t azar_ = 1;
    int usados_ = 0;
};

}  // namespace ng::piezas
