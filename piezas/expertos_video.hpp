// Nex Gen (Claude) — piezas/expertos_video.hpp  (docs/120): los expertos de cada capa repartidos entre tarjeta y procesador.
// Une piezas/gpu_expertos.hpp (la cuenta) y piezas/reparto_video.hpp (la decisión). Al escribir (un token por pasada):
//   elegir()   antes de pedir nada al disco: los expertos que van a la tarjeta no se leen;
//   empezar()  la tarjeta calcula los suyos mientras la CPU hace los demás;
//   terminar() suma lo de la tarjeta; si falló devuelve false y quien llama los hace en la CPU;
//   visto()    un experto que acaba de pasar por la CPU: si ya pagó su subida, se copia a la tarjeta.
// Apagada por defecto. En «auto» sólo usa memoria PROPIA de la tarjeta (la que comparte la RAM le quita al procesador lo mismo
// que gana); mide la CPU durante unos tokens y la tarjeta al encender, y después comprueba con el token entero, alternando
// tokens con y sin ella: si no gana, se apaga y suelta la memoria. «probar» es lo mismo con memoria compartida (para ensayar
// la decisión en un equipo sin tarjeta propia) y «forzar» la usa aunque pierda (para comprobar la cuenta).
#pragma once
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "gpu_expertos.hpp"
#include "reparto_video.hpp"

namespace ng::piezas {

class ExpertosVideo {
public:
    enum Estado { APAGADA, MIDIENDO, ACTIVA };
    enum Modo { AUTO, PROBAR, FORZAR };
    PruebaEnMarcha M;
    Estado estado = APAGADA;
    bool pausa = false;  // no actuar todavía (la huella de arranque se calcula siempre en la CPU)
    std::string motivo = "apagada", nombre;
    RepartoVideo R;
    double subida = 0;
    uint64_t en_tarjeta = 0, en_cpu = 0, subidos = 0, capas_tarjeta = 0;
    static constexpr int CAPAS = 40, EXPERTOS = 256;

#ifdef _WIN32
    // mb: tope de memoria de video (0 = según la tarjeta)
    bool encender(const int8_t* niveles, const float* signos, Modo modo, int mb, const std::wstring& cache) {
        forzar_ = modo == FORZAR;
        G_.cache = cache;
        if (!G_.encender(niveles, signos, CAPAS)) return apagar("no se pudo encender: " + G_.error);
        nombre = G_.nombre;
        const double propia = 0.85 * static_cast<double>(G_.dedicada) - 512.0 * 1048576.0;
        const double libre = mb <= 0 ? propia : modo == AUTO ? std::min(propia, mb * 1048576.0) : mb * 1048576.0;
        tope_ = static_cast<int>(std::min(static_cast<double>(CAPAS * EXPERTOS), std::max(0.0, libre) / GpuExpertos::REGISTRO));
        if (tope_ < 8) return apagar("la tarjeta no tiene memoria propia para el modelo; sigue el procesador");
        if (G_.reservar(8) < 8) return apagar("la tarjeta no dio memoria");
        if (!calibrar()) return apagar("la prueba al encender falló: " + G_.error);
        Z_.iniciar(CAPAS * EXPERTOS, 512);
        Z_.sitio(std::min(tope_, G_.reservar(8)));
        estado = MIDIENDO, motivo = "midiendo";
        return true;
    }
    void elegir(int l, const std::vector<int>& usados, std::vector<int>& van) {
        van.clear();
        if (estado == APAGADA || pausa || usados.size() > 8) return;
        if (l == 0) {
            const double a = ahora(), dt = a - t_token_;
            t_token_ = a;
            Z_.pasar_token(), ++tokens_;
            if (estado == ACTIVA && !forzar_) {
                if (contar_ && !M.duro(dt)) {
                    char b[200];
                    std::snprintf(b, sizeof b, "medida en marcha: %.3f s por token con la tarjeta y %.3f s sin ella; sigue el procesador", M.con, M.sin);
                    apagar(b);
                    std::printf("[tarjeta de video: %s]\n", motivo.c_str()), std::fflush(stdout);
                    return;
                }
                contar_ = true, turno_ = M.usar();
            }
        }
        for (const int e : usados) Z_.usar(l * EXPERTOS + e);
        if (estado == MIDIENDO) {
            if (tokens_ <= 6) return;
            R.c = n_c_ ? s_c_ / static_cast<double>(n_c_) : 0;
            const int n = static_cast<int>(usados.size());
            if (!forzar_ && R.elegir(n, n) == 0) {
                char b[200];
                std::snprintf(b, sizeof b, "medida: el procesador hace un experto en %.3f ms y la tarjeta en %.3f ms más %.3f ms por capa; sigue el procesador", R.c * 1e3, R.g * 1e3, R.f * 1e3);
                apagar(b);
                std::printf("[tarjeta de video: %s]\n", motivo.c_str()), std::fflush(stdout);
                return;
            }
            estado = ACTIVA, motivo = "activa";
        }
        if (!turno_) return;  // en la prueba en marcha, un token sin tarjeta
        std::vector<int> r;
        for (const int e : usados)
            if (Z_.ranura(l * EXPERTOS + e) >= 0) r.push_back(e);
        const int k = forzar_ ? static_cast<int>(r.size()) : R.elegir(static_cast<int>(usados.size()), static_cast<int>(r.size()));
        van.assign(r.begin(), r.begin() + k);
    }
    bool empezar(int l, const float* x, const std::vector<int>& e, const float* pesos) {
        for (int i = 0; i < GpuExpertos::D; ++i)
            if (!std::isfinite(x[i])) return false;
        int ran[8];
        for (size_t i = 0; i < e.size(); ++i) ran[i] = Z_.ranura(l * EXPERTOS + e[i]);
        t0_ = ahora(), k_ = static_cast<int>(e.size());
        return G_.empezar(l, x, ran, pesos, k_) || caer();
    }
    bool terminar(float* y) {
        float v[GpuExpertos::D];
        const double a = ahora();
        if (!G_.terminar(v)) return caer();
        const double b = ahora();
        for (int i = 0; i < GpuExpertos::D; ++i) y[i] += v[i];
        en_tarjeta += static_cast<uint64_t>(k_), ++capas_tarjeta;
        // si hubo que esperar, el tiempo visto es el de la tarjeta: se corrigen f y g con lo que pasa de verdad
        if (b - a > 5e-5) {
            const double q = std::min(4.0, (b - t0_) / (R.f + k_ * R.g));
            const double s = 1 + 0.02 * (q - 1);
            R.f *= s, R.g *= s;
        }
        return true;
    }
    void visto(int l, int e, const uint8_t* registro) {
        if (estado != ACTIVA || pausa || !turno_) return;
        if (Z_.lleno() && Z_.sitios() < tope_) {  // la memoria se pide según se llena
            const int n = std::min(tope_, G_.reservar(Z_.sitios() + 1));
            if (n <= Z_.sitios()) tope_ = Z_.sitios();
            else Z_.sitio(n);
        }
        const int s = Z_.admitir(l * EXPERTOS + e, forzar_ ? 1.0 : R.ahorro(8), forzar_ ? 0.0 : subida);
        if (s >= 0 && G_.subir(s, registro)) ++subidos;
    }
    void cpu(int n, double s) {
        en_cpu += static_cast<uint64_t>(n);
        if (n < 1 || pausa) return;
        if (estado == MIDIENDO && tokens_ > 1) s_c_ += s, n_c_ += static_cast<uint64_t>(n);  // el primer token, en frío, no cuenta
        else if (estado == ACTIVA) R.c += 0.01 * (std::min(s / n, 4 * R.c) - R.c);
    }

private:
    GpuExpertos G_;
    ResidenciaVideo Z_;
    bool forzar_ = false, turno_ = true, contar_ = false;
    double t_token_ = 0;
    int tope_ = 0, k_ = 0, tokens_ = 0;
    double t0_ = 0, s_c_ = 0;
    uint64_t n_c_ = 0;
    static double ahora() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    bool apagar(const std::string& por) {
        G_.apagar();
        estado = APAGADA, motivo = por;
        return false;
    }
    bool caer() { return apagar("la tarjeta falló (" + G_.error + "); sigue el procesador"); }
    // f y g con expertos de juguete (códigos de todo tipo, escala pequeña): el tiempo no depende de los valores
    bool calibrar() {
        std::vector<uint8_t> reg(GpuExpertos::REGISTRO);
        uint32_t z = 12345;
        for (auto& b : reg) z = z * 1664525u + 1013904223u, b = static_cast<uint8_t>(z >> 24);
        for (const auto& [o, n] : {std::pair<size_t, size_t>{1048576, 32768}, {1638400, 16384}})
            for (size_t i = 0; i < n; ++i) reg[o + 2 * i] = 0x80, reg[o + 2 * i + 1] = 0x3A;  // bf16 0x3A80 = 2^-10
        std::vector<float> x(GpuExpertos::D, 0.25f), y(GpuExpertos::D), p(8, 0.125f);
        std::vector<int> r(8);
        for (int i = 0; i < 8; ++i) r[static_cast<size_t>(i)] = i;
        const auto mide = [&](int k, double& t) {
            t = 1e9;
            for (int j = 0; j < 12; ++j) {
                const double a = ahora();
                if (!G_.capa(0, x.data(), r.data(), p.data(), k, y.data())) return false;
                t = std::min(t, ahora() - a);
            }
            return true;
        };
        double t1, t8;
        double su = 1e9;  // el mínimo de 4 (la primera vez incluye preparar la memoria, y el equipo puede estar ocupado)
        for (int j = 0; j < 4; ++j) {
            const double a = ahora();
            for (int i = 0; i < 8; ++i)
                if (!G_.subir(i, reg.data())) return false;
            if (!G_.capa(0, x.data(), r.data(), p.data(), 8, y.data())) return false;
            su = std::min(su, ahora() - a);
        }
        if (!mide(1, t1) || !mide(8, t8)) return false;
        for (const float v : y)
            if (!std::isfinite(v)) return false;
        R.g = std::max(1e-7, (t8 - t1) / 7), R.f = std::max(1e-6, t1 - R.g), subida = std::max(1e-5, (su - t8) / 8);
        return true;
    }
#else
    bool encender(const int8_t*, const float*, Modo, int, const std::wstring&) { motivo = "la vía de tarjeta de video sólo existe en Windows"; return false; }
    void elegir(int, const std::vector<int>&, std::vector<int>& van) { van.clear(); }
    bool empezar(int, const float*, const std::vector<int>&, const float*) { return false; }
    bool terminar(float*) { return false; }
    void visto(int, int, const uint8_t*) {}
    void cpu(int, double) {}
#endif
};

}  // namespace ng::piezas
