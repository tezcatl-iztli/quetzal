// Nex Gen (Claude) — nucleo/hilos.hpp
// Piscina de hilos persistente (docs/09 §6): sustituye a OpenMP en los núcleos de base 3. OpenMP y los std::thread
// de otro motor en el mismo proceso se estorbaban (medido: 4 hilos 3–5× más lentos tras una llamada de Gemini).
//   · Los obreros se crean una vez (a demanda, hasta el máximo pedido) y esperan girando ~NG_ESPERA_US µs (500 por
//     defecto) antes de dormirse en una variable de condición: entre llamadas seguidas no hay que despertar a nadie.
//   · El hilo que llama trabaja como hilo 0.
//   · Cada llamada la confirman TODOS los obreros (también los que no participan) antes de volver: así nadie está
//     leyendo la tarea cuando la llamada siguiente la reescribe.
//   · Por defecto (NG_FIJAR_HILOS=0 lo apaga): cada hilo a un núcleo FÍSICO distinto, en su hilo lógico más rápido MEDIDO (el que llama al
//     primero del plan, el obrero i al i-ésimo; nucleo/sondeo.hpp). Con reparto estático la pasada espera al trozo más
//     lento: en este equipo el lógico 0 va 7× más lento por interrupciones (docs/24 §5).
#pragma once
#include <immintrin.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "sondeo.hpp"

namespace ng {

// docs/52: NG_DAZ=1 pone «desnormalizados a cero» (DAZ) y «resultados diminutos a cero» (FTZ) en el hilo que llama y
// en los obreros. En este procesador una operación con un desnormalizado cuesta ~100 ciclos (asistencia de
// microcódigo); los estados de la memoria recurrente decaen hasta ese rango. Apagado por defecto: cambia el resultado
// sólo en cantidades por debajo de 10⁻³⁸, pero no es la aritmética IEEE estricta.
inline bool daz_activo() {
    static const bool a = [] { const char* e = std::getenv("NG_DAZ"); return e && std::atoi(e) != 0; }();
    return a;
}
inline void poner_daz() {
    if (daz_activo()) _mm_setcsr(_mm_getcsr() | 0x8040u);  // FTZ (bit 15) y DAZ (bit 6)
}

class Piscina {
public:
    using Tarea = std::function<void(int, int)>;  // (hilo, hilos)
    Piscina() {
        const char* e = std::getenv("NG_ESPERA_US");
        espera_us_ = e ? std::atoi(e) : 500;
        const char* f = std::getenv("NG_FIJAR_HILOS");
        fijar_ = !f || std::atoi(f) != 0;  // por defecto sí (docs/24 §5: mediana del cálculo 0,79 → 0,40 s/token)
        if (fijar_) plan_fijacion();  // se mide aquí, antes de que exista ningún obrero girando
    }
    ~Piscina() {
        {
            std::lock_guard<std::mutex> l(mx_);
            fin_.store(true);
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& t : obreros_) t.join();
    }
    Piscina(const Piscina&) = delete;
    Piscina& operator=(const Piscina&) = delete;

    // f(hilo, hilos) en nt hilos (el que llama es el 0); vuelve cuando todos han terminado
    void ejecutar(int nt, const Tarea& f) {
        if (nt <= 1) { f(0, 1); return; }
        std::lock_guard<std::mutex> unico(llamada_);  // una llamada a la vez
        poner_daz();  // (sólo con NG_DAZ=1) el hilo que llama; barato: una lectura y una escritura de MXCSR
        if (fijar_ && !fijado_llamante_) fijado_llamante_ = true, fijar_a_nucleo(0);  // el que llama es el hilo 0: núcleo 0
        // un obrero nuevo arranca con la generación de AHORA: si arrancara en 0 con gen_ ≥ 1 saldría de la espera antes
        // de que se escriban tarea_/nt_/pendientes_ (carrera; nota de Gemini 2026-12-08 §7, reproducida en una prueba
        // de estrés: trozos perdidos y duplicados, pendientes_ = −2, llamada a una función ya terminada)
        while (static_cast<int>(obreros_.size()) < nt - 1) {
            const int i = static_cast<int>(obreros_.size()) + 1;
            const uint64_t g0 = gen_.load(std::memory_order_acquire);
            obreros_.emplace_back([this, i, g0] { bucle(i, g0); });
        }
        tarea_ = &f;
        nt_ = nt;
        pendientes_.store(static_cast<int>(obreros_.size()), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> l(mx_);
            gen_.fetch_add(1, std::memory_order_release);
        }
        if (dormidos_.load(std::memory_order_acquire) > 0) cv_.notify_all();
        f(0, nt);
        while (pendientes_.load(std::memory_order_acquire) != 0) _mm_pause();
    }
    int obreros() const { return static_cast<int>(obreros_.size()); }

private:
    void bucle(int i, uint64_t g0) {
        if (fijar_) fijar_a_nucleo(i);  // obrero i → núcleo físico i (nucleo/sondeo.hpp)
        poner_daz();
        uint64_t visto = g0;
        for (;;) {
            const auto t0 = std::chrono::steady_clock::now();
            unsigned k = 0;
            while (gen_.load(std::memory_order_acquire) == visto) {
                _mm_pause();
                if ((++k & 255u) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(espera_us_)) {
                    std::unique_lock<std::mutex> l(mx_);
                    dormidos_.fetch_add(1, std::memory_order_acq_rel);
                    cv_.wait(l, [&] { return gen_.load(std::memory_order_acquire) != visto; });
                    dormidos_.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
            visto = gen_.load(std::memory_order_acquire);
            if (fin_.load()) return;
            if (i < nt_) (*tarea_)(i, nt_);
            pendientes_.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    std::vector<std::thread> obreros_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> pendientes_{0}, dormidos_{0};
    std::atomic<bool> fin_{false};
    const Tarea* tarea_ = nullptr;
    int nt_ = 0, espera_us_ = 500;
    bool fijar_ = false, fijado_llamante_ = false;
    std::mutex mx_, llamada_;
    std::condition_variable cv_;
};

inline Piscina& piscina() {
    static Piscina p;
    return p;
}
// reparto estático de [0, n) entre nt hilos
inline void tramo(int n, int th, int nt, int& a, int& b) {
    a = static_cast<int>(static_cast<long long>(n) * th / nt), b = static_cast<int>(static_cast<long long>(n) * (th + 1) / nt);
}

}  // namespace ng
