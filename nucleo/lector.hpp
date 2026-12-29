// Nex Gen (Claude) — nucleo/lector.hpp
// Lectura de pesos desde disco en automático según el disco: HDD o SSD (docs/11). Sólo Windows; sólo LEE.
//   · Detección: Windows dice si el disco «penaliza las búsquedas» (StorageDeviceSeekPenaltyProperty: gira = HDD) y
//     por qué bus va. Por USB el puente a veces no contesta: por eso manda la MEDIDA, no lo que se informa.
//   · Calibración (≈ 2–3 s, sobre el propio archivo, sin caché del sistema): MEDIANA de 40 lecturas aleatorias de
//     4 KB una tras otra (un atasco suelto no la mueve), lecturas por segundo con 1…32 lectores, MB/s en bloques de
//     4 MB. HDD si la mediana es ≥ 2 ms (un disco que gira: 5–20 ms; un SSD: 0,05–0,3 ms).
//   · Política:
//       HDD  (lectura aleatoria ≥ 2 ms): ORDENAR los pedidos por posición, FUSIONAR los que quedan a menos de un
//            «hueco» (lo que el disco lee en media búsqueda: ms_aleatoria/2 × MB/s), y pocos lectores (los que dé la
//            calibración, ≤ 4): muchos lectores rompen el barrido del cabezal.
//       SSD  (< 2 ms): sin ordenar; lectores = la cola más corta que da ≥ 90 % de las lecturas por segundo máximas;
//            se fusiona sólo lo contiguo o casi (hueco pequeño).
//   Todo se puede forzar con NG_DISCO=hdd|ssd y NG_LECTORES=n.
#pragma once
#ifdef _WIN32
#include <windows.h>
#include <winioctl.h>
#else
#include "win32_posix.hpp"  // docs/116: lo de Windows que usa esto, sobre POSIX
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "sondeo.hpp"

namespace ng {

enum class TipoDisco { hdd, ssd };

struct PerfilDisco {
    TipoDisco tipo = TipoDisco::ssd;
    int informado = -1;          // lo que dice Windows: 1 = penaliza búsquedas (HDD), 0 = no (SSD), −1 = no contesta
    int bus = -1;                // STORAGE_BUS_TYPE (7 = USB, 17 = NVMe, 11 = SATA…)
    double ms_aleatoria = 0;     // una lectura aleatoria de 4 KB con 1 lector
    double iops[6] = {0};        // lecturas de 4 KB por segundo con 1, 2, 4, 8, 16, 32 lectores
    double mbs_bloque = 0;       // MB/s con bloques de 4 MB
    int lectores = 1;            // los que se usarán
    bool ordenar = false;        // ordenar los pedidos por posición
    uint64_t hueco = 0;          // fusionar pedidos separados por menos de esto (bytes)
    std::string resumen() const {
        char b[400];
        std::snprintf(b, sizeof b,
                      "%s (Windows: %s; bus %d): 4 KB aleatorio %.2f ms; lecturas/s con 1/2/4/8/16/32 lectores: %.0f/%.0f/%.0f/%.0f/%.0f/%.0f; "
                      "bloques de 4 MB %.0f MB/s → %d lectores, %s, fusionar huecos < %llu KB",
                      tipo == TipoDisco::hdd ? "HDD" : "SSD", informado == 1 ? "gira" : informado == 0 ? "no gira" : "no contesta", bus, ms_aleatoria,
                      iops[0], iops[1], iops[2], iops[3], iops[4], iops[5], mbs_bloque, lectores, ordenar ? "ordenando" : "sin ordenar",
                      static_cast<unsigned long long>(hueco / 1024));
        return b;
    }
};

namespace detalle_lector {
inline double ahora() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline HANDLE abrir_sin_cache(const std::string& ruta) {
    return CreateFileA(ruta.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                       FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, nullptr);
}
inline bool leer_en(HANDLE h, uint64_t pos, void* buf, DWORD n) {
    OVERLAPPED ov{};
    ov.Offset = static_cast<DWORD>(pos), ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
    DWORD got = 0;
    return ReadFile(h, buf, n, &got, &ov) && got == n;
}
// lo que dice Windows del disco donde está el archivo
inline void informado(const std::string& ruta, int& gira, int& bus) {
    gira = -1, bus = -1;
#ifndef _WIN32
    (void)ruta;  // docs/116: fuera de Windows manda la medida (la calibración), como cuando el puente USB no contesta
#else
    char vol[MAX_PATH];
    if (!GetVolumePathNameA(ruta.c_str(), vol, MAX_PATH)) return;
    std::string v = vol;  // "E:\" → "\\.\E:"
    if (v.size() < 2 || v[1] != ':') return;
    const std::string dev = std::string("\\\\.\\") + v.substr(0, 2);
    HANDLE h = CreateFileA(dev.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return;
    STORAGE_PROPERTY_QUERY q{};
    q.PropertyId = StorageDeviceSeekPenaltyProperty, q.QueryType = PropertyStandardQuery;
    DEVICE_SEEK_PENALTY_DESCRIPTOR sp{};
    DWORD n = 0;
    if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, &sp, sizeof sp, &n, nullptr) && n >= sizeof sp) gira = sp.IncursSeekPenalty ? 1 : 0;
    q.PropertyId = StorageDeviceProperty;
    alignas(8) uint8_t buf[1024];
    if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, buf, sizeof buf, &n, nullptr) && n >= sizeof(STORAGE_DEVICE_DESCRIPTOR))
        bus = static_cast<int>(reinterpret_cast<STORAGE_DEVICE_DESCRIPTOR*>(buf)->BusType);
    CloseHandle(h);
#endif
}
// lecturas aleatorias de `bloque` bytes durante `seg` s con `hilos` lectores → (lecturas por segundo, MB/s)
inline std::pair<double, double> rafaga(const std::string& ruta, uint64_t tam, int hilos, uint64_t bloque, double seg, uint64_t semilla) {
    std::atomic<uint64_t> n{0};
    std::atomic<bool> parar{false};
    std::vector<std::thread> th;
    const uint64_t huecos = (tam - bloque) / 4096;
    for (int i = 0; i < hilos; ++i)
        th.emplace_back([&, i] {
            HANDLE h = abrir_sin_cache(ruta);
            void* buf = VirtualAlloc(nullptr, bloque, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            std::mt19937_64 g(semilla * 1000003 + i);
            while (!parar.load(std::memory_order_relaxed))
                if (leer_en(h, (g() % huecos) * 4096, buf, static_cast<DWORD>(bloque))) n++;
                else break;
            VirtualFree(buf, 0, MEM_RELEASE);
            CloseHandle(h);
        });
    const double t0 = ahora();
    // al menos `seg` segundos y al menos 4 lecturas por lector (un atasco suelto no deja la medida en 0)
    while (ahora() - t0 < seg || (n.load() < static_cast<uint64_t>(4 * hilos) && ahora() - t0 < 20 * seg))
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    parar = true;
    for (auto& x : th) x.join();
    const double t = ahora() - t0;
    return {n.load() / t, n.load() * static_cast<double>(bloque) / t / 1e6};
}
// mediana del tiempo de `veces` lecturas aleatorias de 4 KB, una tras otra (ms)
inline double latencia_mediana(const std::string& ruta, uint64_t tam, int veces) {
    HANDLE h = abrir_sin_cache(ruta);
    if (h == INVALID_HANDLE_VALUE) return 1e3;
    void* buf = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    std::mt19937_64 g(4242);
    const uint64_t huecos = (tam - 4096) / 4096;
    for (int i = 0; i < 3; ++i) leer_en(h, (g() % huecos) * 4096, buf, 4096);  // calentar
    std::vector<double> ms;
    for (int i = 0; i < veces; ++i) {
        const double t0 = ahora();
        leer_en(h, (g() % huecos) * 4096, buf, 4096);
        ms.push_back((ahora() - t0) * 1e3);
    }
    VirtualFree(buf, 0, MEM_RELEASE);
    CloseHandle(h);
    std::nth_element(ms.begin(), ms.begin() + ms.size() / 2, ms.end());
    return ms[ms.size() / 2];
}
}  // namespace detalle_lector

// mide el disco donde está `ruta` (un archivo grande: se leen sitios al azar de él) y elige la política
inline PerfilDisco perfilar_disco(const std::string& ruta, double seg_por_prueba = 0.35) {
    using namespace detalle_lector;
    PerfilDisco p;
    informado(ruta, p.informado, p.bus);
    HANDLE h = abrir_sin_cache(ruta);
    LARGE_INTEGER tam{};
    if (h != INVALID_HANDLE_VALUE) GetFileSizeEx(h, &tam), CloseHandle(h);
    const uint64_t T = static_cast<uint64_t>(tam.QuadPart);
    if (T < (64ull << 20)) {  // archivo pequeño: no hay nada que medir con sentido; se fía de Windows
        p.tipo = p.informado == 1 ? TipoDisco::hdd : TipoDisco::ssd;
    } else {
        p.ms_aleatoria = latencia_mediana(ruta, T, 40);
        const int q[6] = {1, 2, 4, 8, 16, 32};
        for (int i = 0; i < 6; ++i) p.iops[i] = rafaga(ruta, T, q[i], 4096, seg_por_prueba, 17 + i).first;
        p.mbs_bloque = rafaga(ruta, T, 2, 4u << 20, std::max(1.0, 2 * seg_por_prueba), 99).second;
        p.tipo = p.ms_aleatoria >= 2.0 ? TipoDisco::hdd : TipoDisco::ssd;
        // la cola más corta que da ≥ 90 % del máximo de lecturas por segundo
        const double mx = *std::max_element(p.iops, p.iops + 6);
        for (int i = 0; i < 6; ++i)
            if (p.iops[i] >= 0.9 * mx) { p.lectores = q[i]; break; }
    }
    if (const char* e = std::getenv("NG_DISCO")) p.tipo = std::string(e) == "hdd" ? TipoDisco::hdd : TipoDisco::ssd;
    if (p.tipo == TipoDisco::hdd) {
        p.ordenar = true;
        p.lectores = std::clamp(p.lectores, 1, 4);  // medido (docs/11): ordenadas, 4 lectores es lo mejor en el USB giratorio
        const double mbs = p.mbs_bloque > 0 ? p.mbs_bloque : 80;
        p.hueco = static_cast<uint64_t>(0.5 * p.ms_aleatoria * 1e-3 * mbs * 1e6) / 4096 * 4096;
        p.hueco = std::clamp<uint64_t>(p.hueco, 64u << 10, 4u << 20);
    } else {
        p.ordenar = false;
        p.lectores = std::max(p.lectores, 4);
        p.hueco = 8192;  // sólo lo contiguo o casi
    }
    if (const char* e = std::getenv("NG_LECTORES")) p.lectores = std::max(1, std::atoi(e));
    return p;
}

// Lee pedidos (posición, bytes, destino) del archivo con la política del perfil. Los destinos pueden ser cualquier
// memoria: se lee por páginas alineadas a un búfer propio y se copia. Devuelve false si alguna lectura falla.
// docs/20: los lectores son FIJOS por instancia. Antes cada llamada creaba sus hilos, abría el archivo una vez por
// hilo y pedía un búfer nuevo (VirtualAlloc: páginas sin estrenar, un fallo de página por cada 4 KB) que soltaba al
// terminar; con ≈ 300 llamadas por token eso eran miles de aperturas y cientos de miles de fallos de página. Ahora los
// hilos, los archivos abiertos y los búferes se crean una vez y se reutilizan. Las lecturas y las copias son las mismas.
// Una llamada a la vez por instancia (cerrojo); el hilo que llama trabaja como el lector 0.
class LectorPesos {
public:
    struct Pedido { uint64_t pos; uint32_t n; void* destino; };
    LectorPesos(std::string ruta, PerfilDisco p) : ruta_(std::move(ruta)), p_(p) {}
    LectorPesos(const LectorPesos&) = delete;
    LectorPesos& operator=(const LectorPesos&) = delete;
    ~LectorPesos() {
        {
            std::lock_guard<std::mutex> g(m_);
            parar_ = true;
        }
        cv_.notify_all();
        for (auto& t : hilos_) t.join();
        for (auto& o : obreros_) {
            if (o.buf) VirtualFree(o.buf, 0, MEM_RELEASE);
            if (o.h != INVALID_HANDLE_VALUE) CloseHandle(o.h);
        }
    }
    const PerfilDisco& perfil() const { return p_; }
    uint64_t lecturas_hechas() const { return hechas_; }

    bool leer(std::vector<Pedido>& ped) {
        using namespace detalle_lector;
        if (ped.empty()) return true;
        std::lock_guard<std::mutex> una(llamada_);
        // tramos: grupos de pedidos que se leen con UNA lectura del disco
        std::vector<uint32_t> orden(ped.size());
        for (uint32_t i = 0; i < orden.size(); ++i) orden[i] = i;
        // se ordena siempre para poder fusionar; en SSD el hueco es casi 0 y el orden apenas cambia nada
        std::sort(orden.begin(), orden.end(), [&](uint32_t a, uint32_t b) { return ped[a].pos < ped[b].pos; });
        std::vector<Tramo> tr;  // [a, b) alineado a 4096; pedidos orden[i0..i1)
        const uint64_t tope = p_.tipo == TipoDisco::hdd ? (8ull << 20) : (1ull << 20);  // tamaño máximo de una lectura
        for (uint32_t k = 0; k < orden.size(); ++k) {
            const Pedido& q = ped[orden[k]];
            const uint64_t a = q.pos / 4096 * 4096, b = (q.pos + q.n + 4095) / 4096 * 4096;
            if (!tr.empty() && a <= tr.back().b + p_.hueco && std::max(b, tr.back().b) - tr.back().a <= tope) {
                tr.back().b = std::max(tr.back().b, b), tr.back().i1 = k + 1;
            } else
                tr.push_back({a, b, k, k + 1});
        }
        // los lectores toman los tramos en orden de posición: en HDD eso es el barrido del cabezal; en SSD da igual
        hechas_ += tr.size();
        const int hilos = std::min<int>(p_.lectores, static_cast<int>(tr.size()));
        if (obreros_.empty()) obreros_.resize(static_cast<size_t>(std::max(1, p_.lectores)));
        while (static_cast<int>(hilos_.size()) < hilos - 1) {  // a demanda, una vez
            const int i = static_cast<int>(hilos_.size()) + 1;
            hilos_.emplace_back([this, i] { bucle(i); });
        }
        job_ = {&ped, &orden, &tr};
        sig_ = 0, ok_ = true;
        {
            std::lock_guard<std::mutex> g(m_);
            en_ronda_ = hilos, pendientes_ = hilos - 1, ++ronda_;
        }
        if (hilos > 1) cv_.notify_all();
        trabajar(0);
        if (hilos > 1) {
            std::unique_lock<std::mutex> l(m_);
            cv_fin_.wait(l, [&] { return pendientes_ == 0; });
        }
        return ok_.load();
    }

private:
    struct Tramo { uint64_t a, b; uint32_t i0, i1; };
    struct Obrero { HANDLE h = INVALID_HANDLE_VALUE; void* buf = nullptr; uint64_t cap = 0; };
    struct Trabajo { std::vector<Pedido>* ped = nullptr; std::vector<uint32_t>* orden = nullptr; std::vector<Tramo>* tr = nullptr; };
    void trabajar(int i) {
        using namespace detalle_lector;
        Obrero& o = obreros_[static_cast<size_t>(i)];
        if (o.h == INVALID_HANDLE_VALUE) o.h = abrir_sin_cache(ruta_);
        if (o.h == INVALID_HANDLE_VALUE) { ok_ = false; return; }
        auto& ped = *job_.ped;
        auto& orden = *job_.orden;
        auto& tr = *job_.tr;
        for (size_t j; (j = sig_.fetch_add(1)) < tr.size();) {
            const Tramo& t = tr[j];
            const uint64_t n = t.b - t.a;
            if (n > o.cap) {
                if (o.buf) VirtualFree(o.buf, 0, MEM_RELEASE);
                o.cap = n, o.buf = VirtualAlloc(nullptr, o.cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (!o.buf) { o.cap = 0, ok_ = false; continue; }
            }
            if (!leer_en(o.h, t.a, o.buf, static_cast<DWORD>(n))) {
                // la última página puede pasar del final del archivo: se lee lo que haya
                LARGE_INTEGER tam{};
                GetFileSizeEx(o.h, &tam);
                const uint64_t fin = std::min<uint64_t>(t.b, (static_cast<uint64_t>(tam.QuadPart) + 4095) / 4096 * 4096);
                OVERLAPPED ov{};
                ov.Offset = static_cast<DWORD>(t.a), ov.OffsetHigh = static_cast<DWORD>(t.a >> 32);
                DWORD got = 0;
                if (fin <= t.a || !ReadFile(o.h, o.buf, static_cast<DWORD>(fin - t.a), &got, &ov)) { ok_ = false; continue; }
                // lo leído tiene que cubrir todos los pedidos del tramo: si el archivo es más corto (truncado), los de
                // más allá copiarían bytes viejos del búfer con ok_ = true (nota de Gemini 2026-12-08 §9)
                uint64_t hasta = t.a;
                for (uint32_t k = t.i0; k < t.i1; ++k) hasta = std::max<uint64_t>(hasta, ped[orden[k]].pos + ped[orden[k]].n);
                if (t.a + got < hasta) { ok_ = false; continue; }
            }
            for (uint32_t k = t.i0; k < t.i1; ++k) {
                const Pedido& q = ped[orden[k]];
                std::memcpy(q.destino, static_cast<uint8_t*>(o.buf) + (q.pos - t.a), q.n);
            }
        }
    }
    void bucle(int i) {
        fijar_auxiliar();  // fuera de los lógicos de cálculo (NG_FIJAR_AUX=1; nucleo/sondeo.hpp, docs/25 §2)
        uint64_t vista = 0;
        for (;;) {
            bool toca;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return parar_ || ronda_ != vista; });
                if (parar_) return;
                vista = ronda_, toca = i < en_ronda_;
            }
            if (!toca) continue;
            trabajar(i);
            {
                std::lock_guard<std::mutex> g(m_);
                if (--pendientes_ == 0) cv_fin_.notify_all();
            }
        }
    }
    std::string ruta_;
    PerfilDisco p_;
    uint64_t hechas_ = 0;
    std::mutex llamada_, m_;
    std::condition_variable cv_, cv_fin_;
    std::vector<std::thread> hilos_;
    std::vector<Obrero> obreros_;
    Trabajo job_;
    std::atomic<size_t> sig_{0};
    std::atomic<bool> ok_{true};
    uint64_t ronda_ = 0;
    int en_ronda_ = 0, pendientes_ = 0;
    bool parar_ = false;
};

}  // namespace ng
