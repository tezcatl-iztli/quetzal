// Nex Gen (Claude) — nucleo/sondeo.hpp  (pieza automática; docs/24 §5)
// Qué equipo es: juego de instrucciones (CPUID + XGETBV), topología real (núcleos físicos, hilos lógicos de cada uno,
// clase de eficiencia P/E), cachés y memoria. Se mide una vez por proceso.
// Origen: AetherSymplecta, `HardwareProbe` (aether_organism_bootstrap.hpp). Escalón sobre el original:
//   · el original contaba hilos LÓGICOS como núcleos y shm_ipc.hpp suponía que los físicos eran 0, 2, 4, 6; aquí la
//     topología sale de GetLogicalProcessorInformationEx (máscara de cada núcleo físico, con su grupo);
//   · añade AVX-VNNI, AVX512-VNNI, BMI2, F16C, POPCNT, la clase de eficiencia de cada núcleo y la página grande;
//   · el uso automático es fijar cada hilo de cálculo a un núcleo físico DISTINTO (nucleo/hilos.hpp): dos hilos de
//     cálculo en los dos lógicos de un mismo núcleo van a media velocidad (docs/24 §5, medido).
#pragma once
#include <cpuid.h>
#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#ifdef __linux__
#include <sched.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <thread>
#endif

namespace ng {

struct Equipo {
    std::string marca;
    bool sse42 = false, popcnt = false, avx = false, avx2 = false, fma = false, f16c = false, bmi2 = false;
    bool avx_vnni = false, avx512f = false, avx512bw = false, avx512_vnni = false;
    bool so_avx = false, so_avx512 = false;  // el sistema guarda los registros (XCR0)
    int logicos = 0;
    struct Nucleo {
        uint16_t grupo = 0;
        uint64_t mascara = 0;  // hilos lógicos del núcleo dentro de su grupo
        int eficiencia = 0;    // clase de eficiencia (mayor = más rápido en equipos híbridos)
        int hilos() const { return __builtin_popcountll(mascara); }
    };
    std::vector<Nucleo> nucleos;  // físicos, en orden del sistema; si hay clases, los más rápidos primero
    uint64_t l1d = 0, l2 = 0, l3 = 0;
    uint64_t ram_total = 0, ram_libre = 0;
    uint64_t pagina_grande = 0;
    int fisicos() const { return static_cast<int>(nucleos.size()); }
    bool avx2_usable() const { return avx2 && fma && so_avx; }
    bool avx512_usable() const { return avx512f && so_avx512; }
};

inline Equipo sondear() {
    Equipo E;
    unsigned a, b, c, d;
    if (__get_cpuid(0x80000000u, &a, &b, &c, &d) && a >= 0x80000004u) {
        char m[49] = {};
        for (unsigned i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002u + i, &a, &b, &c, &d);
            std::memcpy(m + 16 * i, &a, 4), std::memcpy(m + 16 * i + 4, &b, 4), std::memcpy(m + 16 * i + 8, &c, 4), std::memcpy(m + 16 * i + 12, &d, 4);
        }
        E.marca = m;
        while (!E.marca.empty() && E.marca.back() == ' ') E.marca.pop_back();
        E.marca.erase(0, E.marca.find_first_not_of(' '));
    }
    if (__get_cpuid(1, &a, &b, &c, &d)) {
        E.sse42 = c >> 20 & 1, E.popcnt = c >> 23 & 1, E.avx = c >> 28 & 1, E.fma = c >> 12 & 1, E.f16c = c >> 29 & 1;
        const bool osxsave = c >> 27 & 1;
        if (osxsave) {
            uint32_t lo = 0, hi = 0;  // XGETBV a mano: _xgetbv exige -mxsave y el agente (nucleo/agente.hpp) se compila SIN AVX2
            __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
            const uint64_t xcr0 = (static_cast<uint64_t>(hi) << 32) | lo;
            E.so_avx = (xcr0 & 0x6) == 0x6;
            E.so_avx512 = (xcr0 & 0xE6) == 0xE6;
        }
    }
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        E.avx2 = b >> 5 & 1, E.bmi2 = b >> 8 & 1, E.avx512f = b >> 16 & 1, E.avx512bw = b >> 30 & 1, E.avx512_vnni = c >> 11 & 1;
        if (a >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d)) E.avx_vnni = a >> 4 & 1;
    }
#ifdef _WIN32
    DWORD n = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &n);
    std::vector<uint8_t> buf(n);
    if (n && GetLogicalProcessorInformationEx(RelationAll, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &n)) {
        for (DWORD o = 0; o < n;) {
            const auto* p = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + o);
            if (p->Relationship == RelationProcessorCore) {
                Equipo::Nucleo k;
                k.grupo = p->Processor.GroupMask[0].Group;
                k.mascara = p->Processor.GroupMask[0].Mask;
                k.eficiencia = p->Processor.EfficiencyClass;
                E.nucleos.push_back(k);
                E.logicos += k.hilos();
            } else if (p->Relationship == RelationCache) {
                const auto& ca = p->Cache;
                if (ca.Level == 1 && ca.Type != CacheInstruction && !E.l1d) E.l1d = ca.CacheSize;
                if (ca.Level == 2 && !E.l2) E.l2 = ca.CacheSize;
                if (ca.Level == 3) E.l3 = std::max<uint64_t>(E.l3, ca.CacheSize);
            }
            o += p->Size;
        }
    }
    std::stable_sort(E.nucleos.begin(), E.nucleos.end(), [](const Equipo::Nucleo& x, const Equipo::Nucleo& y) { return x.eficiencia > y.eficiencia; });
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) E.ram_total = ms.ullTotalPhys, E.ram_libre = ms.ullAvailPhys;
    E.pagina_grande = GetLargePageMinimum();
#endif
#ifdef __linux__
    {  // docs/116: la misma topología desde /sys (núcleo físico = paquete + core_id; máscara de lógicos por grupo de 64)
        auto leer = [](const std::string& r) {
            std::ifstream f(r);
            std::string s;
            std::getline(f, s);
            return s;
        };
        auto lista = [](const std::string& s) {  // «0-3,8,10-11» → {0,1,2,3,8,10,11}
            std::vector<int> v;
            size_t i = 0;
            while (i < s.size()) {
                const size_t j = s.find(',', i);
                const std::string t = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
                const size_t g = t.find('-');
                const int a = std::atoi(t.c_str()), b = g == std::string::npos ? a : std::atoi(t.c_str() + g + 1);
                for (int x = a; x <= b && !t.empty(); ++x) v.push_back(x);
                if (j == std::string::npos) break;
                i = j + 1;
            }
            return v;
        };
        const std::string base = "/sys/devices/system/cpu/";
        std::vector<int> rapidos;  // Intel híbrido: los núcleos P están en cpu_core
        if (const std::string c = leer("/sys/devices/cpu_core/cpus"); !c.empty()) rapidos = lista(c);
        std::map<std::pair<int, int>, size_t> donde;
        for (int cpu : lista(leer(base + "online"))) {
            const std::string b = base + "cpu" + std::to_string(cpu) + "/";
            const int paq = std::atoi(leer(b + "topology/physical_package_id").c_str()), nuc = std::atoi(leer(b + "topology/core_id").c_str());
            auto it = donde.find({paq, nuc});
            if (it == donde.end()) {
                Equipo::Nucleo k;
                k.grupo = static_cast<uint16_t>(cpu / 64);
                const std::string cap = leer(b + "cpu_capacity");  // ARM grande/pequeño
                k.eficiencia = !cap.empty() ? std::atoi(cap.c_str()) : (std::find(rapidos.begin(), rapidos.end(), cpu) != rapidos.end() ? 1 : 0);
                it = donde.emplace(std::make_pair(paq, nuc), E.nucleos.size()).first;
                E.nucleos.push_back(k);
            }
            Equipo::Nucleo& k = E.nucleos[it->second];
            if (k.grupo == cpu / 64) k.mascara |= uint64_t(1) << (cpu % 64), ++E.logicos;
        }
        for (int i = 0; i < 8; ++i) {
            const std::string b = base + "cpu0/cache/index" + std::to_string(i) + "/";
            const std::string nivel = leer(b + "level"), tipo = leer(b + "type"), tam = leer(b + "size");
            if (nivel.empty()) break;
            uint64_t t = std::strtoull(tam.c_str(), nullptr, 10);
            if (!tam.empty() && (tam.back() == 'K' || tam.back() == 'k')) t <<= 10;
            if (!tam.empty() && tam.back() == 'M') t <<= 20;
            if (nivel == "1" && tipo != "Instruction" && !E.l1d) E.l1d = t;
            if (nivel == "2" && !E.l2) E.l2 = t;
            if (nivel == "3") E.l3 = std::max<uint64_t>(E.l3, t);
        }
        std::stable_sort(E.nucleos.begin(), E.nucleos.end(), [](const Equipo::Nucleo& x, const Equipo::Nucleo& y) { return x.eficiencia > y.eficiencia; });
        std::ifstream f("/proc/meminfo");
        for (std::string l; std::getline(f, l);) {  // línea a línea: las de HugePages_* no llevan unidad
            char k[64] = {};
            unsigned long long v = 0;
            if (std::sscanf(l.c_str(), "%63s %llu", k, &v) != 2) continue;
            if (!std::strcmp(k, "MemTotal:")) E.ram_total = v * 1024;
            if (!std::strcmp(k, "MemAvailable:")) E.ram_libre = v * 1024;
            if (!std::strcmp(k, "Hugepagesize:")) E.pagina_grande = v * 1024;
        }
    }
#endif
    return E;
}
inline const Equipo& equipo() {
    static const Equipo E = sondear();
    return E;
}
inline std::string describir(const Equipo& E) {
    char s[512];
    std::snprintf(s, sizeof s, "%s; %d núcleos físicos, %d hilos lógicos; L1d %llu KB, L2 %llu KB, L3 %llu MB; RAM %.1f GB (libre %.1f); %s%s%s%s%s%s%s",
                  E.marca.c_str(), E.fisicos(), E.logicos, static_cast<unsigned long long>(E.l1d >> 10), static_cast<unsigned long long>(E.l2 >> 10),
                  static_cast<unsigned long long>(E.l3 >> 20), E.ram_total / 1073741824.0, E.ram_libre / 1073741824.0, E.avx2_usable() ? "AVX2+FMA" : "sin AVX2",
                  E.f16c ? " F16C" : "", E.bmi2 ? " BMI2" : "", E.avx_vnni ? " AVX-VNNI" : "", E.avx512_usable() ? " AVX-512" : "",
                  E.avx512_vnni ? " AVX512-VNNI" : "", E.sse42 ? " SSE4.2" : "");
    return s;
}

#ifdef _WIN32
// Rendimiento MEDIDO de cada hilo lógico: ~2 ms de FMA de 256 bits (12 cadenas en registros, 1 FMA por ciclo en el
// 7320U) con el hilo fijado a ese lógico. No se supone nada: en este equipo el lógico 0 pasa el 45 % del tiempo
// atendiendo interrupciones en reposo y da 0,56 FMA/ns frente a 3,9 los demás (docs/24 §5).
struct Logico { uint16_t grupo = 0; int numero = 0; int nucleo = 0; double fma_ns = 0; };
__attribute__((target("avx2,fma"))) inline double fma_por_ns(long vueltas) {  // sólo se llama si el equipo tiene AVX2+FMA
    __m256 a0 = _mm256_set1_ps(1.00f), a1 = _mm256_set1_ps(1.01f), a2 = _mm256_set1_ps(1.02f), a3 = _mm256_set1_ps(1.03f);
    __m256 a4 = _mm256_set1_ps(1.04f), a5 = _mm256_set1_ps(1.05f), a6 = _mm256_set1_ps(1.06f), a7 = _mm256_set1_ps(1.07f);
    __m256 a8 = _mm256_set1_ps(1.08f), a9 = _mm256_set1_ps(1.09f), aa = _mm256_set1_ps(1.10f), ab = _mm256_set1_ps(1.11f);
    const __m256 m = _mm256_set1_ps(0.999999f), c = _mm256_set1_ps(1e-7f);
    LARGE_INTEGER f, t0, t1;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t0);
    for (long i = 0; i < vueltas; ++i) {
        a0 = _mm256_fmadd_ps(a0, m, c), a1 = _mm256_fmadd_ps(a1, m, c), a2 = _mm256_fmadd_ps(a2, m, c), a3 = _mm256_fmadd_ps(a3, m, c);
        a4 = _mm256_fmadd_ps(a4, m, c), a5 = _mm256_fmadd_ps(a5, m, c), a6 = _mm256_fmadd_ps(a6, m, c), a7 = _mm256_fmadd_ps(a7, m, c);
        a8 = _mm256_fmadd_ps(a8, m, c), a9 = _mm256_fmadd_ps(a9, m, c), aa = _mm256_fmadd_ps(aa, m, c), ab = _mm256_fmadd_ps(ab, m, c);
    }
    QueryPerformanceCounter(&t1);
    __m256 t = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
    t = _mm256_add_ps(t, _mm256_add_ps(_mm256_add_ps(a8, a9), _mm256_add_ps(aa, ab)));
    alignas(32) float x[8];
    _mm256_store_ps(x, t);
    volatile float sumidero = x[0];
    (void)sumidero;
    const double s = static_cast<double>(t1.QuadPart - t0.QuadPart) / f.QuadPart;
    return s > 0 ? 12.0 * vueltas / s / 1e9 : 0;
}
inline std::vector<Logico> medir_logicos(int repeticiones = 3) {
    const Equipo& E = equipo();
    std::vector<Logico> L;
    GROUP_AFFINITY antes{};
    GetThreadGroupAffinity(GetCurrentThread(), &antes);
    for (int k = 0; k < E.fisicos(); ++k)
        for (int b = 0; b < 64; ++b)
            if ((E.nucleos[k].mascara >> b) & 1) {
                Logico x;
                x.grupo = E.nucleos[k].grupo, x.numero = b, x.nucleo = k;
                GROUP_AFFINITY g{};
                g.Group = x.grupo, g.Mask = static_cast<KAFFINITY>(1) << b;
                SetThreadGroupAffinity(GetCurrentThread(), &g, nullptr);
                Sleep(0);
                for (int r = 0; r < repeticiones; ++r) x.fma_ns = std::max(x.fma_ns, fma_por_ns(600'000));  // ≈ 2 ms
                L.push_back(x);
            }
    SetThreadGroupAffinity(GetCurrentThread(), &antes, nullptr);
    return L;
}
// Plan de fijación: un hilo lógico por núcleo físico (el MÁS RÁPIDO medido de ese núcleo), núcleos ordenados de más a
// menos rápido. El hilo de cálculo k va al elemento k (módulo el tamaño).
inline const std::vector<Logico>& plan_fijacion() {
    static const std::vector<Logico> P = [] {
        const auto L = medir_logicos();
        std::vector<Logico> mejor(equipo().fisicos());
        for (const auto& x : L)
            if (x.fma_ns > mejor[x.nucleo].fma_ns) mejor[x.nucleo] = x;
        std::stable_sort(mejor.begin(), mejor.end(), [](const Logico& a, const Logico& b) { return a.fma_ns > b.fma_ns; });
        return mejor;
    }();
    return P;
}
// fija el hilo actual al hilo lógico k del plan (núcleos físicos distintos, el lógico más rápido de cada uno)
inline bool fijar_a_nucleo(int k) {
    const auto& P = plan_fijacion();
    if (P.empty()) return false;
    const auto& x = P[static_cast<size_t>(k) % P.size()];
    GROUP_AFFINITY g{};
    g.Group = x.grupo, g.Mask = static_cast<KAFFINITY>(1) << x.numero;
    return SetThreadGroupAffinity(GetCurrentThread(), &g, nullptr) != 0;
}
// Hilos AUXILIARES (lectores del disco, adelanto, n-gramas; docs/25 §2): a los lógicos que el plan de cálculo deja
// libres y que no son lentos (≥ la mitad del más rápido; aquí excluye el lógico 0). Así nunca le quitan su lógico a un
// hilo de cálculo (con reparto estático, la pasada espera al trozo más lento). Si no queda ninguno, no se fija.
// Se activa con NG_FIJAR_AUX=1.
inline bool aux_activo() {
    static const bool a = [] { const char* e = std::getenv("NG_FIJAR_AUX"); return e && std::atoi(e) != 0; }();
    return a;
}
inline bool fijar_auxiliar() {
    if (!aux_activo()) return false;
    static const std::pair<uint16_t, uint64_t> M = [] {
        const auto& P = plan_fijacion();
        const auto L = medir_logicos(1);
        double mx = 0;
        for (const auto& x : L) mx = std::max(mx, x.fma_ns);
        uint64_t m = 0;
        uint16_t g = P.empty() ? 0 : P[0].grupo;
        for (const auto& x : L) {
            if (x.grupo != g || x.fma_ns < 0.5 * mx) continue;
            bool del_plan = false;
            for (const auto& p : P) del_plan |= p.grupo == x.grupo && p.numero == x.numero;
            if (!del_plan) m |= uint64_t(1) << x.numero;
        }
        return std::pair<uint16_t, uint64_t>{g, m};
    }();
    if (!M.second) return false;
    GROUP_AFFINITY ga{};
    ga.Group = M.first, ga.Mask = static_cast<KAFFINITY>(M.second);
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
}
#elif defined(__linux__)
// docs/116: lo mismo en Linux. Un «lógico» es la CPU grupo·64 + numero; se fija con sched_setaffinity (pid 0 = este hilo).
struct Logico { uint16_t grupo = 0; int numero = 0; int nucleo = 0; double fma_ns = 0; };
__attribute__((target("avx2,fma"))) inline double fma_por_ns(long vueltas) {
    __m256 a0 = _mm256_set1_ps(1.00f), a1 = _mm256_set1_ps(1.01f), a2 = _mm256_set1_ps(1.02f), a3 = _mm256_set1_ps(1.03f);
    __m256 a4 = _mm256_set1_ps(1.04f), a5 = _mm256_set1_ps(1.05f), a6 = _mm256_set1_ps(1.06f), a7 = _mm256_set1_ps(1.07f);
    __m256 a8 = _mm256_set1_ps(1.08f), a9 = _mm256_set1_ps(1.09f), aa = _mm256_set1_ps(1.10f), ab = _mm256_set1_ps(1.11f);
    const __m256 m = _mm256_set1_ps(0.999999f), c = _mm256_set1_ps(1e-7f);
    const auto t0 = std::chrono::steady_clock::now();
    for (long i = 0; i < vueltas; ++i) {
        a0 = _mm256_fmadd_ps(a0, m, c), a1 = _mm256_fmadd_ps(a1, m, c), a2 = _mm256_fmadd_ps(a2, m, c), a3 = _mm256_fmadd_ps(a3, m, c);
        a4 = _mm256_fmadd_ps(a4, m, c), a5 = _mm256_fmadd_ps(a5, m, c), a6 = _mm256_fmadd_ps(a6, m, c), a7 = _mm256_fmadd_ps(a7, m, c);
        a8 = _mm256_fmadd_ps(a8, m, c), a9 = _mm256_fmadd_ps(a9, m, c), aa = _mm256_fmadd_ps(aa, m, c), ab = _mm256_fmadd_ps(ab, m, c);
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    __m256 t = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)), _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
    t = _mm256_add_ps(t, _mm256_add_ps(_mm256_add_ps(a8, a9), _mm256_add_ps(aa, ab)));
    alignas(32) float x[8];
    _mm256_store_ps(x, t);
    volatile float sumidero = x[0];
    (void)sumidero;
    return s > 0 ? 12.0 * vueltas / s / 1e9 : 0;
}
inline bool fijar_cpus(const std::vector<int>& cpus) {
    cpu_set_t s;
    CPU_ZERO(&s);
    for (int c : cpus) CPU_SET(c, &s);
    return sched_setaffinity(0, sizeof s, &s) == 0;
}
inline std::vector<Logico> medir_logicos(int repeticiones = 3) {
    const Equipo& E = equipo();
    std::vector<Logico> L;
    if (!E.avx2_usable()) return L;
    cpu_set_t antes;
    CPU_ZERO(&antes);
    sched_getaffinity(0, sizeof antes, &antes);
    for (int k = 0; k < E.fisicos(); ++k)
        for (int b = 0; b < 64; ++b)
            if ((E.nucleos[k].mascara >> b) & 1) {
                Logico x;
                x.grupo = E.nucleos[k].grupo, x.numero = b, x.nucleo = k;
                if (!fijar_cpus({x.grupo * 64 + b})) continue;
                std::this_thread::yield();
                for (int r = 0; r < repeticiones; ++r) x.fma_ns = std::max(x.fma_ns, fma_por_ns(600'000));  // ≈ 2 ms
                L.push_back(x);
            }
    sched_setaffinity(0, sizeof antes, &antes);
    return L;
}
inline const std::vector<Logico>& plan_fijacion() {
    static const std::vector<Logico> P = [] {
        const auto L = medir_logicos();
        std::vector<Logico> mejor(equipo().fisicos());
        for (const auto& x : L)
            if (x.fma_ns > mejor[x.nucleo].fma_ns) mejor[x.nucleo] = x;
        std::stable_sort(mejor.begin(), mejor.end(), [](const Logico& a, const Logico& b) { return a.fma_ns > b.fma_ns; });
        if (L.empty()) mejor.clear();
        return mejor;
    }();
    return P;
}
inline bool fijar_a_nucleo(int k) {
    const auto& P = plan_fijacion();
    if (P.empty()) return false;
    const auto& x = P[static_cast<size_t>(k) % P.size()];
    return fijar_cpus({x.grupo * 64 + x.numero});
}
inline bool aux_activo() {
    static const bool a = [] { const char* e = std::getenv("NG_FIJAR_AUX"); return e && std::atoi(e) != 0; }();
    return a;
}
inline bool fijar_auxiliar() {
    if (!aux_activo()) return false;
    static const std::vector<int> M = [] {
        const auto& P = plan_fijacion();
        const auto L = medir_logicos(1);
        double mx = 0;
        for (const auto& x : L) mx = std::max(mx, x.fma_ns);
        std::vector<int> m;
        for (const auto& x : L) {
            if (x.fma_ns < 0.5 * mx) continue;
            bool del_plan = false;
            for (const auto& p : P) del_plan |= p.grupo == x.grupo && p.numero == x.numero;
            if (!del_plan) m.push_back(x.grupo * 64 + x.numero);
        }
        return m;
    }();
    return !M.empty() && fijar_cpus(M);
}
#else
struct Logico { uint16_t grupo = 0; int numero = 0; int nucleo = 0; double fma_ns = 0; };
inline const std::vector<Logico>& plan_fijacion() {
    static const std::vector<Logico> P;
    return P;
}
inline bool fijar_a_nucleo(int) { return false; }
inline bool fijar_auxiliar() { return false; }
#endif

}  // namespace ng
