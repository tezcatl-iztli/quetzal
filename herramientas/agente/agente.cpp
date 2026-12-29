// Nex Gen (Claude) — herramientas/agente/agente.cpp  (docs/70)
//   agente.exe                       sonda ESTE equipo y dice cómo arrancar el motor (última línea: OPCIONES o NO CORRE)
//   agente.exe --medir               además mide el cálculo (FMA/ns de cada núcleo físico, ≈ 0,1 s)
//   agente.exe --medir-disco <arch>  además mide el disco de ese archivo (lector.hpp, ≈ 3 s de lecturas)
//   agente.exe --simular             autoprueba: modelo contra F53, óptimo contra fuerza bruta, máquinas, propiedades
// Se compila SIN AVX2: g++ -std=c++20 -O2 -static herramientas/agente/agente.cpp -o build/agente.exe
#include <sys/stat.h>

#include <cstring>
#include <random>

#include "../../nucleo/agente.hpp"
#include "../../nucleo/lector.hpp"

using namespace ng::agente;

namespace {

int fallas = 0;
void exigir(bool ok, const std::string& que) {
    if (!ok) std::printf("    FALLA: %s\n", que.c_str()), ++fallas;
}

ng::Equipo equipo_sintetico(const char* marca, int fis, int log, double total_mb, double libre_mb, bool avx2, bool avx512) {
    ng::Equipo E;
    E.marca = marca;
    E.sse42 = E.popcnt = true;
    E.avx = E.avx2 = E.fma = E.so_avx = avx2;
    E.avx512f = E.avx512bw = E.so_avx512 = avx512;
    E.logicos = log;
    for (int i = 0; i < fis; ++i) {
        ng::Equipo::Nucleo n;
        n.mascara = (log >= 2 * fis) ? 3 : 1;
        E.nucleos.push_back(n);
    }
    E.ram_total = static_cast<uint64_t>(total_mb * 1048576.0), E.ram_libre = static_cast<uint64_t>(libre_mb * 1048576.0);
    return E;
}

// ------------------------------------------------------------------------------------------------ [1] el modelo físico contra F53
void validar_modelo() {
    std::printf("[1] Modelo físico contra las 5 configuraciones medidas de docs/49 (F53; disco 1750 MB/s medido por la sonda del motor)\n");
    const Modelo M = modelo_f53();
    struct C { const char* n; double c, f, calc, lector_med, total_med; };
    const C cs[5] = {{"A", 16, 1535, 0.27, 0.57, 0.615}, {"B", 16, 1024, 0.27, 0.89, 0.908}, {"C", 8, 1940, 0.22, 0.33, 0.438},
                     {"D", 12, 1733, 0.30, 0.45, 0.620}, {"E", 8, 1940, 0.35, 0.32, 0.505}};
    std::printf("    config | caché fijo MB | lector med / prev | s/token med / prev | error\n");
    double peor = 0, peorR = 0;
    for (const C& x : cs) {
        const double leer = std::max(0.0, M.denso_mb - x.f) + fallos(M, x.c) * M.experto_mb, R = leer / 1750.0;
        const double T = tiempo_token(M, 1750, x.calc, x.c, x.f), e = (T - x.total_med) / x.total_med;
        peor = std::max(peor, std::fabs(e)), peorR = std::max(peorR, std::fabs(R - x.lector_med) / x.lector_med);
        std::printf("      %s    | %2.0f %5.0f     | %.2f / %.3f      | %.3f / %.3f       | %+5.1f %%\n", x.n, x.c, x.f, x.lector_med, R, x.total_med, T, 100 * e);
    }
    const double f12 = fallos(M, 12);
    std::printf("    ajuste: 1 parámetro (lo denso, de A) + exponente de 2 puntos (c = 8 y 16); el punto c = 12 NO se usó: fallos %.1f previstos frente a 86,2 medidos (%+.1f %%)\n",
                f12, 100 * (f12 - 86.2) / 86.2);
    std::printf("    error máximo del tiempo %.1f %%, del lector %.1f %%\n\n", 100 * peor, 100 * peorR);
    exigir(peor <= 0.15, "el modelo debe acertar el tiempo de las 5 configuraciones a ≤ 15 %");
    exigir(std::fabs(f12 - 86.2) / 86.2 <= 0.05, "el punto de caché 12, no usado en el ajuste, debe salir a ≤ 5 %");
}

// ------------------------------------------------------------------------------------------------ [2] el óptimo contra fuerza bruta
void validar_optimo() {
    std::printf("[2] Reparto en forma cerrada contra fuerza bruta (todas las cachés 8…256 por capa, lo denso fijo = lo que quede de la RAM)\n");
    const Modelo M = modelo_f53();
    const double calc = 0.25, bw = 1750;
    int n = 0, peores = 0;
    double hueco_max = 0;
    for (double r = M.base_mb(); r <= 20000; r += 97) {
        const Reparto p = repartir(M, r);
        const double Tc = tiempo_token(M, bw, calc, p.cache, p.fijo_mb);
        double mejor = 1e18;
        int c_mejor = 0;
        for (int c = M.minimo; c <= M.expertos; ++c) {
            const double f = std::max(0.0, std::min(r - c * M.hueco_mb() - M.fijo_mb, M.denso_mb));
            if (r - c * M.hueco_mb() - M.fijo_mb < 0) continue;
            const double T = tiempo_token(M, bw, calc, c, f);
            if (T < mejor) mejor = T, c_mejor = c;
        }
        ++n;
        if (Tc > mejor + 1e-9) ++peores, hueco_max = std::max(hueco_max, Tc - mejor);
        (void)c_mejor;
    }
    std::printf("    %d presupuestos de RAM de %.0f a 20000 MB: la forma cerrada es peor que la fuerza bruta en %d (hueco máximo %.2g s)\n", n, M.base_mb(), peores, hueco_max);
    const double pend = M.fallos8 * M.beta / M.minimo * M.experto_mb / M.hueco_mb() * M.experto_mb;  // MB de disco ahorrados por MB de RAM en c = 8
    std::printf("    valor marginal de la caché en c = 8: %.3f MB de disco por MB de RAM (medido 0,21 de 8 a 12 y 0,10 de 12 a 16); el de lo denso: 1\n\n", M.fallos8 * M.beta / M.minimo * M.experto_mb / M.hueco_mb());
    (void)pend;
    exigir(peores == 0, "el reparto de esquina debe igualar al mejor de la fuerza bruta");
}

// ------------------------------------------------------------------------------------------------ [3] máquinas
void probar_maquinas() {
    std::printf("[3] Máquinas sintéticas. «Corre» se juzga con el modelo OFICIAL (mínimo %.0f MB). El tiempo previsto sale del modelo medido de F53 (mínimo %.0f MB),\n"
                "    con el cálculo de este equipo (0,25 s/token con 15,6 FMA/ns, sin contrastar en otro equipo); sólo se muestra donde ambos corren.\n",
                modelo_oficial().base_mb(), modelo_f53().base_mb());
    Modelo M = modelo_f53();
    M.calc_ref_s = 0.25, M.fma_ref = 15.6;
    const Modelo MO = modelo_oficial();
    struct S { const char* n; ng::Equipo E; double bw; bool hdd, presente; double disco; bool corre; };
    const S ms[] = {
        {"este equipo, libre", equipo_sintetico("Ryzen 3 7320U", 4, 8, 5877, 2900, true, false), 1750, false, true, 6000, true},
        {"este equipo, ocupado (1 GB libre)", equipo_sintetico("Ryzen 3 7320U", 4, 8, 5877, 1010, true, false), 1750, false, true, 6000, false},
        {"portátil antiguo sin AVX2", equipo_sintetico("Core 2 Duo", 2, 2, 4096, 2300, false, false), 90, true, true, 6000, false},
        {"4 GB con AVX2 y disco USB que gira", equipo_sintetico("Celeron", 2, 2, 4096, 2600, true, false), 75, true, true, 6000, true},
        {"portátil 8 GB con NVMe", equipo_sintetico("Core i5", 4, 8, 8192, 4800, true, false), 3000, false, true, 6000, true},
        {"estación 64 GB con AVX-512", equipo_sintetico("Xeon", 16, 32, 65536, 58000, true, true), 5000, false, true, 6000, true},
        {"2 GB en total", equipo_sintetico("Atom", 2, 2, 2048, 1200, true, false), 100, true, true, 6000, false},
        {"sin el modelo y sin disco", equipo_sintetico("Core i7", 8, 16, 16384, 9000, true, false), 2000, false, false, 6000, false},
    };
    std::printf("    %-36s | oficial: corre --ram | modelo medido: caché fijo MB | s/token previsto\n", "equipo");
    for (const S& s : ms) {
        Maquina m;
        m.E = s.E, m.bw_mbs = s.bw, m.hdd = s.hdd, m.modelo_presente = s.presente, m.disco_libre_mb = s.disco;
        m.fma_ns = 3.9 * s.E.fisicos();
        const Plan po = planificar(m, MO), pf = planificar(m, M);
        char a[40] = "no", b[60] = "-", c[20] = "-";
        if (po.corre) std::snprintf(a, sizeof a, "sí   %5.0f", po.ram_mb);
        if (po.corre && pf.corre) std::snprintf(b, sizeof b, "%3d %6.0f", pf.cache, pf.fijo_mb), std::snprintf(c, sizeof c, "%.3f", pf.s_token);
        std::printf("    %-36s | %-19s | %-29s | %s\n", s.n, a, b, c);
        for (const auto& r : po.razones) std::printf("        · %s\n", r.c_str());
        for (const auto& x : po.avisos) std::printf("        ! %s\n", x.c_str());
        if (po.corre && pf.corre)
            for (const auto& x : pf.avisos) std::printf("        ! (tiempo) %s\n", x.c_str());
        exigir(po.corre == s.corre, std::string(s.n) + ": " + (s.corre ? "debía correr" : "no debía correr"));
    }
    // regresión: este equipo, libre, debe dar lo que el motor usa hoy (--ram 2331) a ≤ 3 %
    Maquina m;
    m.E = ms[0].E, m.bw_mbs = 1750, m.fma_ns = 15.6;
    const Plan p = planificar(m, modelo_oficial());
    std::printf("    regresión: este equipo libre da --ram %.0f; el motor usa hoy 2331 (diferencia %+.1f %%)\n\n", p.ram_mb, 100 * (p.ram_mb - 2331) / 2331);
    exigir(std::fabs(p.ram_mb - 2331) / 2331 <= 0.03, "este equipo libre debe dar el mismo presupuesto que usa el motor (±3 %)");
}

// ------------------------------------------------------------------------------------------------ [4] propiedades
void probar_propiedades() {
    std::printf("[4] Propiedades sobre 20000 equipos aleatorios (semilla fija)\n");
    std::mt19937_64 g(20261212);
    auto u = [&](double a, double b) { return a + (b - a) * std::uniform_real_distribution<double>(0, 1)(g); };
    Modelo M = modelo_f53();
    M.calc_ref_s = 0.25, M.fma_ref = 15.6;
    long corren = 0, mal_rango = 0, mal_conserva = 0, mal_mono = 0, mal_razon = 0;
    for (int i = 0; i < 20000; ++i) {
        const double total = u(1024, 131072), libre = u(256, total);
        const int fis = 1 + static_cast<int>(u(0, 32));
        Maquina m;
        m.E = equipo_sintetico("x", fis, 2 * fis, total, libre, u(0, 1) < 0.9, u(0, 1) < 0.2);
        m.bw_mbs = u(50, 6000), m.fma_ns = u(1, 8) * fis, m.modelo_presente = true;
        const Plan p = planificar(m, M);
        if (!p.corre) { mal_razon += p.razones.empty(); continue; }
        ++corren;
        const double lib = m.E.ram_libre / 1048576.0;
        if (p.ram_mb < M.base_mb() - 1e-9 || p.ram_mb > lib - 512 + 1e-9 || p.ram_mb > M.util_mb + 1e-9 || p.cache < 8 || p.cache > 256) ++mal_rango;
        if (M.minimo * M.hueco_mb() + M.fijo_mb + p.fijo_mb + (p.cache - M.minimo) * M.hueco_mb() > p.ram_mb + 1e-6) ++mal_conserva;
        Maquina m2 = m;   // con más RAM libre, nunca peor
        m2.E.ram_libre += static_cast<uint64_t>(u(1, 4000) * 1048576.0);
        if (m2.E.ram_libre > m2.E.ram_total) m2.E.ram_total = m2.E.ram_libre;
        const Plan p2 = planificar(m2, M);
        if (!p2.corre || p2.ram_mb < p.ram_mb - 1e-9 || (p2.s_token > p.s_token + 1e-9)) ++mal_mono;
    }
    std::printf("    corren %ld de 20000; fuera de rango %ld; el reparto gasta más que la RAM %ld; más RAM libre dio peor plan %ld; sin razón al no correr %ld\n\n",
                corren, mal_rango, mal_conserva, mal_mono, mal_razon);
    exigir(mal_rango == 0 && mal_conserva == 0 && mal_mono == 0 && mal_razon == 0, "las propiedades del plan");
}

bool existe(const char* r) {
    struct _stat64 st;
    return _stat64(r, &st) == 0;
}

int vivo(int argc, char** argv) {
    bool medir = false;
    const char* disco = nullptr;
    const char* indice = "modelos\\qwen4\\qwen4_oficial.ngc";
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--medir")) medir = true;
        else if (!std::strcmp(argv[i], "--medir-disco") && i + 1 < argc) disco = argv[++i];
        else if (!std::strcmp(argv[i], "--indice") && i + 1 < argc) indice = argv[++i];
    }
    Maquina m;
    m.E = ng::sondear();
    m.modelo_presente = existe(indice);
    // NG_AGENTE_RAM=MB fuerza el presupuesto de RAM del motor (como NG_DISCO y NG_LECTORES en lector.hpp): la RAM libre se
    // toma como MB + la reserva, así que el plan da justo MB (si cabe en el mínimo del modelo y en su tope útil).
    bool forzado = false;
    if (const char* e = std::getenv("NG_AGENTE_RAM"); e && std::atof(e) > 0) {
        m.E.ram_libre = static_cast<uint64_t>((std::atof(e) + Politica{}.reserva_mb) * 1048576.0);
        m.E.ram_total = std::max(m.E.ram_total, m.E.ram_libre);
        forzado = true;
        std::printf("NG_AGENTE_RAM=%s: presupuesto de RAM forzado a mano\n", e);
    }
    (void)forzado;
    ULARGE_INTEGER libre{};
    if (GetDiskFreeSpaceExA(".", &libre, nullptr, nullptr)) m.disco_libre_mb = static_cast<double>(libre.QuadPart) / 1048576.0;
    if (medir && m.E.avx2_usable()) {
        for (const auto& x : ng::plan_fijacion()) m.fma_ns += x.fma_ns;
        std::printf("cálculo medido: %.1f FMA/ns en %d núcleos físicos (el lógico más rápido de cada uno)\n", m.fma_ns, m.E.fisicos());
    }
    if (disco && existe(disco)) {
        const ng::PerfilDisco pd = ng::perfilar_disco(disco);
        m.bw_mbs = pd.mbs_bloque, m.hdd = pd.tipo == ng::TipoDisco::hdd;
        std::printf("disco de %s: %s\n", disco, pd.resumen().c_str());
    }
    Modelo M = modelo_oficial();
    const Plan p = planificar(m, M);
    std::printf("equipo: %s\n", p.equipo.c_str());
    for (const auto& r : p.razones) std::printf("  · %s\n", r.c_str());
    for (const auto& a : p.avisos) std::printf("  ! %s\n", a.c_str());
    if (p.corre) std::printf("OPCIONES: %s\n", p.opciones().c_str());
    else std::printf("NO CORRE\n");
    return p.corre ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "--simular")) {
        std::printf("=== agente --simular: planificador de equipo (docs/70) ===\n\n");
        validar_modelo();
        validar_optimo();
        probar_maquinas();
        probar_propiedades();
        std::printf("=== %s (%d falla%s) ===\n", fallas == 0 ? "PASA" : "FALLA", fallas, fallas == 1 ? "" : "s");
        return fallas == 0 ? 0 : 1;
    }
    return vivo(argc, argv);
}
