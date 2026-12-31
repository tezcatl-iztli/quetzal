// Nex Gen (Claude) — nucleo/perfil_equipo.hpp  (docs/114: que el core se ajuste a cada equipo)
// Qué equipo es, en Windows (32 y 64 bits), Linux y macOS (x86-64 y ARM64): sistema, bits del proceso y del sistema,
// procesador (marca, núcleos físicos y de rendimiento, AVX2/FMA/AVX-512/NEON), RAM total y disponible, espacio de
// direcciones del proceso (lo que manda en 32 bits), tarjetas de video (memoria propia o compartida), el disco de una
// carpeta (libre, si gira) y las piezas de la HUELLA DEL EQUIPO (no hay número de serie del procesador: Intel lo quitó
// en el Pentium III y AMD nunca lo tuvo; CPUID da modelo y capacidades, iguales en todas las unidades del modelo).
// Sólo lee: no mide velocidad (eso lo hacen nucleo/lector.hpp y sondeo.hpp) ni decide (nucleo/plan_equipo.hpp).
// Se compila SIN AVX2: tiene que poder decir «aquí no» donde el motor daría «instrucción ilegal».
// Probado en Windows 64 y 32 bits (pruebas/prueba_perfil_equipo.ps1) y en Linux 64 y 32 bits (Ubuntu 26.04 en WSL,
// pruebas/prueba_linux.sh, 2026-12-23). Lo de macOS está escrito pero sin compilar: aquí no hay compilador para él.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#define NG_PERFIL_X86 1
#include <cpuid.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi.h>
#include <winioctl.h>
#else
#include <sys/statvfs.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <cctype>
#include <sys/sysmacros.h>  // major()/minor() (glibc ya no las trae con sys/types.h; visto al compilar en Ubuntu 26.04)
#endif
#ifdef __APPLE__
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace ng::perfil {

struct Video {
    std::string nombre;
    uint64_t propia = 0;      // memoria propia de la tarjeta (bytes); 0 = integrada
    uint64_t compartida = 0;  // RAM del sistema que puede usar
    bool programa = false;    // adaptador por programa (Basic Render, pantallas virtuales): no cuenta
};

struct Perfil {
    std::string so;                     // "windows", "linux", "macos"
    int bits_proceso = 0, bits_so = 0;  // 32 o 64
    std::string arquitectura;           // "x86-64", "x86", "arm64", ...
    std::string cpu;                    // marca
    std::string cpu_firma;              // fabricante + familia/modelo/revisión (CPUID 0 y 1), igual en todas las unidades
    int fisicos = 0, logicos = 0, rendimiento = 0;  // núcleos físicos, hilos lógicos, núcleos de la clase más rápida
    bool avx2 = false, fma = false, avx512 = false, neon = false, so_avx = false;
    uint64_t ram_total = 0, ram_disponible = 0;  // bytes; disponible incluye la caché que el sistema suelta
    uint64_t ram_instalada = 0;  // bytes en los módulos (Windows); 0 = no se sabe. La diferencia con ram_total se la quedan el firmware y la tarjeta integrada (docs/127)
    uint64_t direcciones = 0;                    // espacio de direcciones del proceso (bytes)
    std::vector<Video> video;
    // disco de la carpeta pedida
    uint64_t disco_libre = 0;
    int disco_gira = -1;  // 1 = disco que gira (HDD), 0 = no, -1 = no se sabe
    // piezas de la huella del equipo (vacías si no se pueden leer)
    std::string id_placa;    // UUID de la placa (SMBIOS tipo 1)
    std::string id_sistema;  // MachineGuid (Windows), /etc/machine-id (Linux), IOPlatformUUID (macOS)
    std::vector<std::string> avisos;
    bool motor_x86_avx2() const { return avx2 && fma && so_avx; }
};

namespace detalle {
inline std::string recortar(std::string s) {
    while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t' || s.back() == '\0')) s.pop_back();
    const size_t i = s.find_first_not_of(" \t");
    return i == std::string::npos ? std::string() : s.substr(i);
}
inline std::string leer_linea(const char* ruta) {
    std::ifstream f(ruta);
    std::string s;
    if (f) std::getline(f, s);
    return recortar(s);
}
inline std::string hex(const uint8_t* p, size_t n) {
    static const char* d = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) s += d[p[i] >> 4], s += d[p[i] & 15];
    return s;
}
#ifdef NG_PERFIL_X86
inline void cpu_x86(Perfil& P) {
    unsigned a, b, c, d;
    if (__get_cpuid(0, &a, &b, &c, &d)) {
        char v[13] = {};
        std::memcpy(v, &b, 4), std::memcpy(v + 4, &d, 4), std::memcpy(v + 8, &c, 4);
        P.cpu_firma = v;
    }
    if (__get_cpuid(0x80000000u, &a, &b, &c, &d) && a >= 0x80000004u) {
        char m[49] = {};
        for (unsigned i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002u + i, &a, &b, &c, &d);
            std::memcpy(m + 16 * i, &a, 4), std::memcpy(m + 16 * i + 4, &b, 4), std::memcpy(m + 16 * i + 8, &c, 4), std::memcpy(m + 16 * i + 12, &d, 4);
        }
        P.cpu = recortar(m);
    }
    if (__get_cpuid(1, &a, &b, &c, &d)) {
        char f[16];
        std::snprintf(f, sizeof f, " %08x", a);  // familia, modelo y revisión
        P.cpu_firma += f;
        P.fma = c >> 12 & 1;
        if (c >> 27 & 1) {  // OSXSAVE: XGETBV a mano (sin -mxsave)
            uint32_t lo = 0, hi = 0;
            __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
            const uint64_t xcr0 = (static_cast<uint64_t>(hi) << 32) | lo;
            P.so_avx = (xcr0 & 0x6) == 0x6;
            if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
                P.avx2 = b >> 5 & 1;
                P.avx512 = (b >> 16 & 1) && (xcr0 & 0xE6) == 0xE6;
            }
        }
    }
}
#endif
}  // namespace detalle

#ifdef _WIN32
namespace detalle {
inline std::string ancho_a_u8(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? n - 1 : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}
// UUID de la placa: tabla SMBIOS cruda ('RSMB'), estructura de tipo 1, desplazamiento 8 (16 bytes)
inline std::string uuid_smbios() {
    const DWORD rsmb = 0x52534D42u;  // 'RSMB'
    const DWORD n = GetSystemFirmwareTable(rsmb, 0, nullptr, 0);
    if (!n) return "";
    std::vector<uint8_t> b(n);
    if (GetSystemFirmwareTable(rsmb, 0, b.data(), n) != n || n < 8) return "";
    const uint32_t largo = *reinterpret_cast<const uint32_t*>(&b[4]);
    size_t i = 8;
    const size_t fin = std::min<size_t>(n, 8 + static_cast<size_t>(largo));
    while (i + 4 <= fin) {
        const uint8_t tipo = b[i], lon = b[i + 1];
        if (lon < 4 || i + lon > fin) break;
        if (tipo == 1 && lon >= 24) {
            const uint8_t* u = &b[i + 8];
            bool todo0 = true, todoF = true;
            for (int k = 0; k < 16; ++k) todo0 &= u[k] == 0, todoF &= u[k] == 0xFF;
            return todo0 || todoF ? "" : hex(u, 16);  // ceros o unos: la placa no lo trae
        }
        size_t j = i + lon;  // las cadenas que siguen terminan en doble cero
        while (j + 1 < fin && !(b[j] == 0 && b[j + 1] == 0)) ++j;
        i = j + 2;
    }
    return "";
}
inline std::string machine_guid() {
    wchar_t v[128] = {};
    DWORD t = sizeof v;
    // KEY_WOW64_64KEY: un proceso de 32 bits leería si no la copia de 32 bits del registro, que no la tiene
    HKEY k = nullptr;
    if (RegOpenKeyExW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Cryptography", 0, KEY_READ | KEY_WOW64_64KEY, &k) != ERROR_SUCCESS) return "";
    DWORD tipo = 0;
    const LONG r = RegQueryValueExW(k, L"MachineGuid", nullptr, &tipo, reinterpret_cast<BYTE*>(v), &t);
    RegCloseKey(k);
    if (r != ERROR_SUCCESS || tipo != REG_SZ) return "";
    v[127] = 0;
    return ancho_a_u8(v);
}
inline void video_dxgi(Perfil& P) {
    HMODULE m = LoadLibraryW(L"dxgi.dll");  // sin enlazar dxgi: el detector arranca aunque falte
    if (!m) { P.avisos.push_back("sin dxgi.dll: no se pudo ver la tarjeta de video"); return; }
    using Fabrica = HRESULT(WINAPI*)(REFIID, void**);
    auto crear = reinterpret_cast<Fabrica>(reinterpret_cast<void*>(GetProcAddress(m, "CreateDXGIFactory1")));
    IDXGIFactory1* f = nullptr;
    static const GUID iid = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};  // IDXGIFactory1
    if (crear && SUCCEEDED(crear(iid, reinterpret_cast<void**>(&f))) && f) {
        IDXGIAdapter1* a = nullptr;
        for (UINT i = 0; f->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(a->GetDesc1(&d))) {
                Video v;
                v.nombre = ancho_a_u8(d.Description);
                v.propia = d.DedicatedVideoMemory, v.compartida = d.SharedSystemMemory;
                v.programa = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 || (d.VendorId == 0x1414 && d.DeviceId == 0x8c);  // Basic Render
                P.video.push_back(v);
            }
            a->Release();
        }
        f->Release();
    }
    FreeLibrary(m);
}
inline int disco_gira(const std::wstring& carpeta) {
    wchar_t vol[MAX_PATH] = {};
    if (!GetVolumePathNameW(carpeta.c_str(), vol, MAX_PATH)) return -1;
    std::wstring v = vol;
    if (v.size() < 2 || v[1] != L':') return -1;
    const std::wstring dev = L"\\\\.\\" + v.substr(0, 2);
    HANDLE h = CreateFileW(dev.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return -1;
    STORAGE_PROPERTY_QUERY q{};
    q.PropertyId = StorageDeviceSeekPenaltyProperty, q.QueryType = PropertyStandardQuery;
    DEVICE_SEEK_PENALTY_DESCRIPTOR r{};
    DWORD n = 0;
    const BOOL ok = DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q, &r, sizeof r, &n, nullptr);
    CloseHandle(h);
    return ok && n >= sizeof r ? (r.IncursSeekPenalty ? 1 : 0) : -1;
}
}  // namespace detalle
#endif

#ifdef __linux__
namespace detalle {
inline void linux_cpu(Perfil& P) {
    // núcleos físicos: pares (paquete, núcleo) distintos; lógicos: cpuN presentes
    std::vector<std::pair<std::string, std::string>> vistos;
    int max_cap = 0, rapidos = 0;
    for (int i = 0; i < 4096; ++i) {
        const std::string b = "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/";
        const std::string paq = leer_linea((b + "topology/physical_package_id").c_str());
        const std::string nuc = leer_linea((b + "topology/core_id").c_str());
        if (paq.empty() && nuc.empty()) { if (i > 0 && P.logicos > 0) break; continue; }
        ++P.logicos;
        const auto k = std::make_pair(paq, nuc);
        bool nuevo = true;
        for (const auto& x : vistos) nuevo &= x != k;
        if (nuevo) {
            vistos.push_back(k);
            const int cap = std::atoi(leer_linea((b + "cpu_capacity").c_str()).c_str());  // ARM grande/pequeño
            if (cap > max_cap) max_cap = cap, rapidos = 1;
            else if (cap == max_cap) ++rapidos;
        }
    }
    P.fisicos = static_cast<int>(vistos.size());
    P.rendimiento = max_cap > 0 ? rapidos : P.fisicos;
    if (P.cpu.empty()) {
        std::ifstream f("/proc/cpuinfo");
        std::string l;
        while (std::getline(f, l))
            if (l.rfind("model name", 0) == 0 || l.rfind("Model", 0) == 0) { P.cpu = recortar(l.substr(l.find(':') + 1)); break; }
    }
#if defined(__aarch64__)
    P.neon = true;
#endif
}
inline void linux_ram(Perfil& P) {
    std::ifstream f("/proc/meminfo");
    std::string k;
    uint64_t v;
    std::string u;
    while (f >> k >> v >> u) {
        if (k == "MemTotal:") P.ram_total = v * 1024;
        if (k == "MemAvailable:") P.ram_disponible = v * 1024;
    }
}
inline void linux_video(Perfil& P) {
    for (int i = 0; i < 16; ++i) {
        const std::string b = "/sys/class/drm/card" + std::to_string(i) + "/device/";
        const std::string ven = leer_linea((b + "vendor").c_str());
        if (ven.empty()) continue;
        Video v;
        v.nombre = "tarjeta " + ven + ":" + leer_linea((b + "device").c_str());
        v.propia = std::strtoull(leer_linea((b + "mem_info_vram_total").c_str()).c_str(), nullptr, 10);  // amdgpu; NVIDIA no lo publica aquí
        P.video.push_back(v);
    }
}
inline int linux_gira(const std::string& carpeta) {
    struct stat st{};
    if (stat(carpeta.c_str(), &st) != 0) return -1;
    const std::string b = "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    std::string r = leer_linea((b + "/queue/rotational").c_str());
    if (r.empty()) r = leer_linea((b + "/../queue/rotational").c_str());  // partición: la cola es la del disco
    return r.empty() ? -1 : (r == "1" ? 1 : 0);
}
}  // namespace detalle
#endif

#ifdef __APPLE__
namespace detalle {
inline std::string sysctl_texto(const char* n) {
    size_t t = 0;
    if (sysctlbyname(n, nullptr, &t, nullptr, 0) != 0 || !t) return "";
    std::string s(t, '\0');
    if (sysctlbyname(n, s.data(), &t, nullptr, 0) != 0) return "";
    return recortar(s);
}
inline int64_t sysctl_entero(const char* n) {
    int64_t v = 0;
    size_t t = sizeof v;
    if (sysctlbyname(n, &v, &t, nullptr, 0) != 0) return 0;
    return t == 4 ? static_cast<int64_t>(*reinterpret_cast<int32_t*>(&v)) : v;
}
inline std::string ioreg_uuid() {
    FILE* p = popen("/usr/sbin/ioreg -rd1 -c IOPlatformExpertDevice", "r");  // herramienta del sistema
    if (!p) return "";
    char l[512];
    std::string r;
    while (std::fgets(l, sizeof l, p)) {
        const std::string s = l;
        const size_t i = s.find("IOPlatformUUID");
        if (i != std::string::npos) {
            const size_t a = s.find('"', s.find('=', i)), b = s.find('"', a + 1);
            if (a != std::string::npos && b != std::string::npos) r = s.substr(a + 1, b - a - 1);
        }
    }
    pclose(p);
    return r;
}
}  // namespace detalle
#endif

// carpeta: la de los pesos (para el disco); vacía = la actual
inline Perfil leer(const std::string& carpeta = ".") {
    Perfil P;
    P.bits_proceso = static_cast<int>(sizeof(void*) * 8);
#ifdef NG_PERFIL_X86
    detalle::cpu_x86(P);
#endif
#if defined(__x86_64__) || defined(_M_X64)
    P.arquitectura = "x86-64";
#elif defined(__i386__) || defined(_M_IX86)
    P.arquitectura = "x86";
#elif defined(__aarch64__) || defined(_M_ARM64)
    P.arquitectura = "arm64", P.neon = true;
#else
    P.arquitectura = "otra";
#endif

#ifdef _WIN32
    P.so = "windows";
    P.bits_so = P.bits_proceso;
    if (P.bits_proceso == 32) {
        BOOL w = FALSE;
        if (IsWow64Process(GetCurrentProcess(), &w) && w) P.bits_so = 64;  // proceso de 32 bits en Windows de 64
    }
    DWORD n = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &n);
    std::vector<uint8_t> buf(n);
    int max_ef = -1;
    if (n && GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &n)) {
        for (DWORD o = 0; o < n;) {
            const auto* p = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + o);
            ++P.fisicos;
            P.logicos += __builtin_popcountll(static_cast<unsigned long long>(p->Processor.GroupMask[0].Mask));
            const int ef = p->Processor.EfficiencyClass;
            if (ef > max_ef) max_ef = ef, P.rendimiento = 1;
            else if (ef == max_ef) ++P.rendimiento;
            o += p->Size;
        }
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) P.ram_total = ms.ullTotalPhys, P.ram_disponible = ms.ullAvailPhys, P.direcciones = ms.ullTotalVirtual;
    if (ULONGLONG kb = 0; GetPhysicallyInstalledSystemMemory(&kb)) P.ram_instalada = static_cast<uint64_t>(kb) * 1024;  // docs/127
    detalle::video_dxgi(P);
    std::wstring w(carpeta.empty() ? std::wstring(L".") : std::wstring());
    if (!carpeta.empty()) {
        const int k = MultiByteToWideChar(CP_UTF8, 0, carpeta.c_str(), -1, nullptr, 0);
        w.resize(k > 0 ? k - 1 : 0);
        if (k > 1) MultiByteToWideChar(CP_UTF8, 0, carpeta.c_str(), -1, w.data(), k);
    }
    wchar_t abs[MAX_PATH] = {};
    if (GetFullPathNameW(w.c_str(), MAX_PATH, abs, nullptr)) w = abs;
    ULARGE_INTEGER libre{};
    if (GetDiskFreeSpaceExW(w.c_str(), &libre, nullptr, nullptr)) P.disco_libre = libre.QuadPart;
    P.disco_gira = detalle::disco_gira(w);
    P.id_placa = detalle::uuid_smbios();
    P.id_sistema = detalle::machine_guid();
#else
    struct utsname u{};
    if (uname(&u) == 0) {
        const std::string m = u.machine;
        P.bits_so = (m.find("64") != std::string::npos) ? 64 : 32;
    }
    if (P.bits_so < P.bits_proceso) P.bits_so = P.bits_proceso;
    struct statvfs sv{};
    if (statvfs(carpeta.empty() ? "." : carpeta.c_str(), &sv) == 0) P.disco_libre = static_cast<uint64_t>(sv.f_bavail) * sv.f_frsize;
    P.direcciones = P.bits_proceso == 64 ? (1ull << 47) : (3ull << 30);
#endif

#ifdef __linux__
    P.so = "linux";
    detalle::linux_cpu(P);
    detalle::linux_ram(P);
    detalle::linux_video(P);
    P.disco_gira = detalle::linux_gira(carpeta.empty() ? "." : carpeta);
    {  // WSL: el disco virtual dice «gira» (rotational=1) aunque detrás haya un SSD; y la tarjeta va por /dev/dxg, sin drm
        std::string k = detalle::leer_linea("/proc/sys/kernel/osrelease");
        for (auto& c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (k.find("microsoft") != std::string::npos) {
            P.disco_gira = -1;
            P.avisos.push_back("Linux dentro de Windows (WSL): no se sabe si el disco es SSD; la tarjeta de video la maneja Windows");
        }
    }
    P.id_sistema = detalle::leer_linea("/etc/machine-id");
    P.id_placa = detalle::leer_linea("/sys/class/dmi/id/product_uuid");  // sólo la lee root; sin ella cuenta machine-id
#endif

#ifdef __APPLE__
    P.so = "macos";
    if (P.cpu.empty()) P.cpu = detalle::sysctl_texto("machdep.cpu.brand_string");
    P.fisicos = static_cast<int>(detalle::sysctl_entero("hw.physicalcpu"));
    P.logicos = static_cast<int>(detalle::sysctl_entero("hw.logicalcpu"));
    P.rendimiento = static_cast<int>(detalle::sysctl_entero("hw.perflevel0.physicalcpu"));
    if (P.rendimiento <= 0) P.rendimiento = P.fisicos;
    P.ram_total = static_cast<uint64_t>(detalle::sysctl_entero("hw.memsize"));
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t c = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vs), &c) == KERN_SUCCESS)
        P.ram_disponible = (static_cast<uint64_t>(vs.free_count) + vs.inactive_count + vs.purgeable_count) * static_cast<uint64_t>(vm_page_size);
    P.disco_gira = 0;  // los Mac que pueden con el modelo llevan SSD
    P.id_sistema = detalle::ioreg_uuid();
#if defined(__aarch64__)
    P.video.push_back({"GPU de Apple (memoria unificada)", 0, P.ram_total, false});
#endif
#endif

    if (P.fisicos <= 0) P.fisicos = 1, P.avisos.push_back("no se pudo leer la topología: se supone 1 núcleo");
    if (P.rendimiento <= 0) P.rendimiento = P.fisicos;
    if (P.logicos < P.fisicos) P.logicos = P.fisicos;
    if (P.id_placa.empty() && P.id_sistema.empty()) P.avisos.push_back("sin identificador de placa ni de sistema: la huella del equipo sólo lleva el procesador");
    return P;
}

inline std::string gb(uint64_t b) {
    char s[32];
    std::snprintf(s, sizeof s, "%.1f GB", static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0));
    return s;
}

inline std::string describir(const Perfil& P) {
    std::ostringstream o;
    o << "sistema: " << P.so << " de " << P.bits_so << " bits (proceso de " << P.bits_proceso << ", " << P.arquitectura << ")\n";
    o << "procesador: " << (P.cpu.empty() ? "?" : P.cpu) << " · " << P.fisicos << " núcleos (" << P.rendimiento << " de rendimiento), " << P.logicos << " hilos";
    o << " · AVX2 " << (P.avx2 ? "sí" : "no") << ", FMA " << (P.fma ? "sí" : "no") << ", AVX-512 " << (P.avx512 ? "sí" : "no") << ", NEON " << (P.neon ? "sí" : "no") << "\n";
    o << "RAM: " << gb(P.ram_total) << " en total, " << gb(P.ram_disponible) << " disponible · direcciones del proceso " << gb(P.direcciones) << "\n";
    if (P.ram_instalada > P.ram_total + (64ull << 20))
        o << "RAM instalada: " << gb(P.ram_instalada) << " (" << gb(P.ram_instalada - P.ram_total) << " se los quedan el firmware y la tarjeta integrada)\n";
    for (const auto& v : P.video)
        o << "video: " << v.nombre << (v.programa ? " (por programa)" : "") << " · propia " << gb(v.propia) << ", compartida " << gb(v.compartida) << "\n";
    o << "disco: " << gb(P.disco_libre) << " libres · " << (P.disco_gira == 1 ? "gira (HDD)" : P.disco_gira == 0 ? "no gira (SSD)" : "no se sabe si gira") << "\n";
    for (const auto& a : P.avisos) o << "aviso: " << a << "\n";
    return o.str();
}

}  // namespace ng::perfil
