// Nex Gen (Claude) — nucleo/win32_posix.hpp  (docs/116: el motor en Linux)
// En Linux (y en general fuera de Windows) da, sobre POSIX, SÓLO las funciones de Windows que usan el motor y sus
// cabeceras. Así el código de Windows no cambia (mismos binarios, mismas huellas) y en Linux hace lo mismo:
//   · archivos: CreateFileA / ReadFile / WriteFile / GetFileSizeEx / FlushFileBuffers / CloseHandle con pread/pwrite.
//     FILE_FLAG_NO_BUFFERING → O_DIRECT si el sistema de archivos lo admite (si no, normal + POSIX_FADV_RANDOM).
//   · E/S solapada (FILE_FLAG_OVERLAPPED): ReadFile encola la lectura en lectores propios y devuelve FALSE con
//     ERROR_IO_PENDING; HasOverlappedIoCompleted / GetOverlappedResult como en Windows (Internal = estado,
//     InternalHigh = bytes). Los lectores son NG_LECTORES_AIO (por defecto 8).
//   · CreateEventA (sólo se señalan), CreateFileMappingA / MapViewOfFile (mmap de sólo lectura).
//   · VirtualAlloc / VirtualFree (mmap anónimo, se recuerda el tamaño), VirtualLock (mlock; sube RLIMIT_MEMLOCK si
//     puede), Get/SetProcessWorkingSetSize (no hacen falta en Linux).
//   · GlobalMemoryStatusEx (/proc/meminfo), GetCurrentProcessId, MoveFileExA (rename), _putenv_s (setenv),
//     GetVolumePathNameA (identifica el sistema de archivos por st_dev: sirve de clave, no es «X:\»).
//   · sockets: SOCKET = int, closesocket, WSAStartup, SD_BOTH; SIGPIPE ignorado (un cliente que se va no mata al motor).
// Lo que no existe aquí (DeviceIoControl, D3D11…) se deja fuera con #ifdef _WIN32 en quien lo usa.
#pragma once
#ifndef _WIN32

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------- tipos y constantes
using DWORD = uint32_t;
using BOOL = int;
using WORD = uint16_t;
using ULONG_PTR = uintptr_t;
using SIZE_T = size_t;
using HANDLE = void*;
using LPVOID = void*;
#ifndef TRUE
#define TRUE 1
#define FALSE 0
#endif
union LARGE_INTEGER {
    struct { DWORD LowPart; int32_t HighPart; };
    int64_t QuadPart;
};
struct OVERLAPPED {
    ULONG_PTR Internal = 0, InternalHigh = 0;
    DWORD Offset = 0, OffsetHigh = 0;
    HANDLE hEvent = nullptr;
};
struct MEMORYSTATUSEX {
    DWORD dwLength = 0, dwMemoryLoad = 0;
    uint64_t ullTotalPhys = 0, ullAvailPhys = 0, ullTotalPageFile = 0, ullAvailPageFile = 0, ullTotalVirtual = 0, ullAvailVirtual = 0,
             ullAvailExtendedVirtual = 0;
};
#define INVALID_HANDLE_VALUE (reinterpret_cast<HANDLE>(static_cast<intptr_t>(-1)))
#define MAX_PATH 260
constexpr DWORD GENERIC_READ = 0x80000000u, GENERIC_WRITE = 0x40000000u;
constexpr DWORD FILE_SHARE_READ = 1, FILE_SHARE_WRITE = 2;
constexpr DWORD CREATE_NEW = 1, CREATE_ALWAYS = 2, OPEN_EXISTING = 3;
constexpr DWORD FILE_ATTRIBUTE_NORMAL = 0x80, FILE_FLAG_NO_BUFFERING = 0x20000000u, FILE_FLAG_RANDOM_ACCESS = 0x10000000u,
                FILE_FLAG_OVERLAPPED = 0x40000000u;
constexpr DWORD MEM_COMMIT = 0x1000, MEM_RESERVE = 0x2000, MEM_DECOMMIT = 0x4000, MEM_RELEASE = 0x8000, PAGE_READWRITE = 0x04, PAGE_READONLY = 0x02, FILE_MAP_READ = 4;
constexpr DWORD MOVEFILE_REPLACE_EXISTING = 1;
constexpr DWORD ERROR_SUCCESS = 0, ERROR_FILE_NOT_FOUND = 2, ERROR_ACCESS_DENIED = 5, ERROR_INVALID_HANDLE = 6, ERROR_HANDLE_EOF = 38,
                ERROR_FILE_EXISTS = 80, ERROR_INVALID_PARAMETER = 87, ERROR_IO_PENDING = 997;
constexpr ULONG_PTR STATUS_PENDING = 0x103;

namespace ng::w32 {
inline DWORD& ultimo_error() {
    thread_local DWORD e = 0;
    return e;
}
inline DWORD de_errno(int e) {
    switch (e) {
        case ENOENT: return ERROR_FILE_NOT_FOUND;
        case EACCES: case EPERM: return ERROR_ACCESS_DENIED;
        case EEXIST: return ERROR_FILE_EXISTS;
        case EBADF: return ERROR_INVALID_HANDLE;
        default: return ERROR_INVALID_PARAMETER;
    }
}
// un objeto de Windows: archivo, evento o proyección
struct Objeto {
    enum Tipo { archivo, evento, proyeccion } tipo;
    int fd = -1;
    bool solapado = false;
    // evento
    std::mutex m;
    std::condition_variable cv;
    bool senal = false, manual = true;
    // proyección
    uint64_t tam = 0;
    explicit Objeto(Tipo t) : tipo(t) {}
};
inline void senalar(HANDLE ev) {
    if (!ev || ev == INVALID_HANDLE_VALUE) return;
    auto* o = static_cast<Objeto*>(ev);
    {
        std::lock_guard<std::mutex> g(o->m);
        o->senal = true;
    }
    o->cv.notify_all();
}
inline void reiniciar(HANDLE ev) {
    if (!ev || ev == INVALID_HANDLE_VALUE) return;
    auto* o = static_cast<Objeto*>(ev);
    std::lock_guard<std::mutex> g(o->m);
    o->senal = false;
}
// lee n bytes en la posición p (reintenta lecturas cortas e interrupciones); devuelve los leídos o −1
// Con poca memoria, algunos sistemas de archivos (el de Windows visto desde WSL, 9p) contestan ENOMEM a una lectura
// grande: se reintenta en trozos cada vez más pequeños (hasta 64 KB, múltiplos de 4 KB para O_DIRECT) y con pausas.
inline int64_t leer_todo(int fd, void* d, uint64_t n, uint64_t p) {
    uint64_t hecho = 0, trozo = n;
    int reintentos = 0;
    while (hecho < n) {
        const ssize_t r = ::pread(fd, static_cast<char*>(d) + hecho, std::min(trozo, n - hecho), static_cast<off_t>(p + hecho));
        if (r < 0) {
            if (errno == EINTR) continue;
            if ((errno == ENOMEM || errno == EAGAIN) && reintentos < 200) {
                ++reintentos;
                trozo = std::max<uint64_t>(65536, trozo / 2 / 4096 * 4096);
                std::this_thread::sleep_for(std::chrono::milliseconds(reintentos < 10 ? 1 : 10));
                continue;
            }
            return hecho ? static_cast<int64_t>(hecho) : -1;
        }
        if (r == 0) break;  // fin del archivo
        hecho += static_cast<uint64_t>(r);
    }
    return static_cast<int64_t>(hecho);
}
// los lectores de la E/S solapada: una cola, NG_LECTORES_AIO hilos, una condición global de «terminó alguna»
class Solapada {
public:
    struct Tarea { int fd; void* d; uint64_t n, p; OVERLAPPED* o; };
    static Solapada& una() {
        static Solapada s;
        return s;
    }
    void encolar(const Tarea& t) {
        {
            std::lock_guard<std::mutex> g(m_);
            if (hilos_.empty()) arrancar();
            cola_.push_back(t);
        }
        cv_.notify_one();
    }
    // espera a que la petición termine (Internal deja de ser STATUS_PENDING)
    void esperar(const OVERLAPPED* o) {
        if (__atomic_load_n(&o->Internal, __ATOMIC_ACQUIRE) != STATUS_PENDING) return;
        std::unique_lock<std::mutex> l(mf_);
        cvf_.wait(l, [&] { return __atomic_load_n(&o->Internal, __ATOMIC_ACQUIRE) != STATUS_PENDING; });
    }
private:
    Solapada() = default;
    ~Solapada() {
        {
            std::lock_guard<std::mutex> g(m_);
            parar_ = true;
        }
        cv_.notify_all();
        for (auto& t : hilos_) t.join();
    }
    void arrancar() {
        int n = 8;
        if (const char* e = std::getenv("NG_LECTORES_AIO")) n = std::clamp(std::atoi(e), 1, 64);
        for (int i = 0; i < n; ++i) hilos_.emplace_back([this] { bucle(); });
    }
    void bucle() {
        for (;;) {
            Tarea t;
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return parar_ || !cola_.empty(); });
                if (cola_.empty()) return;
                t = cola_.front();
                cola_.pop_front();
            }
            const int64_t r = leer_todo(t.fd, t.d, t.n, t.p);
            if (r != static_cast<int64_t>(t.n))
                std::fprintf(stderr, "[win32_posix] lectura solapada corta: %llu bytes en %llu, leídos %lld (errno %d)\n", static_cast<unsigned long long>(t.n),
                             static_cast<unsigned long long>(t.p), static_cast<long long>(r), errno);
            HANDLE ev = t.o->hEvent;
            t.o->InternalHigh = r > 0 ? static_cast<ULONG_PTR>(r) : 0;
            {
                std::lock_guard<std::mutex> g(mf_);
                __atomic_store_n(&t.o->Internal, static_cast<ULONG_PTR>(r < 0 ? 0xC0000185u : 0), __ATOMIC_RELEASE);  // 0 = bien
            }
            cvf_.notify_all();
            senalar(ev);  // después de publicar el estado: quien espere al evento ve la petición terminada
        }
    }
    std::mutex m_, mf_;
    std::condition_variable cv_, cvf_;
    std::deque<Tarea> cola_;
    std::vector<std::thread> hilos_;
    bool parar_ = false;
};
// tamaños de lo pedido con VirtualAlloc (VirtualFree con MEM_RELEASE no lo dice) y de las proyecciones
inline std::mutex& m_tam() {
    static std::mutex m;
    return m;
}
inline std::map<void*, size_t>& tamanos() {
    static std::map<void*, size_t> t;
    return t;
}
[[maybe_unused]] inline const bool sin_sigpipe = (::signal(SIGPIPE, SIG_IGN), true);
}  // namespace ng::w32

// ---------------------------------------------------------------- errores
inline DWORD GetLastError() { return ng::w32::ultimo_error(); }
inline void SetLastError(DWORD e) { ng::w32::ultimo_error() = e; }

// ---------------------------------------------------------------- archivos
inline HANDLE CreateFileA(const char* ruta, DWORD acceso, DWORD, void*, DWORD crear, DWORD banderas, HANDLE) {
    int f = (acceso & GENERIC_WRITE) ? ((acceso & GENERIC_READ) ? O_RDWR : O_WRONLY) : O_RDONLY;
    if (crear == CREATE_NEW) f |= O_CREAT | O_EXCL;
    if (crear == CREATE_ALWAYS) f |= O_CREAT | O_TRUNC;
    f |= O_CLOEXEC;
    int fd = -1;
#ifdef O_DIRECT
    if (banderas & FILE_FLAG_NO_BUFFERING) fd = ::open(ruta, f | O_DIRECT, 0644);  // sin la caché del sistema, como en Windows
#endif
    if (fd < 0) {
        fd = ::open(ruta, f, 0644);
        if (fd < 0) { SetLastError(ng::w32::de_errno(errno)); return INVALID_HANDLE_VALUE; }
#ifdef POSIX_FADV_RANDOM
        if (banderas & (FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_NO_BUFFERING)) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    }
    auto* o = new ng::w32::Objeto(ng::w32::Objeto::archivo);
    o->fd = fd, o->solapado = (banderas & FILE_FLAG_OVERLAPPED) != 0;
    SetLastError(0);
    return o;
}
inline BOOL GetFileSizeEx(HANDLE h, LARGE_INTEGER* t) {
    if (!h || h == INVALID_HANDLE_VALUE) return FALSE;
    struct stat st {};
    if (::fstat(static_cast<ng::w32::Objeto*>(h)->fd, &st) != 0) return FALSE;
    t->QuadPart = static_cast<int64_t>(st.st_size);
    return TRUE;
}
inline BOOL ReadFile(HANDLE h, void* d, DWORD n, DWORD* leidos, OVERLAPPED* o) {
    if (!h || h == INVALID_HANDLE_VALUE) { SetLastError(ERROR_INVALID_HANDLE); return FALSE; }
    auto* x = static_cast<ng::w32::Objeto*>(h);
    const uint64_t p = o ? (static_cast<uint64_t>(o->OffsetHigh) << 32 | o->Offset) : static_cast<uint64_t>(::lseek(x->fd, 0, SEEK_CUR));
    if (x->solapado && o) {  // como Windows: el evento se reinicia, la lectura queda en vuelo
        ng::w32::reiniciar(o->hEvent);
        o->InternalHigh = 0;
        __atomic_store_n(&o->Internal, STATUS_PENDING, __ATOMIC_RELEASE);
        ng::w32::Solapada::una().encolar({x->fd, d, n, p, o});
        if (leidos) *leidos = 0;
        SetLastError(ERROR_IO_PENDING);
        return FALSE;
    }
    const int64_t r = ng::w32::leer_todo(x->fd, d, n, p);
    if (r < 0) {
        std::fprintf(stderr, "[win32_posix] lectura fallida: %u bytes en %llu (errno %d)\n", n, static_cast<unsigned long long>(p), errno);
        SetLastError(ng::w32::de_errno(errno));
        return FALSE;
    }
    if (!o) ::lseek(x->fd, static_cast<off_t>(p + static_cast<uint64_t>(r)), SEEK_SET);
    if (leidos) *leidos = static_cast<DWORD>(r);
    if (o) o->Internal = 0, o->InternalHigh = static_cast<ULONG_PTR>(r);
    return TRUE;
}
inline BOOL WriteFile(HANDLE h, const void* s, DWORD n, DWORD* escritos, OVERLAPPED* o) {
    if (!h || h == INVALID_HANDLE_VALUE) { SetLastError(ERROR_INVALID_HANDLE); return FALSE; }
    auto* x = static_cast<ng::w32::Objeto*>(h);
    uint64_t hecho = 0;
    const uint64_t p0 = o ? (static_cast<uint64_t>(o->OffsetHigh) << 32 | o->Offset) : 0;
    while (hecho < n) {
        const ssize_t r = o ? ::pwrite(x->fd, static_cast<const char*>(s) + hecho, n - hecho, static_cast<off_t>(p0 + hecho))
                            : ::write(x->fd, static_cast<const char*>(s) + hecho, n - hecho);
        if (r < 0) {
            if (errno == EINTR) continue;
            SetLastError(ng::w32::de_errno(errno));
            return FALSE;
        }
        hecho += static_cast<uint64_t>(r);
    }
    if (escritos) *escritos = static_cast<DWORD>(hecho);
    return TRUE;
}
inline BOOL FlushFileBuffers(HANDLE h) { return h && h != INVALID_HANDLE_VALUE && ::fsync(static_cast<ng::w32::Objeto*>(h)->fd) == 0; }
inline BOOL HasOverlappedIoCompleted(const OVERLAPPED* o) { return __atomic_load_n(&o->Internal, __ATOMIC_ACQUIRE) != STATUS_PENDING; }
inline BOOL GetOverlappedResult(HANDLE, OVERLAPPED* o, DWORD* bytes, BOOL esperar) {
    if (__atomic_load_n(&o->Internal, __ATOMIC_ACQUIRE) == STATUS_PENDING) {
        if (!esperar) { SetLastError(996 /* ERROR_IO_INCOMPLETE */); return FALSE; }
        ng::w32::Solapada::una().esperar(o);
    }
    if (bytes) *bytes = static_cast<DWORD>(o->InternalHigh);
    if (o->Internal != 0) { SetLastError(ERROR_HANDLE_EOF); return FALSE; }
    return TRUE;
}
inline HANDLE CreateEventA(void*, BOOL manual, BOOL inicial, const char*) {
    auto* o = new ng::w32::Objeto(ng::w32::Objeto::evento);
    o->manual = manual != 0, o->senal = inicial != 0;
    return o;
}
inline BOOL CloseHandle(HANDLE h) {
    if (!h || h == INVALID_HANDLE_VALUE) return FALSE;
    auto* o = static_cast<ng::w32::Objeto*>(h);
    if (o->fd >= 0) ::close(o->fd);
    delete o;
    return TRUE;
}
// proyección de sólo lectura (lo único que usa el motor)
inline HANDLE CreateFileMappingA(HANDLE h, void*, DWORD, DWORD, DWORD, const char*) {
    if (!h || h == INVALID_HANDLE_VALUE) return nullptr;
    LARGE_INTEGER t{};
    if (!GetFileSizeEx(h, &t)) return nullptr;
    auto* o = new ng::w32::Objeto(ng::w32::Objeto::proyeccion);
    o->fd = ::dup(static_cast<ng::w32::Objeto*>(h)->fd), o->tam = static_cast<uint64_t>(t.QuadPart);
    return o;
}
inline void* MapViewOfFile(HANDLE m, DWORD, DWORD, DWORD, SIZE_T) {
    if (!m) return nullptr;
    auto* o = static_cast<ng::w32::Objeto*>(m);
    void* p = ::mmap(nullptr, o->tam, PROT_READ, MAP_SHARED, o->fd, 0);
    if (p == MAP_FAILED) return nullptr;
    std::lock_guard<std::mutex> g(ng::w32::m_tam());
    ng::w32::tamanos()[p] = o->tam;
    return p;
}
inline BOOL UnmapViewOfFile(const void* p) {
    std::lock_guard<std::mutex> g(ng::w32::m_tam());
    auto it = ng::w32::tamanos().find(const_cast<void*>(p));
    if (it == ng::w32::tamanos().end()) return FALSE;
    ::munmap(it->first, it->second);
    ng::w32::tamanos().erase(it);
    return TRUE;
}
// «volumen»: el sistema de archivos (st_dev), para agrupar archivos del mismo disco
inline BOOL GetVolumePathNameA(const char* ruta, char* v, DWORD n) {
    struct stat st {};
    if (::stat(ruta, &st) != 0 || n < 24) return FALSE;
    std::snprintf(v, n, "dev:%llu", static_cast<unsigned long long>(st.st_dev));
    return TRUE;
}
inline BOOL MoveFileExA(const char* de, const char* a, DWORD) { return ::rename(de, a) == 0; }

// ---------------------------------------------------------------- memoria
// docs/123: con una dirección y sólo MEM_COMMIT, esas páginas ya están reservadas (se llenan al tocarlas)
inline void* VirtualAlloc(void* en, SIZE_T n, DWORD que, DWORD) {
    if (!n) return nullptr;
    if (en && que == MEM_COMMIT) return en;
    void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | (que == MEM_RESERVE ? MAP_NORESERVE : 0), -1, 0);
    if (p == MAP_FAILED) return nullptr;
    std::lock_guard<std::mutex> g(ng::w32::m_tam());
    ng::w32::tamanos()[p] = n;
    return p;
}
inline BOOL VirtualFree(void* p, SIZE_T n, DWORD que) {
    if (!p) return FALSE;
    if (que == MEM_DECOMMIT) {  // docs/123: devuelve las páginas y conserva las direcciones
        ::munlock(p, n);
        return ::madvise(p, n, MADV_DONTNEED) == 0;
    }
    std::lock_guard<std::mutex> g(ng::w32::m_tam());
    auto it = ng::w32::tamanos().find(p);
    if (it == ng::w32::tamanos().end()) return FALSE;
    ::munmap(it->first, it->second);
    ng::w32::tamanos().erase(it);
    return TRUE;
}
inline BOOL VirtualLock(void* p, SIZE_T n) {
    struct rlimit r {};
    if (::getrlimit(RLIMIT_MEMLOCK, &r) == 0 && r.rlim_cur != RLIM_INFINITY && r.rlim_cur < r.rlim_max) {
        r.rlim_cur = r.rlim_max;  // lo más que deja el sistema sin ser root
        ::setrlimit(RLIMIT_MEMLOCK, &r);
    }
    return ::mlock(p, n) == 0;
}
inline BOOL VirtualUnlock(void* p, SIZE_T n) { return ::munlock(p, n) == 0; }
inline HANDLE GetCurrentProcess() { return reinterpret_cast<HANDLE>(static_cast<intptr_t>(-1)); }
inline DWORD GetCurrentProcessId() { return static_cast<DWORD>(::getpid()); }
inline BOOL GetProcessWorkingSetSize(HANDLE, SIZE_T* mn, SIZE_T* mx) { *mn = 0, *mx = 0; return TRUE; }
inline BOOL SetProcessWorkingSetSize(HANDLE, SIZE_T, SIZE_T) { return TRUE; }  // Linux no recorta lo fijado con mlock
inline BOOL GlobalMemoryStatusEx(MEMORYSTATUSEX* m) {
    std::ifstream f("/proc/meminfo");
    bool t = false, a = false;
    uint64_t inter = 0, inter_libre = 0;  // docs/123: con el intercambio, lo pedido por todos esté en RAM o en disco
    for (std::string l; std::getline(f, l);) {  // línea a línea: las de HugePages_* no llevan unidad
        char k[64] = {};
        unsigned long long v = 0;
        if (std::sscanf(l.c_str(), "%63s %llu", k, &v) != 2) continue;
        if (!std::strcmp(k, "MemTotal:")) m->ullTotalPhys = v * 1024, t = true;
        if (!std::strcmp(k, "MemAvailable:")) m->ullAvailPhys = v * 1024, a = true;
        if (!std::strcmp(k, "SwapTotal:")) inter = v * 1024;
        if (!std::strcmp(k, "SwapFree:")) inter_libre = v * 1024;
    }
    m->ullTotalPageFile = m->ullTotalPhys + inter, m->ullAvailPageFile = m->ullAvailPhys + inter_libre;
    if (t && m->ullTotalPhys) m->dwMemoryLoad = static_cast<DWORD>(100 - 100 * m->ullAvailPhys / m->ullTotalPhys);
    return t && a;
}
inline int _putenv_s(const char* k, const char* v) { return ::setenv(k, v, 1); }
// del C de Microsoft
inline int _fseeki64(std::FILE* f, int64_t p, int desde) { return ::fseeko(f, static_cast<off_t>(p), desde); }
inline int64_t _ftelli64(std::FILE* f) { return static_cast<int64_t>(::ftello(f)); }
inline int _stricmp(const char* a, const char* b) { return ::strcasecmp(a, b); }
inline int localtime_s(std::tm* r, const std::time_t* t) { return ::localtime_r(t, r) ? 0 : 1; }  // docs/116 (la interfaz)
inline void Sleep(DWORD ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// ---------------------------------------------------------------- sockets
using SOCKET = int;
constexpr SOCKET INVALID_SOCKET = -1;
constexpr int SOCKET_ERROR = -1;
constexpr int SD_BOTH = SHUT_RDWR;
#define SO_EXCLUSIVEADDRUSE SO_REUSEADDR  // en Linux dos procesos no pueden escuchar a la vez en el mismo puerto
struct WSADATA { int nada; };
inline WORD MAKEWORD(int a, int b) { return static_cast<WORD>((a & 0xff) | ((b & 0xff) << 8)); }
inline int WSAStartup(WORD, WSADATA*) { return 0; }
inline int WSACleanup() { return 0; }
inline int closesocket(SOCKET s) { return ::close(s); }

#endif  // !_WIN32
