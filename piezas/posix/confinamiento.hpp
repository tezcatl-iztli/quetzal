// Nex Gen (Claude) — piezas/posix/confinamiento.hpp  (docs/117; antes, docs/116, todo fallaba cerrado)
// La caja de los comandos del agente en Linux. La misma cara que piezas/confinamiento.hpp; el límite lo pone el núcleo:
//   1. espacios de nombres propios (usuario, montajes, procesos, red, IPC, nombre de equipo), sin ser root. El comando ve
//      una raíz nueva con sólo: lo del sistema (/usr y pocos archivos de /etc) de sólo lectura, la carpeta de trabajo en su
//      misma ruta, /tmp (= <carpeta>/.tmp), cinco dispositivos y su propio /proc. Lo del usuario no está «prohibido»: no existe ahí;
//   2. red: ninguna (espacio de red vacío). Además seccomp sólo deja sockets de tipo UNIX: ni internet, ni 127.0.0.1, ni
//      netlink, ni vsock (el vsock no lo separa el espacio de red, y en WSL llega a Windows);
//   3. Landlock encima, por si algo del punto 1 fallara: sólo se escribe en la carpeta de trabajo, /tmp y /dev/null;
//   4. sin capacidades, sin ganar privilegios (no_new_privs) y con seccomp: nada de montar, ptrace, espacios nuevos, bpf,
//      io_uring, llaves del núcleo, inyectar en la terminal…;
//   5. el árbol entero cuelga de un «init» propio (PID 1 de la caja): muere al acabar la orden, con el plazo y si muere la
//      interfaz (se cierra la tubería de vida). Topes de procesos y de memoria del árbol.
// Si CUALQUIER paso falla, la orden no se ejecuta (falla cerrado) y Resultado::donde dice cuál.
//
// Lo que NO hace: no hay red ni con permiso (Confinamiento::red = true se rechaza); el tope de memoria del árbol y, si se
// corre como root, el de procesos se vigilan cada 50 ms desde fuera (entre dos miradas se pueden pasar); no limita el disco.
// Hace falta Linux 5.13 o posterior con Landlock y espacios de nombres de usuario permitidos. En Ubuntu 23.10+ de escritorio AppArmor
// los limita (kernel.apparmor_restrict_unprivileged_userns=1): entonces la caja no arranca y lo dice. Sólo x86-64.
//
// Cabecera sola, C++20. En `lanzar`/`arrancar`, la «línea» es el guion de bash.
#pragma once
#include "../../nucleo/win32_posix.hpp"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/capability.h>
#include <linux/filter.h>
#include <linux/landlock.h>
#include <linux/seccomp.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#ifndef NG_PSID_POSIX
#define NG_PSID_POSIX
using PSID = void*;
#endif

namespace confin {

inline constexpr const char* no_disponible = "no disponible en Linux (docs/117)";

enum class Nivel { error, sin_etiqueta, bajo, medio, alto, sistema, otro };
inline const char* nombre(Nivel n) {
    switch (n) {
        case Nivel::sin_etiqueta: return "sin etiqueta";
        case Nivel::bajo: return "baja";
        case Nivel::medio: return "media";
        case Nivel::alto: return "alta";
        case Nivel::sistema: return "sistema";
        case Nivel::otro: return "otra";
        default: return "error";
    }
}
// en Linux no hay etiquetas de integridad: siempre «sin etiqueta» (así la interfaz llama a etiquetar_baja, que prueba la caja)
inline Nivel nivel_de(const std::wstring&, DWORD* err = nullptr) {
    if (err) *err = 0;
    return Nivel::sin_etiqueta;
}
inline std::string a_utf8(const std::wstring& w) {
    std::string s;
    for (wchar_t c : w) {
        const uint32_t u = static_cast<uint32_t>(c);
        if (u < 0x80) s += static_cast<char>(u);
        else if (u < 0x800) s += static_cast<char>(0xC0 | (u >> 6)), s += static_cast<char>(0x80 | (u & 0x3F));
        else if (u < 0x10000) s += static_cast<char>(0xE0 | (u >> 12)), s += static_cast<char>(0x80 | ((u >> 6) & 0x3F)), s += static_cast<char>(0x80 | (u & 0x3F));
        else s += static_cast<char>(0xF0 | (u >> 18)), s += static_cast<char>(0x80 | ((u >> 12) & 0x3F)), s += static_cast<char>(0x80 | ((u >> 6) & 0x3F)), s += static_cast<char>(0x80 | (u & 0x3F));
    }
    return s;
}
inline std::wstring a_ancho(const std::string& s) {  // UTF-8 → wchar_t de 32 bits (mal formado: U+FFFD)
    std::wstring w;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!n || i + n > s.size()) { w += L'\xFFFD', ++i; continue; }
        uint32_t u = n == 1 ? c : c & (0x7F >> n);
        bool ok = true;
        for (int k = 1; k < n; ++k) {
            const unsigned char d = static_cast<unsigned char>(s[i + k]);
            ok = ok && (d >> 6) == 2, u = (u << 6) | (d & 0x3F);
        }
        w += ok ? static_cast<wchar_t>(u) : L'\xFFFD', i += ok ? n : 1;
    }
    return w;
}
inline bool quitar_etiqueta(const std::wstring&, std::string& error, size_t* objetos = nullptr) {
    if (objetos) *objetos = 0;
    error = "en Linux no se etiqueta nada: no hay nada que quitar";
    return false;
}
inline PSID perfil_contenedor(const wchar_t*, std::string& error) {
    error = no_disponible;
    return nullptr;
}
inline bool conceder_contenedor(const std::wstring&, PSID, bool, std::string& error, DWORD = 0) {
    error = no_disponible;
    return false;
}

struct Vista {  // docs/117 §6: en la caja, «ruta» (de fuera) enseña «copias»
    std::string ruta, copias;
    bool solo_lectura = false;
};
struct Confinamiento {
    bool activa = false;             // en Linux no se lanza nada sin la caja: apagada, falla
    bool quitar_privilegios = true;
    bool solo_escribe_marcado = false;
    unsigned max_procesos = 32;
    unsigned long long max_memoria = 1ull << 30;  // de todo el árbol (residente propia + intercambio), en bytes; 0 = sin tope
    bool limitar_interfaz = true;
    std::chrono::milliseconds plazo{std::chrono::minutes(2)};
    size_t tope_bytes = 8u << 20;
    bool error_aparte = false;
    std::wstring carpeta;     // la carpeta de trabajo (obligatoria, absoluta): lo único del usuario que se ve y se escribe
    std::wstring temporales;  // la carpeta que se ve como /tmp (vacía: <carpeta>/.tmp)
    std::vector<Vista> fuera;  // docs/117 §6: lo declarado de fuera (huella.hpp)
    std::vector<std::pair<std::wstring, std::wstring>> entorno;  // se añade al entorno mínimo (nunca se hereda el de la interfaz)
    PSID contenedor = nullptr;
    HANDLE job_padre = nullptr;
    bool red = false;         // true: se rechaza (en Linux aún no hay red con 127.0.0.1 cerrado)
    bool entorno_minimo = false;
    std::string entrada;
};
struct Resultado {
    bool arranco = false;
    std::string donde;
    DWORD error = 0;
    bool confinado = false;
    DWORD pid = 0;
    int codigo = -1;
    bool agotado = false;
    std::string salida, salida_error;
    unsigned long long bytes_salida = 0, bytes_error = 0;
    bool recortada = false;
    double ms = 0;
    unsigned procesos_total = 0, vivos_al_plazo = 0, vivos_al_final = 0;  // procesos_total: el máximo visto a la vez
    unsigned long long pico_memoria = 0;
    std::vector<std::string> quedaban, avisos;
};
struct Proceso {
    HANDLE proceso = nullptr, job = nullptr, lee = nullptr, lee_error = nullptr;
    DWORD pid = 0;  // el init de la caja, visto desde fuera
    bool confinado = false;
    std::chrono::steady_clock::time_point t0{};
    int salida = -1, salida_error = -1, estado = -1, vida = -1;
    bool recogido = false;
    void soltar() {  // cierra la caja: sin «vida» el init sale y el núcleo mata todo su árbol
        for (int* f : {&vida, &salida, &salida_error, &estado})
            if (*f >= 0) ::close(*f), *f = -1;
        if (pid && !recogido) {
            ::kill(static_cast<pid_t>(pid), SIGKILL);
            int st = 0;
            while (::waitpid(static_cast<pid_t>(pid), &st, 0) < 0 && errno == EINTR) {}
            recogido = true;
        }
    }
};

namespace caja {

// llamadas y banderas que las cabeceras de una distribución más vieja pueden no traer (números de x86-64)
inline constexpr long SYS_OPEN_TREE = 428, SYS_MOVE_MOUNT = 429, SYS_CLOSE_RANGE = 436, SYS_MOUNT_SETATTR = 442, SYS_LL_CREAR = 444, SYS_LL_REGLA = 445, SYS_LL_APLICAR = 446;
inline constexpr unsigned F_CLONAR = 1, F_CLOEXEC = O_CLOEXEC, F_RECURSIVO = 0x8000, F_VACIO = 0x1000, F_NO_SEGUIR = 0x100;
inline constexpr uint64_t M_RO = 1, M_NOSUID = 2, M_NODEV = 4, M_NOEXEC = 8;
struct AtributosMontaje {
    uint64_t poner = 0, quitar = 0, propagacion = 0, userns = 0;
};

struct Montaje {
    std::string de, a;
    bool carpeta = true;
    uint64_t atributos = 0;
};
// todo lo que necesita el hijo, preparado ANTES de clonar: la interfaz tiene varios hilos y el hijo no puede pedir memoria
struct Plan {
    std::vector<Montaje> montajes;
    std::vector<std::string> carpetas;                          // en orden (los padres antes)
    std::vector<std::pair<std::string, std::string>> enlaces;   // destino, dónde
    std::vector<std::pair<std::string, std::string>> archivos;  // dónde, contenido
    std::string trabajo;
    std::vector<std::string> escribibles;  // además de la de trabajo y /tmp: las copias de lo declarado fuera
    std::vector<std::string> args, entorno;
    std::vector<char*> argv, envp;
    std::vector<sock_filter> filtro;
    unsigned max_procesos = 0;
    unsigned long long max_memoria = 0;
    int abi_landlock = 0;
};

enum Paso : int {
    P_ESPERA = 1, P_PRIVADO, P_ABRIR, P_ATRIBUTOS, P_RAIZ, P_CARPETAS, P_PONER, P_PROC, P_SOLO_LECTURA, P_PIVOTE, P_BIFURCAR, P_LIMITES, P_LANDLOCK, P_CAPACIDADES, P_SECCOMP, P_CARPETA, P_EJECUTAR
};
inline const char* nombre_paso(int p) {
    static const char* const N[] = {"?", "esperar el mapa de usuarios", "separar los montajes", "abrir lo que se verá en la caja", "poner los atributos de los montajes", "crear la raíz nueva",
                                    "crear las carpetas de la raíz", "colocar los montajes", "montar /proc", "dejar la raíz de sólo lectura", "cambiar de raíz", "crear el proceso", "poner los límites",
                                    "aplicar Landlock", "quitar las capacidades", "aplicar seccomp", "entrar en la carpeta de trabajo", "ejecutar bash"};
    return p >= 1 && p <= P_EJECUTAR ? N[p] : N[0];
}
struct Fallo {
    int paso, error;
};

// ----------------------------------------------------------------------------- dentro del hijo: sólo llamadas al sistema
[[noreturn]] inline void morir(int fd, int paso) {
    const Fallo f{paso, errno};
    if (::write(fd, &f, sizeof f) < 0) {}
    ::_exit(126);
}
inline void sin_capacidades(int fallo) {
    if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) morir(fallo, P_CAPACIDADES);
    for (int c = 0; c < 64; ++c)
        if (::prctl(PR_CAPBSET_DROP, c, 0, 0, 0) && errno != EINVAL) morir(fallo, P_CAPACIDADES);
    if (::prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0)) morir(fallo, P_CAPACIDADES);
    __user_cap_header_struct h{};
    h.version = _LINUX_CAPABILITY_VERSION_3;
    __user_cap_data_struct d[2]{};
    if (::syscall(SYS_capset, &h, d)) morir(fallo, P_CAPACIDADES);
}
inline void aplicar_landlock(const Plan& P, int fallo) {
    struct {
        uint64_t fs = 0, red = 0, ambito = 0;
    } at;
    const int v = P.abi_landlock;
    const uint64_t LEE = (1ull << 0) | (1ull << 2) | (1ull << 3);  // ejecutar, leer archivo, leer carpeta
    uint64_t todo = (1ull << 13) - 1;                                // ABI 1: hasta MAKE_SYM
    if (v >= 2) todo |= 1ull << 13;                                  // REFER
    if (v >= 3) todo |= 1ull << 14;                                  // TRUNCATE
    if (v >= 5) todo |= 1ull << 15;                                  // IOCTL_DEV
    at.fs = todo;
    if (v >= 4) at.red = 3;     // enlazar y conectar TCP: sin ninguna regla que lo permita
    if (v >= 6) at.ambito = 3;  // sockets abstractos y señales hacia fuera de la caja
    const int rs = static_cast<int>(::syscall(SYS_LL_CREAR, &at, v >= 6 ? 24u : v >= 4 ? 16u : 8u, 0u));
    if (rs < 0) morir(fallo, P_LANDLOCK);
    auto regla = [&](const char* ruta, uint64_t permiso) {
        landlock_path_beneath_attr r{};
        r.allowed_access = permiso & todo;
        r.parent_fd = ::open(ruta, O_PATH | O_CLOEXEC);
        if (r.parent_fd < 0 || ::syscall(SYS_LL_REGLA, rs, LANDLOCK_RULE_PATH_BENEATH, &r, 0u)) morir(fallo, P_LANDLOCK);
        ::close(r.parent_fd);
    };
    const uint64_t DISP = (1ull << 6) | (1ull << 11);  // crear dispositivos de caracteres o de bloques: nunca
    regla("/", LEE);
    regla(P.trabajo.c_str(), todo & ~DISP);
    regla("/tmp", todo & ~DISP);
    for (const auto& r : P.escribibles) regla(r.c_str(), todo & ~DISP);
    for (const char* d : {"/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom"}) regla(d, (1ull << 1) | (1ull << 2) | (1ull << 14) | (1ull << 15));
    if (::syscall(SYS_LL_APLICAR, rs, 0u)) morir(fallo, P_LANDLOCK);
    ::close(rs);
}
// crea «ruta» (absoluta, dentro de la raíz nueva montada en /tmp) con el prefijo /tmp; buffers fijos: sin memoria dinámica
struct Ruta {
    char b[4200];
    explicit Ruta(const std::string& r) {
        std::memcpy(b, "/tmp", 4);
        const size_t n = std::min<size_t>(r.size(), sizeof b - 5);
        std::memcpy(b + 4, r.data(), n), b[4 + n] = 0;
    }
};
[[noreturn]] inline void hijo(const Plan& P, int listo, int fallo, int estado, int vida, int entrada, int salida, int error) {
    char ya = 0;
    if (::read(listo, &ya, 1) != 1) morir(fallo, P_ESPERA);
    ::prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
    // 1. la raíz nueva
    if (::mount(nullptr, "/", nullptr, MS_REC | MS_PRIVATE, nullptr)) morir(fallo, P_PRIVADO);
    int fds[64];
    for (size_t i = 0; i < P.montajes.size(); ++i) {
        const Montaje& m = P.montajes[i];
        fds[i] = static_cast<int>(::syscall(SYS_OPEN_TREE, AT_FDCWD, m.de.c_str(), F_CLONAR | F_CLOEXEC | F_NO_SEGUIR | (m.carpeta ? F_RECURSIVO : 0u)));
        if (fds[i] < 0) morir(fallo, P_ABRIR);
        AtributosMontaje a;
        a.poner = m.atributos;
        if (::syscall(SYS_MOUNT_SETATTR, fds[i], "", F_VACIO | (m.carpeta ? F_RECURSIVO : 0u), &a, sizeof a)) morir(fallo, P_ATRIBUTOS);
    }
    ::umask(022);
    if (::mount("quetzal", "/tmp", "tmpfs", MS_NOSUID | MS_NODEV, "mode=755,size=1m")) morir(fallo, P_RAIZ);
    for (const auto& d : P.carpetas)
        if (::mkdir(Ruta(d).b, 0755) && errno != EEXIST) morir(fallo, P_CARPETAS);
    for (const auto& [destino, donde] : P.enlaces)
        if (::symlink(destino.c_str(), Ruta(donde).b)) morir(fallo, P_CARPETAS);
    auto crear = [&](const std::string& donde, const std::string& contenido) {
        const int f = ::open(Ruta(donde).b, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (f < 0 || ::write(f, contenido.data(), contenido.size()) != static_cast<ssize_t>(contenido.size())) morir(fallo, P_CARPETAS);
        ::close(f);
    };
    static const std::string nada;
    for (const auto& [donde, contenido] : P.archivos) crear(donde, contenido);
    for (size_t i = 0; i < P.montajes.size(); ++i) {
        const Montaje& m = P.montajes[i];
        if (!m.carpeta) crear(m.a, nada);
        if (::syscall(SYS_MOVE_MOUNT, fds[i], "", AT_FDCWD, Ruta(m.a).b, 4u)) morir(fallo, P_PONER);
        ::close(fds[i]);
    }
    if (::mount("proc", "/tmp/proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC | MS_RDONLY, nullptr)) morir(fallo, P_PROC);
    if (::mount(nullptr, "/tmp", nullptr, MS_REMOUNT | MS_BIND | MS_RDONLY | MS_NOSUID | MS_NODEV, nullptr)) morir(fallo, P_SOLO_LECTURA);
    if (::chdir("/tmp") || ::syscall(SYS_pivot_root, ".", ".") || ::umount2(".", MNT_DETACH) || ::chdir("/")) morir(fallo, P_PIVOTE);
    if (::sethostname("quetzal", 7)) {}
    // 2. el proceso de la orden (este queda de init)
    sigset_t s;
    ::sigemptyset(&s), ::sigaddset(&s, SIGCHLD), ::sigprocmask(SIG_SETMASK, &s, nullptr);  // el init: SIGCHLD sólo dentro de ppoll
    struct sigaction sa{};
    sa.sa_handler = [](int) {};
    ::sigaction(SIGCHLD, &sa, nullptr);
    const pid_t orden = static_cast<pid_t>(::syscall(SYS_clone, SIGCHLD, 0, 0, 0, 0));
    if (orden < 0) morir(fallo, P_BIFURCAR);
    if (orden == 0) {
        ::setsid();
        for (int i = 1; i < 65; ++i) {
            struct sigaction d{};
            d.sa_handler = SIG_DFL;
            ::sigaction(i, &d, nullptr);  // la interfaz ignora SIGPIPE: el comando no debe heredarlo
        }
        ::sigemptyset(&s), ::sigprocmask(SIG_SETMASK, &s, nullptr);
        if (::chdir(P.trabajo.c_str())) morir(fallo, P_CARPETA);
        auto limite = [&](auto que, unsigned long long n) {
            rlimit r{}, a{};
            ::getrlimit(que, &a);
            r.rlim_cur = r.rlim_max = std::min<rlim_t>(n, a.rlim_max);
            if (::setrlimit(que, &r)) morir(fallo, P_LIMITES);
        };
        limite(RLIMIT_CORE, 0);
        if (P.max_procesos) limite(RLIMIT_NPROC, P.max_procesos + 1);  // + el init; cuenta por espacio de usuario (no vale para root)
        if (P.max_memoria) limite(RLIMIT_DATA, P.max_memoria);
        if (::dup2(entrada, 0) < 0 || ::dup2(salida, 1) < 0 || ::dup2(error, 2) < 0) morir(fallo, P_EJECUTAR);
        // «fallo» se queda en el 3 (se cierra solo al ejecutar) y todo lo demás se cierra
        if (fallo != 3) {
            if (::dup3(fallo, 3, O_CLOEXEC) < 0) morir(fallo, P_EJECUTAR);
            fallo = 3;
        }
        if (::syscall(SYS_CLOSE_RANGE, 4u, ~0u, 0u)) morir(fallo, P_EJECUTAR);
        sin_capacidades(fallo);
        aplicar_landlock(P, fallo);
        sock_fprog prog{static_cast<unsigned short>(P.filtro.size()), const_cast<sock_filter*>(P.filtro.data())};
        if (::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog, 0, 0)) morir(fallo, P_SECCOMP);
        ::execve(P.argv[0], P.argv.data(), P.envp.data());
        morir(fallo, P_EJECUTAR);
    }
    // 3. el init: recoge huérfanos, dice cómo acabó la orden y sale cuando la interfaz cierra «vida» (o muere)
    sin_capacidades(fallo);
    if (::dup3(estado, 0, O_CLOEXEC) < 0 || ::dup3(vida, 1, O_CLOEXEC) < 0) ::_exit(125);
    ::syscall(SYS_CLOSE_RANGE, 2u, ~0u, 0u);
    sigset_t libre;
    ::sigemptyset(&libre);
    for (bool dicho = false;;) {
        int st = 0;
        for (pid_t p; (p = ::waitpid(-1, &st, WNOHANG)) > 0;)
            if (p == orden && !dicho) {
                const int c = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
                if (::write(0, &c, sizeof c) < 0) {}
                dicho = true;
            }
        pollfd v{1, POLLIN, 0};
        if (::ppoll(&v, 1, nullptr, &libre) > 0 && (v.revents & (POLLHUP | POLLERR | POLLIN))) ::_exit(0);
    }
}

// ----------------------------------------------------------------------------- fuera: preparar el plan
inline bool existe(const std::string& r, struct stat& st) { return ::lstat(r.c_str(), &st) == 0; }
inline std::string real(const std::string& r) {
    char* p = ::realpath(r.c_str(), nullptr);
    std::string s = p ? p : "";
    std::free(p);
    return s;
}
inline bool cuelga(const std::string& a, const std::string& de) { return a == de || (a.size() > de.size() && a.compare(0, de.size(), de) == 0 && (de == "/" || a[de.size()] == '/')); }
// la carpeta de trabajo: absoluta, sin «..», de verdad (sin enlaces en ningún tramo), lejos de la raíz, ni el perfil del
// usuario ni nada que lo contenga, ni dentro de lo que la caja monta por su cuenta
inline bool carpeta_valida(const std::string& c, std::string& error) {
    struct stat st{};
    if (c.empty() || c[0] != '/' || c.size() > 3000) return error = "la ruta no es absoluta o es demasiado larga", false;
    if (real(c) != c) return error = "no existe o su ruta pasa por un enlace o lleva «..»: " + c, false;
    if (!existe(c, st) || !S_ISDIR(st.st_mode)) return error = "no es una carpeta: " + c, false;
    if (std::count(c.begin(), c.end(), '/') < 3) return error = "la carpeta está demasiado cerca de la raíz: " + c, false;
    for (const char* p : {"/tmp", "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/dev", "/proc", "/sys", "/boot"})
        if (cuelga(c, p)) return error = std::string("la carpeta de trabajo no puede estar en ") + p, false;
    if (const char* h = std::getenv("HOME"); h && *h && cuelga(real(h), c)) return error = "es la carpeta personal o la contiene: " + c, false;
    return true;
}
inline std::vector<sock_filter> filtro_seccomp() {
    std::vector<sock_filter> f;
    auto pon = [&](uint16_t c, uint32_t k, uint8_t si = 0, uint8_t no = 0) { f.push_back(sock_filter{c, si, no, k}); };
    const uint32_t NEGAR = SECCOMP_RET_ERRNO | EPERM, NO_HAY = SECCOMP_RET_ERRNO | ENOSYS, SIN_FAMILIA = SECCOMP_RET_ERRNO | EAFNOSUPPORT;
    auto cargar = [&](size_t d) { pon(BPF_LD | BPF_W | BPF_ABS, static_cast<uint32_t>(d)); };
    auto si_es = [&](uint32_t nr, uint32_t que) { pon(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 1), pon(BPF_RET | BPF_K, que); };
    cargar(offsetof(seccomp_data, arch));
    pon(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0), pon(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS);  // 32 bits: otra tabla de llamadas
    cargar(offsetof(seccomp_data, nr));
    pon(BPF_JMP | BPF_JGE | BPF_K, 0x40000000u, 0, 1), pon(BPF_RET | BPF_K, NO_HAY);  // x32
    for (long n : {long{SYS_mount}, long{SYS_umount2}, long{SYS_pivot_root}, long{SYS_chroot}, long{SYS_unshare}, long{SYS_setns}, long{SYS_ptrace}, long{SYS_process_vm_readv}, long{SYS_process_vm_writev},
                   long{SYS_kcmp}, long{SYS_bpf}, long{SYS_perf_event_open}, long{SYS_keyctl}, long{SYS_add_key}, long{SYS_request_key}, long{SYS_userfaultfd}, long{SYS_kexec_load}, long{SYS_kexec_file_load},
                   long{SYS_init_module}, long{SYS_finit_module}, long{SYS_delete_module}, long{SYS_reboot}, long{SYS_swapon}, long{SYS_swapoff}, long{SYS_acct}, long{SYS_quotactl}, long{SYS_syslog},
                   long{SYS_open_by_handle_at}, long{SYS_name_to_handle_at}, long{SYS_settimeofday}, long{SYS_clock_settime}, long{SYS_adjtimex}, long{SYS_clock_adjtime}, long{SYS_sethostname},
                   long{SYS_setdomainname}, long{SYS_iopl}, long{SYS_ioperm}, long{SYS_modify_ldt}, long{SYS_vhangup}, long{SYS_move_pages}, long{SYS_migrate_pages}, long{SYS_mbind},
                   // la interfaz nueva de montajes (428…433, 442), pidfd_getfd, quotactl_fd y las de montajes posteriores
                   428L, 429L, 430L, 431L, 432L, 433L, 442L, 438L, 443L, 457L, 458L, 467L})
        si_es(static_cast<uint32_t>(n), NEGAR);
    for (long n : {425L, 426L, 427L, long{SYS_clone3}}) si_es(static_cast<uint32_t>(n), NO_HAY);  // io_uring; clone3 (sus banderas van en memoria: glibc vuelve a clone)
    // clone con espacios de nombres nuevos
    pon(BPF_JMP | BPF_JEQ | BPF_K, SYS_clone, 0, 4);
    cargar(offsetof(seccomp_data, args[0]));
    pon(BPF_JMP | BPF_JSET | BPF_K, 0x7E020080u, 0, 1), pon(BPF_RET | BPF_K, NEGAR);
    cargar(offsetof(seccomp_data, nr));
    // socket y socketpair: sólo AF_UNIX
    for (long n : {long{SYS_socket}, long{SYS_socketpair}}) {
        pon(BPF_JMP | BPF_JEQ | BPF_K, static_cast<uint32_t>(n), 0, 4);
        cargar(offsetof(seccomp_data, args[0]));
        pon(BPF_JMP | BPF_JEQ | BPF_K, AF_UNIX, 1, 0), pon(BPF_RET | BPF_K, SIN_FAMILIA);
        cargar(offsetof(seccomp_data, nr));
    }
    // ioctl que escriben en la terminal de otro
    pon(BPF_JMP | BPF_JEQ | BPF_K, SYS_ioctl, 0, 5);
    cargar(offsetof(seccomp_data, args[1]));
    pon(BPF_JMP | BPF_JEQ | BPF_K, TIOCSTI, 1, 0), pon(BPF_JMP | BPF_JEQ | BPF_K, 0x541Cu /*TIOCLINUX*/, 0, 1), pon(BPF_RET | BPF_K, NEGAR);
    cargar(offsetof(seccomp_data, nr));
    pon(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    return f;
}
inline bool preparar(const std::string& guion, const Confinamiento& c, Plan& P, std::string& error) {
#if !defined(__x86_64__)
    return error = "la caja sólo está hecha para x86-64", false;
#endif
    P.trabajo = a_utf8(c.carpeta);
    while (P.trabajo.size() > 1 && P.trabajo.back() == '/') P.trabajo.pop_back();
    if (!carpeta_valida(P.trabajo, error)) return false;
    if (guion.size() > 120000) return error = "el comando pasa de 120 000 bytes", false;
    if (guion.find('\0') != std::string::npos) return error = "el comando lleva un byte nulo", false;
    if (c.red) return error = "en Linux los comandos todavía no pueden tener red (docs/117)", false;
    P.abi_landlock = static_cast<int>(::syscall(SYS_LL_CREAR, nullptr, 0, 1u));
    if (P.abi_landlock < 1) return error = "este núcleo no tiene Landlock", false;
    std::string tmp = c.temporales.empty() ? P.trabajo + "/.tmp" : a_utf8(c.temporales);
    struct stat st{};
    if (existe(tmp, st) && !S_ISDIR(st.st_mode)) ::unlink(tmp.c_str());  // un comando anterior lo cambió por otra cosa (p. ej. un enlace a fuera)
    ::mkdir(tmp.c_str(), 0700);
    if (real(tmp) != tmp || !cuelga(tmp, P.trabajo)) return error = "la carpeta de temporales no está dentro de la de trabajo: " + tmp, false;

    const uint64_t RO = M_RO | M_NOSUID | M_NODEV;
    auto carpetas_de = [&](const std::string& ruta) {  // la ruta y sus padres
        for (size_t i = 1; i <= ruta.size(); ++i)
            if (i == ruta.size() || ruta[i] == '/')
                if (const std::string d = ruta.substr(0, i); std::find(P.carpetas.begin(), P.carpetas.end(), d) == P.carpetas.end()) P.carpetas.push_back(d);
    };
    for (const char* d : {"/usr", "/etc", "/dev", "/proc", "/tmp"}) carpetas_de(d);
    P.montajes.push_back({"/usr", "/usr", true, RO});
    for (const char* d : {"/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32"}) {
        if (!existe(d, st)) continue;
        if (S_ISLNK(st.st_mode)) {
            char b[256];
            const ssize_t n = ::readlink(d, b, sizeof b);
            if (n > 0 && n < static_cast<ssize_t>(sizeof b)) P.enlaces.emplace_back(std::string(b, static_cast<size_t>(n)), d);
        } else if (S_ISDIR(st.st_mode)) carpetas_de(d), P.montajes.push_back({d, d, true, RO});
    }
    // de /etc, sólo lo que hace falta para arrancar programas; nada con datos del usuario ni claves (ni passwd: va uno inventado)
    for (const char* e : {"/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/nsswitch.conf", "/etc/mime.types", "/etc/magic", "/etc/ssl/certs", "/etc/ca-certificates",
                          "/etc/java", "/etc/perl", "/etc/locale.alias"}) {
        const std::string r = real(e);
        if (r.empty() || !existe(r, st) || !(S_ISDIR(st.st_mode) || S_ISREG(st.st_mode))) continue;
        const std::string a = e;
        carpetas_de(S_ISDIR(st.st_mode) ? a : a.substr(0, a.rfind('/')));
        P.montajes.push_back({r, a, S_ISDIR(st.st_mode), RO});
    }
    if (const std::string z = real("/etc/localtime"); cuelga(z, "/usr")) P.enlaces.emplace_back(z, "/etc/localtime");
    for (const char* d : {"/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom"}) P.montajes.push_back({d, d, false, M_NOSUID | M_NOEXEC});
    P.enlaces.emplace_back("/proc/self/fd", "/dev/fd"), P.enlaces.emplace_back("/proc/self/fd/0", "/dev/stdin");
    P.enlaces.emplace_back("/proc/self/fd/1", "/dev/stdout"), P.enlaces.emplace_back("/proc/self/fd/2", "/dev/stderr");
    const std::string u = std::to_string(::geteuid()), g = std::to_string(::getegid());
    P.archivos.emplace_back("/etc/passwd", "quetzal:x:" + u + ":" + g + "::" + P.trabajo + ":/bin/bash\n");
    P.archivos.emplace_back("/etc/group", "quetzal:x:" + g + ":\n");
    P.archivos.emplace_back("/etc/hosts", "127.0.0.1 localhost\n");
    for (const auto& [ruta, copias, solo] : c.fuera) {  // antes que la de trabajo: puede colgar de una de éstas
        for (const char* p : {"/tmp", "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/dev", "/proc"})
            if (cuelga(ruta, p)) return error = "no se puede enseñar en la caja: " + ruta, false;
        if (ruta.size() < 2 || ruta[0] != '/' || real(ruta) != ruta || cuelga(ruta, P.trabajo)) return error = "no se puede enseñar en la caja: " + ruta, false;
        if (real(copias) != copias || !existe(copias, st) || !S_ISDIR(st.st_mode) || cuelga(copias, P.trabajo)) return error = "faltan las copias de " + ruta, false;
        carpetas_de(ruta);
        P.montajes.push_back({copias, ruta, true, M_NOSUID | M_NODEV | (solo ? M_RO : 0)});
        if (!solo) P.escribibles.push_back(ruta);
    }
    carpetas_de(P.trabajo);
    P.montajes.push_back({P.trabajo, P.trabajo, true, M_NOSUID | M_NODEV});
    P.montajes.push_back({tmp, "/tmp", true, M_NOSUID | M_NODEV});
    if (P.montajes.size() > 64) return error = "demasiados montajes", false;

    P.args = {"/bin/bash", "--noprofile", "--norc", "-c", guion};
    std::map<std::string, std::string> v{{"PATH", "/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin"}, {"HOME", P.trabajo}, {"PWD", P.trabajo}, {"TMPDIR", "/tmp"}, {"LANG", "C.UTF-8"},
                                         {"TERM", "dumb"}, {"USER", "quetzal"}, {"LOGNAME", "quetzal"}, {"SHELL", "/bin/bash"}};
    for (const auto& [n, x] : c.entorno) v[a_utf8(n)] = a_utf8(x);
    for (const auto& [n, x] : v) P.entorno.push_back(n + "=" + x);
    for (auto& a : P.args) P.argv.push_back(a.data());
    for (auto& e : P.entorno) P.envp.push_back(e.data());
    P.argv.push_back(nullptr), P.envp.push_back(nullptr);
    P.filtro = filtro_seccomp();
    P.max_procesos = c.max_procesos, P.max_memoria = c.max_memoria;
    return true;
}
inline bool escribir(const std::string& ruta, const std::string& s) {
    const int f = ::open(ruta.c_str(), O_WRONLY | O_CLOEXEC);
    if (f < 0) return false;
    const bool ok = ::write(f, s.data(), s.size()) == static_cast<ssize_t>(s.size());
    const int e = errno;
    ::close(f), errno = e;
    return ok;
}

struct Vivo {
    pid_t pid;
    std::string nombre;
};
// los procesos que cuelgan del init (sin contarlo): el árbol de /proc por ppid (los huérfanos pasan a ser hijos del init)
inline std::vector<Vivo> arbol(pid_t init) {
    struct F {
        pid_t pid, padre;
        std::string nombre;
        bool zombi;
    };
    std::vector<F> todos;
    if (DIR* d = ::opendir("/proc")) {
        while (const dirent* e = ::readdir(d)) {
            if (e->d_name[0] < '1' || e->d_name[0] > '9') continue;
            std::ifstream f(std::string("/proc/") + e->d_name + "/stat");
            std::string l;
            if (!std::getline(f, l, '\0')) continue;
            const size_t a = l.find('('), b = l.rfind(')');
            if (a == std::string::npos || b == std::string::npos || b + 4 >= l.size()) continue;
            todos.push_back({static_cast<pid_t>(std::atoi(e->d_name)), static_cast<pid_t>(std::atoi(l.c_str() + b + 4)), l.substr(a + 1, b - a - 1), l[b + 2] == 'Z'});
        }
        ::closedir(d);
    }
    std::vector<Vivo> r;
    std::vector<pid_t> cola{init};
    for (size_t i = 0; i < cola.size(); ++i)
        for (const F& x : todos)
            if (x.padre == cola[i] && std::find(cola.begin(), cola.end(), x.pid) == cola.end()) {
                cola.push_back(x.pid);
                if (!x.zombi) r.push_back({x.pid, x.nombre});
            }
    return r;
}
inline unsigned long long memoria_de(pid_t pid) {  // anónima + compartida (memfd) + intercambio, en bytes
    std::ifstream f("/proc/" + std::to_string(pid) + "/status");
    unsigned long long t = 0;
    for (std::string l; std::getline(f, l);)
        for (const char* k : {"RssAnon:", "RssShmem:", "VmSwap:"})
            if (l.rfind(k, 0) == 0) t += std::strtoull(l.c_str() + std::strlen(k), nullptr, 10) * 1024;
    return t;
}

}  // namespace caja

// Arranca la orden en su caja. Devuelve false si no arrancó (r.donde dice por qué). No espera.
inline bool arrancar(const std::wstring& linea, const Confinamiento& c, Proceso& p, Resultado& r) {
    auto falla = [&](const std::string& d, int e) { return r.arranco = false, r.donde = d, r.error = static_cast<DWORD>(e), false; };
    if (!c.activa) return falla("en Linux no se ejecuta nada sin confinar", 0);
    if (c.entrada.size() > 60000) return falla("entrada de más de 60 KB", EINVAL);
    caja::Plan P;
    std::string err;
    if (!caja::preparar(a_utf8(linea), c, P, err)) return falla(err, 0);
    int listo[2], fallo[2], estado[2], vida[2], sal[2], er[2] = {-1, -1}, ent[2] = {-1, -1};
    std::vector<int> abiertos;
    auto tubo = [&](int (&t)[2]) {
        if (::pipe2(t, O_CLOEXEC)) return false;
        abiertos.push_back(t[0]), abiertos.push_back(t[1]);
        return true;
    };
    auto cerrar = [&](int f) {
        ::close(f);
        std::erase(abiertos, f);
    };
    auto cerrar_todo = [&] {
        for (int f : abiertos) ::close(f);
        abiertos.clear();
    };
    if (!tubo(listo) || !tubo(fallo) || !tubo(estado) || !tubo(vida) || !tubo(sal) || (c.error_aparte && !tubo(er)) || (!c.entrada.empty() && !tubo(ent))) {
        const int e = errno;
        cerrar_todo();
        return falla("pipe2", e);
    }
    int lee_ent;
    if (!c.entrada.empty()) {
        if (::write(ent[1], c.entrada.data(), c.entrada.size()) != static_cast<ssize_t>(c.entrada.size())) { cerrar_todo(); return falla("escribir la entrada", errno); }
        cerrar(ent[1]), lee_ent = ent[0];
    } else {
        lee_ent = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (lee_ent < 0) { cerrar_todo(); return falla("/dev/null", errno); }
        abiertos.push_back(lee_ent);
    }
    // el hijo no debe tener nada de la interfaz por debajo del 3 que se confunda con sus tuberías: se usan números altos
    for (int* f : {&listo[0], &fallo[1], &estado[1], &vida[0], &sal[1], &er[1], &lee_ent}) {
        if (*f < 0) continue;
        const int n = ::fcntl(*f, F_DUPFD_CLOEXEC, 10);
        if (n < 0) { const int e = errno; cerrar_todo(); return falla("fcntl", e); }
        cerrar(*f), *f = n, abiertos.push_back(n);
    }
    sigset_t todas, antes;  // ningún manejador de la interfaz corre en el hijo antes de que ponga los suyos
    ::sigfillset(&todas), ::pthread_sigmask(SIG_SETMASK, &todas, &antes);
    const unsigned long banderas = CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWPID | CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWUTS | SIGCHLD;
    const uid_t uid = ::geteuid();
    const gid_t gid = ::getegid();
    const pid_t pid = static_cast<pid_t>(::syscall(SYS_clone, banderas, 0, 0, 0, 0));
    if (pid == 0) {
        ::close(listo[1]), ::close(fallo[0]), ::close(estado[0]), ::close(vida[1]), ::close(sal[0]);
        caja::hijo(P, listo[0], fallo[1], estado[1], vida[0], lee_ent, sal[1], er[1] >= 0 ? er[1] : sal[1]);
    }
    const int e_clon = errno;
    ::pthread_sigmask(SIG_SETMASK, &antes, nullptr);
    if (pid < 0) {
        cerrar_todo();
        return falla(std::string("este sistema no deja crear la caja (espacios de nombres de usuario): ") + std::strerror(e_clon), e_clon);
    }
    auto abortar = [&](const std::string& d, int e) {
        ::kill(pid, SIGKILL);
        int st = 0;
        while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        cerrar_todo();
        return falla(d, e);
    };
    for (int f : {listo[0], fallo[1], estado[1], vida[0], sal[1], er[1], lee_ent})
        if (f >= 0) cerrar(f);
    const std::string pr = "/proc/" + std::to_string(pid) + "/";
    if (!caja::escribir(pr + "setgroups", "deny") || !caja::escribir(pr + "gid_map", std::to_string(gid) + " " + std::to_string(gid) + " 1") ||
        !caja::escribir(pr + "uid_map", std::to_string(uid) + " " + std::to_string(uid) + " 1"))
        return abortar("el mapa de usuarios de la caja", errno);
    if (::write(listo[1], "1", 1) != 1) return abortar("avisar a la caja", errno);
    cerrar(listo[1]);
    // «fallo» se cierra solo cuando bash ya se está ejecutando; si trae algo, es el paso que no se pudo poner
    caja::Fallo f{};
    size_t n = 0;
    for (;;) {
        pollfd q{fallo[0], POLLIN, 0};
        const int k = ::poll(&q, 1, 20000);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return abortar("la caja no respondió en 20 s", ETIMEDOUT);
        const ssize_t l = ::read(fallo[0], reinterpret_cast<char*>(&f) + n, sizeof f - n);
        if (l < 0 && errno == EINTR) continue;
        if (l <= 0) break;
        if ((n += static_cast<size_t>(l)) == sizeof f) break;
    }
    if (n) {
        std::string d = std::string("no se pudo ") + caja::nombre_paso(f.paso) + ": " + std::strerror(f.error);
        std::ifstream aa("/proc/sys/kernel/apparmor_restrict_unprivileged_userns");
        if (char x = 0; aa.get(x) && x == '1') d += " (AppArmor limita aquí los espacios de nombres: kernel.apparmor_restrict_unprivileged_userns=1)";
        return abortar(d, f.error);
    }
    cerrar(fallo[0]);
    p.pid = static_cast<DWORD>(pid), p.salida = sal[0], p.salida_error = er[0], p.estado = estado[0], p.vida = vida[1], p.confinado = true, p.recogido = false;
    for (int x : {p.salida, p.salida_error, p.estado})
        if (x >= 0) ::fcntl(x, F_SETFL, O_NONBLOCK);
    p.t0 = std::chrono::steady_clock::now();
    r.arranco = true, r.confinado = true, r.pid = p.pid;
    return true;
}
// Espera a que termine la orden (o venza el plazo o un tope), leyendo sin bloquearse. Al volver no queda nada vivo.
inline void esperar(Proceso& p, const Confinamiento& c, Resultado& r) {
    using reloj = std::chrono::steady_clock;
    const pid_t init = static_cast<pid_t>(p.pid);
    char buf[65536];
    auto leer = [&](int& fd, std::string& a, unsigned long long& total) {  // un trozo como mucho: así el plazo se mira siempre
        if (fd < 0) return false;
        const ssize_t n = ::read(fd, buf, sizeof buf);
        if (n == 0) { ::close(fd), fd = -1; return false; }
        if (n < 0) return false;
        total += static_cast<unsigned long long>(n);
        if (a.size() < c.tope_bytes) a.append(buf, std::min<size_t>(static_cast<size_t>(n), c.tope_bytes - a.size()));
        if (total > a.size()) r.recortada = true;
        return true;
    };
    auto matar = [&] {
        if (p.recogido) return;
        ::kill(init, SIGKILL);  // muere el PID 1 de la caja: el núcleo mata a todos los demás antes de que waitpid vuelva
        int st = 0;
        while (::waitpid(init, &st, 0) < 0 && errno == EINTR) {}
        p.recogido = true;
    };
    auto mirada = p.t0;
    r.codigo = 137;
    for (bool acabo = false; !acabo;) {
        pollfd q[3] = {{p.estado, POLLIN, 0}, {p.salida, POLLIN, 0}, {p.salida_error, POLLIN, 0}};
        ::poll(q, 3, 50);
        leer(p.salida, r.salida, r.bytes_salida), leer(p.salida_error, r.salida_error, r.bytes_error);
        int cod = 0;
        if (const ssize_t n = ::read(p.estado, &cod, sizeof cod); n == static_cast<ssize_t>(sizeof cod)) {
            r.codigo = cod, acabo = true;
            for (const auto& v : caja::arbol(init)) r.quedaban.push_back(v.nombre);
            r.vivos_al_final = static_cast<unsigned>(r.quedaban.size());
        } else if (n == 0) acabo = true;  // el init murió sin decir nada (lo mató alguien de fuera)
        const auto ahora = reloj::now();
        if (!acabo && ahora - mirada >= std::chrono::milliseconds(50)) {
            mirada = ahora;
            const auto v = caja::arbol(init);
            unsigned long long m = 0;
            for (const auto& x : v) m += caja::memoria_de(x.pid);
            r.procesos_total = std::max<unsigned>(r.procesos_total, static_cast<unsigned>(v.size())), r.pico_memoria = std::max(r.pico_memoria, m);
            const bool muchos = c.max_procesos && v.size() > c.max_procesos, mucha = c.max_memoria && m > c.max_memoria;
            if (muchos) r.avisos.push_back("se cerró por pasar de " + std::to_string(c.max_procesos) + " procesos a la vez");
            if (mucha) r.avisos.push_back("se cerró por pasar de " + std::to_string(c.max_memoria >> 20) + " MB de memoria");
            acabo = muchos || mucha;
        }
        if (!acabo && ahora - p.t0 > c.plazo) {
            r.agotado = true, acabo = true;
            for (const auto& v : caja::arbol(init)) r.quedaban.push_back(v.nombre);
            r.vivos_al_plazo = static_cast<unsigned>(r.quedaban.size());
        }
    }
    matar();
    // ya no queda nadie que escriba: se vacía lo que hubiera en las tuberías
    while (leer(p.salida, r.salida, r.bytes_salida)) {}
    while (leer(p.salida_error, r.salida_error, r.bytes_error)) {}
    r.ms = std::chrono::duration<double, std::milli>(reloj::now() - p.t0).count();
}
inline Resultado lanzar(const std::wstring& linea, const Confinamiento& c) {
    Resultado r;
    Proceso p;
    if (arrancar(linea, c, p, r)) esperar(p, c, r);
    p.soltar();
    return r;
}
// En Windows etiqueta la carpeta; aquí comprueba que la carpeta vale y que la caja FUNCIONA en este equipo (la arranca de verdad)
inline bool etiquetar_baja(const std::wstring& carpeta, std::string& error, size_t* objetos = nullptr) {
    if (objetos) *objetos = 0;
    Confinamiento c;
    c.activa = true, c.carpeta = carpeta, c.plazo = std::chrono::seconds(20);
    const Resultado r = lanzar(L"[ $$ -ne 1 ] && [ -w . ] && [ ! -w /usr ] && exit 42", c);
    if (!r.arranco) return error = r.donde, false;
    if (r.codigo != 42) return error = "la caja arranca pero no se comporta como debe (código " + std::to_string(r.codigo) + ")", false;
    return true;
}
inline std::wstring orden_powershell(const std::string& comando, bool = true) { return a_ancho(comando); }  // en Linux, un guion de bash

}  // namespace confin
