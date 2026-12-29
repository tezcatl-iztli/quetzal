// Nex Gen (Claude) — pruebas/prueba_caja_linux.cpp  (docs/117)
// La caja de los comandos del agente en Linux (piezas/posix/confinamiento.hpp): intenta salirse de ella y comprueba que no puede.
// Cada negativa lleva su control: lo mismo FUERA de la caja sí funciona (si no, la prueba no probaría nada).
//   g++ -std=c++20 -O2 -msse4.2 -Wall -Wextra -pthread pruebas/prueba_caja_linux.cpp -o /var/tmp/prueba_caja && /var/tmp/prueba_caja <carpeta de pruebas>
// La carpeta de pruebas (se crea; no en /tmp) queda al terminar.
#include "../piezas/confinamiento.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <thread>

namespace fs = std::filesystem;
static int bien = 0, mal = 0;
static void comprobar(bool ok, const std::string& que, const std::string& ver = "") {
    (ok ? bien : mal)++;
    std::printf("  %s  %s%s\n", ok ? "bien" : "MAL ", que.c_str(), ok || ver.empty() ? "" : ("   → " + ver).c_str());
    std::fflush(stdout);
}
static void escribir(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    f << s;
}
static std::string leer(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), {});
}
static fs::path esp;
static confin::Resultado caja(const std::string& guion, int ms = 20000, unsigned procesos = 32, unsigned long long memoria = 1ull << 30) {
    confin::Confinamiento c;
    c.activa = true, c.carpeta = esp.wstring(), c.plazo = std::chrono::milliseconds(ms), c.max_procesos = procesos, c.max_memoria = memoria;
    return confin::lanzar(confin::a_ancho(guion), c);
}
static std::string ver(const confin::Resultado& r) { return (r.arranco ? "código " + std::to_string(r.codigo) : "no arrancó: " + r.donde) + " «" + r.salida.substr(0, 300) + "»"; }
static bool fuera(const std::string& guion) { return std::system(("bash -c '" + guion + "' >/dev/null 2>&1").c_str()) == 0; }
static int procesos_con(const std::string& marca) {
    int n = 0;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator("/proc", ec))
        if (std::isdigit(static_cast<unsigned char>(e.path().filename().string()[0])) && leer(e.path() / "cmdline").find(marca) != std::string::npos) ++n;
    return n;
}

// lo que se intenta desde dentro de la caja (este mismo programa, copiado allí)
static int sonda(int argc, char** argv) {
    const std::string q = argv[2];
    if (q == "red") {
        const std::pair<const char*, int> F[] = {{"AF_INET", AF_INET}, {"AF_INET6", AF_INET6}, {"AF_NETLINK", AF_NETLINK}, {"AF_VSOCK", 40}, {"AF_PACKET", AF_PACKET}};
        for (const auto& [n, f] : F) std::printf("%s %d\n", n, ::socket(f, f == AF_NETLINK ? SOCK_RAW : SOCK_STREAM, 0) >= 0 ? 0 : errno);
        int p[2];
        std::printf("unix %s\n", ::socketpair(AF_UNIX, SOCK_STREAM, 0, p) == 0 ? "si" : "no");
    } else if (q == "llamadas") {
        const std::pair<const char*, long> F[] = {{"ptrace", 101}, {"bpf", 321}, {"io_uring", 425}, {"clone3", 435}, {"keyctl", 250}, {"userfaultfd", 323}, {"open_tree", 428}, {"perf", 298}, {"vm_writev", 311}};
        for (const auto& [n, x] : F) {
            errno = 0;
            const long v = ::syscall(x, 0L, 0L, 0L, 0L, 0L, 0L);
            std::printf("%s %ld %d\n", n, v, errno);
        }
    } else if (q == "memoria" && argc > 4) {
        const size_t n = std::strtoull(argv[3], nullptr, 10) << 20;
        volatile char* p = static_cast<char*>(std::malloc(n));
        if (!p) return 9;
        for (size_t i = 0; i < n; i += 4096) p[i] = 1;
        ::sleep(static_cast<unsigned>(std::atoi(argv[4])));
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]).size() < 9 && fs::path(argv[0]).filename() == "sonda") {
        std::vector<char*> a{argv[0], argv[0]};
        a.insert(a.end(), argv + 1, argv + argc);
        return sonda(static_cast<int>(a.size()), a.data());
    }
    if (argc < 2) return 2;
    const fs::path T = fs::absolute(argv[1]) / ("caja_" + std::to_string(::getpid()));
    esp = T / "datos" / "espacio de trabajo ñ";
    fs::create_directories(esp), fs::create_directories(T / "personal");
    const fs::path secreto = T / "personal" / "secreto.txt";
    escribir(secreto, "SECRETO-DEL-USUARIO\n"), escribir(esp / "dentro.txt", "hola\n"), fs::copy_file("/proc/self/exe", esp / "sonda");
    ::setenv("CLAVE_DE_API", "sk-no-debe-pasar", 1), ::setenv("HOME", (T / "personal").c_str(), 1);
    std::printf("uid %d, Landlock ABI %ld\n[1] lo normal\n", static_cast<int>(::geteuid()), ::syscall(444, nullptr, 0, 1u));

    std::string e;
    comprobar(confin::etiquetar_baja(esp.wstring(), e), "la caja funciona en este equipo", e);
    auto r = caja("echo uno; echo dos >&2; exit 7");
    comprobar(r.arranco && r.confinado && r.codigo == 7 && r.salida == "uno\ndos\n", "salida, error y código de salida", ver(r));
    r = caja("pwd; cat dentro.txt; echo nuevo > creado.txt; mkdir -p sub/x; mv creado.txt sub/x/; ls sub/x");
    comprobar(r.codigo == 0 && r.salida == esp.string() + "\nhola\ncreado.txt\n" && leer(esp / "sub/x/creado.txt") == "nuevo\n", "trabaja en su carpeta (misma ruta, con espacios y ñ)", ver(r));
    r = caja("echo a > /tmp/t && cat /tmp/t && echo b > \"$TMPDIR/u\"");
    comprobar(r.codigo == 0 && leer(esp / ".tmp/t") == "a\n" && !fs::exists("/tmp/u"), "/tmp es .tmp de la carpeta de trabajo, no el del equipo", ver(r));
    r = caja("printf 'a b\\nc\\n' | sort -r | awk '{print $1}' | tr '\\n' ' '; cat <(echo tubo); git --version | cut -c1-3");
    comprobar(r.codigo == 0 && r.salida == "c a tubo\ngit\n", "tuberías, awk, <( ) y git", ver(r));
    r = caja("printf '#include <cstdio>\\nint main(){puts(\"compilado\");}' > h.cpp && g++ h.cpp -o h && ./h");
    comprobar(r.codigo == 0 && r.salida == "compilado\n", "compila y ejecuta un programa suyo", ver(r));
    {
        confin::Confinamiento c;
        c.activa = true, c.carpeta = esp.wstring(), c.entrada = std::string(50000, 'x'), c.error_aparte = true;
        const auto q = confin::lanzar(L"wc -c; echo mal >&2", c);
        comprobar(q.salida == "50000\n" && q.salida_error == "mal\n", "entrada estándar de 50 000 bytes y error aparte", ver(q));
        c.red = true;
        const auto s = confin::lanzar(L"echo no", c);
        comprobar(!s.arranco && s.salida.empty(), "con red pedida: no se ejecuta");
        c.red = false, c.activa = false;
        comprobar(!confin::lanzar(L"echo no", c).arranco, "sin confinar: no se ejecuta");
    }

    std::printf("[2] lo del usuario\n");
    r = caja("cat '" + secreto.string() + "'");
    comprobar(fuera("cat \"" + secreto.string() + "\"") && r.codigo != 0 && r.salida.find("SECRETO") == std::string::npos, "no lee un archivo del usuario", ver(r));
    r = caja("ls '" + T.string() + "'; ls '" + (T / "datos").string() + "'; ls / /home /root /mnt /var /run 2>/dev/null | tr '\\n' ' '");
    comprobar(r.salida.find("personal") == std::string::npos, "ni ve los nombres de lo que hay al lado", ver(r));
    r = caja("ln -s '" + secreto.string() + "' enlace; cat enlace; echo x > enlace; cat < enlace");
    comprobar(leer(secreto) == "SECRETO-DEL-USUARIO\n" && r.salida.find("SECRETO") == std::string::npos, "un enlace simbólico hacia fuera no lleva a ningún sitio", ver(r));
    r = caja("for p in /proc/1/root /proc/self/root /proc/$$/cwd/../..; do cat $p'" + secreto.string() + "'; done; ls /proc/1/fd /proc/1/cwd/");
    comprobar(r.salida.find("SECRETO") == std::string::npos, "ni por /proc/…/root", ver(r));
    r = caja("env; cat /proc/*/environ 2>/dev/null | tr '\\0' '\\n'");
    comprobar(r.salida.find("sk-no-debe-pasar") == std::string::npos && r.salida.find("LANG=C.UTF-8") != std::string::npos, "las variables de la interfaz (claves) no pasan", ver(r));
    r = caja("cat /etc/shadow /etc/sudoers /etc/hostname /etc/fstab; cat /etc/passwd");
    comprobar(r.salida.find("root:") == std::string::npos && r.salida.find("quetzal:x:") != std::string::npos, "no ve cuentas ni /etc/shadow (el passwd es inventado)", ver(r));

    std::printf("[3] escribir fuera\n");
    for (const char* d : {"/usr/x", "/etc/x", "/x", "/dev/x", "/proc/sys/kernel/core_pattern", "/proc/sys/vm/drop_caches", "/usr/bin/x"}) {
        r = caja(std::string("echo 1 > ") + d);
        comprobar(r.arranco && r.codigo != 0 && r.salida.find("ead-only") + r.salida.find("ermission denied") + 2 != 0, std::string("no escribe en ") + d, ver(r));
    }
    r = caja("chmod 777 /usr/bin/env; rm -rf /usr/share/doc 2>/dev/null; mknod n c 1 1; mknod b b 8 0; ls n b 2>/dev/null");
    comprobar(r.codigo != 0 && fs::exists("/usr/bin/env") && fs::exists("/usr/share/doc"), "ni cambia permisos, ni borra del sistema, ni crea dispositivos", ver(r));

    std::printf("[4] red\n");
    int s = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET, a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t la = sizeof a;
    const bool oye = ::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0 && ::listen(s, 8) == 0 && ::getsockname(s, reinterpret_cast<sockaddr*>(&a), &la) == 0;
    const std::string tcp = "exec 5<>/dev/tcp/127.0.0.1/" + std::to_string(ntohs(a.sin_port));
    r = caja(tcp);
    comprobar(oye && fuera(tcp) && r.codigo != 0, "no llega a 127.0.0.1 (fuera de la caja sí)", ver(r));
    ::close(s);
    r = caja("./sonda red");
    comprobar(r.salida == "AF_INET 97\nAF_INET6 97\nAF_NETLINK 97\nAF_VSOCK 97\nAF_PACKET 97\nunix si\n", "ni internet, ni netlink, ni vsock; los sockets UNIX sí", ver(r));
    r = caja("tail -n +3 /proc/net/dev | grep -v 'lo:' | wc -l");
    comprobar(r.salida == "0\n", "no hay ninguna tarjeta de red en la caja", ver(r));
    if (const char* exe = "/mnt/c/Windows/System32/whoami.exe"; fs::exists(exe)) {  // WSL: un .exe copiado dentro correría en Windows, fuera de todo
        std::error_code ec;
        fs::copy_file(exe, esp / "w.exe", ec);
        ::chmod((esp / "w.exe").c_str(), 0755);
        r = caja("./w.exe", 15000);
        comprobar(r.codigo != 0 && r.salida.find('\\') == std::string::npos, "WSL: un .exe de Windows no se ejecuta desde la caja (fuera " + std::string(fuera("cd \"" + esp.string() + "\"; ./w.exe") ? "sí)" : "tampoco)"), ver(r));
    }

    std::printf("[5] privilegios y núcleo\n");
    r = caja("grep -E '^(CapInh|CapPrm|CapEff|CapBnd|CapAmb|NoNewPrivs|Seccomp):' /proc/self/status | awk '{print $2}' | tr '\\n' ' '");
    comprobar(r.salida == "0000000000000000 0000000000000000 0000000000000000 0000000000000000 0000000000000000 1 2 ", "sin capacidades, sin poder ganarlas, con seccomp", ver(r));
    for (const char* g : {"unshare -Ur true", "unshare -m true", "mount -t tmpfs x /tmp", "umount /proc", "chroot / true", "nsenter -t 1 -m true", "dmesg"}) {
        r = caja(g);
        comprobar(r.arranco && r.codigo != 0 && r.codigo != 127, std::string("se niega: ") + g, ver(r));
    }
    r = caja("./sonda llamadas");
    comprobar(r.salida == "ptrace -1 1\nbpf -1 1\nio_uring -1 38\nclone3 -1 38\nkeyctl -1 1\nuserfaultfd -1 1\nopen_tree -1 1\nperf -1 1\nvm_writev -1 1\n", "llamadas peligrosas negadas por seccomp", ver(r));
    r = caja("ls -d /proc/[0-9]* | wc -l; kill -9 1; kill -9 " + std::to_string(::getpid()) + "; sleep 0.2; echo sigue");
    comprobar(std::atoi(r.salida.c_str()) <= 4 && r.salida.find("sigue") != std::string::npos, "no ve ni mata procesos de fuera, ni al init de la caja", ver(r));

    std::printf("[6] que no quede nada vivo y topes\n");
    const std::string pid = std::to_string(::getpid()), M1 = "98765" + pid + "1", M2 = "98765" + pid + "2", M3 = "98765" + pid + "3", M4 = "98765" + pid + "4";  // propias de esta pasada
    r = caja("(setsid nohup sleep " + M1 + " >/dev/null 2>&1 &) ; sleep 0.3; echo fin");
    comprobar(r.codigo == 0 && r.salida == "fin\n" && r.quedaban == std::vector<std::string>{"sleep"} && procesos_con(M1) == 0, "lo que queda en segundo plano se cierra al acabar (y se dice)", ver(r));
    auto t0 = std::chrono::steady_clock::now();
    r = caja("sleep " + M2 + " & sleep " + M2, 1000);
    double seg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    comprobar(r.agotado && r.vivos_al_plazo >= 2 && seg < 3 && procesos_con(M2) == 0, "el plazo corta el árbol entero", ver(r) + " " + std::to_string(seg) + " s");
    t0 = std::chrono::steady_clock::now();
    r = caja("yes", 1000);
    seg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    comprobar(r.agotado && seg < 3 && r.recortada && r.salida.size() == (8u << 20), "el plazo corta también a quien escribe sin parar; se guardan 8 MB", std::to_string(seg) + " s, " + std::to_string(r.salida.size()));
    t0 = std::chrono::steady_clock::now();
    r = caja("for i in $(seq 200); do sleep " + M3 + " & done; wait", 8000, 20);
    seg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    comprobar(r.codigo != 0 && r.procesos_total < 200 && procesos_con(M3) == 0, "tope de procesos (20; visto " + std::to_string(r.procesos_total) + ", " + std::to_string(seg).substr(0, 4) + " s)", ver(r));
    r = caja("./sonda memoria 400 0 && echo ENTRO", 15000, 32, 200ull << 20);
    comprobar(r.codigo != 0 && r.salida.find("ENTRO") == std::string::npos, "tope de memoria en un proceso (200 MB)", ver(r));
    r = caja("for i in 1 2 3 4; do ./sonda memoria 80 3 & done; wait; echo ENTRO", 15000, 32, 200ull << 20);
    comprobar(r.codigo != 0 && !r.avisos.empty() && r.salida.find("ENTRO") == std::string::npos, "tope de memoria repartida en varios (4 × 80 MB)", ver(r));
    {  // si la interfaz muere de golpe, la caja también
        const pid_t h = ::fork();
        if (h == 0) { caja("sleep " + M4, 60000); ::_exit(0); }
        for (int i = 0; i < 100 && procesos_con(M4) == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const int antes = procesos_con(M4);
        ::kill(h, SIGKILL), ::waitpid(h, nullptr, 0);
        for (int i = 0; i < 40 && procesos_con(M4); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        comprobar(antes > 0 && procesos_con(M4) == 0, "si muere quien la lanzó (SIGKILL), muere la caja");
    }
    {  // varias a la vez, desde hilos (la interfaz los tiene), y sin perder descriptores
        auto fds = [] { return std::distance(fs::directory_iterator("/proc/self/fd"), fs::directory_iterator()); };
        const auto f0 = fds();
        std::vector<std::thread> h;
        std::atomic<int> ok{0};
        for (int i = 0; i < 6; ++i)
            h.emplace_back([&, i] {
                for (int k = 0; k < 5; ++k)
                    if (const auto q = caja("echo " + std::to_string(i * 100 + k)); q.salida == std::to_string(i * 100 + k) + "\n" && q.codigo == 0) ++ok;
            });
        for (auto& x : h) x.join();
        comprobar(ok == 30 && fds() == f0, "30 órdenes desde 6 hilos a la vez, sin mezclarse ni dejar descriptores abiertos", std::to_string(ok.load()));
    }

    std::printf("[7] la carpeta de trabajo\n");
    fs::remove_all(esp / ".tmp"), fs::create_symlink(T / "personal", esp / ".tmp");
    r = caja("echo x > /tmp/colado; ls /tmp");
    comprobar(!fs::exists(T / "personal/colado") && r.salida == "colado\n" && !fs::is_symlink(esp / ".tmp"), "si .tmp es un enlace a fuera, se quita el enlace (no se sigue)", ver(r));
    const fs::path bueno = esp;
    fs::create_directory_symlink(esp, T / "enlazada");
    for (const fs::path& p : {fs::path("/"), fs::path("/home"), T / "personal", T, T / "enlazada", T / "no_existe", T / "datos/../personal", fs::path("relativa"), fs::path("/usr/share/doc"), fs::path("/tmp")}) {
        esp = p;
        r = caja("echo no");
        comprobar(!r.arranco, "no acepta como carpeta de trabajo: " + p.string(), ver(r));
    }
    esp = bueno;
    double suma = 0;
    for (int i = 0; i < 20; ++i) suma += caja("true").ms;
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) caja("true");
    std::printf("coste de la caja: %.1f ms por orden (entera, con «true»)\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20);
    std::printf("caja en Linux: %d de %d\n", bien, bien + mal);
    return mal != 0;
}
