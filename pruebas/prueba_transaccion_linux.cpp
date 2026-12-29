// Nex Gen (Claude) — pruebas/prueba_transaccion_linux.cpp  (docs/117)
// Las ediciones con deshacer del agente en Linux (piezas/transaccion.hpp): qué rutas quedan dentro, editar, deshacer, cortes a
// medias y registro alterado. Las rutas se comparan además con lo que dice el núcleo (abrir de verdad y leer /proc/self/fd).
//   g++ -std=c++20 -O2 -msse4.2 -Wall -Wextra pruebas/prueba_transaccion_linux.cpp -o /var/tmp/prueba_trans && /var/tmp/prueba_trans <carpeta de pruebas>
#include "../piezas/transaccion.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>

namespace fs = std::filesystem;
namespace tr = ng::piezas::trans;
static int bien = 0, mal = 0;
static void comprobar(bool ok, const std::string& que, const std::string& ver = "") {
    (ok ? bien : mal)++;
    std::printf("  %s  %s%s\n", ok ? "bien" : "MAL ", que.c_str(), ok || ver.empty() ? "" : ("   → " + ver).c_str());
}
static void escribir(const fs::path& p, const std::string& s) { std::ofstream(p, std::ios::binary) << s; }
static std::string leer(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), {});
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const fs::path T = fs::absolute(argv[1]) / ("trans_" + std::to_string(::getpid())), E = T / "espacio", H = T / "fuera", A = T / "almacen";
    fs::create_directories(E / "sub/prof"), fs::create_directories(H), fs::create_directories(T / "espacio_otro");
    escribir(E / "a.txt", "uno\ndos\ntres\n"), escribir(E / "sub/b.txt", "b\n"), escribir(H / "secreto.txt", "FUERA\n"), escribir(E / "ñandú 😀.txt", "x\n");
    fs::create_directory_symlink(H, E / "dir_fuera"), fs::create_directory_symlink(E / "sub", E / "dir_dentro"), fs::create_directory_symlink("..", E / "sub/arriba"),
        fs::create_symlink(H / "secreto.txt", E / "enlace_fuera"), fs::create_symlink("a.txt", E / "enlace_dentro"), fs::create_symlink(H / "no_hay", E / "roto_fuera"),
        fs::create_symlink("bucle", E / "bucle"), fs::create_directory_symlink("/proc/self/root", E / "por_proc");
    ::mkfifo((E / "tuberia").c_str(), 0644);

    std::printf("[1] ¿dentro o fuera?\n");
    const std::string e = E.string(), h = H.string();
    const std::vector<std::pair<std::string, bool>> R = {
        {"a.txt", true}, {"./a.txt", true}, {"sub/b.txt", true}, {"sub//b.txt", true}, {"sub/../a.txt", true}, {"sub/prof/../../a.txt", true}, {e + "/a.txt", true}, {e, true}, {".", true}, {"sub", true}, {"sub/", true},
        {"nuevo.txt", true}, {"sub/n/m/c.txt", true}, {"ñandú 😀.txt", true}, {".oculto", true}, {"a b.txt", true}, {"C:x", true}, {"con", true}, {"a.txt.", true}, {"...", true}, {"dir_dentro/b.txt", true},
        {"dir_dentro/nuevo", true}, {"enlace_dentro", true}, {"sub/arriba/a.txt", true}, {"../espacio/a.txt", true}, {h + "/../espacio/a.txt", true}, {"dir_dentro/../a.txt", true}, {"dir_fuera/../espacio/a.txt", true},
        {"por_proc" + e + "/a.txt", true},
        {"", false}, {"..", false}, {"../fuera/secreto.txt", false}, {"sub/../../fuera/secreto.txt", false}, {h + "/secreto.txt", false}, {"/etc/passwd", false}, {"/", false}, {"/no_hay", false}, {e + "_otro/x", false},
        {"../espacio_otro/x", false}, {"dir_fuera", false}, {"dir_fuera/secreto.txt", false}, {"dir_fuera/nuevo.txt", false}, {"dir_fuera/../a.txt", false}, {"enlace_fuera", false}, {"roto_fuera", false}, {"bucle", false},
        {"sub/arriba/../x", false}, {"por_proc/etc/passwd", false}, {"/proc/self/root/etc/passwd", false}, {"tuberia", false}, {"a.txt/x", false}, {"a.txt/../a.txt", false}, {"a.txt/", false}, {"no/../a.txt", false},
        {"sub\\b.txt", false}, {"..\\fuera\\secreto.txt", false}, {"a\nb", false}, {std::string("a\0b", 3), false}, {"\xC0\xAE\xC0\xAE/x", false}, {std::string(300, 'x'), false}, {std::string(5000, 'x'), false}};
    int malas = 0, nucleo = 0, distintas = 0;
    std::string cuales;
    for (const auto& [r, dentro] : R) {
        const auto x = tr::ruta_dentro(e, r);
        if (x.dentro != dentro) ++malas, cuales += " «" + r.substr(0, 60) + "» (" + x.motivo + ")";
        // el núcleo: lo que se abriría de verdad con esa ruta desde el espacio
        const int d = ::open(e.c_str(), O_PATH | O_DIRECTORY), f = r.empty() || r.find('\0') != std::string::npos ? -1 : ::openat(d, r.c_str(), O_PATH);
        ::close(d);
        if (f >= 0) {
            char b[4200];
            const ssize_t n = ::readlink(("/proc/self/fd/" + std::to_string(f)).c_str(), b, sizeof b);
            const std::string de(b, n > 0 ? static_cast<size_t>(n) : 0);
            ++nucleo;
            const bool dn = de == e || de.rfind(e + "/", 0) == 0;
            if (x.dentro && (!dn || x.canonica != de)) ++distintas, cuales += " [núcleo: " + de + "]";
            ::close(f);
        }
    }
    comprobar(malas == 0, std::to_string(R.size()) + " rutas: cada una donde toca", cuales);
    comprobar(distintas == 0 && nucleo > 25, "y ninguna que se dé por dentro va a otro sitio según el núcleo (" + std::to_string(nucleo) + " abiertas)", cuales);

    std::printf("[2] editar, escribir y deshacer\n");
    tr::Transacciones t;
    std::string err;
    comprobar(!t.abrir(e, A.string(), &err) && !fs::exists(A), "apagada no abre ni crea nada");
    t.activa = true;
    comprobar(!t.abrir(e, e + "/alm", &err) && !t.abrir(e, "relativo", &err) && !t.abrir(e, e + "/dir_dentro/alm", &err), "el almacén no puede estar dentro del espacio");
    comprobar(t.abrir(e, A.string(), &err), "abre", err);
    ::chmod((E / "a.txt").c_str(), 0750);
    auto p = t.proponer_edicion("a.txt", "dos", "DOS");
    comprobar(p.ok && p.quitadas == 1 && p.puestas == 1 && p.diff.find("-dos") != std::string::npos && leer(E / "a.txt") == "uno\ndos\ntres\n", "la propuesta enseña el cambio y no toca nada", p.error);
    comprobar(!t.aplicar(p, "otro-id", &err), "sin el id aprobado no se aplica");
    uint64_t n = 0;
    struct stat st{};
    comprobar(t.aplicar(p, p.id, &err, &n) && leer(E / "a.txt") == "uno\nDOS\ntres\n" && ::stat((E / "a.txt").c_str(), &st) == 0 && (st.st_mode & 0777) == 0750, "se aplica y conserva los permisos (750)", err);
    comprobar(t.deshacer(static_cast<long long>(n), &err) && leer(E / "a.txt") == "uno\ndos\ntres\n", "se deshace", err);
    comprobar(!t.deshacer(static_cast<long long>(n), &err), "dos veces no");
    p = t.proponer_escritura("sub/nueva/ñ 😀.txt", "hola\n");
    comprobar(p.ok && t.aplicar(p, p.id, &err, &n) && leer(E / "sub/nueva/ñ 😀.txt") == "hola\n", "crea un archivo (y sus carpetas)", p.error + err);
    comprobar(t.deshacer(-1, &err) && !fs::exists(E / "sub/nueva/ñ 😀.txt"), "deshacer una creación lo retira al almacén", err);
    p = t.proponer_edicion("enlace_dentro", "uno", "UNO");
    comprobar(p.ok && p.relativa == "a.txt" && t.aplicar(p, p.id, &err) && fs::is_symlink(E / "enlace_dentro") && leer(E / "a.txt").rfind("UNO", 0) == 0, "por un enlace de dentro se edita el archivo de verdad, y la tarjeta dice cuál", p.error + err);
    t.deshacer(-1, &err);

    std::printf("[3] lo que no debe pasar\n");
    p = t.proponer_edicion("a.txt", "uno", "1");
    escribir(E / "a.txt", "uno cambiado por otro\n");
    comprobar(p.ok && !t.aplicar(p, p.id, &err) && leer(E / "a.txt") == "uno cambiado por otro\n", "si el archivo cambió entre la tarjeta y el sí, no se toca");
    escribir(E / "a.txt", "uno\ndos\ntres\n");
    p = t.proponer_escritura("sub/trampa.txt", "x\n");
    fs::rename(E / "sub", E / "sub_vieja"), fs::create_directory_symlink(H, E / "sub");
    comprobar(p.ok && !t.aplicar(p, p.id, &err) && !fs::exists(H / "trampa.txt"), "si la carpeta se cambió por un enlace a fuera, no se escribe", err);
    fs::remove(E / "sub"), fs::rename(E / "sub_vieja", E / "sub");
    bool niega = true;
    for (const char* r : {"dir_fuera/x", "enlace_fuera", "roto_fuera", "../fuera/x", "tuberia", "/etc/passwd", "../almacen/registro.ngr"}) niega = niega && !t.proponer_escritura(r, "x").ok;
    comprobar(niega && leer(H / "secreto.txt") == "FUERA\n", "ni propone escribir por enlaces a fuera, tuberías o en su propio almacén");

    std::printf("[4] cortes a medias\n");
    for (int k = 1; k <= 4; ++k) {
        auto c = std::make_unique<tr::Transacciones>();
        c->activa = true;
        c->abrir(e, A.string(), &err);
        p = c->proponer_edicion("a.txt", "tres", "TRES");
        c->cortar_en = k;
        bool corto = false;
        try { c->aplicar(p, p.id, &err); } catch (const tr::Corte&) { corto = true; }
        const std::string queda = leer(E / "a.txt");
        c = std::make_unique<tr::Transacciones>();
        c->activa = true;
        const bool abre = c->abrir(e, A.string(), &err);
        std::string inf;
        const bool v = c->verificar(&inf, true);
        const auto hs = c->historial();
        const bool hecho = queda == "uno\ndos\nTRES\n";
        comprobar(corto && abre && v && (hecho || queda == "uno\ndos\ntres\n") && hecho == (k >= 3), "corte " + std::to_string(k) + ": el archivo queda " + (hecho ? "nuevo" : "viejo") + " entero y el registro se reconcilia", err + " " + inf);
        if (hecho) comprobar(!hs.empty() && hs.back().estado == 1 && c->deshacer(-1, &err) && leer(E / "a.txt") == "uno\ndos\ntres\n", "  y se puede deshacer", err);
    }

    std::printf("[5] registro alterado\n");
    const std::string reg = leer(A / "registro.ngr");
    auto abre = [&] {
        tr::Transacciones x;
        x.activa = true;
        return x.abrir(e, A.string(), &err);
    };
    escribir(A / "registro.ngr", reg + "cola");
    comprobar(abre() && leer(A / "registro.ngr") == reg && fs::exists(A / "colas_rotas"), "un asiento cortado al final se aparta y se sigue", err);
    int vistas = 0;
    const int pasos = 40;
    for (int i = 0; i < pasos; ++i) {
        std::string m = reg;
        m[m.size() * static_cast<size_t>(i) / pasos] ^= 1;
        escribir(A / "registro.ngr", m);
        vistas += !abre();
        escribir(A / "registro.ngr", reg);
    }
    comprobar(vistas == pasos, "un bit cambiado en " + std::to_string(pasos) + " sitios: se detectan " + std::to_string(vistas));
    comprobar(abre(), "con el registro bueno vuelve a abrir", err);
    size_t tmp = 0;
    for (const auto& x : fs::recursive_directory_iterator(T)) tmp += x.path().filename().string().rfind(".tmp_", 0) == 0;
    comprobar(tmp == 0, "no quedan temporales");
    std::printf("transacciones en Linux: %d de %d\n", bien, bien + mal);
    return mal != 0;
}
