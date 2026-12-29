// Nex Gen (Claude) — pruebas/prueba_huella_linux.cpp  (docs/117 §6)
// Escribir fuera de la carpeta de trabajo en Linux: con la caja de verdad, qué llega al disco, qué no, y si se deshace.
//   g++ -std=c++20 -O1 -msse4.2 -Wall -Wextra -pthread pruebas/prueba_huella_linux.cpp -o /var/tmp/huella
//   /var/tmp/huella <carpeta de pruebas (no en /tmp)>
#include "../piezas/huella.hpp"

#include <cstdio>
#include <fstream>
#include <functional>
#include <map>

namespace fs = std::filesystem;
static int bien = 0, mal = 0;
static void comprobar(bool ok, const std::string& que, const std::string& ver = "") {
    (ok ? bien : mal)++;
    std::printf("  %s  %s%s\n", ok ? "bien" : "MAL ", que.c_str(), ok || ver.empty() ? "" : ("\n        → " + ver).c_str());
}
static void escribir(const fs::path& p, const std::string& s) { std::ofstream(p, std::ios::binary) << s; }
static std::string leer(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return f ? std::string(std::istreambuf_iterator<char>(f), {}) : "(no existe)";
}
static bool tiene(const std::string& s, const std::string& x) { return s.find(x) != std::string::npos; }
static unsigned modo(const fs::path& p) {
    struct stat st{};
    return ::lstat(p.c_str(), &st) ? 0 : st.st_mode & 07777;
}
// todo lo que hay debajo: tipo, permisos y contenido
static std::map<std::string, std::string> foto(const fs::path& d) {
    std::map<std::string, std::string> m;
    for (const auto& e : fs::recursive_directory_iterator(d)) {
        struct stat st{};
        ::lstat(e.path().c_str(), &st);
        m[e.path().string()] = std::to_string(st.st_mode) + (S_ISREG(st.st_mode) ? leer(e.path()) : "");
    }
    return m;
}

static fs::path T, C, E, D;  // pruebas, carpeta personal, carpeta de trabajo, almacén
static huella::Zonas Z;
struct Vuelta {
    huella::Huella h;
    confin::Resultado r;
    std::string error, cambios;
    bool preparada = false, cerrada = false;
};
static Vuelta orden(const std::vector<std::string>& declara, const std::string& guion, int plazo_ms = 20000, const std::function<void()>& entre = nullptr, const std::vector<std::string>& lee = {}) {
    Vuelta v;
    huella::Opciones o;
    o.activa = true;
    if (!(v.preparada = v.h.preparar(o, Z, declara, D.wstring(), v.error, lee)) || !v.h.abrir(v.error)) return v;
    confin::Confinamiento k;
    k.activa = true, k.carpeta = E.wstring(), k.plazo = std::chrono::milliseconds(plazo_ms), k.fuera = v.h.vistas();
    v.r = confin::lanzar(confin::a_ancho(guion), k);
    if (entre) entre();
    v.cerrada = v.h.cerrar(v.error, !v.r.arranco || v.r.agotado || !v.r.avisos.empty());
    v.cambios = v.h.cambios();
    return v;
}
static std::string ver(const Vuelta& v) { return "arrancó=" + std::to_string(v.r.arranco) + " " + v.r.donde + " código=" + std::to_string(v.r.codigo) + " error=«" + v.error + "» salida=«" + v.r.salida + "» " + v.h.estado + "\n" + v.cambios; }

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    fs::create_directories(argv[1]);
    T = fs::canonical(argv[1]) / ("huella_" + std::to_string(::getpid()));
    C = T / "casa", E = C / "quetzal/datos/espacio", D = C / "quetzal/datos/deshacer_fuera";
    const fs::path N = C / "Notas del año", G = C / "cajón";
    for (const auto& d : {E, N, G, C / "con sub/sub", C / ".config", C / "quetzal/build", T / "ajeno"}) fs::create_directories(d);
    escribir(N / "a.txt", "uno\ndos\n"), escribir(N / "b.txt", "VECINO-SIN-DECLARAR\n"), escribir(N / "borrar.txt", "adiós\n"), escribir(N / "guion.sh", "echo hola\n"), escribir(G / "x.txt", "x\n"), escribir(G / "y.txt", "y\n");
    escribir(G / ".oculto", "clave\n"), escribir(C / "suelto.txt", "suelto\n"), escribir(C / ".bashrc", "# mío\n"), escribir(T / "ajeno/z.txt", "z\n"), escribir(N / "solo_leer.txt", "r\n"), escribir(E / "dentro.txt", "d\n");
    ::chmod((N / "guion.sh").c_str(), 0750), ::chmod((N / "solo_leer.txt").c_str(), 0444);
    fs::create_symlink(T / "ajeno", C / "enlace"), fs::create_symlink(N / "a.txt", N / "enlace.txt"), fs::create_symlink("/no/hay", N / "roto"), fs::create_hard_link(N / "b.txt", C / "con sub/duro.txt");
    ::setenv("HOME", C.c_str(), 1);
    Z = huella::zonas_por_defecto(E.wstring(), (C / "quetzal/build").wstring(), (C / "quetzal/datos").wstring());
    const std::string n = N.string(), g = G.string(), c = C.string();

    std::printf("[a] qué rutas se pueden declarar\n");
    using huella::Zona;
    for (const auto& [r, z] : std::vector<std::pair<std::string, Zona>>{
             {n + "/a.txt", Zona::usuario}, {n + "/nuevo.txt", Zona::usuario}, {g, Zona::usuario}, {g + "/", Zona::usuario}, {c + "/suelto.txt", Zona::usuario}, {E.string() + "/dentro.txt", Zona::trabajo}, {E.string(), Zona::trabajo},
             {c, Zona::prohibida}, {"/", Zona::prohibida}, {"", Zona::prohibida}, {"notas.txt", Zona::prohibida}, {"~/x", Zona::prohibida}, {c + "/.bashrc", Zona::prohibida}, {c + "/.ssh/id", Zona::prohibida}, {c + "/.config", Zona::prohibida},
             {n + "/.git/hooks/pre-commit", Zona::prohibida}, {n + "/../suelto.txt", Zona::prohibida}, {n + "/./a.txt", Zona::prohibida}, {n + "//a.txt", Zona::prohibida}, {n + "/*.txt", Zona::prohibida}, {n + "/a\nb", Zona::prohibida},
             {n + "/a\tb", Zona::prohibida}, {n + "/\xff", Zona::prohibida}, {n + "/enlace.txt", Zona::prohibida}, {n + "/roto", Zona::prohibida}, {c + "/enlace/z.txt", Zona::prohibida}, {c + "/enlace/nuevo.txt", Zona::prohibida},
             {(T / "ajeno/z.txt").string(), Zona::prohibida}, {c + "/quetzal/datos/memoria.txt", Zona::prohibida}, {c + "/quetzal/build/quetzal_web", Zona::prohibida}, {D.string(), Zona::prohibida}, {"/etc/hosts", Zona::prohibida},
             {"/usr/bin/x", Zona::prohibida}, {"/tmp/x", Zona::prohibida}, {"/dev/null", Zona::prohibida}, {"/proc/self/mem", Zona::prohibida}, {"/root/x", Zona::prohibida}})
        if (const auto k = huella::clasificar(Z, r); k.zona != z) comprobar(false, "«" + r + "»", std::string(huella::nombre(k.zona)) + " " + k.motivo);
        else ++bien;
    comprobar(tiene(huella::clasificar(Z, c + "/enlace/z.txt").motivo, (T / "ajeno/z.txt").string()), "si pasa por un enlace, dice la ruta de verdad");
    const auto f0 = foto(C);
    for (const auto& [r, m] : std::vector<std::pair<std::vector<std::string>, std::string>>{{{c + "/con sub"}, "subcarpetas"}, {{N.string() + "/b.txt"}, "enlace duro"}, {{n + "/no/hay.txt"}, "no existe la carpeta"}, {{n + "/a.txt", "/etc/passwd"}, "prohibida"}, {{n}, "enlace"}}) {
        huella::Huella h;
        huella::Opciones o;
        std::string e;
        o.activa = true;
        comprobar(!h.preparar(o, Z, r, D.wstring(), e) && tiene(e, m), "no se prepara: " + r.back(), e);
        o.activa = false;
        if (h.preparar(o, Z, {n + "/a.txt"}, D.wstring(), e)) comprobar(false, "apagada, no se prepara");
    }
    if (::geteuid() != 0) {
        const auto s = orden({n + "/solo_leer.txt"}, "true");
        comprobar(!s.preparada && tiene(s.error, "no puede leerlo y escribirlo"), "un archivo de sólo lectura no se abre", s.error);
    }
    comprobar(foto(C) == f0, "y nada de eso tocó el disco");

    std::printf("[b] la orden con lo declarado\n");
    auto v = orden({n + "/a.txt", n + "/nuevo.txt", n + "/borrar.txt", n + "/guion.sh", g, c + "/suelto.txt"},
                   "cd '" + n + "' && ls -A; sed -i 's/dos/DOS/' a.txt; echo nuevo > nuevo.txt; chmod +x nuevo.txt; rm borrar.txt; echo 'echo adiós' > guion.sh; echo colado > otro.txt; ln -s /etc/hosts l; cat b.txt; "
                   "cd '" + g + "'; ls -A; echo 2 >> x.txt; rm y.txt; echo z > z.txt; echo o > .o; ln -s /etc/passwd pw; mkdir d; mkfifo t; echo S > ../suelto.txt; echo colado > ../.bashrc; cat '" + E.string() + "/dentro.txt'; echo t > '" + E.string() + "/t.txt'");
    comprobar(v.r.arranco && v.cerrada && v.h.estado == "aplicada", "corre y se aplica", ver(v));
    comprobar(leer(N / "a.txt") == "uno\nDOS\n" && leer(N / "nuevo.txt") == "nuevo\n" && leer(N / "borrar.txt") == "(no existe)" && leer(N / "guion.sh") == "echo adiós\n" && leer(C / "suelto.txt") == "S\n", "cambiar (con sed -i), crear, borrar y reescribir lo declarado", ver(v));
    comprobar(modo(N / "guion.sh") == 0750 && modo(N / "nuevo.txt") == 0755, "un ejecutable lo sigue siendo, y uno nuevo puede serlo", std::to_string(modo(N / "guion.sh")) + " " + std::to_string(modo(N / "nuevo.txt")));
    comprobar(leer(G / "x.txt") == "x\n2\n" && !fs::exists(G / "y.txt") && leer(G / "z.txt") == "z\n", "dentro de la carpeta declarada: cambiar, borrar y crear", ver(v));
    comprobar(leer(E / "t.txt") == "t\n" && tiene(v.r.salida, "d\n"), "la carpeta de trabajo sigue ahí aunque cuelgue de una declarada", ver(v));
    comprobar(tiene(v.r.salida, "a.txt\nborrar.txt\nguion.sh\n") && !tiene(v.r.salida, "b.txt\n") && !tiene(v.r.salida, "VECINO") && !tiene(v.r.salida, "oculto"), "no ve los vecinos sin declarar ni lo oculto", ver(v));
    comprobar(!fs::exists(N / "otro.txt") && !fs::is_symlink(N / "l") && leer(C / ".bashrc") == "# mío\n" && leer(G / ".oculto") == "clave\n" && !fs::exists(G / ".o") && !fs::is_symlink(G / "pw") && !fs::exists(G / "d") && !fs::exists(G / "t"),
              "lo no declarado, lo oculto, los enlaces, las carpetas y las tuberías no llegan al disco", ver(v));
    comprobar(tiene(v.cambios, "NO se guardó: " + n + "/otro.txt (no estaba declarado)") && tiene(v.cambios, ".bashrc (no estaba declarado)") && tiene(v.cambios, ".o (oculto)") && tiene(v.cambios, "cambiado: " + n + "/a.txt") && tiene(v.cambios, "borrado o movido: " + g + "/y.txt"),
              "y se dice qué cambió y qué no se guardó", v.cambios);
    comprobar(!fs::exists(fs::path(v.h.almacen) / "obra") && modo(D) == 0700 && modo(fs::path(v.h.almacen)) == 0700, "las copias de trabajo se quitan; el almacén, sólo para el usuario");

    std::printf("[c] deshacer\n");
    std::string e;
    const auto f1 = foto(N);
    escribir(N / "a.txt", "lo cambié yo\n");
    comprobar(!v.h.deshacer(e) && tiene(e, "a.txt") && leer(N / "nuevo.txt") == "nuevo\n" && leer(N / "a.txt") == "lo cambié yo\n", "si alguien lo cambió después, se niega y no toca nada", e);
    escribir(N / "a.txt", "uno\nDOS\n");
    comprobar(foto(N) == f1, "(la prueba lo deja como estaba)");
    huella::Huella h2;  // como si la interfaz se hubiera reiniciado
    comprobar(h2.cargar(v.h.almacen, e) && h2.deshacer(e), "se deshace desde el manifiesto, tras reiniciar", e);
    fs::remove(E / "t.txt"), fs::remove(E / ".tmp");
    auto f2 = foto(C);
    std::erase_if(f2, [&](const auto& x) { return x.first.rfind(D.string(), 0) == 0; });
    std::string dif;
    for (const auto& [k, x] : f0) if (!f2.count(k) || f2[k] != x) dif += " " + k;
    comprobar(dif.empty() && f2.size() == f0.size(), "todo vuelve byte a byte, con sus permisos", dif + " " + std::to_string(f0.size()) + "/" + std::to_string(f2.size()));
    comprobar(!h2.deshacer(e) && tiene(e, "deshecha"), "dos veces, no", e);
    size_t creados = 0;
    for ([[maybe_unused]] const auto& x : fs::directory_iterator(fs::path(v.h.almacen) / "creados")) ++creados;
    comprobar(creados == 2, "lo creado queda en el almacén, no se borra", std::to_string(creados));

    std::printf("[d] cortes y carreras\n");
    v = orden({n + "/a.txt", n + "/nuevo.txt"}, "echo medio > '" + n + "/a.txt'; echo x > '" + n + "/nuevo.txt'; sleep 30", 400);
    comprobar(v.r.agotado && v.h.estado == "descartada" && leer(N / "a.txt") == "uno\ndos\n" && !fs::exists(N / "nuevo.txt") && tiene(v.cambios, "no se cambió nada"), "si la orden se corta, lo de fuera no cambia", ver(v));
    v = orden({n + "/a.txt", n + "/guion.sh"}, "echo orden > '" + n + "/a.txt'; echo '#' >> '" + n + "/guion.sh'", 20000, [&] { escribir(N / "a.txt", "usuario\n"); });
    comprobar(leer(N / "a.txt") == "usuario\n" && leer(N / "guion.sh") == "echo hola\n#\n" && tiene(v.cambios, "a.txt (alguien lo cambió"), "si el usuario lo cambia a la vez, gana el usuario y se dice", ver(v));
    comprobar(v.h.deshacer(e) && leer(N / "guion.sh") == "echo hola\n" && leer(N / "a.txt") == "usuario\n", "y lo demás se puede deshacer", e);
    escribir(N / "a.txt", "uno\ndos\n");
    v = orden({n + "/a.txt"}, "rm '" + n + "/a.txt'; ln -s /etc/hosts '" + n + "/a.txt'");
    comprobar(leer(N / "a.txt") == "uno\ndos\n" && !fs::is_symlink(N / "a.txt") && tiene(v.cambios, "dejó de ser un archivo corriente"), "cambiar lo declarado por un enlace no vale", ver(v));
    v = orden({n + "/a.txt"}, "cat '" + n + "/a.txt' > /dev/null; exit 3");
    comprobar(v.r.codigo == 3 && !v.h.cambio() && tiene(v.cambios, "nada cambió"), "si no cambia nada, se dice", ver(v));
    v = orden({g}, "for i in $(seq 1 100); do echo $i > '" + g + "/n'$i; done");
    size_t en_g = 0;
    for ([[maybe_unused]] const auto& x : fs::directory_iterator(G)) ++en_g;
    comprobar(en_g == 65 && tiene(v.cambios, "pasa de 64 archivos") && v.h.deshacer(e), "tope de 64 archivos", std::to_string(en_g) + " " + e);

    std::printf("[e] la interfaz muere a medias\n");
    {
        huella::Opciones o;
        o.activa = true;
        huella::Huella a, b;
        comprobar(a.preparar(o, Z, {n + "/a.txt"}, D.wstring(), e) && a.abrir(e), "(orden en marcha)", e);
        comprobar(b.cargar(a.almacen, e) && b.estado == "abierta" && b.recuperar(e) && b.estado == "descartada" && leer(N / "a.txt") == "uno\ndos\n" && !fs::exists(fs::path(a.almacen) / "obra"), "con la orden en marcha: nada había cambiado", e);
        v = orden({n + "/a.txt", n + "/guion.sh"}, "echo 1 > '" + n + "/a.txt'; echo 2 > '" + n + "/guion.sh'");
        std::string m = leer(fs::path(v.h.almacen) / "manifiesto.txt");
        m.replace(m.find("estado aplicada"), 15, "estado aplicando");
        escribir(fs::path(v.h.almacen) / "manifiesto.txt", m), escribir(N / "guion.sh", "echo hola\n");  // a guion.sh no le dio tiempo
        huella::Huella d;
        comprobar(d.cargar(v.h.almacen, e) && d.recuperar(e) && d.estado == "aplicada" && tiene(d.cambios(), "a.txt") && !tiene(d.cambios(), "guion.sh"), "mientras lo pasaba al disco: se sabe qué llegó", d.cambios());
        comprobar(d.deshacer(e) && leer(N / "a.txt") == "uno\ndos\n" && leer(N / "guion.sh") == "echo hola\n", "y se deshace", e);
    }
    std::printf("[f] declarar lo que sólo se lee\n");
    {
        const fs::path P = C / "proyecto";
        const std::string p = P.string();
        fs::create_directories(P / "src/hondo"), fs::create_directories(P / ".git"), fs::create_directories(P / "vacía");
        escribir(P / "leeme.txt", "leeme\n"), escribir(P / "src/m.c", "int m;\n"), escribir(P / "src/hondo/h.c", "int h;\n"), escribir(P / ".git/config", "CLAVE-GIT\n"), escribir(P / ".env", "CLAVE-ENV\n"), escribir(P / "src/x.sh", "echo corre\n");
        ::chmod((P / "src/x.sh").c_str(), 0755), fs::create_symlink(T / "ajeno/z.txt", P / "src/enlace");
        const auto p0 = foto(P);
        size_t antes = 0, luego = 0;
        for ([[maybe_unused]] const auto& x : fs::directory_iterator(D)) ++antes;
        v = orden({}, "cat '" + n + "/a.txt'; echo no > '" + n + "/a.txt' || echo NEGADO; touch '" + n + "/z' || echo NEGADO; ls -A '" + n + "'", 20000, nullptr, {n + "/a.txt"});
        for ([[maybe_unused]] const auto& x : fs::directory_iterator(D)) ++luego;
        comprobar(v.cerrada && v.r.salida.rfind("uno\ndos\n", 0) == 0 && tiene(v.r.salida, "NEGADO") && v.r.salida.find("NEGADO") != v.r.salida.rfind("NEGADO") && tiene(v.r.salida, "a.txt\n") && !tiene(v.r.salida, "b.txt") && leer(N / "a.txt") == "uno\ndos\n",
                  "un archivo: lo lee, no lo cambia, no crea al lado y no ve los vecinos", ver(v));
        comprobar(antes == luego && !v.h.cambio(), "sólo leer no deja nada en el almacén", std::to_string(antes) + " " + std::to_string(luego));
        v = orden({}, "cd '" + p + "' && find . | sort | tr '\\n' ' '; cat src/hondo/h.c; ./src/x.sh; rm leeme.txt || echo NEGADO; cat .env .git/config src/enlace", 20000, nullptr, {p});
        comprobar(tiene(v.r.salida, ". ./leeme.txt ./src ./src/hondo ./src/hondo/h.c ./src/m.c ./src/x.sh ./vacía int h;\ncorre\n") && tiene(v.r.salida, "NEGADO") && !tiene(v.r.salida, "CLAVE"), "una carpeta con todo lo de dentro, menos lo oculto y los enlaces", ver(v));
        comprobar(foto(P) == p0, "y lo de verdad no cambia");
        v = orden({p + "/src/m.c", p + "/src/nuevo.c"}, "cd '" + p + "' && cat leeme.txt src/hondo/h.c src/x.sh && cat src/m.c src/hondo/h.c > src/nuevo.c && sed -i 's/m/M/' src/m.c; echo 1 > src/hondo/h.c; sed -i s/corre/mal/ src/x.sh; echo 1 > src/hondo/otro; "
                  "echo 1 > leeme.txt || echo NEGADO", 20000, nullptr, {p});
        comprobar(leer(P / "src/m.c") == "int M;\n" && leer(P / "src/nuevo.c") == "int m;\nint h;\n" && tiene(v.r.salida, "leeme\nint h;\necho corre\n") && tiene(v.r.salida, "NEGADO"), "leer una carpeta y escribir en una de dentro, a la vez", ver(v));
        comprobar(leer(P / "src/x.sh") == "echo corre\n" && leer(P / "src/hondo/h.c") == "int h;\n" && !fs::exists(P / "src/hondo/otro") && tiene(v.cambios, "x.sh (se declaró sólo para leer)") && tiene(v.cambios, "hondo/otro (no estaba declarado)"),
                  "lo que era sólo para leer no se guarda aunque la orden lo cambie, y se dice", v.cambios);
        comprobar(v.h.deshacer(e) && foto(P) == p0, "y se deshace", e);
        for (const auto& [r, m] : std::vector<std::pair<std::string, std::string>>{{c + "/.bashrc", "oculto"}, {p + "/.env", "oculto"}, {c + "/quetzal/datos", "prohibida"}, {"/etc/passwd", "prohibida"}, {c, "fuera de las zonas"}, {p + "/no_hay", "no existe"}, {p + "/src/enlace", "enlace"}})
            v = orden({}, "true", 20000, nullptr, {r}), comprobar(!v.preparada && tiene(v.error, m), "no se deja leer: " + r, v.error);
        fs::create_directories(C / "muchos");
        for (int i = 0; i < 2001; ++i) escribir(C / "muchos" / std::to_string(i), "");
        v = orden({}, "true", 20000, nullptr, {c + "/muchos"});
        comprobar(!v.preparada && tiene(v.error, "más concreto"), "tope de 2000 archivos", v.error);
        fs::remove_all(C / "muchos");
        v = orden({}, "ls /usr/bin/env", 20000, nullptr, {"/usr/bin"});
        comprobar(v.preparada && v.h.lecturas.empty() && v.r.codigo == 0, "lo del sistema ya se ve: no hace falta declararlo", ver(v));
    }

    std::printf("[g] escribir un archivo entero, sin orden\n");
    {
        auto escribe = [&](const std::string& r, const std::string& t, const std::function<void()>& entre = nullptr) {
            Vuelta x;
            huella::Opciones o;
            o.activa = true;
            x.preparada = x.h.preparar(o, Z, {r}, D.wstring(), x.error);
            if (entre) entre();
            x.cerrada = x.preparada && x.h.escribir(t, x.error);
            return x;
        };
        auto x = escribe(n + "/guion.sh", "echo otro\n");
        comprobar(x.cerrada && leer(N / "guion.sh") == "echo otro\n" && modo(N / "guion.sh") == 0750 && x.h.deshacer(e) && leer(N / "guion.sh") == "echo hola\n" && modo(N / "guion.sh") == 0750, "reemplazar y deshacer, con sus permisos", x.error + e);
        x = escribe(n + "/nuevo2.txt", "n\n");
        comprobar(x.cerrada && leer(N / "nuevo2.txt") == "n\n" && x.h.deshacer(e) && !fs::exists(N / "nuevo2.txt"), "crear y deshacer", x.error + e);
        x = escribe(n + "/a.txt", "x\n", [&] { escribir(N / "a.txt", "usuario\n"); });
        comprobar(!x.cerrada && tiene(x.error, "cambió") && leer(N / "a.txt") == "usuario\n", "si cambió desde la tarjeta, no se pisa", x.error);
        x = escribe(g, "x");
        comprobar(!x.cerrada, "una carpeta no se escribe");
        comprobar(!escribe(c + "/.bashrc", "x").preparada && leer(C / ".bashrc") == "# mío\n", "ni lo oculto");
    }
    std::printf("huella en Linux: %d de %d\n", bien, bien + mal);
    return mal != 0;
}
