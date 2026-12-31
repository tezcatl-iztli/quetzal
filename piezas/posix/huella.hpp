// Nex Gen (Claude) — piezas/posix/huella.hpp  (docs/117 §6; antes, docs/116, todo fallaba cerrado)
// Escribir fuera de la carpeta de trabajo en Linux. La misma cara que piezas/huella.hpp y el mismo invariante:
//
//     Escrituras(orden) ⊆ Huella ⊆ Zonas permitidas,      y      ∀ objeto ∈ Huella: su preimagen se guardó ANTES.
//
// Cambia cómo se impone. En Windows la orden toca el archivo de verdad, abierto mientras dura. Aquí la orden NUNCA lo toca:
//   1. abrir() deja COPIAS de lo declarado en el almacén, una carpeta por cada carpeta de fuera;
//   2. la caja (confinamiento.hpp) las pone en la misma ruta que las de verdad: la orden trabaja con las rutas de siempre y sólo ve ahí
//      lo declarado (así van también «sed -i» y lo que escribe un temporal y lo renombra, que necesitan crear al lado);
//   3. cerrar(), con la caja ya muerta, pasa al disco lo declarado que cambió, archivo a archivo y de forma atómica. Lo que
//      la orden dejó sin declarar no se guarda, y se dice.
// Si la orden se corta (plazo, topes) o la interfaz muere con ella en marcha, lo de verdad sigue como estaba.
//
// Qué se puede declarar: un archivo (existente o nuevo) o una carpeta sin subcarpetas (crear, cambiar y borrar archivos dentro).
// Para sólo leer (parámetro «lee»): un archivo o una carpeta con todo lo de dentro, también en copias; montadas de sólo lectura si en
// esa carpeta no hay nada que escribir. Lo que la orden les cambie no se guarda.
// escribir_archivo fuera de la carpeta de trabajo pasa por aquí también (escribir()): mismas zonas y se deshace igual.
// Nunca: nada fuera de la carpeta personal, nada oculto (.ssh, .bashrc, .config, .git…), enlaces, dispositivos, ni el propio Quetzal.
// Lo que NO hace: conservar atributos extendidos ni listas de acceso al reemplazar; cambiar los permisos de un archivo que ya existía.
#pragma once
#include "../registro.hpp"
#include "../transaccion.hpp"
#include "confinamiento.hpp"

#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace huella {

namespace fs = std::filesystem;
namespace tr = ng::piezas::trans;
using confin::a_ancho;
using confin::a_utf8;
using confin::caja::cuelga;
using confin::caja::real;

enum class Zona { trabajo, usuario, prohibida };
inline const char* nombre(Zona z) { return z == Zona::trabajo ? "carpeta de trabajo" : z == Zona::usuario ? "del usuario" : "PROHIBIDA"; }
struct Zonas {
    std::wstring espacio;
    std::vector<std::wstring> permitidas, prohibidas;
};
// instalacion: la carpeta del programa; datos: quetzal_datos. Permitida: la carpeta personal (HOME o, si falta, la de la cuenta).
inline Zonas zonas_por_defecto(const std::wstring& espacio, const std::wstring& instalacion, const std::wstring& datos, const std::vector<std::wstring>& extra = {}) {
    Zonas Z;
    auto fin = [](const std::string& r) { const std::string f = real(r); return f.empty() ? r : f; };
    Z.espacio = a_ancho(fin(a_utf8(espacio)));
    std::string casa;
    if (const char* h = std::getenv("HOME"); h && *h) casa = h;
    else {  // a mano y no con getpwuid: en un programa estático carga bibliotecas del sistema, que pueden ser de otra versión
        std::ifstream f("/etc/passwd");
        const std::string yo = std::to_string(::geteuid());
        for (std::string l; casa.empty() && std::getline(f, l);) {  // nombre:x:uid:gid:datos:carpeta:shell
            std::vector<std::string> c(1);
            for (const char x : l) if (x == ':') c.emplace_back(); else c.back() += x;
            if (c.size() >= 6 && c[2] == yo) casa = c[5];
        }
    }
    casa = real(casa);
    if (casa.size() > 1) Z.permitidas.push_back(a_ancho(casa));
    for (const auto& e : extra) Z.permitidas.push_back(a_ancho(fin(a_utf8(e))));
    for (const char* s : {"/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/boot", "/dev", "/proc", "/sys", "/run", "/tmp", "/snap", "/opt"}) Z.prohibidas.push_back(a_ancho(s));
    for (const auto& s : {instalacion, datos}) Z.prohibidas.push_back(a_ancho(fin(a_utf8(s))));
    return Z;
}
struct Clase {
    Zona zona = Zona::prohibida;
    std::wstring final;
    bool existe = false, carpeta = false;
    std::string motivo;
};
inline bool nombre_limpio(const std::string& n) {  // un nombre que se puede enseñar, apuntar en el manifiesto y comparar
    for (const char c : n)
        if (static_cast<unsigned char>(c) < 32 || c == 127) return false;
    return !n.empty() && tr::es_utf8(n);
}
// Decide la zona de una ruta absoluta. Ante cualquier duda: prohibida.
inline Clase clasificar(const Zonas& Z, const std::string& ruta) {
    Clase C;
    auto no = [&](const std::string& m) { C.zona = Zona::prohibida, C.motivo = m; return C; };
    std::string r = ruta;
    while (r.size() > 1 && r.back() == '/') r.pop_back();
    if (r.size() < 2 || r[0] != '/' || r.size() > 3000) return no("no es una ruta completa (/…)");
    if (!nombre_limpio(r) || r.find_first_of("*?\\") != std::string::npos) return no("lleva comodines o caracteres no válidos");
    for (size_t i = 1; i <= r.size();) {
        const size_t j = std::min(r.find('/', i), r.size());
        if (const std::string c = r.substr(i, j - i); c.empty() || c == "." || c == "..") return no("lleva componentes vacíos, «.» o «..»");
        i = j + 1;
    }
    struct stat st{};
    std::string base = r;  // el antepasado más hondo que existe
    while (base.size() > 1 && ::lstat(base.c_str(), &st)) base.resize(std::max<size_t>(base.rfind('/'), 1));
    const std::string f0 = real(base);
    if (f0.empty()) return no("no se pudo resolver la ruta (un enlace roto o sin permiso)");
    const std::string f = base.size() == r.size() ? f0 : (f0 == "/" ? "" : f0) + (base == "/" ? r : r.substr(base.size()));
    C.final = a_ancho(f), C.existe = base.size() == r.size();
    if (f != r) return no("pasa por un enlace; su ruta de verdad es «" + f + "»");
    if (C.existe) {
        if (!S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode)) return no("no es un archivo corriente ni una carpeta");
        C.carpeta = S_ISDIR(st.st_mode);
    }
    if (!Z.espacio.empty() && cuelga(f, a_utf8(Z.espacio))) { C.zona = Zona::trabajo; return C; }
    for (const auto& p : Z.prohibidas)
        if (cuelga(f, a_utf8(p))) return no("zona prohibida (sistema, programas, temporales o el propio Quetzal)");
    for (const auto& w : Z.permitidas) {
        const std::string p = a_utf8(w);
        if (!cuelga(f, p) || f == p) continue;
        if (f.find("/.", p.size()) != std::string::npos) return no("es algo oculto (configuración, claves, arranque de programas…)");
        C.zona = Zona::usuario;
        return C;
    }
    return no("fuera de las zonas permitidas (la carpeta personal del usuario)");
}

// docs/129: lo que se ejecuta solo o por su nombre (lo oculto, como .bashrc o .git, ya está prohibido). Como en Windows: tarjeta cada vez.
inline std::string corre_solo(const std::wstring& ruta) {
    const std::string f = a_utf8(ruta) + "/";
    const size_t i = f.rfind("/home/", 0) == 0 ? f.find('/', 6) : f.rfind("/root/", 0) == 0 ? 5 : std::string::npos;
    if (i != std::string::npos && f.compare(i, 5, "/bin/") == 0) return "es una orden: se ejecuta por su nombre";
    return {};
}

struct Archivo {
    std::wstring ruta;
    bool declarado = false, marcador = false;  // marcador: no existía
    std::string pre = "-", post = "-";         // SHA-256; «-»: no existe
    std::wstring copia;                        // la preimagen, en el almacén
    std::wstring sddl, dacl;                   // en Linux, sddl guarda los permisos que tenía (en octal) y dacl no se usa
};
struct Carpeta {
    std::wstring ruta, sddl, dacl;
    std::vector<std::wstring> nuevos;
};
struct Lectura {
    std::string ruta;
    bool carpeta = false;
    size_t n = 1;  // archivos que se verán
};
struct Opciones {
    bool activa = false;
    size_t max_objetos = 64, max_leidos = 2000;
    unsigned long long max_bytes = 256ull << 20;
};

class Huella {
public:
    std::string id, estado = "vacía";  // vacía, preparada, abierta, aplicando, aplicada, deshecha, descartada
    std::vector<Archivo> archivos;
    std::vector<Carpeta> carpetas;
    std::vector<Lectura> lecturas;
    std::wstring almacen;
    bool con_contenedor = false;

    // Valida las rutas y guarda las preimágenes; no toca nada más.
    bool preparar(const Opciones& O, const Zonas& Z, const std::vector<std::string>& rutas, const std::wstring& almacen_base, std::string& error, const std::vector<std::string>& lee = {}) {
        if (!O.activa) return error = "la huella está apagada", false;
        if (rutas.empty() && lee.empty()) return error = "no se declaró ninguna ruta", false;
        op = O, espacio = a_utf8(Z.espacio);
        auto ya = [&](const std::wstring& f) {
            for (auto& a : archivos) if (a.ruta == f) return a.declarado = true;
            for (const auto& c : carpetas) if (c.ruta == f) return true;
            return false;
        };
        for (const auto& r : rutas) {
            const Clase C = clasificar(Z, r);
            const std::string f = a_utf8(C.final);
            if (C.zona == Zona::prohibida) return error = "«" + r + "»: " + C.motivo + ".", false;
            if (C.zona == Zona::trabajo || ya(C.final)) continue;
            const std::string padre = C.carpeta ? f : f.substr(0, f.rfind('/'));
            struct stat st{};
            if (::stat(padre.c_str(), &st) || !S_ISDIR(st.st_mode)) return error = "«" + r + "»: no existe la carpeta donde iría.", false;
            if (::access(padre.c_str(), R_OK | W_OK | X_OK)) return error = "«" + r + "»: el usuario no puede escribir en esa carpeta.", false;
            if (C.carpeta) {
                std::error_code ec;
                for (auto it = fs::directory_iterator(f, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
                    const std::string n = it->path().filename().string();
                    if (n[0] == '.' || !nombre_limpio(n)) continue;  // lo oculto no se enseña a la orden ni se toca
                    if (::lstat((f + "/" + n).c_str(), &st)) return error = "no se puede leer «" + f + "/" + n + "»", false;
                    if (S_ISDIR(st.st_mode)) return error = "«" + r + "» tiene subcarpetas: sólo se pueden abrir carpetas que tengan únicamente archivos.", false;
                    if (!S_ISREG(st.st_mode)) return error = "«" + r + "» contiene un enlace o algo que no es un archivo corriente.", false;
                    if (ya(a_ancho(f + "/" + n))) continue;
                    Archivo A;
                    A.ruta = a_ancho(f + "/" + n);
                    archivos.push_back(A);
                }
                if (ec) return error = "no se puede leer la carpeta «" + r + "»", false;
                Carpeta K;
                K.ruta = C.final;
                carpetas.push_back(K);
            } else {
                Archivo A;
                A.ruta = C.final, A.declarado = true, A.marcador = !C.existe;
                if (C.existe) {
                    if (::lstat(f.c_str(), &st) || ::access(f.c_str(), R_OK | W_OK)) return error = "«" + r + "»: el usuario no puede leerlo y escribirlo.", false;
                    if (st.st_nlink > 1) return error = "«" + r + "» tiene otros nombres (enlace duro).", false;
                }
                archivos.push_back(A);
            }
        }
        if (archivos.size() > O.max_objetos) return error = "la huella pasa de " + std::to_string(O.max_objetos) + " archivos", false;
        for (const auto& r : lee)
            if (!anotar_lectura(Z, r, error)) return false;
        if (carpetas_vistas().size() > 16) return error = "la huella pasa de 16 carpetas distintas", false;
        id = std::to_string(static_cast<long long>(std::time(nullptr))) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() / 1000 % 100000000);
        almacen = almacen_base + L"/" + a_ancho(id);
        std::error_code ec;
        fs::create_directories(a_utf8(almacen_base), ec);
        ::chmod(a_utf8(almacen_base).c_str(), 0700);  // copias de archivos del usuario: sólo para él
        if (::mkdir(a_utf8(almacen).c_str(), 0700) || ::mkdir((a_utf8(almacen) + "/pre").c_str(), 0700)) return error = "no se pudo crear el almacén", false;
        unsigned long long bytes = 0;
        for (size_t i = 0; i < archivos.size(); ++i) {
            Archivo& A = archivos[i];
            std::string d;
            unsigned modo = 0;
            A.pre = mirar(A.ruta, &d, &modo);
            if (A.pre == "-") continue;
            if (A.pre == "?") return error = "no se puede leer «" + a_utf8(A.ruta) + "»", false;
            if ((bytes += d.size()) > O.max_bytes) return error = "la huella pasa de " + std::to_string(O.max_bytes >> 20) + " MB", false;
            char m[8];
            std::snprintf(m, sizeof m, "%04o", modo);
            A.sddl = a_ancho(m), A.copia = almacen + L"/pre/" + std::to_wstring(i) + L".bin";
            if (!tr::guardar(A.copia, d.data(), d.size()) || mirar(A.copia) != A.pre) return error = "no se pudo guardar la preimagen de " + a_utf8(A.ruta), false;
        }
        estado = "preparada";
        return guardar(error);
    }
    // docs/129: de lo que se puede escribir, lo que se ejecuta solo («  ruta: cuándo» por línea); vacío si nada
    std::string avisos_solos() const {
        std::string s;
        const auto ver = [&](const std::wstring& r) { if (const std::string c = corre_solo(r); !c.empty()) s += "  " + a_utf8(r) + ": " + c + "\n"; };
        for (const auto& A : archivos) if (A.declarado) ver(A.ruta);
        for (const auto& K : carpetas) ver(K.ruta);
        return s;
    }
    std::string resumen() const {  // para la tarjeta
        std::string s;
        for (const auto& A : archivos)
            if (A.declarado) s += (A.marcador ? "  CREAR      " : "  CAMBIAR    ") + a_utf8(A.ruta) + "\n";
        for (const auto& K : carpetas) {
            size_t n = 0;
            for (const auto& A : archivos) n += A.pre != "-" && fs::path(A.ruta).parent_path() == fs::path(K.ruta);
            s += "  CREAR, CAMBIAR O BORRAR DENTRO DE " + a_utf8(K.ruta) + "  (sus " + std::to_string(n) + " archivos se guardan)\n";
        }
        return s + "  El resto del equipo no lo ve. Se puede deshacer.";
    }
    std::string resumen_lee() const {
        std::string s;
        for (const auto& L : lecturas)
            s += (s.empty() ? "" : "\n") + (L.carpeta ? "  LEER LO DE DENTRO DE " + L.ruta + "  (" + std::to_string(L.n) + " archivos, sin lo oculto ni los enlaces)" : "  LEER       " + L.ruta);
        return s;
    }
    // Prepara las copias con las que trabaja la orden. No toca nada de verdad.
    bool abrir(std::string& error, PSID = nullptr) {
        if (estado != "preparada") return error = "la huella no está preparada", false;
        const std::string obra = a_utf8(almacen) + "/obra";
        if (::mkdir(obra.c_str(), 0700)) return error = "no se pudo crear la carpeta de copias", false;
        V.clear(), puentes.clear(), leidas_rw.clear();
        for (const auto& c : carpetas_vistas()) {
            bool escribe = std::any_of(carpetas.begin(), carpetas.end(), [&](const Carpeta& K) { return a_utf8(K.ruta) == c; });
            for (const auto& A : archivos) escribe = escribe || fs::path(A.ruta).parent_path().string() == c;
            V.push_back({c, obra + "/" + std::to_string(V.size()), !escribe});
            if (::mkdir(V.back().copias.c_str(), 0755)) return error = "no se pudo crear la carpeta de copias", false;
        }
        for (const auto& A : archivos) {
            if (A.pre == "-") continue;
            std::string d;
            const std::string o = en_obra(A.ruta);
            if (o.empty() || mirar(A.copia, &d) != A.pre || !tr::guardar(a_ancho(o), d.data(), d.size()) || ::chmod(o.c_str(), modo_de(A) | 0600)) return error = "no se pudo copiar " + a_utf8(A.ruta), false;
        }
        for (const auto& d : leidas_dir) if (!hacer_puente(d)) return error = "no se pudo preparar " + d, false;
        for (const auto& r : leidos) {
            if (std::any_of(archivos.begin(), archivos.end(), [&](const Archivo& A) { return a_utf8(A.ruta) == r; })) continue;  // ya está, para escribir
            std::string d;
            unsigned modo = 0;
            const confin::Vista& v = vista_de(r);
            const std::string h = mirar(a_ancho(r), &d, &modo), o = v.copias + r.substr(v.ruta.size());
            if (h == "-") continue;  // lo quitaron desde que se preparó
            std::ofstream f(o, std::ios::binary);
            if (h == "?" || !f.write(d.data(), static_cast<std::streamsize>(d.size())).flush() || ::chmod(o.c_str(), (modo & 0555) | 0400)) return error = "no se pudo copiar " + r, false;
            if (!v.solo_lectura) leidas_rw[o] = {r, h};
        }
        // si una carpeta (o la de trabajo) cuelga de otra, dentro de la de arriba tiene que haber dónde ponerla
        std::vector<std::string> todas{espacio};
        for (const auto& v : V) todas.push_back(v.ruta);
        for (const auto& v : V)
            for (const auto& x : todas)
                if (!x.empty() && x != v.ruta && cuelga(x, v.ruta) && !puente(v, x)) return error = "no se pudo preparar " + x, false;
        estado = "abierta";
        return guardar(error);
    }
    // Lo que la caja tiene que enseñar: ruta de verdad → carpeta con las copias (las de arriba antes)
    const std::vector<confin::Vista>& vistas() const { return V; }
    // Con la orden ya acabada (y su caja muerta): pasa al disco lo declarado que cambió. cortada: no se pasa nada.
    bool cerrar(std::string& error, bool cortada = false) {
        if (estado != "abierta") return error = "la huella no está abierta", false;
        avisos.clear();
        if (archivos.empty() && carpetas.empty()) {  // sólo se leyó: no hay nada que guardar ni que deshacer
            std::error_code ec;
            fs::remove_all(a_utf8(almacen), ec), estado = "aplicada";
            return true;
        }
        if (cortada) return descartar("la orden no llegó a acabar: fuera de la carpeta de trabajo no se cambió nada"), guardar(error);
        unsigned long long bytes = 0;
        std::set<std::string> vistos;
        for (auto& A : archivos) {
            const std::string o = en_obra(A.ruta);
            vistos.insert(o);
            std::string d;
            unsigned modo = 0;
            A.post = mirar(a_ancho(o), &d, &modo);
            if (A.post == "?") avisos.push_back(a_utf8(A.ruta) + " (dejó de ser un archivo corriente)"), A.post = A.pre;
            else if (A.post != "-" && A.pre != "-" && (modo & 0777) != (modo_de(A) | 0600)) avisos.push_back("los permisos de " + a_utf8(A.ruta) + " (siguen como estaban)");
            if (A.post != A.pre) bytes += d.size();
        }
        for (const auto& [o, x] : leidas_rw)
            if (mirar(a_ancho(o)) != x.second) avisos.push_back(x.first + " (se declaró sólo para leer)");
        for (const auto& [ruta, o, solo] : V) {
            if (solo) continue;
            const bool declarada = std::any_of(carpetas.begin(), carpetas.end(), [&, r = a_ancho(ruta)](const Carpeta& K) { return K.ruta == r; });
            std::error_code ec;
            for (auto it = fs::recursive_directory_iterator(o, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
                const std::string p = it->path().string(), n = it->path().filename().string();
                if (puentes.count(p) && it->symlink_status(ec).type() == fs::file_type::directory) continue;
                it.disable_recursion_pending();
                if (vistos.count(p) || leidas_rw.count(p)) continue;
                const std::string limpio = nombre_limpio(p) ? ruta + p.substr(o.size()) : ruta + "/(nombre no válido)";
                if (!declarada || it.depth()) { avisos.push_back(limpio + " (no estaba declarado)"); continue; }
                std::string d;
                const std::string h = n[0] == '.' || !nombre_limpio(n) ? "?" : mirar(a_ancho(p), &d);
                if (h == "?" || h == "-") { avisos.push_back(limpio + (n[0] == '.' ? " (oculto)" : " (sólo se guardan archivos corrientes)")); continue; }
                if (archivos.size() >= op.max_objetos) { avisos.push_back(limpio + " (pasa de " + std::to_string(op.max_objetos) + " archivos)"); continue; }
                Archivo A;
                A.ruta = a_ancho(ruta + "/" + n), A.post = h, bytes += d.size();
                archivos.push_back(A);
                for (auto& K : carpetas) if (a_utf8(K.ruta) == ruta) K.nuevos.push_back(A.ruta);
            }
        }
        if (bytes > op.max_bytes) {
            descartar("la orden escribió más de " + std::to_string(op.max_bytes >> 20) + " MB: no se guardó nada");
            return guardar(error);
        }
        estado = "aplicando";  // apuntado antes de tocar nada: si la interfaz muere aquí, recuperar() sabe qué mirar
        if (!guardar(error)) return estado = "abierta", descartar("no se pudo apuntar lo que se iba a cambiar: no se cambió nada"), false;
        std::vector<Archivo> hechos;
        for (auto& A : archivos) {
            std::string e;
            if (A.pre == A.post || aplicar(A, e)) hechos.push_back(A);
            else avisos.push_back(a_utf8(A.ruta) + " (" + e + ")");
        }
        archivos = std::move(hechos), estado = "aplicada";
        const bool ok = guardar(error);
        quitar_obra();
        return ok;
    }
    bool cambio() const { return estado == "aplicada" && std::any_of(archivos.begin(), archivos.end(), [](const Archivo& A) { return A.pre != A.post; }); }
    // Escribe un archivo entero, ya preparado (escribir_archivo fuera de la carpeta de trabajo): sin orden ni caja, con las mismas garantías.
    bool escribir(const std::string& contenido, std::string& error) {
        if (estado != "preparada" || archivos.size() != 1 || !carpetas.empty()) return error = "no está preparada para escribir un archivo", false;
        Archivo& A = archivos[0];
        const std::string r = a_utf8(A.ruta);
        if (!padre_igual(r)) return error = "su carpeta ya no es la misma", false;
        if (mirar(A.ruta) != A.pre) return error = "el archivo cambió desde que se preparó: vuelve a intentarlo", false;
        ng::piezas::Sha256 s;
        s.poner(contenido.data(), contenido.size());
        A.post = ng::piezas::hex(s.final()), estado = "aplicando";
        if (!guardar(error)) return false;
        const bool ok = A.post == A.pre || tr::guardar(A.ruta, contenido.data(), contenido.size(), &error);
        if (!ok) A.post = A.pre;
        estado = "aplicada";
        std::string e;
        if (!guardar(e) && ok) return error = "se escribió, pero " + e, false;
        return ok;
    }
    bool hay_avisos() const { return !avisos.empty(); }
    std::string cambios() const {
        std::string s;
        for (const auto& A : archivos) {
            if (A.pre == A.post) continue;
            s += (A.post == "-" ? "  borrado o movido: " : A.pre == "-" ? "  creado: " : "  cambiado: ") + a_utf8(A.ruta) + "\n";
        }
        if (s.empty()) s = "  (nada cambió fuera de la carpeta de trabajo)\n";
        for (size_t i = 0; i < avisos.size() && i < 10; ++i) s += "  NO se guardó: " + avisos[i] + "\n";
        if (avisos.size() > 10) s += "  … y " + std::to_string(avisos.size() - 10) + " cosas más que no se guardaron\n";
        return s;
    }
    // Vuelve a las preimágenes si todo está como lo dejó la orden (o ya devuelto); si no, se niega y dice qué cambió después.
    bool deshacer(std::string& error) {
        if (estado != "aplicada") return error = "sólo se deshace una huella aplicada (está " + estado + ")", false;
        std::string distintos;
        for (const auto& A : archivos)
            if (const std::string h = mirar(A.ruta); h != A.post && h != A.pre) distintos += " " + a_utf8(A.ruta);
        if (!distintos.empty()) return error = "no se deshace: cambió después de la orden:" + distintos, false;
        const std::string cr = a_utf8(almacen) + "/creados";
        ::mkdir(cr.c_str(), 0700);
        size_t k = 0;
        for (const auto& A : archivos) {
            const std::string r = a_utf8(A.ruta);
            if (mirar(A.ruta) == A.pre) continue;
            if (!padre_igual(r)) return error = "la carpeta de " + r + " ya no es la misma", false;
            std::string d;
            if (A.pre == "-") {  // no existía: al almacén (nunca se borra sin tenerlo guardado)
                std::string a;
                do a = cr + "/" + std::to_string(k++) + "_" + fs::path(r).filename().string();
                while (::access(a.c_str(), F_OK) == 0);
                if (::rename(r.c_str(), a.c_str()) == 0) continue;
                if (errno != EXDEV || mirar(A.ruta, &d) != A.post || !tr::guardar(a_ancho(a), d.data(), d.size()) || mirar(a_ancho(a)) != A.post || ::unlink(r.c_str())) return error = "no se pudo apartar " + r, false;
                continue;
            }
            if (mirar(A.copia, &d) != A.pre || !tr::guardar(A.ruta, d.data(), d.size()) || mirar(A.ruta) != A.pre) return error = "no se pudo devolver " + r, false;
            ::chmod(r.c_str(), modo_de(A));
        }
        estado = "deshecha";
        return guardar(error);
    }
    bool cargar(const std::wstring& dir, std::string& error) {
        std::string t;
        if (tr::leer(dir + L"/manifiesto.txt", t, 8u << 20) != tr::Lectura::ok || t.rfind("NGHUELLA 1\n", 0) != 0) return error = "manifiesto ausente o de otro formato", false;
        almacen = dir, archivos.clear(), carpetas.clear();
        std::istringstream f(t);
        for (std::string l; std::getline(f, l);) {
            std::vector<std::string> c;
            for (size_t i = 0;;) {
                const size_t e = l.find('\t', i);
                c.push_back(l.substr(i, e == std::string::npos ? e : e - i));
                if (e == std::string::npos) break;
                i = e + 1;
            }
            if (l.rfind("id ", 0) == 0) id = l.substr(3);
            else if (l.rfind("estado ", 0) == 0) estado = l.substr(7);
            else if (c[0] == "carpeta" && c.size() >= 2) {
                Carpeta K;
                K.ruta = a_ancho(c[1]);
                carpetas.push_back(K);
            } else if (c[0] == "archivo" && c.size() >= 7) {
                Archivo A;
                A.ruta = a_ancho(c[1]), A.declarado = c[2] != "hijo", A.marcador = c[2] == "nuevo", A.pre = c[3], A.post = c[4], A.copia = a_ancho(c[5]), A.sddl = a_ancho(c[6]);
                archivos.push_back(A);
            }
        }
        return !id.empty() || (error = "manifiesto sin id", false);
    }
    // Si la interfaz murió con la orden en marcha, nada de verdad había cambiado. Si murió mientras lo pasaba al disco, cada archivo
    // está entero, como antes o como después: se apunta cuál, y se puede deshacer.
    bool recuperar(std::string& error) {
        if (estado == "abierta") descartar("la interfaz se cerró con la orden en marcha: no se cambió nada");
        else if (estado == "aplicando") {
            for (auto& A : archivos) if (mirar(A.ruta) == A.pre) A.post = A.pre;
            estado = "aplicada", quitar_obra();
        } else return true;
        return guardar(error);
    }

private:
    Opciones op;
    std::string espacio;
    std::vector<confin::Vista> V;
    std::set<std::string> puentes;               // carpetas de las copias que pone abrir(): para colgar otra, o de lo que sólo se lee
    std::set<std::string> leidos, leidas_dir;    // lo que se podrá leer, archivo a archivo, y sus carpetas
    std::map<std::string, std::pair<std::string, std::string>> leidas_rw;  // copia de sólo leer en una carpeta donde se escribe → ruta, SHA-256
    unsigned long long bytes_leidos = 0;
    std::vector<std::string> avisos;

    // Apunta lo que se podrá leer; no copia nada todavía (eso, tras la aprobación).
    bool anotar_lectura(const Zonas& Z, const std::string& r, std::string& error) {
        for (const char* v : {"/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32"})
            if (cuelga(r, v)) return true;  // la caja ya lo enseña
        const Clase C = clasificar(Z, r);
        const std::string f = a_utf8(C.final);
        if (C.zona == Zona::prohibida) return error = "«" + r + "»: " + C.motivo + ".", false;
        if (C.zona == Zona::trabajo) return true;
        if (!C.existe) return error = "«" + r + "»: no existe.", false;
        for (const auto& L : lecturas) if (L.ruta == f) return true;
        for (const auto& A : archivos) if (A.ruta == C.final) return true;  // ya se declaró para escribir: también se lee
        for (const auto& K : carpetas) if (K.ruta == C.final) return true;
        if (::access(f.c_str(), C.carpeta ? R_OK | X_OK : R_OK)) return error = "«" + r + "»: el usuario no puede leerlo.", false;
        Lectura L{f, C.carpeta, 0};
        std::vector<std::string> cola{f};
        while (!cola.empty()) {
            const std::string x = cola.back();
            cola.pop_back();
            struct stat st{};
            if (::lstat(x.c_str(), &st) || ::access(x.c_str(), R_OK)) continue;
            if (S_ISREG(st.st_mode)) {
                ++L.n;
                if (leidos.insert(x).second) bytes_leidos += static_cast<unsigned long long>(st.st_size);
            } else if (S_ISDIR(st.st_mode)) {
                leidas_dir.insert(x);
                std::error_code ec;
                for (auto it = fs::directory_iterator(x, ec); !ec && it != fs::directory_iterator(); it.increment(ec))
                    if (const std::string n = it->path().filename().string(); n[0] != '.' && nombre_limpio(n)) cola.push_back(x + "/" + n);
            }
            if (leidos.size() + leidas_dir.size() > op.max_leidos || bytes_leidos > op.max_bytes)
                return error = "«" + r + "»: lo que se pide leer pasa de " + std::to_string(op.max_leidos) + " archivos o de " + std::to_string(op.max_bytes >> 20) + " MB; declara algo más concreto.", false;
        }
        lecturas.push_back(L);
        return true;
    }
    const confin::Vista& vista_de(const std::string& r) const {  // la más honda que contiene r (tapa a las de arriba)
        const confin::Vista* m = &V.front();
        for (const auto& v : V)
            if (cuelga(r, v.ruta)) m = &v;  // van en orden: la más honda, la última
        return *m;
    }
    bool puente(const confin::Vista& v, const std::string& ruta) {
        for (size_t i = v.ruta.size() + 1; i <= ruta.size(); ++i)
            if (i == ruta.size() || ruta[i] == '/') {
                const std::string d = v.copias + ruta.substr(v.ruta.size(), i - v.ruta.size());
                if (::mkdir(d.c_str(), 0755) && errno != EEXIST) return false;
                puentes.insert(d);
            }
        return true;
    }
    bool hacer_puente(const std::string& ruta) { return puente(vista_de(ruta), ruta); }

    // SHA-256 de un archivo corriente; «-»: no existe; «?»: es otra cosa o no se puede leer. Sin seguir un enlace final.
    static std::string mirar(const std::wstring& r, std::string* datos = nullptr, unsigned* modo = nullptr) {
        std::string d;
        struct stat st{};
        const std::string u = a_utf8(r);
        if (::lstat(u.c_str(), &st)) return errno == ENOENT ? "-" : "?";
        if (!S_ISREG(st.st_mode)) return "?";
        if (modo) *modo = st.st_mode & 0777;
        if (tr::leer(r, d, 256ull << 20) != tr::Lectura::ok) return "?";
        ng::piezas::Sha256 s;
        s.poner(d.data(), d.size());
        if (datos) *datos = std::move(d);
        return ng::piezas::hex(s.final());
    }
    static unsigned modo_de(const Archivo& A) { return A.sddl.empty() ? 0644u : static_cast<unsigned>(std::strtoul(a_utf8(A.sddl).c_str(), nullptr, 8)) & 0777u; }
    static bool padre_igual(const std::string& r) { const std::string p = r.substr(0, r.rfind('/')); return real(p) == p; }
    std::vector<std::string> carpetas_vistas() const {  // la de cada archivo declarado y las declaradas; las de arriba antes
        std::set<std::string> s;
        for (const auto& A : archivos) s.insert(fs::path(A.ruta).parent_path().string());
        for (const auto& K : carpetas) s.insert(a_utf8(K.ruta));
        for (const auto& L : lecturas) s.insert(L.carpeta ? L.ruta : fs::path(L.ruta).parent_path().string());
        return {s.begin(), s.end()};  // en orden alfabético, un prefijo va siempre antes
    }
    std::string en_obra(const std::wstring& ruta) const {
        const std::string r = a_utf8(ruta), p = r.substr(0, r.rfind('/'));
        for (const auto& v : V)
            if (v.ruta == p) return v.copias + r.substr(p.size());
        return {};
    }
    bool aplicar(const Archivo& A, std::string& e) {
        const std::string r = a_utf8(A.ruta);
        if (!padre_igual(r)) return e = "su carpeta ya no es la misma", false;
        if (mirar(A.ruta) != A.pre) return e = "alguien lo cambió mientras corría la orden", false;
        if (A.post == "-") return ::unlink(r.c_str()) == 0 || (e = std::strerror(errno), false);  // la preimagen está en el almacén
        std::string d;
        unsigned modo = 0;
        if (mirar(a_ancho(en_obra(A.ruta)), &d, &modo) != A.post) return e = "no se pudo releer la copia", false;
        if (!tr::guardar(A.ruta, d.data(), d.size(), &e)) return false;
        if (A.pre == "-" && (modo & 0100)) ::chmod(r.c_str(), 0755);  // un guion nuevo que la orden hizo ejecutable
        return true;
    }
    void descartar(const std::string& motivo) {
        for (auto& A : archivos) A.post = A.pre;
        avisos.assign(1, motivo), estado = "descartada", quitar_obra();
    }
    void quitar_obra() {  // las copias de trabajo (las creó abrir()); no sigue enlaces
        std::error_code ec;
        if (!almacen.empty()) fs::remove_all(a_utf8(almacen) + "/obra", ec);
    }
    bool guardar(std::string& error) const {
        std::string f = "NGHUELLA 1\nid " + id + "\nestado " + estado + "\ncontenedor 0\n";
        for (const auto& K : carpetas) f += "carpeta\t" + a_utf8(K.ruta) + "\t\t\n";
        for (const auto& A : archivos)
            f += "archivo\t" + a_utf8(A.ruta) + "\t" + (A.declarado ? (A.marcador ? "nuevo" : "declarado") : "hijo") + "\t" + A.pre + "\t" + A.post + "\t" + a_utf8(A.copia) + "\t" + a_utf8(A.sddl) + "\t\n";
        std::string e;
        return tr::guardar(almacen + L"/manifiesto.txt", f.data(), f.size(), &e) || (error = "no se pudo guardar el manifiesto: " + e, false);
    }
};

}  // namespace huella
