// piezas/lectura.hpp — capacidad de LECTURA declarada para los comandos de la caja (docs/83 §4)
//
// Dentro del AppContainer (docs/80) un comando no lee nada del usuario. Con `lee` declara qué archivos o carpetas
// necesita leer; esos (y sólo esos, recorriendo las carpetas sin seguir enlaces) reciben, mientras dura la orden, UNA
// entrada de lectura para el SID del contenedor. Al acabar se escribe la lista de acceso original tal cual.
//   · Es la idea de capacidad de Dennis y Van Horn (1966): el permiso viaja con la orden y caduca con ella; nada más se
//     abre (mínimo privilegio, Saltzer y Schroeder 1975).
//   · Las zonas son las de la huella (piezas/huella.hpp): perfil del usuario sí; credenciales, navegadores, .ssh, el
//     propio Quetzal, el sistema y otros usuarios NO (el sistema ya lo lee cualquier aplicación).
//   · Antes de tocar nada se escribe un manifiesto con cada lista original: si la interfaz muere a mitad, `recuperar`
//     al arrancar las devuelve. Al cerrar, si alguien cambió la lista entretanto, sólo se quita la entrada propia.
//
// Interruptor: `Opciones::activa` nace apagada. Cabecera sola, C++20, sólo Windows.
#pragma once
#ifndef _WIN32
#include "posix/lectura.hpp"  // docs/116: fuera de Windows, la misma cara y todo falla cerrado
#else
#include "huella.hpp"

namespace lectura {
namespace fs = std::filesystem;

struct Objeto {
    std::wstring ruta;
    bool carpeta = false;
    std::wstring dacl;     // la original (SDDL)
    std::wstring puesta;   // la que se puso (original + la entrada de lectura)
};
struct Opciones {
    bool activa = false;
    size_t max_objetos = 4000;
};

// entrada de lectura (y recorrer/ejecutar) para el SID: 0x1200A9 = leer datos/listar, atributos, AE, recorrer, sincronizar
inline std::wstring dacl_con_lectura(const std::wstring& dacl, PSID sid) {
    LPWSTR s = nullptr;
    ConvertSidToStringSidW(sid, &s);
    const std::wstring ace = std::wstring(L"(A;;0x1200a9;;;") + s + L")";
    LocalFree(s);
    const size_t i = dacl.find(L'(');
    return i == std::wstring::npos ? dacl + ace : dacl.substr(0, i) + ace + dacl.substr(i);
}

class Concesion {
public:
    std::string id, estado = "vacía";  // vacía, preparada, abierta, cerrada
    std::vector<Objeto> objetos;
    std::vector<std::string> declaradas;
    std::wstring manifiesto;

    bool preparar(const Opciones& O, const huella::Zonas& Z, const std::vector<std::string>& rutas, std::string& error) {
        if (!O.activa) { error = "la lectura declarada está apagada"; return false; }
        if (rutas.empty()) { error = "no se declaró ninguna ruta"; return false; }
        std::set<std::wstring> vistos;
        for (const auto& r : rutas) {
            const huella::Clase C = huella::clasificar(Z, r);
            if (C.zona == huella::Zona::prohibida) { error = "«" + r + "»: " + C.motivo + "."; return false; }
            if (C.zona == huella::Zona::trabajo) continue;  // la carpeta de trabajo ya se lee
            if (!C.existe) { error = "«" + r + "» no existe."; return false; }
            declaradas.push_back(r);
            std::vector<std::wstring> pend = {C.final};
            while (!pend.empty()) {
                const std::wstring p = pend.back();
                pend.pop_back();
                if (!vistos.insert(huella::minus(p)).second) continue;
                const DWORD at = GetFileAttributesW(p.c_str());
                if (at == INVALID_FILE_ATTRIBUTES) continue;
                if (at & FILE_ATTRIBUTE_REPARSE_POINT) continue;  // un enlace dentro no se sigue ni se abre
                // lo de dentro de una carpeta declarada también pasa por las zonas (p. ej. un .ssh dentro del perfil)
                if (huella::clasificar(Z, huella::a_utf8(p)).zona == huella::Zona::prohibida) continue;
                Objeto ob;
                ob.ruta = p, ob.carpeta = at & FILE_ATTRIBUTE_DIRECTORY;
                objetos.push_back(ob);
                if (objetos.size() > O.max_objetos) { error = "lo declarado en «lee» pasa de " + std::to_string(O.max_objetos) + " archivos y carpetas; declara algo más concreto."; return false; }
                if (ob.carpeta) {
                    std::error_code ec;
                    for (auto it = fs::directory_iterator(fs::path(p), ec); !ec && it != fs::directory_iterator(); it.increment(ec)) pend.push_back(it->path().wstring());
                }
            }
        }
        if (objetos.empty() && declaradas.empty()) { error = "lo declarado está en la carpeta de trabajo: no hace falta declararlo"; return false; }
        estado = "preparada";
        return true;
    }

    // Pone la entrada de lectura en cada objeto. Primero el manifiesto (para recuperar); si algo falla, deshace lo puesto.
    bool abrir(PSID sid, const std::wstring& dir_manifiestos, std::string& error) {
        if (estado != "preparada") { error = "la concesión no está preparada"; return false; }
        for (auto& o : objetos)
            if (!huella::leer_dacl(o.ruta, o.dacl)) { error = "no se pudo leer la lista de acceso de «" + huella::a_utf8(o.ruta) + "»"; return false; }
            else o.puesta = dacl_con_lectura(o.dacl, sid);
        std::error_code ec;
        fs::create_directories(fs::path(dir_manifiestos), ec);
        id = std::to_string(GetTickCount64()) + "_" + std::to_string(GetCurrentProcessId());
        manifiesto = (fs::path(dir_manifiestos) / (huella::a_ancho(id) + L".txt")).wstring();
        if (!guardar_manifiesto()) { error = "no se pudo escribir el manifiesto de la concesión"; return false; }
        for (size_t i = 0; i < objetos.size(); ++i) {
            const DWORD e = huella::poner_dacl(objetos[i].ruta, objetos[i].puesta);
            if (e) {
                for (size_t j = 0; j < i; ++j) huella::poner_dacl(objetos[j].ruta, objetos[j].dacl);
                DeleteFileW(manifiesto.c_str());
                error = "no se pudo dar lectura a «" + huella::a_utf8(objetos[i].ruta) + "» (error " + std::to_string(e) + ")";
                return false;
            }
        }
        estado = "abierta";
        return true;
    }
    // Devuelve cada lista a la original. Si alguien la cambió entretanto, quita sólo la entrada propia.
    bool cerrar(std::string& error) {
        if (estado != "abierta") return true;
        size_t malos = 0;
        for (const auto& o : objetos) {
            std::wstring ahora;
            if (!huella::leer_dacl(o.ruta, ahora)) continue;  // ya no existe (lo borró otro): nada que devolver
            std::wstring objetivo = o.dacl;
            if (ahora != o.puesta) {  // cambió entretanto: quitar sólo lo propio
                const std::wstring ace = o.puesta.substr(o.puesta.find(L'('), o.puesta.find(L')', o.puesta.find(L'(')) - o.puesta.find(L'(') + 1);
                const size_t k = ahora.find(ace);
                if (k == std::wstring::npos) continue;
                objetivo = ahora.substr(0, k) + ahora.substr(k + ace.size());
            }
            if (huella::poner_dacl(o.ruta, objetivo)) ++malos;
        }
        if (malos) { error = std::to_string(malos) + " listas de acceso no se pudieron devolver (siguen en el manifiesto)"; return false; }
        DeleteFileW(manifiesto.c_str());
        estado = "cerrada";
        return true;
    }
    std::string resumen(size_t max = 8) const {
        std::string r;
        size_t carpetas = 0;
        for (const auto& o : objetos) carpetas += o.carpeta;
        for (size_t i = 0; i < declaradas.size() && i < max; ++i) r += "  LEER       " + declaradas[i] + "\n";
        r += "  (" + std::to_string(objetos.size() - carpetas) + " archivos y " + std::to_string(carpetas) + " carpetas, sólo mientras dura la orden)\n";
        return r;
    }
    // Al arrancar: las concesiones que quedaron abiertas (la interfaz murió) se cierran.
    static size_t recuperar(const std::wstring& dir_manifiestos, std::string& avisos) {
        size_t n = 0;
        std::error_code ec;
        for (auto it = fs::directory_iterator(fs::path(dir_manifiestos), ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
            if (it->path().extension() != L".txt") continue;
            Concesion C;
            if (!C.cargar(it->path().wstring())) { avisos += "no se pudo leer " + huella::a_utf8(it->path().wstring()) + "\n"; continue; }
            std::string e;
            if (C.cerrar(e)) ++n;
            else avisos += e + "\n";
        }
        return n;
    }

private:
    bool guardar_manifiesto() const {
        std::ofstream f(fs::path(manifiesto), std::ios::binary);
        for (const auto& o : objetos) f << (o.carpeta ? 'd' : 'a') << '\t' << huella::a_utf8(o.ruta) << '\t' << huella::a_utf8(o.dacl) << '\t' << huella::a_utf8(o.puesta) << '\n';
        return static_cast<bool>(f);
    }
    bool cargar(const std::wstring& m) {
        std::ifstream f(fs::path(m), std::ios::binary);
        if (!f) return false;
        manifiesto = m, estado = "abierta";
        for (std::string l; std::getline(f, l);) {
            std::istringstream in(l);
            std::string t, r, d, p;
            std::getline(in, t, '\t'), std::getline(in, r, '\t'), std::getline(in, d, '\t'), std::getline(in, p);
            if (r.empty()) continue;
            Objeto o;
            o.carpeta = t == "d", o.ruta = huella::a_ancho(r), o.dacl = huella::a_ancho(d), o.puesta = huella::a_ancho(p);
            objetos.push_back(o);
        }
        return true;
    }
};

}  // namespace lectura
#endif  // _WIN32
