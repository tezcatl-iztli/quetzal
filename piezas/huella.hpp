// Nex Gen (Claude) — piezas/huella.hpp  (pieza desacoplable; docs/79)
// Que el agente pueda tocar el resto del equipo sin dejar de ser seguro: la carpeta de trabajo sigue siendo la zona
// libre, y fuera de ella cada orden lleva una HUELLA declarada (lo que puede escribir), aprobada por el usuario,
// impuesta por el núcleo de Windows y reversible.
//
// El invariante que se busca, para toda orden que escribe fuera de la carpeta de trabajo:
//
//     Escrituras(orden) ⊆ Huella ⊆ Zonas permitidas,      y      ∀ objeto ∈ Huella: su preimagen se guardó ANTES.
//
//   · ⊆ Huella lo impone el núcleo, no el modelo: la orden corre con integridad baja (piezas/confinamiento.hpp) y sólo
//     los objetos de la huella llevan, mientras dura, una etiqueta baja. Si el modelo declara de menos, la escritura
//     falla («acceso denegado»); si declara de más, el usuario lo ve en la tarjeta. No hace falta adivinar qué rutas
//     toca una orden (el análisis de docs/76 da ⊤ en cuanto hay una variable): basta con declararlas y que el núcleo
//     haga cumplir la declaración.
//   · ⊆ Zonas: el sistema (Windows, Programas, ProgramData), lo de otros usuarios, las credenciales, el propio Quetzal
//     (programa, modelos, pláticas, registro de deshacer) y lo que no sea del perfil del usuario o de una zona que él
//     añada, quedan fuera siempre. Las rutas se resuelven a su ruta final (uniones y enlaces incluidos) antes de decidir.
//   · Reversible por construcción: antes de abrir la huella se copian sus preimágenes; deshacer vuelve a ellas si el
//     estado actual es el que dejó la orden (si alguien lo cambió después, se niega y lo dice). Lo creado no se borra:
//     se mueve al almacén.
//
// Qué se puede declarar:
//   · un ARCHIVO existente: la orden puede cambiarlo, borrarlo o renombrarlo (dentro de lo escribible);
//   · un ARCHIVO nuevo (no existe): se crea vacío como marcador y la orden puede escribirlo;
//   · una CARPETA sólo con archivos (sin subcarpetas): la orden puede crear archivos nuevos dentro. Se guardan todos sus
//     archivos (ver docs/79 §4: con la carpeta abierta, la orden también puede borrar o renombrar los existentes).
// Lo que NO hace: confinar la lectura ni la red (eso no lo da la integridad); proteger de otro programa de integridad
// baja que escriba en la huella mientras está abierta (segundos); funcionar en volúmenes sin listas de acceso (FAT).
#pragma once
#ifndef _WIN32
#include "posix/huella.hpp"  // docs/116: fuera de Windows, la misma cara y todo falla cerrado
#else
#include "confinamiento.hpp"
#include "registro.hpp"

#include <cwctype>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace huella {

namespace fs = std::filesystem;
using confin::a_ancho;
using confin::a_utf8;

// ----------------------------------------------------------------------------- rutas
inline std::wstring minus(std::wstring s) {
    for (auto& c : s) c = static_cast<wchar_t>(std::towlower(c));
    return s;
}
inline bool cuelga(const std::wstring& a, const std::wstring& raiz) {  // a == raiz o a está debajo (sin distinguir mayúsculas)
    const std::wstring x = minus(a), r = minus(raiz);
    if (r.empty() || x.size() < r.size() || x.compare(0, r.size(), r) != 0) return false;
    return x.size() == r.size() || x[r.size()] == L'\\' || r.back() == L'\\';
}
// ruta final de un objeto que existe (sigue uniones y enlaces); vacía si no se puede abrir
inline std::wstring final_de(const std::wstring& r) {
    HANDLE h = CreateFileW(r.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    wchar_t b[32768];
    const DWORD n = GetFinalPathNameByHandleW(h, b, 32768, VOLUME_NAME_DOS);
    CloseHandle(h);
    if (!n || n >= 32768) return {};
    std::wstring s(b, n);
    if (s.rfind(L"\\\\?\\UNC\\", 0) == 0) return L"\\\\" + s.substr(8);
    if (s.rfind(L"\\\\?\\", 0) == 0) s = s.substr(4);
    while (s.size() > 3 && s.back() == L'\\') s.pop_back();
    return s;
}
inline bool nombre_reservado(const std::wstring& comp) {
    std::wstring b = minus(comp.substr(0, comp.find(L'.')));
    static const wchar_t* const R[] = {L"con", L"prn", L"aux", L"nul", L"conin$", L"conout$"};
    for (const wchar_t* x : R)
        if (b == x) return true;
    return b.size() == 4 && (b.rfind(L"com", 0) == 0 || b.rfind(L"lpt", 0) == 0) && b[3] >= L'0' && b[3] <= L'9';
}

enum class Zona { trabajo, usuario, prohibida };
inline const char* nombre(Zona z) { return z == Zona::trabajo ? "carpeta de trabajo" : z == Zona::usuario ? "del usuario" : "PROHIBIDA"; }
struct Zonas {
    std::wstring espacio;                  // la carpeta de trabajo (zona libre)
    std::vector<std::wstring> permitidas;  // perfil del usuario y las que él añada
    std::vector<std::wstring> prohibidas;  // aunque cuelguen de una permitida
};
// Las de por defecto. instalacion: la carpeta del programa (build, modelos, interfaz…); datos: quetzal_datos.
inline Zonas zonas_por_defecto(const std::wstring& espacio, const std::wstring& instalacion, const std::wstring& datos, const std::vector<std::wstring>& extra = {}) {
    Zonas Z;
    auto env = [](const wchar_t* v) {
        wchar_t b[32768];
        const DWORD n = GetEnvironmentVariableW(v, b, 32768);
        return n && n < 32768 ? std::wstring(b, n) : std::wstring();
    };
    auto fin = [](const std::wstring& r) { const std::wstring f = final_de(r); return f.empty() ? r : f; };
    Z.espacio = fin(espacio);
    const std::wstring perfil = fin(env(L"USERPROFILE"));
    if (!perfil.empty()) Z.permitidas.push_back(perfil);
    for (const auto& e : extra) Z.permitidas.push_back(fin(e));
    wchar_t w[MAX_PATH];
    const UINT k = GetWindowsDirectoryW(w, MAX_PATH);
    for (const std::wstring& p : {std::wstring(w, k), env(L"ProgramFiles"), env(L"ProgramFiles(x86)"), env(L"ProgramW6432"), env(L"ProgramData"), fin(instalacion), fin(datos)})
        if (!p.empty()) Z.prohibidas.push_back(fin(p));
    if (!perfil.empty())  // credenciales, claves, navegadores y la configuración del sistema del usuario
        for (const wchar_t* s : {L"AppData\\Roaming\\Microsoft", L"AppData\\Local\\Microsoft", L"AppData\\Local\\Packages", L"AppData\\Roaming\\Mozilla", L"AppData\\Local\\Google",
                                 L"AppData\\Local\\BraveSoftware", L".ssh", L".gnupg", L".aws", L".azure", L".kube", L".docker", L".git-credentials", L".gitconfig",
                                 L"AppData\\Roaming\\Microsoft\\Windows\\Start Menu\\Programs\\Startup", L"NTUSER.DAT"})
            Z.prohibidas.push_back(perfil + L"\\" + s);
    return Z;
}

struct Clase {
    Zona zona = Zona::prohibida;
    std::wstring final;      // ruta final (la que de verdad se tocaría)
    bool existe = false, carpeta = false;
    std::string motivo;      // por qué es prohibida
};
// Decide la zona de una ruta absoluta. Ante cualquier duda: prohibida.
inline Clase clasificar(const Zonas& Z, const std::string& ruta_u8) {
    Clase C;
    std::wstring r = a_ancho(ruta_u8);
    for (auto& c : r)
        if (c == L'/') c = L'\\';
    auto no = [&](const char* m) { C.zona = Zona::prohibida, C.motivo = m; return C; };
    if (r.size() < 4 || !std::iswalpha(r[0]) || r[1] != L':' || r[2] != L'\\') return no("no es una ruta completa (X:\\…)");
    if (r.find(L':', 2) != std::wstring::npos) return no("lleva «:» (flujos alternativos)");
    for (wchar_t c : r)
        if (c < 32 || c == L'<' || c == L'>' || c == L'"' || c == L'|' || c == L'?' || c == L'*') return no("lleva caracteres no válidos en una ruta");
    while (r.size() > 3 && r.back() == L'\\') r.pop_back();
    std::vector<std::wstring> comps;
    for (size_t i = 3; i <= r.size();) {
        size_t j = r.find(L'\\', i);
        if (j == std::wstring::npos) j = r.size();
        const std::wstring c = r.substr(i, j - i);
        if (c.empty() || c == L"." || c == L"..") return no("lleva componentes vacíos, «.» o «..»");
        if (c.back() == L'.' || c.back() == L' ') return no("un componente acaba en punto o espacio");
        if (nombre_reservado(c)) return no("lleva un nombre de dispositivo (CON, NUL, COM1…)");
        comps.push_back(c), i = j + 1;
    }
    // el antepasado más hondo que existe, resuelto a su ruta final; lo que falta se añade tal cual (no existe: no es enlace)
    std::wstring base = r.substr(0, 3);
    size_t k = 0;
    for (; k < comps.size(); ++k) {
        const std::wstring s = base + (base.back() == L'\\' ? L"" : L"\\") + comps[k];
        if (GetFileAttributesW(s.c_str()) == INVALID_FILE_ATTRIBUTES) break;
        base = s;
    }
    std::wstring f = final_de(base);
    if (f.empty()) return no("no se pudo resolver la ruta");
    for (size_t i = k; i < comps.size(); ++i) f += (f.back() == L'\\' ? L"" : L"\\") + comps[i];
    C.final = f;
    const DWORD a = GetFileAttributesW(f.c_str());
    C.existe = a != INVALID_FILE_ATTRIBUTES, C.carpeta = C.existe && (a & FILE_ATTRIBUTE_DIRECTORY);
    if (f.size() < 3 || f[1] != L':') return no("no es una unidad local");
    if (C.existe && (GetFileAttributesW(r.c_str()) & FILE_ATTRIBUTE_REPARSE_POINT)) return no("es una unión o un enlace");
    if (GetDriveTypeW(f.substr(0, 3).c_str()) != DRIVE_FIXED) return no("no es un disco local fijo");
    {
        wchar_t sis[MAX_PATH + 1];
        if (!GetVolumeInformationW(f.substr(0, 3).c_str(), nullptr, 0, nullptr, nullptr, nullptr, sis, MAX_PATH + 1) || minus(sis) != L"ntfs")
            return no("el volumen no es NTFS (sin listas de acceso no hay protección)");
    }
    if (!Z.espacio.empty() && cuelga(f, Z.espacio)) { C.zona = Zona::trabajo; return C; }
    for (const auto& p : Z.prohibidas)
        if (cuelga(f, p)) return no("zona prohibida (sistema, programas, otros usuarios, credenciales o el propio Quetzal)");
    for (const auto& p : Z.permitidas)
        if (cuelga(f, p) && minus(f) != minus(p)) {
            // lo que cuelga directamente de la raíz del perfil (NTUSER.DAT, etc.) no
            const std::wstring resto = f.substr(p.size() + 1);
            if (resto.find(L'\\') == std::wstring::npos && !C.carpeta) return no("archivo suelto en la raíz del perfil");
            C.zona = Zona::usuario;
            return C;
        }
    return no("fuera de las zonas permitidas (el perfil del usuario y las que él añada)");
}

// docs/118: ¿es algo oculto? (un nombre que empieza por punto, o con el atributo oculto o de sistema, por debajo del perfil:
// AppData, .bashrc, .vscode, desktop.ini…). Lo usa escribir_archivo; lo que declara un comando sigue con las zonas de arriba.
inline bool es_oculto(const Zonas& Z, const std::wstring& final) {
    for (const auto& p : Z.permitidas) {
        if (!cuelga(final, p)) continue;
        for (size_t i = p.size() + (p.back() == L'\\' ? 0 : 1); i < final.size();) {
            size_t j = final.find(L'\\', i);
            if (j == std::wstring::npos) j = final.size();
            if (final[i] == L'.') return true;
            const DWORD a = GetFileAttributesW(final.substr(0, j).c_str());
            if (a != INVALID_FILE_ATTRIBUTES && (a & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM))) return true;
            i = j + 1;
        }
    }
    return false;
}

// docs/129: lugares del usuario que se ejecutan solos o por su nombre. No se prohíben: la interfaz pide tarjeta CADA vez y lo avisa.
// Devuelve cuándo se ejecuta, o vacío.
inline std::string corre_solo(const std::wstring& ruta) {
    const std::wstring f = minus(ruta) + L"\\";
    static const struct { const wchar_t* donde; const char* cuando; } L[] = {
        {L"\\documents\\windowspowershell\\", "PowerShell lo ejecuta al abrirse"}, {L"\\documentos\\windowspowershell\\", "PowerShell lo ejecuta al abrirse"},
        {L"\\documents\\powershell\\", "PowerShell lo ejecuta al abrirse"}, {L"\\documentos\\powershell\\", "PowerShell lo ejecuta al abrirse"},
        {L"\\appdata\\local\\programs\\", "es de un programa instalado"}, {L"\\scoop\\", "es de un programa instalado"},
        {L"\\appdata\\roaming\\npm\\", "es una orden de npm: se ejecuta por su nombre"}, {L"\\.cargo\\bin\\", "es una orden: se ejecuta por su nombre"},
        {L"\\go\\bin\\", "es una orden: se ejecuta por su nombre"}, {L"\\.local\\bin\\", "es una orden: se ejecuta por su nombre"},
        {L"\\appdata\\roaming\\python\\", "Python puede ejecutarlo al arrancar"},
        {L"\\appdata\\roaming\\code\\", "VS Code lo usa al abrirse"}, {L"\\.vscode\\", "VS Code lo usa al abrirse"},
        {L"\\appdata\\roaming\\cursor\\", "Cursor lo usa al abrirse"}, {L"\\.cursor\\", "Cursor lo usa al abrirse"},
        {L"\\.git\\", "Git puede ejecutarlo en ese proyecto"}};
    for (const auto& x : L)
        if (f.find(x.donde) != std::wstring::npos) return x.cuando;
    return {};
}

// ----------------------------------------------------------------------------- etiquetas exactas
inline bool leer_etiqueta(const std::wstring& r, std::wstring& sddl) {
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (GetNamedSecurityInfoW(r.c_str(), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, nullptr, &sd) != ERROR_SUCCESS) return false;
    LPWSTR s = nullptr;
    const BOOL ok = ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, SDDL_REVISION_1, LABEL_SECURITY_INFORMATION, &s, nullptr);
    LocalFree(sd);
    if (!ok) return false;
    sddl = s;
    LocalFree(s);
    return true;
}
// Escribe la etiqueta tal cual con SetFileSecurityW: a diferencia de SetNamedSecurityInfoW, no recorre ni toca a los
// hijos de una carpeta (medido en docs/79 §3: con SetNamedSecurityInfoW, abrir una carpeta cambiaba el descriptor de sus
// archivos). Sin «(ML» en sddl: sin etiqueta.
inline DWORD poner_etiqueta_sddl(const std::wstring& r, const std::wstring& sddl) {
    // (sin etiqueta: queda una SACL vacía, «S:NO_ACCESS_CONTROL», donde antes no había SACL; no da ni quita acceso. Medido
    // en docs/79 §3: NTFS no deja volver a «sin SACL» por esta vía.)

    const std::wstring s = sddl.find(L"(ML") == std::wstring::npos ? std::wstring(L"S:") : sddl;
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(s.c_str(), SDDL_REVISION_1, &sd, nullptr)) return GetLastError();
    const DWORD e = SetFileSecurityW(r.c_str(), LABEL_SECURITY_INFORMATION, sd) ? ERROR_SUCCESS : GetLastError();
    LocalFree(sd);
    return e;
}
// la etiqueta obligatoria, para comparar: «(ML;…)» o vacía (lo demás del descriptor, como el indicador AI, no da acceso)
inline std::wstring solo_ml(const std::wstring& sddl) {
    const size_t i = sddl.find(L"(ML");
    return i == std::wstring::npos ? std::wstring() : sddl.substr(i, sddl.find(L')', i) - i + 1);
}// docs/80: con AppContainer, además de la etiqueta hace falta un permiso para su SID. Se antepone UNA entrada sin herencia
// a la lista de acceso (texto SDDL) y al cerrar se escribe la lista original tal cual (SetFileSecurityW: sin tocar hijos).
inline bool leer_dacl(const std::wstring& r, std::wstring& sddl) {
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (GetNamedSecurityInfoW(r.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, nullptr, &sd) != ERROR_SUCCESS) return false;
    LPWSTR s = nullptr;
    const BOOL ok = ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, SDDL_REVISION_1, DACL_SECURITY_INFORMATION, &s, nullptr);
    LocalFree(sd);
    if (!ok) return false;
    sddl = s;
    LocalFree(s);
    return true;
}
inline DWORD poner_dacl(const std::wstring& r, const std::wstring& sddl) {
    PSECURITY_DESCRIPTOR sd = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &sd, nullptr)) return GetLastError();
    // el indicador «AI» (herencia automática) sólo se conserva si se pide (medido en docs/80 §3: sin esto se perdía)
    SECURITY_DESCRIPTOR_CONTROL ctl = 0;
    DWORD rev = 0;
    if (GetSecurityDescriptorControl(sd, &ctl, &rev) && (ctl & SE_DACL_AUTO_INHERITED))
        SetSecurityDescriptorControl(sd, SE_DACL_AUTO_INHERIT_REQ | SE_DACL_AUTO_INHERITED, SE_DACL_AUTO_INHERIT_REQ | SE_DACL_AUTO_INHERITED);
    const DWORD e = SetFileSecurityW(r.c_str(), DACL_SECURITY_INFORMATION, sd) ? ERROR_SUCCESS : GetLastError();
    LocalFree(sd);
    return e;
}
inline std::wstring dacl_con_contenedor(const std::wstring& dacl, PSID sid, bool carpeta) {
    LPWSTR s = nullptr;
    ConvertSidToStringSidW(sid, &s);
    // archivo: leer, escribir, borrar; carpeta: listar, crear archivos, quitar hijos (FILE_DELETE_CHILD, como con la etiqueta)
    const std::wstring ace = std::wstring(L"(A;;") + (carpeta ? L"0x1201E3" : L"0x13019F") + L";;;" + s + L")";
    LocalFree(s);
    const size_t i = dacl.find(L'(');
    return i == std::wstring::npos ? dacl + ace : dacl.substr(0, i) + ace + dacl.substr(i);
}
// SIN herencia: en una carpeta, sólo la carpeta (sus archivos siguen protegidos); lo que la orden cree nace bajo porque
// lo crea un proceso de integridad baja.
inline DWORD abrir_objeto(const std::wstring& r) { return poner_etiqueta_sddl(r, L"S:(ML;;NW;;;LW)"); }

inline std::string huella_de(const std::wstring& r, bool& existe) {
    std::ifstream f(fs::path(r), std::ios::binary);
    existe = static_cast<bool>(f);
    if (!f) {  // docs/128: «no se puede leer» no es «no existe»
        const DWORD at = GetFileAttributesW(r.c_str()), e = GetLastError();
        existe = at != INVALID_FILE_ATTRIBUTES || (e != ERROR_FILE_NOT_FOUND && e != ERROR_PATH_NOT_FOUND);
        return existe ? "?" : "-";
    }
    ng::piezas::Sha256 s;
    std::vector<char> b(1 << 20);
    while (f) {
        f.read(b.data(), static_cast<std::streamsize>(b.size()));
        if (f.gcount() > 0) s.poner(b.data(), static_cast<size_t>(f.gcount()));
    }
    if (f.bad()) return "?";
    return ng::piezas::hex(s.final());
}

// ----------------------------------------------------------------------------- la huella de una orden
struct Archivo {          // un archivo de la huella (declarado, o hijo de una carpeta declarada)
    std::wstring ruta;
    bool declarado = false;
    bool marcador = false;  // no existía: se creó vacío para la orden
    std::string pre = "-", post = "-";  // SHA-256 (o «-»: no existe)
    std::wstring copia;     // la preimagen en el almacén
    std::wstring sddl;      // la etiqueta que tenía
    std::wstring dacl;      // docs/80: la lista de acceso que tenía (sólo con contenedor)
};
struct Carpeta {
    std::wstring ruta, sddl, dacl;
    std::vector<std::wstring> nuevos;  // lo que apareció dentro (al cerrar)
};
struct Opciones {
    bool activa = false;           // interruptor: apagada, preparar() se niega
    size_t max_objetos = 64;       // archivos guardados en total
    unsigned long long max_bytes = 256ull << 20;
};

class Huella {
public:
    std::string id, estado = "vacía";  // vacía, preparada, abierta, aplicando (docs/118), aplicada, deshecha, descartada
    std::vector<Archivo> archivos;
    std::vector<Carpeta> carpetas;
    std::wstring almacen;
    bool con_contenedor = false;  // docs/80: se abrió también para un AppContainer

    // Valida las rutas, guarda las preimágenes; no toca nada más. error: por qué no (vuelve al modelo).
    bool preparar(const Opciones& O, const Zonas& Z, const std::vector<std::string>& rutas, const std::wstring& almacen_base, std::string& error) {
        if (!O.activa) { error = "la huella está apagada"; return false; }
        if (rutas.empty()) { error = "no se declaró ninguna ruta"; return false; }
        unsigned long long bytes = 0;
        auto ya = [&](const std::wstring& f) {
            for (const auto& a : archivos) if (minus(a.ruta) == minus(f)) return true;
            for (const auto& c : carpetas) if (minus(c.ruta) == minus(f)) return true;
            return false;
        };
        for (const auto& r : rutas) {
            const Clase C = clasificar(Z, r);
            if (C.zona == Zona::prohibida) { error = "«" + r + "»: " + C.motivo + "."; return false; }
            if (C.zona == Zona::trabajo) continue;  // la carpeta de trabajo ya es escribible: no hace falta declararla
            if (ya(C.final)) continue;
            if (C.carpeta) {
                Carpeta K;
                K.ruta = C.final;
                std::error_code ec;
                for (auto it = fs::directory_iterator(fs::path(C.final), ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
                    const DWORD at = GetFileAttributesW(it->path().wstring().c_str());
                    if (at & FILE_ATTRIBUTE_DIRECTORY) { error = "«" + r + "» tiene subcarpetas: sólo se pueden abrir carpetas que tengan únicamente archivos."; return false; }
                    if (at & FILE_ATTRIBUTE_REPARSE_POINT) { error = "«" + r + "» contiene un enlace."; return false; }
                    Archivo A;
                    A.ruta = it->path().wstring();
                    archivos.push_back(A);
                }
                if (ec) { error = "no se puede leer la carpeta «" + r + "»"; return false; }
                carpetas.push_back(K);
            } else {
                const std::wstring padre = fs::path(C.final).parent_path().wstring();
                if (GetFileAttributesW(padre.c_str()) == INVALID_FILE_ATTRIBUTES) { error = "«" + r + "»: no existe la carpeta donde iría."; return false; }
                Archivo A;
                A.ruta = C.final, A.declarado = true, A.marcador = !C.existe;
                if (C.existe) {
                    BY_HANDLE_FILE_INFORMATION bi{};
                    HANDLE h = CreateFileW(C.final.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
                    const bool ok = h != INVALID_HANDLE_VALUE && GetFileInformationByHandle(h, &bi);
                    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
                    if (!ok) { error = "no se puede abrir «" + r + "»."; return false; }
                    if (bi.nNumberOfLinks > 1) { error = "«" + r + "» tiene otros nombres (enlace duro): cambiarlo cambiaría también otro archivo."; return false; }
                }
                archivos.push_back(A);
            }
        }
        if (archivos.size() > O.max_objetos) { error = "la huella pasa de " + std::to_string(O.max_objetos) + " archivos"; return false; }
        // el almacén y las preimágenes
        id = std::to_string(static_cast<long long>(std::time(nullptr))) + "_" + std::to_string(GetTickCount64() % 100000);
        almacen = almacen_base + L"\\" + a_ancho(id);
        std::error_code ec;
        fs::create_directories(fs::path(almacen) / L"pre", ec);
        if (ec) { error = "no se pudo crear el almacén"; return false; }
        for (size_t i = 0; i < archivos.size(); ++i) {
            Archivo& A = archivos[i];
            bool existe = false;
            A.pre = huella_de(A.ruta, existe);
            if (!existe) continue;
            if (A.pre == "?") { error = "no se puede leer «" + a_utf8(A.ruta) + "» (¿lo tiene abierto otro programa?): sin su copia no se podría deshacer."; return false; }
            bytes += fs::file_size(fs::path(A.ruta), ec);
            if (bytes > O.max_bytes) { error = "la huella pasa de " + std::to_string(O.max_bytes >> 20) + " MB"; return false; }
            A.copia = almacen + L"\\pre\\" + std::to_wstring(i) + L".bin";
            fs::copy_file(fs::path(A.ruta), fs::path(A.copia), fs::copy_options::overwrite_existing, ec);
            bool e2 = false;
            if (ec || huella_de(A.copia, e2) != A.pre) { error = "no se pudo guardar la preimagen de " + a_utf8(A.ruta); return false; }
        }
        estado = "preparada";
        guardar();
        return true;
    }
    // docs/129: de lo que se puede escribir, lo que se ejecuta solo («  ruta: cuándo» por línea); vacío si nada
    std::string avisos_solos() const {
        std::string s;
        const auto ver = [&](const std::wstring& r) { if (const std::string c = corre_solo(r); !c.empty()) s += "  " + a_utf8(r) + ": " + c + "\n"; };
        for (const auto& A : archivos) if (A.declarado) ver(A.ruta);
        for (const auto& K : carpetas) ver(K.ruta);
        return s;
    }
    // Para la tarjeta: qué se abre y cómo se deshace.
    std::string resumen() const {
        std::string s;
        for (const auto& A : archivos)
            if (A.declarado) s += (A.marcador ? "  CREAR      " : "  CAMBIAR    ") + a_utf8(A.ruta) + "\n";
        for (const auto& K : carpetas) {
            size_t n = 0;
            for (const auto& A : archivos) n += !A.declarado && fs::path(A.ruta).parent_path() == fs::path(K.ruta);
            s += "  CREAR DENTRO DE " + a_utf8(K.ruta) + "  (sus " + std::to_string(n) + " archivos se guardan)\n";
        }
        return s + "  Todo lo demás del equipo: sólo lectura. Se puede deshacer.";
    }
    // Pone las etiquetas bajas (y los marcadores). Si algo falla, devuelve todo como estaba.
    bool abrir(std::string& error, PSID contenedor = nullptr) {
        if (estado != "preparada") { error = "la huella no está preparada"; return false; }
        con_contenedor = contenedor != nullptr;
        std::vector<std::wstring> puestas, creados;
        auto deshacer_puestas = [&] {
            for (auto& A : archivos) if (!A.sddl.empty() || A.marcador) for (const auto& p : puestas) if (p == A.ruta) poner_etiqueta_sddl(A.ruta, A.sddl);
            for (auto& K : carpetas) for (const auto& p : puestas) if (p == K.ruta) poner_etiqueta_sddl(K.ruta, K.sddl);
            // docs/128: también los permisos dados al contenedor y los marcadores que se hayan creado (sólo si siguen vacíos)
            for (auto& A : archivos) if (!A.dacl.empty()) for (const auto& p : puestas) if (p == A.ruta) poner_dacl(A.ruta, A.dacl);
            for (auto& K : carpetas) if (!K.dacl.empty()) for (const auto& p : puestas) if (p == K.ruta) poner_dacl(K.ruta, K.dacl);
            for (const auto& m : creados) {
                WIN32_FILE_ATTRIBUTE_DATA d{};
                if (GetFileAttributesExW(m.c_str(), GetFileExInfoStandard, &d) && !d.nFileSizeHigh && !d.nFileSizeLow) DeleteFileW(m.c_str());
            }
        };
        // docs/128: primero se anota cómo está todo, ya como «abierta»: si Quetzal muere a partir de aquí, recuperar() lo devuelve
        for (auto& K : carpetas)
            if (!leer_etiqueta(K.ruta, K.sddl) || (contenedor && !leer_dacl(K.ruta, K.dacl))) { error = "no se pudieron leer los permisos de " + a_utf8(K.ruta); return false; }
        for (auto& A : archivos)
            if (A.declarado && !A.marcador && (!leer_etiqueta(A.ruta, A.sddl) || (contenedor && !leer_dacl(A.ruta, A.dacl)))) { error = "no se pudieron leer los permisos de " + a_utf8(A.ruta); return false; }
        estado = "abierta";
        if (!guardar()) { estado = "preparada", error = "no se pudo anotar qué permisos se iban a cambiar: no se cambió nada"; return false; }
        const auto deshacer_todo = [&] { deshacer_puestas(), estado = "preparada", guardar(); };
        for (auto& K : carpetas) {
            if (const DWORD e = abrir_objeto(K.ruta)) { error = "no se pudo abrir " + a_utf8(K.ruta) + " (error " + std::to_string(e) + ")"; deshacer_todo(); return false; }
            puestas.push_back(K.ruta);
            if (contenedor && (!leer_dacl(K.ruta, K.dacl) || poner_dacl(K.ruta, dacl_con_contenedor(K.dacl, contenedor, true)))) {
                error = "no se pudo dar permiso al contenedor sobre " + a_utf8(K.ruta);
                deshacer_todo();
                return false;
            }
        }
        for (auto& A : archivos) {
            if (!A.declarado) continue;
            if (A.marcador) {
                HANDLE h = CreateFileW(A.ruta.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (h == INVALID_HANDLE_VALUE) { error = "no se pudo crear el marcador " + a_utf8(A.ruta); deshacer_todo(); return false; }
                CloseHandle(h);
                creados.push_back(A.ruta);
            }
            if (A.marcador && !leer_etiqueta(A.ruta, A.sddl)) { error = "no se pudo leer la etiqueta de " + a_utf8(A.ruta); deshacer_todo(); return false; }
            if (const DWORD e = abrir_objeto(A.ruta)) { error = "no se pudo abrir " + a_utf8(A.ruta) + " (error " + std::to_string(e) + ")"; deshacer_todo(); return false; }
            puestas.push_back(A.ruta);
            if (contenedor && (!leer_dacl(A.ruta, A.dacl) || poner_dacl(A.ruta, dacl_con_contenedor(A.dacl, contenedor, false)))) {
                error = "no se pudo dar permiso al contenedor sobre " + a_utf8(A.ruta);
                deshacer_todo();
                return false;
            }
        }
        guardar();  // con los marcadores ya creados
        return true;
    }
    // Tras la orden: devuelve las etiquetas, quita la etiqueta baja a lo creado, apunta las posimágenes.
    bool cerrar(std::string& error) {
        if (estado != "abierta") { error = "la huella no está abierta"; return false; }
        bool ok = true;
        for (auto& K : carpetas) {
            if (poner_etiqueta_sddl(K.ruta, K.sddl)) ok = false, error = "no se pudo devolver la etiqueta de " + a_utf8(K.ruta);
            if (!K.dacl.empty() && poner_dacl(K.ruta, K.dacl)) ok = false, error = "no se pudo devolver la lista de acceso de " + a_utf8(K.ruta);
            K.nuevos.clear();
            std::error_code ec;
            for (auto it = fs::directory_iterator(fs::path(K.ruta), ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
                const std::wstring p = it->path().wstring();
                bool conocido = false;
                for (const auto& A : archivos) conocido = conocido || minus(A.ruta) == minus(p);
                if (conocido) continue;
                K.nuevos.push_back(p);
                std::wstring s;
                if (leer_etiqueta(p, s) && s.find(L"(ML") != std::wstring::npos) poner_etiqueta_sddl(p, L"");  // lo creado queda como lo demás del usuario
            }
        }
        for (auto& A : archivos) {
            if (A.declarado && GetFileAttributesW(A.ruta.c_str()) != INVALID_FILE_ATTRIBUTES && poner_etiqueta_sddl(A.ruta, A.marcador ? L"" : A.sddl))
                ok = false, error = "no se pudo devolver la etiqueta de " + a_utf8(A.ruta);
            if (A.declarado && !A.dacl.empty() && GetFileAttributesW(A.ruta.c_str()) != INVALID_FILE_ATTRIBUTES && poner_dacl(A.ruta, A.dacl))
                ok = false, error = "no se pudo devolver la lista de acceso de " + a_utf8(A.ruta);
            bool e = false;
            A.post = huella_de(A.ruta, e);
        }
        for (auto& K : carpetas)
            for (const auto& p : K.nuevos) {
                Archivo A;
                A.ruta = p;
                bool e = false;
                A.post = huella_de(p, e);
                A.pre = "-";
                archivos.push_back(A);
            }
        estado = "aplicada";
        guardar();
        return ok;
    }
    bool cambio() const {
        if (estado != "aplicada") return false;
        for (const auto& A : archivos) if (A.pre != A.post) return true;
        return false;
    }
    // docs/118: escribe un archivo entero, ya preparado (escribir_archivo fuera de la carpeta de trabajo). Lo hace la interfaz, sin
    // orden ni etiquetas: se escribe aparte, se comprueba y se pone en su sitio de una vez. Si el archivo cambió desde que se
    // enseñó la tarjeta, no se toca. ReplaceFileW conserva los permisos y atributos del que había.
    bool escribir(const std::string& contenido, std::string& error) {
        if (estado != "preparada" || archivos.size() != 1 || !carpetas.empty()) { error = "no está preparada para escribir un archivo"; return false; }
        Archivo& A = archivos[0];
        const std::wstring padre = fs::path(A.ruta).parent_path().wstring();
        if (minus(final_de(padre)) != minus(padre)) { error = "su carpeta ya no es la misma"; return false; }
        const bool habia = A.pre != "-";
        // mientras se tenga abierto así, nadie más puede escribir en él: lo que se compara es lo que se reemplaza
        HANDLE h = INVALID_HANDLE_VALUE;
        if (habia) {
            h = CreateFileW(A.ruta.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                const DWORD e = GetLastError();
                error = e == ERROR_FILE_NOT_FOUND ? "el archivo cambió desde que se preparó: vuelve a intentarlo" : e == ERROR_SHARING_VIOLATION ? "otro programa lo tiene abierto" : "no se puede abrir (error " + std::to_string(e) + ")";
                return false;
            }
        }
        struct Suelta { HANDLE& h; ~Suelta() { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); } } suelta{h};
        bool existe = false;
        if (huella_de(A.ruta, existe) != A.pre || (!habia && GetFileAttributesW(A.ruta.c_str()) != INVALID_FILE_ATTRIBUTES)) { error = "el archivo cambió desde que se preparó: vuelve a intentarlo"; return false; }
        if (habia && (GetFileAttributesW(A.ruta.c_str()) & FILE_ATTRIBUTE_READONLY)) { error = "es de sólo lectura"; return false; }
        ng::piezas::Sha256 s;
        s.poner(contenido.data(), contenido.size());
        const std::string nueva = ng::piezas::hex(s.final());
        A.post = nueva, estado = "aplicando";
        if (!guardar()) { A.post = A.pre, estado = "preparada", error = "no se pudo apuntar lo que se iba a cambiar: no se cambió nada"; return false; }
        std::string motivo;
        const bool ok = nueva == A.pre || poner_en_su_sitio(A.ruta, contenido, nueva, habia, motivo);
        if (!ok) A.post = huella_de(A.ruta, existe);  // lo que haya de verdad
        estado = "aplicada";
        const bool apuntado = guardar();
        if (!ok) { error = motivo; return false; }
        if (!apuntado) { error = "se escribió, pero no se pudo apuntar para deshacerlo tras cerrar Quetzal"; return false; }
        return true;
    }
    // Lo que cambió (tras cerrar), para el modelo y para la página.
    std::string cambios() const {
        std::string s;
        for (const auto& A : archivos) {
            if (A.pre == A.post) continue;
            s += (A.post == "-" ? "  borrado o movido: " : A.pre == "-" ? "  creado: " : "  cambiado: ") + a_utf8(A.ruta) + "\n";
        }
        return s.empty() ? "  (nada cambió fuera de la carpeta de trabajo)\n" : s;
    }
    // Vuelve a las preimágenes si todo está como lo dejó la orden; si no, se niega y dice qué cambió después.
    bool deshacer(std::string& error) {
        if (estado != "aplicada") { error = "sólo se deshace una huella aplicada (está " + estado + ")"; return false; }
        std::string distintos;
        for (const auto& A : archivos) {
            bool e = false;
            const std::string h = huella_de(A.ruta, e);
            if (h == "?") { error = "no se puede leer " + a_utf8(A.ruta) + " (¿lo tiene abierto otro programa?)"; return false; }
            if (h != A.post && h != A.pre) distintos += " " + a_utf8(A.ruta);  // docs/128: lo que ya volvió en un intento anterior no cuenta como cambio
        }
        if (!distintos.empty()) { error = "no se deshace: cambió después de la orden:" + distintos; return false; }
        std::error_code ec;
        fs::create_directories(fs::path(almacen) / L"creados", ec);
        size_t k = 0;
        for (const auto& A : archivos) {
            if (A.pre == "-") {  // no existía: se mueve al almacén (nunca se borra)
                if (A.post != "-" && GetFileAttributesW(A.ruta.c_str()) != INVALID_FILE_ATTRIBUTES && !MoveFileExW(A.ruta.c_str(), (almacen + L"\\creados\\" + std::to_wstring(k++) + L"_" + fs::path(A.ruta).filename().wstring()).c_str(), MOVEFILE_COPY_ALLOWED)) {
                    error = "no se pudo apartar " + a_utf8(A.ruta);
                    return false;
                }
                continue;
            }
            if (A.post == A.pre) continue;
            const std::wstring tmp = A.ruta + L".ng_deshacer";
            fs::copy_file(fs::path(A.copia), fs::path(tmp), fs::copy_options::overwrite_existing, ec);
            bool e = false;
            if (ec || huella_de(tmp, e) != A.pre || !MoveFileExW(tmp.c_str(), A.ruta.c_str(), MOVEFILE_REPLACE_EXISTING)) { error = "no se pudo devolver " + a_utf8(A.ruta); return false; }
        }
        estado = "deshecha";
        guardar();
        return true;
    }

    // docs/80: vuelve a cargar una huella de su manifiesto (tras reiniciar la interfaz)
    bool cargar(const std::wstring& dir, std::string& error) {
        std::ifstream f(fs::path(dir) / L"manifiesto.txt", std::ios::binary);
        std::string l;
        if (!f || !std::getline(f, l) || l != "NGHUELLA 1") { error = "manifiesto ausente o de otro formato"; return false; }
        almacen = dir, archivos.clear(), carpetas.clear();
        auto campos = [](const std::string& s) {
            std::vector<std::string> v;
            size_t i = 0;
            for (;;) {
                const size_t e = s.find('\t', i);
                v.push_back(s.substr(i, e == std::string::npos ? std::string::npos : e - i));
                if (e == std::string::npos) return v;
                i = e + 1;
            }
        };
        while (std::getline(f, l)) {
            if (!l.empty() && l.back() == '\r') l.pop_back();
            if (l.rfind("id ", 0) == 0) id = l.substr(3);
            else if (l.rfind("estado ", 0) == 0) estado = l.substr(7);
            else if (l.rfind("contenedor ", 0) == 0) con_contenedor = l.substr(11) == "1";
            else if (l.rfind("carpeta\t", 0) == 0) {
                const auto c = campos(l);
                if (c.size() < 3) continue;
                Carpeta K;
                K.ruta = a_ancho(c[1]), K.sddl = a_ancho(c[2]), K.dacl = c.size() > 3 ? a_ancho(c[3]) : std::wstring();
                carpetas.push_back(K);
            } else if (l.rfind("archivo\t", 0) == 0) {
                const auto c = campos(l);
                if (c.size() < 7) continue;
                Archivo A;
                A.ruta = a_ancho(c[1]), A.declarado = c[2] != "hijo", A.marcador = c[2] == "nuevo", A.pre = c[3], A.post = c[4], A.copia = a_ancho(c[5]), A.sddl = a_ancho(c[6]);
                A.dacl = c.size() > 7 ? a_ancho(c[7]) : std::wstring();
                archivos.push_back(A);
            }
        }
        if (id.empty()) { error = "manifiesto sin id"; return false; }
        return true;
    }
    // docs/80: si la interfaz murió con la huella abierta, la cierra (devuelve etiquetas y listas de acceso)
    bool recuperar(std::string& error) {
        if (estado == "aplicando") {  // docs/118: murió mientras escribía: o está entero lo nuevo, o sigue lo de antes
            bool e = false;
            estado = !archivos.empty() && huella_de(archivos[0].ruta, e) == archivos[0].post ? "aplicada" : "descartada";
            if (guardar()) return true;
            error = "no se pudo guardar el manifiesto";
            return false;
        }
        return estado == "abierta" ? cerrar(error) : true;
    }

private:
    static bool poner_en_su_sitio(const std::wstring& r, const std::string& d, const std::string& sha, bool habia, std::string& error) {
        const std::wstring tmp = r + L".ng_" + std::to_wstring(GetCurrentProcessId()) + L"_" + std::to_wstring(GetTickCount64()) + L".tmp";
        HANDLE t = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (t == INVALID_HANDLE_VALUE) { error = "no se puede crear nada en su carpeta (error " + std::to_string(GetLastError()) + ")"; return false; }
        bool ok = true;
        for (size_t o = 0; o < d.size() && ok;) {
            DWORD n = 0;
            ok = WriteFile(t, d.data() + o, static_cast<DWORD>(std::min<size_t>(d.size() - o, 1u << 24)), &n, nullptr) && n > 0;
            o += n;
        }
        ok = FlushFileBuffers(t) && ok;
        CloseHandle(t);
        bool e = false;
        if (!ok || huella_de(tmp, e) != sha) { DeleteFileW(tmp.c_str()), error = "no se pudo escribir entero (¿disco lleno?)"; return false; }
        if (habia ? ReplaceFileW(r.c_str(), tmp.c_str(), nullptr, 0, nullptr, nullptr) : MoveFileExW(tmp.c_str(), r.c_str(), MOVEFILE_WRITE_THROUGH)) return true;
        const DWORD c = GetLastError();
        // caso documentado de ReplaceFileW (1176): el viejo ya no está y el nuevo se quedó con su nombre provisional
        if (habia && GetFileAttributesW(r.c_str()) == INVALID_FILE_ATTRIBUTES && MoveFileExW(tmp.c_str(), r.c_str(), MOVEFILE_WRITE_THROUGH)) return true;
        DeleteFileW(tmp.c_str());
        error = !habia && (c == ERROR_ALREADY_EXISTS || c == ERROR_FILE_EXISTS) ? "el archivo cambió desde que se preparó: vuelve a intentarlo" : "no se pudo poner en su sitio (error " + std::to_string(c) + ")";
        return false;
    }
    bool guardar() const {  // el manifiesto, por si hay que deshacer tras reiniciar (o mirar a mano)
        if (almacen.empty()) return false;
        const std::wstring m = (fs::path(almacen) / L"manifiesto.txt").wstring(), tmp = m + L".tmp";  // docs/128: aparte y de una vez
        std::ofstream f(fs::path(tmp), std::ios::binary | std::ios::trunc);
        f << "NGHUELLA 1\nid " << id << "\nestado " << estado << "\n";
        f << "contenedor " << (con_contenedor ? 1 : 0) << "\n";
        for (const auto& K : carpetas) f << "carpeta\t" << a_utf8(K.ruta) << "\t" << a_utf8(K.sddl) << "\t" << a_utf8(K.dacl) << "\n";
        for (const auto& A : archivos)
            f << "archivo\t" << a_utf8(A.ruta) << "\t" << (A.declarado ? (A.marcador ? "nuevo" : "declarado") : "hijo") << "\t" << A.pre << "\t" << A.post << "\t" << a_utf8(A.copia) << "\t"
              << a_utf8(A.sddl) << "\t" << a_utf8(A.dacl) << "\n";
        f.close();
        if (!f) { DeleteFileW(tmp.c_str()); return false; }
        return MoveFileExW(tmp.c_str(), m.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
    }
};

}  // namespace huella
#endif  // _WIN32
