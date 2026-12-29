// piezas/confinamiento.hpp — confinamiento por el sistema para los procesos que lanza el agente (docs/76)
//
// Qué es. El límite de lo que puede tocar una orden del agente lo pone el núcleo de Windows, no el texto del sistema:
//   1. el proceso corre con una copia del token del usuario a nivel de integridad BAJO (S-1-16-4096) y sin privilegios;
//      la política obligatoria «no escribir hacia arriba» le niega modificar cualquier objeto de nivel medio o mayor
//      (archivos, claves del registro, procesos), pero le deja leerlos;
//   2. sólo puede escribir donde haya una etiqueta baja: la carpeta de trabajo que se etiqueta con `etiquetar_baja`
//      (y lo que Windows ya trae etiquetado bajo: AppData\LocalLow, Temp\Low; ver los límites en docs/76);
//   3. todo el árbol vive en un objeto Job: muere con el plazo, al acabar la orden y si muere quien lo lanzó; con tope
//      de procesos, de memoria confirmada y sin acceso al portapapeles ni a los ajustes del escritorio;
//   4. EXPERIMENTO, apagado (`solo_escribe_marcado`): token «restringido para escribir» con los SID S-1-5-12 y de la
//      sesión, para que además sólo escriba donde la lista de acceso se lo concede (`permitir_restringido`). Medido en
//      Windows 10 19045 (docs/76, [z]): con integridad baja el proceso NO arranca (0xC0000142). No usar tal cual.
//
// 5. docs/80, opcional (`contenedor`): el proceso corre además dentro de un AppContainer sin capacidades. Entonces
//    tampoco LEE lo del usuario (sólo lo que se le concede y lo que Windows deja leer a todas las aplicaciones: el
//    sistema) y NO tiene red (ni 127.0.0.1 ni la red local; medido en docs/80 §2). Un AppContainer ya corre a integridad
//    baja: las etiquetas siguen haciendo falta, y además un permiso para su SID (`conceder_contenedor`).
//
// Qué NO es (sin contenedor). No confina la lectura ni la red: el proceso lee lo que lee el usuario y puede abrir conexiones. En
// volúmenes sin listas de acceso (FAT, exFAT) la integridad no protege nada.
//
// Interruptor. `Confinamiento::activa` nace apagada: apagada, `lanzar` hace lo mismo que la interfaz hacía antes
// (CreateProcessW, sólo sus tuberías, un Job sin límites, cierre del Job al vencer el plazo). Encendida, si alguna
// pieza del confinamiento no se puede poner, NO se ejecuta la orden (falla cerrado).
//
// Cabecera sola, C++20, sólo Windows; enlazar con advapi32.
#pragma once
#ifndef _WIN32
#include "posix/confinamiento.hpp"  // docs/116: fuera de Windows, la misma cara y todo falla cerrado
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <aclapi.h>
#include <sddl.h>
#include <userenv.h>  // docs/80: AppContainer (enlazar con userenv)

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace confin {

// ----------------------------------------------------------------------------- niveles de integridad
enum class Nivel { error, sin_etiqueta, bajo, medio, alto, sistema, otro };
inline const char* nombre(Nivel n) {
    switch (n) {
        case Nivel::error: return "error";
        case Nivel::sin_etiqueta: return "sin etiqueta (cuenta como medio)";
        case Nivel::bajo: return "bajo";
        case Nivel::medio: return "medio";
        case Nivel::alto: return "alto";
        case Nivel::sistema: return "sistema";
        default: return "otro";
    }
}
inline Nivel nivel_de_rid(DWORD rid) {
    if (rid >= 0x4000) return Nivel::sistema;
    if (rid >= 0x3000) return Nivel::alto;
    if (rid >= 0x2000) return Nivel::medio;
    if (rid >= 0x1000) return Nivel::bajo;
    return Nivel::otro;  // «no fiable» (0)
}
// nivel del token de un proceso (por defecto, el propio)
inline Nivel nivel_del_proceso(HANDLE proceso = GetCurrentProcess()) {
    HANDLE t = nullptr;
    if (!OpenProcessToken(proceso, TOKEN_QUERY, &t)) return Nivel::error;
    BYTE buf[sizeof(TOKEN_MANDATORY_LABEL) + SECURITY_MAX_SID_SIZE];
    DWORD n = 0;
    Nivel r = Nivel::error;
    if (GetTokenInformation(t, TokenIntegrityLevel, buf, sizeof buf, &n)) {
        PSID sid = reinterpret_cast<TOKEN_MANDATORY_LABEL*>(buf)->Label.Sid;
        r = nivel_de_rid(*GetSidSubAuthority(sid, static_cast<DWORD>(*GetSidSubAuthorityCount(sid) - 1)));
    }
    CloseHandle(t);
    return r;
}
// etiqueta obligatoria de un archivo o carpeta
inline Nivel nivel_de(const std::wstring& ruta, DWORD* err = nullptr) {
    PACL sacl = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    const DWORD e = GetNamedSecurityInfoW(ruta.c_str(), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, &sacl, &sd);
    if (err) *err = e;
    if (e != ERROR_SUCCESS) return Nivel::error;
    Nivel n = Nivel::sin_etiqueta;
    if (sacl)
        for (WORD i = 0; i < sacl->AceCount; ++i) {
            void* ace = nullptr;
            if (!GetAce(sacl, i, &ace)) continue;
            if (static_cast<ACE_HEADER*>(ace)->AceType != SYSTEM_MANDATORY_LABEL_ACE_TYPE) continue;
            PSID sid = &static_cast<SYSTEM_MANDATORY_LABEL_ACE*>(ace)->SidStart;
            n = nivel_de_rid(*GetSidSubAuthority(sid, static_cast<DWORD>(*GetSidSubAuthorityCount(sid) - 1)));
        }
    if (sd) LocalFree(sd);
    return n;
}

// ----------------------------------------------------------------------------- recorrer una carpeta sin salir de ella
struct Entrada {
    std::wstring ruta;
    bool carpeta = false;
};
// todo lo que cuelga de `raiz` (sin incluirla). NO sigue puntos de reanálisis (uniones, enlaces simbólicos): si
// encuentra uno, devuelve false y deja su ruta en `enlace`. También devuelve false si pasa de `tope` entradas.
inline bool listar_arbol(const std::wstring& raiz, std::vector<Entrada>& v, std::wstring& enlace, size_t tope = 200000) {
    std::vector<std::wstring> pendientes{raiz};
    while (!pendientes.empty()) {
        const std::wstring d = std::move(pendientes.back());
        pendientes.pop_back();
        WIN32_FIND_DATAW fd;
        HANDLE h = FindFirstFileExW((d + L"\\*").c_str(), FindExInfoBasic, &fd, FindExSearchNameMatch, nullptr, 0);
        if (h == INVALID_HANDLE_VALUE) continue;
        do {
            if (!wcscmp(fd.cFileName, L".") || !wcscmp(fd.cFileName, L"..")) continue;
            const std::wstring r = d + L"\\" + fd.cFileName;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
                enlace = r;
                FindClose(h);
                return false;
            }
            const bool carpeta = (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
            v.push_back({r, carpeta});
            if (v.size() > tope) {
                enlace = L"(más de " + std::to_wstring(tope) + L" entradas)";
                FindClose(h);
                return false;
            }
            if (carpeta) pendientes.push_back(r);
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    return true;
}
inline std::string a_utf8(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}
inline std::wstring a_ancho(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}
// la carpeta que se va a etiquetar tiene que ser una carpeta de verdad, con ruta completa y a 3 niveles o más de la
// raíz de la unidad (nunca C:\, C:\Users ni el perfil entero)
inline bool carpeta_etiquetable(const std::wstring& c, std::string& error) {
    if (c.size() < 4 || c[1] != L':' || (c[2] != L'\\' && c[2] != L'/')) { error = "la ruta no es completa (X:\\…)"; return false; }
    int niveles = 0;
    for (size_t i = 3; i < c.size(); ++i)
        if ((c[i] == L'\\' || c[i] == L'/') && i + 1 < c.size()) ++niveles;
    if (niveles < 2) { error = "la carpeta está demasiado cerca de la raíz de la unidad"; return false; }
    const DWORD a = GetFileAttributesW(c.c_str());
    if (a == INVALID_FILE_ATTRIBUTES || !(a & FILE_ATTRIBUTE_DIRECTORY)) { error = "no existe o no es una carpeta"; return false; }
    if (a & FILE_ATTRIBUTE_REPARSE_POINT) { error = "es una unión o un enlace, no una carpeta propia"; return false; }
    return true;
}
// pone (baja = true) o quita la etiqueta de integridad baja de UN objeto
inline DWORD poner_etiqueta(const std::wstring& ruta, bool carpeta, bool baja) {
    if (baja) {
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(carpeta ? L"S:(ML;OICI;NW;;;LW)" : L"S:(ML;;NW;;;LW)", SDDL_REVISION_1, &sd, nullptr))
            return GetLastError();
        BOOL hay = FALSE, defecto = FALSE;
        PACL sacl = nullptr;
        GetSecurityDescriptorSacl(sd, &hay, &sacl, &defecto);
        const DWORD e = SetNamedSecurityInfoW(const_cast<LPWSTR>(ruta.c_str()), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, sacl);
        LocalFree(sd);
        return e;
    }
    ACL vacia;
    if (!InitializeAcl(&vacia, sizeof vacia, ACL_REVISION)) return GetLastError();
    return SetNamedSecurityInfoW(const_cast<LPWSTR>(ruta.c_str()), SE_FILE_OBJECT, LABEL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, &vacia);
}
// Etiqueta `carpeta` y todo lo que contiene como de integridad baja (heredable: lo que se cree dentro nace bajo).
// No toca nada fuera: se niega si dentro hay una unión o un enlace (su destino podría estar fuera).
// `objetos` = cuántos objetos quedaron etiquetados.
inline bool etiquetar_baja(const std::wstring& carpeta, std::string& error, size_t* objetos = nullptr) {
    if (!carpeta_etiquetable(carpeta, error)) return false;
    std::vector<Entrada> v;
    std::wstring enlace;
    if (!listar_arbol(carpeta, v, enlace)) { error = "no se etiqueta: dentro hay un enlace o unión, o demasiadas entradas: " + a_utf8(enlace); return false; }
    if (const DWORD e = poner_etiqueta(carpeta, true, true)) { error = "no se pudo etiquetar la carpeta (error " + std::to_string(e) + ")"; return false; }
    size_t n = 1;
    for (const auto& x : v) {  // la herencia suele bastar; lo que no la haya recibido se etiqueta a mano
        if (nivel_de(x.ruta) != Nivel::bajo)
            if (const DWORD e = poner_etiqueta(x.ruta, x.carpeta, true)) { error = "no se pudo etiquetar " + a_utf8(x.ruta) + " (error " + std::to_string(e) + ")"; return false; }
        if (nivel_de(x.ruta) != Nivel::bajo) { error = "quedó sin etiqueta baja: " + a_utf8(x.ruta); return false; }
        ++n;
    }
    if (nivel_de(carpeta) != Nivel::bajo) { error = "la carpeta no quedó con etiqueta baja"; return false; }
    if (objetos) *objetos = n;
    return true;
}
// Devuelve `carpeta` y su contenido al nivel por defecto (medio): quita las etiquetas bajas. Tampoco sigue enlaces.
inline bool quitar_etiqueta(const std::wstring& carpeta, std::string& error, size_t* objetos = nullptr) {
    if (!carpeta_etiquetable(carpeta, error)) return false;
    std::vector<Entrada> v;
    std::wstring enlace;
    if (!listar_arbol(carpeta, v, enlace)) { error = "no se toca: dentro hay un enlace o unión, o demasiadas entradas: " + a_utf8(enlace); return false; }
    if (const DWORD e = poner_etiqueta(carpeta, true, false)) { error = "no se pudo quitar la etiqueta de la carpeta (error " + std::to_string(e) + ")"; return false; }
    size_t n = 1;
    for (const auto& x : v) {
        if (nivel_de(x.ruta) == Nivel::bajo)
            if (const DWORD e = poner_etiqueta(x.ruta, x.carpeta, false)) { error = "no se pudo quitar la etiqueta de " + a_utf8(x.ruta) + " (error " + std::to_string(e) + ")"; return false; }
        if (nivel_de(x.ruta) == Nivel::bajo) { error = "sigue con etiqueta baja: " + a_utf8(x.ruta); return false; }
        ++n;
    }
    if (nivel_de(carpeta) == Nivel::bajo) { error = "la carpeta sigue con etiqueta baja"; return false; }
    if (objetos) *objetos = n;
    return true;
}
// Segunda capa: concede (o retira) al SID «restringido» S-1-5-12 permiso de modificar en `carpeta`, heredable. Sólo
// hace falta con `solo_escribe_marcado`. Mismo cuidado: nada si dentro hay enlaces.
inline bool permitir_restringido(const std::wstring& carpeta, bool conceder, std::string& error) {
    if (!carpeta_etiquetable(carpeta, error)) return false;
    std::vector<Entrada> v;
    std::wstring enlace;
    if (!listar_arbol(carpeta, v, enlace)) { error = "no se toca: dentro hay un enlace o unión, o demasiadas entradas: " + a_utf8(enlace); return false; }
    BYTE sid[SECURITY_MAX_SID_SIZE];
    DWORD t = sizeof sid;
    if (!CreateWellKnownSid(WinRestrictedCodeSid, nullptr, sid, &t)) { error = "CreateWellKnownSid (error " + std::to_string(GetLastError()) + ")"; return false; }
    PACL vieja = nullptr, nueva = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    DWORD e = GetNamedSecurityInfoW(carpeta.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &vieja, nullptr, &sd);
    if (e != ERROR_SUCCESS) { error = "no se pudo leer la lista de acceso (error " + std::to_string(e) + ")"; return false; }
    EXPLICIT_ACCESSW ea{};
    ea.grfAccessPermissions = FILE_GENERIC_READ | FILE_GENERIC_WRITE | FILE_GENERIC_EXECUTE | DELETE | FILE_DELETE_CHILD;
    ea.grfAccessMode = conceder ? GRANT_ACCESS : REVOKE_ACCESS;
    ea.grfInheritance = SUB_CONTAINERS_AND_OBJECTS_INHERIT;
    ea.Trustee.TrusteeForm = TRUSTEE_IS_SID;
    ea.Trustee.TrusteeType = TRUSTEE_IS_WELL_KNOWN_GROUP;
    ea.Trustee.ptstrName = reinterpret_cast<LPWSTR>(sid);
    e = SetEntriesInAclW(1, &ea, vieja, &nueva);
    if (e == ERROR_SUCCESS) e = SetNamedSecurityInfoW(const_cast<LPWSTR>(carpeta.c_str()), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, nueva, nullptr);
    if (nueva) LocalFree(nueva);
    if (sd) LocalFree(sd);
    if (e != ERROR_SUCCESS) { error = "no se pudo cambiar la lista de acceso (error " + std::to_string(e) + ")"; return false; }
    return true;
}

// ----------------------------------------------------------------------------- la orden
struct Confinamiento {
    bool activa = false;                 // apagada: lanza como siempre
    bool quitar_privilegios = true;      // CreateRestrictedToken(DISABLE_MAX_PRIVILEGE) y administradores sólo para denegar
    bool solo_escribe_marcado = false;   // segunda capa: token restringido para escribir (S-1-5-12); ver permitir_restringido
    unsigned max_procesos = 32;          // procesos vivos a la vez en el árbol; 0 = sin tope
    unsigned long long max_memoria = 1ull << 30;  // memoria confirmada de todo el árbol, en bytes; 0 = sin tope
    bool limitar_interfaz = true;        // sin portapapeles, sin ajustes del sistema, sin cerrar sesión, sin otros escritorios
    std::chrono::milliseconds plazo{std::chrono::minutes(2)};
    size_t tope_bytes = 8u << 20;        // lo que se guarda de cada salida (se sigue leyendo para no bloquear al hijo)
    bool error_aparte = false;           // true: la salida de error va en su propia tubería
    std::wstring carpeta;                // directorio de trabajo (vacío: el del proceso)
    std::wstring temporales;             // si no está vacía, TEMP y TMP del hijo (debe estar dentro del espacio etiquetado)
    std::vector<std::pair<std::wstring, std::wstring>> entorno;  // variables de entorno que se añaden o sustituyen
    PSID contenedor = nullptr;           // docs/80: SID de un AppContainer (perfil_contenedor); con él, sin lectura del usuario ni red
    // docs/83 (todo apagado por defecto):
    HANDLE job_padre = nullptr;          // si no es nulo, el proceso entra primero aquí (Jobs anidados): así se sabe que es del agente
    bool red = false;                    // sólo con contenedor: capacidad internetClient (S-1-15-3-1). 127.0.0.1 sigue cerrado
    bool entorno_minimo = false;         // el hijo recibe sólo las variables de ENTORNO_PERMITIDO (no hereda claves ni fichas)
    // docs/94 (conectores): si no está vacía, lo que el hijo lee por su entrada estándar; se escribe entera ANTES de que
    // arranque (el proceso está suspendido) y luego se cierra: el hijo ve fin de archivo. Como mucho 60 KB. Vacía: NUL.
    std::string entrada;
};
// docs/83: las variables que necesitan Windows y PowerShell; ninguna lleva secretos. Lo demás (p. ej. GITHUB_TOKEN,
// OPENAI_API_KEY, contraseñas en variables) no pasa al hijo con `entorno_minimo`.
inline bool variable_permitida(const std::wstring& nombre) {
    static const wchar_t* const P[] = {L"ALLUSERSPROFILE", L"APPDATA", L"CommonProgramFiles", L"CommonProgramFiles(x86)", L"CommonProgramW6432", L"COMPUTERNAME",
                                       L"ComSpec", L"DriverData", L"HOMEDRIVE", L"HOMEPATH", L"LOCALAPPDATA", L"NUMBER_OF_PROCESSORS", L"OS", L"Path", L"PATHEXT",
                                       L"PROCESSOR_ARCHITECTURE", L"PROCESSOR_IDENTIFIER", L"PROCESSOR_LEVEL", L"PROCESSOR_REVISION", L"ProgramData", L"ProgramFiles",
                                       L"ProgramFiles(x86)", L"ProgramW6432", L"PSModulePath", L"PUBLIC", L"SystemDrive", L"SystemRoot", L"TEMP", L"TMP", L"USERDOMAIN",
                                       L"USERNAME", L"USERPROFILE", L"windir"};
    for (const wchar_t* p : P)
        if (CompareStringOrdinal(nombre.c_str(), -1, p, -1, TRUE) == CSTR_EQUAL) return true;
    return false;
}
// docs/80: el perfil del AppContainer de Quetzal (se crea la primera vez; no pide administrador). Liberar con FreeSid.
inline PSID perfil_contenedor(const wchar_t* nombre, std::string& error) {
    PSID sid = nullptr;
    HRESULT h = CreateAppContainerProfile(nombre, L"Quetzal (agente)", L"Comandos del agente de Quetzal: sin red y sin leer los archivos del usuario", nullptr, 0, &sid);
    if (h == HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS)) h = DeriveAppContainerSidFromAppContainerName(nombre, &sid);
    if (FAILED(h)) { error = "no se pudo crear el perfil del contenedor (0x" + std::to_string(static_cast<unsigned long>(h)) + ")"; return nullptr; }
    return sid;
}
// concede (o retira) al contenedor todo el acceso a una carpeta y lo que contiene (heredable). Para la carpeta de trabajo.
// docs/94: cceso = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE para que un conector lea y ejecute su carpeta sin poder cambiarla.
inline bool conceder_contenedor(const std::wstring& carpeta, PSID sid, bool conceder, std::string& error, DWORD acceso = FILE_ALL_ACCESS) {
    PACL vieja = nullptr, nueva = nullptr;
    PSECURITY_DESCRIPTOR sd = nullptr;
    DWORD e = GetNamedSecurityInfoW(carpeta.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &vieja, nullptr, &sd);
    if (e) { error = "no se pudo leer la lista de acceso (error " + std::to_string(e) + ")"; return false; }
    EXPLICIT_ACCESSW ea{};
    ea.grfAccessPermissions = acceso;
    ea.grfAccessMode = conceder ? GRANT_ACCESS : REVOKE_ACCESS;
    ea.grfInheritance = SUB_CONTAINERS_AND_OBJECTS_INHERIT;
    ea.Trustee.TrusteeForm = TRUSTEE_IS_SID, ea.Trustee.TrusteeType = TRUSTEE_IS_WELL_KNOWN_GROUP, ea.Trustee.ptstrName = static_cast<LPWSTR>(sid);
    e = SetEntriesInAclW(1, &ea, vieja, &nueva);
    if (!e) e = SetNamedSecurityInfoW(const_cast<LPWSTR>(carpeta.c_str()), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, nueva, nullptr);
    if (nueva) LocalFree(nueva);
    LocalFree(sd);
    if (e) { error = "no se pudo cambiar la lista de acceso (error " + std::to_string(e) + ")"; return false; }
    return true;
}
struct Resultado {
    bool arranco = false;
    std::string donde;                   // si no arrancó: el paso que falló
    DWORD error = 0;                     // y su GetLastError
    bool confinado = false;              // corrió a integridad baja y con los límites del Job
    DWORD pid = 0;
    int codigo = -1;
    bool agotado = false;                // se cortó por plazo
    std::string salida, salida_error;
    unsigned long long bytes_salida = 0, bytes_error = 0;  // lo producido, aunque no se guardara todo
    bool recortada = false;
    double ms = 0;
    unsigned procesos_total = 0;         // procesos que llegó a haber en el árbol
    unsigned vivos_al_plazo = 0;         // procesos que se cerraron por el plazo
    unsigned vivos_al_final = 0;         // procesos que seguían vivos al terminar la orden (confinado: se cierran)
    unsigned long long pico_memoria = 0; // pico de memoria confirmada del árbol (sólo con tope de memoria)
    std::vector<std::string> quedaban;   // programas que seguían vivos al plazo o al acabar la orden (p. ej. «ping.exe»)
    std::vector<std::string> avisos;
};
struct Proceso {
    HANDLE proceso = nullptr, job = nullptr, lee = nullptr, lee_error = nullptr;
    DWORD pid = 0;
    bool confinado = false;
    std::chrono::steady_clock::time_point t0{};
    void soltar() {
        for (HANDLE* h : {&proceso, &lee, &lee_error, &job})  // el Job al final: confinado, cerrar el Job cierra lo que quede
            if (*h) CloseHandle(*h), *h = nullptr;
    }
};

// token primario: copia del propio, sin privilegios, a integridad baja (y, si se pide, restringido para escribir)
inline HANDLE token_confinado(const Confinamiento& c, std::string& donde, DWORD& err) {
    HANDLE propio = nullptr, restr = nullptr, primario = nullptr;
    auto falla = [&](const char* d) {
        donde = d, err = GetLastError();
        if (propio) CloseHandle(propio);
        if (restr) CloseHandle(restr);
        if (primario) CloseHandle(primario);
        return static_cast<HANDLE>(nullptr);
    };
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_DUPLICATE | TOKEN_QUERY | TOKEN_ASSIGN_PRIMARY | TOKEN_ADJUST_DEFAULT, &propio)) return falla("OpenProcessToken");
    HANDLE base = propio;
    if (c.quitar_privilegios || c.solo_escribe_marcado) {
        BYTE admin[SECURITY_MAX_SID_SIZE], rest[SECURITY_MAX_SID_SIZE];
        DWORD ta = sizeof admin, tr = sizeof rest;
        SID_AND_ATTRIBUTES quitar[1]{}, restringir[2]{};
        DWORD nq = 0, nr = 0;
        std::vector<BYTE> grupos;
        if (c.quitar_privilegios && CreateWellKnownSid(WinBuiltinAdministratorsSid, nullptr, admin, &ta)) quitar[0].Sid = admin, nq = 1;
        if (c.solo_escribe_marcado) {
            if (!CreateWellKnownSid(WinRestrictedCodeSid, nullptr, rest, &tr)) return falla("CreateWellKnownSid");
            restringir[nr++].Sid = rest;
            // el SID de la sesión: sin él el proceso no puede usar su estación de ventanas ni su escritorio y no arranca
            DWORD n = 0;
            GetTokenInformation(propio, TokenGroups, nullptr, 0, &n);
            grupos.resize(n);
            if (n && GetTokenInformation(propio, TokenGroups, grupos.data(), n, &n)) {
                auto* g = reinterpret_cast<TOKEN_GROUPS*>(grupos.data());
                for (DWORD i = 0; i < g->GroupCount; ++i)
                    if ((g->Groups[i].Attributes & SE_GROUP_LOGON_ID) == SE_GROUP_LOGON_ID) { restringir[nr++].Sid = g->Groups[i].Sid; break; }
            }
        }
        const DWORD banderas = (c.quitar_privilegios ? DISABLE_MAX_PRIVILEGE : 0) | (c.solo_escribe_marcado ? WRITE_RESTRICTED : 0);
        if (!CreateRestrictedToken(propio, banderas, nq, nq ? quitar : nullptr, 0, nullptr, nr, nr ? restringir : nullptr, &restr)) return falla("CreateRestrictedToken");
        base = restr;
    }
    if (!DuplicateTokenEx(base, MAXIMUM_ALLOWED, nullptr, SecurityImpersonation, TokenPrimary, &primario)) return falla("DuplicateTokenEx");
    BYTE bajo[SECURITY_MAX_SID_SIZE];
    DWORD tb = sizeof bajo;
    if (!CreateWellKnownSid(WinLowLabelSid, nullptr, bajo, &tb)) return falla("CreateWellKnownSid");
    TOKEN_MANDATORY_LABEL tml{};
    tml.Label.Attributes = SE_GROUP_INTEGRITY;
    tml.Label.Sid = bajo;
    if (!SetTokenInformation(primario, TokenIntegrityLevel, &tml, sizeof tml + GetLengthSid(bajo))) return falla("SetTokenInformation(TokenIntegrityLevel)");
    CloseHandle(propio);
    if (restr) CloseHandle(restr);
    return primario;
}
// bloque de entorno del hijo: el propio con lo que se añade o sustituye (vacío si no hay cambios: hereda el propio)
inline std::vector<wchar_t> bloque_entorno(const Confinamiento& c) {
    auto extra = c.entorno;
    if (!c.temporales.empty()) extra.emplace_back(L"TEMP", c.temporales), extra.emplace_back(L"TMP", c.temporales);
    if (extra.empty() && !c.entorno_minimo) return {};
    std::vector<std::wstring> v;
    if (LPWCH e = GetEnvironmentStringsW()) {
        for (const wchar_t* q = e; *q; q += wcslen(q) + 1) {
            const std::wstring s(q);
            const size_t eq = s.find(L'=', 1);
            // docs/83: con entorno mínimo pasan sólo las permitidas (y las «=C:=…» del directorio de cada unidad)
            if (c.entorno_minimo && !(s[0] == L'=' || (eq != std::wstring::npos && variable_permitida(s.substr(0, eq))))) continue;
            v.push_back(s);
        }
        FreeEnvironmentStringsW(e);
    }
    for (const auto& [n, valor] : extra) {
        bool puesto = false;
        for (auto& s : v) {
            const size_t eq = s.find(L'=', 1);
            if (eq == n.size() && CompareStringOrdinal(s.c_str(), static_cast<int>(eq), n.c_str(), static_cast<int>(n.size()), TRUE) == CSTR_EQUAL) { s = n + L"=" + valor, puesto = true; break; }
        }
        if (!puesto) v.push_back(n + L"=" + valor);
    }
    std::stable_sort(v.begin(), v.end(), [](const std::wstring& a, const std::wstring& b) {
        const bool ea = !a.empty() && a[0] == L'=', eb = !b.empty() && b[0] == L'=';
        if (ea != eb) return ea;  // las «=C:=…» van primero, en su orden
        if (ea) return false;
        return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
    });
    std::vector<wchar_t> b;
    for (const auto& s : v) b.insert(b.end(), s.begin(), s.end()), b.push_back(0);
    b.push_back(0);
    return b;
}

// Arranca la orden. Devuelve false si no arrancó (r.donde y r.error dicen por qué). No espera.
inline bool arrancar(const std::wstring& linea, const Confinamiento& c, Proceso& p, Resultado& r) {
    auto falla = [&](const char* d, DWORD e) { r.arranco = false, r.donde = d, r.error = e; return false; };
    HANDLE token = nullptr;
    const bool en_contenedor = c.activa && c.contenedor;  // docs/80: el AppContainer ya da integridad baja; no hace falta token propio
    if (c.activa && !en_contenedor) {
        token = token_confinado(c, r.donde, r.error);
        if (!token) return false;
    }
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr, rd2 = nullptr, wr2 = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) {
        const DWORD e = GetLastError();
        if (token) CloseHandle(token);
        return falla("CreatePipe", e);
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    if (c.error_aparte) {
        if (!CreatePipe(&rd2, &wr2, &sa, 0)) {
            const DWORD e = GetLastError();
            CloseHandle(rd), CloseHandle(wr);
            if (token) CloseHandle(token);
            return falla("CreatePipe", e);
        }
        SetHandleInformation(rd2, HANDLE_FLAG_INHERIT, 0);
    }
    if (c.entrada.size() > 60000) {
        CloseHandle(rd), CloseHandle(wr);
        if (rd2) CloseHandle(rd2), CloseHandle(wr2);
        if (token) CloseHandle(token);
        return falla("entrada de más de 60 KB", ERROR_INVALID_PARAMETER);
    }
    HANDLE ent_rd = nullptr, ent_wr = nullptr;  // docs/94
    if (!c.entrada.empty()) {
        if (!CreatePipe(&ent_rd, &ent_wr, &sa, static_cast<DWORD>(c.entrada.size() + 65536))) {
            const DWORD e = GetLastError();
            CloseHandle(rd), CloseHandle(wr);
            if (rd2) CloseHandle(rd2), CloseHandle(wr2);
            if (token) CloseHandle(token);
            return falla("CreatePipe(entrada)", e);
        }
        SetHandleInformation(ent_wr, HANDLE_FLAG_INHERIT, 0);
    }
    HANDLE nul = ent_rd ? INVALID_HANDLE_VALUE : CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    HANDLE heredar[3];
    DWORD nh = 0;
    heredar[nh++] = wr;
    if (wr2) heredar[nh++] = wr2;
    if (nul != INVALID_HANDLE_VALUE) heredar[nh++] = nul;
    if (ent_rd) heredar[nh++] = ent_rd;  // docs/94 (en lugar de NUL)
    SIZE_T tam = 0;
    InitializeProcThreadAttributeList(nullptr, 2, 0, &tam);
    std::vector<char> lista(tam);
    auto* atr = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(lista.data());
    InitializeProcThreadAttributeList(atr, 2, 0, &tam);
    UpdateProcThreadAttribute(atr, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, heredar, nh * sizeof(HANDLE), nullptr, nullptr);
    SECURITY_CAPABILITIES capacidades{};  // sin ninguna capacidad: ni red, ni bibliotecas del usuario
    BYTE sid_red[SECURITY_MAX_SID_SIZE];
    SID_AND_ATTRIBUTES cap_red{};
    if (en_contenedor) {
        capacidades.AppContainerSid = c.contenedor;
        if (c.red) {  // docs/83: internetClient; el aislamiento de 127.0.0.1 de los AppContainer sigue en pie
            DWORD tr = sizeof sid_red;
            if (!CreateWellKnownSid(WinCapabilityInternetClientSid, nullptr, sid_red, &tr)) {
                const DWORD e = GetLastError();
                DeleteProcThreadAttributeList(atr);
                CloseHandle(rd), CloseHandle(wr);
                if (rd2) CloseHandle(rd2), CloseHandle(wr2);
                if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
                if (ent_rd) CloseHandle(ent_rd), CloseHandle(ent_wr);  // docs/94
                return falla("CreateWellKnownSid(internetClient)", e);
            }
            cap_red.Sid = sid_red, cap_red.Attributes = SE_GROUP_ENABLED;
            capacidades.Capabilities = &cap_red, capacidades.CapabilityCount = 1;
        }
        if (!UpdateProcThreadAttribute(atr, 0, PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, &capacidades, sizeof capacidades, nullptr, nullptr)) {
            const DWORD e = GetLastError();
            DeleteProcThreadAttributeList(atr);
            CloseHandle(rd), CloseHandle(wr);
            if (rd2) CloseHandle(rd2), CloseHandle(wr2);
            if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
                if (ent_rd) CloseHandle(ent_rd), CloseHandle(ent_wr);  // docs/94
            return falla("UpdateProcThreadAttribute(contenedor)", e);
        }
    }
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.StartupInfo.wShowWindow = SW_HIDE;
    si.StartupInfo.hStdInput = ent_rd ? ent_rd : nul != INVALID_HANDLE_VALUE ? nul : nullptr;
    si.StartupInfo.hStdOutput = wr;
    si.StartupInfo.hStdError = wr2 ? wr2 : wr;
    si.lpAttributeList = atr;
    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> cl(linea.begin(), linea.end());
    cl.push_back(0);
    std::vector<wchar_t> entorno = bloque_entorno(c);
    const DWORD banderas = CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT | (entorno.empty() ? 0 : CREATE_UNICODE_ENVIRONMENT);
    const wchar_t* cwd = c.carpeta.empty() ? nullptr : c.carpeta.c_str();
    void* env = entorno.empty() ? nullptr : entorno.data();
    const BOOL ok = token ? CreateProcessAsUserW(token, nullptr, cl.data(), nullptr, nullptr, TRUE, banderas, env, cwd, &si.StartupInfo, &pi)
                          : CreateProcessW(nullptr, cl.data(), nullptr, nullptr, TRUE, banderas, env, cwd, &si.StartupInfo, &pi);
    const DWORD e_crear = GetLastError();
    DeleteProcThreadAttributeList(atr);
    CloseHandle(wr);
    if (wr2) CloseHandle(wr2);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (ent_rd) CloseHandle(ent_rd);
    if (token) CloseHandle(token);
    if (ok && ent_wr) {  // docs/94: la entrada entera mientras el hijo sigue suspendido; luego fin de archivo
        DWORD escrito = 0;
        const BOOL bien = WriteFile(ent_wr, c.entrada.data(), static_cast<DWORD>(c.entrada.size()), &escrito, nullptr) && escrito == c.entrada.size();
        CloseHandle(ent_wr), ent_wr = nullptr;
        if (!bien) {
            TerminateProcess(pi.hProcess, 1);
            CloseHandle(pi.hThread), CloseHandle(pi.hProcess), CloseHandle(rd);
            if (rd2) CloseHandle(rd2);
            return falla("WriteFile(entrada)", GetLastError());
        }
    }
    if (ent_wr) CloseHandle(ent_wr);
    if (!ok) {
        CloseHandle(rd);
        if (rd2) CloseHandle(rd2);
        return falla(token ? "CreateProcessAsUserW" : "CreateProcessW", e_crear);
    }
    auto abortar = [&](const char* d) {  // confinado y sin poder poner un límite: no se ejecuta
        const DWORD e = GetLastError();
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread), CloseHandle(pi.hProcess), CloseHandle(rd);
        if (rd2) CloseHandle(rd2);
        if (p.job) CloseHandle(p.job), p.job = nullptr;
        return falla(d, e);
    };
    // docs/83: primero en el Job padre (el de todos los procesos del agente); el suyo queda anidado dentro
    if (c.job_padre && !AssignProcessToJobObject(c.job_padre, pi.hProcess)) return abortar("AssignProcessToJobObject(padre)");
    p.job = CreateJobObjectW(nullptr, nullptr);
    if (c.activa) {
        if (!p.job) return abortar("CreateJobObjectW");
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
        if (c.max_procesos) li.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS, li.BasicLimitInformation.ActiveProcessLimit = c.max_procesos;
        if (c.max_memoria) li.BasicLimitInformation.LimitFlags |= JOB_OBJECT_LIMIT_JOB_MEMORY, li.JobMemoryLimit = static_cast<SIZE_T>(c.max_memoria);
        if (!SetInformationJobObject(p.job, JobObjectExtendedLimitInformation, &li, sizeof li)) return abortar("SetInformationJobObject(límites)");
        if (c.limitar_interfaz) {
            JOBOBJECT_BASIC_UI_RESTRICTIONS ui{};
            ui.UIRestrictionsClass = JOB_OBJECT_UILIMIT_DESKTOP | JOB_OBJECT_UILIMIT_DISPLAYSETTINGS | JOB_OBJECT_UILIMIT_EXITWINDOWS | JOB_OBJECT_UILIMIT_GLOBALATOMS |
                                     JOB_OBJECT_UILIMIT_HANDLES | JOB_OBJECT_UILIMIT_READCLIPBOARD | JOB_OBJECT_UILIMIT_WRITECLIPBOARD | JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS;
            if (!SetInformationJobObject(p.job, JobObjectBasicUIRestrictions, &ui, sizeof ui)) return abortar("SetInformationJobObject(interfaz)");
        }
        if (!AssignProcessToJobObject(p.job, pi.hProcess)) return abortar("AssignProcessToJobObject");
    } else if (p.job) {
        AssignProcessToJobObject(p.job, pi.hProcess);
    }
    p.t0 = std::chrono::steady_clock::now();
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    p.proceso = pi.hProcess, p.pid = pi.dwProcessId, p.lee = rd, p.lee_error = rd2, p.confinado = c.activa;
    r.arranco = true, r.confinado = c.activa, r.pid = pi.dwProcessId;
    return true;
}
inline unsigned vivos_en(HANDLE job) {
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION a{};
    return job && QueryInformationJobObject(job, JobObjectBasicAccountingInformation, &a, sizeof a, nullptr) ? a.ActiveProcesses : 0;
}
// nombres de los programas vivos en el Job (hasta 256)
inline std::vector<std::string> programas_en(HANDLE job) {
    std::vector<std::string> v;
    if (!job) return v;
    std::vector<char> buf(sizeof(JOBOBJECT_BASIC_PROCESS_ID_LIST) + 256 * sizeof(ULONG_PTR));
    auto* l = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST*>(buf.data());
    if (!QueryInformationJobObject(job, JobObjectBasicProcessIdList, l, static_cast<DWORD>(buf.size()), nullptr) && GetLastError() != ERROR_MORE_DATA) return v;
    for (DWORD i = 0; i < l->NumberOfProcessIdsInList && i < 256; ++i) {
        HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(l->ProcessIdList[i]));
        if (!h) continue;
        wchar_t b[MAX_PATH * 2];
        DWORD n = MAX_PATH * 2;
        if (QueryFullProcessImageNameW(h, 0, b, &n)) {
            const std::wstring w(b, n);
            const size_t k = w.find_last_of(L"\\/");
            v.push_back(a_utf8(k == std::wstring::npos ? w : w.substr(k + 1)));
        }
        CloseHandle(h);
    }
    return v;
}
// Espera a que termine (o venza el plazo), leyendo las tuberías sin bloquearse.
inline void esperar(Proceso& p, const Confinamiento& c, Resultado& r) {
    char buf[8192];
    auto leer = [&](HANDLE h, std::string& a, unsigned long long& total) {
        DWORD hay = 0, n = 0;
        if (!h || !PeekNamedPipe(h, nullptr, 0, nullptr, &hay, nullptr) || !hay) return false;
        if (!ReadFile(h, buf, std::min<DWORD>(hay, sizeof buf), &n, nullptr) || !n) return false;
        total += n;
        if (a.size() < c.tope_bytes) a.append(buf, std::min<size_t>(n, c.tope_bytes - a.size()));
        if (total > a.size()) r.recortada = true;
        return true;
    };
    for (bool termino = false;;) {
        bool algo = leer(p.lee, r.salida, r.bytes_salida);
        algo = leer(p.lee_error, r.salida_error, r.bytes_error) || algo;
        if (algo) continue;
        if (termino) break;
        if (WaitForSingleObject(p.proceso, 30) == WAIT_OBJECT_0) { termino = true; continue; }  // una vuelta más para vaciar las tuberías
        if (std::chrono::steady_clock::now() - p.t0 > c.plazo) {
            r.agotado = true;
            r.vivos_al_plazo = vivos_en(p.job);
            r.quedaban = programas_en(p.job);
            if (p.job) TerminateJobObject(p.job, 1);
            else TerminateProcess(p.proceso, 1);
            WaitForSingleObject(p.proceso, 5000);
            termino = true;
        }
    }
    DWORD cod = 0;
    GetExitCodeProcess(p.proceso, &cod);
    r.codigo = static_cast<int>(cod);
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p.t0).count();
    if (p.job) {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION a{};
        if (QueryInformationJobObject(p.job, JobObjectBasicAccountingInformation, &a, sizeof a, nullptr)) r.procesos_total = a.TotalProcesses, r.vivos_al_final = a.ActiveProcesses;
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        if (QueryInformationJobObject(p.job, JobObjectExtendedLimitInformation, &li, sizeof li, nullptr)) r.pico_memoria = li.PeakJobMemoryUsed;
        if (r.vivos_al_final && !r.agotado) r.quedaban = programas_en(p.job);
        if (p.confinado && r.vivos_al_final) {  // confinado, nada sobrevive a la orden
            TerminateJobObject(p.job, 1);
            for (int i = 0; i < 100 && vivos_en(p.job); ++i) Sleep(20);
        }
    }
}
// Arranca, espera y suelta.
inline Resultado lanzar(const std::wstring& linea, const Confinamiento& c) {
    Resultado r;
    Proceso p;
    if (arrancar(linea, c, p, r)) esperar(p, c, r);
    p.soltar();
    return r;
}

// ----------------------------------------------------------------------------- PowerShell
inline std::wstring base64_utf16(const std::wstring& w) {
    static const wchar_t* T = L"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const auto* b = reinterpret_cast<const unsigned char*>(w.data());
    const size_t n = w.size() * sizeof(wchar_t);
    std::wstring r;
    r.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        const unsigned v = (b[i] << 16) | (i + 1 < n ? b[i + 1] << 8 : 0) | (i + 2 < n ? b[i + 2] : 0);
        r += T[v >> 18], r += T[(v >> 12) & 63];
        r += i + 1 < n ? T[(v >> 6) & 63] : L'=';
        r += i + 2 < n ? T[v & 63] : L'=';
    }
    return r;
}
// La línea de órdenes de PowerShell 5.1 para un comando (UTF-8). Con `envuelto`, igual que la interfaz: salida en
// UTF-8, todos los flujos juntos y el código de salida del último programa. Sin envolver, lo escrito sale según se
// produce (hace falta para ver algo de una orden que se corta por plazo).
// docs/82: dentro del AppContainer PowerShell 5.1 empieza en «C:\» aunque el proceso tenga bien su directorio, y
// Set-Location a él da «Acceso denegado» (PowerShell recorre las carpetas de arriba, que el contenedor no puede listar).
// Entonces se crea la unidad «Trabajo:» con raíz en ese directorio: las rutas relativas y Resolve-Path dan la ruta real.
// Fuera del contenedor el primer Set-Location basta y no cambia nada. Va en la primera línea: los errores siguen citando la 3.
inline std::wstring orden_powershell(const std::string& comando, bool envuelto = true) {
    const std::string ir = "; try { Set-Location -LiteralPath ([Environment]::CurrentDirectory) -ErrorAction Stop } catch { try { [void](New-PSDrive -Name Trabajo "
                           "-PSProvider FileSystem -Root ([Environment]::CurrentDirectory) -Scope Global -ErrorAction Stop); Set-Location Trabajo: -ErrorAction Stop } catch {} }";
    const std::string guion = envuelto ? "$ProgressPreference='SilentlyContinue'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; $OutputEncoding=[Text.Encoding]::UTF8" + ir + "\n& {\n" + comando +
                                             "\n} *>&1 | Out-String -Width 160\nif ($LASTEXITCODE) { exit $LASTEXITCODE }"
                                       : "$ProgressPreference='SilentlyContinue'; [Console]::OutputEncoding=[Text.Encoding]::UTF8" + ir + "\n" + comando;
    return L"powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand " + base64_utf16(a_ancho(guion));
}

}  // namespace confin
#endif  // _WIN32
