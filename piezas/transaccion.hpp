// Nex Gen (Claude) — piezas/transaccion.hpp  (pieza desacoplable; docs/77)
// Transacciones reversibles para las herramientas del agente: editar un archivo cuesta lo que cuesta el cambio, lo
// que el usuario aprueba es exactamente lo que se escribe, y todo se puede deshacer byte a byte.
//
//   · ruta_dentro(espacio, ruta): ¿la ruta queda dentro del espacio de trabajo? Sólida por construcción: primero se
//     rechaza lo que Win32 reinterpreta (\\…, C:foo, flujos «a:b», nombres de dispositivo, componentes que acaban en
//     punto o espacio, comodines, caracteres de control, UTF-8 no válido); después se colapsan «.» y «..» como lo hace
//     Windows (léxicamente) y se pregunta al sistema la RUTA FINAL del antepasado más profundo que existe
//     (GetFinalPathNameByHandle: uniones, enlaces, nombres 8.3 y mayúsculas ya resueltos). Dentro ⇔ esa ruta final es
//     el espacio o cuelga de él, comparada carácter por carácter. Todo lo que se abre se abre con \\?\ + la ruta ya
//     normalizada: lo comprobado es lo que se abre. Ante la duda: fuera.
//   · sustituir(pre, buscar, reemplazar, todas): sustitución exacta sobre bytes UTF-8. Un salto de línea de «buscar»
//     casa con LF o con CRLF, y los de «reemplazar» toman el final de línea del sitio: se conservan BOM, CRLF/LF/mezcla
//     y la falta de salto final.
//   · diferenciar(pre, post): diff por líneas de Myers O(ND) (mínimo; si las dos versiones son casi todo distintas se
//     avisa y se da el trivial), en trozos unificados que se pueden APLICAR (aplicar_diff) y mostrar (texto_diff).
//   · Transacciones: proponer_* devuelve una Propuesta = {ruta canónica, huella SHA-256 de la preimagen o «no existe»,
//     huella de la postimagen, diff}; su `id` es la huella de esa terna y es lo que el usuario aprueba. aplicar()
//     compara y cambia: si el archivo ya no tiene la huella de la preimagen, se niega. Antes de escribir guarda la
//     preimagen en el almacén (por contenido: objetos/<sha256>) y anota la INTENCIÓN en un registro sólo-añadir;
//     escribe de forma atómica (guardar_atomico.hpp) y anota HECHA. deshacer(n) restaura la preimagen sólo si el
//     archivo tiene la huella de la postimagen; deshacer una creación no borra: mueve el archivo al almacén.
//     El registro es el árbol de Merkle de registro.hpp (RFC 6962) y además cada asiento lleva la raíz de todos los
//     anteriores: cambiar un byte de cualquier asiento se nota. La cabeza (n, raíz) va en un archivo aparte.
//     Tras un corte en cualquier punto, abrir() reconcilia: el archivo es la preimagen entera o la postimagen entera
//     y el asiento pendiente se cierra como ABORTADA o HECHA según lo que haya en el disco.
//
// Interruptor: Transacciones::activa (apagado por defecto). Apagada no abre, no crea carpetas y no escribe nada.
// Lo que NO hace (límites, medidos en herramientas/transaccion/trans_check.cpp): no conserva atributos, permisos ni
// flujos alternativos del archivo (lo reemplaza); entre la última comprobación y el renombrado queda una ventana de
// carrera de microsegundos; quien pueda reescribir registro Y cabeza a la vez puede fabricar un historial (la cabeza
// hay que anclarla fuera para eso); un solo proceso a la vez.
//
// docs/117: en Linux, la misma clase y el mismo formato de registro. Cambia lo que toca el disco (leer, guardar,
// ruta_dentro): los enlaces simbólicos se resuelven tramo a tramo, sólo se abren archivos corrientes y se conservan los
// permisos al reemplazar. En Windows el código es el mismo de antes, literal por literal.
#pragma once
#include <algorithm>

#include "guardar_atomico.hpp"
#include "registro.hpp"

#ifdef _WIN32
#include <io.h>
#else
#include <chrono>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <atomic>
#include <ctime>
#include <mutex>
#include <string_view>
#include <unordered_map>

namespace ng::piezas::trans {

namespace det {
inline bool mal(std::string* e, const std::string& m) {
    if (e) *e = m;
    return false;
}
}  // namespace det

// ------------------------------------------------------------------ texto
inline bool es_utf8(std::string_view s) {
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) { ++i; continue; }
        int l;
        uint32_t cp, minimo;
        if ((c & 0xE0) == 0xC0) l = 2, cp = c & 0x1F, minimo = 0x80;
        else if ((c & 0xF0) == 0xE0) l = 3, cp = c & 0x0F, minimo = 0x800;
        else if ((c & 0xF8) == 0xF0) l = 4, cp = c & 0x07, minimo = 0x10000;
        else return false;
        if (i + static_cast<size_t>(l) > n) return false;
        for (int k = 1; k < l; ++k) {
            const unsigned char d = static_cast<unsigned char>(s[i + k]);
            if ((d & 0xC0) != 0x80) return false;
            cp = cp << 6 | (d & 0x3F);
        }
        if (cp < minimo || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        i += l;
    }
    return true;
}
#ifdef _WIN32
inline bool a_w(const std::string& u, std::wstring& w) {
    w.clear();
    if (u.empty()) return true;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, u.data(), static_cast<int>(u.size()), nullptr, 0);
    if (n <= 0) return false;
    w.resize(n);
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, u.data(), static_cast<int>(u.size()), w.data(), n) == n;
}
inline std::string a_u8(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string u(n > 0 ? n : 0, '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), u.data(), n, nullptr, nullptr);
    return u;
}
inline std::wstring largo(const std::wstring& abs) { return L"\\\\?\\" + abs; }  // sin normalización de Win32

// ------------------------------------------------------------------ archivos (rutas anchas, ya normalizadas)
enum class Lectura { ok, no_existe, error };
inline Lectura leer(const std::wstring& abs, std::string& datos, uint64_t tope, std::string* error = nullptr) {
    datos.clear();
    HANDLE h = CreateFileW(largo(abs).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) return Lectura::no_existe;
        det::mal(error, "no se puede abrir (error " + std::to_string(e) + ")");
        return Lectura::error;
    }
    LARGE_INTEGER t{};
    if (!GetFileSizeEx(h, &t) || static_cast<uint64_t>(t.QuadPart) > tope) {
        CloseHandle(h);
        det::mal(error, "no se puede leer o pasa del tope de " + std::to_string(tope >> 20) + " MB");
        return Lectura::error;
    }
    datos.resize(static_cast<size_t>(t.QuadPart));
    bool ok = true;
    for (size_t o = 0; o < datos.size() && ok;) {
        DWORD r = 0;
        ok = ReadFile(h, datos.data() + o, static_cast<DWORD>(std::min<size_t>(datos.size() - o, 1u << 26)), &r, nullptr) && r > 0;
        o += r;
    }
    CloseHandle(h);
    if (!ok) {
        det::mal(error, "fallo al leer");
        return Lectura::error;
    }
    return Lectura::ok;
}
// el mismo protocolo que guardar_atomico (temporal nuevo, WRITE_THROUGH, vaciado, relectura por CRC32C, renombrado),
// con rutas anchas: guardar_atomico usa CreateFileA y no sirve para nombres con tildes ni rutas de más de 260
inline bool guardar_atomico_w(const std::wstring& abs, const void* datos, size_t n, std::string* error = nullptr) {
    static std::atomic<uint64_t> serie{0};
    const std::wstring tmp = largo(abs) + L".tmp_" + std::to_wstring(GetCurrentProcessId()) + L"_" + std::to_wstring(GetTickCount64()) + L"_" + std::to_wstring(++serie);
    const uint32_t crc = crc32c_atomico(datos, n);
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_FLAG_WRITE_THROUGH, nullptr);
    if (h == INVALID_HANDLE_VALUE) return det::mal(error, "no se puede crear el temporal (error " + std::to_string(GetLastError()) + ")");
    bool ok = true;
    const auto* p = static_cast<const uint8_t*>(datos);
    for (size_t o = 0; o < n && ok;) {
        const DWORD k = static_cast<DWORD>(std::min<size_t>(n - o, 1u << 26));
        DWORD w = 0;
        ok = WriteFile(h, p + o, k, &w, nullptr) && w == k, o += k;
    }
    ok = ok && FlushFileBuffers(h);
    if (ok) {
        LARGE_INTEGER z{};
        ok = SetFilePointerEx(h, z, nullptr, FILE_BEGIN);
        std::vector<uint8_t> b(std::min<size_t>(n, 1u << 24));
        uint32_t c = 0;
        for (size_t o = 0; o < n && ok;) {
            const DWORD k = static_cast<DWORD>(std::min<size_t>(n - o, b.size()));
            DWORD r = 0;
            ok = ReadFile(h, b.data(), k, &r, nullptr) && r == k;
            if (ok) c = crc32c_atomico(b.data(), k, c), o += k;
        }
        ok = ok && c == crc;
    }
    CloseHandle(h);
    if (!ok) return det::mal(error, "fallo al escribir o al releer el temporal (queda ahí; el archivo no se tocó)");
    if (!detalle_atomico::con_reintentos([&] { return MoveFileExW(tmp.c_str(), largo(abs).c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0; }))
        return det::mal(error, "no se pudo poner el temporal en su sitio (error " + std::to_string(GetLastError()) + "); el archivo no se tocó");
    return true;
}
// escribe de forma atómica: con la pieza existente si la ruta es ASCII y corta (lo que ella admite), y si no con la ancha
inline bool guardar(const std::wstring& abs, const void* datos, size_t n, std::string* error = nullptr) {
    static const char nada = 0;
    if (!datos) datos = &nada;
    bool ascii = abs.size() < 200;
    for (const wchar_t c : abs) ascii = ascii && c < 0x80;
    if (ascii) return guardar_atomico(std::string(abs.begin(), abs.end()), datos, n, "", error);
    return guardar_atomico_w(abs, datos, n, error);
}
inline bool crear_carpetas(const std::wstring& abs) {  // abs: X:\a\b (crea a y a\b si faltan)
    for (size_t i = 3; i <= abs.size(); ++i)
        if (i == abs.size() || abs[i] == L'\\') {
            const std::wstring p = abs.substr(0, i);
            if (!CreateDirectoryW(largo(p).c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS) return false;
        }
    return true;
}
#define NG_SEP L"\\"
#define NG_SEPC L'\\'
#define NG_TIC GetTickCount64
#else
// docs/117: lo mismo en Linux. Las rutas viajan en wchar_t (UTF-32) como en Windows y en el disco son UTF-8.
#define NG_SEP L"/"
#define NG_SEPC L'/'
#define NG_TIC() static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count())
inline bool a_w(const std::string& u, std::wstring& w) {
    w.clear();
    if (!es_utf8(u)) return false;
    for (size_t i = 0; i < u.size();) {
        const unsigned char c = static_cast<unsigned char>(u[i]);
        const int l = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
        uint32_t cp = l == 1 ? c : c & (0x7F >> l);
        for (int k = 1; k < l; ++k) cp = cp << 6 | (static_cast<unsigned char>(u[i + k]) & 0x3F);
        w += static_cast<wchar_t>(cp), i += l;
    }
    return true;
}
inline std::string a_u8(const std::wstring& w) {
    std::string s;
    for (const wchar_t x : w) {
        const uint32_t u = static_cast<uint32_t>(x);
        if (u < 0x80) s += static_cast<char>(u);
        else if (u < 0x800) s += static_cast<char>(0xC0 | u >> 6), s += static_cast<char>(0x80 | (u & 0x3F));
        else if (u < 0x10000) s += static_cast<char>(0xE0 | u >> 12), s += static_cast<char>(0x80 | (u >> 6 & 0x3F)), s += static_cast<char>(0x80 | (u & 0x3F));
        else s += static_cast<char>(0xF0 | u >> 18), s += static_cast<char>(0x80 | (u >> 12 & 0x3F)), s += static_cast<char>(0x80 | (u >> 6 & 0x3F)), s += static_cast<char>(0x80 | (u & 0x3F));
    }
    return s;
}
enum class Lectura { ok, no_existe, error };
// sólo archivos corrientes y sin seguir un enlace final (las rutas llegan ya resueltas): ni tuberías con nombre ni dispositivos
inline Lectura leer(const std::wstring& abs, std::string& datos, uint64_t tope, std::string* error = nullptr) {
    datos.clear();
    const int h = ::open(a_u8(abs).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (h < 0) {
        if (errno == ENOENT || errno == ENOTDIR) return Lectura::no_existe;
        det::mal(error, std::string("no se puede abrir: ") + std::strerror(errno));
        return Lectura::error;
    }
    struct stat st{};
    if (::fstat(h, &st) || !S_ISREG(st.st_mode) || static_cast<uint64_t>(st.st_size) > tope) {
        ::close(h);
        det::mal(error, "no es un archivo corriente o pasa del tope de " + std::to_string(tope >> 20) + " MB");
        return Lectura::error;
    }
    datos.resize(static_cast<size_t>(st.st_size));
    bool ok = true;
    for (size_t o = 0; o < datos.size() && ok;) {
        const ssize_t r = ::read(h, datos.data() + o, datos.size() - o);
        if (r < 0 && errno == EINTR) continue;
        ok = r > 0, o += r > 0 ? static_cast<size_t>(r) : 0;
    }
    ::close(h);
    if (!ok) {
        det::mal(error, "fallo al leer");
        return Lectura::error;
    }
    return Lectura::ok;
}
namespace det {
inline void vaciar_carpeta_de(const std::string& ruta) {  // el renombrado, en el disco
    const std::string d = ruta.substr(0, std::max<size_t>(ruta.rfind('/'), 1));
    if (const int h = ::open(d.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC); h >= 0) ::fsync(h), ::close(h);
}
inline bool mover_sin_pisar(const std::wstring& de, const std::wstring& a) {
    const std::string x = a_u8(de), y = a_u8(a);
    struct stat st{};
    if (::lstat(y.c_str(), &st) == 0) return errno = EEXIST, false;
    if (::rename(x.c_str(), y.c_str())) return false;
    vaciar_carpeta_de(x), vaciar_carpeta_de(y);
    return true;
}
}  // namespace det
// temporal nuevo, vaciado, relectura por CRC32C y renombrado; conserva los permisos del archivo que reemplaza (un guion
// ejecutable lo sigue siendo), nunca los bits setuid/setgid
inline bool guardar(const std::wstring& abs, const void* datos, size_t n, std::string* error = nullptr) {
    static std::atomic<uint64_t> serie{0};
    const std::string ruta = a_u8(abs), dir = ruta.substr(0, ruta.rfind('/') + 1);
    const std::string tmp = dir + ".tmp_" + std::to_string(::getpid()) + "_" + std::to_string(NG_TIC()) + "_" + std::to_string(++serie);
    struct stat st{};
    const mode_t modo = ::lstat(ruta.c_str(), &st) == 0 && S_ISREG(st.st_mode) ? st.st_mode & 0777 : 0;
    const int h = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0644);
    if (h < 0) return det::mal(error, std::string("no se puede crear el temporal: ") + std::strerror(errno));
    bool ok = true;
    const auto* p = static_cast<const uint8_t*>(datos);
    for (size_t o = 0; o < n && ok;) {
        const ssize_t w = ::write(h, p + o, n - o);
        if (w < 0 && errno == EINTR) continue;
        ok = w > 0, o += w > 0 ? static_cast<size_t>(w) : 0;
    }
    ok = ok && (!modo || ::fchmod(h, modo) == 0) && ::fsync(h) == 0;
    if (ok) {
        std::vector<uint8_t> b(std::min<size_t>(n, 1u << 24));
        uint32_t c = 0;
        for (size_t o = 0; o < n && ok;) {
            const ssize_t r = ::pread(h, b.data(), std::min(n - o, b.size()), static_cast<off_t>(o));
            ok = r > 0;
            if (ok) c = crc32c_atomico(b.data(), static_cast<size_t>(r), c), o += static_cast<size_t>(r);
        }
        ok = ok && c == crc32c_atomico(datos, n);
    }
    ::close(h);
    if (!ok || ::rename(tmp.c_str(), ruta.c_str())) {
        const std::string m = std::strerror(errno);
        ::unlink(tmp.c_str());  // el temporal es nuestro
        return det::mal(error, "fallo al escribir (" + m + "); el archivo no se tocó");
    }
    det::vaciar_carpeta_de(ruta);
    return true;
}
inline bool crear_carpetas(const std::wstring& abs) {
    const std::string r = a_u8(abs);
    for (size_t i = 1; i <= r.size(); ++i)
        if (i == r.size() || r[i] == '/')
            if (::mkdir(r.substr(0, i).c_str(), 0755) && errno != EEXIST) return false;
    struct stat st{};
    return ::stat(r.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
#endif  // _WIN32

// ------------------------------------------------------------------ ¿dentro del espacio de trabajo?
struct RutaDentro {
    bool dentro = false;
    std::string canonica;  // absoluta, la que de verdad se abriría (UTF-8, sin \\?\); vacía si no se llegó a resolver
    std::string relativa;  // respecto del espacio, con «/» (para enseñar)
    std::string motivo;    // por qué queda fuera
    bool existe = false, es_carpeta = false;
    unsigned enlaces = 0;  // nombres del archivo (> 1: comparte contenido con otro nombre, quizá de fuera)
};
#ifdef _WIN32
namespace det {
// ruta final de algo que existe, con todos los enlaces resueltos: «X:\…». Falla si no es un disco local con letra.
inline bool final_de(const std::wstring& abs, std::wstring& fin, bool* carpeta = nullptr, unsigned* enlaces = nullptr) {
    HANDLE h = CreateFileW(largo(abs).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    std::wstring b(1024, L'\0');
    DWORD n = GetFinalPathNameByHandleW(h, b.data(), static_cast<DWORD>(b.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (n >= b.size()) {
        b.assign(static_cast<size_t>(n) + 1, L'\0');
        n = GetFinalPathNameByHandleW(h, b.data(), static_cast<DWORD>(b.size()), FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    }
    BY_HANDLE_FILE_INFORMATION bi{};
    const bool info = GetFileInformationByHandle(h, &bi);
    CloseHandle(h);
    if (n == 0 || n >= b.size() || !info) return false;
    b.resize(n);
    if (b.size() < 7 || b.compare(0, 4, L"\\\\?\\") != 0 || b[5] != L':' || b[6] != L'\\') return false;  // red u otra cosa: duda
    fin = b.substr(4);
    while (fin.size() > 3 && fin.back() == L'\\') fin.pop_back();
    if (carpeta) *carpeta = (bi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    if (enlaces) *enlaces = bi.nNumberOfLinks;
    return true;
}
inline bool es_dispositivo(const std::wstring& comp) {
    std::wstring b = comp.substr(0, comp.find(L'.'));
    while (!b.empty() && b.back() == L' ') b.pop_back();
    for (auto& c : b)
        if (c >= L'a' && c <= L'z') c = static_cast<wchar_t>(c - 32);
    for (const wchar_t* f : {L"CON", L"PRN", L"AUX", L"NUL", L"CONIN$", L"CONOUT$", L"CLOCK$"})
        if (b == f) return true;
    if (b.size() == 4 && (b.compare(0, 3, L"COM") == 0 || b.compare(0, 3, L"LPT") == 0)) {
        const wchar_t d = b[3];
        return (d >= L'0' && d <= L'9') || d == 0x00B9 || d == 0x00B2 || d == 0x00B3;
    }
    return false;
}
inline std::vector<std::wstring> partes(const std::wstring& s) {
    std::vector<std::wstring> v;
    std::wstring a;
    for (const wchar_t c : s)
        if (c == L'\\') {
            if (!a.empty()) v.push_back(a), a.clear();
        } else
            a += c;
    if (!a.empty()) v.push_back(a);
    return v;
}
inline bool cuelga(const std::wstring& a, const std::wstring& de) {  // a == de o a está debajo de «de» (exacto)
    return a == de || (a.size() > de.size() && a.compare(0, de.size(), de) == 0 && a[de.size()] == L'\\');
}
}  // namespace det

// la carpeta de trabajo (de confianza: la da el programa) → su ruta final
inline bool espacio_final(const std::string& espacio, std::wstring& fin, std::string* motivo = nullptr) {
    std::wstring w;
    if (espacio.empty() || !a_w(espacio, w)) return det::mal(motivo, "el espacio de trabajo no es una ruta válida");
    std::wstring abs(32768, L'\0');
    const DWORD n = GetFullPathNameW(w.c_str(), static_cast<DWORD>(abs.size()), abs.data(), nullptr);
    if (!n || n >= abs.size()) return det::mal(motivo, "el espacio de trabajo no es una ruta válida");
    abs.resize(n);
    while (abs.size() > 3 && abs.back() == L'\\') abs.pop_back();
    bool carpeta = false;
    if (abs.size() < 3 || abs[1] != L':' || !det::final_de(abs, fin, &carpeta) || !carpeta)
        return det::mal(motivo, "el espacio de trabajo no existe, no es una carpeta o no está en un disco local");
    if (fin.size() <= 3) return det::mal(motivo, "el espacio de trabajo no puede ser la raíz de una unidad");
    return true;
}
// esp: ruta final del espacio (de espacio_final)
inline RutaDentro ruta_dentro_w(const std::wstring& esp, const std::string& ruta) {
    RutaDentro r;
    auto fuera = [&](const std::string& m) { r.dentro = false, r.motivo = m; return r; };
    if (ruta.empty()) return fuera("ruta vacía");
    if (ruta.size() > 4096) return fuera("ruta demasiado larga");
    for (const unsigned char c : ruta)
        if (c < 0x20 || c == 0x7F) return fuera("lleva un carácter de control");
    std::wstring w;
    if (!a_w(ruta, w)) return fuera("no es UTF-8 válido");
    for (auto& c : w)
        if (c == L'/') c = L'\\';
    if (w.size() >= 2 && w[0] == L'\\' && w[1] == L'\\') return fuera("ruta de red o de dispositivo (\\\\…): no se admite");
    bool absoluta = false;
    std::wstring unidad, resto = w;
    if (w.size() >= 2 && w[1] == L':') {
        const wchar_t u = w[0];
        if (!((u >= L'A' && u <= L'Z') || (u >= L'a' && u <= L'z'))) return fuera("dos puntos fuera de sitio");
        if (w.size() == 2 || w[2] != L'\\') return fuera("ruta relativa a una unidad (C:algo): es ambigua");
        absoluta = true;
        unidad = std::wstring(1, static_cast<wchar_t>(u >= L'a' ? u - 32 : u)) + L":";
        resto = w.substr(3);
    } else if (w[0] == L'\\')
        return fuera("ruta relativa a la raíz de la unidad (\\algo): es ambigua");
    for (const wchar_t c : resto) {
        if (c == L':') return fuera("lleva dos puntos (flujo alternativo o unidad)");
        if (c == L'<' || c == L'>' || c == L'"' || c == L'|' || c == L'?' || c == L'*') return fuera("lleva un comodín o un carácter que Windows no admite en nombres");
    }
    std::vector<std::wstring> pila;
    if (absoluta) pila.push_back(unidad);
    else pila = det::partes(esp);
    for (const std::wstring& c : det::partes(resto)) {
        if (c == L".") continue;
        if (c == L"..") {
            if (pila.size() <= 1) return fuera("sube por encima de la raíz de la unidad");
            pila.pop_back();
            continue;
        }
        if (c.back() == L'.' || c.back() == L' ') return fuera("un nombre acaba en punto o en espacio (Windows lo leería como otro nombre)");
        if (c.size() > 255) return fuera("un nombre pasa de 255 caracteres");
        if (det::es_dispositivo(c)) return fuera("nombre de dispositivo de Windows (CON, NUL, COM1…)");
        pila.push_back(c);
    }
    // el antepasado más profundo que existe (sin seguir el último enlace: un enlace roto «existe»)
    if (GetFileAttributesW(largo(pila[0] + L"\\").c_str()) == INVALID_FILE_ATTRIBUTES) return fuera("la unidad no existe o no se puede comprobar");
    std::wstring cur = pila[0];
    size_t k = 1;
    for (; k < pila.size(); ++k) {
        const std::wstring sig = cur + L"\\" + pila[k];
        const DWORD at = GetFileAttributesW(largo(sig).c_str());
        if (at == INVALID_FILE_ATTRIBUTES) {
            const DWORD e = GetLastError();
            if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND || e == ERROR_DIRECTORY) break;
            return fuera("no se puede comprobar la ruta (error " + std::to_string(e) + ")");
        }
        cur = sig;
        if (!(at & FILE_ATTRIBUTE_DIRECTORY) && k + 1 < pila.size()) return fuera("pasa a través de algo que es un archivo, no una carpeta");
    }
    std::wstring fin;
    bool carpeta = false;
    unsigned enlaces = 0;
    if (!det::final_de(k == 1 ? pila[0] + L"\\" : cur, fin, &carpeta, &enlaces)) return fuera("pasa por un enlace que no se puede resolver, o por una ruta de red");
    std::wstring can = fin;
    for (size_t j = k; j < pila.size(); ++j) can += (can.back() == L'\\' ? L"" : L"\\") + pila[j];
    r.canonica = a_u8(can);
    r.existe = k == pila.size();
    r.es_carpeta = r.existe && carpeta;
    r.enlaces = r.existe ? enlaces : 0;
    if (!det::cuelga(fin, esp)) return fuera("queda fuera del espacio de trabajo: " + r.canonica);
    r.dentro = true;
    std::wstring rel = can.size() > esp.size() ? can.substr(esp.size() + 1) : L".";
    for (auto& c : rel)
        if (c == L'\\') c = L'/';
    r.relativa = a_u8(rel);
    return r;
}
inline RutaDentro ruta_dentro(const std::string& espacio, const std::string& ruta) {
    RutaDentro r;
    std::wstring esp;
    if (!espacio_final(espacio, esp, &r.motivo)) return r;
    return ruta_dentro_w(esp, ruta);
}
#else
namespace det {
inline bool cuelga(const std::wstring& a, const std::wstring& de) { return a == de || (a.size() > de.size() && a.compare(0, de.size(), de) == 0 && a[de.size()] == L'/'); }
// la ruta real de algo que existe, con todos los enlaces resueltos
inline bool final_de(const std::wstring& abs, std::wstring& fin, bool* carpeta = nullptr, unsigned* enlaces = nullptr) {
    char* p = ::realpath(a_u8(abs).c_str(), nullptr);
    if (!p) return false;
    const std::string s = p;
    std::free(p);
    struct stat st{};
    if (::lstat(s.c_str(), &st) || !a_w(s, fin)) return false;
    if (carpeta) *carpeta = S_ISDIR(st.st_mode);
    if (enlaces) *enlaces = S_ISDIR(st.st_mode) ? 1u : static_cast<unsigned>(st.st_nlink);
    return true;
}
}  // namespace det
inline bool espacio_final(const std::string& espacio, std::wstring& fin, std::string* motivo = nullptr) {
    std::wstring w;
    if (espacio.empty() || espacio[0] != '/' || !a_w(espacio, w)) return det::mal(motivo, "el espacio de trabajo no es una ruta completa y válida");
    bool carpeta = false;
    if (!det::final_de(w, fin, &carpeta) || !carpeta) return det::mal(motivo, "el espacio de trabajo no existe o no es una carpeta");
    if (fin == L"/") return det::mal(motivo, "el espacio de trabajo no puede ser la raíz");
    return true;
}
// esp: ruta final del espacio. Se recorre tramo a tramo como lo haría el núcleo: cada enlace se resuelve donde está y un
// «..» sube desde el destino real, no desde el nombre. Lo que no existe se añade tal cual (sin «..»).
inline RutaDentro ruta_dentro_w(const std::wstring& esp, const std::string& ruta) {
    RutaDentro r;
    auto fuera = [&](const std::string& m) { r.dentro = false, r.motivo = m; return r; };
    if (ruta.empty()) return fuera("ruta vacía");
    if (ruta.size() > 4000) return fuera("ruta demasiado larga");
    for (const unsigned char c : ruta)
        if (c < 0x20 || c == 0x7F) return fuera("lleva un carácter de control");
    if (!es_utf8(ruta)) return fuera("no es UTF-8 válido");
    if (ruta.find('\\') != std::string::npos) return fuera("lleva «\\»: en Linux las carpetas se separan con «/»");
    std::string cur = ruta[0] == '/' ? "/" : a_u8(esp);
    bool existe = true, carpeta = true;
    unsigned enlaces = 1;
    for (size_t i = 0; i < ruta.size();) {
        const size_t e = std::min(ruta.find('/', i), ruta.size());
        const std::string c = ruta.substr(i, e - i);
        const bool queda = ruta.find_first_not_of('/', e) != std::string::npos;
        i = e + 1;
        if (c.empty() || c == ".") {
            if (c == "." && existe && !carpeta) return fuera("pasa a través de algo que es un archivo, no una carpeta");
            continue;
        }
        if (c.size() > 255) return fuera("un nombre pasa de 255 bytes");
        if (c == "..") {
            if (!existe) return fuera("lleva «..» detrás de una carpeta que no existe: es ambigua");
            if (!carpeta) return fuera("pasa a través de algo que es un archivo, no una carpeta");
            cur.resize(std::max<size_t>(cur.rfind('/'), 1));
            continue;
        }
        const std::string sig = cur + (cur == "/" ? "" : "/") + c;
        if (!existe) { cur = sig; continue; }
        if (!carpeta) return fuera("pasa a través de algo que es un archivo, no una carpeta");
        struct stat st{};
        if (::lstat(sig.c_str(), &st)) {
            if (errno != ENOENT) return fuera(std::string("no se puede comprobar la ruta: ") + std::strerror(errno));
            existe = false, carpeta = false, cur = sig;
            continue;
        }
        std::wstring w, fin;
        if (!a_w(sig, w) || !det::final_de(w, fin, &carpeta, &enlaces)) return fuera("pasa por un enlace que no se puede resolver");
        cur = a_u8(fin);
        if (::lstat(cur.c_str(), &st) || !(S_ISDIR(st.st_mode) || S_ISREG(st.st_mode))) return fuera("no es un archivo corriente ni una carpeta (tubería, dispositivo…)");
        if (!carpeta && queda) return fuera("pasa a través de algo que es un archivo, no una carpeta");
    }
    if (ruta.back() == '/' && existe && !carpeta) return fuera("acaba en «/» y es un archivo");
    r.canonica = cur, r.existe = existe, r.es_carpeta = existe && carpeta, r.enlaces = existe ? enlaces : 0;
    const std::string e8 = a_u8(esp);
    if (!(cur == e8 || (cur.size() > e8.size() && cur.compare(0, e8.size(), e8) == 0 && cur[e8.size()] == '/'))) return fuera("queda fuera del espacio de trabajo: " + cur);
    r.dentro = true, r.relativa = cur.size() > e8.size() ? cur.substr(e8.size() + 1) : ".";
    return r;
}
inline RutaDentro ruta_dentro(const std::string& espacio, const std::string& ruta) {
    RutaDentro r;
    std::wstring esp;
    if (!espacio_final(espacio, esp, &r.motivo)) return r;
    return ruta_dentro_w(esp, ruta);
}
#endif  // _WIN32

// ------------------------------------------------------------------ sustitución exacta
struct Sustitucion {
    bool ok = false;
    std::string error, post;
    size_t veces = 0;
};
namespace det {
inline std::string sin_cr(const std::string& s) {  // CRLF → LF
    std::string r;
    r.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') continue;
        r += s[i];
    }
    return r;
}
// bytes de t que casa el patrón desde pos (un LF del patrón casa con LF o con CRLF), o npos
inline size_t casa(const std::string& t, size_t pos, const std::string& pat) {
    size_t i = pos;
    const size_t n = t.size();
    for (const char c : pat) {
        if (c == '\n') {
            if (i < n && t[i] == '\n') ++i;
            else if (i + 1 < n && t[i] == '\r' && t[i + 1] == '\n') i += 2;
            else return std::string::npos;
        } else {
            if (i >= n || t[i] != c) return std::string::npos;
            ++i;
        }
    }
    return i - pos;
}
// el final de línea del sitio: el del trozo casado; si no tiene, el de su línea; si no, el anterior; si no hay, LF
inline bool crlf_en(const std::string& t, size_t ini, size_t fin) {
    for (size_t i = ini; i < fin; ++i)
        if (t[i] == '\n') return i > 0 && t[i - 1] == '\r';
    for (size_t i = fin; i < t.size(); ++i)
        if (t[i] == '\n') return i > 0 && t[i - 1] == '\r';
    for (size_t i = ini; i-- > 0;)
        if (t[i] == '\n') return i > 0 && t[i - 1] == '\r';
    return false;
}
}  // namespace det
inline Sustitucion sustituir(const std::string& pre, const std::string& buscar, const std::string& reemplazar, bool todas = false) {
    Sustitucion s;
    if (buscar.empty()) {
        s.error = "«buscar» está vacío";
        return s;
    }
    const std::string pat = det::sin_cr(buscar), rep = det::sin_cr(reemplazar);
    std::vector<std::pair<size_t, size_t>> casos;  // (inicio, largo), de izquierda a derecha y sin solaparse
    for (size_t i = 0; i < pre.size();) {
        if (pat[0] != '\n') {
            const void* q = std::memchr(pre.data() + i, pat[0], pre.size() - i);
            if (!q) break;
            i = static_cast<size_t>(static_cast<const char*>(q) - pre.data());
        }
        const size_t l = det::casa(pre, i, pat);
        if (l != std::string::npos) casos.emplace_back(i, l), i += l;
        else ++i;
    }
    s.veces = casos.size();
    if (casos.empty()) {
        s.error = "«buscar» no aparece en el archivo (tiene que coincidir carácter por carácter, con sus espacios y su sangría)";
        return s;
    }
    if (casos.size() > 1 && !todas) {
        s.error = "«buscar» aparece " + std::to_string(casos.size()) + " veces: añade líneas de contexto hasta que sea único, o pide cambiarlas todas";
        return s;
    }
    size_t o = 0;
    for (const auto& [ini, l] : casos) {
        s.post.append(pre, o, ini - o);
        if (det::crlf_en(pre, ini, ini + l)) {
            for (const char c : rep)
                if (c == '\n') s.post += "\r\n";
                else s.post += c;
        } else
            s.post += rep;
        o = ini + l;
    }
    s.post.append(pre, o, std::string::npos);
    if (s.post == pre) {
        s.error = "la sustitución no cambia nada";
        return s;
    }
    s.ok = true;
    return s;
}

// ------------------------------------------------------------------ diff por líneas (Myers O(ND))
struct Trozo {
    size_t a0 = 0, na = 0, b0 = 0, nb = 0;             // primera línea (desde 0) y cuántas, antes y después
    std::vector<std::pair<char, std::string>> lineas;  // ' ', '-' o '+', con la línea entera (y su terminador)
};
struct Diff {
    std::vector<Trozo> trozos;
    int quitadas = 0, puestas = 0;
    bool minimo = true;  // false: las dos versiones son casi todo distintas y se da el diff trivial
};
inline std::vector<std::string_view> partir_lineas(std::string_view t) {
    std::vector<std::string_view> v;
    for (size_t i = 0; i < t.size();) {
        const size_t e = t.find('\n', i);
        const size_t f = e == std::string_view::npos ? t.size() : e + 1;
        v.push_back(t.substr(i, f - i));
        i = f;
    }
    return v;
}
namespace det {
struct Op {
    char t;
    uint32_t i;  // línea de a (' ' y '-') o de b ('+')
};
inline std::vector<Op> myers(const std::vector<int>& a, const std::vector<int>& b, bool& minimo, size_t tope_enteros) {
    const int N = static_cast<int>(a.size()), M = static_cast<int>(b.size());
    int p = 0, s = 0;
    while (p < N && p < M && a[p] == b[p]) ++p;
    while (s < N - p && s < M - p && a[N - 1 - s] == b[M - 1 - s]) ++s;
    const int n = N - p - s, m = M - p - s;
    std::vector<Op> ops;
    for (int i = 0; i < p; ++i) ops.push_back({' ', static_cast<uint32_t>(i)});
    minimo = true;
    bool hecho = n == 0 || m == 0;
    std::vector<Op> rev;
    if (!hecho) {
        const int mx = n + m;
        std::vector<int> V(2 * static_cast<size_t>(mx) + 2, 0);
        std::vector<std::vector<int>> traza;
        size_t usados = 0;
        int D = -1;
        for (int d = 0; d <= mx && D < 0; ++d) {
            usados += 2 * static_cast<size_t>(d) + 1;
            if (usados > tope_enteros) break;
            traza.emplace_back(V.begin() + (mx - d), V.begin() + (mx + d + 1));  // V antes de la ronda d, ventana [−d, d]
            for (int k = -d; k <= d; k += 2) {
                int x = (k == -d || (k != d && V[mx + k - 1] < V[mx + k + 1])) ? V[mx + k + 1] : V[mx + k - 1] + 1;
                int y = x - k;
                while (x < n && y < m && a[p + x] == b[p + y]) ++x, ++y;
                V[mx + k] = x;
                if (x >= n && y >= m) { D = d; break; }
            }
        }
        if (D >= 0) {
            hecho = true;
            int x = n, y = m;
            for (int d = D; d > 0; --d) {
                const std::vector<int>& W = traza[d];
                const int k = x - y;
                const int pk = (k == -d || (k != d && W[k - 1 + d] < W[k + 1 + d])) ? k + 1 : k - 1;
                const int px = W[pk + d], py = px - pk;
                while (x > px && y > py) --x, --y, rev.push_back({' ', static_cast<uint32_t>(p + x)});
                if (x == px) --y, rev.push_back({'+', static_cast<uint32_t>(p + y)});
                else --x, rev.push_back({'-', static_cast<uint32_t>(p + x)});
            }
            while (x > 0 && y > 0) --x, --y, rev.push_back({' ', static_cast<uint32_t>(p + x)});
            ops.insert(ops.end(), rev.rbegin(), rev.rend());
        }
    }
    if (!hecho || n == 0 || m == 0) {  // trivial: quita todo lo del medio y pone todo lo nuevo
        if (n != 0 && m != 0) minimo = false;
        for (int i = 0; i < n; ++i) ops.push_back({'-', static_cast<uint32_t>(p + i)});
        for (int j = 0; j < m; ++j) ops.push_back({'+', static_cast<uint32_t>(p + j)});
    }
    for (int i = 0; i < s; ++i) ops.push_back({' ', static_cast<uint32_t>(N - s + i)});
    // dentro de cada racha de cambios, primero lo que se quita y luego lo que se pone (como diff)
    for (size_t i = 0; i < ops.size();) {
        size_t j = i;
        while (j < ops.size() && ops[j].t != ' ') ++j;
        if (j > i) std::stable_sort(ops.begin() + i, ops.begin() + j, [](const Op& u, const Op& v) { return u.t == '-' && v.t == '+'; });
        i = j + 1;
    }
    return ops;
}
}  // namespace det
inline Diff diferenciar(std::string_view pre, std::string_view post, int contexto = 3, size_t tope_enteros = 12u << 20) {
    Diff d;
    const auto la = partir_lineas(pre), lb = partir_lineas(post);
    std::unordered_map<std::string_view, int> ids;
    std::vector<int> a(la.size()), b(lb.size());
    for (size_t i = 0; i < la.size(); ++i) a[i] = ids.emplace(la[i], static_cast<int>(ids.size())).first->second;
    for (size_t i = 0; i < lb.size(); ++i) b[i] = ids.emplace(lb[i], static_cast<int>(ids.size())).first->second;
    const std::vector<det::Op> ops = det::myers(a, b, d.minimo, tope_enteros);
    const size_t n = ops.size(), c = static_cast<size_t>(contexto);
    std::vector<size_t> pa(n + 1, 0), pb(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
        pa[i + 1] = pa[i] + (ops[i].t != '+'), pb[i + 1] = pb[i] + (ops[i].t != '-');
        d.quitadas += ops[i].t == '-', d.puestas += ops[i].t == '+';
    }
    for (size_t i = 0; i < n;) {
        size_t j = i;
        while (j < n && ops[j].t == ' ') ++j;
        if (j == n) break;
        const size_t ini = j > i + c ? j - c : i;
        size_t fin = j;
        for (;;) {
            while (fin < n && ops[fin].t != ' ') ++fin;
            size_t sig = fin;
            while (sig < n && ops[sig].t == ' ') ++sig;
            if (sig < n && sig - fin <= 2 * c) fin = sig;
            else break;
        }
        const size_t cola = std::min(n, fin + c);
        Trozo t;
        t.a0 = pa[ini], t.b0 = pb[ini], t.na = pa[cola] - pa[ini], t.nb = pb[cola] - pb[ini];
        for (size_t q = ini; q < cola; ++q) t.lineas.emplace_back(ops[q].t, std::string(ops[q].t == '+' ? lb[ops[q].i] : la[ops[q].i]));
        d.trozos.push_back(std::move(t));
        i = cola;
    }
    return d;
}
// aplica los trozos a la preimagen (comprobando el contexto y lo que se quita, byte a byte)
inline bool aplicar_diff(std::string_view pre, const Diff& d, std::string& post, std::string* error = nullptr) {
    const auto la = partir_lineas(pre);
    post.clear();
    size_t pos = 0;
    for (const Trozo& t : d.trozos) {
        if (t.a0 < pos || t.a0 > la.size()) return det::mal(error, "trozo fuera de sitio");
        for (; pos < t.a0; ++pos) post += la[pos];
        for (const auto& [tipo, linea] : t.lineas) {
            if (tipo == '+') { post += linea; continue; }
            if (pos >= la.size() || la[pos] != linea) return det::mal(error, "el contexto no coincide en la línea " + std::to_string(pos + 1));
            if (tipo == ' ') post += linea;
            ++pos;
        }
    }
    for (; pos < la.size(); ++pos) post += la[pos];
    return true;
}
inline std::string texto_diff(const Diff& d, const std::string& nombre, bool existia = true, bool existira = true) {
    std::string s = (existia ? "--- a/" + nombre : std::string("--- (no existe)")) + "\n" + (existira ? "+++ b/" + nombre : std::string("+++ (se retira)")) + "\n";
    if (!d.minimo) s += "# las dos versiones son casi todo distintas: se muestra el cambio entero, no el mínimo\n";
    for (const Trozo& t : d.trozos) {
        s += "@@ -" + std::to_string(t.na ? t.a0 + 1 : t.a0) + "," + std::to_string(t.na) + " +" + std::to_string(t.nb ? t.b0 + 1 : t.b0) + "," + std::to_string(t.nb) + " @@\n";
        for (const auto& [tipo, linea] : t.lineas) {
            std::string l = linea;
            const bool salto = !l.empty() && l.back() == '\n';
            if (salto) l.pop_back();
            if (!l.empty() && l.back() == '\r') l.pop_back();
            s += tipo, s += l, s += '\n';
            if (!salto) s += "\\ Sin salto de línea al final\n";
        }
    }
    return s;
}

// ------------------------------------------------------------------ transacciones
struct Estado {
    bool existe = false;
    Hash h{};
    uint64_t bytes = 0;
    bool operator==(const Estado& o) const { return existe == o.existe && (!existe || (h == o.h && bytes == o.bytes)); }
};
inline Estado estado_de(bool existe, const std::string& datos) {
    Estado e;
    if (existe) e.existe = true, e.h = Sha256::de(datos.data(), datos.size()), e.bytes = datos.size();
    return e;
}
inline std::string texto_huella(const Estado& e) { return e.existe ? hex(e.h) : std::string("no existe"); }

enum : uint8_t { EDITAR = 1, ESCRIBIR = 2, DESHACER = 3 };      // clase
enum : uint8_t { INTENCION = 1, HECHA = 2, ABORTADA = 3 };      // tipo de asiento

struct Propuesta {
    bool ok = false;
    std::string error;
    uint8_t clase = 0;
    uint64_t objetivo = 0;   // DESHACER: la transacción que se deshace
    std::string ruta;        // canónica
    std::string relativa;    // para enseñar
    Estado pre, post;
    std::string postimagen;  // los bytes que se escribirán (vacío si el archivo se retira)
    std::string diff;        // unificado, para la tarjeta
    int quitadas = 0, puestas = 0;
    size_t veces = 0;        // sustituciones hechas (EDITAR)
    bool diff_minimo = true;
    std::string aviso;
    std::string id;          // huella de (clase, objetivo, ruta, preimagen, postimagen): ESTO es lo que se aprueba
};
inline std::string id_de(const Propuesta& p) {
    Bytes b;
    b.bytes("NGTRANS1", 8), b.u8(p.clase), b.u64(p.objetivo), b.u32(static_cast<uint32_t>(p.ruta.size())), b.bytes(p.ruta.data(), p.ruta.size());
    b.u8(p.pre.existe), b.hash(p.pre.existe ? p.pre.h : Hash{}), b.u8(p.post.existe), b.hash(p.post.existe ? p.post.h : Hash{});
    return hex(Sha256::de(b.b.data(), b.b.size()));
}

struct Asiento {
    uint8_t tipo = 0, clase = 0;
    uint64_t ref = 0;      // INTENCION de DESHACER: la que se deshace; HECHA/ABORTADA: la intención que cierran
    uint64_t tiempo = 0;
    Estado pre, post;
    Hash raiz_anterior{};  // raíz de Merkle de todos los asientos anteriores
    std::string ruta, almacen_pre, nota;
};
inline std::vector<uint8_t> serializar(const Asiento& a) {
    Bytes b;
    b.bytes("NGT1", 4), b.u8(a.tipo), b.u8(a.clase), b.u64(a.ref), b.u64(a.tiempo);
    b.u8(a.pre.existe), b.hash(a.pre.h), b.u64(a.pre.bytes), b.u8(a.post.existe), b.hash(a.post.h), b.u64(a.post.bytes);
    b.hash(a.raiz_anterior);
    for (const std::string* s : {&a.ruta, &a.almacen_pre, &a.nota}) b.u32(static_cast<uint32_t>(s->size())), b.bytes(s->data(), s->size());
    return b.b;
}
inline bool deserializar(const std::vector<uint8_t>& v, Asiento& a) {
    size_t o = 0;
    auto hay = [&](size_t n) { return v.size() - o >= n; };
    auto u8 = [&](uint8_t& x) { if (!hay(1)) return false; x = v[o++]; return true; };
    auto u64 = [&](uint64_t& x) { if (!hay(8)) return false; x = 0; for (int i = 0; i < 8; ++i) x |= static_cast<uint64_t>(v[o++]) << (8 * i); return true; };
    auto hash = [&](Hash& h) { if (!hay(32)) return false; std::memcpy(h.data(), v.data() + o, 32), o += 32; return true; };
    auto estado = [&](Estado& e) { uint8_t x = 0; if (!u8(x) || x > 1 || !hash(e.h) || !u64(e.bytes)) return false; e.existe = x; return true; };
    auto cadena = [&](std::string& s) {
        if (!hay(4)) return false;
        uint32_t n = 0;
        for (int i = 0; i < 4; ++i) n |= static_cast<uint32_t>(v[o++]) << (8 * i);
        if (!hay(n)) return false;
        s.assign(reinterpret_cast<const char*>(v.data()) + o, n), o += n;
        return true;
    };
    if (!hay(4) || std::memcmp(v.data(), "NGT1", 4) != 0) return false;
    o = 4;
    return u8(a.tipo) && a.tipo >= INTENCION && a.tipo <= ABORTADA && u8(a.clase) && a.clase <= DESHACER && u64(a.ref) && u64(a.tiempo) && estado(a.pre) && estado(a.post) &&
           hash(a.raiz_anterior) && cadena(a.ruta) && cadena(a.almacen_pre) && cadena(a.nota) && o == v.size();
}
// el formato del archivo es el de registro.hpp (escribir_paso / leer_registro); aquí se lee de memoria porque
// leer_registro sólo admite una ruta estrecha (fopen) y hace falta saber dónde acaba lo válido
inline void leer_pasos(const std::string& bytes, std::vector<PasoRegistro>& v, size_t& fin_valido) {
    v.clear(), fin_valido = 0;
    for (size_t o = 0;;) {
        uint32_t nd = 0, ne = 0;
        if (bytes.size() - o < 4) break;
        std::memcpy(&nd, bytes.data() + o, 4), o += 4;
        if (nd > (1u << 24) || bytes.size() - o < static_cast<size_t>(nd) + 4) break;
        PasoRegistro p;
        p.datos.assign(bytes.begin() + o, bytes.begin() + o + nd), o += nd;
        std::memcpy(&ne, bytes.data() + o, 4), o += 4;
        if (ne > (1u << 20) || bytes.size() - o < static_cast<size_t>(ne) * 32) break;
        p.estados.resize(ne);
        for (auto& h : p.estados) std::memcpy(h.data(), bytes.data() + o, 32), o += 32;
        v.push_back(std::move(p)), fin_valido = o;
    }
}
inline std::string texto_cabeza(size_t n, const Hash& raiz) { return "NGTRANS-CABEZA 1\n" + std::to_string(n) + "\n" + hex(raiz) + "\n"; }
inline bool leer_cabeza(const std::string& t, size_t& n, std::string& raiz) {
    const std::string c = "NGTRANS-CABEZA 1\n";
    if (t.compare(0, c.size(), c) != 0) return false;
    const size_t e = t.find('\n', c.size());
    if (e == std::string::npos || e == c.size() || e - c.size() > 18 || t.size() != e + 1 + 64 + 1 || t.back() != '\n') return false;
    n = 0;
    for (size_t i = c.size(); i < e; ++i) {
        if (t[i] < '0' || t[i] > '9') return false;
        n = n * 10 + static_cast<size_t>(t[i] - '0');
    }
    raiz = t.substr(e + 1, 64);
    return texto_cabeza(n, Hash{}).size() == t.size();  // sin ceros a la izquierda ni nada de más
}
struct Verificacion {
    bool ok = false;
    size_t asientos = 0, anclados = 0;
    long long abierta = -1;  // intención sin cerrar (sólo puede ser la última)
    std::string motivo;
};
// comprueba el registro entero: formato, cadena (cada asiento lleva la raíz de los anteriores), estructura (cada
// intención se cierra antes de la siguiente) y la cabeza. estricto: la cabeza tiene que anclar TODOS los asientos.
inline Verificacion verificar_bytes(const std::string& registro, const std::string& cabeza, bool hay_cabeza, bool estricto, std::vector<Asiento>* salida = nullptr, Arbol* arbol = nullptr,
                                    size_t* fin_valido = nullptr) {
    Verificacion r;
    std::vector<PasoRegistro> pasos;
    size_t fin = 0;
    leer_pasos(registro, pasos, fin);
    if (fin_valido) *fin_valido = fin;
    if (estricto && fin != registro.size()) { r.motivo = "el registro tiene bytes de más o un asiento cortado en la posición " + std::to_string(fin); return r; }
    Arbol t;
    std::vector<Asiento> v;
    long long abierta = -1;
    for (size_t i = 0; i < pasos.size(); ++i) {
        Asiento a;
        if (!pasos[i].estados.empty() || !deserializar(pasos[i].datos, a)) { r.motivo = "asiento " + std::to_string(i) + " ilegible"; return r; }
        if (a.raiz_anterior != t.raiz()) { r.motivo = "la cadena se rompe en el asiento " + std::to_string(i) + " (alguno anterior no es el que se anotó)"; return r; }
        if (a.tipo == INTENCION) {
            if (abierta >= 0 || a.clase < EDITAR) { r.motivo = "estructura: intención " + std::to_string(i) + " con otra sin cerrar"; return r; }
            if (a.clase == DESHACER && (a.ref >= i || v[a.ref].tipo != INTENCION)) { r.motivo = "estructura: el asiento " + std::to_string(i) + " deshace algo que no existe"; return r; }
            abierta = static_cast<long long>(i);
        } else {
            if (abierta < 0 || a.ref != static_cast<uint64_t>(abierta)) { r.motivo = "estructura: el asiento " + std::to_string(i) + " cierra algo que no está abierto"; return r; }
            abierta = -1;
        }
        t.agregar_hash(pasos[i].hoja());
        v.push_back(std::move(a));
    }
    r.asientos = v.size(), r.abierta = abierta;
    if (hay_cabeza) {
        size_t nc = 0;
        std::string rc;
        if (!leer_cabeza(cabeza, nc, rc)) { r.motivo = "la cabeza del registro es ilegible"; return r; }
        if (nc > v.size()) { r.motivo = "la cabeza ancla " + std::to_string(nc) + " asientos y el registro sólo tiene " + std::to_string(v.size()) + " (se ha cortado)"; return r; }
        if (hex(t.raiz(nc)) != rc) { r.motivo = "la raíz de los primeros " + std::to_string(nc) + " asientos no es la de la cabeza"; return r; }
        r.anclados = nc;
    } else if (estricto && !v.empty()) { r.motivo = "falta la cabeza del registro"; return r; }
    if (estricto && r.anclados != v.size()) { r.motivo = "hay " + std::to_string(v.size() - r.anclados) + " asientos sin anclar por la cabeza"; return r; }
    if (estricto && abierta >= 0) { r.motivo = "hay una intención sin cerrar"; return r; }
    if (salida) *salida = std::move(v);
    if (arbol) *arbol = std::move(t);
    r.ok = true;
    return r;
}

struct Corte {  // sólo para las pruebas: simula que el proceso muere en ese punto
    int punto;
};
struct Hecho {  // una transacción, para enseñar el historial
    uint64_t n = 0;
    uint8_t clase = 0;
    int estado = 0;  // 0 pendiente, 1 hecha, 2 abortada
    bool deshecha = false;
    uint64_t objetivo = 0, tiempo = 0;
    std::string ruta, nota;
    Estado pre, post;
};

class Transacciones {
public:
    bool activa = false;                 // interruptor: apagada no abre ni escribe nada
    uint64_t tope_bytes = 64ull << 20;   // archivo más grande que se toca
    int cortar_en = 0;                   // sólo pruebas: lanza Corte en ese punto de aplicar (1…4)

    // espacio: la carpeta de trabajo (tiene que existir). almacen: donde van preimágenes y registro (se crea; no
    // puede estar dentro del espacio ni contenerlo). Reconcilia lo que un corte dejara a medias.
    bool abrir(const std::string& espacio, const std::string& almacen, std::string* error = nullptr) {
        std::lock_guard<std::mutex> g(m_);
        abierto_ = false, danado_.clear();
        if (!activa) return det::mal(error, "transacciones apagadas (activa = false): no se abre ni se crea nada");
        if (!espacio_final(espacio, esp_, error)) return false;
        std::wstring w;
        if (almacen.empty() || !a_w(almacen, w)) return det::mal(error, "el almacén no es una ruta válida");
#ifdef _WIN32
        std::wstring abs(32768, L'\0');
        const DWORD n = GetFullPathNameW(w.c_str(), static_cast<DWORD>(abs.size()), abs.data(), nullptr);
        if (!n || n >= abs.size()) return det::mal(error, "el almacén no es una ruta válida");
        abs.resize(n);
        while (abs.size() > 3 && abs.back() == L'\\') abs.pop_back();
        if (abs.size() < 4 || abs[1] != L':' || det::cuelga(abs, esp_)) return det::mal(error, "el almacén tiene que estar en un disco local y fuera del espacio de trabajo");
#else
        while (w.size() > 1 && w.back() == L'/') w.pop_back();
        const std::wstring abs = w;
        if (abs[0] != L'/' || abs.size() < 2 || det::cuelga(abs, esp_)) return det::mal(error, "el almacén tiene que ser una ruta completa y estar fuera del espacio de trabajo");
#endif
        bool carpeta = false;
        if (!crear_carpetas(abs) || !det::final_de(abs, alm_, &carpeta) || !carpeta) return det::mal(error, "no se puede crear el almacén");
        if (det::cuelga(alm_, esp_) || det::cuelga(esp_, alm_)) return det::mal(error, "el almacén no puede estar dentro del espacio de trabajo, ni al revés");
        if (!crear_carpetas(alm_ + NG_SEP L"objetos") || !crear_carpetas(alm_ + NG_SEP L"retirados")) return det::mal(error, "no se puede crear el almacén");
        if (!cargar()) return det::mal(error, "registro dañado: " + danado_ + " (no se toca nada hasta revisarlo)");
        abierto_ = true;
        return true;
    }
    bool abierto() const { return abierto_; }
    std::string espacio() const { return a_u8(esp_); }
    RutaDentro ruta(const std::string& r) const { return abierto_ ? ruta_dentro_w(esp_, r) : RutaDentro{}; }

    // sustituye `buscar` por `reemplazar` (una sola aparición, o todas)
    Propuesta proponer_edicion(const std::string& ruta, const std::string& buscar, const std::string& reemplazar, bool todas = false) const {
        std::lock_guard<std::mutex> g(m_);
        Propuesta p;
        p.clase = EDITAR;
        RutaDentro rd;
        std::string pre;
        bool existe = false;
        if (!preparar(ruta, p, rd, pre, existe)) return p;
        if (!existe) return falla(p, "el archivo no existe: para crearlo se escribe entero");
        if (!es_utf8(pre)) return falla(p, "el archivo no es texto UTF-8 (¿UTF-16 o binario?): no se edita por sustitución");
        if (!es_utf8(buscar) || !es_utf8(reemplazar)) return falla(p, "«buscar» o «reemplazar» no son UTF-8 válido");
        Sustitucion s = sustituir(pre, buscar, reemplazar, todas);
        p.veces = s.veces;
        if (!s.ok) return falla(p, s.error);
        return rellenar(p, rd, true, pre, true, std::move(s.post));
    }
    // escribe el archivo entero (lo crea si no existe)
    Propuesta proponer_escritura(const std::string& ruta, const std::string& contenido) const {
        std::lock_guard<std::mutex> g(m_);
        Propuesta p;
        p.clase = ESCRIBIR;
        RutaDentro rd;
        std::string pre;
        bool existe = false;
        if (!preparar(ruta, p, rd, pre, existe)) return p;
        if (contenido.size() > tope_bytes) return falla(p, "el contenido pasa del tope");
        if (existe && pre == contenido) return falla(p, "el archivo ya tiene ese contenido: no cambia nada");
        return rellenar(p, rd, existe, pre, true, contenido);
    }
    // deshace la transacción n (−1: la última hecha que no se haya deshecho)
    Propuesta proponer_deshacer(long long n = -1) const {
        std::lock_guard<std::mutex> g(m_);
        Propuesta p;
        p.clase = DESHACER;
        if (!abierto_) return falla(p, "transacciones sin abrir");
        const std::vector<Hecho> h = historial_();
        const Hecho* x = nullptr;
        if (n < 0) {
            for (auto it = h.rbegin(); it != h.rend() && !x; ++it)
                if (it->clase != DESHACER && it->estado == 1 && !it->deshecha) x = &*it;
            if (!x) return falla(p, "no hay nada que deshacer");
        } else {
            for (const Hecho& y : h)
                if (y.n == static_cast<uint64_t>(n)) x = &y;
            if (!x) return falla(p, "no existe la transacción " + std::to_string(n));
            if (x->clase == DESHACER) return falla(p, "la transacción " + std::to_string(n) + " ya es un deshacer: para rehacer, vuelve a proponer el cambio");
            if (x->estado != 1) return falla(p, "la transacción " + std::to_string(n) + " no llegó a hacerse");
        }
        p.objetivo = x->n;
        RutaDentro rd;
        std::string actual;
        bool existe = false;
        if (!preparar(x->ruta, p, rd, actual, existe)) return p;
        if (rd.canonica != x->ruta) return falla(p, "la ruta de la transacción " + std::to_string(x->n) + " ya no es la misma");
        if (!(estado_de(existe, actual) == x->post))
            return falla(p, "el archivo ya no tiene el contenido que dejó la transacción " + std::to_string(x->n) + (x->deshecha ? " (ya se deshizo)" : " (cambió después): deshaz antes lo posterior, o revísalo a mano"));
        std::string antes;
        if (x->pre.existe) {
            std::wstring w;
            a_w(asientos_[x->n].almacen_pre, w);
            for (auto& c : w)
                if (c == L'/') c = NG_SEPC;
            if (leer(alm_ + NG_SEP + w, antes, tope_bytes) != Lectura::ok || !(estado_de(true, antes) == x->pre))
                return falla(p, "almacén dañado: la preimagen guardada de la transacción " + std::to_string(x->n) + " falta o no tiene su huella");
        }
        return rellenar(p, rd, existe, actual, x->pre.existe, std::move(antes));
    }

    // aplica una propuesta que el usuario aprobó (aprobado = el id que se le enseñó)
    bool aplicar(const Propuesta& p, const std::string& aprobado, std::string* error = nullptr, uint64_t* numero = nullptr) {
        std::lock_guard<std::mutex> g(m_);
        if (!activa) return det::mal(error, "transacciones apagadas");
        if (!abierto_) return det::mal(error, "transacciones sin abrir");
        if (!p.ok) return det::mal(error, "la propuesta no es válida: " + p.error);
        if (aprobado != p.id || p.id != id_de(p)) return det::mal(error, "la aprobación no corresponde a esta propuesta");
        if (p.post.existe ? !(estado_de(true, p.postimagen) == p.post) : !p.postimagen.empty()) return det::mal(error, "lo que se va a escribir no tiene la huella aprobada");
        if (p.clase < EDITAR || p.clase > DESHACER || (!p.pre.existe && !p.post.existe)) return det::mal(error, "propuesta sin sentido");
        if (!cerrar_pendiente(error)) return false;
        if (cabeza_atrasada_ && !escribir_cabeza()) return det::mal(error, "no se puede escribir en el registro de deshacer (¿disco lleno?): no se toca nada");
        const RutaDentro rd = ruta_dentro_w(esp_, p.ruta);
        if (!rd.dentro || rd.canonica != p.ruta || rd.es_carpeta) return det::mal(error, "la ruta ya no queda dentro del espacio de trabajo o ha cambiado: " + rd.motivo);
        std::wstring rw;
        a_w(p.ruta, rw);
        std::string actual, e;
        const Lectura l = leer(rw, actual, tope_bytes, &e);
        if (l == Lectura::error) return det::mal(error, e);
        const Estado ea = estado_de(l == Lectura::ok, actual);
        if (!(ea == p.pre))
            return det::mal(error, "el archivo cambió desde que se propuso (se esperaba " + texto_huella(p.pre).substr(0, 16) + ", hay " + texto_huella(ea).substr(0, 16) + "): no se toca");
        Asiento a;
        a.tipo = INTENCION, a.clase = p.clase, a.ref = p.objetivo, a.tiempo = static_cast<uint64_t>(std::time(nullptr)), a.pre = p.pre, a.post = p.post, a.ruta = p.ruta;
        const uint64_t n = asientos_.size();
        if (p.pre.existe) {
            if (p.post.existe) {
                a.almacen_pre = "objetos/" + hex(p.pre.h);
                if (!guardar_objeto(actual, p.pre.h, error)) return false;
            } else {  // se retira el archivo: él mismo es la preimagen
                std::string nombre = a_u8(rw.substr(rw.find_last_of(NG_SEPC) + 1));
                if (nombre.size() > 120) nombre.resize(120);
                while (!nombre.empty() && (static_cast<unsigned char>(nombre.back()) & 0xC0) == 0x80) nombre.pop_back();  // no cortar un carácter
                a.almacen_pre = "retirados/" + std::to_string(n) + "_" + hex(p.pre.h).substr(0, 16) + "_" + nombre;
            }
        }
        corte(1);
        if (!anadir(a, error)) return false;
        corte(2);
        bool ok;
        if (p.post.existe) ok = crear_carpetas(rw.substr(0, rw.find_last_of(NG_SEPC))) && guardar(rw, p.postimagen.data(), p.postimagen.size(), &e);
        else {
            std::wstring d;
            a_w(a.almacen_pre, d);
            for (auto& c : d)
                if (c == L'/') c = NG_SEPC;
#ifdef _WIN32
            ok = MoveFileExW(largo(rw).c_str(), largo(alm_ + NG_SEP + d).c_str(), MOVEFILE_WRITE_THROUGH) != 0;
            if (!ok) e = "no se pudo llevar el archivo al almacén (error " + std::to_string(GetLastError()) + ")";
#else
            ok = det::mover_sin_pisar(rw, alm_ + NG_SEP + d);
            if (!ok) e = std::string("no se pudo llevar el archivo al almacén: ") + std::strerror(errno);
#endif
        }
        corte(3);
        std::string nota;
        bool igual = false;
        const uint8_t como = resolver(a, ok ? "" : e, nota, ok, &igual);  // lo que diga el disco
        Asiento c;
        c.tipo = como, c.ref = n, c.tiempo = static_cast<uint64_t>(std::time(nullptr)), c.nota = nota;
        std::string er;
        if (!anadir(c, &er)) return det::mal(error, er + (como == HECHA ? " (el cambio sí se hizo; se anotará antes del siguiente)" : ""));
        corte(4);
        escribir_cabeza();  // si falla, se repite antes de la siguiente transacción
        if (como != HECHA) return det::mal(error, "no se pudo escribir: " + nota + (igual ? " (el archivo sigue como estaba)" : " (revisa el archivo: puede haber cambiado)"));
        if (numero) *numero = n;
        return true;
    }
    // el botón «Deshacer»: pulsarlo sobre una transacción concreta es aprobar su propuesta
    bool deshacer(long long n = -1, std::string* error = nullptr, uint64_t* numero = nullptr) {
        const Propuesta p = proponer_deshacer(n);
        if (!p.ok) return det::mal(error, p.error);
        return aplicar(p, p.id, error, numero);
    }

    std::vector<Hecho> historial() const {
        std::lock_guard<std::mutex> g(m_);
        return historial_();
    }
    std::string cabeza() const {  // «n:raíz»: enseñarla o guardarla fuera ancla el historial
        std::lock_guard<std::mutex> g(m_);
        return std::to_string(asientos_.size()) + ":" + hex(arbol_.raiz());
    }
    // relee del disco y comprueba registro y cabeza; con_almacen: además, que cada preimagen guardada tiene su huella
    bool verificar(std::string* informe = nullptr, bool con_almacen = false) const {
        std::lock_guard<std::mutex> g(m_);
        if (!abierto_) return det::mal(informe, "sin abrir");
        std::string reg, cab;
        const Lectura lr = leer(alm_ + NG_SEP L"registro.ngr", reg, 1ull << 31), lc = leer(alm_ + NG_SEP L"registro.cabeza", cab, 1u << 16);
        if (lr == Lectura::error || lc == Lectura::error) return det::mal(informe, "no se puede leer el registro");
        std::vector<Asiento> v;
        const Verificacion r = verificar_bytes(reg, cab, lc == Lectura::ok, true, &v);
        if (!r.ok) return det::mal(informe, r.motivo);
        size_t objetos = 0;
        if (con_almacen)
            for (size_t i = 0; i < v.size(); ++i) {
                if (v[i].tipo != INTENCION || v[i].almacen_pre.empty()) continue;
                const bool retirado = v[i].almacen_pre.compare(0, 10, "retirados/") == 0;
                if (retirado && (i + 1 >= v.size() || v[i + 1].tipo != HECHA)) continue;  // no llegó a retirarse
                std::wstring w;
                a_w(v[i].almacen_pre, w);
                for (auto& c : w)
                    if (c == L'/') c = NG_SEPC;
                std::string d;
                if (leer(alm_ + NG_SEP + w, d, tope_bytes) != Lectura::ok || !(estado_de(true, d) == v[i].pre))
                    return det::mal(informe, "almacén: la preimagen de la transacción " + std::to_string(i) + " falta o no tiene su huella");
                ++objetos;
            }
        if (informe) *informe = std::to_string(r.asientos) + " asientos, cadena y cabeza bien" + (con_almacen ? ", " + std::to_string(objetos) + " preimágenes con su huella" : "");
        return true;
    }

private:
    mutable std::mutex m_;
    std::wstring esp_, alm_;
    bool abierto_ = false;
    std::string danado_;
    bool cabeza_atrasada_ = false;  // hay asientos que la cabeza escrita todavía no ancla
    std::vector<Asiento> asientos_;
    Arbol arbol_;

    static Propuesta falla(Propuesta& p, const std::string& m) {
        p.ok = false, p.error = m;
        return p;
    }
    void corte(int punto) const {
        if (cortar_en == punto) throw Corte{punto};
    }
    bool preparar(const std::string& ruta, Propuesta& p, RutaDentro& rd, std::string& pre, bool& existe) const {
        if (!abierto_) return falla(p, "transacciones sin abrir"), false;
        rd = ruta_dentro_w(esp_, ruta);
        if (!rd.dentro) return falla(p, "ruta fuera del espacio de trabajo: " + rd.motivo), false;
        if (rd.es_carpeta) return falla(p, "es una carpeta, no un archivo"), false;
        std::wstring rw;
        a_w(rd.canonica, rw);
        std::string e;
        const Lectura l = leer(rw, pre, tope_bytes, &e);
        if (l == Lectura::error) return falla(p, e), false;
        existe = l == Lectura::ok;
        return true;
    }
    Propuesta rellenar(Propuesta& p, const RutaDentro& rd, bool existia, const std::string& pre, bool existira, std::string post) const {
        p.ruta = rd.canonica, p.relativa = rd.relativa;
        p.pre = estado_de(existia, pre), p.post = estado_de(existira, post);
        const bool texto = es_utf8(pre) && es_utf8(post) && pre.find('\0') == std::string::npos && post.find('\0') == std::string::npos;
        if (texto) {
            const Diff d = diferenciar(pre, post);
            p.quitadas = d.quitadas, p.puestas = d.puestas, p.diff_minimo = d.minimo;
            p.diff = texto_diff(d, rd.relativa, existia, existira);
            const auto cr = [](const std::string& t) { size_t n = 0; for (size_t i = 1; i < t.size(); ++i) n += t[i] == '\n' && t[i - 1] == '\r'; return n; };
            const size_t ca = cr(pre), cb = cr(post);
            if (ca || cb) p.diff += "# finales de línea CRLF: " + std::to_string(ca) + " antes, " + std::to_string(cb) + " después\n";
        } else
            p.diff = "(no es texto UTF-8: " + std::to_string(pre.size()) + " → " + std::to_string(post.size()) + " bytes)\n";
        if (rd.enlaces > 1) p.aviso = "este archivo tiene " + std::to_string(rd.enlaces) + " nombres (enlace duro): al reemplazarlo, los otros nombres conservan el contenido viejo";
        p.postimagen = std::move(post);
        p.id = id_de(p);
        p.ok = true;
        return p;
    }
    bool guardar_objeto(const std::string& datos, const Hash& h, std::string* error) {
        const std::string hx = hex(h);
        const std::wstring ruta = alm_ + NG_SEP L"objetos" NG_SEP + std::wstring(hx.begin(), hx.end());
        std::string ya;
        const Lectura l = leer(ruta, ya, tope_bytes);
        if (l == Lectura::ok) return Sha256::de(ya.data(), ya.size()) == h ? true : det::mal(error, "almacén dañado: un objeto guardado no tiene su huella");
        if (l == Lectura::error) return det::mal(error, "no se puede leer el almacén");
        std::string e;
        return guardar(ruta, datos.data(), datos.size(), &e) ? true : det::mal(error, "no se pudo guardar la preimagen: " + e);
    }
    bool anadir(Asiento a, std::string* error) {
        a.raiz_anterior = arbol_.raiz();
        PasoRegistro p;
        p.datos = serializar(a);
#ifdef _WIN32
        std::FILE* f = _wfopen(largo(alm_ + NG_SEP L"registro.ngr").c_str(), L"ab");
        if (!f) return det::mal(error, "no se puede abrir el registro");
        const long long habia = _fseeki64(f, 0, SEEK_END) == 0 ? _ftelli64(f) : -1;
        bool ok = habia >= 0 && escribir_paso(f, p) && std::fflush(f) == 0 && _commit(_fileno(f)) == 0;
#else
        std::FILE* f = std::fopen(a_u8(alm_ + NG_SEP L"registro.ngr").c_str(), "abe");
        if (!f) return det::mal(error, "no se puede abrir el registro");
        const long long habia = ::fseeko(f, 0, SEEK_END) == 0 ? static_cast<long long>(::ftello(f)) : -1;
        bool ok = habia >= 0 && escribir_paso(f, p) && std::fflush(f) == 0 && ::fsync(::fileno(f)) == 0;
#endif
        std::fclose(f);
        if (!ok) {  // sin restos: lo que se anotara detrás de un asiento a medias dejaría el registro ilegible
            if (habia >= 0 && !recortar(static_cast<uint64_t>(habia))) abierto_ = false, danado_ = "quedó un asiento a medias en el registro: vuelve a abrir Quetzal";
            return det::mal(error, "no se pudo anotar en el registro (¿disco lleno?)");
        }
        arbol_.agregar_hash(p.hoja());
        asientos_.push_back(std::move(a));
        cabeza_atrasada_ = true;
        return true;
    }
    bool recortar(uint64_t fin) const {
        const std::wstring rr = alm_ + NG_SEP L"registro.ngr";
#ifdef _WIN32
        HANDLE h = CreateFileW(largo(rr).c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER z{};
        z.QuadPart = static_cast<LONGLONG>(fin);
        const bool ok = h != INVALID_HANDLE_VALUE && SetFilePointerEx(h, z, nullptr, FILE_BEGIN) && SetEndOfFile(h) && FlushFileBuffers(h);
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#else
        const int h = ::open(a_u8(rr).c_str(), O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
        const bool ok = h >= 0 && ::ftruncate(h, static_cast<off_t>(fin)) == 0 && ::fsync(h) == 0;
        if (h >= 0) ::close(h);
#endif
        return ok;
    }
    // una intención que se quedó abierta en esta misma sesión (falló anotar su cierre): se cierra antes de seguir
    bool cerrar_pendiente(std::string* error) {
        if (asientos_.empty() || asientos_.back().tipo != INTENCION) return true;
        const Asiento a = asientos_.back();
        std::string nota;
        Asiento c;
        c.tipo = resolver(a, "", nota), c.ref = asientos_.size() - 1, c.tiempo = static_cast<uint64_t>(std::time(nullptr));
        c.nota = "cerrada con retraso" + (nota.empty() ? std::string() : ": " + nota);
        if (!anadir(c, error)) return false;
        escribir_cabeza();
        return true;
    }
    bool escribir_cabeza() {
        const std::string t = texto_cabeza(asientos_.size(), arbol_.raiz());
        const bool ok = guardar(alm_ + NG_SEP L"registro.cabeza", t.data(), t.size());
        cabeza_atrasada_ = !ok;
        return ok;
    }
    // ¿cómo quedó de verdad la intención `a`? HECHA si el archivo es la postimagen, ABORTADA si es la preimagen (o
    // cualquier otra cosa, con nota). escrita: la escritura dio bien (si ahora no se puede leer, p. ej. por el antivirus, cuenta
    // como hecha); igual: el archivo sigue siendo la preimagen
    uint8_t resolver(const Asiento& a, const std::string& fallo, std::string& nota, bool escrita = false, bool* igual = nullptr) const {
        std::wstring rw;
        a_w(a.ruta, rw);
        std::string actual;
        const Lectura l = leer(rw, actual, tope_bytes);
        const Estado e = estado_de(l == Lectura::ok, actual);
        if (l != Lectura::error && e == a.post) return HECHA;
        if (l == Lectura::error && escrita) return nota = "escrita, pero no se pudo releer para comprobarla", HECHA;
        if (l != Lectura::error && e == a.pre) {
            if (igual) *igual = true;
            nota = fallo.empty() ? "no llegó a escribirse" : fallo;
            return ABORTADA;
        }
        nota = "estado desconocido: el archivo no es ni la preimagen ni la postimagen" + (fallo.empty() ? std::string() : " (" + fallo + ")");
        return ABORTADA;
    }
    std::vector<Hecho> historial_() const {
        std::vector<Hecho> v;
        std::unordered_map<uint64_t, size_t> donde;
        for (size_t i = 0; i < asientos_.size(); ++i) {
            const Asiento& a = asientos_[i];
            if (a.tipo == INTENCION) {
                Hecho h;
                h.n = i, h.clase = a.clase, h.objetivo = a.ref, h.tiempo = a.tiempo, h.ruta = a.ruta, h.pre = a.pre, h.post = a.post;
                donde[i] = v.size();
                v.push_back(std::move(h));
            } else if (donde.count(a.ref)) {
                Hecho& h = v[donde[a.ref]];
                h.estado = a.tipo == HECHA ? 1 : 2, h.nota = a.nota;
                if (a.tipo == HECHA && h.clase == DESHACER && donde.count(h.objetivo)) v[donde[h.objetivo]].deshecha = true;
            }
        }
        return v;
    }
    // lee registro y cabeza, comprueba, y cierra lo que un corte dejara a medias
    bool cargar() {
        asientos_.clear(), arbol_ = Arbol{};
        std::string reg, cab;
        const std::wstring rr = alm_ + NG_SEP L"registro.ngr";
        const Lectura lr = leer(rr, reg, 1ull << 31), lc = leer(alm_ + NG_SEP L"registro.cabeza", cab, 1u << 16);
        if (lr == Lectura::error || lc == Lectura::error) return danado_ = "no se puede leer", false;
        if (lr == Lectura::no_existe) return lc == Lectura::ok ? (danado_ = "hay cabeza pero falta el registro", false) : true;
        size_t fin = 0;
        const Verificacion r = verificar_bytes(reg, cab, lc == Lectura::ok, false, &asientos_, &arbol_, &fin);
        if (!r.ok) return danado_ = r.motivo, asientos_.clear(), arbol_ = Arbol{}, false;
        // sin anclar sólo puede quedar lo de un corte: una intención y, como mucho, su cierre
        if (r.asientos - r.anclados > 2 || (lc != Lectura::ok && r.asientos > 2))
            return danado_ = lc == Lectura::ok ? "hay asientos que la cabeza no ancla" : "falta la cabeza del registro", asientos_.clear(), arbol_ = Arbol{}, false;
        if (fin < reg.size()) {  // un asiento cortado al final: se aparta (no se borra) y se recorta el archivo ahí
            const std::string cola = reg.substr(fin);
            crear_carpetas(alm_ + NG_SEP L"colas_rotas");
            if (!guardar(alm_ + NG_SEP L"colas_rotas" NG_SEP L"cola_" + std::to_wstring(asientos_.size()) + L"_" + std::to_wstring(NG_TIC()), cola.data(), cola.size()))
                return danado_ = "no se pudo apartar un asiento cortado (¿disco lleno?)", false;
            if (!recortar(fin)) return danado_ = "no se pudo recortar un asiento cortado", false;
        }
        if (r.abierta >= 0) {
            const Asiento a = asientos_[static_cast<size_t>(r.abierta)];
            std::string nota;
            Asiento c;
            c.tipo = resolver(a, "", nota), c.ref = static_cast<uint64_t>(r.abierta), c.tiempo = static_cast<uint64_t>(std::time(nullptr));
            c.nota = "reconciliada tras un corte" + (nota.empty() ? std::string() : ": " + nota);
            std::string e;
            if (!anadir(c, &e)) return danado_ = e, false;
        }
        if (r.anclados != asientos_.size() || lc != Lectura::ok) escribir_cabeza();
        return true;
    }
};

}  // namespace ng::piezas::trans
