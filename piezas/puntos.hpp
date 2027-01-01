// piezas/puntos.hpp — puntos de restauración de la carpeta de trabajo (docs/83 §3)
//
// Idea. Lo que hace un comando dentro de la caja (AppContainer: sin red, sin leer lo del usuario, sólo escribe en la
// carpeta de trabajo) sólo puede cambiar la carpeta de trabajo. Si ese cambio siempre se puede deshacer, la orden no
// necesita la aprobación del usuario: el riesgo lo acota Windows (lo que puede tocar) y esta pieza (que se puede volver
// atrás), no una clasificación del comando. Es la «ejecución reversible» de los sistemas transaccionales (TxOS, Porter et
// al. 2009) hecha con un almacén por contenido, como los objetos de git: cada punto es un manifiesto (ruta → SHA-256) y
// cada contenido se guarda una sola vez.
//
//   tomar(motivo)  recorre la carpeta (sin seguir enlaces), lee cada archivo UNA vez calculando su SHA-256 mientras lo
//                  copia al almacén (si cambia a mitad, lo guardado y la huella siguen siendo lo mismo), y escribe el
//                  manifiesto. Con más de `max_archivos` o `max_bytes` no hay punto (y la orden debe pedir tarjeta).
//   restaurar(n)   toma antes un punto («antes de volver al n»: volver también se deshace), recalcula la huella de lo que
//                  hay (no se fía de fechas ni tamaños), borra lo que sobra, escribe lo que falta o difiere (archivo
//                  temporal + renombrar: nunca a través de un enlace duro) y no entra nunca en un punto de análisis
//                  (unión o enlace simbólico). Al final comprueba que la carpeta coincide con el punto.
//
// Interruptor: `Opciones::activa` nace apagada. Cabecera sola, C++20, sólo Windows.
#pragma once
#ifndef _WIN32
#include "posix/puntos.hpp"  // docs/116: fuera de Windows, la misma cara y todo falla cerrado
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "registro.hpp"

namespace puntos {
namespace fs = std::filesystem;

inline std::string u8(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}
inline std::wstring w16(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

struct Entrada {
    char tipo = 'a';         // a: archivo, d: carpeta, e: enlace (no se sigue ni se restaura)
    uint64_t bytes = 0;
    std::string sha = "-";   // del contenido (archivos)
    std::wstring rel;        // relativa a la carpeta de trabajo, con «\»
};
struct Punto {
    uint64_t n = 0;
    std::string fecha, motivo;
    std::vector<Entrada> e;
    uint64_t bytes = 0, archivos = 0;
};
struct Opciones {
    bool activa = false;
    size_t max_archivos = 20000;
    uint64_t max_bytes = 256ull << 20;
    size_t guardar = 60;                               // puntos que se conservan (los más viejos se olvidan)
    std::vector<std::wstring> excluir = {L".tmp"};     // nombres en la raíz que no cuentan (temporales de los comandos)
};

class Almacen {
public:
    Opciones O;
    // espacio: la carpeta de trabajo; dir: dónde vive el almacén (FUERA de la carpeta de trabajo)
    bool abrir(const Opciones& o, const std::wstring& espacio, const std::wstring& dir, std::string& err) {
        O = o;
        if (!O.activa) { err = "los puntos están apagados"; return false; }
        esp_ = fs::absolute(fs::path(espacio)).wstring(), dir_ = fs::absolute(fs::path(dir)).wstring();
        std::error_code ec;
        fs::create_directories(fs::path(dir_) / L"objetos", ec);
        fs::create_directories(fs::path(dir_) / L"puntos", ec);
        if (ec) { err = "no se pudo crear el almacén de puntos"; return false; }
        for (auto it = fs::directory_iterator(fs::path(dir_) / L"puntos", ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
            const std::wstring nombre = it->path().stem().wstring();
            if (it->path().extension() == L".txt") ultimo_ = std::max<uint64_t>(ultimo_, std::wcstoull(nombre.c_str(), nullptr, 10));
        }
        return true;
    }
    uint64_t ultimo() const { return ultimo_; }

    // Toma un punto. Devuelve false (y por qué) si la carpeta excede los topes o algo no se pudo guardar.
    // reutilizar: si la carpeta está igual que en el último punto, no se escribe otro (n = el último, *nuevo = false)
    bool tomar(const std::string& motivo, uint64_t& n, std::string& err, double* ms = nullptr, bool olvidar = true, bool reutilizar = false, bool* nuevo = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        if (nuevo) *nuevo = true;
        Punto P;
        if (!recorrer(P, true, err)) return false;
        if (reutilizar && ultimo_) {
            Punto U;
            std::string e2;
            if (leer(ultimo_, U, e2) && U.e.size() == P.e.size() &&
                std::equal(U.e.begin(), U.e.end(), P.e.begin(), [](const Entrada& a, const Entrada& b) { return a.tipo == b.tipo && a.sha == b.sha && a.rel == b.rel; })) {
                n = ultimo_;
                if (nuevo) *nuevo = false;
                if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }
        }
        P.n = ++ultimo_, P.motivo = motivo, P.fecha = ahora();
        if (!escribir_manifiesto(P, err)) { --ultimo_; return false; }
        n = P.n;
        if (olvidar) olvidar_viejos();
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }
    bool leer(uint64_t n, Punto& P, std::string& err) const {
        std::ifstream f(fs::path(dir_) / L"puntos" / nombre_punto(n), std::ios::binary);
        if (!f) { err = "no existe el punto " + std::to_string(n); return false; }
        P = Punto{};
        P.n = n;
        bool marcado = false, entero = false;
        for (std::string l; std::getline(f, l);) {
            if (l == "#formato\t2") marcado = true;
            else if (l.rfind("#fin\t", 0) == 0) entero = std::strtoull(l.c_str() + 5, nullptr, 10) == P.e.size();
            else if (l.rfind("#fecha\t", 0) == 0) P.fecha = l.substr(7);
            else if (l.rfind("#motivo\t", 0) == 0) P.motivo = l.substr(8);
            else if (l.size() > 2 && l[0] != '#') {
                std::istringstream in(l);
                std::string t, b, s, r;
                std::getline(in, t, '\t'), std::getline(in, b, '\t'), std::getline(in, s, '\t'), std::getline(in, r);
                Entrada E;
                E.tipo = t.empty() ? 'a' : t[0], E.bytes = std::strtoull(b.c_str(), nullptr, 10), E.sha = s, E.rel = w16(r);
                if (E.tipo == 'a') P.bytes += E.bytes, ++P.archivos;
                P.e.push_back(E);
            }
        }
        if (marcado && !entero) { err = "el punto " + std::to_string(n) + " quedó cortado al guardarse"; return false; }
        return true;
    }
    std::vector<uint64_t> lista() const {
        std::vector<uint64_t> v;
        std::error_code ec;
        for (auto it = fs::directory_iterator(fs::path(dir_) / L"puntos", ec); !ec && it != fs::directory_iterator(); it.increment(ec))
            if (it->path().extension() == L".txt") v.push_back(std::wcstoull(it->path().stem().wstring().c_str(), nullptr, 10));
        std::sort(v.begin(), v.end());
        return v;
    }
    // Qué cambia de a a b, en texto («+ nuevo», «− borrado», «~ cambiado»); como mucho `max` líneas.
    std::string diferencias(const Punto& a, const Punto& b, size_t max = 30) const {
        std::map<std::wstring, const Entrada*> A, B;
        for (const auto& e : a.e) A[minus(e.rel)] = &e;
        for (const auto& e : b.e) B[minus(e.rel)] = &e;
        std::string r;
        size_t k = 0, total = 0;
        auto pon = [&](const char* s, const Entrada& e) {
            ++total;
            if (k++ < max) r += std::string(s) + " " + u8(e.rel) + (e.tipo == 'd' ? "\\" : "") + "\n";
        };
        for (const auto& [kk, e] : B) {
            auto it = A.find(kk);
            if (it == A.end()) pon("+", *e);
            else if (e->tipo == 'a' && (it->second->tipo != 'a' || it->second->sha != e->sha)) pon("~", *e);
        }
        for (const auto& [kk, e] : A)
            if (!B.count(kk)) pon("−", *e);
        if (total > max) r += "… y " + std::to_string(total - max) + " más\n";
        return r;
    }

    // Vuelve la carpeta de trabajo al punto n. informe: qué hizo; antes: el punto que se tomó antes de volver.
    bool restaurar(uint64_t n, std::string& informe, uint64_t& antes, std::string& err) {
        Punto M;
        if (!leer(n, M, err)) return false;
        // sin olvidar viejos todavía: el punto n (y sus contenidos) no deben desaparecer a mitad de la vuelta
        if (!tomar("antes de volver al punto " + std::to_string(n), antes, err, nullptr, false)) { err = "no se pudo guardar el estado actual antes de volver: " + err; return false; }
        Punto H;
        if (!leer(antes, H, err)) return false;
        std::map<std::wstring, const Entrada*> objetivo, hay;
        for (const auto& e : M.e) objetivo[minus(e.rel)] = &e;
        for (const auto& e : H.e) hay[minus(e.rel)] = &e;
        size_t borrados = 0, escritos = 0, carpetas = 0, fallos = 0;
        std::string problemas;
        auto mal = [&](const std::string& q) { ++fallos; if (problemas.size() < 1500) problemas += "  " + q + "\n"; };
        // 1. lo que sobra (lo más hondo primero; un enlace se quita como enlace, sin entrar)
        std::vector<const Entrada*> sobran;
        for (const auto& [k, e] : hay)
            if (!objetivo.count(k) || objetivo[k]->tipo != e->tipo || (e->tipo == 'e' && objetivo[k]->sha != e->sha)) sobran.push_back(e);  // docs/130: un enlace que no cambió se queda
        std::sort(sobran.begin(), sobran.end(), [](const Entrada* a, const Entrada* b) { return a->rel.size() > b->rel.size(); });
        for (const Entrada* e : sobran) {
            const std::wstring p = esp_ + L"\\" + e->rel;
            if (!camino_sin_enlaces(e->rel, false)) { mal("no se toca (hay un enlace en el camino): " + u8(e->rel)); continue; }
            const DWORD at = GetFileAttributesW(p.c_str());
            if (at == INVALID_FILE_ATTRIBUTES) continue;
            bool ok;
            if (at & FILE_ATTRIBUTE_DIRECTORY) ok = (at & FILE_ATTRIBUTE_REPARSE_POINT) ? RemoveDirectoryW(p.c_str()) : borrar_arbol(p);
            else {
                if (at & FILE_ATTRIBUTE_READONLY) SetFileAttributesW(p.c_str(), at & ~FILE_ATTRIBUTE_READONLY);
                ok = DeleteFileW(p.c_str());
            }
            if (ok) ++borrados;
            else mal("no se pudo borrar " + u8(e->rel) + " (error " + std::to_string(GetLastError()) + ")");
        }
        // 2. carpetas que faltan (lo menos hondo primero)
        std::vector<const Entrada*> dirs;
        for (const auto& e : M.e) if (e.tipo == 'd') dirs.push_back(&e);
        std::sort(dirs.begin(), dirs.end(), [](const Entrada* a, const Entrada* b) { return a->rel.size() < b->rel.size(); });
        for (const Entrada* e : dirs) {
            const std::wstring p = esp_ + L"\\" + e->rel;
            if (!camino_sin_enlaces(e->rel, true)) { mal("no se toca (hay un enlace en el camino): " + u8(e->rel)); continue; }
            if (GetFileAttributesW(p.c_str()) == INVALID_FILE_ATTRIBUTES) {
                if (CreateDirectoryW(p.c_str(), nullptr)) ++carpetas;
                else mal("no se pudo crear la carpeta " + u8(e->rel));
            }
        }
        // 3. archivos que faltan o difieren (la huella de lo que hay es la recién calculada, no una fecha)
        for (const auto& e : M.e) {
            if (e.tipo != 'a') continue;
            auto it = hay.find(minus(e.rel));
            if (it != hay.end() && it->second->tipo == 'a' && it->second->sha == e.sha) continue;
            if (!camino_sin_enlaces(e.rel, false)) { mal("no se toca (hay un enlace en el camino): " + u8(e.rel)); continue; }
            const std::wstring p = esp_ + L"\\" + e.rel, tmp = p + L".~punto";
            if (!CopyFileW(objeto(e.sha).c_str(), tmp.c_str(), FALSE)) { mal("falta el contenido guardado de " + u8(e.rel)); continue; }
            SetFileAttributesW(tmp.c_str(), FILE_ATTRIBUTE_NORMAL);
            uint64_t nb = 0;
            if (huella(tmp, nb) != e.sha) { mal("el contenido guardado de " + u8(e.rel) + " está dañado: se deja el de ahora"); DeleteFileW(tmp.c_str()); continue; }
            const DWORD at = GetFileAttributesW(p.c_str());
            if (at != INVALID_FILE_ATTRIBUTES && (at & FILE_ATTRIBUTE_READONLY)) SetFileAttributesW(p.c_str(), at & ~FILE_ATTRIBUTE_READONLY);
            if (MoveFileExW(tmp.c_str(), p.c_str(), MOVEFILE_REPLACE_EXISTING)) ++escritos;
            else { mal("no se pudo escribir " + u8(e.rel) + " (¿abierto por otro programa?)"); DeleteFileW(tmp.c_str()); }
        }
        // 4. comprobación: la carpeta debe coincidir con el punto
        Punto D;
        std::string e2;
        bool igual = false;
        if (recorrer(D, false, e2)) {
            std::map<std::wstring, std::string> a, b;  // los enlaces no se restauran ni cuentan
            for (const auto& x : M.e) if (x.tipo != 'e') a[minus(x.rel)] = std::string(1, x.tipo) + x.sha;
            for (const auto& x : D.e) if (x.tipo != 'e') b[minus(x.rel)] = std::string(1, x.tipo) + x.sha;
            igual = a == b;
        }
        olvidar_viejos();
        std::string enlaces;
        for (const auto& e : M.e)
            if (e.tipo == 'e' && GetFileAttributesW((esp_ + L"\\" + e.rel).c_str()) == INVALID_FILE_ATTRIBUTES && enlaces.size() < 1500) enlaces += "  " + u8(e.rel) + "\n";
        informe = "Vuelta al punto " + std::to_string(n) + " (" + M.fecha + ", «" + M.motivo + "»): " + std::to_string(escritos) + " archivos escritos, " + std::to_string(borrados) +
                  " borrados, " + std::to_string(carpetas) + " carpetas creadas. " + (igual ? "La carpeta coincide con el punto." : "AVISO: la carpeta NO coincide del todo con el punto.") +
                  " Lo de antes de volver quedó en el punto " + std::to_string(antes) + ".";
        if (!enlaces.empty()) informe += "\nEnlaces que había y no se reponen:\n" + enlaces;
        if (fallos) informe += "\nProblemas:\n" + problemas;
        return igual && !fallos;
    }

private:
    std::wstring esp_, dir_;
    uint64_t ultimo_ = 0;

    static std::wstring minus(std::wstring s) {
        CharLowerBuffW(s.data(), static_cast<DWORD>(s.size()));
        return s;
    }
    static std::string ahora() {
        SYSTEMTIME t;
        GetLocalTime(&t);
        char b[32];
        std::snprintf(b, sizeof b, "%04u-%02u-%02u %02u:%02u:%02u", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
        return b;
    }
    static std::wstring nombre_punto(uint64_t n) {
        wchar_t b[32];
        std::swprintf(b, 32, L"%08llu.txt", static_cast<unsigned long long>(n));
        return b;
    }
    std::wstring objeto(const std::string& sha) const { return (fs::path(dir_) / L"objetos" / w16(sha.substr(0, 2)) / w16(sha)).wstring(); }

    // ¿algún componente de la ruta (dentro de la carpeta de trabajo) es un enlace? incluir_ultimo: también el último
    bool camino_sin_enlaces(const std::wstring& rel, bool incluir_ultimo) const {
        std::wstring p = esp_;
        if (GetFileAttributesW(p.c_str()) & FILE_ATTRIBUTE_REPARSE_POINT) return false;
        size_t i = 0;
        while (i < rel.size()) {
            size_t j = rel.find(L'\\', i);
            const bool ultimo = j == std::wstring::npos;
            if (ultimo) j = rel.size();
            p += L"\\" + rel.substr(i, j - i);
            if (!ultimo || incluir_ultimo) {
                const DWORD at = GetFileAttributesW(p.c_str());
                if (at != INVALID_FILE_ATTRIBUTES && (at & FILE_ATTRIBUTE_REPARSE_POINT)) return false;
            }
            i = j + 1;
        }
        return true;
    }
    // docs/130: a dónde lleva un enlace, como SHA-256 de sus datos de reanálisis («-» si no se pueden leer: cuenta como cambiado)
    static std::string destino_enlace(const std::wstring& p) {
        HANDLE f = CreateFileW(p.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (f == INVALID_HANDLE_VALUE) return "-";
        std::vector<char> b(16384);  // MAXIMUM_REPARSE_DATA_BUFFER_SIZE
        DWORD n = 0;
        const BOOL ok = DeviceIoControl(f, FSCTL_GET_REPARSE_POINT, nullptr, 0, b.data(), static_cast<DWORD>(b.size()), &n, nullptr);
        CloseHandle(f);
        return ok && n ? ng::piezas::hex(ng::piezas::Sha256::de(b.data(), n)) : "-";
    }
    static bool borrar_arbol(const std::wstring& p) {  // sin seguir enlaces: un enlace de dentro se quita como enlace
        WIN32_FIND_DATAW d;
        HANDLE h = FindFirstFileExW((p + L"\\*").c_str(), FindExInfoBasic, &d, FindExSearchNameMatch, nullptr, 0);
        if (h != INVALID_HANDLE_VALUE) {
            do {
                const std::wstring n = d.cFileName;
                if (n == L"." || n == L"..") continue;
                const std::wstring q = p + L"\\" + n;
                if (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                    if (d.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) RemoveDirectoryW(q.c_str());
                    else borrar_arbol(q);
                } else {
                    if (d.dwFileAttributes & FILE_ATTRIBUTE_READONLY) SetFileAttributesW(q.c_str(), FILE_ATTRIBUTE_NORMAL);
                    DeleteFileW(q.c_str());
                }
            } while (FindNextFileW(h, &d));
            FindClose(h);
        }
        return RemoveDirectoryW(p.c_str());
    }
    // Lee el archivo una vez: huella y copia al almacén a la vez. sha vacío si no se pudo leer.
    std::string guardar_contenido(const std::wstring& p, uint64_t& bytes) const {
        HANDLE f = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (f == INVALID_HANDLE_VALUE) return {};
        LARGE_INTEGER t{};
        if (GetFileSizeEx(f, &t) && t.QuadPart <= (8 << 20)) {  // pequeño: una lectura a memoria; se escribe sólo si el contenido es nuevo
            std::string datos;
            std::vector<char> b(1 << 16);
            DWORD n = 0;
            BOOL leido;
            while ((leido = ReadFile(f, b.data(), static_cast<DWORD>(b.size()), &n, nullptr)) && n) datos.append(b.data(), n);
            CloseHandle(f);
            if (!leido) return {};
            bytes = datos.size();
            const std::string sha = ng::piezas::hex(ng::piezas::Sha256::de(datos.data(), datos.size()));
            const std::wstring dest = objeto(sha);
            if (GetFileAttributesW(dest.c_str()) != INVALID_FILE_ATTRIBUTES) return sha;
            std::error_code ec;
            fs::create_directories(fs::path(dest).parent_path(), ec);
            const std::wstring tmp = dest + L".tmp_" + std::to_wstring(GetCurrentThreadId());
            {
                std::ofstream o(fs::path(tmp), std::ios::binary);
                o.write(datos.data(), static_cast<std::streamsize>(datos.size()));
                o.close();
                if (!o) { DeleteFileW(tmp.c_str()); return {}; }
            }
            if (!MoveFileExW(tmp.c_str(), dest.c_str(), 0)) { DeleteFileW(tmp.c_str()); if (GetFileAttributesW(dest.c_str()) == INVALID_FILE_ATTRIBUTES) return {}; }
            return sha;
        }
        const std::wstring tmp = (fs::path(dir_) / L"objetos" / (L"tmp_" + std::to_wstring(GetCurrentThreadId()) + L"_" + std::to_wstring(GetTickCount64()))).wstring();
        HANDLE o = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (o == INVALID_HANDLE_VALUE) { CloseHandle(f); return {}; }
        ng::piezas::Sha256 s;
        std::vector<char> b(1 << 20);
        DWORD n = 0;
        bytes = 0;
        bool ok = true;
        BOOL leido;
        while ((leido = ReadFile(f, b.data(), static_cast<DWORD>(b.size()), &n, nullptr)) && n) {
            s.poner(b.data(), n), bytes += n;
            DWORD w = 0;
            if (!WriteFile(o, b.data(), n, &w, nullptr) || w != n) { ok = false; break; }
        }
        ok = ok && leido;
        CloseHandle(f), CloseHandle(o);
        if (!ok) { DeleteFileW(tmp.c_str()); return {}; }
        const std::string sha = ng::piezas::hex(s.final());
        const std::wstring dest = objeto(sha);
        std::error_code ec;
        fs::create_directories(fs::path(dest).parent_path(), ec);
        if (GetFileAttributesW(dest.c_str()) != INVALID_FILE_ATTRIBUTES) DeleteFileW(tmp.c_str());  // ya estaba (mismo contenido)
        else if (!MoveFileExW(tmp.c_str(), dest.c_str(), 0)) { DeleteFileW(tmp.c_str()); if (GetFileAttributesW(dest.c_str()) == INVALID_FILE_ATTRIBUTES) return {}; }
        return sha;
    }
    // Recorre la carpeta de trabajo sin seguir enlaces. guardar: copia los contenidos al almacén (si no, sólo la huella).
    bool recorrer(Punto& P, bool guardar, std::string& err) const {
        std::vector<std::wstring> pendientes = {L""};
        while (!pendientes.empty()) {
            const std::wstring rel = pendientes.back();
            pendientes.pop_back();
            const std::wstring base = rel.empty() ? esp_ : esp_ + L"\\" + rel;
            WIN32_FIND_DATAW d;
            HANDLE h = FindFirstFileExW((base + L"\\*").c_str(), FindExInfoBasic, &d, FindExSearchNameMatch, nullptr, FIND_FIRST_EX_LARGE_FETCH);
            if (h == INVALID_HANDLE_VALUE) {
                if (GetLastError() == ERROR_FILE_NOT_FOUND) continue;
                err = "no se puede leer la carpeta " + u8(base);
                return false;
            }
            do {
                const std::wstring n = d.cFileName;
                if (n == L"." || n == L"..") continue;
                if (rel.empty()) {
                    bool fuera = false;
                    for (const auto& x : O.excluir) fuera = fuera || minus(x) == minus(n);
                    if (fuera) continue;
                }
                if (n.size() > 7 && n.compare(n.size() - 7, 7, L".~punto") == 0) continue;  // restos de una vuelta a medias
                Entrada E;
                E.rel = rel.empty() ? n : rel + L"\\" + n;
                if (d.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) E.tipo = 'e', E.sha = destino_enlace(base + L"\\" + n);
                else if (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) E.tipo = 'd', pendientes.push_back(E.rel);
                else {
                    E.tipo = 'a';
                    const uint64_t tam = (static_cast<uint64_t>(d.nFileSizeHigh) << 32) | d.nFileSizeLow;
                    if (P.bytes + tam > O.max_bytes) { FindClose(h); err = "la carpeta de trabajo pasa de " + std::to_string(O.max_bytes >> 10) + " KB"; return false; }
                    const std::wstring p = base + L"\\" + n;
                    if (guardar) E.sha = guardar_contenido(p, E.bytes);
                    else E.sha = huella(p, E.bytes);
                    if (E.sha.empty()) { FindClose(h); err = "no se pudo leer " + u8(E.rel); return false; }
                    P.bytes += E.bytes, ++P.archivos;
                }
                P.e.push_back(E);
                if (P.e.size() > O.max_archivos) { FindClose(h); err = "la carpeta de trabajo tiene más de " + std::to_string(O.max_archivos) + " entradas"; return false; }
            } while (FindNextFileW(h, &d));
            FindClose(h);
        }
        std::sort(P.e.begin(), P.e.end(), [](const Entrada& a, const Entrada& b) { return a.rel < b.rel; });
        return true;
    }
    static std::string huella(const std::wstring& p, uint64_t& bytes) {
        HANDLE f = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (f == INVALID_HANDLE_VALUE) return {};
        ng::piezas::Sha256 s;
        std::vector<char> b(1 << 20);
        DWORD n = 0;
        bytes = 0;
        BOOL leido;
        while ((leido = ReadFile(f, b.data(), static_cast<DWORD>(b.size()), &n, nullptr)) && n) s.poner(b.data(), n), bytes += n;
        CloseHandle(f);
        if (!leido) return {};
        return ng::piezas::hex(s.final());
    }
    bool escribir_manifiesto(const Punto& P, std::string& err) const {
        const fs::path f = fs::path(dir_) / L"puntos" / nombre_punto(P.n), tmp = f.wstring() + L".tmp";
        {
            std::ofstream o(tmp, std::ios::binary);
            o << "#formato\t2\n#punto\t" << P.n << "\n#fecha\t" << P.fecha << "\n#motivo\t" << P.motivo << "\n";
            for (const auto& e : P.e) o << e.tipo << '\t' << e.bytes << '\t' << e.sha << '\t' << u8(e.rel) << '\n';
            o << "#fin\t" << P.e.size() << '\n';  // docs/128: sin esta línea, el punto quedó cortado y no se usa
            o.close();
            if (!o) { DeleteFileW(tmp.c_str()); err = "no se pudo escribir el punto (¿disco lleno?)"; return false; }
        }
        if (!MoveFileExW(tmp.c_str(), f.c_str(), MOVEFILE_REPLACE_EXISTING)) { err = "no se pudo guardar el punto"; return false; }
        return true;
    }
    // Olvida los puntos más viejos y los contenidos que ya no usa ningún punto (marcar y barrer).
    void olvidar_viejos() {
        auto v = lista();
        if (v.size() <= O.guardar) return;
        for (size_t i = 0; i + O.guardar < v.size(); ++i) DeleteFileW((fs::path(dir_) / L"puntos" / nombre_punto(v[i])).c_str());
        std::set<std::string> vivos;
        for (size_t i = v.size() - O.guardar; i < v.size(); ++i) {
            Punto P;
            std::string e;
            if (!leer(v[i], P, e)) return;  // ante la duda no se borra nada
            for (const auto& x : P.e) if (x.tipo == 'a') vivos.insert(x.sha);
        }
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(fs::path(dir_) / L"objetos", ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec))
            if (it->is_regular_file() && it->path().filename().wstring().rfind(L"tmp_", 0) != 0 && it->path().filename().wstring().find(L".tmp_") == std::wstring::npos &&
                !vivos.count(u8(it->path().filename().wstring())))
                DeleteFileW(it->path().c_str());
    }
};

}  // namespace puntos
#endif  // _WIN32
