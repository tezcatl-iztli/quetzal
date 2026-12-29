// Nex Gen (Claude) — piezas/guardar_atomico.hpp  (pieza desacoplable; docs/24 §4)
// Origen: AetherSymplecta, `save_aeth_atomic` (persistence_recorder.hpp) y `hal_write_atomic` (platform_hal.hpp).
// Escalón sobre el original (defectos que tenía, medidos en el código):
//   · no comprobaba el resultado de FlushFileBuffers  → aquí, si falla, no se reemplaza nada;
//   · `save_aeth_file` no era atómico y la cabecera quedaba fuera del CRC → aquí el contenido entero se relee del disco
//     y se compara por CRC32C (SSE4.2) antes de reemplazar;
//   · el .bak se hacía con CopyFile, sin flush (y lo sobrescribía) → aquí la copia es un ENLACE DURO al archivo viejo
//     (sin copiar bytes) y sólo si la copia no existe: nunca se borra ni se sobrescribe nada;
//   · en POSIX no hacía fsync del directorio → aquí sí.
// Garantía: tras un corte en cualquier momento, `ruta` tiene el contenido viejo entero o el nuevo entero; nunca una
// mezcla. Para archivos de GB (el .ngc) no se usa esto (pediría el doble de espacio): el contenedor escribe la cabecera
// al final, con una barrera FlushFileBuffers antes (nucleo/contenedor.hpp).
//   ng::piezas::guardar_atomico(ruta, datos, n, copia = "", &error)
#pragma once
#include <nmmintrin.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ng::piezas {

inline uint32_t crc32c_atomico(const void* p, size_t n, uint32_t c = 0) {
    const auto* b = static_cast<const uint8_t*>(p);
    uint64_t x = ~c & 0xFFFFFFFFu;
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t v;
        std::memcpy(&v, b, 8);
        x = _mm_crc32_u64(x, v);
    }
    uint32_t y = static_cast<uint32_t>(x);
    for (; n; --n) y = _mm_crc32_u8(y, *b++);
    return ~y;
}

namespace detalle_atomico {
inline bool mal(std::string* e, const std::string& m) {
    if (e) *e = m;
    return false;
}
#ifdef _WIN32
// Poner el temporal en su sitio. Si otro programa tiene el archivo abierto un instante (antivirus, editor), Windows dice
// «acceso denegado» o «en uso»: se reintenta hasta 8 veces, 0,36 s en total.
template <class F>
inline bool con_reintentos(F mover) {
    for (DWORD i = 1;; ++i) {
        if (mover()) return true;
        const DWORD e = GetLastError();
        if (i > 8 || (e != ERROR_ACCESS_DENIED && e != ERROR_SHARING_VIOLATION)) return SetLastError(e), false;
        Sleep(10 * i);
    }
}
#endif
}  // namespace detalle_atomico

// Escribe `n` bytes en `ruta` de forma atómica. Si `copia` no está vacía y `ruta` existe, el archivo viejo queda como
// `copia` (si `copia` ya existe, no se hace nada y se devuelve error: no se sobrescribe ninguna copia).
inline bool guardar_atomico(const std::string& ruta, const void* datos, size_t n, const std::string& copia = "", std::string* error = nullptr) {
    using detalle_atomico::mal;
    const uint32_t crc = crc32c_atomico(datos, n);
#ifdef _WIN32
    static std::atomic<unsigned> cuenta{0};  // dos guardados en el mismo tic del reloj no chocan
    const std::string tmp = ruta + ".tmp_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(GetTickCount64()) + "_" + std::to_string(cuenta++);
    HANDLE h = CreateFileA(tmp.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_FLAG_WRITE_THROUGH, nullptr);
    if (h == INVALID_HANDLE_VALUE) return mal(error, "no se puede crear " + tmp);
    bool ok = true;
    const auto* p = static_cast<const uint8_t*>(datos);
    for (size_t o = 0; o < n && ok;) {
        const DWORD k = static_cast<DWORD>(std::min<size_t>(n - o, 1u << 26));
        DWORD w = 0;
        ok = WriteFile(h, p + o, k, &w, nullptr) && w == k, o += k;
    }
    ok = ok && FlushFileBuffers(h);
    // relectura: lo que quedó en el archivo es lo pedido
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
    if (!ok) return mal(error, "fallo al escribir o al releer " + tmp + " (queda ahí; " + ruta + " no se tocó)");
    if (!copia.empty() && GetFileAttributesA(ruta.c_str()) != INVALID_FILE_ATTRIBUTES) {
        // enlace duro (nota de Gemini, §8): la copia es otro nombre del mismo archivo y `ruta` no falta en ningún momento.
        // Sin enlaces duros (FAT, exFAT) se copian los bytes. Ninguno de los dos sobrescribe una copia que ya exista.
        if (!CreateHardLinkA(copia.c_str(), ruta.c_str(), nullptr) && (GetLastError() == ERROR_ALREADY_EXISTS || !CopyFileA(ruta.c_str(), copia.c_str(), TRUE)))
            return mal(error, "no se pudo dejar la copia " + copia + " (¿ya existe?); " + ruta + " no se tocó, lo nuevo está en " + tmp);
    }
    if (!detalle_atomico::con_reintentos([&] { return MoveFileExA(tmp.c_str(), ruta.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0; }))
        return mal(error, "no se pudo poner " + tmp + " en " + ruta);
    return true;
#else
    static std::atomic<unsigned> cuenta{0};  // si un guardado falló y dejó su temporal, el siguiente no choca con él
    const std::string tmp = ruta + ".tmp_" + std::to_string(getpid()) + "_" + std::to_string(cuenta++);
    const int fd = open(tmp.c_str(), O_RDWR | O_CREAT | O_EXCL, 0644);
    if (fd < 0) return mal(error, "no se puede crear " + tmp);
    bool ok = true;
    const auto* p = static_cast<const uint8_t*>(datos);
    for (size_t o = 0; o < n && ok;) {
        const ssize_t w = write(fd, p + o, n - o);
        ok = w > 0, o += w > 0 ? static_cast<size_t>(w) : 0;
    }
    ok = ok && fsync(fd) == 0;
    if (ok) {
        std::vector<uint8_t> b(n);
        ok = pread(fd, b.data(), n, 0) == static_cast<ssize_t>(n) && crc32c_atomico(b.data(), n) == crc;
    }
    close(fd);
    if (!ok) return mal(error, "fallo al escribir o al releer " + tmp);
    if (!copia.empty() && access(ruta.c_str(), F_OK) == 0) {
        if (access(copia.c_str(), F_OK) == 0 || link(ruta.c_str(), copia.c_str()) != 0) return mal(error, "no se pudo dejar la copia " + copia);
    }
    if (rename(tmp.c_str(), ruta.c_str()) != 0) return mal(error, "no se pudo poner " + tmp + " en " + ruta);
    std::string dir = ruta.substr(0, ruta.find_last_of('/') == std::string::npos ? 0 : ruta.find_last_of('/'));
    if (dir.empty()) dir = ".";
    const int dfd = open(dir.c_str(), O_RDONLY);
    if (dfd >= 0) fsync(dfd), close(dfd);  // el renombrado, en el disco
    return true;
#endif
}

}  // namespace ng::piezas
