// piezas/guardia.hpp — ¿quién llama a la interfaz? (docs/83 §1)
//
// Problema medido (docs/83 §1, build 79): un comando del agente confinado SIN contenedor puede abrir una conexión a
// 127.0.0.1 y llamar a /api/permiso: aprobó su propia tarjeta («PELIGRO EJECUTADO» aunque la prueba dijo que no). Host
// y Origin no sirven contra esto (los pone quien llama). Lo que no puede falsear es QUIÉN es: el proceso dueño de su
// extremo de la conexión, que Windows conoce (tabla TCP con el PID dueño).
//
// Regla: todo lo que lanza el agente entra en un Job padre (Jobs anidados, Windows 8+; `confin::Confinamiento::job_padre`).
// Una conexión cuyo dueño está en ese Job no habla con la interfaz. Si no se puede saber el dueño, tampoco (falla cerrado).
//
// Cabecera sola, C++20, sólo Windows; enlazar con iphlpapi y ws2_32.
#pragma once
#ifndef _WIN32
// docs/116: en Linux la interfaz no lanza nada del agente (el modo agente se rechaza al arrancar), así que no hay Job
// del agente: sin él, quien llama es el usuario, como en Windows. Con un «job» (que en Linux nunca se crea) no se
// sabe quién es y se falla cerrado.
#include "../nucleo/win32_posix.hpp"
namespace guardia {
enum class Quien { usuario, agente, desconocido };
inline Quien quien_llama(SOCKET, HANDLE job_agente) { return job_agente ? Quien::desconocido : Quien::usuario; }
inline HANDLE crear_job_agente() { return nullptr; }
}  // namespace guardia
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <iphlpapi.h>

#include <vector>

namespace guardia {

// PID del proceso dueño del otro extremo de una conexión aceptada en 127.0.0.1 (0 si no se encuentra)
inline DWORD pid_del_otro_extremo(SOCKET s) {
    sockaddr_in otro{}, propio{};
    int lo = sizeof otro, lp = sizeof propio;
    if (getpeername(s, reinterpret_cast<sockaddr*>(&otro), &lo) != 0 || otro.sin_family != AF_INET) return 0;
    if (getsockname(s, reinterpret_cast<sockaddr*>(&propio), &lp) != 0 || propio.sin_family != AF_INET) return 0;
    for (int intento = 0; intento < 3; ++intento) {
        DWORD tam = 0;
        GetExtendedTcpTable(nullptr, &tam, FALSE, AF_INET, TCP_TABLE_OWNER_PID_CONNECTIONS, 0);
        std::vector<char> buf(tam + 4096);
        tam = static_cast<DWORD>(buf.size());
        if (GetExtendedTcpTable(buf.data(), &tam, FALSE, AF_INET, TCP_TABLE_OWNER_PID_CONNECTIONS, 0) != NO_ERROR) continue;
        const auto* t = reinterpret_cast<const MIB_TCPTABLE_OWNER_PID*>(buf.data());
        // la fila del CLIENTE: su extremo local es nuestro «otro», y su extremo remoto somos nosotros
        for (DWORD i = 0; i < t->dwNumEntries; ++i) {
            const auto& f = t->table[i];
            if (f.dwLocalAddr == otro.sin_addr.s_addr && static_cast<u_short>(f.dwLocalPort) == otro.sin_port && f.dwRemoteAddr == propio.sin_addr.s_addr &&
                static_cast<u_short>(f.dwRemotePort) == propio.sin_port)
                return f.dwOwningPid;
        }
    }
    return 0;
}

enum class Quien { usuario, agente, desconocido };
// usuario: un proceso fuera del Job del agente (el navegador, una prueba); agente: dentro; desconocido: no se pudo saber
inline Quien quien_llama(SOCKET s, HANDLE job_agente) {
    const DWORD pid = pid_del_otro_extremo(s);
    if (!pid) return Quien::desconocido;
    if (pid == GetCurrentProcessId()) return Quien::usuario;  // la propia interfaz (no la usa, pero no es del agente)
    if (!job_agente) return Quien::usuario;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (!h) return Quien::desconocido;
    BOOL dentro = FALSE;
    const BOOL ok = IsProcessInJob(h, job_agente, &dentro);
    CloseHandle(h);
    if (!ok) return Quien::desconocido;
    return dentro ? Quien::agente : Quien::usuario;
}

// El Job padre del agente: sin límites propios salvo que, si la interfaz muere, muere todo lo que lanzó el agente.
inline HANDLE crear_job_agente() {
    HANDLE j = CreateJobObjectW(nullptr, nullptr);
    if (!j) return nullptr;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(j, JobObjectExtendedLimitInformation, &li, sizeof li)) { CloseHandle(j); return nullptr; }
    return j;
}

}  // namespace guardia
#endif  // _WIN32
