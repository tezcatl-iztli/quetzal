// nucleo/espera_socket.hpp — tiempos de espera de un socket en milisegundos (docs/130)
// Windows quiere un DWORD en milisegundos y Linux un timeval: con un DWORD, Linux lo rechaza y no hay límite.
#pragma once
namespace ng {
inline void espera_socket(SOCKET s, int cual, unsigned ms) {  // cual: SO_RCVTIMEO o SO_SNDTIMEO
#ifdef _WIN32
    const DWORD t = ms;
#else
    const timeval t{static_cast<time_t>(ms / 1000), static_cast<suseconds_t>(ms % 1000 * 1000)};
#endif
    setsockopt(s, SOL_SOCKET, cual, reinterpret_cast<const char*>(&t), sizeof t);
}
}  // namespace ng
