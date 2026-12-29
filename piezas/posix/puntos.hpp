// Nex Gen (Claude) — piezas/posix/puntos.hpp  (docs/116)
// La cara de piezas/puntos.hpp fuera de Windows. Los puntos de restauración sólo los usa el agente con --libertad si,
// que en Linux se rechaza al arrancar; aquí no se abre, no se toma ni se restaura nada.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace puntos {

struct Entrada {
    char tipo = 'a';
    uint64_t bytes = 0;
    std::string sha = "-";
    std::wstring rel;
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
    size_t guardar = 60;
    std::vector<std::wstring> excluir = {L".tmp"};
};

class Almacen {
public:
    Opciones O;
    bool abrir(const Opciones& o, const std::wstring&, const std::wstring&, std::string& err) { return O = o, no(err); }
    uint64_t ultimo() const { return 0; }
    bool tomar(const std::string&, uint64_t& n, std::string& err, double* ms = nullptr, bool = true, bool = false, bool* nuevo = nullptr) {
        n = 0;
        if (ms) *ms = 0;
        if (nuevo) *nuevo = false;
        return no(err);
    }
    bool leer(uint64_t, Punto&, std::string& err) const { return no(err); }
    std::vector<uint64_t> lista() const { return {}; }
    std::string diferencias(const Punto&, const Punto&, size_t = 30) const { return {}; }
    bool restaurar(uint64_t, std::string&, uint64_t& antes, std::string& err) {
        antes = 0;
        return no(err);
    }

private:
    static bool no(std::string& err) {
        err = "los puntos de restauración no están disponibles en Linux (docs/116)";
        return false;
    }
};

}  // namespace puntos
