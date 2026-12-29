// Nex Gen (Claude) — piezas/posix/lectura.hpp  (docs/116)
// La cara de piezas/lectura.hpp fuera de Windows: la lectura declarada es una entrada para el SID de un AppContainer,
// que en Linux no existe. Todo falla cerrado.
#pragma once
#include "huella.hpp"

#include <string>
#include <vector>

namespace lectura {
namespace fs = std::filesystem;

struct Objeto {
    std::wstring ruta;
    bool carpeta = false;
    std::wstring dacl, puesta;
};
struct Opciones {
    bool activa = false;
    size_t max_objetos = 4000;
};

class Concesion {
public:
    std::string id, estado = "vacía";
    std::vector<Objeto> objetos;
    std::vector<std::string> declaradas;
    std::wstring manifiesto;

    bool preparar(const Opciones&, const huella::Zonas&, const std::vector<std::string>&, std::string& error) { return no(error); }
    bool abrir(PSID, const std::wstring&, std::string& error) { return no(error); }
    bool cerrar(std::string& error) { return no(error); }
    std::string resumen(size_t = 8) const { return {}; }
    bool guardar_manifiesto() const { return false; }
    bool cargar(const std::wstring&) { return false; }
    static size_t recuperar(const std::wstring&, std::string&) { return 0; }  // en Linux nunca se abrió ninguna

private:
    static bool no(std::string& error) {
        error = "la lectura declarada no está disponible en Linux (docs/116)";
        return false;
    }
};

}  // namespace lectura
