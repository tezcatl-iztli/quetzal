// Yóllotl Quetzalcoatl (Claude) — nucleo/motor/forma_modelo.hpp  (docs/112: el núcleo separado del modelo)
// Lo que el núcleo le pide a un modelo (familias/<modelo>/forma.hpp) para comprobar que el archivo que se abre es de ese
// modelo: los números de la cabecera NXLM2. El núcleo no sabe de Qwen; sólo compara. Si no coinciden, lo dice al cargar.
#pragma once
#include <string>

#include "../nxlm2.hpp"

namespace ng::motor {

struct FormaModelo {
    const char* familia;
    unsigned vocab, oculto, capas, cabezas_q, cabezas_kv, dim_cabeza, expertos, activos, inter_moe, intervalo_atn;
};

// "" si la cabecera coincide; si no, qué campos difieren (o que no hay cabecera, como en algunos índices viejos).
// Un campo en 0 es «no declarado» (la cabecera de los .nexllm de este proyecto sólo declara vocabulario, ancho y capas):
// no cuenta como diferencia. `declarados` dice cuántos se pudieron comprobar.
inline std::string contrastar(const FormaModelo& f, const nxlm2::Cabecera& c, int* declarados = nullptr) {
    if (c.magia == 0 && c.vocab == 0 && c.capas == 0) return "el archivo no trae cabecera NXLM2: no se puede comprobar";
    std::string r;
    int nd = 0;
    auto campo = [&](const char* n, unsigned a, unsigned b) {
        if (b == 0) return;
        ++nd;
        if (a != b) r += std::string(r.empty() ? "" : ", ") + n + " " + std::to_string(b) + " (el modelo espera " + std::to_string(a) + ")";
    };
    campo("vocabulario", f.vocab, c.vocab), campo("ancho", f.oculto, c.oculto), campo("capas", f.capas, c.capas);
    campo("cabezas q", f.cabezas_q, c.cabezas_q), campo("cabezas kv", f.cabezas_kv, c.cabezas_kv), campo("dim. cabeza", f.dim_cabeza, c.dim_cabeza);
    campo("expertos", f.expertos, c.expertos), campo("activos", f.activos, c.activos), campo("intermedio MoE", f.inter_moe, c.inter_moe);
    campo("intervalo de atención", f.intervalo_atn, c.intervalo_atn);
    if (declarados) *declarados = nd;
    return r;
}

}  // namespace ng::motor
