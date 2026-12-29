// Nex Gen (Claude) — herramientas/conectores/mcp_servidor.hpp  (docs/94 C1)
// Lo mínimo para que un programa sea un conector: lee peticiones JSON-RPC 2.0 por la entrada estándar (una por línea),
// contesta initialize, tools/list y tools/call por la salida estándar, y termina al ver fin de archivo.
// Es el subconjunto de MCP (Model Context Protocol, transporte stdio) que usa Quetzal.
#pragma once
#include <cstdio>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "../../nucleo/json.hpp"

namespace mcp {

inline std::string js(const std::string& s) {
    std::string r = "\"";
    for (unsigned char c : s) {
        if (c == '"') r += "\\\"";
        else if (c == '\\') r += "\\\\";
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            r += b;
        } else r += static_cast<char>(c);
    }
    return r + "\"";
}

struct Param {
    std::string nombre, tipo, descripcion;  // tipo JSON Schema: string, integer, number, boolean
    bool requerido = false;
    std::vector<std::string> valores;
};
struct Herramienta {
    std::string nombre, descripcion;
    std::vector<Param> params;
    // devuelve el texto; error = true si la herramienta falló (isError)
    std::function<std::string(const ng::json::Valor& args, bool& error)> hacer;
};

inline std::string esquema(const Herramienta& h) {
    std::string p = "{", req = "[";
    for (size_t i = 0; i < h.params.size(); ++i) {
        const auto& x = h.params[i];
        p += (i ? "," : "") + js(x.nombre) + ":{\"type\":" + js(x.tipo) + ",\"description\":" + js(x.descripcion);
        if (!x.valores.empty()) {
            p += ",\"enum\":[";
            for (size_t k = 0; k < x.valores.size(); ++k) p += (k ? "," : "") + js(x.valores[k]);
            p += "]";
        }
        p += "}";
        if (x.requerido) req += (req.size() > 1 ? "," : "") + js(x.nombre);
    }
    return "{\"type\":\"object\",\"properties\":" + p + "},\"required\":" + req + "]}";
}

// el bucle del servidor: devuelve 0 al llegar al fin de la entrada
inline int servir(const std::string& nombre, const std::string& version, const std::vector<Herramienta>& hs) {
    std::string linea;
    while (std::getline(std::cin, linea)) {
        if (!linea.empty() && linea.back() == '\r') linea.pop_back();
        ng::json::Valor v;
        if (linea.empty() || !ng::json::leer(linea, v) || !v.es_objeto()) continue;
        const ng::json::Valor* id = v["id"];
        const std::string m = v["method"] && v["method"]->es_cadena() ? v["method"]->texto : "";
        if (!id) continue;  // notificación
        const std::string sid = id->es_cadena() ? js(id->texto) : std::to_string(id->entero(0));
        std::string res;
        if (m == "initialize")
            res = "{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":" + js(nombre) + ",\"version\":" + js(version) + "}}";
        else if (m == "tools/list") {
            res = "{\"tools\":[";
            for (size_t i = 0; i < hs.size(); ++i)
                res += (i ? "," : "") + std::string("{\"name\":") + js(hs[i].nombre) + ",\"description\":" + js(hs[i].descripcion) + ",\"inputSchema\":" + esquema(hs[i]) + "}";
            res += "]}";
        } else if (m == "tools/call") {
            const ng::json::Valor* p = v["params"];
            const std::string n = p && (*p)["name"] && (*p)["name"]->es_cadena() ? (*p)["name"]->texto : "";
            static const ng::json::Valor vacio;
            const ng::json::Valor* a = p ? (*p)["arguments"] : nullptr;
            const Herramienta* h = nullptr;
            for (const auto& x : hs)
                if (x.nombre == n) h = &x;
            if (!h) {
                std::cout << "{\"jsonrpc\":\"2.0\",\"id\":" << sid << ",\"error\":{\"code\":-32602,\"message\":" << js("herramienta desconocida: " + n) << "}}\n" << std::flush;
                continue;
            }
            bool error = false;
            const std::string t = h->hacer(a ? *a : vacio, error);
            res = "{\"content\":[{\"type\":\"text\",\"text\":" + js(t) + "}],\"isError\":" + (error ? "true" : "false") + "}";
        } else {
            std::cout << "{\"jsonrpc\":\"2.0\",\"id\":" << sid << ",\"error\":{\"code\":-32601,\"message\":" << js("método desconocido: " + m) << "}}\n" << std::flush;
            continue;
        }
        std::cout << "{\"jsonrpc\":\"2.0\",\"id\":" << sid << ",\"result\":" << res << "}\n" << std::flush;
    }
    return 0;
}

inline std::string arg(const ng::json::Valor& a, const char* k) {
    const ng::json::Valor* x = a[k];
    if (!x) return "";
    return x->es_cadena() ? x->texto : x->plano();
}

}  // namespace mcp
