// Nex Gen (Claude) — piezas/macarrones.hpp  (pieza desacoplable; docs/94 C4)
// Permisos que sólo se pueden ESTRECHAR: capacidades con condiciones encadenadas por HMAC («macarrones», Birgisson,
// Pearce, Taly, Erlingsson, Lentczner y Mezger, NDSS 2014).
//
//   firma₀ = HMAC(clave, id);   firmaᵢ₊₁ = HMAC(firmaᵢ, condiciónᵢ)
//
// Quien tiene un permiso puede AÑADIR condiciones (calcula la firma nueva con la que tiene) pero no quitarlas: para
// quitar la última haría falta la firma anterior, y HMAC no deja sacarla de la siguiente. Verificar sólo necesita la
// clave raíz y el contexto de la llamada: no hay base de datos de permisos. Es lo que hace falta para pasar un permiso a
// una subtarea o a otro conector: se le da con más condiciones (menos tiempo, un solo dominio) y nunca puede ampliarlo.
//
// Condiciones (una por línea; cualquier otra forma NO se cumple: se falla cerrado):
//   clave=valor        el contexto tiene exactamente ese valor          (conector=calculadora, platica=2026…)
//   clave en a|b|c     el valor del contexto es uno de ésos             (dominio en es.wikipedia.org|wikipedia.org)
//   antes=T            ahora < T (segundos de época)
//   efectos<=a|b       los efectos pedidos (lista en el contexto, «|») son un subconjunto de a|b
// HMAC-SHA256 de RFC 2104 con el SHA-256 de piezas/registro.hpp. Comparación de firmas en tiempo constante.
// Lo que NO hace: revocar antes de tiempo (para eso, cambiar la clave raíz: caen todos) ni contar usos.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "registro.hpp"

namespace ng::piezas::macarrones {

inline Hash hmac(const uint8_t* clave, size_t nc, const std::string& datos) {
    uint8_t k[64] = {};
    if (nc > 64) {
        const Hash h = Sha256::de(clave, nc);
        std::copy(h.begin(), h.end(), k);
    } else
        std::copy(clave, clave + nc, k);
    uint8_t ip[64], op[64];
    for (int i = 0; i < 64; ++i) ip[i] = k[i] ^ 0x36, op[i] = k[i] ^ 0x5c;
    Sha256 s;
    s.poner(ip, 64), s.poner(datos.data(), datos.size());
    const Hash in = s.final();
    s.poner(op, 64), s.poner(in.data(), in.size());
    return s.final();
}
inline Hash hmac(const Hash& clave, const std::string& datos) { return hmac(clave.data(), clave.size(), datos); }

struct Macarron {
    std::string id;
    std::vector<std::string> condiciones;
    Hash firma{};
};

inline Macarron acunar(const Hash& clave_raiz, const std::string& id) {
    Macarron m;
    m.id = id;
    m.firma = hmac(clave_raiz, id);
    return m;
}
// sólo estrecha: la firma nueva sale de la que ya tiene
inline Macarron atenuar(Macarron m, const std::string& condicion) {
    m.firma = hmac(m.firma, condicion);
    m.condiciones.push_back(condicion);
    return m;
}

struct Contexto {
    std::map<std::string, std::string> valores;  // conector, herramienta, dominio, platica, …
    std::vector<std::string> efectos;            // los que pide la llamada
    long long ahora = 0;
};

namespace detalle {
inline std::vector<std::string> partir(const std::string& s, char sep) {
    std::vector<std::string> v;
    size_t a = 0;
    for (size_t b; (b = s.find(sep, a)) != std::string::npos; a = b + 1) v.push_back(s.substr(a, b - a));
    v.push_back(s.substr(a));
    return v;
}
inline bool clave_valida(const std::string& k) {
    if (k.empty()) return false;
    for (char c : k)
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return false;
    return true;
}
}  // namespace detalle

// ¿se cumple la condición en este contexto? Lo que no se entiende no se cumple.
inline bool cumple(const std::string& c, const Contexto& x, std::string* porque = nullptr) {
    using namespace detalle;
    auto no = [&](const std::string& p) { if (porque) *porque = p; return false; };
    if (c.rfind("antes=", 0) == 0) {
        char* fin = nullptr;
        const long long t = std::strtoll(c.c_str() + 6, &fin, 10);
        if (!fin || *fin) return no("condición mal formada: " + c);
        return x.ahora < t ? true : no("caducó (" + c + ")");
    }
    if (c.rfind("efectos<=", 0) == 0) {
        const auto perm = partir(c.substr(9), '|');
        for (const auto& e : x.efectos) {
            bool esta = false;
            for (const auto& p : perm) esta = esta || p == e;
            if (!esta) return no("el efecto «" + e + "» no está permitido (" + c + ")");
        }
        return true;
    }
    const size_t en = c.find(" en ");
    if (en != std::string::npos) {
        const std::string k = c.substr(0, en);
        if (!clave_valida(k)) return no("condición mal formada: " + c);
        const auto it = x.valores.find(k);
        if (it == x.valores.end()) return no("falta «" + k + "» en el contexto");
        for (const auto& v : partir(c.substr(en + 4), '|'))
            if (v == it->second) return true;
        return no("«" + k + "» = «" + it->second + "» no está en la lista (" + c + ")");
    }
    const size_t eq = c.find('=');
    if (eq != std::string::npos) {
        const std::string k = c.substr(0, eq);
        if (!clave_valida(k)) return no("condición mal formada: " + c);
        const auto it = x.valores.find(k);
        if (it == x.valores.end()) return no("falta «" + k + "» en el contexto");
        return it->second == c.substr(eq + 1) ? true : no("«" + k + "» = «" + it->second + "» y se exige «" + c.substr(eq + 1) + "»");
    }
    return no("condición desconocida: " + c);
}

inline bool iguales(const Hash& a, const Hash& b) {  // tiempo constante
    uint8_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d |= a[i] ^ b[i];
    return d == 0;
}
// la firma cuadra con la clave raíz y TODAS las condiciones se cumplen
inline bool verificar(const Macarron& m, const Hash& clave_raiz, const Contexto& x, std::string* porque = nullptr) {
    Hash f = hmac(clave_raiz, m.id);
    for (const auto& c : m.condiciones) f = hmac(f, c);
    if (!iguales(f, m.firma)) {
        if (porque) *porque = "la firma no cuadra (permiso alterado)";
        return false;
    }
    for (const auto& c : m.condiciones)
        if (!cumple(c, x, porque)) return false;
    return true;
}

}  // namespace ng::piezas::macarrones
