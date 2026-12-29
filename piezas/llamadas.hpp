// Nex Gen (Claude) — piezas/llamadas.hpp  (pieza desacoplable; docs/94 C3)
// ¿Puede este texto ser el principio de una llamada a herramienta VÁLIDA? Para que el motor elija, entre sus candidatos
// en orden de logit, el primero que mantiene la llamada bien formada (decodificación restringida).
//
// Formato de Qwen4 (el que lee interfaz/quetzal_web.cpp, analizar_llamada): tras el token <tool_call>
//     \n<function=NOMBRE>\n<parameter=CLAVE>\nVALOR\n</parameter>\n … </function>\n   y luego el token </tool_call>
// Se aceptan espacios y saltos de línea de más entre las piezas. El VALOR va en crudo (sin comillas ni escapes) y se le
// quita un salto al principio y otro al final, como hace la interfaz.
//
// Lo que se comprueba, con el esquema de cada herramienta (Firma):
//   · el nombre es uno de los ofrecidos;            · cada clave es de esa herramienta y no se repite;
//   · el valor cumple su tipo (cadena, entero, número, booleano, o una lista cerrada de valores) y no pasa de max_bytes;
//   · antes de </function> están todas las obligatorias;   · tras </function> sólo hay espacios.
// La comprobación es de PREFIJO VIABLE: «válido hasta aquí y todavía se puede completar». Es exacta (no aproxima): un
// prefijo es viable si y sólo si existe una continuación que da una llamada válida (la lista cerrada y los tipos son
// lenguajes regulares y las claves un conjunto finito).
// Coste: se vuelve a leer el cuerpo entero en cada comprobación, O(largo). Las llamadas tienen cientos de bytes.
// Lo que NO hace: decidir si la herramienta es la adecuada, ni si el valor tiene sentido (sólo su forma).
#pragma once
#include <algorithm>
#include <string>
#include <utility>
#include <string_view>
#include <vector>

namespace ng::piezas::llamadas {

enum class Tipo { cadena, entero, numero, booleano };
struct Param {
    std::string nombre;
    Tipo tipo = Tipo::cadena;
    std::vector<std::string> valores;  // no vacía: sólo uno de éstos (lista cerrada)
    bool requerido = false;
    size_t max_bytes = 65536;
    // docs/104 §8.5 (1): no vacía = el valor es un texto de ese lenguaje (p. ej. "nexlang"), comprobado con el oráculo
    // registrado con ese nombre (registrar_gramatica). Sin oráculo registrado no se restringe: es una cadena.
    std::string gramatica;
};
struct Firma {
    std::string nombre;
    std::vector<Param> params;
};
enum class Estado { invalida, viable, completa };

// Oráculo de una gramática: 0 = ninguna continuación da un texto válido, 1 = todavía puede, 2 = ya es uno entero.
// Tiene que ser de prefijo viable EXACTO (nunca 0 a algo que puede acabar bien): si no, el motor se queda sin salida.
using Oraculo = int (*)(std::string_view);
inline std::vector<std::pair<std::string, Oraculo>>& oraculos() {
    static std::vector<std::pair<std::string, Oraculo>> r;
    return r;
}
inline void registrar_gramatica(const std::string& nombre, Oraculo o) {
    for (auto& [n, x] : oraculos())
        if (n == nombre) {
            x = o;
            return;
        }
    oraculos().emplace_back(nombre, o);
}
inline Oraculo oraculo(std::string_view nombre) {
    for (const auto& [n, x] : oraculos())
        if (n == nombre) return x;
    return nullptr;
}
// docs/104 §8.13 (1) «detectar y cerrar». Medido con el modelo real (§8.12): si el oráculo CORRIGE token a token, cuando el
// programa ya no tiene arreglo lo único viable es basura (una cadena abierta lo admite todo: </think>, <tool_call>…). Con
// esto en true el oráculo deja de restringir tokens y de exigir «completo» para cerrar; en su lugar el motor pregunta a
// valor_condenado() si el valor abierto ya no tiene arreglo y, si es así, cierra él la llamada para que el conector diga
// el error con su línea y columna. Por defecto false: la conducta de docs/104 §8.9.
inline bool& gramatica_cierra() {
    static bool b = false;
    return b;
}

namespace detalle {
inline bool es_esp(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
inline bool prefijo_de(std::string_view p, std::string_view s) { return p.size() <= s.size() && s.compare(0, p.size(), p) == 0; }
// ¿x es el principio (completo = entero) de un número JSON? -?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?
inline bool numero_viable(std::string_view x, bool completo, bool solo_entero) {
    size_t i = 0;
    const size_t n = x.size();
    auto dig = [&](char c) { return c >= '0' && c <= '9'; };
    if (i < n && x[i] == '-') ++i;
    if (i == n) return !completo;
    if (x[i] == '0') ++i;
    else if (dig(x[i])) while (i < n && dig(x[i])) ++i;
    else return false;
    if (i == n) return true;
    if (solo_entero) return false;
    if (x[i] == '.') {
        ++i;
        if (i == n) return !completo;
        if (!dig(x[i])) return false;
        while (i < n && dig(x[i])) ++i;
        if (i == n) return true;
    }
    if (x[i] == 'e' || x[i] == 'E') {
        ++i;
        if (i == n) return !completo;
        if (x[i] == '+' || x[i] == '-') ++i;
        if (i == n) return !completo;
        if (!dig(x[i])) return false;
        while (i < n && dig(x[i])) ++i;
        return i == n;
    }
    return false;
}
// ¿el valor x (ya sin el salto inicial) es viable (o completo) para el parámetro?
inline bool valor_viable(const Param& p, std::string_view x, bool completo) {
    if (x.size() > p.max_bytes) return false;
    if (!p.gramatica.empty() && !gramatica_cierra())
        if (const Oraculo o = oraculo(p.gramatica)) {
            const int r = o(x);
            if (completo ? r != 2 : r == 0) return false;
        }
    if (!p.valores.empty()) {
        for (const auto& v : p.valores)
            if (completo ? x == v : prefijo_de(x, v)) return true;
        return false;
    }
    switch (p.tipo) {
        case Tipo::cadena: return true;
        case Tipo::entero: return numero_viable(x, completo, true);
        case Tipo::numero: return numero_viable(x, completo, false);
        case Tipo::booleano: return completo ? (x == "true" || x == "false") : (prefijo_de(x, "true") || prefijo_de(x, "false"));
    }
    return false;
}
// un valor sin cerrar (v, ya sin el salto inicial): o sigue creciendo (k = 0), o la cola es el principio de su cierre
// «\n</parameter>» y entonces lo de delante tiene que estar COMPLETO (docs/104 §8.5: antes se pedía sólo viable, y un
// valor a medias podía empezar a cerrarse y quedarse sin salida un token después)
inline bool valor_abierto(const Param& p, std::string_view v) {
    static constexpr std::string_view CIERRA_P = "</parameter>";
    for (size_t k = 0; k <= std::min<size_t>(v.size(), CIERRA_P.size() + 1); ++k) {
        const std::string_view cola = v.substr(v.size() - k);
        if (k == 0) {
            if (valor_viable(p, v, false)) return true;
            continue;
        }
        if (!(prefijo_de(cola, "\n</parameter>") || prefijo_de(cola, CIERRA_P))) continue;
        if (valor_viable(p, v.substr(0, v.size() - k), true)) return true;
    }
    return false;
}
}  // namespace detalle

// cuerpo: lo generado DESPUÉS del token <tool_call> (sin él). firmas: las herramientas ofrecidas.
inline Estado comprobar(std::string_view cuerpo, const std::vector<Firma>& firmas) {
    using namespace detalle;
    static constexpr std::string_view FUNC = "<function=", PARAM = "<parameter=", CIERRA_P = "</parameter>", CIERRA_F = "</function>";
    size_t i = 0;
    const size_t n = cuerpo.size();
    auto saltar = [&] { while (i < n && es_esp(cuerpo[i])) ++i; };
    // literal: true si se leyó entero; si el texto se acaba antes, «viable» cuando lo leído es su principio
    enum class L { entero, corto, no };
    auto literal = [&](std::string_view lit) {
        const size_t k = std::min(lit.size(), n - i);
        if (cuerpo.compare(i, k, lit, 0, k) != 0) return L::no;
        if (k < lit.size()) return i += k, L::corto;
        return i += k, L::entero;
    };
    // un nombre hasta '>' que debe ser (o empezar) uno de los candidatos
    auto nombre = [&](const std::vector<std::string_view>& cand, std::string_view& sal) {
        const size_t a = i;
        while (i < n && cuerpo[i] != '>') ++i;
        const std::string_view s = cuerpo.substr(a, i - a);
        if (i == n) {
            for (auto c : cand)
                if (prefijo_de(s, c)) return L::corto;
            return L::no;
        }
        ++i;  // '>'
        for (auto c : cand)
            if (s == c) return sal = c, L::entero;
        return L::no;
    };
    saltar();
    switch (literal(FUNC)) { case L::no: return Estado::invalida; case L::corto: return Estado::viable; default: break; }
    std::vector<std::string_view> nombres;
    for (const auto& f : firmas) nombres.push_back(f.nombre);
    std::string_view nf;
    switch (nombre(nombres, nf)) { case L::no: return Estado::invalida; case L::corto: return Estado::viable; default: break; }
    const Firma* F = nullptr;
    for (const auto& f : firmas)
        if (f.nombre == nf) F = &f;
    std::vector<char> usado(F->params.size(), 0);
    for (;;) {
        saltar();
        if (i == n) return Estado::viable;
        // ¿</function> o <parameter=? (los dos empiezan por '<')
        const size_t ant = i;
        const L lf = literal(CIERRA_F);
        if (lf == L::entero) {
            for (size_t k = 0; k < F->params.size(); ++k)
                if (F->params[k].requerido && !usado[k]) return Estado::invalida;
            saltar();
            return i == n ? Estado::completa : Estado::invalida;
        }
        if (lf == L::corto) {
            // también puede ser el principio de <parameter= («<» solo): viable si queda alguna clave por poner
            // o si se puede cerrar ya. Sólo «<» es común a los dos.
            bool cerrar_ok = true;
            for (size_t k = 0; k < F->params.size(); ++k)
                if (F->params[k].requerido && !usado[k]) cerrar_ok = false;
            if (cerrar_ok) return Estado::viable;
            i = ant;  // probar como <parameter=
        } else i = ant;
        switch (literal(PARAM)) { case L::no: return Estado::invalida; case L::corto: {
                bool queda = false;
                for (char u : usado) queda = queda || !u;
                return queda ? Estado::viable : Estado::invalida;
            }
            default: break; }
        std::vector<std::string_view> claves;
        for (size_t k = 0; k < F->params.size(); ++k)
            if (!usado[k]) claves.push_back(F->params[k].nombre);
        std::string_view clave;
        switch (nombre(claves, clave)) { case L::no: return Estado::invalida; case L::corto: return Estado::viable; default: break; }
        size_t kp = 0;
        while (F->params[kp].nombre != clave) ++kp;
        usado[kp] = 1;
        const Param& P = F->params[kp];
        // el valor: hasta </parameter>; se quita un '\n' al principio y otro al final
        const size_t fin = cuerpo.find(CIERRA_P, i);
        if (fin == std::string_view::npos) {
            std::string_view v = cuerpo.substr(i);
            if (!v.empty() && v[0] == '\n') v.remove_prefix(1);
            // la cola puede ser el principio de «\n</parameter>»: probar cada corte posible
            return valor_abierto(P, v) ? Estado::viable : Estado::invalida;
        }
        std::string_view v = cuerpo.substr(i, fin - i);
        if (!v.empty() && v[0] == '\n') v.remove_prefix(1);
        if (!v.empty() && v.back() == '\n') v.remove_suffix(1);
        if (!valor_viable(P, v, true)) return Estado::invalida;
        i = fin + CIERRA_P.size();
    }
}

// docs/96: la que usa el motor con los conectores. Sólo se restringen las llamadas cuyo nombre lleva un punto
// («conector.herramienta»); las herramientas fijas de la interfaz (sin punto) y lo que no tiene la forma <function=…>
// quedan libres (devuelve «viable», o «completa» si ya está </function>), porque sus firmas no se le pasan al motor.
inline Estado comprobar_conectores(std::string_view cuerpo, const std::vector<Firma>& firmas) {
    static constexpr std::string_view FUNC = "<function=";
    size_t i = 0;
    while (i < cuerpo.size() && detalle::es_esp(cuerpo[i])) ++i;
    const std::string_view r = cuerpo.substr(i);
    const size_t k = std::min(r.size(), FUNC.size());
    auto libre = [&] { return cuerpo.find("</function>") != std::string_view::npos ? Estado::completa : Estado::viable; };
    if (r.compare(0, k, FUNC, 0, k) != 0) return libre();  // otra forma (JSON…): no es cosa de los conectores
    if (r.size() <= FUNC.size()) return Estado::viable;
    const size_t fin = r.find('>', FUNC.size());
    const std::string_view nombre = r.substr(FUNC.size(), fin == std::string_view::npos ? std::string_view::npos : fin - FUNC.size());
    if (nombre.find('.') == std::string_view::npos) return libre();
    return comprobar(cuerpo, firmas);
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/104 §8.5 (3): el VETO de la interfaz para un paso del agente. Medido con el modelo real: un aviso en texto («es la
// misma llamada…») no lo detiene (9 repeticiones seguidas); aquí lo que no sirve deja de ser escribible.
//   · validos:  los nombres que existen en este paso (los del sistema y los de los conectores); vacío = no se restringe
//   · nombres:  herramientas prohibidas en este paso (p. ej. la que el usuario ya rechazó dos veces en este mensaje)
//   · llamadas: formas normales de llamadas que no se pueden volver a escribir (puras ya hechas, rechazadas)
//   · sin_llamadas: <tool_call> prohibido (último paso: sólo puede contestar)
// Terminación: cada paso consume uno de MAX_PASOS y el último no puede llamar, así que el mensaje acaba con texto.
// docs/104 §8.16 «repetir = contestar» (repetidas_contestar = true): las `llamadas` ya no se impiden token a token. Medido
// (§8.7, §8.15): impedir el cierre de una llamada repetida la deforma («</parameter >» dentro del valor) y el modelo
// insiste 4–5 veces. Ahora se deja cerrar; llamada_repetida() la reconoce y la interfaz no la ejecuta y pide contestar.
struct Veto {
    std::vector<std::string> validos, nombres, llamadas;
    bool sin_llamadas = false;
    bool repetidas_contestar = false;
    // docs/106 §11 (motor 108): de `llamadas`, las que el usuario rechazó, y si la interfaz veta la herramienta de una
    // rechazada repetida («otra») en vez de pedir contestar. Sólo cambian la constancia; ningún token.
    std::vector<std::string> rechazadas;
    bool rechazada_otra = false;
    bool activo() const { return !validos.empty() || !nombres.empty() || !llamadas.empty() || sin_llamadas; }
};

// el valor sin espacios en blanco en los extremos y con cada racha interna reducida a un espacio: dos llamadas que sólo
// difieren en eso son la misma (cubre el salto que la interfaz quita al principio y al final de cada valor)
inline std::string normalizar_valor(std::string_view v) {
    std::string r;
    bool hueco = false;
    for (char c : v) {
        if (detalle::es_esp(c)) { hueco = !r.empty(); continue; }
        if (hueco) r.push_back(' '), hueco = false;
        r.push_back(c);
    }
    return r;
}
// forma normal: «nombre\nclave=valor\n…» con las claves en orden. «conectores» con usar=«c.h» es la llamada directa c.h
// (como hace la interfaz, docs/96). La usan la interfaz y el motor: los dos llegan a la misma cadena.
inline std::string forma_normal(std::string nombre, std::vector<std::pair<std::string, std::string>> args) {
    nombre = normalizar_valor(nombre);
    if (nombre == "conectores") {
        std::string usar;
        for (const auto& [k, v] : args)
            if (normalizar_valor(k) == "usar") usar = normalizar_valor(v);
        if (usar.find('.') != std::string::npos) {
            std::vector<std::pair<std::string, std::string>> d;
            for (auto& [k, v] : args)
                if (const std::string kk = normalizar_valor(k); kk != "usar" && kk != "buscar" && kk != "describir") d.emplace_back(k, v);
            nombre = usar, args = std::move(d);
        }
    }
    std::vector<std::pair<std::string, std::string>> n;
    for (const auto& [k, v] : args) n.emplace_back(normalizar_valor(k), normalizar_valor(v));
    std::sort(n.begin(), n.end());
    std::string r = nombre + "\n";
    for (const auto& [k, v] : n) r += k + "=" + v + "\n";
    return r;
}

// ¿este prefijo de llamada (lo generado tras <tool_call>) respeta el veto? Prefijo viable exacto en el nombre (con
// `validos`, el nombre debe poder acabar en uno válido y no prohibido); las llamadas prohibidas se rechazan en cuanto
// quedan determinadas: al cerrar </function>, o antes si la firma del conector ya tiene todos sus parámetros puestos.
inline Estado comprobar_veto(std::string_view cuerpo, const Veto& V, const std::vector<Firma>& firmas) {
    using namespace detalle;
    static constexpr std::string_view FUNC = "<function=", PARAM = "<parameter=", CIERRA_P = "</parameter>", CIERRA_F = "</function>";
    auto libre = [&] { return cuerpo.find(CIERRA_F) != std::string_view::npos ? Estado::completa : Estado::viable; };
    auto esta = [](const std::vector<std::string>& v, std::string_view s) {
        for (const auto& x : v)
            if (x == s) return true;
        return false;
    };
    size_t i = 0;
    while (i < cuerpo.size() && es_esp(cuerpo[i])) ++i;
    const std::string_view r = cuerpo.substr(i);
    if (r.size() < FUNC.size()) return prefijo_de(r, FUNC) || r.empty() ? Estado::viable : libre();
    if (r.compare(0, FUNC.size(), FUNC) != 0) return libre();  // otra forma: no es cosa del veto
    const size_t fin = r.find('>', FUNC.size());
    if (fin == std::string_view::npos) {
        const std::string_view parcial = r.substr(FUNC.size());
        if (V.validos.empty() || parcial.find_first_of("<\n") != std::string_view::npos) return Estado::viable;
        for (const auto& n : V.validos)
            if (!esta(V.nombres, n) && prefijo_de(parcial, n)) return Estado::viable;
        return Estado::invalida;
    }
    const std::string nombre(r.substr(FUNC.size(), fin - FUNC.size()));
    if (esta(V.nombres, nombre)) return Estado::invalida;
    if (!V.validos.empty() && !esta(V.validos, nombre)) return Estado::invalida;
    if (V.llamadas.empty() || V.repetidas_contestar) return libre();
    std::vector<std::pair<std::string, std::string>> args;
    // ¿la llamada ya no puede ser otra? (firma conocida y todos sus parámetros puestos)
    auto determinada = [&] {
        const std::string fn = forma_normal(nombre, args);
        const std::string ef = fn.substr(0, fn.find('\n'));
        for (const auto& F : firmas)
            if (F.nombre == ef) {
                for (const auto& P : F.params) {
                    bool hay = false;
                    for (const auto& [k, v] : args) hay = hay || normalizar_valor(k) == P.nombre;
                    if (!hay) return false;
                }
                return true;
            }
        return false;
    };
    auto vetada = [&] { return esta(V.llamadas, forma_normal(nombre, args)); };
    size_t k = fin + 1;
    for (;;) {
        while (k < r.size() && es_esp(r[k])) ++k;
        const std::string_view resto = r.substr(k);
        if (resto.size() >= CIERRA_F.size() && resto.compare(0, CIERRA_F.size(), CIERRA_F) == 0) return vetada() ? Estado::invalida : Estado::completa;
        if (resto.size() >= PARAM.size() && resto.compare(0, PARAM.size(), PARAM) == 0) {
            const size_t fk = r.find('>', k + PARAM.size());
            if (fk == std::string_view::npos) return determinada() && vetada() ? Estado::invalida : Estado::viable;
            const size_t fv = r.find(CIERRA_P, fk + 1);
            // Límite medido (N9): si el modelo insiste en una vetada, se desvía al final del valor y la manda rota
            // («</parameter >» dentro del programa). Prohibir eso sólo mueve el desvío; lo que lo impide es restringir el
            // valor con la gramática de NEXLANG (docs/104 §8.5, propuesta 1).
            if (fv == std::string_view::npos) return Estado::viable;  // el valor puede seguir creciendo
            args.emplace_back(std::string(r.substr(k + PARAM.size(), fk - k - PARAM.size())), std::string(r.substr(fk + 1, fv - fk - 1)));
            k = fv + CIERRA_P.size();
            continue;
        }
        // lo que queda es el principio de </function> o de <parameter= (o algo mal formado: eso lo deciden otros)
        return determinada() && vetada() ? Estado::invalida : Estado::viable;
    }
}

// docs/104 §8.16: ¿la llamada ya cerrada (cuerpo con </function>) es una de V.llamadas? Sólo informa (constancia del
// motor); lo que se hace con ella lo decide la interfaz. Es la comprobación del veto clásico, sin nombres ni válidos.
inline bool llamada_repetida(std::string_view cuerpo, const Veto& V, const std::vector<Firma>& firmas) {
    if (V.llamadas.empty() || cuerpo.find("</function>") == std::string_view::npos) return false;
    Veto solo;
    solo.llamadas = V.llamadas;
    return comprobar_veto(cuerpo, solo, firmas) == Estado::invalida;
}

// docs/104 §8.5 (1): la gramática de un parámetro también por la vía «conectores» (usar = c.h y los parámetros aparte,
// que la interfaz convierte en la llamada directa). La vía directa c.h ya la mira comprobar() con valor_viable. Aquí sólo
// se miran los parámetros con gramática, y sólo cuando «usar» ya está cerrado antes de ellos (si va después, ese valor
// queda libre y lo juzga el conector al ejecutar). Lo demás de la llamada no se restringe (como en comprobar_conectores).
inline Estado comprobar_gramatica(std::string_view cuerpo, const std::vector<Firma>& firmas) {
    using namespace detalle;
    static constexpr std::string_view FUNC = "<function=", PARAM = "<parameter=", CIERRA_P = "</parameter>", CIERRA_F = "</function>";
    auto libre = [&] { return cuerpo.find(CIERRA_F) != std::string_view::npos ? Estado::completa : Estado::viable; };
    size_t i = 0;
    while (i < cuerpo.size() && es_esp(cuerpo[i])) ++i;
    const std::string_view r = cuerpo.substr(i);
    if (r.size() < FUNC.size() || r.compare(0, FUNC.size(), FUNC) != 0) return libre();
    const size_t fin = r.find('>', FUNC.size());
    if (fin == std::string_view::npos) return Estado::viable;
    if (normalizar_valor(r.substr(FUNC.size(), fin - FUNC.size())) != "conectores") return libre();
    const Firma* F = nullptr;
    size_t k = fin + 1;
    for (;;) {
        while (k < r.size() && es_esp(r[k])) ++k;
        const std::string_view resto = r.substr(k);
        if (resto.size() < PARAM.size() || resto.compare(0, PARAM.size(), PARAM) != 0) return libre();
        const size_t fk = r.find('>', k + PARAM.size());
        if (fk == std::string_view::npos) return Estado::viable;
        const std::string clave = normalizar_valor(r.substr(k + PARAM.size(), fk - k - PARAM.size()));
        const Param* P = nullptr;
        if (F)
            for (const auto& p : F->params)
                if (p.nombre == clave && !p.gramatica.empty()) P = &p;
        const size_t fv = r.find(CIERRA_P, fk + 1);
        std::string_view v = r.substr(fk + 1, fv == std::string_view::npos ? std::string_view::npos : fv - fk - 1);
        if (!v.empty() && v[0] == '\n') v.remove_prefix(1);
        if (fv == std::string_view::npos) {
            if (!P) return Estado::viable;
            return valor_abierto(*P, v) ? Estado::viable : Estado::invalida;
        }
        if (!v.empty() && v.back() == '\n') v.remove_suffix(1);
        if (clave == "usar") {
            const std::string u = normalizar_valor(v);
            for (const auto& f : firmas)
                if (f.nombre == u) F = &f;
        } else if (P && !valor_viable(*P, v, true))
            return Estado::invalida;
        k = fv + CIERRA_P.size();
    }
}

// docs/104 §8.13 (1): ¿el cuerpo acaba dentro del valor (sin cerrar) de un parámetro con gramática, y lo escrito ya no
// tiene arreglo (oráculo 0)? Vale por la vía directa (<function=c.h>) y por «conectores» con «usar» cerrado antes. Si la
// cola ya empieza a cerrar («\n</par…»), no cuenta como programa. Si devuelve true, `resto` es lo que falta para cerrar
// la llamada hasta </function> incluido (el motor añade </tool_call>).
inline bool valor_condenado(std::string_view cuerpo, const std::vector<Firma>& firmas, std::string& resto) {
    using namespace detalle;
    static constexpr std::string_view FUNC = "<function=", PARAM = "<parameter=", CIERRA_P = "</parameter>", CIERRE = "\n</parameter>";
    size_t i = 0;
    while (i < cuerpo.size() && es_esp(cuerpo[i])) ++i;
    const std::string_view r = cuerpo.substr(i);
    if (r.size() < FUNC.size() || r.compare(0, FUNC.size(), FUNC) != 0) return false;
    const size_t fin = r.find('>', FUNC.size());
    if (fin == std::string_view::npos) return false;
    const std::string nf = normalizar_valor(r.substr(FUNC.size(), fin - FUNC.size()));
    const bool via = nf == "conectores";
    const Firma* F = nullptr;
    if (!via)
        for (const auto& f : firmas)
            if (f.nombre == nf) F = &f;
    if (!via && !F) return false;
    size_t k = fin + 1;
    for (;;) {
        while (k < r.size() && es_esp(r[k])) ++k;
        const std::string_view sig = r.substr(k);
        if (sig.size() < PARAM.size() || sig.compare(0, PARAM.size(), PARAM) != 0) return false;
        const size_t fk = r.find('>', k + PARAM.size());
        if (fk == std::string_view::npos) return false;
        const std::string clave = normalizar_valor(r.substr(k + PARAM.size(), fk - k - PARAM.size()));
        const size_t fv = r.find(CIERRA_P, fk + 1);
        std::string_view v = r.substr(fk + 1, fv == std::string_view::npos ? std::string_view::npos : fv - fk - 1);
        if (!v.empty() && v[0] == '\n') v.remove_prefix(1);
        if (fv == std::string_view::npos) {
            const Param* P = nullptr;
            if (F && !(via && clave == "usar"))
                for (const auto& p : F->params)
                    if (p.nombre == clave && !p.gramatica.empty()) P = &p;
            if (!P) return false;
            const Oraculo o = oraculo(P->gramatica);
            if (!o) return false;
            // la cola que ya es el principio del cierre no es programa: se mira lo de delante (lo más largo primero)
            std::string_view frente = v;
            std::string falta(CIERRE);
            for (size_t kc = std::min(v.size(), CIERRE.size()); kc >= 1; --kc) {
                const std::string_view cola = v.substr(v.size() - kc);
                if (prefijo_de(cola, CIERRE)) { frente = v.substr(0, v.size() - kc), falta = std::string(CIERRE.substr(kc)); break; }
                if (kc <= CIERRA_P.size() && prefijo_de(cola, CIERRA_P)) { frente = v.substr(0, v.size() - kc), falta = std::string(CIERRA_P.substr(kc)); break; }
            }
            if (o(frente) != 0) return false;
            resto = falta + "\n</function>\n";
            return true;
        }
        if (via && clave == "usar") {
            if (!v.empty() && v.back() == '\n') v.remove_suffix(1);
            const std::string u = normalizar_valor(v);
            F = nullptr;
            for (const auto& f : firmas)
                if (f.nombre == u) F = &f;
        }
        k = fv + CIERRA_P.size();
    }
}

}  // namespace ng::piezas::llamadas
