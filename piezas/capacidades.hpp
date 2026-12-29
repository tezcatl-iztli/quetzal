// piezas/capacidades.hpp — cuándo una llamada del agente necesita tarjeta (docs/83 §2)
//
// Hasta docs/82 la regla era «toda orden pide tarjeta». Con tantas tarjetas el usuario acaba aprobando sin leer, y eso
// es peor que no tenerlas. Aquí la tarjeta se reserva para lo que de verdad aumenta lo que el agente puede hacer:
//
//   · lo que Windows ya encierra y se puede deshacer NO pide tarjeta: un comando dentro de la caja (AppContainer sin
//     red, sin leer lo del usuario, escribiendo sólo en la carpeta de trabajo) con un punto de restauración tomado
//     antes (piezas/puntos.hpp), o un cambio en la carpeta de trabajo hecho como transacción;
//   · lo que amplía la caja pide tarjeta: leer fuera (`lee`), escribir fuera (`escribe`), la red (`red`). Se puede
//     conceder «en esta plática» (30 min) salvo cuando junta datos del usuario con una salida al exterior.
//
// Flujo de información (Denning 1976). La plática lleva una etiqueta: lo más sensible que el modelo ha visto.
//     PÚBLICO < ESPACIO (carpeta de trabajo) < USUARIO (adjuntos, biblioteca, archivos del perfil) < PROTEGIDO
//     (lo leído con tarjeta de una zona prohibida para los comandos: credenciales, navegadores…)
// La red es un sumidero público: lo que escriba el modelo en un comando con red puede salir del equipo. Por eso:
//     etiqueta ≤ ESPACIO  → la red se puede conceder en la plática;
//     etiqueta = USUARIO  → tarjeta CADA vez, diciendo qué datos podrían salir;
//     etiqueta = PROTEGIDO→ sin red hasta otra plática.
// Lo mismo si una sola orden pide `lee` y `red` a la vez: tarjeta cada vez. Es la defensa de CaMeL (Debenedetti et al.
// 2025) contra la inyección de instrucciones: no se intenta adivinar si el texto es malicioso; se impide que los datos
// lleguen a una salida sin que el usuario lo vea.
//
// docs/86 (build 84): lo que la etiqueta de la plática sola no cubría. El sistema es una máquina de estados con
// etiquetas en el retículo L = {PÚBLICO < ESPACIO < USUARIO < PROTEGIDO} (orden total, ⊔ = máx). Objetos con etiqueta:
// cada plática p (λ_p, lo que el modelo vio), la carpeta de trabajo C (λ_C, lo que guarda) y cada canal abierto con red
// (orden o terminal: ℓ0, la etiqueta con la que se autorizó). Invariante buscado (no interferencia hacia la red):
//     (I) todo lo que puede leer un canal con red tiene etiqueta ≤ la que se le mostró al autorizarlo.
// Huecos de docs/83 respecto a (I):
//   H1. λ_C no existía: lo que una plática con datos del usuario dejó en C lo podía subir una orden con red de OTRA
//       plática (limpia), autorizada «en esta plática». Ahora: escribir en C hace λ_C ⊔= λ_p (y USUARIO si la orden
//       leyó fuera con «lee»); una orden que corre en C decide con λ_p ⊔ λ_C (puede leer C entera sin que el modelo
//       la vea) y, tras verla, λ_p ⊔= λ_C. λ_C se guarda en disco y sólo baja si C queda vacía o si el usuario la
//       desclasifica (el principal es el único que puede bajar una etiqueta: Myers y Liskov 1997).
//   H2. Una terminal en segundo plano con red es un canal que dura: se autoriza con ℓ0 y sigue leyendo C mientras λ_C
//       sube. Ahora: ANTES de una llamada que puede subir λ_C por encima de ℓ0, la interfaz para esas terminales.
// Y dos fuentes de tarjetas que no protegían nada:
//   H3. Lo concedido era un conjunto de claves exactas; ahora es un ideal en el orden de prefijos de rutas (conceder
//       una carpeta concede lo que cuelga de ella, componente a componente; «C:\a» no concede «C:\ab»).
//   H4. (en la interfaz) con --libertad, la procedencia del monitor sólo se mira en lo que sale de la caja (red, fuera).
//
// Pieza pura (sin E/S): decide; la interfaz ejecuta. Interruptor en la interfaz (--libertad si).
#pragma once
#include <algorithm>
#include <cctype>
#include <chrono>
#include <map>
#include <string>
#include <vector>

namespace capac {

enum Nivel : int { PUBLICO = 0, ESPACIO = 1, USUARIO = 2, PROTEGIDO = 3 };
inline const char* nombre(int n) {
    return n <= PUBLICO ? "nada del usuario" : n == ESPACIO ? "la carpeta de trabajo" : n == USUARIO ? "datos del usuario" : "una zona protegida";
}

struct Pedido {
    std::string herramienta;
    bool ejecuta = false;                 // ejecutar_comando, ejecutar_script, terminal
    bool cambia_espacio = false;          // escribir_archivo / editar_archivo dentro de la carpeta de trabajo
    std::vector<std::string> lee, escribe;  // rutas declaradas FUERA de la carpeta de trabajo
    bool red = false;
    int lectura_interfaz = -1;            // la interfaz lee fuera: nivel de la zona (USUARIO o PROTEGIDO); -1 si no
};

using Reloj = std::chrono::steady_clock;
struct Estado {  // por plática
    int etiqueta = PUBLICO;
    std::vector<std::string> fuentes;              // de dónde vino lo sensible (para decirlo en la tarjeta)
    std::map<std::string, Reloj::time_point> concedido;  // «red», «lee:<ruta>», «escribe:<ruta>» → vence
    void ver(int nivel, const std::string& fuente) {
        if (nivel > etiqueta) etiqueta = nivel;
        if (nivel >= USUARIO && fuentes.size() < 12 && std::find(fuentes.begin(), fuentes.end(), fuente) == fuentes.end()) fuentes.push_back(fuente);
    }
    // docs/86 H3: «lee:<r>» y «escribe:<r>» están concedidos si lo está r o una carpeta que la contiene (prefijo por
    // componentes); «red» y lo demás, sólo la clave exacta
    bool tiene(const std::string& k, Reloj::time_point ahora) const {
        auto it = concedido.find(k);
        if (it != concedido.end() && it->second > ahora) return true;
        const size_t dp = k.find(':');
        if (dp == std::string::npos || (k.compare(0, dp, "lee") != 0 && k.compare(0, dp, "escribe") != 0)) return false;
        for (const auto& [c, vence] : concedido) {
            if (vence <= ahora || c.size() >= k.size() || c.compare(0, dp + 1, k, 0, dp + 1) != 0) continue;
            if (k.compare(0, c.size(), c) != 0) continue;
            const char sig = k[c.size()], ult = c.back();
            if (sig == '\\' || ult == '\\') return true;  // «c:\a» concede «c:\a\b»; «c:\» concede «c:\x»
        }
        return false;
    }
};

// docs/86 H1: la etiqueta de la carpeta de trabajo (persistente; la interfaz la guarda en disco)
struct Carpeta {
    int etiqueta = PUBLICO;
    std::vector<std::string> fuentes;
    bool ver(int nivel, const std::string& fuente) {  // true si subió
        const bool sube = nivel > etiqueta;
        if (sube) etiqueta = nivel;
        if (nivel >= USUARIO && fuentes.size() < 12 && std::find(fuentes.begin(), fuentes.end(), fuente) == fuentes.end()) fuentes.push_back(fuente);
        return sube;
    }
    void vaciar() { etiqueta = PUBLICO, fuentes.clear(); }  // la carpeta quedó vacía, o el usuario la desclasificó
};
// lo que la llamada puede dejar en la carpeta: lo que sabe el modelo, lo que lea fuera con «lee» y lo que la interfaz
// lea fuera; -1 si no escribe en la carpeta (no ejecuta ni edita en ella)
inline int vierte(const Pedido& P, const Estado& E, const Carpeta& C) {
    if (!P.ejecuta && !P.cambia_espacio) return -1;
    int n = std::max(E.etiqueta, P.ejecuta ? C.etiqueta : PUBLICO);  // lo que ya hay en C, si la orden lo mueve, sigue en C
    if (!P.lee.empty()) n = std::max<int>(n, USUARIO);
    if (P.lectura_interfaz >= 0) n = std::max(n, P.lectura_interfaz);
    return n;
}
inline std::string clave_ruta(const char* tipo, std::string r);  // más abajo
// docs/87: ¿la ruta `a` contiene a `b`? (misma ruta o carpeta madre, por componentes; sin distinguir mayúsculas)
inline bool cubre(const std::string& a, const std::string& b) {
    const std::string A = clave_ruta("x", a).substr(2), B = clave_ruta("x", b).substr(2);
    if (A == B) return true;
    if (A.empty() || B.size() <= A.size() || B.compare(0, A.size(), A) != 0) return false;
    return A.back() == '\\' || B[A.size()] == '\\';
}
// docs/87: el cierre de la declaración. D es lo que el modelo declaró (lee, escribe, red); I lo que el análisis de
// efectos ve en el texto de la orden (rutas literales de fuera y cmdlets de red por naturaleza). Windows sólo deja lo
// declarado, así que si I ⊄ D la orden falla dentro de la caja y el modelo gasta un turno. D' = D ∪ I es el menor
// conjunto que contiene a los dos (supremo en el retículo de conjuntos de capacidades, con el orden de prefijos):
//     escribe' = escribe ∪ (I_escribe que ninguna ruta de escribe cubre)
//     lee'     = lee ∪ (I_lee que no cubre ni lee ni escribe': escribir una ruta declarada ya deja leerla)
//     red'     = red ∨ I_red
// Ampliar D no da nada por sí mismo: lo añadido pasa por decidir() como si lo hubiera declarado el modelo (tarjeta, o
// lo concedido en la plática). Lo que el análisis no ve (rutas calculadas) sigue fallando: el cierre sólo quita fallos.
struct Cierre {
    std::vector<std::string> lee, escribe;
    bool red = false;
    bool vacio() const { return lee.empty() && escribe.empty() && !red; }
};
inline Cierre cerrar(const std::vector<std::string>& lee_d, const std::vector<std::string>& escribe_d, bool red_d,
                     const std::vector<std::string>& lee_i, const std::vector<std::string>& escribe_i, bool red_i) {
    Cierre C;
    auto cubierta = [](const std::vector<std::string>& v, const std::string& r) {
        for (const auto& a : v)
            if (cubre(a, r)) return true;
        return false;
    };
    std::vector<std::string> esc = escribe_d;
    for (const auto& r : escribe_i)
        if (!cubierta(esc, r)) C.escribe.push_back(r), esc.push_back(r);
    std::vector<std::string> lee = lee_d;
    for (const auto& r : lee_i)
        if (!cubierta(lee, r) && !cubierta(esc, r)) C.lee.push_back(r), lee.push_back(r);
    C.red = red_i && !red_d;
    return C;
}
// la etiqueta con la que se decide: una orden que corre en la carpeta puede leerla entera (sin que el modelo la vea)
inline Estado efectiva(const Estado& E, const Carpeta& C, const Pedido& P) {
    Estado X = E;
    if (P.ejecuta && C.etiqueta > PUBLICO) {
        if (C.etiqueta > X.etiqueta) X.etiqueta = C.etiqueta;
        for (const auto& f : C.fuentes)
            if (X.fuentes.size() < 12 && std::find(X.fuentes.begin(), X.fuentes.end(), "la carpeta de trabajo, con " + f) == X.fuentes.end())
                X.fuentes.push_back("la carpeta de trabajo, con " + f);
    }
    return X;
}

enum class V { libre, tarjeta, negar };
struct Dictamen {
    V v = V::tarjeta;
    bool ofrecer_platica = false;          // la tarjeta puede ofrecer «sí, en esta plática»
    std::vector<std::string> claves;       // lo que se concede si el usuario dice «en esta plática»
    std::vector<std::string> motivos;      // por qué (para la tarjeta o para el modelo)
};

inline std::string clave_ruta(const char* tipo, std::string r) {
    for (auto& c : r) c = c == '/' ? '\\' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    while (r.size() > 3 && r.back() == '\\') r.pop_back();
    return std::string(tipo) + ":" + r;
}

// punto_ok: se pudo tomar un punto de restauración (la carpeta cabe en los topes)
inline Dictamen decidir(const Pedido& P, const Estado& E, bool punto_ok, Reloj::time_point ahora = Reloj::now()) {
    Dictamen D;
    std::vector<std::string> faltan;  // claves sin conceder
    bool cada_vez = false;
    // 1. la red, según lo que el modelo ha visto
    if (P.red) {
        if (E.etiqueta >= PROTEGIDO) {
            D.v = V::negar;
            bool carpeta = false;
            for (const auto& f : E.fuentes) carpeta = carpeta || f.rfind("la carpeta de trabajo", 0) == 0;
            D.motivos.push_back(carpeta ? "La carpeta de trabajo guarda algo de una zona protegida (o la plática lo leyó); la red queda cerrada hasta vaciar la "
                                          "carpeta o que el usuario la desclasifique."
                                        : "En esta plática se leyó algo de una zona protegida; la red queda cerrada hasta otra plática.");
            return D;
        }
        if (E.etiqueta == USUARIO) {
            cada_vez = true;
            std::string f;
            for (size_t i = 0; i < E.fuentes.size() && i < 4; ++i) f += (i ? ", " : "") + E.fuentes[i];
            D.motivos.push_back("Con RED, y el modelo ya vio datos del usuario (" + f + "): lo que escriba podría salir del equipo.");
        } else if (!E.tiene("red", ahora)) faltan.push_back("red"), D.motivos.push_back("Pide acceso a INTERNET (127.0.0.1 sigue cerrado).");
    }
    if (P.red && !P.lee.empty()) cada_vez = true, D.motivos.push_back("Lee archivos del usuario y tiene red a la vez.");
    // 2. leer y escribir fuera, declarado
    for (const auto& r : P.lee) {
        const std::string k = clave_ruta("lee", r);
        if (!E.tiene(k, ahora)) faltan.push_back(k);
    }
    if (!P.lee.empty() && !faltan.empty()) D.motivos.push_back("Lee fuera de la carpeta de trabajo (sólo mientras dura la orden).");
    size_t antes = faltan.size();
    for (const auto& r : P.escribe) {
        const std::string k = clave_ruta("escribe", r);
        if (!E.tiene(k, ahora)) faltan.push_back(k);
    }
    if (faltan.size() > antes) D.motivos.push_back("Escribe fuera de la carpeta de trabajo (con deshacer).");
    // 3. la interfaz lee fuera
    if (P.lectura_interfaz >= PROTEGIDO) cada_vez = true, D.motivos.push_back("Lee una zona protegida (credenciales, navegadores, el propio Quetzal…).");
    // 4. lo que queda dentro de la caja: libre si se puede volver atrás
    const bool necesita_punto = P.ejecuta || P.cambia_espacio;
    if (necesita_punto && !punto_ok && P.ejecuta) D.motivos.push_back("La carpeta de trabajo es demasiado grande para guardar un punto de restauración: esta orden no se podría deshacer.");
    const bool sin_punto = necesita_punto && !punto_ok && P.ejecuta;
    if (!cada_vez && faltan.empty() && !sin_punto) {
        D.v = V::libre;
        D.motivos.clear();
        return D;
    }
    D.v = V::tarjeta;
    D.ofrecer_platica = !cada_vez && !sin_punto && !faltan.empty();
    D.claves = faltan;
    return D;
}

// tras ejecutarse: lo que el modelo vio sube la etiqueta
// docs/86: con la carpeta, la llamada pudo enseñar al modelo lo que guarda (λ_p ⊔= λ_C) y lo que dejó en ella sube
// λ_C (λ_C ⊔= vierte). Devuelve true si λ_C subió.
inline bool registrar(Estado& E, const Pedido& P, const std::string& herramienta, Carpeta* C = nullptr) {
    const int v = C ? vierte(P, E, *C) : -1;  // antes de subir E: lo de esta llamada (vierte ya incluye «lee» y la interfaz)
    if (!P.lee.empty()) E.ver(USUARIO, "lo leído con «lee» por " + herramienta);
    if (P.lectura_interfaz >= 0) E.ver(P.lectura_interfaz, herramienta == "leer_archivo" ? "un archivo de fuera" : "una carpeta de fuera");
    if (P.ejecuta || P.cambia_espacio) E.ver(ESPACIO, "la carpeta de trabajo");
    if (!C) return false;
    // cualquier herramienta del modo agente puede enseñar lo que guarda la carpeta (leer_archivo, leer_terminal, verificar,
    // el diff de una edición…): tras ejecutarse, λ_p ⊔= λ_C (aproximación por arriba: segura y sin casos)
    if (C->etiqueta > ESPACIO)
        for (const auto& f : C->fuentes) E.ver(C->etiqueta, "la carpeta de trabajo, con " + f);
    if (C->etiqueta > E.etiqueta) E.etiqueta = C->etiqueta;
    if (v < 0) return false;
    const int antes = C->etiqueta;
    if (v > C->etiqueta) C->etiqueta = std::max(v, static_cast<int>(ESPACIO));
    else if (C->etiqueta < ESPACIO) C->etiqueta = ESPACIO;
    if (v >= USUARIO)  // de dónde viene lo sensible (sin las fuentes que ya eran «la carpeta de trabajo»)
        for (const auto& g : E.fuentes)
            if (g.rfind("la carpeta de trabajo", 0) != 0) C->ver(v, g);
    return C->etiqueta > antes;
}
inline void conceder(Estado& E, const std::vector<std::string>& claves, std::chrono::minutes vida = std::chrono::minutes(30), Reloj::time_point ahora = Reloj::now()) {
    for (const auto& k : claves) E.concedido[k] = ahora + vida;
}

}  // namespace capac
