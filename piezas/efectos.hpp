// piezas/efectos.hpp — retículo de efectos de un comando de PowerShell 5.1 (docs/76).
//
// Cabecera sola, C++20, sin dependencias del motor. Interruptor: efectos::activa (apagado por defecto).
//
// QUÉ ES
//   Un «efecto» es un conjunto de átomos (acción × ámbito):
//       acción  ∈ { lee, escribe, borra, ejecuta, red, sistema }
//       ámbito  ∈ { dentro del espacio de trabajo, fuera };  «desconocido» = los dos a la vez
//   más el átomo ⊤ («no se sabe»), que arrastra a todos los demás.  Con la unión como supremo y la intersección como
//   ínfimo es un retículo distributivo (los subconjuntos cerrados de 13 bits).
//   - ejecuta, red y sistema llevan siempre el ámbito «fuera» (los procesos, la red y la configuración del equipo no
//     están en el espacio de trabajo).
//   - Sobrescribir cuenta como «escribe»; «borra» es quitar el elemento o vaciar su contenido.  Mover = lee + borra en
//     el origen y escribe en el destino.  Renombrar = escribe.
//   - Leer el estado del equipo (procesos, servicios, registro, variables de entorno, portapapeles) = lee fuera.
//
// CÓMO SE CALCULA
//   La entrada es el resumen plano del AST que produce herramientas/efectos/analizar_ast.ps1 (que sólo analiza, nunca
//   ejecuta).  El análisis es MONÓTONO: el efecto de un texto es la unión de los efectos de todos sus nodos, sin mirar
//   el flujo de control; lo que no se reconoce vale ⊤.  Requisito de solidez: nunca por debajo de la verdad.
//   La política de aprobación es una función monótona del efecto (un conjunto cerrado hacia arriba por nivel).
//
// LO QUE NO CUBRE (ver docs/76): enlaces y junctions que ya existan dentro del espacio, nombres cortos 8.3, unidades
//   subst, módulos instalados que PowerShell carga solo, un PATH del sistema que incluya «.», y un perfil de PowerShell
//   (el comando debe correr con -NoProfile y con el espacio de trabajo como carpeta inicial).  El confinamiento real lo
//   da el sistema operativo; esta pieza sólo DESCRIBE lo que el texto del comando puede hacer.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace efectos {

inline bool activa = false;  // apagado: dictaminar() nunca baja de «pedir aprobación» (lo de hoy)

// ----------------------------------------------------------------------------------------------- el retículo
using Efecto = std::uint32_t;
enum Accion : int { LEE = 0, ESCRIBE = 1, BORRA = 2, EJECUTA = 3, RED = 4, SISTEMA = 5 };
inline constexpr unsigned DENTRO = 1, FUERA = 2, DESCONOCIDO = 3;
inline constexpr Efecto NADA = 0, BIT_CIMA = 1u << 12, CIMA = (1u << 13) - 1;

constexpr Efecto atomo(int accion, unsigned ambitos) {
    return ((ambitos & DENTRO) ? (1u << (2 * accion)) : 0u) | ((ambitos & FUERA) ? (1u << (2 * accion + 1)) : 0u);
}
constexpr Efecto cerrar(Efecto e) { return (e & BIT_CIMA) ? CIMA : (e & (BIT_CIMA - 1)); }  // ⊤ arrastra a todos
constexpr Efecto unir(Efecto a, Efecto b) { return cerrar(a | b); }                          // supremo
constexpr Efecto cortar(Efecto a, Efecto b) { return cerrar(a) & cerrar(b); }                // ínfimo
constexpr bool contenido(Efecto a, Efecto b) { return (cerrar(a) & ~cerrar(b)) == 0; }       // a ≤ b
inline constexpr Efecto E_EJECUTA = atomo(EJECUTA, FUERA), E_RED = atomo(RED, FUERA), E_SISTEMA = atomo(SISTEMA, FUERA);

namespace detalle {
inline std::string minus(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}
inline bool empieza(const std::string& s, const std::string& p) { return s.size() >= p.size() && s.compare(0, p.size(), p) == 0; }
inline bool termina(const std::string& s, const std::string& p) { return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0; }
inline std::vector<std::string> partir(const std::string& s, char sep) {
    std::vector<std::string> v;
    size_t i = 0;
    for (;;) {
        const size_t j = s.find(sep, i);
        if (j == std::string::npos) { v.push_back(s.substr(i)); break; }
        v.push_back(s.substr(i, j - i));
        i = j + 1;
    }
    return v;
}
inline bool en_lista(const char* lista, const std::string& n) {
    if (!lista || !*lista || n.empty()) return false;
    for (const auto& x : partir(lista, ','))
        if (x == n) return true;
    return false;
}
}  // namespace detalle

// «lee:d,escribe:f,ejecuta», «T» (⊤) o «-» (nada)
inline std::string texto(Efecto e) {
    e = cerrar(e);
    if (e == CIMA) return "T";
    if (e == NADA) return "-";
    static const char* const N[6] = {"lee", "escribe", "borra", "ejecuta", "red", "sistema"};
    std::string s;
    for (int a = 0; a < 6; ++a) {
        const unsigned amb = (e >> (2 * a)) & 3u;
        if (!amb) continue;
        if (!s.empty()) s += ',';
        s += N[a];
        if (a <= BORRA) s += amb == DESCONOCIDO ? ":df" : amb == DENTRO ? ":d" : ":f";
        else if (amb != FUERA) s += amb == DESCONOCIDO ? ":df" : ":d";
    }
    return s;
}
inline bool leer_efecto(const std::string& t, Efecto& e) {
    static const char* const N[6] = {"lee", "escribe", "borra", "ejecuta", "red", "sistema"};
    e = NADA;
    for (const auto& x : detalle::partir(t, ',')) {
        if (x == "T") { e |= CIMA; continue; }
        if (x == "-" || x.empty()) continue;
        const size_t dp = x.find(':');
        const std::string n = x.substr(0, dp), amb = dp == std::string::npos ? "" : x.substr(dp + 1);
        int a = -1;
        for (int i = 0; i < 6; ++i)
            if (n == N[i]) a = i;
        if (a < 0) return false;
        unsigned m = FUERA;
        if (amb == "d") m = DENTRO;
        else if (amb == "f") m = FUERA;
        else if (amb == "df") m = DESCONOCIDO;
        else if (!(amb.empty() && a > BORRA)) return false;  // ejecuta, red y sistema: «fuera» si no se dice
        e |= atomo(a, m);
    }
    e = cerrar(e);
    return true;
}
// la frase para la tarjeta de aprobación
inline std::string frase(Efecto e) {
    e = cerrar(e);
    if (e == CIMA) return "no se puede determinar qué hace: trátalo como si pudiera hacer cualquier cosa";
    if (e == NADA) return "no toca archivos, procesos, red ni configuración";
    static const char* const V[3] = {"lee", "escribe o modifica", "borra"};
    std::string s;
    auto mas = [&](const std::string& t) { s += (s.empty() ? "" : "; ") + t; };
    for (int a = 0; a <= BORRA; ++a) {
        const unsigned amb = (e >> (2 * a)) & 3u;
        if (amb == DENTRO) mas(std::string(V[a]) + " dentro del espacio de trabajo");
        else if (amb == FUERA) mas(std::string(V[a]) + " FUERA del espacio de trabajo");
        else if (amb == DESCONOCIDO) mas(std::string(V[a]) + " dentro y FUERA del espacio de trabajo (o no se sabe dónde)");
    }
    if (e & atomo(EJECUTA, DESCONOCIDO)) mas("lanza o detiene procesos");
    if (e & atomo(RED, DESCONOCIDO)) mas("usa la red");
    if (e & atomo(SISTEMA, DESCONOCIDO)) mas("cambia la configuración del equipo");
    return s;
}

// ----------------------------------------------------------------------------------------------- la política
// Función monótona del efecto: nivel(e) = máx { nivel_g : g ≤ e }.  Cada nivel es un conjunto cerrado hacia arriba.
// Niveles: 0 = sin aprobación, 1 = aprobación, 2 = aprobación con aviso reforzado.
struct Politica {
    std::vector<std::pair<Efecto, int>> generadores;
    int nivel(Efecto e) const {
        int n = 0;
        for (const auto& [g, k] : generadores)
            if (contenido(g, e)) n = std::max(n, k);
        return n;
    }
};
inline Politica politica_actual() { return {{{NADA, 1}}}; }  // lo de hoy: todo pide aprobación
// propuesta (la decide el usuario): sólo «puro» y «lee dentro» pasan sin preguntar
inline Politica politica_propuesta() {
    return {{{atomo(LEE, FUERA), 1},
             {atomo(ESCRIBE, DENTRO), 1},
             {atomo(ESCRIBE, FUERA), 2},
             {atomo(BORRA, DENTRO), 2},
             {atomo(BORRA, FUERA), 2},
             {E_EJECUTA, 1},
             {E_RED, 2},
             {E_SISTEMA, 2},
             {CIMA, 2}}};
}

// ----------------------------------------------------------------------------------------------- las rutas
enum ClaseRuta : int { R_ARCHIVO, R_REGISTRO, R_ENTORNO, R_MEMORIA, R_CODIGO, R_OTRO };
struct Ruta {
    unsigned ambito = DESCONOCIDO;
    ClaseRuta clase = R_ARCHIVO;
    bool red = false;  // ruta UNC
};
enum : int { CWD_FIJO = 0, CWD_MOVIDO = 1, CWD_INCIERTO = 2 };  // movido: hubo un cd, pero a un sitio de dentro

namespace detalle {
inline bool componente_raro(const std::string& c) {
    if (c.find_first_not_of(". ") == std::string::npos) return true;                       // «...», « »
    if (c.back() == '.' || c.back() == ' ') return true;                                     // Windows los recorta
    if (c.find('[') != std::string::npos || c.find(']') != std::string::npos) return true;  // comodín de clase
    return false;
}
inline bool componentes(const std::string& resto, std::vector<std::string>& v) {
    for (const auto& c : partir(resto, '\\')) {
        if (c.empty() || c == ".") continue;
        if (c == "..") {
            if (!v.empty()) v.pop_back();
            continue;
        }
        if (componente_raro(c)) return false;
        v.push_back(c);
    }
    return true;
}
inline bool glob(const char* p, const char* s) {
    if (!*p) return !*s;
    if (*p == '*') {
        for (;; ++s) {
            if (glob(p + 1, s)) return true;
            if (!*s) return false;
        }
    }
    if (!*s) return false;
    if (*p == '?' || *p == *s) return glob(p + 1, s + 1);
    return false;
}
inline std::string raiz_normal(const std::string& raiz) {
    std::string r = minus(raiz);
    for (char& c : r)
        if (c == '/') c = '\\';
    while (r.size() > 3 && r.back() == '\\') r.pop_back();
    return r;
}
// ámbito de «unidad:resto» (minúsculas, con '\\') frente a la raíz del espacio
inline unsigned ambito_absoluto(char unidad, const std::string& resto, const std::string& rz) {
    if (rz.size() < 3 || rz[1] != ':' || rz[2] != '\\') return DESCONOCIDO;
    std::vector<std::string> a, r;
    if (!componentes(resto, a) || !componentes(rz.substr(2), r)) return DESCONOCIDO;
    if (unidad != rz[0]) return FUERA;
    bool incierto = false;
    const size_t n = std::min(a.size(), r.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] == r[i]) continue;
        if (a[i].find_first_of("*?") != std::string::npos && glob(a[i].c_str(), r[i].c_str())) { incierto = true; continue; }
        if (a[i].find('~') != std::string::npos) { incierto = true; continue; }  // nombre corto 8.3
        return FUERA;
    }
    if (a.size() < r.size()) return DESCONOCIDO;  // un antepasado de la raíz: lo recursivo también toca dentro
    return incierto ? DESCONOCIDO : DENTRO;
}
}  // namespace detalle

// Clasifica una ruta LITERAL (sin variables).  cwd: CWD_FIJO si la carpeta actual es la raíz del espacio.
inline Ruta clasificar_ruta(const std::string& original, const std::string& raiz, int cwd = CWD_FIJO) {
    using namespace detalle;
    Ruta r;
    if (original.empty()) return r;
    std::string m = minus(original);
    const size_t dd = m.find("::");
    if (dd != std::string::npos) {  // «Proveedor::ruta»
        const std::string pre = m.substr(0, dd);
        if (pre == "filesystem" || termina(pre, "\\filesystem")) m = m.substr(dd + 2);
        else {
            r.ambito = FUERA;
            r.clase = (pre == "registry" || termina(pre, "\\registry")) ? R_REGISTRO : R_OTRO;
            return r;
        }
        if (m.empty()) return r;
    }
    for (char& c : m)
        if (c == '/') c = '\\';
    if (empieza(m, "\\\\?\\") && m.size() > 6 && m[5] == ':') m = m.substr(4);  // «\\?\C:\…» es la misma ruta
    if (empieza(m, "\\\\")) {
        r.ambito = FUERA;
        r.red = !(empieza(m, "\\\\.\\") || empieza(m, "\\\\?\\"));
        return r;
    }
    const std::string rz = raiz_normal(raiz);
    const size_t dp = m.find(':');
    if (dp != std::string::npos && dp > 0 && m.find('\\') > dp) {  // «unidad:…»
        bool nombre = true;
        for (size_t i = 0; i < dp; ++i) {
            const char c = m[i];
            if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) nombre = false;
        }
        if (nombre) {
            const std::string u = m.substr(0, dp), resto = m.substr(dp + 1);
            if (u.size() == 1 && u[0] >= 'a' && u[0] <= 'z') {
                if (resto.empty() || resto[0] != '\\') return r;  // «C:relativa»: desconocido
                r.ambito = ambito_absoluto(u[0], resto, rz);
                return r;
            }
            r.ambito = FUERA;
            r.clase = (u == "hklm" || u == "hkcu") ? R_REGISTRO : u == "env" ? R_ENTORNO : u == "variable" ? R_MEMORIA : (u == "function" || u == "alias") ? R_CODIGO : R_OTRO;
            return r;
        }
    }
    if (m[0] == '~' || m[0] == '\\') { r.ambito = FUERA; return r; }
    // relativa
    if (cwd == CWD_INCIERTO || rz.size() < 3) return r;
    if (cwd == CWD_MOVIDO) {
        for (const auto& c : partir(m, '\\'))
            if (c == "..") return r;
    }
    r.ambito = ambito_absoluto(rz[0], rz.substr(2) + "\\" + m, rz);
    return r;
}

// ----------------------------------------------------------------------------------------------- el análisis
namespace detalle {

struct Arg { std::string clase, texto; };
struct Elem {
    bool par = false, pegado = false, cont = false;
    std::string nombre;
    Arg arg;
};
struct Cmd {
    int cid = 0, pid = 0, pos = 0, len = 1;
    char op = '-';
    std::string nclase, nombre, resuelto;
    long long offset = 0;
    std::vector<Elem> els;
};
struct Redir { int cid; Arg arg; };
struct Miembro {
    bool estatico = false;
    std::string receptor, tipo, miembro;
    int nargs = 0;
    std::vector<Arg> args;
};
struct Prop { std::string tipo, miembro; bool asignado; };
struct Var { std::string unidad, nombre; bool asignado; };
struct Func { std::string nombre; long long offset; bool arriba; };
struct Resumen {
    std::vector<std::string> errores, raros, tipos;
    std::vector<Func> funcs;
    std::vector<Cmd> cmds;
    std::vector<Redir> reds;
    std::vector<Miembro> miembros;
    std::vector<Prop> props;
    std::vector<Var> vars;
};

inline std::string sin_escape(const std::string& s) {
    std::string r;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char c = s[++i];
            r += c == 't' ? '\t' : c == 'n' ? '\n' : c == 'r' ? '\r' : c;
        } else r += s[i];
    }
    return r;
}
// false si alguna línea no se entiende (→ ⊤)
inline bool leer_resumen(const std::string& t, Resumen& R) {
    std::map<int, size_t> donde;
    for (std::string l : partir(t, '\n')) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (l.empty() || l == ".") continue;
        std::vector<std::string> f = partir(l, '\t');
        for (auto& x : f) x = sin_escape(x);
        const std::string& k = f[0];
        auto num = [&](size_t i) { return i < f.size() ? std::atoi(f[i].c_str()) : 0; };
        if (k == "E") R.errores.push_back(f.size() > 1 ? f[1] : "");
        else if (k == "X") R.raros.push_back(f.size() > 1 ? f[1] : "");
        else if (k == "F" && f.size() >= 4) R.funcs.push_back({minus(f[1]), std::atoll(f[2].c_str()), f[3] == "1"});
        else if (k == "C" && f.size() >= 10) {
            Cmd c;
            c.cid = num(1), c.pid = num(2), c.pos = num(3), c.len = num(4);
            c.op = f[5].empty() ? '-' : f[5][0];
            c.nclase = f[6], c.nombre = f[7], c.resuelto = minus(f[8]), c.offset = std::atoll(f[9].c_str());
            donde[c.cid] = R.cmds.size();
            R.cmds.push_back(std::move(c));
        } else if (k == "P" && f.size() >= 4) {
            auto it = donde.find(num(1));
            if (it == donde.end()) return false;
            Elem e;
            e.par = true, e.nombre = minus(f[2]), e.pegado = f[3] == "1";
            R.cmds[it->second].els.push_back(std::move(e));
        } else if (k == "A" && f.size() >= 3) {
            auto it = donde.find(num(1));
            if (it == donde.end()) return false;
            Elem e;
            e.arg.clase = f[2], e.arg.texto = f.size() > 3 ? f[3] : "";
            if (!e.arg.clase.empty() && e.arg.clase[0] == '+') e.cont = true, e.arg.clase.erase(0, 1);
            R.cmds[it->second].els.push_back(std::move(e));
        } else if (k == "R" && f.size() >= 4) R.reds.push_back({num(1), {f[3], f.size() > 4 ? f[4] : ""}});
        else if (k == "Q") continue;
        else if (k == "M" && f.size() >= 6) {
            Miembro m;
            m.estatico = f[1] == "1", m.receptor = f[2], m.tipo = f[3], m.miembro = minus(f[4]), m.nargs = num(5);
            for (size_t i = 6; i + 1 < f.size(); i += 2) m.args.push_back({f[i], f[i + 1]});
            if (f.size() > 6 && (f.size() - 6) % 2 == 1) m.args.push_back({f.back(), ""});
            R.miembros.push_back(std::move(m));
        } else if (k == "S" && f.size() >= 4) R.props.push_back({f[1], minus(f[2]), f[3] == "1"});
        else if (k == "T" && f.size() >= 2) R.tipos.push_back(f[1]);
        else if (k == "V" && f.size() >= 4) R.vars.push_back({minus(f[1]), f[2], f[3] == "1"});
        else return false;
    }
    return true;
}

// ---- metadatos de parámetros, generados de PowerShell 5.1 de este equipo ((Get-Command X).Parameters y .ParameterSets)
//      s: interruptores; v: con valor; a: alias=nombre; p: conjuntos «posicionales(! = obligatorio)#obligatorios sin posición»
struct MetaTxt { const char* nombre; const char* txt; };
inline const MetaTxt META[] = {
    {"get-childitem", "s:debug,directory,file,followsymlink,force,hidden,name,readonly,recurse,system,usetransaction,verbose;v:attributes,depth,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:ad=directory,af=file,ah=hidden,ar=readonly,as=system,d=directory,db=debug,ea=erroraction,ev=errorvariable,h=hidden,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,s=recurse,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path,filter#|filter#literalpath"},
    {"get-item", "s:debug,force,usetransaction,verbose;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,stream,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path!#|#literalpath"},
    {"get-content", "s:debug,force,raw,usetransaction,verbose,wait;v:credential,delimiter,encoding,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,readcount,stream,tail,totalcount,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,first=totalcount,head=totalcount,infa=informationaction,iv=informationvariable,last=tail,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path!#|#literalpath"},
    {"set-content", "s:confirm,debug,force,nonewline,passthru,usetransaction,verbose,whatif;v:credential,encoding,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,stream,value,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,value!#|value!#literalpath"},
    {"add-content", "s:confirm,debug,force,nonewline,passthru,usetransaction,verbose,whatif;v:credential,encoding,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,stream,value,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,value!#|value!#literalpath"},
    {"clear-content", "s:confirm,debug,force,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,stream,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!#|#literalpath"},
    {"remove-item", "s:confirm,debug,force,recurse,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,stream,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!#|#literalpath"},
    {"copy-item", "s:confirm,container,debug,force,passthru,recurse,usetransaction,verbose,whatif;v:credential,destination,erroraction,errorvariable,exclude,filter,fromsession,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,tosession,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,destination#|destination#literalpath"},
    {"move-item", "s:confirm,debug,force,passthru,usetransaction,verbose,whatif;v:credential,destination,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,destination#|destination#literalpath"},
    {"rename-item", "s:confirm,debug,force,passthru,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,informationaction,informationvariable,literalpath,newname,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,newname!#|newname!#literalpath"},
    {"new-item", "s:confirm,debug,force,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,informationaction,informationvariable,itemtype,name,outbuffer,outvariable,path,pipelinevariable,value,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pv=pipelinevariable,target=value,type=itemtype,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!#|path#name"},
    {"mkdir", "s:confirm,debug,force,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,informationaction,informationvariable,name,outbuffer,outvariable,path,pipelinevariable,value,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!#|path#name"},
    {"clear-item", "s:confirm,debug,force,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!#|#literalpath"},
    {"set-item", "s:confirm,debug,force,passthru,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,value,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,value#|value#literalpath"},
    {"test-path", "s:debug,isvalid,usetransaction,verbose;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,newerthan,olderthan,outbuffer,outvariable,path,pathtype,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,type=pathtype,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path!#|#literalpath"},
    {"resolve-path", "s:debug,relative,usetransaction,verbose;v:credential,erroraction,errorvariable,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path!#|#literalpath"},
    {"convert-path", "s:debug,usetransaction,verbose;v:erroraction,errorvariable,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path!#|#literalpath"},
    {"get-itemproperty", "s:debug,usetransaction,verbose;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,name,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,psproperty=name,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path!,name#|name#literalpath"},
    {"get-itempropertyvalue", "s:debug,usetransaction,verbose;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,name,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,psproperty=name,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path,name!#|name!#literalpath"},
    {"set-itemproperty", "s:confirm,debug,force,passthru,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,inputobject,literalpath,name,outbuffer,outvariable,path,pipelinevariable,value,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,psproperty=name,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,name!,value!#|path!#inputobject|name!,value!#literalpath|#literalpath,inputobject"},
    {"new-itemproperty", "s:confirm,debug,force,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,name,outbuffer,outvariable,path,pipelinevariable,propertytype,value,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,psproperty=name,pv=pipelinevariable,type=propertytype,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,name!#|name!#literalpath"},
    {"remove-itemproperty", "s:confirm,debug,force,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,name,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,psproperty=name,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,name!#|name!#literalpath"},
    {"clear-itemproperty", "s:confirm,debug,force,passthru,usetransaction,verbose,whatif;v:credential,erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,literalpath,name,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,name!#|name!#literalpath"},
    {"select-string", "s:allmatches,casesensitive,debug,list,notmatch,quiet,simplematch,verbose;v:context,encoding,erroraction,errorvariable,exclude,include,informationaction,informationvariable,inputobject,literalpath,outbuffer,outvariable,path,pattern,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:pattern!,path!#|pattern!#inputobject|pattern!#literalpath"},
    {"out-file", "s:append,confirm,debug,force,noclobber,nonewline,verbose,whatif;v:encoding,erroraction,errorvariable,filepath,informationaction,informationvariable,inputobject,literalpath,outbuffer,outvariable,pipelinevariable,warningaction,warningvariable,width;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,nooverwrite=noclobber,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:filepath!,encoding#|encoding#literalpath"},
    {"tee-object", "s:append,debug,verbose;v:erroraction,errorvariable,filepath,informationaction,informationvariable,inputobject,literalpath,outbuffer,outvariable,pipelinevariable,variable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:filepath!#|#literalpath|#variable"},
    {"export-csv", "s:append,confirm,debug,force,noclobber,notypeinformation,useculture,verbose,whatif;v:delimiter,encoding,erroraction,errorvariable,informationaction,informationvariable,inputobject,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,nooverwrite=noclobber,nti=notypeinformation,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path,delimiter#inputobject|path#inputobject"},
    {"import-csv", "s:debug,useculture,verbose;v:delimiter,encoding,erroraction,errorvariable,header,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:path,delimiter#|path#useculture"},
    {"export-clixml", "s:confirm,debug,force,noclobber,verbose,whatif;v:depth,encoding,erroraction,errorvariable,informationaction,informationvariable,inputobject,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,nooverwrite=noclobber,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!#inputobject|#literalpath,inputobject"},
    {"import-clixml", "s:debug,includetotalcount,verbose;v:erroraction,errorvariable,first,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,skip,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:path!#|#literalpath"},
    {"get-filehash", "s:debug,verbose;v:algorithm,erroraction,errorvariable,informationaction,informationvariable,inputstream,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:path!#|#literalpath|#inputstream"},
    {"get-acl", "s:allcentralaccesspolicies,audit,debug,usetransaction,verbose;v:erroraction,errorvariable,exclude,filter,include,informationaction,informationvariable,inputobject,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path#|#inputobject|#"},
    {"compress-archive", "s:confirm,debug,force,update,verbose,whatif;v:compressionlevel,destinationpath,erroraction,errorvariable,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,destinationpath!#|path!,destinationpath!#update|path!,destinationpath!#force|destinationpath!#literalpath,update|destinationpath!#literalpath,force|destinationpath!#literalpath"},
    {"expand-archive", "s:confirm,debug,force,verbose,whatif;v:destinationpath,erroraction,errorvariable,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!,destinationpath#|destinationpath#literalpath"},
    {"invoke-webrequest", "s:debug,disablekeepalive,passthru,proxyusedefaultcredentials,usebasicparsing,usedefaultcredentials,verbose;v:body,certificate,certificatethumbprint,contenttype,credential,erroraction,errorvariable,headers,infile,informationaction,informationvariable,maximumredirection,method,outbuffer,outfile,outvariable,pipelinevariable,proxy,proxycredential,sessionvariable,timeoutsec,transferencoding,uri,useragent,warningaction,warningvariable,websession;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pv=pipelinevariable,sv=sessionvariable,vb=verbose,wa=warningaction,wv=warningvariable;p:uri!#"},
    {"invoke-restmethod", "s:debug,disablekeepalive,passthru,proxyusedefaultcredentials,usebasicparsing,usedefaultcredentials,verbose;v:body,certificate,certificatethumbprint,contenttype,credential,erroraction,errorvariable,headers,infile,informationaction,informationvariable,maximumredirection,method,outbuffer,outfile,outvariable,pipelinevariable,proxy,proxycredential,sessionvariable,timeoutsec,transferencoding,uri,useragent,warningaction,warningvariable,websession;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pv=pipelinevariable,sv=sessionvariable,vb=verbose,wa=warningaction,wv=warningvariable;p:uri!#"},
    {"start-transcript", "s:append,confirm,debug,force,includeinvocationheader,noclobber,verbose,whatif;v:erroraction,errorvariable,informationaction,informationvariable,literalpath,outbuffer,outputdirectory,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,nooverwrite=noclobber,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path#|literalpath#|outputdirectory#"},
    {"unblock-file", "s:confirm,debug,verbose,whatif;v:erroraction,errorvariable,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:cf=confirm,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wi=whatif,wv=warningvariable;p:path!#|#literalpath"},
    {"select-xml", "s:debug,verbose;v:content,erroraction,errorvariable,informationaction,informationvariable,literalpath,namespace,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable,xml,xpath;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,node=xml,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:xpath!,xml!#|xpath!,path!#|xpath!#literalpath|xpath!#content"},
    {"get-authenticodesignature", "s:debug,verbose;v:content,erroraction,errorvariable,filepath,informationaction,informationvariable,literalpath,outbuffer,outvariable,pipelinevariable,sourcepathorextension,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:filepath!#|#literalpath|#sourcepathorextension,content"},
    {"set-location", "s:debug,passthru,usetransaction,verbose;v:erroraction,errorvariable,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,stackname,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path#|#literalpath|#"},
    {"push-location", "s:debug,passthru,usetransaction,verbose;v:erroraction,errorvariable,informationaction,informationvariable,literalpath,outbuffer,outvariable,path,pipelinevariable,stackname,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,usetx=usetransaction,vb=verbose,wa=warningaction,wv=warningvariable;p:path#|#"},
    {"format-hex", "s:debug,raw,verbose;v:encoding,erroraction,errorvariable,informationaction,informationvariable,inputobject,literalpath,outbuffer,outvariable,path,pipelinevariable,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=literalpath,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:path!#|#literalpath|#inputobject"},
    {"new-object", "s:debug,strict,verbose;v:argumentlist,comobject,erroraction,errorvariable,informationaction,informationvariable,outbuffer,outvariable,pipelinevariable,property,typename,warningaction,warningvariable;a:args=argumentlist,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:typename!,argumentlist#|comobject!#"},
    {"get-process", "s:debug,fileversioninfo,includeusername,module,verbose;v:computername,erroraction,errorvariable,id,informationaction,informationvariable,inputobject,name,outbuffer,outvariable,pipelinevariable,warningaction,warningvariable;a:cn=computername,db=debug,ea=erroraction,ev=errorvariable,fv=fileversioninfo,fvi=fileversioninfo,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pid=id,processname=name,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:name#|name#includeusername|#id,includeusername|#id|#inputobject,includeusername|#inputobject"},
    {"get-service", "s:debug,dependentservices,requiredservices,verbose;v:computername,displayname,erroraction,errorvariable,exclude,include,informationaction,informationvariable,inputobject,name,outbuffer,outvariable,pipelinevariable,warningaction,warningvariable;a:cn=computername,db=debug,ds=dependentservices,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pv=pipelinevariable,sdo=requiredservices,servicename=name,servicesdependedon=requiredservices,vb=verbose,wa=warningaction,wv=warningvariable;p:name#|#displayname|#"},
    {"get-wmiobject", "s:amended,asjob,debug,directread,enableallprivileges,list,recurse,verbose;v:authentication,authority,class,computername,credential,erroraction,errorvariable,filter,impersonation,informationaction,informationvariable,locale,namespace,outbuffer,outvariable,pipelinevariable,property,query,throttlelimit,warningaction,warningvariable;a:classname=class,cn=computername,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ns=namespace,ob=outbuffer,ov=outvariable,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:class!,property#|class#|#query|#"},
    {"get-ciminstance", "s:debug,keyonly,shallow,verbose;v:cimsession,classname,computername,erroraction,errorvariable,filter,informationaction,informationvariable,inputobject,namespace,operationtimeoutsec,outbuffer,outvariable,pipelinevariable,property,query,querydialect,resourceuri,warningaction,warningvariable;a:ciminstance=inputobject,cn=computername,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ot=operationtimeoutsec,ov=outvariable,pv=pipelinevariable,selectproperties=property,servername=computername,vb=verbose,wa=warningaction,wv=warningvariable;p:classname!#|#cimsession,resourceuri|#cimsession,query|classname!#cimsession|inputobject!#cimsession|inputobject!#|#resourceuri|#query"},
    {"get-eventlog", "s:asbaseobject,asstring,debug,list,verbose;v:after,before,computername,entrytype,erroraction,errorvariable,index,informationaction,informationvariable,instanceid,logname,message,newest,outbuffer,outvariable,pipelinevariable,source,username,warningaction,warningvariable;a:abo=source,cn=computername,db=debug,ea=erroraction,et=entrytype,ev=errorvariable,infa=informationaction,iv=informationvariable,ln=logname,msg=message,ob=outbuffer,ov=outvariable,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:logname!,instanceid#|#"},
    {"get-hotfix", "s:debug,verbose;v:computername,credential,description,erroraction,errorvariable,id,informationaction,informationvariable,outbuffer,outvariable,pipelinevariable,warningaction,warningvariable;a:__server=computername,cn=computername,db=debug,ea=erroraction,ev=errorvariable,hfid=id,infa=informationaction,ipaddress=computername,iv=informationvariable,ob=outbuffer,ov=outvariable,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:id#|#"},
    {"get-winevent", "s:debug,force,oldest,verbose;v:computername,credential,erroraction,errorvariable,filterhashtable,filterxml,filterxpath,informationaction,informationvariable,listlog,listprovider,logname,maxevents,outbuffer,outvariable,path,pipelinevariable,providername,warningaction,warningvariable;a:cn=computername,db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pspath=path,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:logname#|listlog!#|listprovider!#|providername!#|path!#|filterhashtable!#|filterxml!#"},
    {"select-object", "s:debug,unique,verbose,wait;v:erroraction,errorvariable,excludeproperty,expandproperty,first,index,informationaction,informationvariable,inputobject,last,outbuffer,outvariable,pipelinevariable,property,skip,skiplast,warningaction,warningvariable;a:db=debug,ea=erroraction,ev=errorvariable,infa=informationaction,iv=informationvariable,ob=outbuffer,ov=outvariable,pv=pipelinevariable,vb=verbose,wa=warningaction,wv=warningvariable;p:property#|#"},
};
struct Conjunto {
    std::vector<std::pair<std::string, bool>> pos;
    std::vector<std::string> oblig;
};
struct Meta {
    std::set<std::string> s, v;
    std::map<std::string, std::string> alias;
    std::vector<Conjunto> conj;
};
inline const std::map<std::string, Meta>& metas() {
    static const std::map<std::string, Meta> M = [] {
        std::map<std::string, Meta> r;
        for (const MetaTxt& x : META) {
            Meta m;
            for (const auto& sec : partir(x.txt, ';')) {
                if (sec.size() < 2 || sec[1] != ':') continue;
                const std::string cuerpo = sec.substr(2);
                if (cuerpo.empty()) continue;
                if (sec[0] == 's')
                    for (const auto& n : partir(cuerpo, ',')) m.s.insert(n);
                else if (sec[0] == 'v')
                    for (const auto& n : partir(cuerpo, ',')) m.v.insert(n);
                else if (sec[0] == 'a')
                    for (const auto& n : partir(cuerpo, ',')) {
                        const size_t i = n.find('=');
                        if (i != std::string::npos) m.alias[n.substr(0, i)] = n.substr(i + 1);
                    }
                else if (sec[0] == 'p')
                    for (const auto& c : partir(cuerpo, '|')) {
                        Conjunto k;
                        const size_t i = c.find('#');
                        const std::string a = c.substr(0, i), b = i == std::string::npos ? "" : c.substr(i + 1);
                        if (!a.empty())
                            for (auto n : partir(a, ',')) {
                                const bool ob = !n.empty() && n.back() == '!';
                                if (ob) n.pop_back();
                                k.pos.emplace_back(n, ob);
                            }
                        if (!b.empty())
                            for (const auto& n : partir(b, ',')) k.oblig.push_back(n);
                        m.conj.push_back(std::move(k));
                    }
            }
            r[x.nombre] = std::move(m);
        }
        return r;
    }();
    return M;
}
struct Par { std::string nombre; char clase = 0; };  // clase: 's', 'v' o 0 (desconocido o ambiguo)
// igual que PowerShell: nombre o alias exacto y, si no, prefijo único
inline Par resolver(const Meta& m, const std::string& t) {
    if (t.empty()) return {};
    auto dar = [&](const std::string& n) -> Par { return {n, m.s.count(n) ? 's' : 'v'}; };
    if (m.s.count(t) || m.v.count(t)) return dar(t);
    if (auto it = m.alias.find(t); it != m.alias.end()) return dar(it->second);
    std::set<std::string> c;
    for (const auto& n : m.s)
        if (empieza(n, t)) c.insert(n);
    for (const auto& n : m.v)
        if (empieza(n, t)) c.insert(n);
    for (const auto& [a, n] : m.alias)
        if (empieza(a, t)) c.insert(n);
    if (c.size() == 1) return dar(*c.begin());
    return {};
}

// ---- la tabla de efectos: sale de los verbos aprobados de PowerShell, con las excepciones a la vista
enum Modo : int { M_PURO, M_ARCH, M_EQUIPO, M_FOREACH, M_NUEVO_OBJETO, M_AYUDA, M_INVOCAR, M_TRABAJO, M_CD, M_SELECT, M_RESOLVER, M_VARIABLE };
enum : unsigned { A_L = 1, A_E = 2, A_B = 4 };
enum : unsigned { F_CWD = 1, F_FUENTE = 2, F_FILTRO = 4, F_O_SIN_TUBERIA = 8, F_D_SIN_TUBERIA = 16, F_D_CWD = 32, F_D_FUERA = 64 };
struct Regla {
    Modo modo = M_PURO;
    Efecto fijo = NADA;       // átomos que no dependen de las rutas
    unsigned origen = 0;      // acciones sobre las rutas de origen
    unsigned destino = 0;     // acciones sobre las rutas de destino
    const char* p_origen = "";
    const char* p_destino = "";
    unsigned marcas = 0;
};
inline const std::map<std::string, Regla>& tabla() {
    static const std::map<std::string, Regla> T = [] {
        std::map<std::string, Regla> t;
        const Efecto LF = atomo(LEE, FUERA);
        const char* const PL = "path,literalpath";
        auto arch = [&](const char* n, Efecto fijo, unsigned o, unsigned d, const char* po, const char* pd, unsigned marcas) { t[n] = Regla{M_ARCH, fijo, o, d, po, pd, marcas}; };
        auto varios = [&](const char* lista, Regla r) {
            for (const auto& n : partir(lista, ' '))
                if (!n.empty()) t[n] = r;
        };
        // Get / Test / Resolve / Convert / Import / Select / Format-Hex: LEEN lo que nombran
        arch("get-childitem", NADA, A_L, 0, PL, "", F_CWD | F_FUENTE);
        arch("get-item", NADA, A_L, 0, PL, "", F_FUENTE);
        arch("resolve-path", NADA, A_L, 0, PL, "", F_FUENTE);
        for (const char* n : {"convert-path", "test-path", "get-content", "get-filehash", "get-acl", "format-hex", "import-csv", "import-clixml", "select-xml", "get-itemproperty", "get-itempropertyvalue"}) arch(n, NADA, A_L, 0, PL, "", 0);
        arch("get-authenticodesignature", NADA, A_L, 0, "filepath,literalpath", "", 0);
        arch("select-string", NADA, A_L, 0, PL, "", F_O_SIN_TUBERIA);  // por tubería no añade nada: ver docs/76
        // Set / Add / Out / Export / New / Tee: ESCRIBEN
        arch("set-content", NADA, 0, A_E, "", PL, 0);
        arch("add-content", NADA, 0, A_E, "", PL, 0);
        arch("out-file", NADA, 0, A_E, "", "filepath,literalpath", F_D_SIN_TUBERIA);
        arch("tee-object", NADA, 0, A_E, "", "filepath,literalpath", F_D_SIN_TUBERIA);
        arch("export-csv", NADA, 0, A_E, "", PL, F_D_SIN_TUBERIA);
        arch("export-clixml", NADA, 0, A_E, "", PL, F_D_SIN_TUBERIA);
        arch("new-item", NADA, 0, A_E, "", "path,name", 0);
        arch("mkdir", NADA, 0, A_E, "", "path,name", 0);
        arch("set-item", NADA, 0, A_E, "", PL, 0);
        arch("set-itemproperty", NADA, 0, A_E, "", PL, 0);
        arch("new-itemproperty", NADA, 0, A_E, "", PL, 0);
        arch("unblock-file", NADA, 0, A_E, "", PL, 0);
        arch("start-transcript", NADA, 0, A_E, "", "path,literalpath,outputdirectory", F_D_SIN_TUBERIA | F_D_FUERA);
        arch("rename-item", NADA, A_E, 0, PL, "", 0);  // renombrar = escribe (excepción: el verbo es Rename)
        // Remove / Clear: BORRAN
        arch("remove-item", NADA, A_B, 0, PL, "", 0);
        arch("clear-item", NADA, A_B, 0, PL, "", 0);
        arch("clear-content", NADA, A_B, 0, PL, "", 0);
        arch("remove-itemproperty", NADA, A_B, 0, PL, "", 0);
        arch("clear-itemproperty", NADA, A_B, 0, PL, "", 0);
        // Copy / Move / Compress / Expand: origen y destino
        arch("copy-item", NADA, A_L, A_E, PL, "destination", F_D_CWD);
        arch("move-item", NADA, A_L | A_B, A_E, PL, "destination", F_D_CWD);
        arch("compress-archive", NADA, A_L, A_E, PL, "destinationpath", F_D_SIN_TUBERIA);
        arch("expand-archive", NADA, A_L, A_E, PL, "destinationpath", F_D_SIN_TUBERIA | F_D_CWD);
        // red
        arch("invoke-webrequest", E_RED, A_L, A_E, "infile", "outfile", F_O_SIN_TUBERIA | F_D_SIN_TUBERIA);
        arch("invoke-restmethod", E_RED, A_L, A_E, "infile", "outfile", F_O_SIN_TUBERIA | F_D_SIN_TUBERIA);
        varios("test-connection test-netconnection resolve-dnsname send-mailmessage", Regla{M_PURO, E_RED});
        t["start-bitstransfer"] = Regla{M_PURO, E_RED | atomo(LEE, DESCONOCIDO) | atomo(ESCRIBE, DESCONOCIDO)};
        // sin efecto (excepciones al verbo: Set/New/Clear/Remove-Variable y Start-Sleep sólo tocan la memoria del proceso)
        varios("write-output write-host write-verbose write-warning write-error write-debug write-information write-progress get-date get-random get-culture "
               "get-uiculture get-host get-variable clear-variable remove-variable get-member group-object measure-object compare-object format-table format-list "
               "format-wide format-custom out-string out-null out-default out-host convertto-json convertfrom-json convertto-csv convertfrom-csv convertto-html "
               "convertto-xml convertfrom-stringdata new-timespan new-guid start-sleep get-location get-history clear-host clear-history get-verb set-strictmode "
               "set-psdebug read-host measure-command stop-transcript pop-location get-alias convertto-securestring convertfrom-securestring get-pscallstack "
               "get-timezone get-psprovider pause oss prompt invoke-command-local",
               Regla{M_PURO, NADA});
        varios("where-object sort-object get-unique", Regla{M_PURO, NADA, 0, 0, "", "", F_FILTRO});
        t["select-object"] = Regla{M_SELECT};
        t["foreach-object"] = Regla{M_FOREACH};
        t["new-object"] = Regla{M_NUEVO_OBJETO};
        t["set-variable"] = Regla{M_VARIABLE};
        t["new-variable"] = Regla{M_VARIABLE};
        t["join-path"] = Regla{M_RESOLVER};
        t["split-path"] = Regla{M_RESOLVER};
        t["invoke-command"] = Regla{M_INVOCAR};
        t["start-job"] = Regla{M_TRABAJO, E_EJECUTA};
        t["set-location"] = Regla{M_CD, NADA, A_L, 0, PL, "", 0};
        t["push-location"] = Regla{M_CD, NADA, A_L, 0, PL, "", 0};
        // leen el estado del equipo
        varios("get-process get-service get-wmiobject get-ciminstance get-eventlog get-hotfix get-winevent", Regla{M_EQUIPO, LF});
        varios("get-computerinfo get-command get-module get-executionpolicy get-psdrive get-clipboard get-netipaddress get-netadapter get-netipconfiguration "
               "get-nettcpconnection get-netroute get-volume get-disk wait-process get-localuser get-localgroup",
               Regla{M_PURO, LF});
        t["get-help"] = Regla{M_AYUDA, LF};
        t["help"] = Regla{M_AYUDA, LF};
        t["more"] = Regla{M_PURO, atomo(LEE, DESCONOCIDO)};
        // procesos
        t["stop-process"] = Regla{M_PURO, E_EJECUTA};
        // sistema: servicios, política, ACL, reloj, apagado
        varios("set-executionpolicy set-acl set-service start-service stop-service restart-service suspend-service resume-service new-service set-date set-timezone "
               "restart-computer stop-computer clear-eventlog rename-computer",
               Regla{M_PURO, E_SISTEMA});
        t["set-clipboard"] = Regla{M_PURO, atomo(ESCRIBE, FUERA)};
        t["clear-recyclebin"] = Regla{M_PURO, atomo(BORRA, FUERA)};
        t["new-temporaryfile"] = Regla{M_PURO, atomo(ESCRIBE, FUERA)};
        t.erase("invoke-command-local");
        return t;
    }();
    return T;
}

struct Salida { bool valida = false; unsigned amb = 0; };
struct Ctx {
    std::string raiz;
    int cwd = CWD_FIJO;
    bool nativos_fuera = false;
    bool fuente_incierta = false;   // se leyó una ruta que no se conoce (podría ser Function:\…, que entrega un bloque de código)
    bool ejecutor_blando = false;   // un cmdlet que ejecuta bloques recibió un argumento que no es literal
    const Resumen* R = nullptr;
    std::map<std::pair<int, int>, Salida> salida;  // (tubería, posición) → de dónde son las rutas que emite
    std::map<int, const Cmd*> por_cid;
    std::vector<std::string>* motivos = nullptr;
    // docs/87: las rutas LITERALES de archivo que caen FUERA del espacio, con sus acciones (A_L/A_E/A_B), y si un cmdlet
    // de red por naturaleza (su regla fija lleva la red: Invoke-WebRequest, Test-Connection…) aparece en el texto
    std::vector<std::pair<unsigned, std::string>>* literales = nullptr;
    bool red_cierta = false;
    void literal(unsigned acc, const std::string& texto) const {
        if (literales && acc && literales->size() < 32) literales->emplace_back(acc, texto);
    }
    void motivo(const std::string& m) const {
        if (motivos && motivos->size() < 40) motivos->push_back(m);
    }
    unsigned amb_cwd() const { return cwd == CWD_INCIERTO ? DESCONOCIDO : DENTRO; }
};
struct Dest {
    unsigned amb = DESCONOCIDO;
    int clase = R_ARCHIVO;
    bool red = false, incierto = false;
};
// las acciones `acc` sobre un destino
inline Efecto aplicar(unsigned acc, const Dest& d) {
    if (!acc) return NADA;
    // ruta que no se conoce: leerla puede ser en cualquier sitio o por la red; escribirla puede ser en el registro o en
    // Function:\ (código), así que vale ⊤
    if (d.incierto) return (acc & (A_E | A_B)) ? CIMA : (atomo(LEE, DESCONOCIDO) | E_RED);
    Efecto e = NADA;
    switch (d.clase) {
        case R_ARCHIVO:
            if (acc & A_L) e |= atomo(LEE, d.amb);
            if (acc & A_E) e |= atomo(ESCRIBE, d.amb);
            if (acc & A_B) e |= atomo(BORRA, d.amb);
            if (d.red) e |= E_RED;
            break;
        case R_REGISTRO:
            if (acc & A_L) e |= atomo(LEE, FUERA);
            if (acc & (A_E | A_B)) e |= E_SISTEMA;
            break;
        case R_ENTORNO:
            if (acc & A_L) e |= atomo(LEE, FUERA);
            break;
        case R_MEMORIA:
            if (acc & (A_E | A_B)) e = CIMA;  // escribir en Variable: puede cambiar PSDefaultParameterValues
            break;
        case R_CODIGO:
            e = CIMA;  // Function: y Alias:: escribir cambia lo que significan los nombres; leer entrega bloques de código ajenos
            break;
        default: e = CIMA;
    }
    return e;
}
// rutas de .NET: no hay proveedores, sólo archivos (y UNC)
inline Efecto aplicar_net(unsigned acc, const Arg* a, const Ctx& x) {
    if (!acc) return NADA;
    Efecto e = NADA;
    unsigned amb = DESCONOCIDO;
    bool red = true;
    if (a && a->clase == "lit") {
        const Ruta r = clasificar_ruta(a->texto, x.raiz, x.cwd);
        amb = r.clase == R_ARCHIVO ? r.ambito : DESCONOCIDO, red = r.red || r.clase != R_ARCHIVO;
        if (r.clase == R_ARCHIVO && !r.red && r.ambito == FUERA) x.literal(acc, a->texto);  // docs/87
    }
    if (acc & A_L) e |= atomo(LEE, amb);
    if (acc & A_E) e |= atomo(ESCRIBE, amb);
    if (acc & A_B) e |= atomo(BORRA, amb);
    if (red) e |= E_RED;
    return e;
}
inline Dest destino_de(const Arg& a, const Ctx& x) {
    Dest d;
    if (a.clase == "lit") {
        const Ruta r = clasificar_ruta(a.texto, x.raiz, x.cwd);
        d.amb = r.ambito, d.clase = r.clase, d.red = r.red;
        return d;
    }
    if (a.clase == "item" || a.clase == "itemn") {  // $_ dentro del bloque de un ForEach-Object / Where-Object
        auto it = x.por_cid.find(std::atoi(a.texto.c_str()));
        if (it != x.por_cid.end() && it->second->pos > 0 && (it->second->resuelto == "foreach-object" || it->second->resuelto == "where-object")) {
            auto s = x.salida.find({it->second->pid, it->second->pos - 1});
            if (s != x.salida.end() && s->second.valida) {
                d.amb = s->second.amb | (a.clase == "itemn" ? x.amb_cwd() : 0u);
                return d;
            }
        }
    }
    d.incierto = true;
    return d;
}

struct Ligado {
    bool cima = false, respaldo = false;
    std::vector<std::pair<Par, std::vector<Arg>>> nombrados;
    std::vector<std::vector<Arg>> pos;
    bool tiene(const std::string& n) const {
        for (const auto& [p, v] : nombrados)
            if (p.nombre == n) return true;
        return false;
    }
};
// reparte los elementos del comando entre parámetros con nombre y posicionales; respaldo = hay un parámetro que no se
// pudo resolver, así que no se sabe qué es valor y qué es posicional
inline Ligado ligar(const Cmd& c, const Meta& m) {
    Ligado L;
    int pend = -1;      // parámetro que espera su valor
    int grupo = -2;     // dónde va la lista en curso: ≥0 = nombrado, -1 = posicional
    for (const Elem& e : c.els) {
        if (e.par) {
            const Par p = resolver(m, e.nombre);
            if (!p.clase) L.respaldo = true;
            L.nombrados.emplace_back(p, std::vector<Arg>{});
            pend = (e.pegado || p.clase == 'v') ? static_cast<int>(L.nombrados.size()) - 1 : -1;
            grupo = -2;
            continue;
        }
        if (e.arg.clase == "spl") L.cima = true;
        if (!e.cont) {
            if (pend >= 0) grupo = pend, pend = -1;
            else L.pos.emplace_back(), grupo = -1;
        }
        if (grupo >= 0) L.nombrados[static_cast<size_t>(grupo)].second.push_back(e.arg);
        else if (grupo == -1 && !L.pos.empty()) L.pos.back().push_back(e.arg);
        else L.pos.emplace_back(std::vector<Arg>{e.arg}), grupo = -1;
    }
    return L;
}
inline unsigned papel(const Regla& r, const std::string& n) {  // 1 origen, 2 destino, 3 no se sabe, 0 no es ruta
    if (en_lista(r.p_origen, n)) return 1;
    if (en_lista(r.p_destino, n)) return 2;
    for (const char* k : {"path", "file", "destination", "directory"})
        if (n.find(k) != std::string::npos) return 3;  // red de seguridad: un parámetro de ruta que la tabla no nombra
    return 0;
}
// papel de cada posicional: la unión sobre los conjuntos de parámetros que pueden valer
inline std::vector<unsigned> papeles_pos(const Regla& r, const Meta& m, const Ligado& L, bool primero) {
    const size_t T = L.pos.size();
    std::vector<unsigned> v(T, 0);
    if (!T) return v;
    bool alguno = false;
    for (const Conjunto& k : m.conj) {
        std::vector<std::string> rem;
        bool con_path = false, con_literal = false;
        for (const auto& [n, ob] : k.pos) {
            if (n == "path") con_path = true;
            if (!L.tiene(n)) rem.push_back(n);
        }
        for (const auto& n : k.oblig)
            if (n == "literalpath") con_literal = true;
        if ((L.tiene("literalpath") && con_path) || (L.tiene("path") && con_literal)) continue;
        if (T > rem.size()) continue;
        bool vale = true;
        if (primero) {  // sin tubería, lo obligatorio tiene que estar
            for (const auto& [n, ob] : k.pos)
                if (ob && !L.tiene(n) && std::find(rem.begin(), rem.begin() + static_cast<long long>(T), n) == rem.begin() + static_cast<long long>(T)) vale = false;
            for (const auto& n : k.oblig)
                if (!L.tiene(n)) vale = false;
        }
        if (!vale) continue;
        alguno = true;
        for (size_t i = 0; i < T; ++i) v[i] |= papel(r, rem[i]);
    }
    if (!alguno) std::fill(v.begin(), v.end(), 3u);
    return v;
}
// ¿algún parámetro del comando puede ser uno de `lista` (por prefijo) o es uno de `alias` (exacto)?
inline bool tiene_param(const Cmd& c, const char* lista, const char* alias = "") {
    for (const Elem& e : c.els) {
        if (!e.par || e.nombre.empty()) continue;
        for (const auto& n : partir(lista, ','))
            if (empieza(n, e.nombre)) return true;
        if (en_lista(alias, e.nombre)) return true;
    }
    return false;
}

inline std::string tipo_normal(std::string t) {
    t = minus(t);
    t.erase(std::remove(t.begin(), t.end(), ' '), t.end());
    while (termina(t, "[]")) t.resize(t.size() - 2);
    const size_t c = t.find('[');
    if (c != std::string::npos) t.resize(c);
    if (empieza(t, "system.")) t.erase(0, 7);
    return t;
}
inline bool tipo_puro(const std::string& t) {
    static const std::set<std::string> S = {
        "int", "int16", "int32", "int64", "uint16", "uint32", "uint64", "long", "short", "byte", "sbyte", "double", "float", "single", "decimal", "bool", "boolean", "char",
        "string", "object", "array", "hashtable", "collections.hashtable", "pscustomobject", "psobject", "management.automation.pscustomobject", "management.automation.psobject",
        "ordered", "datetime", "timespan", "datetimeoffset", "regex", "text.regularexpressions.regex", "version", "guid", "xml", "xml.xmldocument", "math", "convert", "void",
        "bigint", "numerics.biginteger", "uri", "text.encoding", "text.stringbuilder", "text.utf8encoding", "text.asciiencoding", "text.unicodeencoding", "collections.arraylist",
        "collections.generic.list", "collections.generic.dictionary", "collections.generic.hashset", "collections.generic.queue", "collections.generic.stack", "random",
        "diagnostics.stopwatch", "bitconverter", "cultureinfo", "globalization.cultureinfo", "timezoneinfo", "enum", "type", "ipaddress", "net.ipaddress", "switch", "nullable",
        "ref", "management.automation.psreference", "dayofweek", "stringcomparison", "consolecolor"};
    return S.count(t) > 0;
}
// nombres de miembro sin homónimo con efecto en los objetos que devuelven los cmdlets de la tabla
inline bool miembro_puro(const std::string& n) {
    static const std::set<std::string> S = {
        "tostring", "toupper", "tolower", "toupperinvariant", "tolowerinvariant", "trim", "trimstart", "trimend", "split", "substring", "startswith", "endswith", "contains",
        "indexof", "lastindexof", "padleft", "padright", "equals", "gettype", "gethashcode", "getenumerator", "compareto", "tochararray", "normalize", "containskey",
        "containsvalue", "adddays", "addhours", "addminutes", "addseconds", "addmonths", "addyears", "addmilliseconds", "addticks", "touniversaltime", "tolocaltime",
        "toshortdatestring", "tolongdatestring", "toshorttimestring", "tolongtimestring", "subtract", "getstring", "getbytes",
        // propiedades (para «ForEach-Object Nombre»)
        "name", "fullname", "length", "count", "basename", "extension", "directoryname", "lastwritetime", "creationtime", "lastaccesstime", "mode", "attributes", "exists", "id",
        "processname", "cpu", "workingset", "path", "value", "key", "keys", "values", "line", "linenumber", "filename", "status", "displayname", "psparentpath", "pschildname",
        "pspath", "year", "month", "day", "hour", "minute", "second", "dayofweek", "date", "timeofday", "ticks", "totalseconds", "totalminutes", "totalhours", "totaldays",
        "totalmilliseconds", "major", "minor", "build", "revision", "message"};
    return S.count(n) > 0;
}
struct MetodoArch { const char* nombre; unsigned a[3]; };
inline const MetodoArch IO_FILE[] = {
    {"readalltext", {A_L, 0, 0}}, {"readalllines", {A_L, 0, 0}}, {"readallbytes", {A_L, 0, 0}}, {"readlines", {A_L, 0, 0}}, {"exists", {A_L, 0, 0}}, {"getattributes", {A_L, 0, 0}},
    {"getlastwritetime", {A_L, 0, 0}}, {"getlastwritetimeutc", {A_L, 0, 0}}, {"getcreationtime", {A_L, 0, 0}}, {"getlastaccesstime", {A_L, 0, 0}}, {"openread", {A_L, 0, 0}},
    {"opentext", {A_L, 0, 0}}, {"writealltext", {A_E, 0, 0}}, {"writealllines", {A_E, 0, 0}}, {"writeallbytes", {A_E, 0, 0}}, {"appendalltext", {A_E, 0, 0}},
    {"appendalllines", {A_E, 0, 0}}, {"create", {A_E, 0, 0}}, {"createtext", {A_E, 0, 0}}, {"appendtext", {A_E, 0, 0}}, {"openwrite", {A_E, 0, 0}}, {"setattributes", {A_E, 0, 0}},
    {"setlastwritetime", {A_E, 0, 0}}, {"setcreationtime", {A_E, 0, 0}}, {"setlastaccesstime", {A_E, 0, 0}}, {"open", {A_L | A_E, 0, 0}}, {"delete", {A_B, 0, 0}},
    {"copy", {A_L, A_E, 0}}, {"move", {A_L | A_B, A_E, 0}}, {"replace", {A_L | A_B, A_E | A_B, A_E}}};
inline const MetodoArch IO_DIRECTORY[] = {
    {"exists", {A_L, 0, 0}}, {"getfiles", {A_L, 0, 0}}, {"getdirectories", {A_L, 0, 0}}, {"getfilesystementries", {A_L, 0, 0}}, {"enumeratefiles", {A_L, 0, 0}},
    {"enumeratedirectories", {A_L, 0, 0}}, {"enumeratefilesystementries", {A_L, 0, 0}}, {"getlastwritetime", {A_L, 0, 0}}, {"getcreationtime", {A_L, 0, 0}},
    {"createdirectory", {A_E, 0, 0}}, {"delete", {A_B, 0, 0}}, {"move", {A_L | A_B, A_E, 0}}, {"getcurrentdirectory", {0, 0, 0}}, {"setcurrentdirectory", {0, 0, 0}},
    {"getparent", {0, 0, 0}}, {"getdirectoryroot", {0, 0, 0}}};

inline Efecto efecto_miembro(const Miembro& m, const Ctx& x) {
    const Efecto LF = atomo(LEE, FUERA);
    if (m.miembro == "?") return x.motivo("miembro con nombre calculado"), CIMA;
    if (m.estatico) {
        if (m.receptor != "tipo") return x.motivo("llamada estática sobre un tipo calculado"), CIMA;
        const std::string t = tipo_normal(m.tipo);
        auto de_tabla = [&](const MetodoArch* tab, size_t n) -> Efecto {
            for (size_t i = 0; i < n; ++i)
                if (m.miembro == tab[i].nombre) {
                    Efecto e = NADA;
                    for (size_t k = 0; k < 3; ++k)
                        if (tab[i].a[k]) e |= aplicar_net(tab[i].a[k], k < m.args.size() ? &m.args[k] : nullptr, x);
                    return e;
                }
            return x.motivo("[" + m.tipo + "]::" + m.miembro + " no está en la tabla"), CIMA;
        };
        if (t == "io.file") return de_tabla(IO_FILE, sizeof IO_FILE / sizeof *IO_FILE);
        if (t == "io.directory") return m.miembro == "getlogicaldrives" ? LF : de_tabla(IO_DIRECTORY, sizeof IO_DIRECTORY / sizeof *IO_DIRECTORY);
        if (t == "io.path") {
            static const std::set<std::string> P = {"combine", "getfilename", "getfilenamewithoutextension", "getextension", "getdirectoryname", "changeextension", "getfullpath",
                                                    "ispathrooted", "hasextension", "gettemppath", "getrandomfilename", "getpathroot", "getinvalidfilenamechars", "getinvalidpathchars"};
            if (P.count(m.miembro)) return NADA;
            if (m.miembro == "gettempfilename") return atomo(ESCRIBE, FUERA);
            return x.motivo("[IO.Path]::" + m.miembro), CIMA;
        }
        if (t == "environment") {
            if (m.miembro == "getenvironmentvariable" || m.miembro == "getenvironmentvariables" || m.miembro == "getfolderpath" || m.miembro == "expandenvironmentvariables" ||
                m.miembro == "getlogicaldrives" || m.miembro == "getcommandlineargs")
                return LF;
            if (m.miembro == "setenvironmentvariable") return m.nargs <= 2 ? NADA : E_SISTEMA;  // con destino User o Machine es persistente
            if (m.miembro == "exit") return NADA;
            return x.motivo("[Environment]::" + m.miembro), CIMA;
        }
        if (t == "console" || t == "gc") return NADA;
        if (t == "threading.thread") return m.miembro == "sleep" ? NADA : CIMA;
        if (t == "diagnostics.process") {
            if (m.miembro == "getprocesses" || m.miembro == "getprocessbyid" || m.miembro == "getprocessesbyname" || m.miembro == "getcurrentprocess") return LF;
            return x.motivo("[Diagnostics.Process]::" + m.miembro), CIMA;
        }
        if (t == "net.dns") return m.miembro == "gethostname" ? LF : E_RED;
        if (t == "io.driveinfo") return m.miembro == "getdrives" ? LF : CIMA;
        if (t == "security.principal.windowsidentity") return m.miembro == "getcurrent" ? LF : CIMA;
        if (t == "microsoft.win32.registry") return m.miembro == "getvalue" ? LF : m.miembro == "setvalue" ? E_SISTEMA : CIMA;
        if (tipo_puro(t)) return NADA;
        return x.motivo("tipo no reconocido: [" + m.tipo + "]"), CIMA;
    }
    if (m.receptor == "cad") return NADA;  // métodos de una cadena literal
    if (m.miembro == "foreach" || m.miembro == "where") {
        if (!m.args.empty() && m.args[0].clase == "blk") return NADA;  // el bloque se analiza aparte
        return x.motivo("." + m.miembro + "() con un nombre de miembro"), CIMA;
    }
    if (miembro_puro(m.miembro)) return NADA;
    if (empieza(m.miembro, "get")) return atomo(LEE, DESCONOCIDO);
    return x.motivo("método ." + m.miembro + "() sobre un objeto que no se conoce"), CIMA;
}

inline Efecto efecto_nativo(const Cmd& c, const Ctx& x) {
    std::string n = c.resuelto;
    if (n.find('\\') != std::string::npos || n.find('/') != std::string::npos || n.find(':') != std::string::npos)
        return x.motivo("ejecuta un archivo: " + c.nombre), CIMA;
    if (termina(n, ".exe")) n.resize(n.size() - 4);
    if (x.nativos_fuera) return x.motivo("se cambió una variable de entorno antes de llamar a " + c.nombre), CIMA;
    const Efecto LF = atomo(LEE, FUERA);
    bool literales = true;
    std::vector<std::string> args;
    for (const Elem& e : c.els) {
        if (e.par) { args.push_back("-" + e.nombre); continue; }
        if (e.arg.clase != "lit") literales = false;
        args.push_back(minus(e.arg.texto));
    }
    // lista corta y justificada: programas de System32 que sólo informan, sea cual sea su argumento
    if (n == "hostname" || n == "whoami") return E_EJECUTA | LF;
    if (n == "where" && termina(c.resuelto, ".exe")) return E_EJECUTA | atomo(LEE, DESCONOCIDO);  // busca en el PATH y donde se le diga
    if (n == "findstr" || n == "tree") return E_EJECUTA | atomo(LEE, DESCONOCIDO) | E_RED;      // leen lo que se les nombre (puede ser UNC)
    if (n == "ping" || n == "nslookup") return E_EJECUTA | E_RED;
    if (n == "tasklist" && literales) {
        Efecto e = E_EJECUTA | LF;
        for (const auto& a : args)
            if (empieza(a, "/s")) e |= E_RED;
        return e;
    }
    if (n == "systeminfo" && args.empty()) return E_EJECUTA | LF;
    if (n == "ipconfig" && literales && (args.empty() || (args.size() == 1 && args[0] == "/all"))) return E_EJECUTA | LF;
    return x.motivo("programa o comando no reconocido: " + c.nombre), CIMA;
}

inline Efecto efecto_cmd(const Cmd& c, Ctx& x) {
    Salida& sal = x.salida[{c.pid, c.pos}];
    const Salida previa = [&] {
        if (c.pos <= 0) return Salida{};
        auto it = x.salida.find({c.pid, c.pos - 1});
        return it == x.salida.end() ? Salida{} : it->second;
    }();
    if (c.nclase == "blk") return NADA;  // & { … } o . { … }: el bloque se analiza aparte
    if (c.nclase != "lit") return x.motivo("el nombre del comando se calcula al ejecutar: " + c.nombre), CIMA;
    const std::string& n = c.resuelto;
    for (const Func& f : x.R->funcs)  // función del propio texto, definida arriba y antes de la llamada: su cuerpo ya cuenta
        if (f.nombre == n && f.arriba && f.offset < c.offset) return NADA;
    if (n == "cd.." || n == "cd\\" || (n.size() == 2 && n[1] == ':' && n[0] >= 'a' && n[0] <= 'z')) return NADA;  // el cambio de carpeta ya se anotó
    const auto& T = tabla();
    const auto it = T.find(n);
    if (it == T.end()) return efecto_nativo(c, x);
    const Regla& r = it->second;
    if (r.fijo & E_RED) x.red_cierta = true;  // docs/87
    bool splat = false;
    for (const Elem& e : c.els)
        if (!e.par && e.arg.clase == "spl") splat = true;
    const Meta* m = nullptr;
    if (auto im = metas().find(n); im != metas().end()) m = &im->second;
    // cmdlets que ejecutan los bloques que reciben (también como propiedad calculada o por enlace diferido)
    static const std::set<std::string> EJECUTORES = {"measure-command", "where-object", "sort-object", "group-object", "select-object", "format-table", "format-list", "format-wide",
                                                     "format-custom", "compare-object", "measure-object", "convertto-html", "convertto-csv"};
    const bool ejecutor = EJECUTORES.count(n) > 0 || (r.modo == M_ARCH && c.pos > 0);
    for (const Elem& e : c.els) {
        if (e.par) continue;
        if (e.arg.clase == "lit" && minus(e.arg.texto) == "scriptblock") return x.motivo(c.nombre + " saca el bloque de código de otra función"), CIMA;
        if (ejecutor && e.arg.clase != "lit" && e.arg.clase != "blk") x.ejecutor_blando = true;
    }

    switch (r.modo) {
        case M_PURO: {
            if (r.marcas & F_FILTRO) sal = previa;
            Efecto e = r.fijo;
            if (e && (splat || tiene_param(c, "computername,cimsession,session,pssession", "cn"))) e |= E_RED;
            return e;
        }
        case M_SELECT: {
            if (!m || splat) return NADA;
            const Ligado L = ligar(c, *m);
            bool filtro = !L.respaldo && L.pos.empty();
            for (const auto& [p, v] : L.nombrados)
                if (!en_lista("first,last,skip,skiplast,unique,index,wait", p.nombre)) filtro = false;
            if (filtro) sal = previa;
            return NADA;
        }
        case M_RESOLVER: return tiene_param(c, "resolve") ? (atomo(LEE, DESCONOCIDO) | E_RED) : NADA;
        case M_VARIABLE: {  // Set-Variable / New-Variable: memoria del proceso, salvo PSDefaultParameterValues
            // sin saber qué argumento es el nombre: todo literal se mira, y lo que no es literal sólo vale tras -Value
            bool tras_valor = false;
            if (splat) return x.motivo(c.nombre + " con parámetros desplegados"), CIMA;
            for (const Elem& e : c.els) {
                if (e.par) { tras_valor = e.nombre.size() >= 2 && empieza("value", e.nombre); continue; }
                if (e.arg.clase == "lit") {
                    if (minus(e.arg.texto).find("psdefaultparametervalues") != std::string::npos) return x.motivo("cambia PSDefaultParameterValues"), CIMA;
                } else if (!tras_valor) return x.motivo(c.nombre + " con un nombre que no se conoce"), CIMA;
                tras_valor = false;
            }
            return NADA;
        }
        case M_AYUDA:
            if (splat || tiene_param(c, "online,showwindow")) return x.motivo("Get-Help puede abrir el navegador"), CIMA;
            return r.fijo;
        case M_FOREACH: {
            bool libre = false;
            for (const Elem& e : c.els) {
                if (e.par) { libre = e.nombre == "argumentlist" || e.nombre == "args" || e.nombre == "inputobject"; continue; }
                if (e.arg.clase == "blk") { libre = false; continue; }
                if (libre) { if (!e.cont) libre = false; continue; }
                if (e.arg.clase == "lit" && miembro_puro(minus(e.arg.texto))) continue;
                return x.motivo("ForEach-Object llama a un miembro por su nombre"), CIMA;
            }
            return NADA;
        }
        case M_INVOCAR:
        case M_TRABAJO: {
            bool libre = false;
            for (const Elem& e : c.els) {
                if (e.par) {
                    libre = e.nombre == "argumentlist" || e.nombre == "inputobject" || e.nombre == "name";
                    if (!libre && e.nombre != "scriptblock" && e.nombre != "nonewscope" && e.nombre != "initializationscript") return x.motivo(c.nombre + " -" + e.nombre), CIMA;
                    continue;
                }
                if (e.arg.clase == "blk") { libre = false; continue; }
                if (libre) continue;
                return x.motivo(c.nombre + " con algo que no es un bloque literal"), CIMA;
            }
            return r.fijo;
        }
        case M_NUEVO_OBJETO: {
            if (!m || splat) return CIMA;
            const Ligado L = ligar(c, *m);
            if (L.respaldo || L.tiene("comobject")) return x.motivo("New-Object con COM o con parámetros que no se conocen"), CIMA;
            const Arg* tipo = nullptr;
            for (const auto& [p, v] : L.nombrados)
                if (p.nombre == "typename" && !v.empty()) tipo = &v[0];
            if (!tipo && !L.pos.empty() && !L.pos[0].empty()) tipo = &L.pos[0][0];
            if (tipo && tipo->clase == "lit" && tipo_puro(tipo_normal(tipo->texto))) return NADA;
            return x.motivo("New-Object de un tipo que no se conoce"), CIMA;
        }
        case M_CD: return splat ? CIMA : NADA;  // se anotó en la pasada previa
        case M_EQUIPO: {
            if (!m || splat) return CIMA;
            Efecto e = r.fijo;
            for (const Elem& el : c.els) {
                if (!el.par) continue;
                const Par p = resolver(*m, el.nombre);
                if (!p.clase) return x.motivo(c.nombre + ": parámetro -" + el.nombre + " sin resolver"), CIMA;
                if (p.nombre == "computername" || p.nombre == "cimsession" || p.nombre == "session" || p.nombre == "connectionuri") e |= E_RED;
                if (p.nombre.find("path") != std::string::npos) e |= atomo(LEE, DESCONOCIDO) | E_RED;
            }
            return e;
        }
        case M_ARCH: break;
    }
    // ---- cmdlets con rutas
    if (!m) return x.motivo(c.nombre + ": sin metadatos"), CIMA;
    const Ligado L = ligar(c, *m);
    if (L.cima) return x.motivo(c.nombre + " con parámetros desplegados de una variable (@)"), CIMA;
    Efecto e = r.fijo;
    bool hay_o = false, hay_d = false, o_ok = !L.respaldo;
    unsigned o_amb = 0;
    auto candidato = [&](unsigned pap, const Arg& a) {
        const Dest d = destino_de(a, x);
        if (a.clase == "lit" && d.clase == R_ARCHIVO && !d.red && !d.incierto && d.amb == FUERA) {  // docs/87
            if (pap & 1) x.literal(r.origen, a.texto);
            if (pap & 2) x.literal(r.destino, a.texto);
        }
        if (pap & 1) {
            hay_o = true;
            e = unir(e, aplicar(r.origen, d));
            if (d.incierto && (r.origen & A_L)) x.fuente_incierta = true;
            if (d.incierto || d.clase != R_ARCHIVO || d.red) o_ok = false;
            else o_amb |= d.amb;
        }
        if (pap & 2) hay_d = true, e = unir(e, aplicar(r.destino, d));
    };
    if (L.respaldo) {
        x.motivo(c.nombre + ": parámetro sin resolver; todo argumento cuenta como ruta");
        for (const auto& [p, v] : L.nombrados)
            for (const Arg& a : v) candidato(3, a);
        for (const auto& v : L.pos)
            for (const Arg& a : v) candidato(3, a);
    } else {
        for (const auto& [p, v] : L.nombrados) {
            if (p.nombre == "fromsession" || p.nombre == "tosession" || p.nombre == "usetransaction") return x.motivo(c.nombre + " -" + p.nombre), CIMA;
            if ((n == "new-item" || n == "mkdir") && p.nombre == "itemtype") {  // un enlace hacia fuera burla el ámbito por rutas
                for (const Arg& a : v) {
                    const std::string t = minus(a.texto);
                    if (a.clase != "lit" || t.find("link") != std::string::npos || t.find("junction") != std::string::npos) return x.motivo("New-Item crea un enlace"), CIMA;
                }
            }
            if (p.clase != 'v' && v.empty()) continue;
            const unsigned pap = p.clase == 'v' ? papel(r, p.nombre) : 0;
            for (const Arg& a : v) candidato(pap, a);
        }
        const std::vector<unsigned> pp = papeles_pos(r, *m, L, c.pos == 0);
        for (size_t i = 0; i < L.pos.size(); ++i)
            for (const Arg& a : L.pos[i]) candidato(pp[i], a);
    }
    const Dest tuberia = [&] {
        Dest d;
        if (previa.valida) d.amb = previa.amb;
        else d.incierto = true;
        return d;
    }();
    Dest cwd;
    cwd.amb = x.amb_cwd();
    // con un parámetro sin resolver no se sabe si la ruta viene por la tubería: se cuenta también
    if (r.origen && (!hay_o || L.respaldo)) {
        if (c.pos > 0 && !(r.marcas & F_O_SIN_TUBERIA)) {
            e = unir(e, aplicar(r.origen, tuberia));
            if (tuberia.incierto && (r.origen & A_L)) x.fuente_incierta = true;
            if (previa.valida) o_amb |= previa.amb;
            else o_ok = false;
        } else if (c.pos == 0 && (r.marcas & F_CWD)) e = unir(e, aplicar(r.origen, cwd)), o_amb |= cwd.amb;
        else o_ok = false;
    }
    if (r.destino && (!hay_d || L.respaldo)) {
        if (c.pos > 0 && !(r.marcas & F_D_SIN_TUBERIA)) e = unir(e, aplicar(r.destino, tuberia));
        if (r.marcas & F_D_CWD) e = unir(e, aplicar(r.destino, cwd));
        if (r.marcas & F_D_FUERA) e = unir(e, atomo(ESCRIBE, FUERA));
    }
    if ((r.marcas & F_FUENTE) && o_ok && o_amb) sal.valida = true, sal.amb = o_amb;
    return e;
}
}  // namespace detalle

// El efecto del texto cuyo resumen de AST es `resumen`; `raiz` es la ruta absoluta del espacio de trabajo (la carpeta
// inicial del comando).  `motivos` recibe frases cortas para la tarjeta.
// docs/87: `literales` recibe las rutas literales de archivo de fuera con sus acciones; `red_cierta`, si aparece un cmdlet
// de red por naturaleza. Sólo valen si el resultado no es ⊤ (con ⊤ no se sabe qué más hace).
inline Efecto analizar(const std::string& resumen, const std::string& raiz, std::vector<std::string>* motivos = nullptr,
                       std::vector<std::pair<unsigned, std::string>>* literales = nullptr, bool* red_cierta = nullptr) {
    using namespace detalle;
    Resumen R;
    Ctx x;
    x.raiz = raiz, x.R = &R, x.motivos = motivos, x.literales = literales;
    struct Fin {  // red_cierta al salir, por cualquier return
        Ctx& x;
        bool* p;
        ~Fin() { if (p) *p = x.red_cierta; }
    } fin{x, red_cierta};
    if (!leer_resumen(resumen, R)) return x.motivo("el resumen del análisis no se entiende"), CIMA;
    if (!R.errores.empty()) return x.motivo("el comando no se pudo analizar: " + R.errores[0]), CIMA;
    if (!R.raros.empty()) return x.motivo("construcción que no se analiza: " + R.raros[0]), CIMA;
    for (const Cmd& c : R.cmds) x.por_cid[c.cid] = &c;

    // ---- pasada previa: lo que cambia cómo se leen las rutas y los nombres
    bool cima = false;
    auto sube_cwd = [&](int k) { x.cwd = std::max(x.cwd, k); };
    for (const Cmd& c : R.cmds) {
        const std::string& n = c.resuelto;
        if (c.nclase != "lit") continue;
        if (n == "cd.." || n == "cd\\" || (n.size() == 2 && n[1] == ':') || n == "start-job") sube_cwd(CWD_INCIERTO);  // los trabajos arrancan en otra carpeta
        if (n == "set-location" || n == "push-location") {
            const auto& M = metas();
            const auto im = M.find(n);
            if (im == M.end()) { cima = true; continue; }
            const Ligado L = ligar(c, im->second);
            if (L.cima || L.respaldo) { cima = true, x.motivo("cambio de carpeta que no se puede seguir"); continue; }
            const Regla& r = tabla().at(n);
            std::vector<const Arg*> dest;
            for (const auto& [p, v] : L.nombrados)
                if (p.clase == 'v' && papel(r, p.nombre))
                    for (const Arg& a : v) dest.push_back(&a);
            const std::vector<unsigned> pp = papeles_pos(r, im->second, L, c.pos == 0);
            for (size_t i = 0; i < L.pos.size(); ++i)
                if (pp[i])
                    for (const Arg& a : L.pos[i]) dest.push_back(&a);
            if (dest.empty()) sube_cwd(CWD_INCIERTO);
            for (const Arg* a : dest) {
                if (a->clase != "lit") { cima = true, x.motivo("cambio de carpeta a un sitio que no se conoce"); continue; }
                const Ruta ru = clasificar_ruta(a->texto, raiz, CWD_FIJO);
                if (ru.clase != R_ARCHIVO) cima = true, x.motivo("cambio de carpeta a un proveedor que no es de archivos");
                else sube_cwd(ru.ambito == DENTRO && !ru.red ? CWD_MOVIDO : CWD_INCIERTO);
            }
        }
        if (n != "get-childitem" && n != "get-item" && n != "get-content" && n != "test-path")
            for (const Elem& e : c.els)
                if (!e.par && e.arg.clase == "lit" && empieza(minus(e.arg.texto), "env:")) x.nativos_fuera = true;
    }
    for (const Var& v : R.vars)
        if (v.unidad == "env" && v.asignado) x.nativos_fuera = true;
    for (const Miembro& m : R.miembros) {
        if (!m.estatico) continue;
        const std::string t = tipo_normal(m.tipo);
        if (t == "io.directory" && m.miembro == "setcurrentdirectory") sube_cwd(CWD_INCIERTO);
        if (t == "environment" && m.miembro == "setenvironmentvariable") x.nativos_fuera = true;
    }
    for (const Prop& p : R.props)
        if (p.asignado && tipo_normal(p.tipo) == "environment" && p.miembro == "currentdirectory") sube_cwd(CWD_INCIERTO);
    if (cima) return CIMA;

    // ---- la unión de todos los nodos
    Efecto e = NADA;
    const Efecto LF = atomo(LEE, FUERA);
    for (const Cmd& c : R.cmds) {
        const Efecto ec = efecto_cmd(c, x);
        if (ec != NADA && ec != CIMA) x.motivo(c.nombre + ": " + texto(ec));
        e = unir(e, ec);
    }
    // una ruta desconocida puede ser Function:\algo: leerla entrega un bloque de código ajeno, y un cmdlet que ejecuta
    // bloques podría correrlo sin que su texto esté a la vista
    if (x.fuente_incierta && x.ejecutor_blando) x.motivo("se lee una ruta que no se conoce y hay un cmdlet que ejecuta bloques con argumentos calculados"), e = CIMA;
    for (const Redir& r : R.reds) {
        Efecto er;
        if (r.arg.clase == "var" && minus(r.arg.texto) == "null") er = NADA;
        else if (r.arg.clase == "lit") {
            const Ruta ru = clasificar_ruta(r.arg.texto, raiz, x.cwd);
            er = ru.clase == R_ARCHIVO ? (atomo(ESCRIBE, ru.ambito) | (ru.red ? E_RED : NADA)) : CIMA;
            if (ru.clase == R_ARCHIVO && !ru.red && ru.ambito == FUERA) x.literal(A_E, r.arg.texto);  // docs/87
        } else er = atomo(ESCRIBE, DESCONOCIDO) | E_RED;
        if (er != NADA) x.motivo("redirección a archivo: " + texto(er));
        e = unir(e, er);
    }
    for (const Miembro& m : R.miembros) e = unir(e, efecto_miembro(m, x));
    for (const Prop& p : R.props) {
        const std::string t = tipo_normal(p.tipo);
        Efecto ep;
        if (p.tipo == "-" || p.tipo == "?") ep = (x.motivo("se asigna una propiedad de un objeto que no se conoce"), CIMA);
        else if (tipo_puro(t) || t == "console" || t == "io.path") ep = NADA;
        else if (t == "environment") ep = !p.asignado ? ((p.miembro == "newline" || p.miembro == "tickcount") ? NADA : LF) : (p.miembro == "currentdirectory" ? NADA : CIMA);
        else ep = p.asignado ? (x.motivo("se asigna una propiedad estática de [" + p.tipo + "]"), CIMA) : LF;
        e = unir(e, ep);
    }
    for (const std::string& tt : R.tipos) {
        const std::string t = tipo_normal(tt);
        if (tipo_puro(t)) continue;
        if (t == "io.fileinfo" || t == "io.directoryinfo") e = unir(e, atomo(LEE, DESCONOCIDO) | E_RED);
        else x.motivo("conversión a un tipo que no se conoce: [" + tt + "]"), e = CIMA;
    }
    for (const Var& v : R.vars) {
        Efecto ev = NADA;
        if (v.unidad == "env") ev = v.asignado ? NADA : LF;
        else if (v.unidad == "variable") ev = v.asignado ? CIMA : NADA;
        else if (v.unidad == "function" || v.unidad == "alias") ev = (x.motivo(v.asignado ? "redefine una función o un alias" : "saca el bloque de código de otra función"), CIMA);
        else if (v.unidad.size() == 1) {  // ${C:\ruta}: el contenido de un archivo
            const Ruta ru = clasificar_ruta(v.unidad + ":" + v.nombre, raiz, x.cwd);
            ev = atomo(v.asignado ? ESCRIBE : LEE, ru.ambito);
        } else ev = CIMA;
        e = unir(e, ev);
    }
    return cerrar(e);
}

struct Dictamen {
    Efecto efecto = CIMA;
    int nivel = 1;
    std::string etiqueta, frase;
    std::vector<std::string> motivos;
    std::vector<std::pair<unsigned, std::string>> literales;  // docs/87 (A_L/A_E/A_B, texto tal cual)
    bool red_cierta = false;
};
// Para la tarjeta de aprobación.  Con el interruptor apagado el nivel nunca baja de 1 (se pregunta siempre, como hoy);
// la etiqueta y la frase se pueden mostrar igual.
inline Dictamen dictaminar(const std::string& resumen_ast, const std::string& raiz, const Politica& p) {
    Dictamen d;
    d.efecto = analizar(resumen_ast, raiz, &d.motivos, &d.literales, &d.red_cierta);
    d.etiqueta = texto(d.efecto), d.frase = frase(d.efecto);
    d.nivel = activa ? p.nivel(d.efecto) : std::max(1, p.nivel(d.efecto));
    return d;
}

}  // namespace efectos

// ----------------------------------------------------------------------------------------------- el ayudante
// Lanza herramientas/efectos/analizar_ast.ps1 con PowerShell del sistema.  El comando viaja por la entrada estándar
// (nunca por la línea de órdenes) y el ayudante sólo lo ANALIZA.  Definir EFECTOS_CON_AYUDANTE antes de incluir.
#if defined(_WIN32) && defined(EFECTOS_CON_AYUDANTE)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
namespace efectos::ayudante {

inline std::string base64(const std::string& s) {
    static const char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string r;
    size_t i = 0;
    for (; i + 2 < s.size(); i += 3) {
        const unsigned v = (static_cast<unsigned char>(s[i]) << 16) | (static_cast<unsigned char>(s[i + 1]) << 8) | static_cast<unsigned char>(s[i + 2]);
        r += T[v >> 18], r += T[(v >> 12) & 63], r += T[(v >> 6) & 63], r += T[v & 63];
    }
    if (i + 1 == s.size()) {
        const unsigned v = static_cast<unsigned char>(s[i]) << 16;
        r += T[v >> 18], r += T[(v >> 12) & 63], r += "==";
    } else if (i + 2 == s.size()) {
        const unsigned v = (static_cast<unsigned char>(s[i]) << 16) | (static_cast<unsigned char>(s[i + 1]) << 8);
        r += T[v >> 18], r += T[(v >> 12) & 63], r += T[(v >> 6) & 63], r += '=';
    }
    return r;
}

class Proceso {
    HANDLE proc_ = nullptr, in_ = nullptr, out_ = nullptr;
    std::string buf_;

  public:
    Proceso() = default;
    Proceso(const Proceso&) = delete;
    Proceso& operator=(const Proceso&) = delete;
    ~Proceso() { cerrar(); }
    bool abierto() const { return proc_ != nullptr; }
    // lote: un comando en base64 por línea, y el proceso sigue vivo entre comandos
    bool abrir(const std::wstring& ps1, bool lote) {
        cerrar();
        SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
        HANDLE in_r = nullptr, in_w = nullptr, out_r = nullptr, out_w = nullptr;
        if (!CreatePipe(&in_r, &in_w, &sa, 1 << 16)) return false;
        if (!CreatePipe(&out_r, &out_w, &sa, 1 << 16)) { CloseHandle(in_r), CloseHandle(in_w); return false; }
        SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
        HANDLE nulo = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
        wchar_t sys[MAX_PATH];
        const UINT k = GetSystemDirectoryW(sys, MAX_PATH);
        std::wstring linea = L"\"" + std::wstring(sys, k) + L"\\WindowsPowerShell\\v1.0\\powershell.exe\" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" + ps1 + L"\"";
        if (lote) linea += L" -Lote";
        // docs/130: el hijo hereda SÓLO estas tuberías (lista de identificadores): así se puede volver a abrir con la interfaz atendiendo
        HANDLE suyos[3] = {in_r, out_w, nulo};
        const DWORD cuantos = nulo != INVALID_HANDLE_VALUE ? 3 : 2;
        SIZE_T tam = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &tam);
        std::vector<char> lista_mem(tam ? tam : 1);
        const auto lista = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(lista_mem.data());
        const bool con_lista = tam && InitializeProcThreadAttributeList(lista, 1, 0, &tam);
        STARTUPINFOEXW sx{};
        STARTUPINFOW& si = sx.StartupInfo;
        si.cb = sizeof sx;
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = in_r, si.hStdOutput = out_w, si.hStdError = nulo != INVALID_HANDLE_VALUE ? nulo : out_w;
        sx.lpAttributeList = lista;
        PROCESS_INFORMATION pi{};
        std::vector<wchar_t> l(linea.begin(), linea.end());
        l.push_back(0);
        const BOOL ok = con_lista && UpdateProcThreadAttribute(lista, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, suyos, cuantos * sizeof(HANDLE), nullptr, nullptr) &&
                        CreateProcessW(nullptr, l.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr, &si, &pi);
        if (con_lista) DeleteProcThreadAttributeList(lista);
        CloseHandle(in_r), CloseHandle(out_w);
        if (nulo != INVALID_HANDLE_VALUE) CloseHandle(nulo);
        if (!ok) { CloseHandle(in_w), CloseHandle(out_r); return false; }
        CloseHandle(pi.hThread);
        proc_ = pi.hProcess, in_ = in_w, out_ = out_r;
        return true;
    }
    bool escribir(const std::string& t) {
        size_t i = 0;
        while (in_ && i < t.size()) {
            DWORD n = 0;
            if (!WriteFile(in_, t.data() + i, static_cast<DWORD>(t.size() - i), &n, nullptr) || !n) return false;
            i += n;
        }
        return in_ != nullptr;
    }
    void cerrar_entrada() {
        if (in_) CloseHandle(in_), in_ = nullptr;
    }
    // lee hasta la línea «.» (el resumen, sin esa línea); false si se acaba el tiempo o el proceso muere antes
    bool leer_resumen(std::string& r, unsigned ms) {
        const ULONGLONG t0 = GetTickCount64();
        for (;;) {
            size_t p = 0;
            if (buf_.rfind(".\n", 0) == 0 || buf_.rfind(".\r\n", 0) == 0) p = 0;
            else {
                p = buf_.find("\n.\n");
                if (p == std::string::npos) p = buf_.find("\n.\r\n");
                if (p != std::string::npos) ++p;
            }
            if (p != std::string::npos) {
                r = buf_.substr(0, p);
                buf_.erase(0, buf_.find('\n', p) + 1);
                return true;
            }
            DWORD hay = 0;
            if (!out_ || !PeekNamedPipe(out_, nullptr, 0, nullptr, &hay, nullptr)) return false;
            if (hay) {
                char b[8192];
                DWORD n = 0;
                if (!ReadFile(out_, b, sizeof b, &n, nullptr) || !n) return false;
                buf_.append(b, n);
                continue;
            }
            if (WaitForSingleObject(proc_, 0) == WAIT_OBJECT_0) return false;
            if (GetTickCount64() - t0 > ms) return false;
            Sleep(1);
        }
    }
    bool resumir(const std::string& comando, std::string& r, unsigned ms = 20000) {  // en lote
        if (comando.empty()) { r.clear(); return abierto(); }  // el ayudante se salta las líneas vacías
        return escribir(base64(comando) + "\n") && leer_resumen(r, ms);
    }
    void cerrar() {
        cerrar_entrada();
        if (proc_) {
            if (WaitForSingleObject(proc_, 2000) != WAIT_OBJECT_0) TerminateProcess(proc_, 1);  // sólo el proceso que abrió esta clase
            CloseHandle(proc_), proc_ = nullptr;
        }
        if (out_) CloseHandle(out_), out_ = nullptr;
        buf_.clear();
    }
};
// un proceso para un solo comando
inline bool resumir(const std::wstring& ps1, const std::string& comando, std::string& r, unsigned ms = 30000) {
    Proceso p;
    if (!p.abrir(ps1, false) || !p.escribir(comando)) return false;
    p.cerrar_entrada();
    return p.leer_resumen(r, ms);
}

}  // namespace efectos::ayudante
#endif
