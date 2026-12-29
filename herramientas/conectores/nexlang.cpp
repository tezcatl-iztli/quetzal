// Nex Gen (Claude) — herramientas/conectores/nexlang.cpp  (docs/104)
// NEXLANG propio, como conector de Quetzal: la sintaxis del NEXLANG v3 de Gemini (let, fn, if/else, while, return, vectores,
// emit, assert_exact) con enteros de cualquier tamaño y teoría de números exacta. v2 (docs/104 §8): además for, break, continue,
// métodos (v.push(x)), «;» opcional al final de línea, let mut/var, anotaciones de tipo y nombres de otros lenguajes. Dos herramientas:
//   ejecutar(programa)            → lo corre en el intérprete y devuelve lo que escribió (o el error con línea y columna);
//   traducir(programa, completo)  → el mismo programa en C++20 (con completo=true, con el motor dentro: un solo archivo).
// El intérprete y lo traducido usan el mismo motor (nexlang_rt.hpp): misma salida y mismo trabajo, letra por letra.
// Desde la consola:  nexlang.exe --ejecutar prog.nex
//                    nexlang.exe --traducir prog.nex [--completo] [--salida prog.cpp]
// Compilar (genera antes nexlang_rt_texto.inc): herramientas\conectores\construir_nexlang.ps1
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "mcp_servidor.hpp"
#include "nexlang_rt.hpp"

#include "nexlang_analisis.hpp"  // el léxico y el analizador (docs/104 §8.5: también los usa el motor)

namespace nx {

// ----------------------------------------------------------------------------- intérprete
struct Maquina {
    const Programa& P;
    using V = nxr::Valor;
    V eval(const Expr& e, std::vector<V>& s) {
        switch (e.k) {
            case E_NUM: return V(P.k[static_cast<size_t>(e.id)]);
            case E_VAR: return s[static_cast<size_t>(e.slot)];
            case E_VEC: {
                std::vector<V> xs;
                xs.reserve(e.h.size());
                for (const auto& h : e.h) xs.push_back(eval(*h, s));
                return nxr::vector_lit(std::move(xs), e.p);
            }
            case E_IDX: {
                V b = eval(*e.h[0], s);
                V i = eval(*e.h[1], s);
                return nxr::indice(std::move(b), std::move(i), e.p);
            }
            case E_NEG: return nxr::neg(eval(*e.h[0], s), e.p);
            case E_NO: return nxr::no(eval(*e.h[0], s), e.p);
            case E_BIN: {
                V a = eval(*e.h[0], s);
                V b = eval(*e.h[1], s);
                return nxr::binop(e.op, std::move(a), std::move(b), e.p);
            }
            case E_Y:
            case E_O: {
                V a = eval(*e.h[0], s);
                const bool va = nxr::verdad(std::move(a), e.p);
                if (e.k == E_Y ? !va : va) return V(int64_t(e.k == E_Y ? 0 : 1));
                V b = eval(*e.h[1], s);
                return V(int64_t(nxr::verdad(std::move(b), e.p)));
            }
            case E_LLAMA: {
                std::vector<V> xs;
                xs.reserve(e.h.size());
                for (const auto& h : e.h) xs.push_back(eval(*h, s));
                return llamar(*P.fns[static_cast<size_t>(e.id)], std::move(xs), e.p);
            }
            case E_NATIVA: {
                std::vector<V> xs;
                xs.reserve(e.h.size());
                for (const auto& h : e.h) xs.push_back(eval(*h, s));
                return nxr::nativa(e.id, std::move(xs), e.p);
            }
        }
        return V();
    }
    V llamar(const Funcion& f, std::vector<V>&& xs, Pos p) {
        nxr::Marco m(p);
        std::vector<V> s(static_cast<size_t>(f.nslots));
        for (size_t k = 0; k < xs.size(); ++k) s[k] = std::move(xs[k]);
        V r;
        if (lista(f.cuerpo, s, r) == F_DEV) return r;
        return V(int64_t(0));
    }
    // cómo terminó una instrucción: sigue con la siguiente, return, break o continue
    enum Flujo { F_NADA = 0, F_DEV, F_ROMPE, F_SIGUE };
    Flujo lista(const std::vector<std::unique_ptr<Stmt>>& v, std::vector<V>& s, V& r) {
        for (const auto& x : v)
            if (const Flujo f = exec(*x, s, r); f != F_NADA) return f;
        return F_NADA;
    }
    Flujo exec(const Stmt& st, std::vector<V>& s, V& r) {
        switch (st.k) {
            case S_BLOQUE: return lista(st.a, s, r);
            case S_ROMPE:
                nxr::paso(st.p);
                return F_ROMPE;
            case S_SIGUE:
                nxr::paso(st.p);
                return F_SIGUE;
            case S_PARA: {  // lo de antes; y en cada vuelta: el paso (desde la 2.ª), la condición y el cuerpo
                lista(st.a, s, r);
                for (bool primera = true;; primera = false) {
                    if (!primera) lista(st.b, s, r);
                    nxr::paso(st.p);
                    if (st.e) {
                        V c = eval(*st.e, s);
                        if (!nxr::verdad(std::move(c), st.e->p)) return F_NADA;
                    }
                    const Flujo f = lista(st.c, s, r);
                    if (f == F_DEV) return f;
                    if (f == F_ROMPE) return F_NADA;
                }
            }
            case S_LET:
            case S_ASIG:
                nxr::paso(st.p);
                s[static_cast<size_t>(st.slot)] = eval(*st.e, s);
                return F_NADA;
            case S_ASIG_IDX: {
                nxr::paso(st.p);
                V val = eval(*st.e, s);
                std::vector<V> ix;
                for (const auto& x : st.idx) ix.push_back(eval(*x, s));
                nxr::asignar(s[static_cast<size_t>(st.slot)], ix.data(), ix.size(), std::move(val), st.p);
                return F_NADA;
            }
            case S_PUSH: {
                nxr::paso(st.p);
                V x = eval(*st.e->h[1], s);
                nxr::push_en(s[static_cast<size_t>(st.slot)], std::move(x), st.e->p);
                return F_NADA;
            }
            case S_SI: {
                nxr::paso(st.p);
                V c = eval(*st.e, s);
                return nxr::verdad(std::move(c), st.e->p) ? lista(st.a, s, r) : lista(st.b, s, r);
            }
            case S_MIENTRAS:
                for (;;) {
                    nxr::paso(st.p);
                    V c = eval(*st.e, s);
                    if (!nxr::verdad(std::move(c), st.e->p)) return F_NADA;
                    const Flujo f = lista(st.a, s, r);
                    if (f == F_DEV) return f;
                    if (f == F_ROMPE) return F_NADA;
                }
            case S_DEV:
                nxr::paso(st.p);
                r = st.e ? eval(*st.e, s) : V(int64_t(0));
                return F_DEV;
            case S_EMIT: {
                nxr::paso(st.p);
                V x = eval(*st.e, s);
                nxr::emitir(st.etiqueta.c_str(), std::move(x), st.p);
                return F_NADA;
            }
            case S_PRINT: {
                nxr::paso(st.p);
                std::vector<V> xs;
                for (const auto& [c, x] : st.partes)
                    if (x) xs.push_back(eval(*x, s));
                nxr::Linea L(st.p);
                size_t j = 0;
                for (const auto& [c, x] : st.partes)
                    if (x) L.valor(std::move(xs[j++]));
                    else L.cadena(c.c_str());
                L.fin();
                return F_NADA;
            }
            case S_AFIRMA: {
                nxr::paso(st.p);
                V a = eval(*st.e, s);
                V b = eval(*st.e2, s);
                nxr::afirmar(std::move(a), std::move(b), st.p);
                return F_NADA;
            }
            case S_EXPR: {
                nxr::paso(st.p);
                V x = eval(*st.e, s);
                return F_NADA;
            }
        }
        return F_NADA;
    }
};

std::string ejecutar(const std::string& fuente0, bool& bien) {
    const std::string fuente = sin_cr(fuente0);
    Programa P;
    std::string err;
    if (!compilar(fuente, P, err)) {
        bien = false;
        return err;
    }
    Maquina M{P};
    return nxr::correr(fuente, [&] {
        std::vector<nxr::Valor> s(static_cast<size_t>(P.principal.nslots));
        nxr::Valor r;
        M.lista(P.principal.cuerpo, s, r);
    }, bien);
}

// ----------------------------------------------------------------------------- traductor a C++20
std::string cadena_cpp(const std::string& s) {
    std::string r = "\"";
    for (unsigned char c : s) {
        if (c >= 0x20 && c < 0x7F && c != '"' && c != '\\' && c != '?') r += static_cast<char>(c);
        else {
            char b[8];
            std::snprintf(b, sizeof b, "\\%03o", c);
            r += b;
        }
    }
    return r + "\"";
}
struct Traductor {
    const Programa& P;
    std::string o;
    int n = 0, sangria = 1;
    void L(const std::string& s) {
        o.append(static_cast<size_t>(sangria) * 4, ' ');
        o += s;
        o += '\n';
    }
    std::string nuevo() { return "t" + std::to_string(n++); }
    static std::string pos(Pos p) { return "nxr::Pos{" + std::to_string(p.linea) + ", " + std::to_string(p.col) + "}"; }
    static std::string mueve(const std::string& t) { return "std::move(" + t + ")"; }
    static std::string var(int s) { return "v" + std::to_string(s); }

    // escribe lo que calcula e y devuelve con qué nombre usarlo (una sola vez)
    std::string expr(const Expr& e) {
        switch (e.k) {
            case E_NUM: return "nxr::Valor(k" + std::to_string(e.id) + ")";
            case E_VAR: {
                const std::string t = nuevo();
                L("nxr::Valor " + t + " = " + var(e.slot) + ";");
                return mueve(t);
            }
            case E_VEC: {
                std::vector<std::string> xs;
                for (const auto& h : e.h) xs.push_back(expr(*h));
                const std::string t = nuevo();
                L("std::vector<nxr::Valor> " + t + "a;");
                L(t + "a.reserve(" + std::to_string(xs.size()) + ");");
                for (const auto& x : xs) L(t + "a.push_back(" + x + ");");
                L("nxr::Valor " + t + " = nxr::vector_lit(std::move(" + t + "a), " + pos(e.p) + ");");
                return mueve(t);
            }
            case E_IDX: {
                const std::string b = expr(*e.h[0]), i = expr(*e.h[1]), t = nuevo();
                L("nxr::Valor " + t + " = nxr::indice(" + b + ", " + i + ", " + pos(e.p) + ");");
                return mueve(t);
            }
            case E_NEG:
            case E_NO: {
                const std::string a = expr(*e.h[0]), t = nuevo();
                L("nxr::Valor " + t + " = nxr::" + (e.k == E_NEG ? "neg(" : "no(") + a + ", " + pos(e.p) + ");");
                return mueve(t);
            }
            case E_BIN: {
                static const char* const OPS[] = {"SUMA", "RESTA", "MUL", "DIV", "MOD", "POT", "IGUAL", "DISTINTO", "MENOR", "MENOR_IGUAL", "MAYOR", "MAYOR_IGUAL"};
                const std::string a = expr(*e.h[0]), b = expr(*e.h[1]), t = nuevo();
                L("nxr::Valor " + t + " = nxr::binop(nxr::" + OPS[e.op] + ", " + a + ", " + b + ", " + pos(e.p) + ");");
                return mueve(t);
            }
            case E_Y:
            case E_O: {
                const bool y = e.k == E_Y;
                const std::string t = nuevo();
                L("nxr::Valor " + t + ";");
                L("{");
                ++sangria;
                const std::string a = expr(*e.h[0]);
                L(std::string("if (") + (y ? "!" : "") + "nxr::verdad(" + a + ", " + pos(e.p) + ")) " + t + " = nxr::Valor(int64_t(" + (y ? "0" : "1") + "));");
                L("else {");
                ++sangria;
                const std::string b = expr(*e.h[1]);
                L(t + " = nxr::Valor(int64_t(nxr::verdad(" + b + ", " + pos(e.p) + ")));");
                --sangria;
                L("}");
                --sangria;
                L("}");
                return mueve(t);
            }
            case E_LLAMA: {
                std::vector<std::string> xs;
                for (const auto& h : e.h) xs.push_back(expr(*h));
                const std::string t = nuevo();
                std::string c = "nxr::Valor " + t + " = fn_" + std::to_string(e.id) + "(" + pos(e.p);
                for (const auto& x : xs) c += ", " + x;
                L(c + ");");
                return mueve(t);
            }
            case E_NATIVA: {
                std::vector<std::string> xs;
                for (const auto& h : e.h) xs.push_back(expr(*h));
                const std::string t = nuevo();
                L("std::vector<nxr::Valor> " + t + "a;");
                for (const auto& x : xs) L(t + "a.push_back(" + x + ");");
                L("nxr::Valor " + t + " = nxr::nativa(" + std::to_string(e.id) + " /* " + nxr::NATIVAS[e.id].nombre + " */, std::move(" + t + "a), " + pos(e.p) + ");");
                return mueve(t);
            }
        }
        return "nxr::Valor()";
    }
    void lista(const std::vector<std::unique_ptr<Stmt>>& v) {
        for (const auto& x : v) stmt(*x);
    }
    void abre() {
        L("{");
        ++sangria;
    }
    void cierra() {
        --sangria;
        L("}");
    }
    void stmt(const Stmt& st) {
        const std::string p = pos(st.p);
        switch (st.k) {
            case S_BLOQUE:
                abre();
                lista(st.a);
                cierra();
                return;
            case S_LET:
            case S_ASIG: {
                abre();
                L("nxr::paso(" + p + ");");
                const std::string x = expr(*st.e);
                L(var(st.slot) + " = " + x + ";");
                cierra();
                return;
            }
            case S_ASIG_IDX: {
                abre();
                L("nxr::paso(" + p + ");");
                const std::string x = expr(*st.e);
                std::vector<std::string> ix;
                for (const auto& i : st.idx) ix.push_back(expr(*i));
                const std::string t = nuevo();
                std::string c = "nxr::Valor " + t + "[" + std::to_string(ix.size()) + "] = {";
                for (size_t k = 0; k < ix.size(); ++k) c += (k ? ", " : "") + ix[k];
                L(c + "};");
                L("nxr::asignar(" + var(st.slot) + ", " + t + ", " + std::to_string(ix.size()) + ", " + x + ", " + p + ");");
                cierra();
                return;
            }
            case S_PUSH: {
                abre();
                L("nxr::paso(" + p + ");");
                const std::string x = expr(*st.e->h[1]);
                L("nxr::push_en(" + var(st.slot) + ", " + x + ", " + pos(st.e->p) + ");");
                cierra();
                return;
            }
            case S_SI: {
                abre();
                L("nxr::paso(" + p + ");");
                const std::string c = expr(*st.e);
                L("if (nxr::verdad(" + c + ", " + pos(st.e->p) + ")) {");
                ++sangria;
                lista(st.a);
                --sangria;
                if (!st.b.empty()) {
                    L("} else {");
                    ++sangria;
                    lista(st.b);
                    --sangria;
                }
                L("}");
                cierra();
                return;
            }
            case S_MIENTRAS: {
                L("for (;;) {");
                ++sangria;
                L("nxr::paso(" + p + ");");
                abre();
                const std::string c = expr(*st.e);
                L("if (!nxr::verdad(" + c + ", " + pos(st.e->p) + ")) break;");
                cierra();
                lista(st.a);
                --sangria;
                L("}");
                return;
            }
            case S_ROMPE:
            case S_SIGUE:
                abre();
                L("nxr::paso(" + p + ");");
                L(st.k == S_ROMPE ? "break;" : "continue;");
                cierra();
                return;
            case S_PARA: {  // como el intérprete: lo de antes; en cada vuelta el paso (desde la 2.ª), la condición y el cuerpo
                abre();
                lista(st.a);
                std::string pr;
                if (st.b.empty()) L("for (;;) {");
                else {
                    pr = nuevo();
                    L("for (bool " + pr + " = true;; " + pr + " = false) {");
                }
                ++sangria;
                if (!st.b.empty()) {
                    L("if (!" + pr + ") {");
                    ++sangria;
                    lista(st.b);
                    --sangria;
                    L("}");
                }
                L("nxr::paso(" + p + ");");
                if (st.e) {
                    abre();
                    const std::string c = expr(*st.e);
                    L("if (!nxr::verdad(" + c + ", " + pos(st.e->p) + ")) break;");
                    cierra();
                }
                lista(st.c);
                --sangria;
                L("}");
                cierra();
                return;
            }
            case S_DEV: {
                abre();
                L("nxr::paso(" + p + ");");
                if (st.e) L("return " + expr(*st.e) + ";");
                else L("return nxr::Valor(int64_t(0));");
                cierra();
                return;
            }
            case S_EMIT: {
                abre();
                L("nxr::paso(" + p + ");");
                const std::string x = expr(*st.e);
                L("nxr::emitir(" + cadena_cpp(st.etiqueta) + ", " + x + ", " + p + ");");
                cierra();
                return;
            }
            case S_PRINT: {
                abre();
                L("nxr::paso(" + p + ");");
                std::vector<std::string> xs;
                for (const auto& [c, x] : st.partes)
                    if (x) xs.push_back(expr(*x));
                const std::string t = nuevo();
                L("nxr::Linea " + t + "(" + p + ");");
                size_t j = 0;
                for (const auto& [c, x] : st.partes)
                    if (x) L(t + ".valor(" + xs[j++] + ");");
                    else L(t + ".cadena(" + cadena_cpp(c) + ");");
                L(t + ".fin();");
                cierra();
                return;
            }
            case S_AFIRMA: {
                abre();
                L("nxr::paso(" + p + ");");
                const std::string a = expr(*st.e), b = expr(*st.e2);
                L("nxr::afirmar(" + a + ", " + b + ", " + p + ");");
                cierra();
                return;
            }
            case S_EXPR: {
                abre();
                L("nxr::paso(" + p + ");");
                const std::string x = expr(*st.e);
                L("(void)" + x + ";");
                cierra();
                return;
            }
        }
    }
    void locales(int desde, int hasta) {
        if (desde >= hasta) return;
        std::string c = "nxr::Valor";
        for (int s = desde; s < hasta; ++s) c += (s > desde ? ", " : " ") + var(s);
        L(c + ";");
    }
};

const char* const MOTOR_TEXTO =
#include "nexlang_rt_texto.inc"
    ;

std::string traducir(const std::string& fuente0, bool completo, bool& bien) {
    const std::string fuente = sin_cr(fuente0);
    Programa P;
    std::string err;
    bien = compilar(fuente, P, err);
    if (!bien) return err;
    Traductor T{P, {}, 0, 1};
    std::string r =
        "// NEXLANG → C++20, traducido por el conector nexlang de Quetzal (docs/104).\n"
        "// Mismo programa, misma salida y mismo trabajo contado que el intérprete.\n"
        "// Compilar: g++ -std=c++20 -O2 -Wl,--stack,268435456 programa.cpp -o programa.exe\n";
    if (completo) r += std::string("// ===================================================================== motor (nexlang_rt.hpp)\n") + MOTOR_TEXTO +
                       "// ===================================================================== programa\n";
    else r += "#include \"nexlang_rt.hpp\"  // el motor: pide traducir con completo=true para tenerlo dentro\n";
    r += "#include <cstdio>\n\nnamespace {\n\nconst std::string FUENTE =\n";
    {
        size_t i = 0;
        if (fuente.empty()) r += "    \"\"";
        while (i < fuente.size()) {
            size_t f = fuente.find('\n', i);
            f = f == std::string::npos ? fuente.size() : f + 1;
            r += "    " + cadena_cpp(fuente.substr(i, f - i)) + (f < fuente.size() ? "\n" : "");
            i = f;
        }
        r += ";\n";
    }
    for (size_t k = 0; k < P.k.size(); ++k) r += "nxr::Entero k" + std::to_string(k) + ";\n";
    for (size_t f = 0; f < P.fns.size(); ++f) {
        std::string c = "nxr::Valor fn_" + std::to_string(f) + "(nxr::Pos";
        for (size_t k = 0; k < P.fns[f]->params.size(); ++k) c += ", nxr::Valor";
        r += c + ");  // " + P.fns[f]->nombre + "\n";
    }
    for (size_t f = 0; f < P.fns.size(); ++f) {
        const Funcion& F = *P.fns[f];
        std::string c = "\n// fn " + F.nombre + "(";
        for (size_t k = 0; k < F.params.size(); ++k) c += (k ? ", " : "") + F.params[k];
        c += ")\nnxr::Valor fn_" + std::to_string(f) + "(nxr::Pos llamada_";
        for (size_t k = 0; k < F.params.size(); ++k) c += ", nxr::Valor v" + std::to_string(k);
        r += c + ") {\n";
        T.o.clear(), T.sangria = 1;
        T.L("nxr::Marco marco_(llamada_);");
        T.locales(static_cast<int>(F.params.size()), F.nslots);
        T.lista(F.cuerpo);
        T.L("return nxr::Valor(int64_t(0));");
        r += T.o + "}\n";
    }
    r += "\nvoid principal() {\n";
    T.o.clear(), T.sangria = 1;
    T.locales(0, P.principal.nslots);
    T.lista(P.principal.cuerpo);
    r += T.o + "}\n\n}  // namespace\n\nint main() {\n";
    for (size_t k = 0; k < P.k.size(); ++k) r += "    k" + std::to_string(k) + " = nxr::de_texto(" + cadena_cpp(P.k_texto[k]) + ");\n";
    r += "    bool bien = false;\n"
         "    const std::string r = nxr::correr(FUENTE, principal, bien);\n"
         "    std::fwrite(r.data(), 1, r.size(), stdout);\n"
         "    std::fputc('\\n', stdout);\n"
         "    return bien ? 0 : 1;\n"
         "}\n";
    return r;
}

}  // namespace nx

// ----------------------------------------------------------------------------- consola y conector
static bool leer_archivo(const char* ruta, std::string& s) {
    std::ifstream f(ruta, std::ios::binary);
    if (!f) return false;
    std::ostringstream o;
    o << f.rdbuf();
    s = o.str();
    return true;
}
static int consola(int argc, char** argv) {
    std::string modo = argv[1], archivo, salida;
    bool completo = false;
    for (int k = 2; k < argc; ++k) {
        const std::string a = argv[k];
        if (a == "--completo") completo = true;
        else if (a == "--salida" && k + 1 < argc) salida = argv[++k];
        else archivo = a;
    }
    std::string fuente;
    if ((modo != "--ejecutar" && modo != "--traducir") || archivo.empty()) {
        std::fprintf(stderr, "uso: nexlang.exe --ejecutar prog.nex | --traducir prog.nex [--completo] [--salida prog.cpp]\n");
        return 2;
    }
    if (!leer_archivo(archivo.c_str(), fuente)) {
        std::fprintf(stderr, "no pude leer %s\n", archivo.c_str());
        return 2;
    }
    bool bien = false;
    const std::string r = modo == "--ejecutar" ? nx::ejecutar(fuente, bien) : nx::traducir(fuente, completo, bien);
    if (!salida.empty() && bien) {
        std::ofstream f(salida, std::ios::binary | std::ios::trunc);
        f << r;
        return f ? 0 : 2;
    }
    std::fwrite(r.data(), 1, r.size(), stdout);
    std::fputc('\n', stdout);
    return bien ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc > 1) return consola(argc, argv);
    mcp::Herramienta ej;
    ej.nombre = "ejecutar";
    ej.descripcion = "Corre un programa NEXLANG (enteros de cualquier tamaño, exactos) y devuelve lo que escribió con emit/print, o el error con su línea y columna";
    ej.params = {{"programa", "string", "el programa NEXLANG completo", true, {}}};
    ej.hacer = [](const ng::json::Valor& a, bool& error) {
        bool bien = false;
        std::string r = nx::ejecutar(mcp::arg(a, "programa"), bien);
        error = !bien;
        return r;
    };
    mcp::Herramienta tr;
    tr.nombre = "traducir";
    tr.descripcion = "Traduce un programa NEXLANG a C++20 equivalente (misma salida); con completo=true incluye el motor en el mismo archivo";
    tr.params = {{"programa", "string", "el programa NEXLANG completo", true, {}},
                 {"completo", "boolean", "true: un solo archivo con el motor dentro (unos 70 KB)", false, {}}};
    tr.hacer = [](const ng::json::Valor& a, bool& error) {
        bool bien = false;
        std::string r = nx::traducir(mcp::arg(a, "programa"), mcp::arg(a, "completo") == "true", bien);
        error = !bien;
        return r;
    };
    return mcp::servir("nexlang", "2", {ej, tr});
}
