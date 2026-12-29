// Nex Gen (Claude) — herramientas/conectores/nexlang_analisis.hpp  (docs/104 §8.5, propuesta 1)
// El léxico y el analizador de NEXLANG, separados de nexlang.cpp para que el motor use EXACTAMENTE el mismo: con él
// decide si lo que el modelo lleva escrito de un programa todavía puede acabar en un programa bien escrito
// (prefijo_viable, al final). nexlang.cpp lo incluye tal cual: el conector no cambia.
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "nexlang_rt.hpp"
namespace nx {

using nxr::Pos;
[[noreturn]] inline void error(Pos p, const std::string& t) { throw nxr::Fallo{p, t}; }

// ----------------------------------------------------------------------------- piezas léxicas
enum class T {
    Fin, Id, Num, Cad, Let, Fn, If, Else, While, Return, Emit, Assert, Print, True, False, And, Or, Not,
    LPar, RPar, LLlave, RLlave, LCor, RCor, Coma, PuntoComa, Asig, Mas, Menos, Por, Entre, Modulo, Pot,
    Ig, Dis, Men, MenIg, May, MayIg, Exc, MasAsig, MenosAsig, PorAsig, EntreAsig, ModAsig,
    // v2 (docs/104 §8): lo que el modelo escribe por costumbre
    For, In, Break, Continue, MasMas, MenosMenos, Punto, Rango, RangoIg, DosPuntos, Flecha
};
struct Tok {
    T t;
    std::string s;
    Pos p;
};

inline std::vector<Tok> lexico(const std::string& s) {
    std::vector<Tok> r;
    size_t i = 0;
    int linea = 1, col = 1;
    auto avanza = [&](size_t n = 1) {
        for (size_t k = 0; k < n && i < s.size(); ++k, ++i) {
            const unsigned char c = static_cast<unsigned char>(s[i]);
            if (c == '\n') ++linea, col = 1;
            else if ((c & 0xC0) != 0x80) ++col;
        }
    };
    auto es = [&](const char* x) { return s.compare(i, std::strlen(x), x) == 0; };
    static const std::map<std::string, T> CLAVES = {
        {"let", T::Let}, {"fn", T::Fn}, {"if", T::If}, {"else", T::Else}, {"while", T::While}, {"return", T::Return},
        {"emit", T::Emit}, {"assert_exact", T::Assert}, {"print", T::Print}, {"true", T::True}, {"false", T::False},
        {"and", T::And}, {"or", T::Or}, {"not", T::Not}, {"for", T::For}, {"in", T::In}, {"break", T::Break},
        {"continue", T::Continue}, {"True", T::True}, {"False", T::False},
        // docs/104 §8: con el modelo real, NEXLANG le sonaba a lenguaje en español y escribía así
        {"mientras", T::While}, {"si", T::If}, {"sino", T::Else}, {"para", T::For}, {"en", T::In}, {"retorna", T::Return},
        {"retornar", T::Return}, {"devolver", T::Return}, {"devuelve", T::Return}, {"regresa", T::Return}, {"imprimir", T::Print},
        {"escribir", T::Print}, {"romper", T::Break}, {"continuar", T::Continue}, {"verdadero", T::True}, {"falso", T::False},
        {"sea", T::Let}, {"var", T::Let}, {"const", T::Let}, {"funci\xc3\xb3n", T::Fn}, {"funcion", T::Fn}};
    static const std::pair<const char*, const char*> UNICODE[] = {
        {"\xE2\x88\x92", "-"}, {"\xC3\x97", "*"}, {"\xE2\x89\xA4", "<="}, {"\xE2\x89\xA5", ">="}, {"\xE2\x89\xA0", "!="},
        {"\xE2\x80\x9C", "\""}, {"\xE2\x80\x9D", "\""}, {"\xC2\xB7", "*"}, {"\xC3\xB7", "/"}};
    while (i < s.size()) {
        const char c = s[i];
        const Pos p{linea, col};
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            avanza();
            continue;
        }
        if (c == '#' || es("//")) {
            // «a // b» de Python no es un comentario: callarlo daría otra cuenta sin avisar
            if (c == '/' && !r.empty() && r.back().p.linea == linea &&
                (r.back().t == T::Num || r.back().t == T::Id || r.back().t == T::RPar || r.back().t == T::RCor))
                error(p, "«//» justo después de un valor: si querías dividir, en NEXLANG es «/» (ya redondea hacia abajo, como // de Python); los comentarios van después del «;»");
            while (i < s.size() && s[i] != '\n') avanza();
            continue;
        }
        // v2 (docs/104 §8): '0' … '9' valen 0 … 9 (con str(n) = las cifras de n, «t[i] - '0'» da la cifra, como en C)
        if (c == '\'') {
            if (i + 2 < s.size() && s[i + 1] >= '0' && s[i + 1] <= '9' && s[i + 2] == '\'') {
                r.push_back({T::Num, std::string(1, s[i + 1]), p});
                avanza(3);
                continue;
            }
            error(p, "no hay caracteres ni cadenas: '0' … '9' valen 0 … 9; para las cifras de un número usa digits(n) o str(n) (un vector, la más alta primero)");
        }
        if (es("/*")) {
            avanza(2);
            while (i < s.size() && !es("*/")) avanza();
            if (i >= s.size()) error(p, "falta cerrar el comentario /* … */");
            avanza(2);
            continue;
        }
        if (c == '"') {
            avanza();
            std::string t;
            for (;;) {
                if (i >= s.size() || s[i] == '\n') error(p, "falta cerrar la cadena con \"");
                if (s[i] == '"') break;
                if (s[i] == '\\' && i + 1 < s.size()) {
                    const char e = s[i + 1];
                    t += e == 'n' ? '\n' : e == 't' ? '\t' : e;
                    avanza(2);
                    continue;
                }
                t += s[i];
                avanza();
            }
            avanza();
            if (t.size() > 200) error(p, "una cadena de más de 200 bytes");
            r.push_back({T::Cad, t, p});
            continue;
        }
        if (c == '0' && i + 2 < s.size() && (s[i + 1] == 'x' || s[i + 1] == 'X' || s[i + 1] == 'b' || s[i + 1] == 'B') &&
            std::isxdigit(static_cast<unsigned char>(s[i + 2]))) {  // 0xFF, 0b1011
            const int base = (s[i + 1] == 'x' || s[i + 1] == 'X') ? 16 : 2;
            avanza(2);
            nxr::Entero x(int64_t(0));
            size_t n = 0;
            while (i < s.size() && (std::isxdigit(static_cast<unsigned char>(s[i])) || s[i] == '_')) {
                if (s[i] != '_') {
                    const int v = std::isdigit(static_cast<unsigned char>(s[i])) ? s[i] - '0' : (std::tolower(static_cast<unsigned char>(s[i])) - 'a' + 10);
                    if (v >= base) error(Pos{linea, col}, "una cifra que no es de base " + std::to_string(base));
                    if (++n > 70000) error(p, "un número de más de 70 000 cifras");
                    x = nxr::sumar(nxr::multiplicar(x, nxr::Entero(int64_t(base))), nxr::Entero(int64_t(v)));
                }
                avanza();
            }
            if (i < s.size() && std::isalpha(static_cast<unsigned char>(s[i]))) error(Pos{linea, col}, "un número pegado a letras");
            r.push_back({T::Num, nxr::texto_entero(x), p});
            continue;
        }
        if (c >= '0' && c <= '9') {
            std::string d;
            while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '_')) {
                if (s[i] != '_') d += s[i];
                avanza();
            }
            // 1e18 (un entero escrito así: 1 seguido de 18 ceros)
            if (i + 1 < s.size() && (s[i] == 'e' || s[i] == 'E') && s[i + 1] >= '0' && s[i + 1] <= '9') {
                avanza();
                std::string ex;
                while (i < s.size() && s[i] >= '0' && s[i] <= '9') ex += s[i], avanza();
                if (ex.size() > 5 || std::stoi(ex) > 20000) error(p, "un número de más de 20 000 cifras");
                d.append(static_cast<size_t>(std::stoi(ex)), '0');
            }
            // sufijos de otros lenguajes que no cambian el valor: 5n (JavaScript), 10u64, 7i128, 3usize (Rust), 2L, 9ULL (C)
            if (i < s.size() && std::isalpha(static_cast<unsigned char>(s[i]))) {
                size_t f = i;
                while (f < s.size() && std::isalnum(static_cast<unsigned char>(s[f]))) ++f;
                static const std::set<std::string> SUFIJOS = {"n", "u8", "u16", "u32", "u64", "u128", "i8", "i16", "i32", "i64", "i128",
                                                             "usize", "isize", "L", "LL", "U", "UL", "ULL", "l", "ll", "ull"};
                if (SUFIJOS.count(s.substr(i, f - i))) avanza(f - i);
            }
            if (i < s.size() && (std::isalpha(static_cast<unsigned char>(s[i])) || (s[i] == '.' && !(i + 1 < s.size() && s[i + 1] == '.'))))
                error(Pos{linea, col}, s[i] == '.' ? "NEXLANG sólo tiene enteros: no hay decimales (para fracciones usa la calculadora)" : "un número pegado a letras");
            size_t k = 0;
            while (k + 1 < d.size() && d[k] == '0') ++k;
            d = d.substr(k);
            if (d.size() > 20000) error(p, "un número de más de 20 000 cifras");
            r.push_back({T::Num, d, p});
            continue;
        }
        // las letras con tilde y la ñ también valen en los nombres (función, año); × y ÷ no
        auto letra_latina = [&](size_t k) {
            return k + 1 < s.size() && static_cast<unsigned char>(s[k]) == 0xC3 && static_cast<unsigned char>(s[k + 1]) >= 0x80 &&
                   static_cast<unsigned char>(s[k + 1]) <= 0xBF && static_cast<unsigned char>(s[k + 1]) != 0x97 && static_cast<unsigned char>(s[k + 1]) != 0xB7;
        };
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_' || letra_latina(i)) {
            std::string id;
            while (i < s.size() && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_' || letra_latina(i))) {
                if (letra_latina(i)) id += s[i], id += s[i + 1], avanza(2);
                else id += s[i], avanza();
            }
            const auto k = CLAVES.find(id);
            r.push_back({k == CLAVES.end() ? T::Id : k->second, id, p});
            continue;
        }
        static const std::pair<const char*, T> OPS[] = {
            {"..=", T::RangoIg}, {"..", T::Rango}, {"++", T::MasMas}, {"--", T::MenosMenos}, {"->", T::Flecha}, {".", T::Punto},
            {":", T::DosPuntos}, {"**", T::Pot}, {"==", T::Ig}, {"!=", T::Dis}, {"<=", T::MenIg}, {">=", T::MayIg}, {"&&", T::And}, {"||", T::Or},
            {"+=", T::MasAsig}, {"-=", T::MenosAsig}, {"*=", T::PorAsig}, {"/=", T::EntreAsig}, {"%=", T::ModAsig},
            {"(", T::LPar}, {")", T::RPar}, {"{", T::LLlave}, {"}", T::RLlave}, {"[", T::LCor}, {"]", T::RCor}, {",", T::Coma},
            {";", T::PuntoComa}, {"=", T::Asig}, {"+", T::Mas}, {"-", T::Menos}, {"*", T::Por}, {"/", T::Entre}, {"%", T::Modulo},
            {"^", T::Pot}, {"<", T::Men}, {">", T::May}, {"!", T::Exc}};
        bool hecho = false;
        for (const auto& [o, t] : OPS)
            if (es(o)) {
                r.push_back({t, o, p});
                avanza(std::strlen(o));
                hecho = true;
                break;
            }
        if (hecho) continue;
        for (const auto& [u, a] : UNICODE)
            if (es(u)) error(p, std::string("el carácter «") + u + "» no es de NEXLANG: escribe " + a);
        size_t n = 1;
        while (i + n < s.size() && (static_cast<unsigned char>(s[i + n]) & 0xC0) == 0x80) ++n;
        error(p, "el carácter «" + s.substr(i, n) + "» no es de NEXLANG");
    }
    r.push_back({T::Fin, "", Pos{linea, col}});
    return r;
}

// ----------------------------------------------------------------------------- árbol
enum EK { E_NUM, E_VAR, E_VEC, E_IDX, E_NEG, E_NO, E_BIN, E_Y, E_O, E_LLAMA, E_NATIVA };
struct Expr {
    EK k;
    Pos p;
    int op = 0, slot = -1, id = -1;
    std::string nombre;
    std::vector<std::unique_ptr<Expr>> h;
};
// S_PARA (for, v2): a = lo de antes, e = condición (nula: siempre), b = el paso (desde la 2.ª vuelta), c = el cuerpo
enum SK { S_LET, S_ASIG, S_ASIG_IDX, S_PUSH, S_SI, S_MIENTRAS, S_DEV, S_EMIT, S_PRINT, S_AFIRMA, S_EXPR, S_BLOQUE, S_PARA, S_ROMPE, S_SIGUE };
struct Stmt {
    SK k;
    Pos p;
    int slot = -1;
    std::unique_ptr<Expr> e, e2;
    std::vector<std::unique_ptr<Expr>> idx;
    std::vector<std::unique_ptr<Stmt>> a, b, c;
    std::string etiqueta;
    std::vector<std::pair<std::string, std::unique_ptr<Expr>>> partes;  // print: cadena (expr nula) o expresión
};
struct Funcion {
    std::string nombre;
    Pos p;
    std::vector<std::string> params;
    int nslots = 0;
    std::vector<std::unique_ptr<Stmt>> cuerpo;
};
struct Programa {
    std::vector<std::unique_ptr<Funcion>> fns;
    Funcion principal;
    std::vector<nxr::Entero> k;
    std::vector<std::string> k_texto;
};

// ----------------------------------------------------------------------------- análisis
inline int distancia(const std::string& a, const std::string& b) {
    std::vector<int> d(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) d[j] = static_cast<int>(j);
    for (size_t i = 1; i <= a.size(); ++i) {
        int prev = d[0];
        d[0] = static_cast<int>(i);
        for (size_t j = 1; j <= b.size(); ++j) {
            const int t = d[j];
            d[j] = std::min({d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] == b[j - 1] ? 0 : 1)});
            prev = t;
        }
    }
    return d[b.size()];
}

struct Analizador {
    std::vector<Tok> t;
    size_t i = 0;
    int prof = 0;
    Programa& P;
    std::map<std::string, int> kidx;
    struct Ambito {
        std::vector<std::map<std::string, int>> pila;
        int* nslots;
    } amb;
    bool en_fn = false;
    int bucles = 0;  // while/for abiertos (break y continue sólo dentro)
    std::set<std::string> globales;
    std::map<std::string, int> fn_idx;

    Analizador(const std::string& fuente, Programa& p) : t(lexico(fuente)), P(p) {}
    Analizador(std::vector<Tok> piezas, Programa& p) : t(std::move(piezas)), P(p) {}

    // prefijo_viable: si el análisis llegó a mirar el final, lo que decide puede estar en lo que falta por escribir
    bool solo_forma = false;
    mutable bool mira_fin = false;
    const Tok& ve(size_t k = 0) const {
        if (i + k >= t.size() - 1) mira_fin = true;
        return t[std::min(i + k, t.size() - 1)];
    }
    bool es(T x) const { return ve().t == x; }
    const Tok& toma() {
        if (i >= t.size() - 1) mira_fin = true;
        return t[i < t.size() - 1 ? i++ : i];
    }
    static std::string nombre_tok(T x) {
        switch (x) {
            case T::PuntoComa: return "«;»";
            case T::RPar: return "«)»";
            case T::LPar: return "«(»";
            case T::LLlave: return "«{»";
            case T::RLlave: return "«}»";
            case T::RCor: return "«]»";
            case T::Coma: return "«,»";
            case T::Asig: return "«=»";
            case T::Id: return "un nombre";
            case T::Cad: return "una cadena entre comillas";
            default: return "otra cosa";
        }
    }
    std::string visto() const {
        const Tok& k = ve();
        if (k.t == T::Fin) return "el final del programa";
        return "«" + k.s + "»";
    }
    const Tok& pide(T x, const char* para = nullptr) {
        if (!es(x)) {
            // v2: el «;» puede faltar al final de una línea, antes de «}» o al final del programa
            if (x == T::PuntoComa && i > 0 && (es(T::RLlave) || es(T::Fin) || ve().p.linea > t[i - 1].p.linea)) return t[i - 1];
            // un «;» que falta se señala justo después de lo anterior
            if (x == T::PuntoComa && i > 0) {
                const Tok& a = t[i - 1];
                Pos p = a.p;
                p.col += static_cast<int>(a.t == T::Cad ? a.s.size() + 2 : a.s.size());
                error(p, "falta «;» al final de la instrucción");
            }
            error(ve().p, "esperaba " + nombre_tok(x) + (para ? std::string(" ") + para : "") + " y encontré " + visto());
        }
        return toma();
    }
    void entra() {
        if (++prof > 150) error(ve().p, "anidamiento demasiado profundo (más de 150 niveles)");
    }
    void sale() { --prof; }

    int declarar(const std::string& n) {
        const int s = (*amb.nslots)++;
        amb.pila.back()[n] = s;
        if (!en_fn && amb.pila.size() == 1) globales.insert(n);
        return s;
    }
    int buscar(const std::string& n, Pos p, bool asignando) {
        for (size_t k = amb.pila.size(); k-- > 0;) {
            const auto f = amb.pila[k].find(n);
            if (f != amb.pila[k].end()) return f->second;
        }
        if (en_fn && globales.count(n))
            error(p, "«" + n + "» es una variable de fuera: dentro de una función sólo se ven sus parámetros y sus propias variables (pásala como parámetro)");
        if (asignando) error(p, "«" + n + "» no está declarada: la primera vez se escribe let " + n + " = …;");
        error(p, "«" + n + "» no está declarada (¿falta let " + n + " = …; antes?)");
    }
    int constante(const std::string& d) {
        const auto f = kidx.find(d);
        if (f != kidx.end()) return f->second;
        nxr::Entero e = nxr::de_texto(d);
        if (nxr::bits(e) > nxr::TOPE_BITS) error(ve().p, "un número de más de " + nxr::miles(nxr::TOPE_BITS) + " bits");
        P.k.push_back(std::move(e));
        P.k_texto.push_back(d);
        return kidx[d] = static_cast<int>(P.k.size() - 1);
    }

    std::unique_ptr<Expr> nodo(EK k, Pos p) {
        auto e = std::make_unique<Expr>();
        e->k = k, e->p = p;
        return e;
    }
    std::unique_ptr<Expr> binario(int op, Pos p, std::unique_ptr<Expr> a, std::unique_ptr<Expr> b) {
        auto e = nodo(E_BIN, p);
        e->op = op;
        e->h.push_back(std::move(a)), e->h.push_back(std::move(b));
        return e;
    }

    // expresiones, de menor a mayor precedencia
    std::unique_ptr<Expr> expr() {
        entra();
        auto e = o();
        sale();
        return e;
    }
    std::unique_ptr<Expr> o() {
        auto a = y();
        while (es(T::Or)) {
            const Pos p = toma().p;
            auto e = nodo(E_O, p);
            e->h.push_back(std::move(a)), e->h.push_back(y());
            a = std::move(e);
        }
        return a;
    }
    std::unique_ptr<Expr> y() {
        auto a = igualdad();
        while (es(T::And)) {
            const Pos p = toma().p;
            auto e = nodo(E_Y, p);
            e->h.push_back(std::move(a)), e->h.push_back(igualdad());
            a = std::move(e);
        }
        return a;
    }
    std::unique_ptr<Expr> igualdad() {
        auto a = comparacion();
        if (es(T::Ig) || es(T::Dis)) {
            const Tok& o = toma();
            a = binario(o.t == T::Ig ? nxr::IGUAL : nxr::DISTINTO, o.p, std::move(a), comparacion());
            if (es(T::Ig) || es(T::Dis)) error(ve().p, "no encadenes == o != : usa paréntesis o and");
        }
        return a;
    }
    std::unique_ptr<Expr> comparacion() {
        auto a = suma();
        auto op = [&]() -> int {
            switch (ve().t) {
                case T::Men: return nxr::MENOR;
                case T::MenIg: return nxr::MENOR_IGUAL;
                case T::May: return nxr::MAYOR;
                case T::MayIg: return nxr::MAYOR_IGUAL;
                default: return -1;
            }
        };
        if (op() >= 0) {
            const int o = op();
            const Pos p = toma().p;
            a = binario(o, p, std::move(a), suma());
            if (op() >= 0) error(ve().p, "no encadenes comparaciones (a < b < c): escribe a < b and b < c");
        }
        return a;
    }
    std::unique_ptr<Expr> suma() {
        auto a = producto();
        // «a--b» y «a++b» dentro de una expresión siguen siendo a - (-b) y a + (+b), como en la v1
        // (si «++» o «--» empiezan la línea siguiente, son de la instrucción siguiente: let x = 5 ⏎ --y)
        while (es(T::Mas) || es(T::Menos) || ((es(T::MasMas) || es(T::MenosMenos)) && ve().p.linea == t[i - 1].p.linea)) {
            const Tok& o = toma();
            if (o.t == T::MasMas || o.t == T::MenosMenos) {  // a - (-b) * c = a - ((-b) * c), como en la v1
                Pos p2 = o.p;
                ++p2.col;
                std::unique_ptr<Expr> b;
                if (o.t == T::MenosMenos) {
                    entra();
                    b = nodo(E_NEG, p2);
                    b->h.push_back(unario());
                    sale();
                } else
                    b = unario();
                a = binario(o.t == T::MasMas ? nxr::SUMA : nxr::RESTA, o.p, std::move(a), producto_desde(std::move(b)));
                continue;
            }
            a = binario(o.t == T::Mas ? nxr::SUMA : nxr::RESTA, o.p, std::move(a), producto());
        }
        return a;
    }
    std::unique_ptr<Expr> producto() { return producto_desde(unario()); }
    std::unique_ptr<Expr> producto_desde(std::unique_ptr<Expr> a) {
        while (es(T::Por) || es(T::Entre) || es(T::Modulo)) {
            const Tok& o = toma();
            a = binario(o.t == T::Por ? nxr::MUL : o.t == T::Entre ? nxr::DIV : nxr::MOD, o.p, std::move(a), unario());
        }
        return a;
    }
    std::unique_ptr<Expr> unario() {
        if (es(T::MenosMenos)) {  // --x en una expresión es -(-x), como en la v1
            const Tok& o = toma();
            Pos p2 = o.p;
            ++p2.col;
            entra();
            auto e = nodo(E_NEG, o.p);
            entra();
            auto e2 = nodo(E_NEG, p2);
            e2->h.push_back(unario());
            sale();
            e->h.push_back(std::move(e2));
            sale();
            return e;
        }
        if (es(T::MasMas)) {
            toma();
            return unario();
        }
        if (es(T::Menos) || es(T::Exc) || es(T::Not)) {
            const Tok& o = toma();
            entra();
            auto e = nodo(o.t == T::Menos ? E_NEG : E_NO, o.p);
            e->h.push_back(unario());
            sale();
            return e;
        }
        if (es(T::Mas)) {
            toma();
            return unario();
        }
        return potencia();
    }
    std::unique_ptr<Expr> potencia() {
        auto a = postfijo();
        if (es(T::Pot)) {
            const Pos p = toma().p;
            entra();
            a = binario(nxr::POT, p, std::move(a), unario());  // por la derecha: 2 ** 3 ** 2 = 2 ** 9
            sale();
        }
        return a;
    }
    // v2: a.metodo(x, y) es metodo(a, x, y) (v.push(x), n.is_prime(), a.pow(b)…); v.len, v.length y v.size son len(v);
    // .iter(), .clone(), .collect()… no cambian nada; «as u64» se ignora
    std::unique_ptr<Expr> postfijo() {
        auto a = primario();
        int n = 0;
        for (;;) {
            if (es(T::LCor)) {
                const Pos p = toma().p;
                if (++n > 64) error(p, "demasiados [ ] seguidos");
                auto e = nodo(E_IDX, p);
                e->h.push_back(std::move(a)), e->h.push_back(expr());
                pide(T::RCor, "para cerrar el índice");
                a = std::move(e);
            } else if (es(T::Punto)) {
                const Pos p = toma().p;
                if (++n > 64) error(p, "demasiados .metodo() seguidos");
                const Tok& m = pide(T::Id, "(el nombre de la función, como v.push(x) o n.is_prime())");
                static const std::set<std::string> NEUTROS = {"iter", "into_iter", "copied", "cloned", "clone", "collect", "to_vec", "unwrap",
                                                              "as_slice", "chars", "bytes", "toCharArray", "ToCharArray", "split"};
                static const std::set<std::string> LARGO = {"len", "length", "size", "count", "Length", "Count", "Size"};
                // n.to_string() = las cifras de n (no hay cadenas; es para lo que el modelo las usa: recorrer cifras)
                static const std::set<std::string> TEXTO = {"to_string", "toString", "ToString", "str", "to_str"};
                const bool texto = TEXTO.count(m.s) > 0;
                const bool parentesis = es(T::LPar);
                std::vector<std::unique_ptr<Expr>> args;
                if (parentesis) {
                    entra();
                    args = argumentos();
                    sale();
                }
                if (NEUTROS.count(m.s) && (args.empty() || m.s == "split")) continue;
                if ((LARGO.count(m.s) || texto) && args.empty()) {
                    auto e = nodo(E_LLAMA, m.p);
                    e->nombre = texto ? "digits" : "len";
                    e->h.push_back(std::move(a));
                    a = std::move(e);
                    continue;
                }
                if (!parentesis) error(m.p, "NEXLANG no tiene campos: «." + m.s + "» sólo vale como llamada, a." + m.s + "(…) = " + m.s + "(a, …)");
                auto e = nodo(E_LLAMA, m.p);
                e->nombre = m.s == "append" ? "push" : m.s == "extend" ? "concat" : m.s;
                e->h.push_back(std::move(a));
                for (auto& x : args) e->h.push_back(std::move(x));
                a = std::move(e);
            } else if (es(T::Id) && ve().s == "as" && ve(1).t == T::Id) {
                toma(), toma();
                saltar_genericos();
            } else
                break;
        }
        return a;
    }
    // salta «<…>» tras el nombre de un tipo (Vec<u64>, BigInt<…>)
    void saltar_genericos() {
        if (!es(T::Men)) return;
        int nivel = 0, n = 0;
        do {
            if (es(T::Men)) ++nivel;
            else if (es(T::May)) --nivel;
            else if (es(T::Fin) || ++n > 40) error(ve().p, "un tipo sin cerrar con «>»");
            toma();
        } while (nivel > 0);
    }
    // salta una anotación de tipo («: u64», «: Vec<BigInt>», «-> int»): NEXLANG sólo tiene enteros y vectores
    void saltar_tipo() {
        int n = 0, nivel = 0;
        while (!es(T::Fin)) {
            if (nivel == 0 && (es(T::Asig) || es(T::Coma) || es(T::RPar) || es(T::LLlave) || es(T::PuntoComa))) break;
            if (es(T::Men) || es(T::LCor) || es(T::LPar)) ++nivel;
            if (es(T::May) || es(T::RCor) || es(T::RPar)) --nivel;
            if (++n > 40) error(ve().p, "una anotación de tipo demasiado larga (NEXLANG no necesita tipos: sólo hay enteros y vectores)");
            toma();
        }
    }
    bool declarada(const std::string& n) const {
        for (const auto& m : amb.pila)
            if (m.count(n)) return true;
        return false;
    }
    std::vector<std::unique_ptr<Expr>> argumentos() {
        std::vector<std::unique_ptr<Expr>> r;
        pide(T::LPar);
        if (!es(T::RPar))
            for (;;) {
                r.push_back(expr());
                if (r.size() > 64) error(ve().p, "más de 64 argumentos");
                if (!es(T::Coma)) break;
                toma();
            }
        pide(T::RPar, "para cerrar la lista de argumentos");
        return r;
    }
    std::unique_ptr<Expr> primario() {
        const Tok& k = ve();
        switch (k.t) {
            case T::Num: {
                toma();
                auto e = nodo(E_NUM, k.p);
                e->id = constante(k.s);
                return e;
            }
            case T::True:
            case T::False: {
                toma();
                auto e = nodo(E_NUM, k.p);
                e->id = constante(k.t == T::True ? "1" : "0");
                return e;
            }
            case T::Id: {
                // math.gcd(a, b), sympy.isprime(n), Math.abs(x): el prefijo del módulo sobra
                static const std::set<std::string> MODULOS = {"math", "Math", "sympy", "gmpy2", "std", "nt", "numpy", "np", "BigInt", "Integer", "num"};
                if (MODULOS.count(k.s) && ve(1).t == T::Punto && ve(2).t == T::Id && !declarada(k.s)) {
                    toma(), toma();
                    return primario();
                }
                // vec![1, 2, 3] de Rust
                if (k.s == "vec" && ve(1).t == T::Exc && ve(2).t == T::LCor) {
                    toma(), toma();
                    return primario();
                }
                // new Array(n) de JavaScript
                if (k.s == "new" && ve(1).t == T::Id && !declarada(k.s)) {
                    toma();
                    return primario();
                }
                toma();
                // array<bool>(n), Vec<u64>(…): el tipo sobra
                static const std::set<std::string> CON_TIPO = {"array", "Array", "vec", "Vec", "vector", "list", "List"};
                if (CON_TIPO.count(k.s) && es(T::Men) && !declarada(k.s)) saltar_genericos();
                if (es(T::LPar)) {
                    auto e = nodo(E_LLAMA, k.p);
                    e->nombre = k.s;
                    entra();
                    e->h = argumentos();
                    sale();
                    return e;
                }
                auto e = nodo(E_VAR, k.p);
                e->nombre = k.s;
                e->slot = buscar(k.s, k.p, false);
                return e;
            }
            case T::LPar: {
                toma();
                entra();
                auto e = expr();
                sale();
                pide(T::RPar, "para cerrar el paréntesis");
                return e;
            }
            case T::LCor: {
                // [x * x for x in …] de Python: se avisa antes de leer lo de dentro
                for (size_t j = i + 1, nivel = 0; j < t.size() && t[j].t != T::Fin; ++j) {
                    if (t[j].t == T::LCor || t[j].t == T::LPar || t[j].t == T::LLlave) ++nivel;
                    else if (t[j].t == T::RCor || t[j].t == T::RPar || t[j].t == T::RLlave) {
                        if (nivel == 0) break;
                        --nivel;
                    } else if (t[j].t == T::For && nivel == 0)
                        error(t[j].p, "no hay listas por comprensión: escribe let v = []; for x in … { v.push(…); }");
                }
                toma();
                entra();
                auto e = nodo(E_VEC, k.p);
                if (!es(T::RCor))
                    for (;;) {
                        e->h.push_back(expr());
                        if (es(T::For)) error(ve().p, "no hay listas por comprensión: escribe let v = []; for x in … { v.push(…); }");
                        if (!es(T::Coma)) break;
                        toma();
                        if (es(T::RCor)) break;
                    }
                if (e->h.size() > 100000) error(k.p, "un vector escrito con más de 100 000 elementos");
                sale();
                pide(T::RCor, "para cerrar el vector");
                return e;
            }
            case T::Cad: error(k.p, "las cadenas sólo van en emit(\"nombre\", valor) y en print(…)");
            case T::Fin: error(k.p, "el programa termina a medias: faltaba una expresión");
            default: error(k.p, "esperaba un número, un nombre, ( o [ y encontré " + visto());
        }
    }

    // instrucciones
    std::vector<std::unique_ptr<Stmt>> bloque() {
        if (es(T::DosPuntos)) error(ve().p, "los bloques van entre { } (no con «:» y sangría): while (c) { … }, for i in range(n) { … }");
        pide(T::LLlave, "para abrir el bloque");
        entra();
        amb.pila.emplace_back();
        std::vector<std::unique_ptr<Stmt>> r;
        while (!es(T::RLlave)) {
            if (es(T::Fin)) error(ve().p, "falta «}» para cerrar un bloque");
            r.push_back(instruccion());
        }
        toma();
        amb.pila.pop_back();
        sale();
        return r;
    }
    // v2: tras if, else, while y for puede ir una sola instrucción sin llaves (if (c) return x;)
    std::vector<std::unique_ptr<Stmt>> cuerpo() {
        if (es(T::LLlave) || es(T::DosPuntos)) return bloque();
        entra();
        amb.pila.emplace_back();
        std::vector<std::unique_ptr<Stmt>> r;
        r.push_back(instruccion());
        amb.pila.pop_back();
        sale();
        return r;
    }
    std::unique_ptr<Stmt> st(SK k, Pos p) {
        auto s = std::make_unique<Stmt>();
        s->k = k, s->p = p;
        return s;
    }
    std::unique_ptr<Expr> var_de(int slot, Pos p, const std::string& nombre = "") {
        auto v = nodo(E_VAR, p);
        v->slot = slot, v->nombre = nombre;
        return v;
    }
    std::unique_ptr<Expr> num_de(const char* d, Pos p) {
        auto e = nodo(E_NUM, p);
        e->id = constante(d);
        return e;
    }
    std::unique_ptr<Stmt> let_de(int slot, std::unique_ptr<Expr> e, Pos p) {
        auto s = st(S_LET, p);
        s->slot = slot, s->e = std::move(e);
        return s;
    }
    std::unique_ptr<Stmt> si() {
        const Pos p = toma().p;
        auto s = st(S_SI, p);
        s->e = expr();
        s->a = cuerpo();
        if (es(T::Else)) {
            toma();
            if (es(T::If)) s->b.push_back(si());
            else s->b = cuerpo();
        } else if (es(T::Id) && ve().s == "elif")
            error(ve().p, "no hay «elif»: escribe else if (…) { … }");
        return s;
    }
    // let x = …; (v2: también let mut x, let x: u64 = …; y var, const, auto, int x = …)
    std::unique_ptr<Stmt> declaracion(Pos p) {
        if (es(T::Id) && ve().s == "mut" && ve(1).t == T::Id) toma();
        const Tok& n = pide(T::Id, "(el nombre de la variable)");
        if (es(T::DosPuntos)) {
            toma();
            saltar_tipo();
        }
        pide(T::Asig, "después del nombre");
        auto s = st(S_LET, p);
        s->e = expr();
        pide(T::PuntoComa);
        s->slot = declarar(n.s);
        return s;
    }
    std::unique_ptr<Stmt> mientras() {
        const Pos p = toma().p;
        auto s = st(S_MIENTRAS, p);
        s->e = expr();
        ++bucles;
        s->a = cuerpo();
        --bucles;
        return s;
    }
    // v2: for i in range(a, b, paso) { … }, for i in a..b { … } (a..=b incluye b), for x in v { … },
    //     for (let i = 0; i < n; i++) { … } y for (x of v). La variable del for es nueva en cada vuelta:
    //     cambiarla dentro no cambia las vueltas (como en Python). range(…) en un for no crea el vector.
    std::unique_ptr<Stmt> para() {
        const Pos p = toma().p;
        entra();
        amb.pila.emplace_back();
        auto s = st(S_PARA, p);
        bool par = false;
        if (es(T::LPar)) {
            size_t k = 1;
            if (ve(1).t == T::Let || (ve(1).t == T::Id && (ve(1).s == "var" || ve(1).s == "const" || ve(1).s == "auto"))) k = 2;
            if (ve(k).t == T::Id && (ve(k + 1).t == T::In || (ve(k + 1).t == T::Id && ve(k + 1).s == "of"))) {
                par = true;
                for (size_t j = 0; j < k; ++j) toma();
            } else {  // el for de C
                toma();
                if (es(T::PuntoComa)) toma();
                else s->a.push_back(instruccion());
                if (!es(T::PuntoComa)) s->e = expr();
                pide(T::PuntoComa);
                if (!es(T::RPar)) s->b.push_back(paso_simple());
                pide(T::RPar, "para cerrar el for");
                ++bucles;
                s->c = cuerpo();
                --bucles;
                amb.pila.pop_back();
                sale();
                return s;
            }
        }
        const Tok& n = pide(T::Id, "(la variable del for, como for i in range(n) { … })");
        std::unique_ptr<Expr> it, hasta, D_dado;
        bool incl = false;
        if (es(T::Asig)) {  // para i = 1 hasta 10 { … } / for i = 1 to 10 step 2 { … } (los dos extremos entran)
            toma();
            it = expr();
            if (es(T::Id) && (ve().s == "a" || ve().s == "hasta" || ve().s == "to" || ve().s == "until")) incl = toma().s != "until";
            else error(ve().p, "se escribe for i in range(1, 11) { … } (o para i = 1 hasta 10 { … })");
            hasta = expr();
            if (es(T::Id) && (ve().s == "paso" || ve().s == "step")) {
                toma();
                D_dado = expr();
            }
        } else {
            if (es(T::Id) && ve().s == "of") toma();
            else pide(T::In, "(se escribe for x in v { … } o for i in range(a, b) { … })");
            it = expr();
            if (es(T::Rango) || es(T::RangoIg)) {
                incl = toma().t == T::RangoIg;
                hasta = expr();
            }
        }
        if (par) pide(T::RPar, "para cerrar el for");
        std::unique_ptr<Expr> A, B, D;
        if (hasta) A = std::move(it), B = std::move(hasta), D = std::move(D_dado);
        else if (it->k == E_LLAMA && it->nombre == "range" && !it->h.empty() && it->h.size() <= 3) {
            if (it->h.size() == 1) A = num_de("0", p), B = std::move(it->h[0]);
            else {
                A = std::move(it->h[0]), B = std::move(it->h[1]);
                if (it->h.size() == 3) D = std::move(it->h[2]);
            }
        }
        std::unique_ptr<Stmt> primero;
        if (A) {  // contador: « c» desde A hasta « f», de « d» en « d» (de 1 en 1 si no se da)
            const int c = declarar(" c"), f = declarar(" f");
            s->a.push_back(let_de(c, std::move(A), p));
            s->a.push_back(let_de(f, std::move(B), p));
            int d = -1;
            const bool con_paso = D != nullptr;
            if (con_paso) {
                d = declarar(" d");
                s->a.push_back(let_de(d, std::move(D), p));
                // (d > 0 and c < f) or (d < 0 and c > f); con paso 0 no da ninguna vuelta
                auto sube = nodo(E_Y, p);
                sube->h.push_back(binario(nxr::MAYOR, p, var_de(d, p), num_de("0", p)));
                sube->h.push_back(binario(incl ? nxr::MENOR_IGUAL : nxr::MENOR, p, var_de(c, p), var_de(f, p)));
                auto baja = nodo(E_Y, p);
                baja->h.push_back(binario(nxr::MENOR, p, var_de(d, p), num_de("0", p)));
                baja->h.push_back(binario(incl ? nxr::MAYOR_IGUAL : nxr::MAYOR, p, var_de(c, p), var_de(f, p)));
                s->e = nodo(E_O, p);
                s->e->h.push_back(std::move(sube)), s->e->h.push_back(std::move(baja));
            } else
                s->e = binario(incl ? nxr::MENOR_IGUAL : nxr::MENOR, p, var_de(c, p), var_de(f, p));
            auto inc = st(S_ASIG, p);
            inc->slot = c;
            inc->e = binario(nxr::SUMA, p, var_de(c, p), con_paso ? var_de(d, p) : num_de("1", p));
            s->b.push_back(std::move(inc));
            primero = let_de(declarar(n.s), var_de(c, p), p);
        } else {  // los elementos de un vector: « v» es una copia (cambiar el vector dentro no cambia las vueltas)
            const int v = declarar(" v"), k = declarar(" k");
            s->a.push_back(let_de(v, std::move(it), p));
            s->a.push_back(let_de(k, num_de("0", p), p));
            auto largo = nodo(E_NATIVA, p);
            largo->id = nxr::N_LEN, largo->nombre = "len";
            largo->h.push_back(var_de(v, p));
            s->e = binario(nxr::MENOR, p, var_de(k, p), std::move(largo));
            auto inc = st(S_ASIG, p);
            inc->slot = k;
            inc->e = binario(nxr::SUMA, p, var_de(k, p), num_de("1", p));
            s->b.push_back(std::move(inc));
            auto el = nodo(E_IDX, p);
            el->h.push_back(var_de(v, p)), el->h.push_back(var_de(k, p));
            primero = let_de(declarar(n.s), std::move(el), p);
        }
        ++bucles;
        s->c = cuerpo();
        --bucles;
        s->c.insert(s->c.begin(), std::move(primero));
        amb.pila.pop_back();
        sale();
        return s;
    }
    // x = …; v[i] = …; x += …; x++ … (con «;» si con_pc)
    std::unique_ptr<Stmt> incremento(const Tok& n, const Tok& o) {
        const int slot = buscar(n.s, n.p, true);
        auto s = st(S_ASIG, n.p);
        s->slot = slot;
        s->e = binario(o.t == T::MasMas ? nxr::SUMA : nxr::RESTA, o.p, var_de(slot, n.p, n.s), num_de("1", o.p));
        return s;
    }
    // a, b = b, a + b: primero se calculan todos los de la derecha, luego se asignan (como en Python)
    std::unique_ptr<Stmt> multiple(const Tok& primero) {
        std::vector<const Tok*> nombres{&primero};
        while (es(T::Coma)) {
            toma();
            nombres.push_back(&pide(T::Id, "(otra variable de la asignación múltiple)"));
            if (nombres.size() > 16) error(primero.p, "más de 16 variables en una asignación múltiple");
        }
        pide(T::Asig, "(se escribe a, b = x, y;)");
        std::vector<std::unique_ptr<Expr>> xs;
        for (;;) {
            xs.push_back(expr());
            if (!es(T::Coma)) break;
            toma();
        }
        if (xs.size() != nombres.size())
            error(primero.p, "la asignación múltiple tiene " + std::to_string(nombres.size()) + " variables y " + std::to_string(xs.size()) + " valores");
        pide(T::PuntoComa);
        auto b = st(S_BLOQUE, primero.p);
        std::vector<int> tmp;
        for (size_t j = 0; j < xs.size(); ++j) {
            tmp.push_back(declarar(" m" + std::to_string(j)));
            b->a.push_back(let_de(tmp.back(), std::move(xs[j]), primero.p));
        }
        for (size_t j = 0; j < nombres.size(); ++j) {
            const Tok& n = *nombres[j];
            const bool nueva = !declarada(n.s) && !(en_fn && globales.count(n.s));
            auto s = st(nueva ? S_LET : S_ASIG, n.p);
            s->slot = nueva ? declarar_en_raiz(n.s) : buscar(n.s, n.p, true);
            s->e = var_de(tmp[j], n.p);
            b->a.push_back(std::move(s));
        }
        return b;
    }
    std::unique_ptr<Stmt> paso_simple() {  // el paso de un for de C: i++, ++i, i--, --i, i += e, i = e
        if (es(T::MasMas) || es(T::MenosMenos)) {
            const Tok& o = toma();
            const Tok& n = pide(T::Id, "(la variable que sube o baja)");
            return incremento(n, o);
        }
        return asignacion(false);
    }
    // v2: la primera asignación a un nombre nuevo lo declara, como en Python, en el nivel de la función (o del programa):
    // así «if (c) { r = 1; } else { r = 2; } print(r);» funciona. Dentro de una función, un nombre de fuera sigue siendo error.
    int declarar_en_raiz(const std::string& n) {
        const int s = (*amb.nslots)++;
        amb.pila[0][n] = s;
        if (!en_fn) globales.insert(n);
        return s;
    }
    std::unique_ptr<Stmt> asignacion(bool con_pc) {
        const Tok& k = pide(T::Id, "(una variable)");
        if (es(T::MasMas) || es(T::MenosMenos)) {
            const Tok& o = toma();
            auto s = incremento(k, o);
            if (con_pc) pide(T::PuntoComa);
            return s;
        }
        if (es(T::Coma) && con_pc) return multiple(k);
        if (es(T::Asig) && !declarada(k.s) && !(en_fn && globales.count(k.s))) {  // nombre nuevo
            toma();
            auto s = st(S_LET, k.p);
            s->e = expr();
            s->slot = declarar_en_raiz(k.s);
            if (con_pc) pide(T::PuntoComa);
            return s;
        }
        const int slot = buscar(k.s, k.p, true);
        std::vector<std::unique_ptr<Expr>> idx;
        while (es(T::LCor)) {
            toma();
            idx.push_back(expr());
            pide(T::RCor, "para cerrar el índice");
            if (idx.size() > 64) error(k.p, "demasiados [ ] seguidos");
        }
        const Tok& o = toma();
        int op = -1;
        switch (o.t) {
            case T::Asig: break;
            case T::MasAsig: op = nxr::SUMA; break;
            case T::MenosAsig: op = nxr::RESTA; break;
            case T::PorAsig: op = nxr::MUL; break;
            case T::EntreAsig: op = nxr::DIV; break;
            case T::ModAsig: op = nxr::MOD; break;
            default: error(o.p, "esperaba «=» después de «" + k.s + "» y encontré «" + o.s + "»");
        }
        if (op >= 0 && !idx.empty()) error(o.p, o.s + " sólo con variables sueltas: escribe v[i] = v[i] " + o.s.substr(0, 1) + " …;");
        auto s = st(idx.empty() ? S_ASIG : S_ASIG_IDX, k.p);
        s->slot = slot;
        s->idx = std::move(idx);
        if (op >= 0) s->e = binario(op, o.p, var_de(slot, k.p, k.s), expr());
        else s->e = expr();
        if (con_pc) pide(T::PuntoComa);
        return s;
    }
    std::unique_ptr<Stmt> instruccion() {
        const Tok& k = ve();
        switch (k.t) {
            case T::Let: toma(); return declaracion(k.p);
            case T::Fn: error(k.p, "las funciones se definen fuera de otros bloques y de otras funciones");
            case T::If: return si();
            case T::While: return mientras();
            case T::For: return para();
            case T::Break:
            case T::Continue: {
                toma();
                if (bucles == 0) error(k.p, "break y continue sólo van dentro de un while o de un for");
                auto s = st(k.t == T::Break ? S_ROMPE : S_SIGUE, k.p);
                pide(T::PuntoComa);
                return s;
            }
            case T::MasMas:
            case T::MenosMenos: {
                auto s = paso_simple();
                pide(T::PuntoComa);
                return s;
            }
            case T::Return: {
                toma();
                if (!en_fn) error(k.p, "return sólo va dentro de una función (fn)");
                auto s = st(S_DEV, k.p);
                if (!es(T::PuntoComa) && !es(T::RLlave)) s->e = expr();
                pide(T::PuntoComa);
                return s;
            }
            case T::Emit: {
                toma();
                auto s = st(S_EMIT, k.p);
                if (es(T::LPar) && ve(1).t == T::Cad) {  // emit("nombre", valor)
                    toma();
                    s->etiqueta = toma().s;
                    pide(T::Coma, "(se escribe emit(\"nombre\", valor))");
                    s->e = expr();
                    pide(T::RPar);
                } else {  // v2: emit x; emit(x); emit gcd(a, b) → el nombre es el texto de la expresión
                    const size_t ini = i;
                    s->e = expr();
                    for (size_t j = ini; j < i; ++j) {
                        const Tok& q = t[j];
                        if (s->etiqueta.size() > 60) { s->etiqueta += "…"; break; }
                        const bool junto = q.t == T::LPar || q.t == T::RPar || q.t == T::LCor || q.t == T::RCor || q.t == T::Coma || j == ini ||
                                           t[j - 1].t == T::LPar || t[j - 1].t == T::LCor;
                        s->etiqueta += (junto ? "" : " ") + (q.t == T::Cad ? "\"" + q.s + "\"" : q.s) + (q.t == T::Coma ? " " : "");
                    }
                    // emit(x): sin los paréntesis de fuera (sólo si el primero cierra en el último)
                    bool envuelta = i - ini >= 3 && t[ini].t == T::LPar && t[i - 1].t == T::RPar;
                    for (size_t j = ini, nivel = 0; envuelta && j < i - 1; ++j) {
                        if (t[j].t == T::LPar) ++nivel;
                        else if (t[j].t == T::RPar && --nivel == 0) envuelta = false;
                    }
                    if (envuelta && s->etiqueta.size() >= 2 && s->etiqueta.back() == ')') s->etiqueta = s->etiqueta.substr(1, s->etiqueta.size() - 2);
                }
                pide(T::PuntoComa);
                return s;
            }
            case T::Print: {
                toma();
                auto s = st(S_PRINT, k.p);
                pide(T::LPar);
                if (!es(T::RPar))
                    for (;;) {
                        if (es(T::Cad)) s->partes.push_back({toma().s, nullptr});
                        else s->partes.push_back({"", expr()});
                        if (s->partes.size() > 64) error(ve().p, "print con más de 64 partes");
                        if (!es(T::Coma)) break;
                        toma();
                    }
                pide(T::RPar, "para cerrar print");
                pide(T::PuntoComa);
                return s;
            }
            case T::Assert: {
                toma();
                auto s = st(S_AFIRMA, k.p);
                pide(T::LPar);
                s->e = expr();
                pide(T::Coma);
                s->e2 = expr();
                pide(T::RPar);
                pide(T::PuntoComa);
                return s;
            }
            case T::LLlave: {
                auto s = st(S_BLOQUE, k.p);
                s->a = bloque();
                return s;
            }
            case T::Id: {
                // var x = …, const x = …, auto x = …, int x = …
                static const std::set<std::string> DECL = {"var", "const", "auto", "int", "long", "mut"};
                if (DECL.count(k.s) && ve(1).t == T::Id && (ve(2).t == T::Asig || ve(2).t == T::DosPuntos)) {
                    toma();
                    return declaracion(k.p);
                }
                static const std::map<std::string, std::string> PISTAS = {
                    {"elif", "no hay «elif»: escribe else if (…) { … }"},
                    {"def", "las funciones se escriben fn nombre(a, b) { … } (fuera de otros bloques)"},
                    {"function", "las funciones se escriben fn nombre(a, b) { … } (fuera de otros bloques)"},
                    {"console", "para escribir: print(\"texto\", x); o emit(\"x\", x);"},
                    {"System", "para escribir: print(\"texto\", x); o emit(\"x\", x);"},
                    {"printf", "para escribir: print(\"texto\", x); o emit(\"x\", x);"},
                    {"puts", "para escribir: print(\"texto\", x); o emit(\"x\", x);"}};
                if (const auto f = PISTAS.find(k.s); f != PISTAS.end() && !(ve(1).t == T::Asig || ve(1).t == T::LCor) && !declarada(k.s)) error(k.p, f->second);
                if (ve(1).t == T::Exc) error(k.p, "las macros de Rust («" + k.s + "!») no existen: escribe print(\"texto\", x); (y vec![…] es [ … ])");
                if (ve(1).t == T::LPar) {
                    auto s = st(S_EXPR, k.p);
                    s->e = expr();
                    if (s->e->k != E_LLAMA) error(k.p, "esta instrucción no hace nada (sólo se puede escribir una llamada suelta)");
                    pide(T::PuntoComa);
                    return s;
                }
                if (ve(1).t == T::Punto) {  // v.push(x); v.sort(); → v = push(v, x); v = sort(v);
                    auto e = expr();
                    pide(T::PuntoComa);
                    static const std::set<std::string> CAMBIAN = {"push", "sort", "reverse", "concat"};
                    if (e->k == E_LLAMA && CAMBIAN.count(e->nombre) && !e->h.empty() && e->h[0]->k == E_VAR) {
                        auto s = st(S_ASIG, k.p);
                        s->slot = e->h[0]->slot;
                        s->e = std::move(e);
                        return s;
                    }
                    if (e->k != E_LLAMA) error(k.p, "esta instrucción no hace nada (sólo se puede escribir una llamada suelta)");
                    auto s = st(S_EXPR, k.p);
                    s->e = std::move(e);
                    return s;
                }
                return asignacion(true);
            }
            default:
                if (k.t == T::Fin) error(k.p, "el programa termina a medias");
                error(k.p, "una instrucción no empieza con " + visto());
        }
    }
    void funcion() {
        const Pos p = toma().p;
        const Tok& n = pide(T::Id, "(el nombre de la función)");
        if (fn_idx.count(n.s)) error(n.p, "la función «" + n.s + "» ya estaba definida");
        auto F = std::make_unique<Funcion>();
        F->nombre = n.s, F->p = p;
        fn_idx[n.s] = static_cast<int>(P.fns.size());
        Ambito antes = std::move(amb);
        amb = Ambito{{{}}, &F->nslots};
        en_fn = true;
        pide(T::LPar);
        if (!es(T::RPar))
            for (;;) {
                static const std::set<std::string> TIPOS_C = {"int", "long", "auto", "const", "unsigned", "uint64_t", "int64_t", "BigInt", "Integer", "var", "let"};
                while ((es(T::Id) || es(T::Let)) && ve(1).t == T::Id && (TIPOS_C.count(ve().s) || ve().s == "mut")) toma();
                const Tok& a = pide(T::Id, "(un parámetro)");
                if (es(T::DosPuntos)) {
                    toma();
                    saltar_tipo();
                }
                if (amb.pila[0].count(a.s)) error(a.p, "el parámetro «" + a.s + "» está repetido");
                F->params.push_back(a.s);
                declarar(a.s);
                if (!es(T::Coma)) break;
                toma();
            }
        pide(T::RPar);
        if (es(T::Flecha)) {  // -> u64
            toma();
            saltar_tipo();
        }
        Funcion* f = F.get();
        P.fns.push_back(std::move(F));
        const int bucles_antes = bucles;
        bucles = 0;
        f->cuerpo = bloque();
        bucles = bucles_antes;
        en_fn = false;
        amb = std::move(antes);
    }
    static bool llama_a(const std::string& n, const Expr& e) {
        if (e.k == E_LLAMA && e.nombre == n) return true;
        for (const auto& h : e.h)
            if (llama_a(n, *h)) return true;
        return false;
    }
    static bool llama_a(const std::string& n, const std::vector<std::unique_ptr<Stmt>>& v) {
        for (const auto& s : v) {
            if ((s->e && llama_a(n, *s->e)) || (s->e2 && llama_a(n, *s->e2))) return true;
            for (const auto& x : s->idx)
                if (llama_a(n, *x)) return true;
            for (const auto& [c, x] : s->partes)
                if (x && llama_a(n, *x)) return true;
            if (llama_a(n, s->a) || llama_a(n, s->b) || llama_a(n, s->c)) return true;
        }
        return false;
    }
    void programa() {
        amb = Ambito{{{}}, &P.principal.nslots};
        static const std::set<std::string> FN_CLAVES = {"function", "func", "funcion", "def", "fun"};
        while (!es(T::Fin)) {
            if (es(T::Id) && ve().s == "pub" && ve(1).t == T::Fn) toma();
            if (es(T::Fn) || (es(T::Id) && FN_CLAVES.count(ve().s) && ve(1).t == T::Id && ve(2).t == T::LPar)) funcion();
            else P.principal.cuerpo.push_back(instruccion());
        }
        if (solo_forma) return;  // prefijo_viable: las funciones pueden definirse más abajo
        // fn main() { … } sin llamarla (como en Rust o C): se llama al final
        if (const auto f = fn_idx.find("main"); f != fn_idx.end() && P.fns[static_cast<size_t>(f->second)]->params.empty() &&
                                                !llama_a("main", P.principal.cuerpo)) {
            const Pos p = P.fns[static_cast<size_t>(f->second)]->p;
            auto s = st(S_EXPR, p);
            s->e = nodo(E_LLAMA, p);
            s->e->nombre = "main";
            P.principal.cuerpo.push_back(std::move(s));
        }
        for (auto& f : P.fns) resolver(f->cuerpo);
        resolver(P.principal.cuerpo);
    }

    // llamadas: primero las funciones del programa (así un programa de NEXLANG v3 puede definir su propio gcd), luego la biblioteca
    void resolver(Expr& e) {
        for (auto& h : e.h) resolver(*h);
        if (e.k != E_LLAMA) return;
        const int n = static_cast<int>(e.h.size());
        if (const auto f = fn_idx.find(e.nombre); f != fn_idx.end()) {
            const Funcion& F = *P.fns[static_cast<size_t>(f->second)];
            if (n != static_cast<int>(F.params.size()))
                error(e.p, "«" + e.nombre + "» recibe " + std::to_string(F.params.size()) + " argumento(s) y le diste " + std::to_string(n));
            e.id = f->second;
            return;
        }
        // v2: los nombres de otros lenguajes que significan lo mismo (si el programa no define uno igual)
        static const std::map<std::string, std::string> SINONIMOS = {
            {"isprime", "is_prime"}, {"isPrime", "is_prime"}, {"is_probable_prime", "is_prime"}, {"nextprime", "next_prime"},
            {"factorial", "fact"}, {"fibonacci", "fib"}, {"comb", "binom"}, {"binomial", "binom"}, {"choose", "binom"},
            {"modinv", "invmod"}, {"mod_inverse", "invmod"}, {"inverse", "invmod"}, {"modpow", "powmod"}, {"pow_mod", "powmod"},
            {"mod_pow", "powmod"}, {"phi", "totient"}, {"euler_phi", "totient"}, {"mu", "moebius"}, {"mobius", "moebius"},
            {"factors", "factor"}, {"factorize", "factor"}, {"prime_factors", "factor"}, {"length", "len"}, {"size", "len"},
            {"sorted", "sort"}, {"append", "push"}, {"reversed", "reverse"}, {"is_perfect_square", "is_square"},
            {"integer_sqrt", "isqrt"}, {"sqrtint", "isqrt"}, {"extend", "concat"}, {"array", "vec_zeros"}, {"Array", "vec_zeros"},
            {"zeros", "vec_zeros"}, {"str", "digits"}, {"String", "digits"}, {"to_string", "digits"}, {"toString", "digits"}, {"ToString", "digits"}, {"mcd", "gcd"}, {"mcm", "lcm"}, {"es_primo", "is_prime"}, {"siguiente_primo", "next_prime"},
            {"factorizar", "factor"}, {"divisores", "divisors"}, {"factorial_de", "fact"}, {"potmod", "powmod"}, {"raiz", "isqrt"},
            {"largo", "len"}, {"longitud", "len"}, {"suma", "sum"}, {"producto", "prod"}, {"ordenar", "sort"}, {"cifras", "digits"},
            {"agregar", "push"}, {"anadir", "push"}, {"invertir", "reverse"}, {"absoluto", "abs"}, {"minimo", "min"}, {"maximo", "max"}};
        if (e.nombre == "pow" && n == 3) e.nombre = "powmod";  // pow(a, e, m) de Python
        else if (const auto s = SINONIMOS.find(e.nombre); s != SINONIMOS.end()) e.nombre = s->second;
        // int(x), BigInt(x), Number(x)…: con enteros exactos no cambian nada
        static const std::set<std::string> IDENTIDAD = {"int", "BigInt", "Number", "BigInteger", "Integer", "i64", "u64", "i128", "u128", "long", "mpz",
                                                        "ord", "parseInt", "Int"};
        if (IDENTIDAD.count(e.nombre) && n == 1) {
            std::unique_ptr<Expr> h = std::move(e.h[0]);
            e = std::move(*h);
            return;
        }
        for (int k = 0; k < nxr::N_NATIVAS; ++k)
            if (e.nombre == nxr::NATIVAS[k].nombre) {
                const auto& N = nxr::NATIVAS[k];
                if (n < N.min || (N.max >= 0 && n > N.max)) error(e.p, "uso: " + std::string(N.firma));
                e.k = E_NATIVA, e.id = k;
                return;
            }
        static const std::map<std::string, std::string> ALIAS = {
            {"sqrt", "isqrt(n) (raíz entera)"}, {"floor", "/ (ya redondea hacia abajo)"}, {"divmod", "a / b y a % b"},
            {"println", "print(…)"}, {"assert", "assert_exact(a, b)"}, {"list", "[] o vec_zeros(n)"},
            {"factorint", "factor(n) (un vector con los primos repetidos)"}, {"primerange", "for p in range(a, b) { if (is_prime(p)) { … } }"}};
        std::string msg = "no existe la función «" + e.nombre + "»";
        if (const auto a = ALIAS.find(e.nombre); a != ALIAS.end()) msg += ": usa " + a->second;
        else {
            std::vector<std::string> parecidas;
            for (const auto& [nom, i] : fn_idx)
                if (distancia(nom, e.nombre) <= 2) parecidas.push_back(nom);
            for (const auto& N : nxr::NATIVAS)
                if (distancia(N.nombre, e.nombre) <= 2) parecidas.push_back(N.firma);
            if (!parecidas.empty()) {
                msg += "; ¿querías decir";
                for (size_t k = 0; k < parecidas.size() && k < 3; ++k) msg += (k ? ", " : " ") + parecidas[k];
                msg += "?";
            }
        }
        error(e.p, msg);
    }
    void resolver(std::vector<std::unique_ptr<Stmt>>& v) {
        for (auto& s : v) {
            if (s->e) resolver(*s->e);
            if (s->e2) resolver(*s->e2);
            for (auto& x : s->idx) resolver(*x);
            for (auto& [c, x] : s->partes)
                if (x) resolver(*x);
            resolver(s->a), resolver(s->b), resolver(s->c);
            // v = push(v, x): se añade en su sitio (mismo resultado, sin copiar el vector)
            if (s->k == S_ASIG && s->e->k == E_NATIVA && s->e->id == nxr::N_PUSH && s->e->h[0]->k == E_VAR && s->e->h[0]->slot == s->slot)
                s->k = S_PUSH;
        }
    }
};

inline std::string sin_cr(const std::string& s) {
    std::string r;
    r.reserve(s.size());
    size_t i = (s.size() >= 3 && s.compare(0, 3, "\xEF\xBB\xBF") == 0) ? 3 : 0;
    for (; i < s.size(); ++i)
        if (s[i] != '\r') r += s[i];
    return r;
}
// docs/104 §8: con el modelo real, en cuanto vio la sintaxis acertó; casi nunca la pedía. Va con cada error de escritura.
const char* const CHULETA =
    "Así se escribe NEXLANG: let x = 5; x += 1; if (a < b) { … } else { … }  while (c) { … }  for i in range(1, 11) { … }  "
    "for x in v { … }  break; continue;  fn f(a, b) { return a * b; }  let v = [1, 2]; v.push(3); v[0]; len(v)  "
    "print(\"x =\", x);  / y % son enteras, ** es potencia, and or not.  Biblioteca: is_prime next_prime factor gcd powmod "
    "isqrt fact fib binom digits sum sort range.\n";
inline bool compilar(const std::string& fuente, Programa& P, std::string& err) {
    try {
        Analizador A(fuente, P);
        A.programa();
        return true;
    } catch (const nxr::Fallo& f) {
        err = nxr::informe_error(fuente, f.pos, f.texto) + CHULETA + "(el programa no se ejecutó: corrige eso primero)";
        return false;
    }
}

// ----------------------------------------------------------------------------- prefijo viable (docs/104 §8.5, propuesta 1)
// Lo que el modelo lleva escrito de un programa, ¿puede todavía acabar en un programa bien escrito?
//   0 = no: ninguna continuación lo arregla (el motor no deja escribir ese token)
//   1 = sí, falta algo
//   2 = ya es un programa entero que compila (aquí puede cerrarse el valor)
// Dos ideas, las dos exactas:
//   · la última pieza léxica, si toca el final y aún puede crecer o cambiar de clase (un nombre, «let» que puede ser
//     «letra», un número, «=» que puede ser «==», una cadena o un /* sin cerrar, medio carácter UTF-8), se quita:
//     lo que queda delante ya no cambia escriba lo que escriba después;
//   · se analiza sólo la forma (las funciones pueden definirse más abajo: sin resolver las llamadas). Si el análisis
//     falla sin haber mirado el final, el error está en lo ya escrito y nada lo arregla; si lo miró, depende de lo
//     que falta. Así no hace falta una gramática aparte: es el mismo analizador del conector, sin copias que se separen.
inline size_t corte_estable(std::string_view s) {
    const size_t n = s.size();
    auto latina = [&](size_t k) {  // letra con tilde o ñ (como en el léxico); «0xC3» al final es medio carácter
        if (static_cast<unsigned char>(s[k]) != 0xC3) return false;
        if (k + 1 >= n) return true;
        const unsigned char b = static_cast<unsigned char>(s[k + 1]);
        return b >= 0x80 && b <= 0xBF && b != 0x97 && b != 0xB7;
    };
    auto de_nombre = [&](size_t k) {
        const unsigned char c = static_cast<unsigned char>(s[k]);
        return std::isalnum(c) || c == '_' || latina(k) || (c >= 0x80 && c <= 0xBF && k > 0 && latina(k - 1));
    };
    auto de_operador = [](char c) { return std::strchr(".+-*/=!<>&|%:^", c) != nullptr && c != '\0'; };
    size_t i = 0;
    while (i < n) {
        const char c = s[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            ++i;
            continue;
        }
        if (c == '#' || s.compare(i, 2, "//") == 0) {  // hasta el fin de línea; si no lo hay, lo que siga es comentario
            while (i < n && s[i] != '\n') ++i;
            continue;
        }
        if (s.compare(i, 2, "/*") == 0) {
            const size_t f = s.find("*/", i + 2);
            if (f == std::string_view::npos) return i;
            i = f + 2;
            continue;
        }
        if (c == '"') {
            size_t j = i + 1;
            while (j < n && s[j] != '"' && s[j] != '\n') j += (s[j] == '\\') ? 2 : 1;
            if (j >= n) return i;
            i = j + 1;  // con «\n» dentro el léxico ya da el error: no depende de lo que siga
            continue;
        }
        if (c == '\'') {
            if (i + 2 < n) {
                i += 3;  // '5' u otra cosa que el léxico rechaza igual
                continue;
            }
            return i;
        }
        if (de_nombre(i)) {
            size_t j = i;
            while (j < n && de_nombre(j)) ++j;
            if (j >= n) return i;
            i = j;
            continue;
        }
        if (de_operador(c)) {
            size_t j = i;
            while (j < n && de_operador(s[j])) ++j;
            if (j >= n) return i;
            i = j;
            continue;
        }
        const unsigned char u = static_cast<unsigned char>(c);
        const size_t largo = u < 0x80 ? 1 : u >= 0xF0 ? 4 : u >= 0xE0 ? 3 : u >= 0xC0 ? 2 : 1;
        if (i + largo > n) return i;  // medio carácter
        i += largo;
    }
    return n;
}

inline int prefijo_viable(std::string_view escrito) {
    const std::string s = sin_cr(std::string(escrito));
    const size_t c = corte_estable(s);
    {
        Programa P;
        std::vector<Tok> piezas;
        try {
            piezas = lexico(s.substr(0, c));
        } catch (const nxr::Fallo&) {
            return 0;  // lo cortado no puede crecer: el error del léxico ya está escrito
        }
        Analizador A(std::move(piezas), P);
        A.solo_forma = true;
        try {
            A.programa();
        } catch (const nxr::Fallo&) {
            return A.mira_fin ? 1 : 0;
        }
    }
    Programa P;
    std::string err;
    return compilar(s, P, err) ? 2 : 1;
}

}  // namespace nx
