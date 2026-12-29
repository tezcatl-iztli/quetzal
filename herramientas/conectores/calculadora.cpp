// Nex Gen (Claude) — herramientas/conectores/calculadora.cpp  (docs/94 C1: conector de ejemplo SIN efectos)
// Aritmética EXACTA con fracciones de enteros de cualquier tamaño (hasta 4000 cifras): + − × / ^ y paréntesis.
// El modelo no sabe calcular bien (multiplica cifras a ojo); esto sí. Sin red, sin archivos: sólo calcula.
//   evaluar(expresion, decimales?) → «7/3» o «7/3 ≈ 2.3333333333» (decimales: 0…200, redondeo al más cercano)
// Compilar: g++ -std=c++20 -O2 -static herramientas/conectores/calculadora.cpp -o build/conectores/calculadora.exe
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "mcp_servidor.hpp"

// ---- enteros grandes: signo y magnitud en base 10⁴ (cifras de menor a mayor)
struct Entero {
    bool neg = false;
    std::vector<int> d;  // vacío = 0
    static constexpr int B = 10000;
    void normal() {
        while (!d.empty() && d.back() == 0) d.pop_back();
        if (d.empty()) neg = false;
    }
    bool cero() const { return d.empty(); }
    static Entero de(long long x) {
        Entero r;
        r.neg = x < 0;
        unsigned long long u = x < 0 ? 0ull - static_cast<unsigned long long>(x) : static_cast<unsigned long long>(x);
        while (u) r.d.push_back(static_cast<int>(u % B)), u /= B;
        return r;
    }
    static Entero de_cifras(const std::string& s) {  // sólo dígitos
        Entero r;
        for (int i = static_cast<int>(s.size()); i > 0; i -= 4) {
            const int a = std::max(0, i - 4);
            r.d.push_back(std::stoi(s.substr(static_cast<size_t>(a), static_cast<size_t>(i - a))));
        }
        r.normal();
        return r;
    }
    size_t cifras() const { return d.empty() ? 1 : (d.size() - 1) * 4 + std::to_string(d.back()).size(); }
    std::string texto() const {
        if (d.empty()) return "0";
        std::string s = (neg ? "-" : "") + std::to_string(d.back());
        for (int i = static_cast<int>(d.size()) - 2; i >= 0; --i) {
            const std::string t = std::to_string(d[static_cast<size_t>(i)]);
            s += std::string(4 - t.size(), '0') + t;
        }
        return s;
    }
};
static int cmp_abs(const Entero& a, const Entero& b) {
    if (a.d.size() != b.d.size()) return a.d.size() < b.d.size() ? -1 : 1;
    for (int i = static_cast<int>(a.d.size()) - 1; i >= 0; --i)
        if (a.d[static_cast<size_t>(i)] != b.d[static_cast<size_t>(i)]) return a.d[static_cast<size_t>(i)] < b.d[static_cast<size_t>(i)] ? -1 : 1;
    return 0;
}
static Entero suma_abs(const Entero& a, const Entero& b) {
    Entero r;
    int c = 0;
    for (size_t i = 0; i < std::max(a.d.size(), b.d.size()) || c; ++i) {
        const int s = (i < a.d.size() ? a.d[i] : 0) + (i < b.d.size() ? b.d[i] : 0) + c;
        r.d.push_back(s % Entero::B), c = s / Entero::B;
    }
    r.normal();
    return r;
}
static Entero resta_abs(const Entero& a, const Entero& b) {  // |a| ≥ |b|
    Entero r;
    int c = 0;
    for (size_t i = 0; i < a.d.size(); ++i) {
        int s = a.d[i] - (i < b.d.size() ? b.d[i] : 0) - c;
        c = s < 0, s += c ? Entero::B : 0;
        r.d.push_back(s);
    }
    r.normal();
    return r;
}
static Entero operator+(const Entero& a, const Entero& b) {
    if (a.neg == b.neg) { Entero r = suma_abs(a, b); r.neg = a.neg && !r.cero(); return r; }
    const int c = cmp_abs(a, b);
    if (c == 0) return {};
    Entero r = c > 0 ? resta_abs(a, b) : resta_abs(b, a);
    r.neg = c > 0 ? a.neg : b.neg;
    r.normal();
    return r;
}
static Entero operator-(const Entero& a) { Entero r = a; if (!r.cero()) r.neg = !r.neg; return r; }
static Entero operator-(const Entero& a, const Entero& b) { return a + (-b); }
static Entero operator*(const Entero& a, const Entero& b) {
    if (a.cero() || b.cero()) return {};
    std::vector<long long> t(a.d.size() + b.d.size() + 1, 0);
    for (size_t i = 0; i < a.d.size(); ++i)
        for (size_t j = 0; j < b.d.size(); ++j) t[i + j] += static_cast<long long>(a.d[i]) * b.d[j];
    Entero r;
    long long c = 0;
    for (size_t i = 0; i < t.size(); ++i) {
        const long long s = t[i] + c;
        r.d.push_back(static_cast<int>(s % Entero::B)), c = s / Entero::B;
    }
    while (c) r.d.push_back(static_cast<int>(c % Entero::B)), c /= Entero::B;
    r.neg = a.neg != b.neg;
    r.normal();
    return r;
}
static Entero por_corto(const Entero& a, int k) { return a * Entero::de(k); }
// división entera truncada de magnitudes: q = |a| / |b|, r = |a| mod |b| (cifra a cifra, con búsqueda binaria)
static void divmod_abs(const Entero& a, const Entero& b, Entero& q, Entero& r) {
    q = {}, r = {};
    Entero bb = b;
    bb.neg = false;
    q.d.assign(a.d.size(), 0);
    for (int i = static_cast<int>(a.d.size()) - 1; i >= 0; --i) {
        r.d.insert(r.d.begin(), a.d[static_cast<size_t>(i)]);
        r.normal();
        int lo = 0, hi = Entero::B - 1;
        while (lo < hi) {
            const int m = (lo + hi + 1) / 2;
            if (cmp_abs(por_corto(bb, m), r) <= 0) lo = m;
            else hi = m - 1;
        }
        if (lo) r = resta_abs(r, por_corto(bb, lo));
        q.d[static_cast<size_t>(i)] = lo;
    }
    q.normal(), r.normal();
}
static Entero mcd(Entero a, Entero b) {
    a.neg = b.neg = false;
    while (!b.cero()) {
        Entero q, r;
        divmod_abs(a, b, q, r);
        a = b, b = r;
    }
    return a;
}

// ---- fracciones siempre reducidas, denominador > 0
struct Fraccion {
    Entero n, d = Entero::de(1);
    void reducir() {
        if (d.cero()) throw std::runtime_error("división entre cero");
        if (d.neg) n = -n, d = -d;
        const Entero g = mcd(n, d);
        if (!(g.d.size() == 1 && g.d[0] == 1) && !g.cero()) {
            Entero q, r;
            divmod_abs(n, g, q, r);
            q.neg = n.neg && !q.cero();
            n = q;
            divmod_abs(d, g, q, r);
            d = q;
        }
        if (n.cifras() > 4000 || d.cifras() > 4000) throw std::runtime_error("el resultado pasa de 4000 cifras");
    }
};
static Fraccion operator+(const Fraccion& a, const Fraccion& b) { Fraccion r{a.n * b.d + b.n * a.d, a.d * b.d}; r.reducir(); return r; }
static Fraccion operator-(const Fraccion& a, const Fraccion& b) { Fraccion r{a.n * b.d - b.n * a.d, a.d * b.d}; r.reducir(); return r; }
static Fraccion operator*(const Fraccion& a, const Fraccion& b) { Fraccion r{a.n * b.n, a.d * b.d}; r.reducir(); return r; }
static Fraccion operator/(const Fraccion& a, const Fraccion& b) {
    if (b.n.cero()) throw std::runtime_error("división entre cero");
    Fraccion r{a.n * b.d, a.d * b.n};
    r.reducir();
    return r;
}
static Fraccion potencia(Fraccion a, const Fraccion& e) {
    if (!(e.d.d.size() == 1 && e.d.d[0] == 1)) throw std::runtime_error("el exponente debe ser entero");
    if (e.n.d.size() > 1 || (e.n.cero() ? 0 : e.n.d[0]) > 10000) throw std::runtime_error("exponente demasiado grande (|e| ≤ 10000)");
    int k = e.n.cero() ? 0 : e.n.d[0];
    const bool inv = e.n.neg;
    Fraccion r{Entero::de(1), Entero::de(1)};
    while (k) {
        if (k & 1) r = r * a;
        k >>= 1;
        if (k) a = a * a;
    }
    return inv ? Fraccion{Entero::de(1), Entero::de(1)} / r : r;
}

// ---- análisis: expr = term (± term)*; term = pot (×/÷ pot)*; pot = unario (^ pot)?; unario = −unario | prim
struct Analizador {
    std::string s;
    size_t i = 0;
    void esp() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i; }
    bool ve(const std::string& t) {
        esp();
        if (s.compare(i, t.size(), t) == 0) { i += t.size(); return true; }
        return false;
    }
    Fraccion expr() {
        Fraccion a = term();
        for (;;) {
            if (ve("+")) a = a + term();
            else if (ve("-") || ve("\xE2\x88\x92")) a = a - term();  // − (U+2212)
            else return a;
        }
    }
    Fraccion term() {
        Fraccion a = pot();
        for (;;) {
            if (ve("*") || ve("\xC3\x97") || ve("\xC2\xB7")) a = a * pot();  // × ·
            else if (ve("/") || ve("\xC3\xB7") || ve(":")) a = a / pot();   // ÷ :
            else return a;
        }
    }
    Fraccion pot() {
        Fraccion a = unario();
        if (ve("^") || ve("**")) return potencia(a, pot());
        return a;
    }
    Fraccion unario() {
        if (ve("-") || ve("\xE2\x88\x92")) { Fraccion a = unario(); a.n = -a.n; return a; }
        if (ve("+")) return unario();
        return prim();
    }
    Fraccion prim() {
        if (ve("(")) {
            Fraccion a = expr();
            if (!ve(")")) throw std::runtime_error("falta «)» en la posición " + std::to_string(i + 1));
            return a;
        }
        esp();
        std::string ent, dec;
        while (i < s.size() && (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '_')) { if (s[i] != '_') ent += s[i]; ++i; }
        if (i < s.size() && (s[i] == '.' || s[i] == ',') && i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 1]))) {
            ++i;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) dec += s[i++];
        }
        if (ent.empty() && dec.empty()) throw std::runtime_error("se esperaba un número en la posición " + std::to_string(i + 1));
        if (ent.size() + dec.size() > 4000) throw std::runtime_error("número de más de 4000 cifras");
        Fraccion f{Entero::de_cifras((ent.empty() ? "0" : ent) + dec), Entero::de_cifras("1" + std::string(dec.size(), '0'))};
        f.reducir();
        return f;
    }
};

static std::string texto(const Fraccion& f) {
    return f.d.d.size() == 1 && f.d.d[0] == 1 ? f.n.texto() : f.n.texto() + "/" + f.d.texto();
}
// redondeo al más cercano (empates lejos de cero) con k decimales
static std::string decimal(const Fraccion& f, int k) {
    Entero esc = Entero::de(1);
    for (int i = 0; i < k; ++i) esc = por_corto(esc, 10);
    Entero num = f.n * esc;
    num.neg = false;
    Entero q, r;
    divmod_abs(num, f.d, q, r);
    if (cmp_abs(por_corto(r, 2), f.d) >= 0) q = q + Entero::de(1);
    std::string s = q.texto();
    if (k > 0) {
        if (s.size() <= static_cast<size_t>(k)) s = std::string(static_cast<size_t>(k) + 1 - s.size(), '0') + s;
        s.insert(s.size() - static_cast<size_t>(k), ".");
    }
    return (f.n.neg && !(q.cero()) ? "-" : "") + s;
}

// docs/96 §6 (prueba con el modelo real): una fracción sola se leía mal («819/2» → «1170»). Sin «decimales», si no es
// entera se añade su valor: exacto si el decimal termina (denominador 2^a·5^b, hasta 60 cifras); si no, ≈ con 10.
static std::string valor_decimal(const Fraccion& f) {
    Entero d = f.d, q, r;
    int a = 0, b = 0;
    for (;;) { divmod_abs(d, Entero::de(2), q, r); if (!r.cero()) break; d = q, ++a; }
    for (;;) { divmod_abs(d, Entero::de(5), q, r); if (!r.cero()) break; d = q, ++b; }
    const bool termina = d.d.size() == 1 && d.d[0] == 1;
    const int k = std::max(a, b);
    if (termina && k <= 60) return " = " + decimal(f, k);
    return " \xE2\x89\x88 " + decimal(f, 10);  // ≈
}

int main() {
    mcp::Herramienta ev;
    ev.nombre = "evaluar";
    ev.descripcion = "Calcula exactamente una expresión aritmética con fracciones";
    ev.params = {{"expresion", "string", "por ejemplo (2/3 + 5^20) * 1.5", true, {}}, {"decimales", "integer", "si se da, añade el valor decimal redondeado", false, {}}};
    ev.hacer = [](const ng::json::Valor& a, bool& error) -> std::string {
        try {
            Analizador A{mcp::arg(a, "expresion")};
            if (A.s.size() > 2000) throw std::runtime_error("expresión de más de 2000 bytes");
            const Fraccion f = A.expr();
            A.esp();
            if (A.i != A.s.size()) throw std::runtime_error("sobra texto en la posición " + std::to_string(A.i + 1) + ": «" + A.s.substr(A.i, 20) + "»");
            std::string r = texto(f);
            const std::string dk = mcp::arg(a, "decimales");
            if (!dk.empty()) {
                const int k = std::stoi(dk);
                if (k < 0 || k > 200) throw std::runtime_error("decimales: de 0 a 200");
                r += " \xE2\x89\x88 " + decimal(f, k);  // ≈
            } else if (!(f.d.d.size() == 1 && f.d.d[0] == 1))
                r += valor_decimal(f);
            return r;
        } catch (const std::exception& e) {
            error = true;
            return std::string("no se pudo calcular: ") + e.what();
        }
    };
    return mcp::servir("calculadora", "2", {ev});
}
