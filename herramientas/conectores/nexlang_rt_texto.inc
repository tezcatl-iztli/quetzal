R"NXRT(// Nex Gen (Claude) — herramientas/conectores/nexlang_rt.hpp  (docs/104)
// El motor de NEXLANG: enteros de cualquier tamaño, vectores con copia al escribir, teoría de números y la cuenta de
// trabajo. Lo usan igual el intérprete (nexlang.exe, herramienta «ejecutar») y los programas traducidos a C++ (herramienta
// «traducir»): los dos dan la misma salida, letra por letra, con el mismo trabajo contado.
// Reglas para que sea así:
//   · nada de lo que se cobra depende de la biblioteca estándar (ni std::sort ni flotantes): las cuentas son nuestras;
//   · los valores se pasan por valor y se mueven, así las cuentas de referencias (copia al escribir) coinciden;
//   · todo error es un nxr::Fallo con su línea y columna; no hay comportamiento indefinido.
// Compilar un programa traducido: g++ -std=c++20 -O2 -Wl,--stack,268435456 programa.cpp -o programa.exe
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace nxr {

struct Pos {
    int linea = 0, col = 0;
};
struct Fallo {
    Pos pos;
    std::string texto;
};

// ----------------------------------------------------------------------------- límites
inline constexpr uint64_t TOPE_BITS = uint64_t(1) << 20;        // 1 048 576 bits ≈ 315 652 cifras
inline constexpr uint64_t TOPE_ELEMENTOS = uint64_t(1) << 20;   // largo de un vector
inline constexpr uint64_t TOPE_MEMORIA = uint64_t(384) << 20;   // bytes vivos de números y vectores
inline constexpr int TOPE_PROFUNDIDAD = 2000;                   // llamadas anidadas
inline constexpr uint32_t TOPE_ANIDADO = 64;                    // vectores dentro de vectores
inline constexpr size_t TOPE_SALIDA = 16000;                    // bytes que escribe el programa
// unidades de trabajo: ≈ 1 por producto de cifras de 32 bits; en el 7320U, ≈ 2 ns cada una (docs/104 §3)
inline constexpr uint64_t TRABAJO_TOPE = 3000000000ull;
inline constexpr uint64_t C_PASO = 120, C_LLAMADA = 200, C_OP = 18;

struct Estado {
    uint64_t trabajo = 0, tope = TRABAJO_TOPE, memoria = 0;
    int profundidad = 0;
    Pos pos;
    std::string salida;
    bool recortada = false;
};
inline Estado g;

inline std::string miles(uint64_t v) {
    std::string s = std::to_string(v), r;
    for (size_t i = 0; i < s.size(); ++i) {
        if (i && (s.size() - i) % 3 == 0) r += ' ';
        r += s[i];
    }
    return r;
}
[[noreturn]] inline void fallar(std::string t) { throw Fallo{g.pos, std::move(t)}; }
inline void cargar(uint64_t u) {
    g.trabajo += u;
    if (g.trabajo > g.tope) fallar("se acabó el presupuesto de trabajo (" + miles(g.tope) + " unidades): el programa hace demasiadas cuentas o no termina");
}

// cuenta los bytes vivos de números y vectores; pasa del tope → error claro, no una caída
template <class T>
struct Asignador {
    using value_type = T;
    Asignador() = default;
    template <class U>
    Asignador(const Asignador<U>&) {}
    T* allocate(size_t n) {
        const uint64_t b = uint64_t(n) * sizeof(T);
        if (b > TOPE_MEMORIA || g.memoria + b > TOPE_MEMORIA) fallar("se acabó la memoria del programa (" + miles(TOPE_MEMORIA >> 20) + " MB)");
        T* p = static_cast<T*>(::operator new(static_cast<size_t>(b)));
        g.memoria += b;
        return p;
    }
    void deallocate(T* p, size_t n) noexcept {
        g.memoria -= uint64_t(n) * sizeof(T);
        ::operator delete(p);
    }
    template <class U>
    bool operator==(const Asignador<U>&) const { return true; }
};

// ----------------------------------------------------------------------------- enteros
using Mag = std::vector<uint32_t, Asignador<uint32_t>>;  // magnitud en base 2^32, la cifra baja primero, sin ceros arriba

// Si m está vacío el valor es s; si no, |valor| = m (no cabe en int64) y neg es el signo.
struct Entero {
    int64_t s = 0;
    bool neg = false;
    Mag m;
    Entero() = default;
    Entero(int64_t v) : s(v) {}
    bool chico() const { return m.empty(); }
};

inline void recortar(Mag& a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}
inline uint64_t uabs(int64_t v) { return v < 0 ? uint64_t(0) - static_cast<uint64_t>(v) : static_cast<uint64_t>(v); }
inline Mag mag_u64(uint64_t v) {
    Mag r;
    if (v) {
        r.push_back(static_cast<uint32_t>(v));
        if (v >> 32) r.push_back(static_cast<uint32_t>(v >> 32));
    }
    return r;
}
inline Mag magnitud(const Entero& x) { return x.chico() ? mag_u64(uabs(x.s)) : x.m; }
inline bool es_neg(const Entero& x) { return x.chico() ? x.s < 0 : x.neg; }
inline bool es_cero(const Entero& x) { return x.chico() && x.s == 0; }
inline Entero de_mag(Mag a, bool neg) {
    recortar(a);
    if (a.size() <= 2) {
        const uint64_t v = a.empty() ? 0 : (a[0] | (a.size() > 1 ? uint64_t(a[1]) << 32 : 0));
        if (!neg && v <= uint64_t(INT64_MAX)) return Entero(static_cast<int64_t>(v));
        if (neg && v <= uint64_t(INT64_MAX) + 1) return Entero(static_cast<int64_t>(uint64_t(0) - v));
    }
    Entero r;
    r.neg = neg;
    r.m = std::move(a);
    return r;
}
inline uint64_t bits_mag(const Mag& a) { return a.empty() ? 0 : (a.size() - 1) * 32 + (32 - __builtin_clz(a.back())); }
inline uint64_t bits(const Entero& x) {
    if (x.chico()) {
        const uint64_t v = uabs(x.s);
        return v ? 64 - __builtin_clzll(v) : 0;
    }
    return bits_mag(x.m);
}
// el bit i de |x|
inline bool bit(const Entero& x, uint64_t i) {
    if (x.chico()) return i < 64 && ((uabs(x.s) >> i) & 1);
    return i / 32 < x.m.size() && ((x.m[i / 32] >> (i % 32)) & 1);
}
// |x| sin copiar: los chicos van en dos cifras locales
struct Vista {
    const uint32_t* p;
    size_t n;
    uint32_t b[2];
    explicit Vista(const Entero& x) {
        if (x.chico()) {
            const uint64_t v = uabs(x.s);
            b[0] = static_cast<uint32_t>(v), b[1] = static_cast<uint32_t>(v >> 32);
            n = v ? ((v >> 32) ? 2 : 1) : 0;
            p = b;
        } else
            p = x.m.data(), n = x.m.size();
    }
    Vista(const Vista&) = delete;
    Vista& operator=(const Vista&) = delete;
};
inline int cmp_r(const uint32_t* a, size_t na, const uint32_t* b, size_t nb) {
    if (na != nb) return na < nb ? -1 : 1;
    for (size_t i = na; i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}
inline int cmp_mag(const Mag& a, const Mag& b) { return cmp_r(a.data(), a.size(), b.data(), b.size()); }
inline Mag sumar_r(const uint32_t* a, size_t na, const uint32_t* b, size_t nb) {
    if (na < nb) std::swap(a, b), std::swap(na, nb);
    cargar(na + 1);
    Mag r(na + 1, 0);
    uint64_t c = 0;
    size_t i = 0;
    for (; i < nb; ++i) c += uint64_t(a[i]) + b[i], r[i] = static_cast<uint32_t>(c), c >>= 32;
    for (; i < na; ++i) c += a[i], r[i] = static_cast<uint32_t>(c), c >>= 32;
    r[na] = static_cast<uint32_t>(c);
    recortar(r);
    return r;
}
inline Mag sumar_mag(const Mag& a, const Mag& b) { return sumar_r(a.data(), a.size(), b.data(), b.size()); }
// a ≥ b
inline Mag restar_r(const uint32_t* a, size_t na, const uint32_t* b, size_t nb) {
    cargar(na + 1);
    Mag r(na, 0);
    int64_t pr = 0;
    for (size_t i = 0; i < na; ++i) {
        const int64_t d = int64_t(a[i]) - (i < nb ? int64_t(b[i]) : 0) - pr;
        pr = d < 0;
        r[i] = static_cast<uint32_t>(d + (pr ? (int64_t(1) << 32) : 0));
    }
    recortar(r);
    return r;
}
inline Mag restar_mag(const Mag& a, const Mag& b) { return restar_r(a.data(), a.size(), b.data(), b.size()); }
// r += x · 2^(32·desp)
inline void sumar_en(Mag& r, const Mag& x, size_t desp) {
    cargar(x.size() + 1);
    if (r.size() < x.size() + desp + 1) r.resize(x.size() + desp + 1, 0);
    uint64_t c = 0;
    size_t i = 0;
    for (; i < x.size(); ++i) c += uint64_t(r[i + desp]) + x[i], r[i + desp] = static_cast<uint32_t>(c), c >>= 32;
    for (size_t k = i + desp; c; ++k) {
        if (k == r.size()) r.push_back(0);
        c += r[k], r[k] = static_cast<uint32_t>(c), c >>= 32;
    }
    recortar(r);
}
// r (na+nb cifras en cero) = a·b, a la escolar
inline void mul_escolar(const uint32_t* a, size_t na, const uint32_t* b, size_t nb, uint32_t* r) {
    cargar(uint64_t(na) * nb + 1);
    for (size_t i = 0; i < na; ++i) {
        const uint64_t ai = a[i];
        uint64_t c = 0;
        for (size_t j = 0; j < nb; ++j) c += ai * b[j] + r[i + j], r[i + j] = static_cast<uint32_t>(c), c >>= 32;
        r[i + nb] = static_cast<uint32_t>(c);
    }
}
inline Mag desde(const uint32_t* p, size_t n) {
    Mag r(p, p + n);
    recortar(r);
    return r;
}
inline constexpr size_t KARATSUBA = 40;
// Karatsuba (Карацуба 1962): tres productos de la mitad en vez de cuatro → n^1,585
inline Mag mul_rango(const uint32_t* a, size_t na, const uint32_t* b, size_t nb) {
    while (na && a[na - 1] == 0) --na;
    while (nb && b[nb - 1] == 0) --nb;
    if (!na || !nb) return Mag();
    if (na < nb) std::swap(a, b), std::swap(na, nb);
    if (nb < KARATSUBA) {
        Mag r(na + nb, 0);
        mul_escolar(a, na, b, nb, r.data());
        recortar(r);
        return r;
    }
    const size_t h = (na + 1) / 2;
    if (nb <= h) {
        Mag r = mul_rango(a, h, b, nb);
        sumar_en(r, mul_rango(a + h, na - h, b, nb), h);
        return r;
    }
    Mag z0 = mul_rango(a, h, b, h);
    Mag z2 = mul_rango(a + h, na - h, b + h, nb - h);
    const Mag sa = sumar_mag(desde(a, h), desde(a + h, na - h));
    const Mag sb = sumar_mag(desde(b, h), desde(b + h, nb - h));
    Mag z1 = mul_rango(sa.data(), sa.size(), sb.data(), sb.size());
    z1 = restar_mag(restar_mag(z1, z0), z2);
    Mag r = std::move(z0);
    sumar_en(r, z1, h);
    sumar_en(r, z2, 2 * h);
    return r;
}
inline Mag mul_mag(const Mag& a, const Mag& b) { return mul_rango(a.data(), a.size(), b.data(), b.size()); }
// a /= d; devuelve el resto
inline uint32_t dividir_corto(Mag& a, uint32_t d) {
    cargar(a.size() + 1);
    uint64_t r = 0;
    for (size_t i = a.size(); i-- > 0;) {
        const uint64_t x = (r << 32) | a[i];
        a[i] = static_cast<uint32_t>(x / d);
        r = x % d;
    }
    recortar(a);
    return static_cast<uint32_t>(r);
}
inline uint32_t resto_corto(const Mag& a, uint32_t d) {
    cargar(a.size() + 1);
    uint64_t r = 0;
    for (size_t i = a.size(); i-- > 0;) r = ((r << 32) | a[i]) % d;
    return static_cast<uint32_t>(r);
}
// Knuth, TAOCP vol. 2, §4.3.1, algoritmo D (como en Hacker's Delight, divmnu)
inline void dividir_r(const uint32_t* a, size_t na, const uint32_t* b, size_t nb, Mag& q, Mag& r) {
    if (cmp_r(a, na, b, nb) < 0) {
        q.clear();
        r.assign(a, a + na);
        return;
    }
    if (nb == 1) {
        q.assign(a, a + na);
        r = mag_u64(dividir_corto(q, b[0]));
        return;
    }
    const size_t n = nb, m = na - n;
    cargar(uint64_t(m + 1) * n + na);
    const int s = __builtin_clz(b[nb - 1]);
    Mag v(n, 0), u(na + 1, 0);
    if (s) {
        for (size_t i = n - 1; i > 0; --i) v[i] = (b[i] << s) | (b[i - 1] >> (32 - s));
        v[0] = b[0] << s;
        u[na] = a[na - 1] >> (32 - s);
        for (size_t i = na - 1; i > 0; --i) u[i] = (a[i] << s) | (a[i - 1] >> (32 - s));
        u[0] = a[0] << s;
    } else {
        for (size_t i = 0; i < n; ++i) v[i] = b[i];
        for (size_t i = 0; i < na; ++i) u[i] = a[i];
    }
    q.assign(m + 1, 0);
    for (size_t j = m + 1; j-- > 0;) {
        const uint64_t num = (uint64_t(u[j + n]) << 32) | u[j + n - 1];
        uint64_t qh = num / v[n - 1], rh = num % v[n - 1];
        while ((qh >> 32) || qh * v[n - 2] > ((rh << 32) | u[j + n - 2])) {
            --qh;
            rh += v[n - 1];
            if (rh >> 32) break;
        }
        int64_t pr = 0;
        uint64_t c = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t p = qh * v[i] + c;
            c = p >> 32;
            const int64_t t = int64_t(u[i + j]) - pr - int64_t(p & 0xffffffffu);
            u[i + j] = static_cast<uint32_t>(t);
            pr = t < 0;
        }
        const int64_t t = int64_t(u[j + n]) - pr - int64_t(c);
        u[j + n] = static_cast<uint32_t>(t);
        if (t < 0) {
            --qh;
            uint64_t k = 0;
            for (size_t i = 0; i < n; ++i) k += uint64_t(u[i + j]) + v[i], u[i + j] = static_cast<uint32_t>(k), k >>= 32;
            u[j + n] = static_cast<uint32_t>(u[j + n] + k);
        }
        q[j] = static_cast<uint32_t>(qh);
    }
    recortar(q);
    r.assign(n, 0);
    if (s) {
        for (size_t i = 0; i + 1 < n; ++i) r[i] = (u[i] >> s) | (u[i + 1] << (32 - s));
        r[n - 1] = (u[n - 1] >> s) | (u[n] << (32 - s));
    } else
        for (size_t i = 0; i < n; ++i) r[i] = u[i];
    recortar(r);
}
inline void dividir_mag(const Mag& a, const Mag& b, Mag& q, Mag& r) { dividir_r(a.data(), a.size(), b.data(), b.size(), q, r); }
inline Mag desplazar_mag(const Mag& a, uint64_t k) {  // a >> k
    const size_t w = static_cast<size_t>(k / 32);
    const int s = static_cast<int>(k % 32);
    if (w >= a.size()) return Mag();
    cargar(a.size() - w + 1);
    Mag r(a.size() - w, 0);
    for (size_t i = 0; i < r.size(); ++i) {
        uint64_t x = a[i + w] >> s;
        if (s && i + w + 1 < a.size()) x |= uint64_t(a[i + w + 1]) << (32 - s);
        r[i] = static_cast<uint32_t>(x);
    }
    recortar(r);
    return r;
}
inline Mag subir_mag(const Mag& a, uint64_t k) {  // a << k
    if (a.empty()) return Mag();
    const size_t w = static_cast<size_t>(k / 32);
    const int s = static_cast<int>(k % 32);
    cargar(a.size() + w + 1);
    Mag r(a.size() + w + 1, 0);
    for (size_t i = 0; i < a.size(); ++i) {
        r[i + w] |= a[i] << s;
        if (s) r[i + w + 1] |= a[i] >> (32 - s);
    }
    recortar(r);
    return r;
}

inline Entero sumar_s(const Vista& A, bool na, const Vista& B, bool nb) {
    if (na == nb) return de_mag(sumar_r(A.p, A.n, B.p, B.n), na);
    const int c = cmp_r(A.p, A.n, B.p, B.n);
    if (c == 0) return Entero(0);
    return c > 0 ? de_mag(restar_r(A.p, A.n, B.p, B.n), na) : de_mag(restar_r(B.p, B.n, A.p, A.n), nb);
}
inline Entero sumar(const Entero& a, const Entero& b) {
    if (a.chico() && b.chico()) {
        int64_t r;
        if (!__builtin_add_overflow(a.s, b.s, &r)) return Entero(r);
    }
    const Vista A(a), B(b);
    return sumar_s(A, es_neg(a), B, es_neg(b));
}
inline Entero restar(const Entero& a, const Entero& b) {
    if (a.chico() && b.chico()) {
        int64_t r;
        if (!__builtin_sub_overflow(a.s, b.s, &r)) return Entero(r);
    }
    const Vista A(a), B(b);
    return sumar_s(A, es_neg(a), B, !es_neg(b));
}
inline Entero negar(const Entero& a) {
    if (a.chico() && a.s != INT64_MIN) return Entero(-a.s);
    return de_mag(magnitud(a), !es_neg(a));
}
inline Entero absoluto(const Entero& a) { return es_neg(a) ? negar(a) : a; }
inline Entero multiplicar(const Entero& a, const Entero& b) {
    if (a.chico() && b.chico()) {
        int64_t r;
        if (!__builtin_mul_overflow(a.s, b.s, &r)) return Entero(r);
    }
    const Vista A(a), B(b);
    return de_mag(mul_rango(A.p, A.n, B.p, B.n), es_neg(a) != es_neg(b));
}
inline int comparar(const Entero& a, const Entero& b) {
    if (a.chico() && b.chico()) return a.s < b.s ? -1 : (a.s > b.s ? 1 : 0);
    const bool na = es_neg(a), nb = es_neg(b);
    if (na != nb) return na ? -1 : 1;
    const Vista A(a), B(b);
    const int c = cmp_r(A.p, A.n, B.p, B.n);
    return na ? -c : c;
}
inline bool igual(const Entero& a, const Entero& b) { return comparar(a, b) == 0; }
// división entera hacia abajo (como en Python): a = b·q + r con r del signo de b; b ≠ 0
inline void dividir(const Entero& a, const Entero& b, Entero& q, Entero& r) {
    if (a.chico() && b.chico() && !(a.s == INT64_MIN && b.s == -1)) {
        int64_t qq = a.s / b.s, rr = a.s % b.s;
        if (rr != 0 && ((rr < 0) != (b.s < 0))) --qq, rr += b.s;
        q = Entero(qq), r = Entero(rr);
        return;
    }
    Mag Q, R;
    {
        const Vista A(a), B(b);
        dividir_r(A.p, A.n, B.p, B.n, Q, R);
    }
    const bool na = es_neg(a), nb = es_neg(b);
    Entero qt = de_mag(std::move(Q), na != nb), rt = de_mag(std::move(R), na);
    if (!es_cero(rt) && na != nb) qt = restar(qt, Entero(1)), rt = sumar(rt, b);
    q = std::move(qt), r = std::move(rt);
}
inline Entero modp(const Entero& a, const Entero& m) {  // m > 0 → [0, m)
    if (a.chico() && m.chico() && a.s >= 0 && a.s < m.s) return a;
    Entero q, r;
    dividir(a, m, q, r);
    return r;
}
inline Entero cociente(const Entero& a, const Entero& b) {
    Entero q, r;
    dividir(a, b, q, r);
    return q;
}
inline Entero desplazar(const Entero& a, uint64_t k) {  // |a| >> k, a ≥ 0
    if (a.chico()) return Entero(k >= 63 ? 0 : static_cast<int64_t>(uabs(a.s) >> k));
    return de_mag(desplazar_mag(a.m, k), false);
}
inline Entero potencia_de_dos(uint64_t k) { return de_mag(subir_mag(mag_u64(1), k), false); }
inline uint64_t ceros_finales(const Entero& a) {  // a ≠ 0
    if (a.chico()) return __builtin_ctzll(uabs(a.s));
    uint64_t z = 0;
    for (uint32_t x : a.m) {
        if (x) return z + __builtin_ctz(x);
        z += 32;
    }
    return z;
}
inline uint32_t bajo32(const Entero& a) { return a.chico() ? static_cast<uint32_t>(uabs(a.s)) : a.m[0]; }

inline std::string a_texto(const Entero& x) {
    if (x.chico()) return std::to_string(x.s);
    Mag t = x.m;
    std::vector<uint32_t> trozos;
    while (!t.empty()) trozos.push_back(dividir_corto(t, 1000000000u));
    std::string s = x.neg ? "-" : "";
    s += std::to_string(trozos.back());
    for (size_t i = trozos.size() - 1; i-- > 0;) {
        char b[16];
        std::snprintf(b, sizeof b, "%09u", trozos[i]);
        s += b;
    }
    return s;
}
inline Entero de_texto(const std::string& d) {  // [-]cifras
    size_t i = 0;
    const bool neg = !d.empty() && d[0] == '-';
    if (neg) i = 1;
    Entero r(0);
    while (i < d.size()) {
        const size_t k = d.size() - i < 9 ? d.size() - i : 9;
        int64_t trozo = 0, p = 1;
        for (size_t j = 0; j < k; ++j) trozo = trozo * 10 + (d[i + j] - '0'), p *= 10;
        r = sumar(multiplicar(r, Entero(p)), Entero(trozo));
        i += k;
    }
    return neg ? negar(r) : r;
}

// ----------------------------------------------------------------------------- valores
struct Valor;
using Vec = std::vector<Valor, Asignador<Valor>>;
struct Valor {
    Entero e;
    std::shared_ptr<Vec> v;  // si no es nulo, el valor es este vector
    uint32_t prof = 0;       // cuántos vectores anidados tiene (cota)
    Valor() = default;
    Valor(int64_t x) : e(x) {}
    Valor(Entero x) : e(std::move(x)) {}
    bool es_vec() const { return static_cast<bool>(v); }
};

inline std::string texto_entero(const Entero& x) {
    std::string s = a_texto(x);
    const size_t signo = s[0] == '-', cifras = s.size() - signo;
    if (cifras > 2000) return s.substr(0, 40 + signo) + "…" + s.substr(s.size() - 40) + " (" + miles(cifras) + " cifras)";
    return s;
}
inline void texto_valor(const Valor& x, std::string& o) {
    if (!x.es_vec()) {
        o += texto_entero(x.e);
        return;
    }
    o += "[";
    const Vec& V = *x.v;
    for (size_t i = 0; i < V.size(); ++i) {
        if (i == 300) {
            o += ", … (" + miles(V.size()) + " elementos)";
            break;
        }
        if (i) o += ", ";
        texto_valor(V[i], o);
    }
    o += "]";
}
inline std::string texto(const Valor& x) {
    std::string o;
    texto_valor(x, o);
    return o;
}
inline Entero comprobar(Entero x) {
    if (!x.chico() && bits_mag(x.m) > TOPE_BITS)
        fallar("el resultado tiene " + miles(bits_mag(x.m)) + " bits; el tope es " + miles(TOPE_BITS) + " bits (unas 315 000 cifras)");
    return x;
}
inline void comprobar_largo(uint64_t n) {
    if (n > TOPE_ELEMENTOS) fallar("un vector de " + miles(n) + " elementos pasa del tope de " + miles(TOPE_ELEMENTOS));
}
inline Valor de_vec(Vec&& v) {
    comprobar_largo(v.size());
    uint32_t p = 0;
    for (const Valor& x : v) p = x.prof > p ? x.prof : p;
    if (p + 1 > TOPE_ANIDADO) fallar("vectores anidados a más de " + std::to_string(TOPE_ANIDADO) + " niveles");
    Valor r;
    r.v = std::make_shared<Vec>(std::move(v));
    r.prof = p + 1;
    return r;
}
inline const Entero& ent(const Valor& x, const char* donde) {
    if (x.es_vec()) fallar(std::string(donde) + " necesita un entero y recibió un vector");
    return x.e;
}
inline const Vec& vec(const Valor& x, const char* donde) {
    if (!x.es_vec()) fallar(std::string(donde) + " necesita un vector y recibió el entero " + texto_entero(x.e));
    return *x.v;
}
inline int64_t chico(const Valor& x, const char* donde, int64_t lo, int64_t hi) {
    const Entero& e = ent(x, donde);
    if (!e.chico() || e.s < lo || e.s > hi) fallar(std::string(donde) + ": " + texto_entero(e) + " está fuera de " + std::to_string(lo) + " … " + std::to_string(hi));
    return e.s;
}
inline bool iguales(const Valor& a, const Valor& b) {
    cargar(1);
    if (a.es_vec() != b.es_vec()) return false;
    if (!a.es_vec()) return igual(a.e, b.e);
    if (a.v == b.v) return true;
    if (a.v->size() != b.v->size()) return false;
    for (size_t i = 0; i < a.v->size(); ++i)
        if (!iguales((*a.v)[i], (*b.v)[i])) return false;
    return true;
}

// ----------------------------------------------------------------------------- operaciones del lenguaje
enum Op : int { SUMA, RESTA, MUL, DIV, MOD, POT, IGUAL, DISTINTO, MENOR, MENOR_IGUAL, MAYOR, MAYOR_IGUAL };
inline const char* const NOMBRE_OP[] = {"«+»", "«-»", "«*»", "«/»", "«%»", "«**»", "«==»", "«!=»", "«<»", "«<=»", "«>»", "«>=»"};

inline void paso(Pos p) {
    g.pos = p;
    cargar(C_PASO);
}
struct Marco {
    explicit Marco(Pos p) {
        g.pos = p;
        cargar(C_LLAMADA);
        if (++g.profundidad > TOPE_PROFUNDIDAD) fallar("más de " + miles(TOPE_PROFUNDIDAD) + " llamadas anidadas (¿una recursión que no termina?)");
    }
    ~Marco() { --g.profundidad; }
    Marco(const Marco&) = delete;
    Marco& operator=(const Marco&) = delete;
};

inline Entero potencia(const Entero& x, const Entero& y) {
    if (es_neg(y)) {
        if (es_cero(x)) fallar("0 elevado a un exponente negativo: división entre cero");
        if (igual(absoluto(x), Entero(1))) return bit(y, 0) ? x : Entero(1);
        fallar("exponente negativo: el resultado no es entero (para un inverso módulo m usa powmod(a, -1, m))");
    }
    if (es_cero(y)) return Entero(1);
    const Entero ax = absoluto(x);
    if (comparar(ax, Entero(1)) <= 0) return (es_neg(x) && bit(y, 0)) ? x : ax;
    if (!y.chico() || uint64_t(y.s) > TOPE_BITS / (bits(x) - 1))
        fallar(texto_entero(x) + " ** " + texto_entero(y) + " tendría más de " + miles(TOPE_BITS) + " bits");
    Entero r(1);
    for (uint64_t i = bits(y); i-- > 0;) {
        r = multiplicar(r, r);
        if (bit(y, i)) r = multiplicar(r, x);
    }
    return comprobar(r);
}

inline Valor binop(int op, Valor a, Valor b, Pos p) {
    g.pos = p;
    cargar(C_OP);
    if (op == IGUAL) return Valor(int64_t(iguales(a, b)));
    if (op == DISTINTO) return Valor(int64_t(!iguales(a, b)));
    if (a.es_vec() || b.es_vec()) {
        // v2 (docs/104 §8), como las listas de Python: a + b une dos vectores; [x] * n y n * [x] repiten
        if (op == SUMA && a.es_vec() && b.es_vec()) {
            comprobar_largo(uint64_t(a.v->size()) + b.v->size());
            cargar(a.v->size() + b.v->size());
            Vec r;
            r.reserve(a.v->size() + b.v->size());
            r.insert(r.end(), a.v->begin(), a.v->end());
            r.insert(r.end(), b.v->begin(), b.v->end());
            return de_vec(std::move(r));
        }
        if (op == MUL && a.es_vec() != b.es_vec()) {
            const Valor& v = a.es_vec() ? a : b;
            const Entero& n = a.es_vec() ? b.e : a.e;
            if (es_neg(n)) fallar("«*» repite un vector un número de veces ≥ 0");
            if (!n.chico() || (v.v->size() && uint64_t(n.s) > TOPE_ELEMENTOS / v.v->size())) fallar("«*»: el vector repetido pasaría de " + miles(TOPE_ELEMENTOS) + " elementos");
            const size_t total = v.v->size() * static_cast<size_t>(n.s);
            comprobar_largo(total);
            cargar(total);
            Vec r;
            r.reserve(total);
            for (int64_t k = 0; k < n.s; ++k) r.insert(r.end(), v.v->begin(), v.v->end());
            return de_vec(std::move(r));
        }
        if (op == SUMA) fallar("«+» suma enteros (o une dos vectores); para sumar vectores por elementos usa vec_add(a, b)");
        if (op == RESTA) fallar("«-» resta enteros; para vectores usa vec_sub(a, b)");
        if (op == MUL) fallar("«*» multiplica enteros; para vectores usa vec_dot(a, b)");
        fallar(std::string(NOMBRE_OP[op]) + " necesita enteros y recibió un vector");
    }
    const Entero &x = a.e, &y = b.e;
    switch (op) {
        case SUMA: return comprobar(sumar(x, y));
        case RESTA: return comprobar(restar(x, y));
        case MUL:
            if (bits(x) + bits(y) > TOPE_BITS + 1) fallar("el producto tendría más de " + miles(TOPE_BITS) + " bits");
            return comprobar(multiplicar(x, y));
        case DIV:
        case MOD: {
            if (es_cero(y)) fallar(op == DIV ? "división entre cero" : "módulo entre cero (x % 0)");
            Entero q, r;
            dividir(x, y, q, r);
            return op == DIV ? Valor(std::move(q)) : Valor(std::move(r));
        }
        case POT: return potencia(x, y);
        case MENOR: return Valor(int64_t(comparar(x, y) < 0));
        case MENOR_IGUAL: return Valor(int64_t(comparar(x, y) <= 0));
        case MAYOR: return Valor(int64_t(comparar(x, y) > 0));
        default: return Valor(int64_t(comparar(x, y) >= 0));
    }
}
inline Valor neg(Valor a, Pos p) {
    g.pos = p;
    cargar(C_OP);
    return comprobar(negar(ent(a, "el signo «-»")));
}
inline Valor no(Valor a, Pos p) {
    g.pos = p;
    cargar(C_OP);
    return Valor(int64_t(es_cero(ent(a, "«!» (not)"))));
}
inline bool verdad(Valor a, Pos p) {
    g.pos = p;
    if (a.es_vec()) fallar("una condición tiene que ser un entero (0 es falso, lo demás verdadero), no un vector");
    return !es_cero(a.e);
}
inline size_t posicion(const Valor& i, size_t largo) {
    const Entero& e = ent(i, "un índice");
    const int64_t n = static_cast<int64_t>(largo);
    if (!e.chico() || e.s >= n || e.s < -n)
        fallar("índice " + texto_entero(e) + " fuera del vector de largo " + std::to_string(largo) +
               (largo ? " (válidos 0 … " + std::to_string(largo - 1) + ", o -" + std::to_string(largo) + " … -1 desde el final)" : " (está vacío)"));
    return static_cast<size_t>(e.s < 0 ? e.s + n : e.s);
}
inline Valor indice(Valor base, Valor i, Pos p) {
    g.pos = p;
    cargar(C_OP);
    if (!base.es_vec()) fallar("sólo se puede poner [ ] a un vector, y esto es el entero " + texto_entero(base.e));
    return (*base.v)[posicion(i, base.v->size())];
}
inline Valor vector_lit(std::vector<Valor> xs, Pos p) {
    g.pos = p;
    cargar(C_OP + xs.size());
    Vec v;
    v.reserve(xs.size());
    for (Valor& x : xs) v.push_back(std::move(x));
    return de_vec(std::move(v));
}
// raiz[i0][i1]… = val (copia al escribir: si el vector se comparte, se copia antes)
inline void asignar(Valor& raiz, Valor* idx, size_t n, Valor val, Pos p) {
    g.pos = p;
    cargar(C_OP * n);
    if (n > TOPE_ANIDADO) fallar("demasiados [ ] seguidos");
    Valor* camino[TOPE_ANIDADO + 1];
    Valor* cur = &raiz;
    for (size_t l = 0; l < n; ++l) {
        if (!cur->es_vec()) fallar(l == 0 ? "sólo se puede poner [ ] a un vector" : "ese elemento no es un vector, no se le puede poner otro [ ]");
        if (cur->v.use_count() > 1) {
            cargar(cur->v->size());
            cur->v = std::make_shared<Vec>(*cur->v);
        }
        camino[l] = cur;
        // v2 (docs/104 §8): v[len(v)] = x añade al final (como en JavaScript); más allá sigue siendo un error
        if (l + 1 == n && !idx[l].es_vec() && idx[l].e.chico() && idx[l].e.s == static_cast<int64_t>(cur->v->size())) {
            comprobar_largo(cur->v->size() + 1);
            cur->v->emplace_back(int64_t(0));
            cur = &cur->v->back();
            continue;
        }
        cur = &(*cur->v)[posicion(idx[l], cur->v->size())];
    }
    uint32_t pr = val.prof;
    *cur = std::move(val);
    for (size_t l = n; l-- > 0;) {
        ++pr;
        if (pr > TOPE_ANIDADO) fallar("vectores anidados a más de " + std::to_string(TOPE_ANIDADO) + " niveles");
        if (camino[l]->prof < pr) camino[l]->prof = pr;
        pr = camino[l]->prof;
    }
}
// v = push(v, x) sin copiar el vector cuando no se comparte
inline void push_en(Valor& v, Valor x, Pos p) {
    g.pos = p;
    cargar(C_OP + 1);
    if (!v.es_vec()) fallar("push necesita un vector y recibió el entero " + texto_entero(v.e));
    if (v.v.use_count() > 1) {
        cargar(v.v->size());
        v.v = std::make_shared<Vec>(*v.v);
    }
    comprobar_largo(v.v->size() + 1);
    if (x.prof + 1 > TOPE_ANIDADO) fallar("vectores anidados a más de " + std::to_string(TOPE_ANIDADO) + " niveles");
    if (v.prof < x.prof + 1) v.prof = x.prof + 1;
    v.v->push_back(std::move(x));
}
inline void escribir(const std::string& linea) {
    if (g.recortada) return;
    if (g.salida.size() + linea.size() + 1 > TOPE_SALIDA) {
        g.salida += "… (salida recortada: pasó de " + miles(TOPE_SALIDA) + " bytes)\n";
        g.recortada = true;
        return;
    }
    g.salida += linea + "\n";
}
inline void emitir(const char* etiqueta, Valor x, Pos p) {
    g.pos = p;
    cargar(C_OP);
    escribir(std::string(etiqueta) + " = " + texto(x));
}
struct Linea {
    std::string s;
    bool primero = true;
    explicit Linea(Pos p) {
        g.pos = p;
        cargar(C_OP);
    }
    void sep() {
        if (!primero) s += " ";
        primero = false;
    }
    void cadena(const char* t) { sep(), s += t; }
    void valor(Valor x) { sep(), texto_valor(x, s); }
    void fin() { escribir(s); }
};
inline void afirmar(Valor a, Valor b, Pos p) {
    g.pos = p;
    cargar(C_OP);
    if (!iguales(a, b)) fallar("assert_exact falló: " + texto(a) + " ≠ " + texto(b));
}

// ----------------------------------------------------------------------------- teoría de números
inline uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t m) { return static_cast<uint64_t>(static_cast<unsigned __int128>(a) * b % m); }
inline uint64_t potmod64(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1 % m;
    a %= m;
    cargar(2 * 64);
    while (e) {
        if (e & 1) r = mulmod64(r, a, m);
        a = mulmod64(a, a, m);
        e >>= 1;
    }
    return r;
}
inline uint64_t mcd64(uint64_t a, uint64_t b) {
    while (b) {
        const uint64_t t = a % b;
        a = b, b = t;
    }
    return a;
}
inline Entero mulmod(const Entero& a, const Entero& b, const Entero& m) {  // a, b ∈ [0, m)
    if (m.chico()) return Entero(static_cast<int64_t>(mulmod64(uint64_t(a.s), uint64_t(b.s), uint64_t(m.s))));
    return modp(multiplicar(a, b), m);
}
// Multiplicación de Montgomery (1985), CIOS: a·b·R⁻¹ mód m sin dividir, R = 2^(32·n); m impar
struct Montgomery {
    Entero M;
    size_t n = 0;
    Mag m, r2, uno;   // r2 = R² mód m; uno = R mód m (el 1 en esta forma)
    uint32_t mp = 0;  // −m⁻¹ mód 2^32
    std::vector<uint32_t> t;
    explicit Montgomery(const Entero& mod) : M(mod) {
        const Vista V(mod);
        m.assign(V.p, V.p + V.n);
        n = m.size();
        uint32_t inv = m[0];
        for (int i = 0; i < 5; ++i) inv *= 2u - m[0] * inv;
        mp = 0u - inv;
        t.assign(n + 2, 0);
        r2 = cifras(modp(potencia_de_dos(64 * n), M));
        uno = cifras(modp(potencia_de_dos(32 * n), M));
    }
    Mag cifras(const Entero& x) const {  // x ∈ [0, m)
        const Vista V(x);
        Mag r(n, 0);
        for (size_t i = 0; i < V.n; ++i) r[i] = V.p[i];
        return r;
    }
    void mul(const uint32_t* a, const uint32_t* b, uint32_t* r) {
        cargar(2 * uint64_t(n) * n + n);
        for (size_t j = 0; j < n + 2; ++j) t[j] = 0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t c = 0;
            const uint64_t bi = b[i];
            for (size_t j = 0; j < n; ++j) c += uint64_t(t[j]) + uint64_t(a[j]) * bi, t[j] = static_cast<uint32_t>(c), c >>= 32;
            c += t[n], t[n] = static_cast<uint32_t>(c), t[n + 1] = static_cast<uint32_t>(c >> 32);
            const uint64_t q = static_cast<uint32_t>(t[0] * mp);
            c = (uint64_t(t[0]) + q * m[0]) >> 32;
            for (size_t j = 1; j < n; ++j) c += uint64_t(t[j]) + q * m[j], t[j - 1] = static_cast<uint32_t>(c), c >>= 32;
            c += t[n], t[n - 1] = static_cast<uint32_t>(c), c >>= 32;
            t[n] = t[n + 1] + static_cast<uint32_t>(c);
        }
        bool mayor = t[n] != 0;
        if (!mayor) {
            mayor = true;
            for (size_t j = n; j-- > 0;)
                if (t[j] != m[j]) {
                    mayor = t[j] > m[j];
                    break;
                }
        }
        if (mayor) {
            int64_t pr = 0;
            for (size_t j = 0; j < n; ++j) {
                const int64_t d = int64_t(t[j]) - int64_t(m[j]) - pr;
                pr = d < 0;
                r[j] = static_cast<uint32_t>(d);
            }
        } else
            for (size_t j = 0; j < n; ++j) r[j] = t[j];
    }
    void sumar(const uint32_t* a, const uint32_t* b, uint32_t* r) {
        uint64_t c = 0;
        for (size_t j = 0; j < n; ++j) c += uint64_t(a[j]) + b[j], r[j] = static_cast<uint32_t>(c), c >>= 32;
        bool mayor = c != 0;
        if (!mayor) {
            mayor = true;
            for (size_t j = n; j-- > 0;)
                if (r[j] != m[j]) {
                    mayor = r[j] > m[j];
                    break;
                }
        }
        if (mayor) {
            int64_t pr = 0;
            for (size_t j = 0; j < n; ++j) {
                const int64_t d = int64_t(r[j]) - int64_t(m[j]) - pr;
                pr = d < 0;
                r[j] = static_cast<uint32_t>(d);
            }
        }
    }
    void restar(const uint32_t* a, const uint32_t* b, uint32_t* r) {
        int64_t pr = 0;
        for (size_t j = 0; j < n; ++j) {
            const int64_t d = int64_t(a[j]) - int64_t(b[j]) - pr;
            pr = d < 0;
            r[j] = static_cast<uint32_t>(d);
        }
        if (pr) {
            uint64_t c = 0;
            for (size_t j = 0; j < n; ++j) c += uint64_t(r[j]) + m[j], r[j] = static_cast<uint32_t>(c), c >>= 32;
        }
    }
    Mag a(const Entero& x) {
        Mag xl = cifras(modp(x, M)), r(n, 0);
        mul(xl.data(), r2.data(), r.data());
        return r;
    }
    Entero de(const Mag& x) {
        Mag u(n, 0), r(n, 0);
        u[0] = 1;
        mul(x.data(), u.data(), r.data());
        return de_mag(std::move(r), false);
    }
    bool iguales(const Mag& x, const Mag& y) const { return cmp_mag(x, y) == 0; }
};
inline Entero potmod_pos(const Entero& base, const Entero& e, const Entero& m) {  // e ≥ 0, m > 0
    if (igual(m, Entero(1))) return Entero(0);
    const Entero b = modp(base, m);
    if (m.chico() && e.chico()) return Entero(static_cast<int64_t>(potmod64(uint64_t(b.s), uint64_t(e.s), uint64_t(m.s))));
    if (!m.chico() && bit(m, 0)) {
        Montgomery Mo(m);
        const Mag x = Mo.a(b);
        Mag r = Mo.uno;
        for (uint64_t i = bits(e); i-- > 0;) {
            Mo.mul(r.data(), r.data(), r.data());
            if (bit(e, i)) Mo.mul(r.data(), x.data(), r.data());
        }
        return Mo.de(r);
    }
    Entero r(1);
    for (uint64_t i = bits(e); i-- > 0;) {
        r = mulmod(r, r, m);
        if (bit(e, i)) r = mulmod(r, b, m);
    }
    return r;
}
inline Entero mcd(const Entero& a, const Entero& b) {
    if (a.chico() && b.chico()) {
        const uint64_t r = mcd64(uabs(a.s), uabs(b.s));
        return de_mag(mag_u64(r), false);
    }
    Entero x = absoluto(a), y = absoluto(b);
    while (!es_cero(y)) {
        Entero r = modp(x, y);
        x = std::move(y), y = std::move(r);
    }
    return x;
}
// [g, x, y] con a·x + b·y = g ≥ 0 (Euclides extendido)
inline void egcd(const Entero& a, const Entero& b, Entero& g0, Entero& x0, Entero& y0) {
    Entero r0 = a, r1 = b, s0(1), s1(0), t0(0), t1(1);
    while (!es_cero(r1)) {
        const Entero q = cociente(r0, r1);
        Entero r2 = restar(r0, multiplicar(q, r1)), s2 = restar(s0, multiplicar(q, s1)), t2 = restar(t0, multiplicar(q, t1));
        r0 = std::move(r1), r1 = std::move(r2), s0 = std::move(s1), s1 = std::move(s2), t0 = std::move(t1), t1 = std::move(t2);
    }
    if (es_neg(r0)) r0 = negar(r0), s0 = negar(s0), t0 = negar(t0);
    g0 = std::move(r0), x0 = std::move(s0), y0 = std::move(t0);
}
inline Entero invmod(const Entero& a, const Entero& m) {
    if (comparar(m, Entero(1)) < 0) fallar("invmod: el módulo tiene que ser ≥ 1");
    if (igual(m, Entero(1))) return Entero(0);
    Entero g0, x, y;
    egcd(modp(a, m), m, g0, x, y);
    if (!igual(g0, Entero(1))) fallar("no hay inverso de " + texto_entero(a) + " módulo " + texto_entero(m) + ": comparten el factor " + texto_entero(g0));
    return modp(x, m);
}
inline Entero isqrt(const Entero& n) {  // n ≥ 0; Newton (Herón) desde arriba
    if (es_neg(n)) fallar("isqrt de un negativo");
    if (comparar(n, Entero(2)) < 0) return n;
    Entero x = potencia_de_dos((bits(n) + 1) / 2);
    for (;;) {
        Entero y = desplazar(sumar(x, cociente(n, x)), 1);
        if (comparar(y, x) >= 0) return x;
        x = std::move(y);
    }
}
inline Entero iroot(const Entero& n, int64_t k) {  // ⌊n^(1/k)⌋ (para n < 0 y k impar, −⌊|n|^(1/k)⌋)
    if (k < 1) fallar("iroot: el grado tiene que ser ≥ 1");
    if (es_neg(n)) {
        if (k % 2 == 0) fallar("iroot: raíz de grado par de un negativo");
        return negar(iroot(negar(n), k));
    }
    if (k == 1 || comparar(n, Entero(2)) < 0) return n;
    if (uint64_t(k) >= bits(n)) return Entero(1);
    Entero x = potencia_de_dos((bits(n) + uint64_t(k) - 1) / uint64_t(k));
    const Entero K(k), K1(k - 1);
    for (;;) {
        Entero xk1(1);
        for (int64_t i = 0; i < k - 1; ++i) xk1 = multiplicar(xk1, x);
        Entero y = cociente(sumar(multiplicar(K1, x), cociente(n, xk1)), K);
        if (comparar(y, x) >= 0) return x;
        x = std::move(y);
    }
}
inline int jacobi(Entero a, Entero n) {
    if (comparar(n, Entero(0)) <= 0 || !bit(n, 0)) fallar("jacobi(a, n): n tiene que ser impar y positivo");
    a = modp(a, n);
    int t = 1;
    while (!es_cero(a)) {
        const uint64_t z = ceros_finales(a);
        a = desplazar(a, z);
        const uint32_t r = bajo32(n) & 7;
        if ((z & 1) && (r == 3 || r == 5)) t = -t;
        std::swap(a, n);
        if ((bajo32(a) & 3) == 3 && (bajo32(n) & 3) == 3) t = -t;
        a = modp(a, n);
        cargar(4);
    }
    return igual(n, Entero(1)) ? t : 0;
}
inline const std::vector<uint32_t>& primos_chicos() {  // primos < 1000 (criba de Eratóstenes)
    static const std::vector<uint32_t> p = [] {
        std::vector<uint32_t> r;
        std::vector<bool> c(1000, false);
        for (uint32_t i = 2; i < 1000; ++i)
            if (!c[i]) {
                r.push_back(i);
                for (uint32_t j = i * i; j < 1000; j += i) c[j] = true;
            }
        return r;
    }();
    return p;
}
inline bool mr64(uint64_t n, uint64_t a) {
    uint64_t d = n - 1;
    int s = 0;
    while (!(d & 1)) d >>= 1, ++s;
    uint64_t x = potmod64(a, d, n);
    if (x == 1 || x == n - 1) return true;
    for (int i = 1; i < s; ++i) {
        x = mulmod64(x, x, n);
        if (x == n - 1) return true;
    }
    return false;
}
// determinista: las bases 2…37 bastan para n < 3,18·10^23 (Sorenson y Webster 2015), de sobra para 64 bits
inline bool primo64(uint64_t n) {
    if (n < 2) return false;
    static const uint64_t B[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : B) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    for (uint64_t a : B)
        if (!mr64(n, a)) return false;
    return true;
}
inline bool mr_grande(const Entero& n, const Entero& a) {
    const Entero n1 = restar(n, Entero(1));
    const uint64_t s = ceros_finales(n1);
    const Entero d = desplazar(n1, s);
    Entero x = potmod_pos(a, d, n);
    if (igual(x, Entero(1)) || igual(x, n1)) return true;
    for (uint64_t i = 1; i < s; ++i) {
        x = mulmod(x, x, n);
        if (igual(x, n1)) return true;
    }
    return false;
}
inline Entero mitad_mod(Entero x, const Entero& n) {  // x/2 mód n, n impar, x ∈ [0, n)
    if (bit(x, 0)) x = sumar(x, n);
    return desplazar(x, 1);
}
// Lucas fuerte con los parámetros de Selfridge (método A): P = 1, Q = (1 − D)/4
inline bool lucas_fuerte(const Entero& n) {
    int64_t D = 5;
    for (;;) {
        const int j = jacobi(Entero(D), n);
        if (j == -1) break;
        if (j == 0 && !igual(absoluto(Entero(D)), n)) return false;
        D = D > 0 ? -(D + 2) : -D + 2;
        if (D > 1000000) return false;  // no llega: n sería un cuadrado y ya se descartó
    }
    const Entero DD = modp(Entero(D), n), Q = modp(Entero((1 - D) / 4), n);
    const Entero n1 = sumar(n, Entero(1));
    const uint64_t s = ceros_finales(n1);
    const Entero d = desplazar(n1, s);
    Entero U(1), V(1), Qk = Q;
    for (uint64_t i = bits(d) - 1; i-- > 0;) {
        U = mulmod(U, V, n);
        V = modp(restar(mulmod(V, V, n), multiplicar(Entero(2), Qk)), n);
        Qk = mulmod(Qk, Qk, n);
        if (bit(d, i)) {
            Entero U2 = mitad_mod(modp(sumar(U, V), n), n);
            Entero V2 = mitad_mod(modp(sumar(mulmod(DD, U, n), V), n), n);
            U = std::move(U2), V = std::move(V2);
            Qk = mulmod(Qk, Q, n);
        }
    }
    if (es_cero(U) || es_cero(V)) return true;
    for (uint64_t r = 1; r < s; ++r) {
        V = modp(restar(mulmod(V, V, n), multiplicar(Entero(2), Qk)), n);
        if (es_cero(V)) return true;
        Qk = mulmod(Qk, Qk, n);
    }
    return false;
}
// n < 2^81: Miller–Rabin con las 13 primeras bases primas, demostrado (n < 3,317·10^24, Sorenson y Webster).
// Más grande: BPSW (Miller–Rabin base 2 + Lucas fuerte): no se conoce ningún compuesto que lo pase.
inline bool es_primo(const Entero& n) {
    if (comparar(n, Entero(2)) < 0) return false;
    if (n.chico()) return primo64(uint64_t(n.s));
    for (uint32_t p : primos_chicos())
        if (resto_corto(n.m, p) == 0) return false;
    if (bits(n) <= 81) {
        static const int64_t B[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41};
        for (int64_t a : B)
            if (!mr_grande(n, Entero(a))) return false;
        return true;
    }
    if (!mr_grande(n, Entero(2))) return false;
    const Entero r = isqrt(n);
    if (igual(multiplicar(r, r), n)) return false;
    return lucas_fuerte(n);
}
inline Entero siguiente_primo(const Entero& n) {
    if (comparar(n, Entero(2)) < 0) return Entero(2);
    Entero x = sumar(n, Entero(1));
    if (!bit(x, 0) && !igual(x, Entero(2))) x = sumar(x, Entero(1));
    while (!es_primo(x)) {
        x = sumar(x, Entero(2));
        if (bits(x) > TOPE_BITS) fallar("next_prime: pasa del tope de bits");
    }
    return x;
}
// Pollard ρ con el ciclo de Brent (1980): un factor no trivial de n compuesto impar
inline uint64_t rho64(uint64_t n) {
    for (uint64_t c = 1;; ++c) {
        auto f = [&](uint64_t v) { return static_cast<uint64_t>((static_cast<unsigned __int128>(v) * v + c) % n); };
        uint64_t y = 2, x = 2, q = 1, g0 = 1, ys = 2;
        uint64_t r = 1;
        const uint64_t M = 128;
        do {
            x = y;
            for (uint64_t i = 0; i < r; ++i) y = f(y);
            cargar(r * 2);
            uint64_t k = 0;
            do {
                ys = y;
                const uint64_t t = M < r - k ? M : r - k;
                for (uint64_t i = 0; i < t; ++i) y = f(y), q = mulmod64(q, x > y ? x - y : y - x, n);
                cargar(t * 4);
                g0 = mcd64(q, n);
                k += M;
            } while (k < r && g0 == 1);
            r *= 2;
        } while (g0 == 1);
        if (g0 == n) {
            do {
                ys = f(ys);
                g0 = mcd64(x > ys ? x - ys : ys - x, n);
                cargar(4);
            } while (g0 == 1);
        }
        if (g0 != n) return g0;
    }
}
// ρ de Pollard–Brent con Montgomery, para n grande impar compuesto; a lo sumo `tope` pasos (halla factores de ~10 cifras)
inline bool rho_grande(const Entero& n, uint64_t tope, Entero& factor) {
    Montgomery Mo(n);
    const size_t k = Mo.n;
    Mag y(k), x(k), ys(k), q(k), d(k), C(k);
    auto f = [&](Mag& v) { Mo.mul(v.data(), v.data(), v.data()), Mo.sumar(v.data(), C.data(), v.data()); };
    auto mcd_n = [&](const Mag& v) { return mcd(de_mag(v, false), n); };
    uint64_t pasos = 0;
    for (int64_t c = 1; c <= 8 && pasos < tope; ++c) {
        C = Mo.a(Entero(c)), y = Mo.a(Entero(2)), q = Mo.uno;
        Entero g0(1);
        uint64_t r = 1;
        const uint64_t M = 64;
        do {
            x = y;
            for (uint64_t i = 0; i < r; ++i) f(y);
            uint64_t j = 0;
            do {
                ys = y;
                const uint64_t t = M < r - j ? M : r - j;
                for (uint64_t i = 0; i < t; ++i) f(y), Mo.restar(x.data(), y.data(), d.data()), Mo.mul(q.data(), d.data(), q.data());
                g0 = mcd_n(q);
                j += M;
            } while (j < r && igual(g0, Entero(1)));
            pasos += r;
            r *= 2;
        } while (igual(g0, Entero(1)) && pasos < tope);
        if (igual(g0, n)) {
            do {
                f(ys);
                Mo.restar(x.data(), ys.data(), d.data());
                g0 = mcd_n(d);
            } while (igual(g0, Entero(1)));
        }
        if (comparar(g0, Entero(1)) > 0 && !igual(g0, n)) {
            factor = std::move(g0);
            return true;
        }
    }
    return false;
}

// ----- curvas elípticas (Lenstra 1987), en la forma de Montgomery By² = x³ + Ax² + x, sólo con X:Z
struct PuntoXZ {
    Mag X, Z;
};
struct CurvaECM {
    Montgomery& M;
    Mag a24;  // (A + 2)/4, en forma de Montgomery
    Mag s, d, u, v, w;
    explicit CurvaECM(Montgomery& m) : M(m), s(m.n), d(m.n), u(m.n), v(m.n), w(m.n) {}
    // 2P: X = (X+Z)²(X−Z)², Z = 4XZ·((X−Z)² + a24·4XZ)
    void doble(const PuntoXZ& P, PuntoXZ& R) {
        M.sumar(P.X.data(), P.Z.data(), s.data());
        M.restar(P.X.data(), P.Z.data(), d.data());
        M.mul(s.data(), s.data(), s.data());
        M.mul(d.data(), d.data(), d.data());
        M.restar(s.data(), d.data(), u.data());  // 4XZ
        R.X.resize(M.n), R.Z.resize(M.n);
        M.mul(s.data(), d.data(), R.X.data());
        M.mul(a24.data(), u.data(), v.data());
        M.sumar(v.data(), d.data(), v.data());
        M.mul(u.data(), v.data(), R.Z.data());
    }
    // P + Q sabiendo D = P − Q
    void suma(const PuntoXZ& P, const PuntoXZ& Q, const PuntoXZ& D, PuntoXZ& R) {
        M.restar(P.X.data(), P.Z.data(), s.data());
        M.sumar(Q.X.data(), Q.Z.data(), d.data());
        M.mul(s.data(), d.data(), u.data());
        M.sumar(P.X.data(), P.Z.data(), s.data());
        M.restar(Q.X.data(), Q.Z.data(), d.data());
        M.mul(s.data(), d.data(), v.data());
        M.sumar(u.data(), v.data(), s.data());
        M.restar(u.data(), v.data(), d.data());
        M.mul(s.data(), s.data(), s.data());
        M.mul(d.data(), d.data(), d.data());
        Mag x(M.n), z(M.n);
        M.mul(D.Z.data(), s.data(), x.data());
        M.mul(D.X.data(), d.data(), z.data());
        R.X = std::move(x), R.Z = std::move(z);
    }
    // k·P con la escalera de Montgomery (k ≥ 1)
    PuntoXZ por(uint64_t k, const PuntoXZ& P) {
        PuntoXZ R0 = P, R1;
        if (k == 1) return R0;
        doble(P, R1);
        for (int i = 62 - __builtin_clzll(k); i >= 0; --i) {
            PuntoXZ t;
            if ((k >> i) & 1) suma(R1, R0, P, t), R0 = std::move(t), doble(R1, t), R1 = std::move(t);
            else suma(R0, R1, P, t), R1 = std::move(t), doble(R0, t), R0 = std::move(t);
        }
        return R0;
    }
};
inline std::vector<uint32_t> primos_hasta(uint32_t n) {
    cargar(n);
    std::vector<bool> c(size_t(n) + 1, false);
    std::vector<uint32_t> r;
    for (uint32_t i = 2; i <= n; ++i)
        if (!c[i]) {
            r.push_back(i);
            for (uint64_t j = uint64_t(i) * i; j <= n; j += i) c[static_cast<size_t>(j)] = true;
        }
    return r;
}
// Un factor de n (impar, compuesto, no potencia): curvas de Suyama σ = 6, 7, 8…, fase 1 hasta B1 y fase 2 con
// pasos de bebé y de gigante (D = 2310) hasta B2 = 100·B1. Sigue hasta hallarlo o hasta que se acabe el trabajo.
inline Entero ecm(const Entero& n) {
    static const uint32_t B1S[] = {2000, 11000, 50000, 250000, 1000000, 3000000};
    static const int CURVAS[] = {25, 90, 300, 700, 1800, 5100};
    Montgomery Mo(n);
    const size_t k = Mo.n;
    int64_t sigma = 6;
    for (int nivel = 0;; nivel = nivel < 5 ? nivel + 1 : 5) {
        const uint32_t B1 = B1S[nivel];
        const uint64_t B2 = uint64_t(B1) * 100;
        const std::vector<uint32_t> primos = primos_hasta(B1);
        for (int curva = 0; curva < CURVAS[nivel]; ++curva, ++sigma) {
            // Suyama: u = σ² − 5, v = 4σ, X:Z = u³ : v³, (A + 2)/4 = (v − u)³(3u + v) / (16 u³ v)
            const Entero S(sigma), U = modp(restar(multiplicar(S, S), Entero(5)), n), V = modp(multiplicar(Entero(4), S), n);
            const Entero U3 = modp(multiplicar(multiplicar(U, U), U), n), V3 = modp(multiplicar(multiplicar(V, V), V), n);
            const Entero vu = modp(restar(V, U), n);
            const Entero num = modp(multiplicar(modp(multiplicar(multiplicar(vu, vu), vu), n), modp(sumar(multiplicar(Entero(3), U), V), n)), n);
            const Entero den = modp(multiplicar(multiplicar(Entero(16), U3), V), n);
            Entero g0, ix, iy;
            egcd(den, n, g0, ix, iy);
            if (!igual(g0, Entero(1))) {
                if (!igual(g0, n)) return g0;
                continue;
            }
            CurvaECM E(Mo);
            E.a24 = Mo.a(modp(multiplicar(num, modp(ix, n)), n));
            PuntoXZ Q{Mo.a(U3), Mo.a(V3)};
            for (uint32_t p : primos) {
                uint64_t pe = p;
                while (pe * p <= B1) pe *= p;
                Q = E.por(pe, Q);
            }
            g0 = mcd(de_mag(Q.Z, false), n);
            if (!igual(g0, Entero(1))) {
                if (!igual(g0, n)) return g0;
                continue;
            }
            // fase 2: ¿q·Q = O mód p para algún primo q ∈ (B1, B2]? Se ve en (m·D·Q).x = (j·Q).x, q = m·D ± j
            const uint32_t D = 2310;
            std::vector<PuntoXZ> bebe;
            PuntoXZ Q2, ant = Q, act;
            E.doble(Q, Q2);
            E.suma(Q2, Q, Q, act);  // 3Q
            bebe.push_back(Q);
            for (uint32_t j = 3; j < D / 2; j += 2) {
                if (std::gcd(j, D) == 1) bebe.push_back(act);
                PuntoXZ sig;
                E.suma(act, Q2, ant, sig);  // (j+2)Q = jQ + 2Q, diferencia (j−2)Q
                ant = std::move(act), act = std::move(sig);
            }
            uint64_t m0 = B1 / D;
            if (m0 < 2) m0 = 2;
            const PuntoXZ G = E.por(D, Q);
            PuntoXZ Pm = E.por(m0 * D, Q), Pa = E.por((m0 - 1) * D, Q);
            Mag acc = Mo.uno, a1(k), a2(k);
            for (uint64_t m = m0; m * D <= B2 + D; ++m) {
                for (const PuntoXZ& B : bebe) {
                    Mo.mul(Pm.X.data(), B.Z.data(), a1.data());
                    Mo.mul(B.X.data(), Pm.Z.data(), a2.data());
                    Mo.restar(a1.data(), a2.data(), a1.data());
                    Mo.mul(acc.data(), a1.data(), acc.data());
                }
                PuntoXZ sig;
                E.suma(Pm, G, Pa, sig);
                Pa = std::move(Pm), Pm = std::move(sig);
            }
            g0 = mcd(de_mag(acc, false), n);
            if (comparar(g0, Entero(1)) > 0 && !igual(g0, n)) return g0;
        }
    }
}
// n = r^k con k primo → r y k; si no es potencia, k = 1. Para n sin factores < 1000 basta k ≤ bits(n)/9.
inline uint64_t potencia_perfecta(const Entero& n, Entero& r) {
    for (uint64_t k = 2; k <= bits(n) / 9 + 2; ++k) {
        bool primo = true;
        for (uint64_t d = 2; d * d <= k; ++d)
            if (k % d == 0) primo = false;
        if (!primo) continue;
        const Entero x = iroot(n, static_cast<int64_t>(k));
        if (comparar(x, Entero(1)) > 0 && igual(potencia(x, Entero(static_cast<int64_t>(k))), n)) {
            r = x;
            return k;
        }
    }
    r = n;
    return 1;
}
// orden por mezcla, nuestro (el trabajo no puede depender de std::sort)
inline void ordenar(std::vector<Entero>& v) {
    const size_t n = v.size();
    if (n < 2) return;
    cargar(uint64_t(n) * (64 - __builtin_clzll(n)) * 2);
    std::vector<Entero> t(n);
    for (size_t w = 1; w < n; w *= 2)
        for (size_t lo = 0; lo < n; lo += 2 * w) {
            const size_t mi = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
            size_t i = lo, j = mi, k = lo;
            while (i < mi && j < hi) t[k++] = comparar(v[j], v[i]) < 0 ? std::move(v[j++]) : std::move(v[i++]);
            while (i < mi) t[k++] = std::move(v[i++]);
            while (j < hi) t[k++] = std::move(v[j++]);
            for (size_t x = lo; x < hi; ++x) v[x] = std::move(t[x]);
        }
}
// primos de n > 0 con repetición, de menor a mayor
inline std::vector<Entero> factorizar(Entero n) {
    std::vector<Entero> f, pila;
    if (!es_cero(n)) {
        const uint64_t z = ceros_finales(n);
        if (z > TOPE_ELEMENTOS) fallar("demasiados factores");
        for (uint64_t i = 0; i < z; ++i) f.emplace_back(2);
        n = desplazar(n, z);
    }
    for (uint32_t p : primos_chicos()) {
        if (p == 2) continue;
        for (;;) {
            if (n.chico()) {
                cargar(2);
                if (n.s % p) break;
                n = Entero(n.s / p);
            } else {
                if (resto_corto(n.m, p)) break;
                Mag m = n.m;
                dividir_corto(m, p);
                n = de_mag(std::move(m), false);
            }
            f.emplace_back(p);
            if (f.size() > TOPE_ELEMENTOS) fallar("demasiados factores");
        }
    }
    if (comparar(n, Entero(1)) > 0) pila.push_back(std::move(n));
    while (!pila.empty()) {
        Entero x = std::move(pila.back());
        pila.pop_back();
        if (comparar(x, Entero(1000 * 1000)) < 0 || es_primo(x)) {
            f.push_back(std::move(x));
            if (f.size() > TOPE_ELEMENTOS) fallar("demasiados factores");
            continue;
        }
        Entero r;
        const uint64_t k = potencia_perfecta(x, r);
        if (k > 1) {
            for (uint64_t i = 0; i < k; ++i) pila.push_back(r);
            continue;
        }
        Entero d;
        if (x.chico()) d = Entero(static_cast<int64_t>(rho64(uint64_t(x.s))));
        else if (!rho_grande(x, 1u << 15, d)) d = ecm(x);
        Entero e = cociente(x, d);
        pila.push_back(std::move(d)), pila.push_back(std::move(e));
    }
    ordenar(f);
    return f;
}
inline std::vector<std::pair<Entero, uint64_t>> agrupar(const std::vector<Entero>& f) {
    std::vector<std::pair<Entero, uint64_t>> r;
    for (const Entero& p : f)
        if (!r.empty() && igual(r.back().first, p)) ++r.back().second;
        else r.push_back({p, 1});
    return r;
}
inline Entero producto(uint64_t a, uint64_t b) {  // a·(a+1)···b, árbol de productos
    if (a > b) return Entero(1);
    if (b - a < 16) {
        Entero r(1);
        for (uint64_t i = a; i <= b; ++i) r = multiplicar(r, Entero(static_cast<int64_t>(i)));
        return r;
    }
    const uint64_t m = a + (b - a) / 2;
    return multiplicar(producto(a, m), producto(m + 1, b));
}
inline void fib_par(const Entero& n, Entero& a, Entero& b) {  // (F(n), F(n+1)), duplicación rápida; n ≥ 0
    a = Entero(0), b = Entero(1);
    for (uint64_t i = bits(n); i-- > 0;) {
        Entero c = multiplicar(a, restar(multiplicar(Entero(2), b), a));
        Entero d = sumar(multiplicar(a, a), multiplicar(b, b));
        if (bit(n, i)) a = std::move(d), b = sumar(c, a);
        else a = std::move(c), b = std::move(d);
    }
}

// ----------------------------------------------------------------------------- funciones de la biblioteca
struct Nativa {
    const char* nombre;
    int min, max;  // aridad (max −1: sin tope)
    const char* firma;
};
inline const Nativa NATIVAS[] = {
    {"abs", 1, 1, "abs(n)"}, {"sign", 1, 1, "sign(n)"}, {"min", 1, -1, "min(a, b, …) o min(v)"}, {"max", 1, -1, "max(a, b, …) o max(v)"},
    {"len", 1, 1, "len(v)"}, {"vec_len", 1, 1, "vec_len(v)"}, {"bits", 1, 1, "bits(n)"}, {"pow", 2, 2, "pow(a, b)"},
    {"gcd", 1, -1, "gcd(a, b, …) o gcd(v)"}, {"lcm", 1, -1, "lcm(a, b, …) o lcm(v)"}, {"egcd", 2, 2, "egcd(a, b) → [g, x, y]"},
    {"powmod", 3, 3, "powmod(a, e, m)"}, {"invmod", 2, 2, "invmod(a, m)"}, {"crt", 2, 2, "crt(restos, modulos) → [x, M]"},
    {"isqrt", 1, 1, "isqrt(n)"}, {"iroot", 2, 2, "iroot(n, k)"}, {"is_square", 1, 1, "is_square(n)"}, {"jacobi", 2, 2, "jacobi(a, n)"},
    {"is_prime", 1, 1, "is_prime(n)"}, {"next_prime", 1, 1, "next_prime(n)"}, {"factor", 1, 1, "factor(n)"}, {"divisors", 1, 1, "divisors(n)"},
    {"totient", 1, 1, "totient(n)"}, {"moebius", 1, 1, "moebius(n)"}, {"binom", 2, 2, "binom(n, k)"}, {"fact", 1, 1, "fact(n)"},
    {"fib", 1, 1, "fib(n)"}, {"vec_zeros", 1, 1, "vec_zeros(n)"}, {"vec_iota", 1, 3, "vec_iota(n, inicio, paso)"},
    {"vec_add", 2, 2, "vec_add(a, b)"}, {"vec_sub", 2, 2, "vec_sub(a, b)"}, {"vec_dot", 2, 2, "vec_dot(a, b)"}, {"vec_fwht", 1, 1, "vec_fwht(v)"},
    {"push", 2, 2, "push(v, x)"}, {"sum", 1, 1, "sum(v)"}, {"prod", 1, 1, "prod(v)"}, {"sort", 1, 1, "sort(v)"},
    {"slice", 3, 3, "slice(v, desde, hasta)"}, {"concat", 2, 2, "concat(a, b)"},
    // docs/104 §8 (v2): lo que el modelo escribe por costumbre
    {"digits", 1, 2, "digits(n, base) → cifras de |n|, la más alta primero"}, {"range", 1, 3, "range(hasta) o range(desde, hasta, paso)"},
    {"reverse", 1, 1, "reverse(v)"},
};
inline constexpr int N_NATIVAS = sizeof(NATIVAS) / sizeof(NATIVAS[0]);
enum IdNativa : int {
    N_ABS, N_SIGN, N_MIN, N_MAX, N_LEN, N_VEC_LEN, N_BITS, N_POW, N_GCD, N_LCM, N_EGCD, N_POWMOD, N_INVMOD, N_CRT, N_ISQRT, N_IROOT,
    N_IS_SQUARE, N_JACOBI, N_IS_PRIME, N_NEXT_PRIME, N_FACTOR, N_DIVISORS, N_TOTIENT, N_MOEBIUS, N_BINOM, N_FACT, N_FIB, N_VEC_ZEROS,
    N_VEC_IOTA, N_VEC_ADD, N_VEC_SUB, N_VEC_DOT, N_VEC_FWHT, N_PUSH, N_SUM, N_PROD, N_SORT, N_SLICE, N_CONCAT,
    N_DIGITS, N_RANGE, N_REVERSE
};
static_assert(N_REVERSE + 1 == N_NATIVAS, "la tabla NATIVAS y el enum IdNativa no coinciden");

inline Valor de_enteros(std::vector<Entero>&& xs) {
    comprobar_largo(xs.size());
    cargar(xs.size());
    Vec v;
    v.reserve(xs.size());
    for (Entero& e : xs) v.emplace_back(std::move(e));
    return de_vec(std::move(v));
}
inline std::vector<Entero> enteros_de(const Valor& x, const char* donde) {
    const Vec& V = vec(x, donde);
    std::vector<Entero> r;
    r.reserve(V.size());
    for (const Valor& e : V) r.push_back(ent(e, donde));
    return r;
}
// los argumentos sueltos o, si es uno solo y es vector, sus elementos
inline std::vector<Entero> lista_args(std::vector<Valor>& a, const char* donde) {
    if (a.size() == 1 && a[0].es_vec()) return enteros_de(a[0], donde);
    std::vector<Entero> r;
    for (const Valor& x : a) r.push_back(ent(x, donde));
    return r;
}
inline Entero positivo(const Valor& x, const char* donde) {
    const Entero& e = ent(x, donde);
    if (comparar(e, Entero(1)) < 0) fallar(std::string(donde) + " necesita un entero ≥ 1 y recibió " + texto_entero(e));
    return e;
}

inline Valor nativa(int id, std::vector<Valor> a, Pos p) {
    g.pos = p;
    cargar(C_OP);
    const char* nom = NATIVAS[id].nombre;
    switch (id) {
        case N_ABS: return comprobar(absoluto(ent(a[0], nom)));
        case N_SIGN: {
            const Entero& x = ent(a[0], nom);
            return Valor(int64_t(es_cero(x) ? 0 : (es_neg(x) ? -1 : 1)));
        }
        case N_MIN:
        case N_MAX: {
            std::vector<Entero> xs = lista_args(a, nom);
            if (xs.empty()) fallar(std::string(nom) + " de un vector vacío");
            cargar(xs.size());
            size_t k = 0;
            for (size_t i = 1; i < xs.size(); ++i)
                if ((id == N_MIN) == (comparar(xs[i], xs[k]) < 0) && comparar(xs[i], xs[k]) != 0) k = i;
            return Valor(std::move(xs[k]));
        }
        case N_LEN:
        case N_VEC_LEN: return Valor(int64_t(vec(a[0], nom).size()));
        case N_BITS: return Valor(int64_t(bits(ent(a[0], nom))));
        case N_POW: return potencia(ent(a[0], nom), ent(a[1], nom));
        case N_GCD:
        case N_LCM: {
            std::vector<Entero> xs = lista_args(a, nom);
            Entero r(id == N_GCD ? 0 : 1);
            for (const Entero& x : xs) {
                if (id == N_GCD) r = mcd(r, x);
                else if (es_cero(x) || es_cero(r)) r = Entero(0);
                else {
                    const Entero d = mcd(r, x);
                    if (bits(r) + bits(x) > TOPE_BITS + bits(d) + 1) fallar("lcm: el resultado pasa del tope de bits");
                    r = cociente(multiplicar(r, absoluto(x)), d);
                }
            }
            return comprobar(r);
        }
        case N_EGCD: {
            Entero g0, x, y;
            egcd(ent(a[0], nom), ent(a[1], nom), g0, x, y);
            std::vector<Entero> r;
            r.push_back(std::move(g0)), r.push_back(std::move(x)), r.push_back(std::move(y));
            return de_enteros(std::move(r));
        }
        case N_POWMOD: {
            const Entero& b = ent(a[0], nom);
            const Entero& e = ent(a[1], nom);
            const Entero& m = ent(a[2], nom);
            if (comparar(m, Entero(1)) < 0) fallar("powmod: el módulo tiene que ser ≥ 1");
            if (es_neg(e)) return potmod_pos(invmod(b, m), negar(e), m);
            return potmod_pos(b, e, m);
        }
        case N_INVMOD: return invmod(ent(a[0], nom), ent(a[1], nom));
        case N_CRT: {
            const std::vector<Entero> rs = enteros_de(a[0], nom), ms = enteros_de(a[1], nom);
            if (rs.size() != ms.size() || rs.empty()) fallar("crt(restos, modulos): dos vectores del mismo largo, no vacíos");
            Entero x(0), M(1);
            for (size_t i = 0; i < rs.size(); ++i) {
                if (comparar(ms[i], Entero(1)) < 0) fallar("crt: los módulos tienen que ser ≥ 1");
                const Entero r = modp(rs[i], ms[i]);
                const Entero g0 = mcd(M, ms[i]);
                const Entero dif = restar(r, x);
                if (!es_cero(modp(dif, g0))) fallar("crt: el sistema no tiene solución (la congruencia " + std::to_string(i) + " choca con las anteriores)");
                const Entero m2 = cociente(ms[i], g0);
                const Entero t = mulmod(modp(cociente(dif, g0), m2), invmod(cociente(M, g0), m2), m2);
                x = sumar(x, multiplicar(M, t));
                M = comprobar(multiplicar(M, m2));
                x = modp(x, M);
            }
            std::vector<Entero> r;
            r.push_back(std::move(x)), r.push_back(std::move(M));
            return de_enteros(std::move(r));
        }
        case N_ISQRT: return isqrt(ent(a[0], nom));
        case N_IROOT: return iroot(ent(a[0], nom), chico(a[1], nom, 1, int64_t(TOPE_BITS)));
        case N_IS_SQUARE: {
            const Entero& n = ent(a[0], nom);
            if (es_neg(n)) return Valor(int64_t(0));
            const Entero r = isqrt(n);
            return Valor(int64_t(igual(multiplicar(r, r), n)));
        }
        case N_JACOBI: return Valor(int64_t(jacobi(ent(a[0], nom), ent(a[1], nom))));
        case N_IS_PRIME: return Valor(int64_t(es_primo(ent(a[0], nom))));
        case N_NEXT_PRIME: return siguiente_primo(ent(a[0], nom));
        case N_FACTOR: {
            const Entero& n = ent(a[0], nom);
            if (es_cero(n)) fallar("factor(0) no está definido");
            std::vector<Entero> f = factorizar(absoluto(n));
            if (es_neg(n)) f.insert(f.begin(), Entero(-1));
            return de_enteros(std::move(f));
        }
        case N_DIVISORS: {
            const auto gr = agrupar(factorizar(positivo(a[0], nom)));
            uint64_t cuantos = 1;
            for (const auto& [q, k] : gr) {
                cuantos *= (k + 1);
                if (cuantos > TOPE_ELEMENTOS) fallar("divisors: más de " + miles(TOPE_ELEMENTOS) + " divisores");
            }
            std::vector<Entero> d{Entero(1)};
            for (const auto& [q, k] : gr) {
                const size_t n0 = d.size();
                Entero pk(1);
                for (uint64_t e = 1; e <= k; ++e) {
                    pk = multiplicar(pk, q);
                    for (size_t i = 0; i < n0; ++i) d.push_back(multiplicar(d[i], pk));
                }
            }
            ordenar(d);
            return de_enteros(std::move(d));
        }
        case N_TOTIENT:
        case N_MOEBIUS: {
            const auto gr = agrupar(factorizar(positivo(a[0], nom)));
            if (id == N_MOEBIUS) {
                for (const auto& [q, k] : gr)
                    if (k > 1) return Valor(int64_t(0));
                return Valor(int64_t(gr.size() % 2 ? -1 : 1));
            }
            Entero r(1);
            for (const auto& [q, k] : gr) {
                r = multiplicar(r, restar(q, Entero(1)));
                for (uint64_t e = 1; e < k; ++e) r = multiplicar(r, q);
            }
            return r;
        }
        case N_BINOM: {
            const Entero& n = ent(a[0], nom);
            const Entero& k = ent(a[1], nom);
            if (es_neg(n)) fallar("binom(n, k): n tiene que ser ≥ 0");
            if (es_neg(k) || comparar(k, n) > 0) return Valor(int64_t(0));
            Entero kk = comparar(multiplicar(Entero(2), k), n) > 0 ? restar(n, k) : k;
            if (!kk.chico() || uint64_t(kk.s) > TOPE_BITS) fallar("binom: el resultado pasa del tope de bits");
            Entero r(1);
            for (int64_t i = 0; i < kk.s; ++i) {
                r = cociente(multiplicar(r, restar(n, Entero(i))), Entero(i + 1));
                comprobar(r);
            }
            return r;
        }
        case N_FACT: {
            const int64_t n = chico(a[0], nom, 0, 80000);
            return comprobar(producto(1, uint64_t(n)));
        }
        case N_FIB: {
            const int64_t n = chico(a[0], nom, -1600000, 1600000);
            Entero f, f1;
            fib_par(Entero(n < 0 ? -n : n), f, f1);
            if (n < 0 && (-n) % 2 == 0) f = negar(f);
            return comprobar(f);
        }
        case N_VEC_ZEROS: {
            const int64_t n = chico(a[0], nom, 0, int64_t(TOPE_ELEMENTOS));
            cargar(uint64_t(n));
            return de_vec(Vec(static_cast<size_t>(n)));
        }
        case N_VEC_IOTA: {
            const int64_t n = chico(a[0], nom, 0, int64_t(TOPE_ELEMENTOS));
            Entero x = a.size() > 1 ? ent(a[1], nom) : Entero(0);
            const Entero d = a.size() > 2 ? ent(a[2], nom) : Entero(1);
            std::vector<Entero> r;
            r.reserve(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) r.push_back(x), x = comprobar(sumar(x, d));
            return de_enteros(std::move(r));
        }
        case N_VEC_ADD:
        case N_VEC_SUB:
        case N_VEC_DOT: {
            std::vector<Entero> x = enteros_de(a[0], nom), y = enteros_de(a[1], nom);
            if (x.size() != y.size()) fallar(std::string(nom) + ": largos distintos (" + std::to_string(x.size()) + " y " + std::to_string(y.size()) + ")");
            cargar(x.size());
            if (id == N_VEC_DOT) {
                Entero s(0);
                for (size_t i = 0; i < x.size(); ++i) s = comprobar(sumar(s, multiplicar(x[i], y[i])));
                return s;
            }
            for (size_t i = 0; i < x.size(); ++i) x[i] = comprobar(id == N_VEC_ADD ? sumar(x[i], y[i]) : restar(x[i], y[i]));
            return de_enteros(std::move(x));
        }
        case N_VEC_FWHT: {  // Walsh–Hadamard sin normalizar: H·H = n·I
            std::vector<Entero> x = enteros_de(a[0], nom);
            const size_t n = x.size();
            if (n == 0 || (n & (n - 1))) fallar("vec_fwht: el largo tiene que ser potencia de 2 (es " + std::to_string(n) + ")");
            for (size_t h = 1; h < n; h *= 2)
                for (size_t i = 0; i < n; i += 2 * h)
                    for (size_t j = i; j < i + h; ++j) {
                        Entero u = x[j], v = x[j + h];
                        x[j] = comprobar(sumar(u, v)), x[j + h] = comprobar(restar(u, v));
                    }
            return de_enteros(std::move(x));
        }
        case N_PUSH: {
            Valor v = std::move(a[0]);
            push_en(v, std::move(a[1]), p);
            return v;
        }
        case N_SUM:
        case N_PROD: {
            const std::vector<Entero> x = enteros_de(a[0], nom);
            Entero s(id == N_SUM ? 0 : 1);
            for (const Entero& e : x) {
                if (id == N_PROD && bits(s) + bits(e) > TOPE_BITS + 1) fallar("prod: el resultado pasa del tope de bits");
                s = comprobar(id == N_SUM ? sumar(s, e) : multiplicar(s, e));
            }
            return s;
        }
        case N_SORT: {
            std::vector<Entero> x = enteros_de(a[0], nom);
            ordenar(x);
            return de_enteros(std::move(x));
        }
        case N_SLICE: {
            const Vec& V = vec(a[0], nom);
            const int64_t n = static_cast<int64_t>(V.size());
            int64_t d = chico(a[1], nom, -n, n), h = chico(a[2], nom, -n, n);
            if (d < 0) d += n;
            if (h < 0) h += n;
            if (d > h) fallar("slice: «desde» (" + std::to_string(d) + ") pasa de «hasta» (" + std::to_string(h) + ")");
            cargar(uint64_t(h - d));
            Vec r(V.begin() + d, V.begin() + h);
            return de_vec(std::move(r));
        }
        case N_CONCAT: {
            const Vec& x = vec(a[0], nom);
            const Vec& y = vec(a[1], nom);
            comprobar_largo(uint64_t(x.size()) + y.size());
            cargar(x.size() + y.size());
            Vec r;
            r.reserve(x.size() + y.size());
            r.insert(r.end(), x.begin(), x.end());
            r.insert(r.end(), y.begin(), y.end());
            return de_vec(std::move(r));
        }
        case N_DIGITS: {  // las cifras de |n| en la base dada (10 si no se da), la más alta primero; digits(0) = [0]
            Entero x = absoluto(ent(a[0], nom));
            const int64_t b = a.size() > 1 ? chico(a[1], nom, 2, int64_t(1) << 31) : 10;
            std::vector<Entero> r;
            if (b == 10) {
                const std::string s = texto_entero(x);
                cargar(s.size());
                comprobar_largo(s.size());
                r.reserve(s.size());
                for (char c : s) r.emplace_back(int64_t(c - '0'));
                return de_enteros(std::move(r));
            }
            const Entero B(b);
            do {
                cargar(bits(x) / 32 + 1);
                r.push_back(modp(x, B));
                x = cociente(x, B);
                comprobar_largo(r.size());
            } while (!es_cero(x));
            std::reverse(r.begin(), r.end());
            return de_enteros(std::move(r));
        }
        case N_RANGE: {  // como en Python: range(b) = 0…b−1; range(a, b); range(a, b, s) con s ≠ 0
            const Entero ini = a.size() > 1 ? ent(a[0], nom) : Entero(0);
            const Entero fin = a.size() > 1 ? ent(a[1], nom) : ent(a[0], nom);
            const Entero d = a.size() > 2 ? ent(a[2], nom) : Entero(1);
            if (es_cero(d)) fallar("range: el paso no puede ser 0");
            const bool sube = !es_neg(d);
            const Entero hueco = sube ? restar(fin, ini) : restar(ini, fin);
            const Entero ad = absoluto(d);
            const Entero n = es_neg(hueco) || es_cero(hueco) ? Entero(0) : cociente(sumar(hueco, restar(ad, Entero(1))), ad);
            if (comparar(n, Entero(int64_t(TOPE_ELEMENTOS))) > 0) fallar("range: más de " + miles(TOPE_ELEMENTOS) + " elementos (en un for no hay tope: for i in range(…) no crea el vector)");
            std::vector<Entero> r;
            Entero x = ini;
            while (sube ? comparar(x, fin) < 0 : comparar(x, fin) > 0) r.push_back(x), x = comprobar(sumar(x, d));
            return de_enteros(std::move(r));
        }
        case N_REVERSE: {
            const Vec& V = vec(a[0], nom);
            cargar(V.size());
            return de_vec(Vec(V.rbegin(), V.rend()));
        }
        default: fallar("función de biblioteca desconocida");
    }
}

// ----------------------------------------------------------------------------- correr y dar el informe
// la línea `linea` de la fuente con una marca bajo la columna `col` (contadas en caracteres, desde 1)
inline std::string marcar(const std::string& fuente, Pos p) {
    if (p.linea < 1) return "";
    size_t i = 0;
    for (int l = 1; l < p.linea && i < fuente.size(); ++i)
        if (fuente[i] == '\n') ++l;
    size_t f = fuente.find('\n', i);
    if (f == std::string::npos) f = fuente.size();
    std::string lin = fuente.substr(i, f - i);
    if (!lin.empty() && lin.back() == '\r') lin.pop_back();
    if (lin.size() > 200) lin = lin.substr(0, 200) + "…";
    std::string num = std::to_string(p.linea), hueco(num.size(), ' '), marca;
    int c = 1;
    for (size_t k = 0; k < lin.size() && c < p.col; ++k) {
        const unsigned char ch = static_cast<unsigned char>(lin[k]);
        if ((ch & 0xC0) == 0x80) continue;
        marca += ch == '\t' ? '\t' : ' ';
        ++c;
    }
    return "  " + num + " | " + lin + "\n  " + hueco + " | " + marca + "^\n";
}
inline std::string informe_error(const std::string& fuente, Pos p, const std::string& texto) {
    return (p.linea > 0 ? "error en la línea " + std::to_string(p.linea) + ", columna " + std::to_string(p.col) + ": " : "error: ") + texto + "\n" + marcar(fuente, p);
}
// corre el programa y devuelve todo lo que escribió + cómo terminó; bien = terminó sin error
inline std::string correr(const std::string& fuente, const std::function<void()>& programa, bool& bien) {
    g.trabajo = 0, g.tope = TRABAJO_TOPE, g.profundidad = 0, g.pos = {}, g.salida.clear(), g.recortada = false;
    std::string fin;
    bien = false;
    try {
        programa();
        bien = true;
    } catch (const Fallo& f) {
        fin = informe_error(fuente, f.pos, f.texto);
    } catch (const std::bad_alloc&) {
        fin = informe_error(fuente, g.pos, "se acabó la memoria");
    } catch (const std::exception& e) {
        fin = informe_error(fuente, g.pos, std::string("fallo interno: ") + e.what());
    }
    const uint64_t t = g.trabajo < g.tope ? g.trabajo : g.tope;
    std::string r = g.salida + fin;
    if (bien && g.salida.empty()) r += "(el programa no escribió nada: usa emit(\"nombre\", valor) o print(…))\n";
    return r + "(" + (bien ? "bien" : "se detuvo") + " · trabajo " + miles(t) + " de " + miles(g.tope) + ")";
}

}  // namespace nxr
)NXRT"
