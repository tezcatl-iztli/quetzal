// Nex Gen (Claude) — nucleo/memoria_kn.hpp  (docs/53)
// Memoria de conteo EXACTA sobre ids de token: Kneser–Ney modificado interpolado, en línea, en enteros.
//   · Cuentas de n-gramas hasta el orden N (≤ 6) con clave exacta: ids de 18 bits empaquetados en 128 bits (sin
//     colisiones). Órdenes bajos con cuentas de continuación (Kneser–Ney); por contexto, total y n₁, n₂, n₃₊.
//   · Descuentos de Chen–Goodman por orden desde las cuentas de cuentas (Q16; la única división real).
//   · p(v | historia) en Q40 con productos de 128 bits; Σ_v p(v) ≤ 1 (redondeo hacia abajo; medido 1 − 4·10⁻⁷).
//   · Para un argmax exacto sobre todo el vocabulario: todos los ids nunca vistos tienen la MISMA p (su cuenta es 0 en
//     todos los órdenes y los contextos no dependen de v), así que basta mirar `vistos()` y un representante no visto.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace ng::memoria {

using u128 = unsigned __int128;
constexpr int VOCAB = 248320, BOS = 262143, NMAX = 6;
constexpr uint64_t UNO = 1ull << 40;  // Q40

// tabla hash de direccionamiento abierto con clave exacta de 128 bits (0 = vacío)
template <typename V>
struct Tabla {
    std::vector<u128> k;
    std::vector<V> v;
    size_t n = 0, mask = 0;
    Tabla() { crecer(1 << 12); }
    void crecer(size_t cap) {
        std::vector<u128> k2(cap, 0);
        std::vector<V> v2(cap);
        for (size_t i = 0; i < k.size(); ++i)
            if (k[i]) {
                size_t j = h(k[i]) & (cap - 1);
                while (k2[j]) j = (j + 1) & (cap - 1);
                k2[j] = k[i], v2[j] = v[i];
            }
        k.swap(k2), v.swap(v2), mask = cap - 1;
    }
    static size_t h(u128 x) {
        uint64_t a = static_cast<uint64_t>(x) ^ (static_cast<uint64_t>(x >> 64) * 0x9E3779B97F4A7C15ull);
        a ^= a >> 31, a *= 0xBF58476D1CE4E5B9ull, a ^= a >> 29;
        return static_cast<size_t>(a);
    }
    const V* buscar(u128 x) const {
        for (size_t j = h(x) & mask;; j = (j + 1) & mask) {
            if (!k[j]) return nullptr;
            if (k[j] == x) return &v[j];
        }
    }
    V& obtener(u128 x) {
        if ((n + 1) * 10 > k.size() * 7) crecer(k.size() * 2);
        size_t j = h(x) & mask;
        while (k[j] && k[j] != x) j = (j + 1) & mask;
        if (!k[j]) k[j] = x, v[j] = V{}, ++n;
        return v[j];
    }
};

struct Ctx { uint32_t total = 0, n1 = 0, n2 = 0, n3 = 0; };

class MemoriaKN {
public:
    explicit MemoriaKN(int N = 6) : N_(std::clamp(N, 2, NMAX)), hist_(N_ - 1, BOS) {}
    int orden() const { return N_; }
    // clave de los ids s[0..n) con la etiqueta del orden (3 + 6·18 + 3 bits < 128)
    static u128 clave(const int* s, int n, int orden) {
        u128 x = static_cast<u128>(orden);
        for (int i = 0; i < n; ++i) x = (x << 18) | static_cast<u128>(s[i]);
        return (x << 3) | static_cast<u128>(n & 7);
    }
    // longitud del contexto más largo ya visto (el «cubo» de la mezcla); no depende de v
    int cubo() const {
        int c = 0;
        p(0, &c);
        return c;
    }
    // p(v | historia) en Q40, y la longitud del contexto más largo ya visto
    uint64_t p(int v, int* cubo) const {
        const int* h = hist_.data() + hist_.size() - (N_ - 1);
        uint64_t q = UNO / (VOCAB + 1) + 1;  // uniforme (Q40, por arriba: nunca 0)
        int visto = 0;
        for (int n = 1; n <= N_; ++n) {      // de orden 1 (sin contexto) al N
            const int L = n - 1;              // longitud del contexto
            const int* c = h + (N_ - 1 - L);
            const Ctx* cx = ctx_[n].buscar(clave(c, L, n));
            if (!cx || cx->total == 0) break;  // contextos más largos tampoco se han visto
            visto = L;
            int s[NMAX + 1];
            for (int i = 0; i < L; ++i) s[i] = c[i];
            s[L] = v;
            const uint32_t* cv = ng_[n].buscar(clave(s, L + 1, n));
            const uint64_t cnt = cv ? *cv : 0;
            uint64_t D[4];
            descuentos(n, D);  // Q16
            const uint64_t Dc = cnt == 0 ? 0 : D[std::min<uint64_t>(cnt, 3)];
            const u128 num1 = (static_cast<u128>(cnt) << 16) > Dc ? ((static_cast<u128>(cnt) << 16) - Dc) << 24 : 0;  // Q40
            const u128 gam = static_cast<u128>(D[1]) * cx->n1 + static_cast<u128>(D[2]) * cx->n2 + static_cast<u128>(D[3]) * cx->n3;  // Q16
            const u128 num2 = (gam * q) >> 16;                                                                                        // Q40
            q = static_cast<uint64_t>((num1 + num2) / cx->total);
            if (q == 0) q = 1;
        }
        if (cubo) *cubo = visto;
        return q;
    }
    void anadir(int v) {
        // n-grama de orden N con la historia; si es nuevo, el sufijo gana una continuación (Kneser–Ney), y así hacia abajo
        int s[NMAX + 1];
        for (int i = 0; i < N_ - 1; ++i) s[i] = hist_[hist_.size() - (N_ - 1) + i];
        s[N_ - 1] = v;
        for (int n = N_; n >= 1; --n) {
            const int* g = s + (N_ - n);  // los últimos n ids
            uint32_t& c = ng_[n].obtener(clave(g, n, n));
            const uint32_t viejo = c++;
            Ctx& cx = ctx_[n].obtener(clave(g, n - 1, n));
            ++cx.total;
            mover(cx, viejo, c);
            cc_[n][std::min<uint32_t>(viejo, 5)] -= viejo > 0, ++cc_[n][std::min<uint32_t>(c, 5)];
            if (n == 1 && viejo == 0) vistos_.push_back(v);
            if (viejo != 0) break;  // ya existía: los órdenes bajos no ganan continuación
        }
        hist_.push_back(v);
        if (hist_.size() > 4096) hist_.erase(hist_.begin(), hist_.end() - (N_ - 1));
    }
    const std::vector<int>& vistos() const { return vistos_; }  // ids con cuenta > 0 (los únicos con p distinta)
    size_t bytes() const {
        size_t s = vistos_.size() * 4;
        for (int n = 1; n <= N_; ++n) s += ng_[n].k.size() * (16 + 4) + ctx_[n].k.size() * (16 + 16);
        return s;
    }
    size_t entradas() const {
        size_t s = 0;
        for (int n = 1; n <= N_; ++n) s += ng_[n].n + ctx_[n].n;
        return s;
    }

private:
    static void mover(Ctx& c, uint32_t a, uint32_t b) {
        auto quitar = [&](uint32_t x) { if (x == 1) --c.n1; else if (x == 2) --c.n2; else if (x >= 3) --c.n3; };
        auto poner = [&](uint32_t x) { if (x == 1) ++c.n1; else if (x == 2) ++c.n2; else if (x >= 3) ++c.n3; };
        quitar(a), poner(b);
    }
    // Chen–Goodman: Y = n1/(n1+2n2); D1 = 1 − 2Y n2/n1, D2 = 2 − 3Y n3/n2, D3+ = 3 − 4Y n4/n3 (Q16; por defecto
    // 0,5 / 1 / 1,5 si faltan datos). La única división real; se redondea a Q16 y lo demás es entero.
    void descuentos(int n, uint64_t* D) const {
        const double n1 = static_cast<double>(cc_[n][1]), n2 = static_cast<double>(cc_[n][2]), n3 = static_cast<double>(cc_[n][3]), n4 = static_cast<double>(cc_[n][4]);
        double d[4] = {0, 0.5, 1.0, 1.5};
        if (n1 > 0 && n2 > 0 && n3 > 0 && n4 > 0) {
            const double Y = n1 / (n1 + 2 * n2);
            d[1] = 1 - 2 * Y * n2 / n1, d[2] = 2 - 3 * Y * n3 / n2, d[3] = 3 - 4 * Y * n4 / n3;
        }
        for (int i = 1; i < 4; ++i) D[i] = static_cast<uint64_t>(std::lround(std::clamp(d[i], 0.05, static_cast<double>(i)) * 65536.0));
        D[0] = 0;
    }
    int N_;
    std::vector<int> hist_, vistos_;
    Tabla<uint32_t> ng_[NMAX + 1];
    Tabla<Ctx> ctx_[NMAX + 1];
    int64_t cc_[NMAX + 1][6] = {};
};

// calibración de la mezcla: λ efectivo por cubo, Λ_b = Σ_j w_b(j)·λ_j (posterior aprendido con texto real; docs/53 §6)
struct Calibracion {
    int N = 0;
    std::vector<double> lambda;  // N valores (cubos 0 … N−1)
    bool leer(const char* ruta) {
        FILE* f = std::fopen(ruta, "rb");
        if (!f) return false;
        int n = 0;
        bool ok = std::fscanf(f, "%d", &n) == 1 && n >= 2 && n <= NMAX;
        lambda.assign(ok ? n : 0, 0.0);
        for (int i = 0; ok && i < n; ++i) ok = std::fscanf(f, "%lf", &lambda[i]) == 1 && lambda[i] >= 0 && lambda[i] < 1;
        std::fclose(f);
        if (ok) N = n;
        return ok;
    }
};

}  // namespace ng::memoria
