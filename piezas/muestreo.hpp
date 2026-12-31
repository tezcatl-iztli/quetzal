// Nex Gen (Claude) — piezas/muestreo.hpp  (pieza desacoplable; docs/24 §6)
// Elegir el siguiente token a partir de los logits, de forma REPRODUCIBLE: el token elegido es una función exacta de
// (logits cuantizados, semilla, paso), igual en cualquier equipo, número de hilos u orden de suma.
// Origen: Gemini Nex Gen, `NexGenIntegerSampler`. Escalón sobre el original:
//   · todo lo que decide va en enteros: logit → base 2 en punto fijo Q8 tras restar el máximo; peso = e^(Δ/T) =
//     2^(d/256) por una tabla de 256 entradas de 2^(−k/256) en Q32 y desplazamientos (sin exp de la biblioteca, que
//     cambia entre compiladores);
//   · la suma acumulada va en 64 bits (exacta: ≤ 151 936 pesos < 2^32 cada uno → < 2^50), así que la inversa de la
//     función de distribución no depende del orden de suma;
//   · el azar es por contador (splitmix64(semilla ⊕ paso)): repetir el paso k da el mismo token sin guardar estado;
//   · top-k, top-p (núcleo) y min-p se aplican en enteros; temperatura 0 → argmax (con desempate por índice menor).
// Cota del error de la cuantización: |Δd| ≤ 1/2 en Q8 por logit → el peso de cada token cambia como mucho un factor
// 2^(±1/512) (± 0,14 %), y el cociente de dos pesos 2^(±1/256) (± 0,27 %), respecto a la softmax exacta; la tabla de
// 2^(−k/256) añade ≤ 2^−32 relativo y los pesos con d < −32·256 (prob < 2^−32 del mejor) se toman como 0.
#pragma once
#include "../nucleo/mates.hpp"  // docs/128: mismos bits en Windows y Linux
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace ng::piezas {

struct OpcMuestreo {
    double temperatura = 0.0;  // 0: argmax
    int top_k = 0;             // 0: sin límite
    double top_p = 1.0;        // núcleo: la menor lista cuya masa llega a p
    double min_p = 0.0;        // fuera los de prob < min_p · prob del mejor
    uint64_t semilla = 0;
    // docs/30 §2: tokens permitidos (1 = sí), p. ej. la máscara de piezas/restriccion.hpp. Se muestrea de la
    // I-proyección π_S = π·1_S/π(S) (top-k/top-p/min-p van después, sobre π_S). nullptr o S vacío: sin restricción.
    const uint8_t* permitido = nullptr;
};

namespace detalle_muestreo {
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
// 2^(−k/256)·(2^32 − 1), k = 0…255, redondeado. Es la MISMA tabla en todo equipo: cada valor está a más de 10⁻⁶ de un
// empate de redondeo (comprobado en pruebas/prueba_piezas.cpp), así que cualquier exp2 con error relativo < 10⁻¹⁵
// (double o long double) redondea igual
inline const uint32_t* tabla_exp2() {
    static const auto T = [] {
        std::vector<uint32_t> t(256);
        for (int k = 0; k < 256; ++k) t[k] = static_cast<uint32_t>(std::llround(static_cast<long double>(ng::mates::exp(-static_cast<double>(k) / 256.0 * ng::mates::d::LN2_A)) * 4294967295.0L));
        return t;
    }();
    return T.data();
}
// peso entero de un logit relativo d ≤ 0 en Q8 (d = round(256·(logit − máx)/T)): 2^(d/256) en Q32, 0 si es despreciable
inline uint32_t peso(int64_t d) {
    if (d > 0) d = 0;
    if (d <= -32 * 256) return 0;  // antes de negar: −INT64_MIN no existe (nota de Gemini 2026-12-08 §3)
    const int64_t e = -d;
    const int64_t ent = e >> 8, frac = e & 255;
    if (ent >= 32) return 0;
    return tabla_exp2()[frac] >> ent;
}
}  // namespace detalle_muestreo

// logits en base 2 y Q8 (tras temperatura): d_i = round(256 · log2(e) · (z_i − máx) / T), así e^((z_i − máx)/T) =
// 2^(d_i/256) — lo único en coma flotante, por elemento
// Un logit NaN o −Inf (o uno que con T diminuta saldría de int64) pesa 0; el máximo es el de los finitos. Con logits
// finitos y normales, los mismos bits que antes.
inline std::vector<int64_t> cuantizar_logits(const float* z, int n, double T) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n; ++i)
        if (std::isfinite(z[i])) mx = std::max(mx, z[i]);
    constexpr double log2e = 1.4426950408889634;
    constexpr int64_t nada = -(int64_t{1} << 40);
    std::vector<int64_t> d(n);
    for (int i = 0; i < n; ++i) {
        const double v = 256.0 * log2e * (static_cast<double>(z[i]) - mx) / T;
        d[i] = (std::isfinite(z[i]) && v > -1e15 && v <= 0) ? std::llround(v) : (std::isfinite(z[i]) && v > 0 ? 0 : nada);
    }
    return d;
}

// el token elegido en el paso `paso`
inline int elegir(const float* z, int n, const OpcMuestreo& o, uint64_t paso) {
    using namespace detalle_muestreo;
    // docs/30 §2: con S, sólo cuentan los permitidos (si S está vacío, se ignora)
    const uint8_t* S = o.permitido;
    if (S) {
        bool alguno = false;
        for (int i = 0; i < n && !alguno; ++i) alguno = S[i] != 0;
        if (!alguno) S = nullptr;
    }
    if (o.temperatura <= 0) {
        int b = -1;
        for (int i = 0; i < n; ++i)
            if ((!S || S[i]) && !std::isnan(z[i]) && (b < 0 || z[i] > z[b])) b = i;
        return b;
    }
    // (el máximo para cuantizar es el de los permitidos: los pesos de π_S salen sin perder resolución)
    std::vector<int64_t> d;
    if (S) {
        std::vector<float> zs(z, z + n);
        float mxs = -INFINITY;
        for (int i = 0; i < n; ++i)
            if (S[i]) mxs = std::max(mxs, z[i]);
        for (int i = 0; i < n; ++i)
            if (!S[i]) zs[i] = mxs;  // no influye en el máximo; se quita abajo
        d = cuantizar_logits(zs.data(), n, o.temperatura);
    } else
        d = cuantizar_logits(z, n, o.temperatura);
    // candidatos ordenados por logit (empate: índice menor primero) — orden total, determinista
    std::vector<int> idx;
    idx.reserve(n);
    for (int i = 0; i < n; ++i)
        if (!S || S[i]) idx.push_back(i);
    n = static_cast<int>(idx.size());
    int k = o.top_k > 0 ? std::min(o.top_k, n) : n;
    auto cmp = [&](int a, int b) { return d[a] != d[b] ? d[a] > d[b] : a < b; };
    if (k < n) std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp), idx.resize(k);
    else std::sort(idx.begin(), idx.end(), cmp);
    std::vector<uint64_t> w(idx.size());
    for (size_t i = 0; i < idx.size(); ++i) w[i] = peso(d[idx[i]]);
    // min-p: w_i ≥ min_p · w_0 (en enteros: w_i · 2^20 ≥ round(min_p · 2^20) · w_0)
    if (o.min_p > 0) {
        const uint64_t mp = static_cast<uint64_t>(std::llround(o.min_p * 1048576.0));
        size_t m = 1;
        while (m < w.size() && (w[m] << 20) >= mp * w[0]) ++m;
        w.resize(m), idx.resize(m);
    }
    // top-p: el menor prefijo cuya masa ≥ p · total (p en Q20)
    uint64_t tot = 0;
    for (uint64_t x : w) tot += x;
    if (o.top_p < 1.0) {
        const uint64_t pq = static_cast<uint64_t>(std::llround(o.top_p * 1048576.0));
        uint64_t acc = 0;
        size_t m = 0;
        while (m < w.size()) {
            acc += w[m++];
            if ((static_cast<unsigned __int128>(acc) << 20) >= static_cast<unsigned __int128>(pq) * tot) break;
        }
        w.resize(m), idx.resize(m);
        tot = acc;
    }
    if (tot == 0) return idx[0];
    // inversa de la distribución con un entero uniforme en [0, tot) (multiplicar y desplazar: sin sesgo apreciable,
    // ≤ tot/2^64)
    const uint64_t r = splitmix64(o.semilla ^ splitmix64(paso));
    const uint64_t u = static_cast<uint64_t>((static_cast<unsigned __int128>(r) * tot) >> 64);
    uint64_t acc = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        acc += w[i];
        if (u < acc) return idx[i];
    }
    return idx.back();
}

// ---- docs/34 §2: certificado del MUESTREO ----
// Con una cota β_i del error de cada logit (|z*_i − z_i| ≤ β_i; en el motor, el redondeo del producto de lm_head:
// nucleo/certificado.hpp), ¿elige `elegir` el MISMO token para todo z* de la caja? Si la respuesta es sí, el token
// sale igual con la aritmética exacta: lo que se certifica es la decisión entera (cuantización Q8, top-k, min-p,
// semilla), no sólo el argmax.
// Cómo: cada d*_i = round(c·(z*_i − máx z*)), c = 256·log2(e)/T, queda en un intervalo [dlo_i, dhi_i] (round es
// monótono; el máximo de z* está entre máx(z − β) y máx(z + β)); peso() es monótono, así que w*_i ∈ [wl_i, wh_i].
// El token s sale si y sólo si A ≤ u < A + w_s, con A = la masa de los que van antes que s en el orden (d, índice) y
// u = ⌊r·tot/2⁶⁴⌋: la suma no depende del orden de los de antes, así que basta acotar A, tot y u:
//     A_lo = Σ wl de los que van SEGURO antes y SEGURO en la lista,  A_hi = Σ wh de los que PUEDEN ir antes y estar;
//     tot_lo, tot_hi igual sin «antes»; u_lo, u_hi con tot_lo, tot_hi (⌊r·t/2⁶⁴⌋ es monótono en t).
// Certificado ⇔ s seguro en la lista ∧ A_hi ≤ u_lo ∧ u_hi < A_lo + wl_s. La pertenencia a top-k sale de contar en
// los dlo / dhi ordenados (seguro dentro: menos de k pueden ir antes; puede estar: menos de k van seguro antes); la de
// min-p, del umbral w·2²⁰ ≥ mp·peso(0) (el primero tiene siempre d = 0). Lo que se prepara (intervalos, pesos,
// pertenencias, tot) no depende de la semilla: se hace una vez por paso y cada semilla cuesta una pasada.
// Sin cubrir: top-p < 1 y la restricción `permitido` (cubierto = false). Temperatura 0: el argmax con su desempate.
struct VeredictoMuestreo {
    bool cubierto = false, certificado = false;
    int token = -1;
    int64_t holgura = 0;     // min(u_lo − A_hi, A_lo + wl_s − 1 − u_hi): ≥ 0 ⇔ certificado (en unidades de peso)
    double banda = 0;        // (A_hi − A_lo + u_hi − u_lo + wh_s − wl_s) / tot_lo: la incertidumbre relativa
};

struct CertMuestreo {
    bool cubierto = false, argmax = false;
    int n = 0;
    std::vector<int64_t> dlo, dhi;
    std::vector<uint32_t> wl, wh;
    std::vector<char> in_lo, in_hi;  // seguro en la lista / puede estar
    uint64_t tot_lo = 0, tot_hi = 0;
    std::vector<double> zz, bb;      // para el argmax
    int inseguros = 0;               // tokens con wh > 0 y (dlo ≠ dhi o pertenencia insegura)

    bool preparar(const float* z, int nn, const OpcMuestreo& o, const double* beta) {
        using namespace detalle_muestreo;
        n = nn, cubierto = false, argmax = o.temperatura <= 0, inseguros = 0;
        if (o.permitido || o.top_p < 1.0 || n <= 0) return false;
        for (int i = 0; i < n; ++i)  // Inf/NaN en un logit o en su cota: no se cubre (nota de Gemini 2026-12-08 §3)
            if (!std::isfinite(z[i]) || !std::isfinite(beta[i])) return false;
        if (!std::isfinite(o.temperatura)) return false;
        cubierto = true;
        if (argmax) {
            zz.assign(z, z + n), bb.assign(beta, beta + n);
            return true;
        }
        const double c = 256.0 * 1.4426950408889634 / o.temperatura;
        double mlo = -INFINITY, mhi = -INFINITY;
        for (int i = 0; i < n; ++i) mlo = std::max(mlo, static_cast<double>(z[i]) - beta[i]), mhi = std::max(mhi, static_cast<double>(z[i]) + beta[i]);
        dlo.resize(n), dhi.resize(n), wl.resize(n), wh.resize(n), in_lo.assign(n, 1), in_hi.assign(n, 1);
        for (int i = 0; i < n; ++i) {
            // (el 1e-12 relativo cubre el redondeo de calcular c·(z − máx) en double, en el muestreador y aquí)
            const double vl = c * (static_cast<double>(z[i]) - beta[i] - mhi), vh = c * (static_cast<double>(z[i]) + beta[i] - mlo);
            dlo[i] = std::min<int64_t>(0, std::llround(vl - 1e-12 * (std::fabs(vl) + 1)));
            dhi[i] = std::min<int64_t>(0, std::llround(vh + 1e-12 * (std::fabs(vh) + 1)));
            wl[i] = peso(dlo[i]), wh[i] = peso(dhi[i]);
        }
        const int k = o.top_k > 0 ? std::min(o.top_k, n) : n;
        if (k < n) {  // #{j : dlo_j > dhi_i} ≥ k → seguro fuera; #{j ≠ i : dhi_j ≥ dlo_i} < k → seguro dentro
            std::vector<int64_t> sl(dlo), sh(dhi);
            std::sort(sl.begin(), sl.end()), std::sort(sh.begin(), sh.end());
            for (int i = 0; i < n; ++i) {
                const auto mas_l = sl.end() - std::upper_bound(sl.begin(), sl.end(), dhi[i]);
                const auto mas_h = sh.end() - std::lower_bound(sh.begin(), sh.end(), dlo[i]) - 1;
                in_hi[i] = mas_l < k, in_lo[i] = mas_h < k;
            }
        }
        if (o.min_p > 0) {
            const uint64_t mp = static_cast<uint64_t>(std::llround(o.min_p * 1048576.0)), w0 = peso(0);
            for (int i = 0; i < n; ++i) {
                in_lo[i] = in_lo[i] && (static_cast<uint64_t>(wl[i]) << 20) >= mp * w0;
                in_hi[i] = in_hi[i] && ((static_cast<uint64_t>(wh[i]) << 20) >= mp * w0 || dhi[i] == 0);
            }
        }
        tot_lo = tot_hi = 0;
        for (int i = 0; i < n; ++i) {
            if (in_lo[i]) tot_lo += wl[i];
            if (in_hi[i]) tot_hi += wh[i];
            inseguros += wh[i] > 0 && in_hi[i] && (dlo[i] != dhi[i] || !in_lo[i]);
        }
        return true;
    }

    // el token que `elegir` da con estas opciones (o.semilla, paso) y si es seguro para toda la caja
    VeredictoMuestreo decidir(const float* z, const OpcMuestreo& o, uint64_t paso) const {
        using namespace detalle_muestreo;
        VeredictoMuestreo V;
        V.token = elegir(z, n, o, paso);
        V.cubierto = cubierto;
        if (!cubierto) return V;
        const int s = V.token;
        if (argmax) {  // primero con el máximo: los de índice menor, estrictamente por debajo; los de mayor, ≤
            const double ls = zz[s] - bb[s];
            double peor = INFINITY;
            for (int i = 0; i < n; ++i)
                if (i != s) peor = std::min(peor, ls - (zz[i] + bb[i]) - (i < s ? 1e-300 : 0.0));
            V.certificado = peor >= 0, V.holgura = 0, V.banda = 0;
            return V;
        }
        if (!in_lo[s]) return V;
        uint64_t A_lo = 0, A_hi = 0;
        for (int i = 0; i < n; ++i) {
            if (i == s || !in_hi[i]) continue;
            const bool puede = dhi[i] > dlo[s] || (i < s && dhi[i] >= dlo[s]);
            if (!puede) continue;
            A_hi += wh[i];
            const bool seguro = dlo[i] > dhi[s] || (i < s && dlo[i] >= dhi[s]);
            if (seguro && in_lo[i]) A_lo += wl[i];
        }
        const uint64_t r = splitmix64(o.semilla ^ splitmix64(paso));
        const uint64_t u_lo = static_cast<uint64_t>((static_cast<unsigned __int128>(r) * tot_lo) >> 64);
        const uint64_t u_hi = static_cast<uint64_t>((static_cast<unsigned __int128>(r) * tot_hi) >> 64);
        const int64_t h1 = static_cast<int64_t>(u_lo) - static_cast<int64_t>(A_hi);
        const int64_t h2 = static_cast<int64_t>(A_lo + wl[s]) - 1 - static_cast<int64_t>(u_hi);
        V.holgura = std::min(h1, h2);
        V.certificado = V.holgura >= 0;
        V.banda = static_cast<double>(A_hi - A_lo + (u_hi - u_lo) + (wh[s] - wl[s])) / std::max<uint64_t>(1, tot_lo);
        return V;
    }

    // los tokens que más pesan entre los inseguros (por wh): los que conviene acotar mejor (nivel 1 del motor)
    std::vector<int> a_refinar(size_t max) const {
        std::vector<int> v;
        if (!cubierto || argmax) return v;
        for (int i = 0; i < n; ++i)
            if (wh[i] > 0 && in_hi[i] && (dlo[i] != dhi[i] || !in_lo[i])) v.push_back(i);
        if (v.size() > max) {
            std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(max), v.end(), [&](int a, int b) { return wh[a] != wh[b] ? wh[a] > wh[b] : a < b; });
            v.resize(max);
        }
        std::sort(v.begin(), v.end());
        return v;
    }
};

}  // namespace ng::piezas
