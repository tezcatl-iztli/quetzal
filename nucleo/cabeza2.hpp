// Nex Gen (Claude) — nucleo/cabeza2.hpp  (docs/51)
// lm_head en dos etapas con certificado probabilístico: el token voraz EXACTO sin leer lm_head entero.
//
// Problema. lm_head (248 320 × 2048, int8) son 540 MB que se leen en cada token para quedarse con UN índice. Las cotas
// deterministas por normas no podan nada (docs/25, docs/50 §1): las filas son isótropas y ‖w‖‖x‖ ≈ 117 frente a un
// hueco de 1,26. Una cota determinista paga √D; una probabilística sobre el azar de la TABLA, no.
//
// Tabla (en RAM, se construye una vez):
//   · Antes de nada, a cada fila se le resta la FILA MEDIA w̄. Todas las filas comparten una componente grande (el
//     15 % de su energía, medido) justo en la dirección donde los estados tienen menos energía; restarla desplaza
//     todos los logits lo mismo (w̄·x) y no cambia el argmax ni ninguna diferencia. Sin esto, esa componente fija la
//     escala del último tramo (cresta 12 en vez de 3) y el certificado sale 3–4× más ancho (docs/51 §2).
//   · U: base ortonormal de los vectores propios del segundo momento de los estados finales (los estados SÍ están
//     concentrados). Fila girada w' = U·(w − w̄); estado girado x' = U·x; (w − w̄)·x = w'·x'.
//   · Las D columnas giradas van en TRAMOS de ≤ 256 columnas, cada uno con b ∈ {1, 2, 4, 8} bits por columna (n = 2^b
//     niveles). Más bits donde x' lleva la energía: minimizar Σ λ_i/(n_i − 1)² a bits fijos (agua invertida).
//   · Cada coordenada se cuantiza con TEMBLOR SUSTRACTIVO d_i ~ U(−½, ½), uno por columna y común a todas las filas:
//         c = round(w'/paso + (n − 1)/2 + d_i) ∈ [0, n − 1],   ŵ' = (c − (n − 1)/2 − d_i)·paso,   paso = 2R/(n − 1),
//     con R = máx |w'| de la fila en el tramo (no satura). El error ŵ' − w' es entonces uniforme en ±paso/2 e
//     independiente entre columnas, sea cual sea w' (Schuchman 1964).
//   · CLASES DE FILAS (docs/51 §9): hasta 2 formatos de tramos. Las filas «frías» (las que en calibración nunca
//     habrían sido candidatas ni con el formato grueso) van con menos bits. El certificado es fila a fila, así que una
//     fila mal clasificada sólo cuesta candidatos de más, nunca un token distinto.
// Consulta (por token):
//   1. x' = U·x en double; por clase y tramo, y_i = x'_i/(n_i − 1) se redondea a entero de 16 bits (Y_i) con escala
//      S_g. Eso define x'' (el estado que de verdad se consulta); ‖x' − x''‖ se calcula y entra en la holgura.
//   2. Por fila y tramo, la suma ENTERA exacta Σ c·Y (AVX2, pmaddwd). ã_v = Σ_g (2R_vg/S_g)·(Σ c·Y − K_g).
//   3. Certificado: e_v = ã_v − w'_v·x'' es suma de uniformes independientes ⇒ subgaussiana con
//         σ_v² = Σ_g (2R_vg)²·Σ_{i∈g} (Y_i/S_g)²/12,
//      y P(algún |e_v| > κσ_v) ≤ δ con κ = √(2 ln(2V/δ)). Holgura determinista (redondeos y U no exactamente
//      ortogonal): h_v = N_v·(ε_U‖x‖ + ‖x' − x''‖ + γ‖x‖), con N_v ≥ máx(‖w_v‖, ‖w_v − w̄‖).
//      Candidatos: C = {v : ã_v + κσ_v + h_v ≥ máx_u (ã_u − κσ_u − h_u)}.
//   4. El motor rehace el logit EXACTO (su propio núcleo int8, mismos bits) sólo para las filas de C, leídas del
//      disco, y elige. Si C es demasiado grande, hace la pasada completa de siempre.
// Garantía: para cada token, con probabilidad ≥ 1 − δ sobre el temblor de la tabla, el elegido es el mismo que con
// lm_head entero. δ = 10⁻⁹ por token por defecto. La garantía es para estados que no dependen del temblor (los del
// modelo no lo conocen; mientras no haya fallo, la generación es la misma que sin tabla, así que tampoco por rebote).
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace ng::cabeza2 {

constexpr uint32_t MAGIA = 0x3243474E;  // "NGC2"
constexpr int TRAMOS_MAX = 16, CLASES_MAX = 2;
constexpr double GAMMA_MOTOR = 64.0 / 16777216.0;  // cota del redondeo relativo del núcleo int8 de un token (docs/33 §1: profundidad D/64 + 8 ≤ 64)

struct Formato {  // de una clase de filas
    int32_t tramos = 0, filas = 0;
    int32_t bits[TRAMOS_MAX] = {}, cols[TRAMOS_MAX] = {};
    uint64_t bytes_fila = 0;
};
struct Cabecera {  // 4096 bytes en el archivo (versión 3)
    uint32_t magia = MAGIA, version = 3;
    int32_t V = 0, D = 0, clases = 0;
    Formato f[CLASES_MAX];
    double eps_U = 0;        // ‖U·Uᵀ − I‖_F (cota de la norma espectral)
    uint64_t semilla = 0;    // del temblor
    int32_t n_cal = 0;       // estados de calibración
    int32_t centrada = 0;    // 1: a cada fila se le restó la fila media antes de girar
    char origen[256] = {};   // de dónde salió lm_head
};
struct CabeceraV2 {  // la de docs/51 §4 (una sola clase): se sigue leyendo
    uint32_t magia, version;
    int32_t V, D, tramos;
    int32_t bits[TRAMOS_MAX], cols[TRAMOS_MAX];
    double eps_U;
    uint64_t semilla, bytes_fila;
    int32_t n_cal, centrada;
    char origen[256];
};
// un tramo: 1, 2, 4 u 8 bits; ≤ 256 columnas; sus bytes, múltiplo de 32 (una carga AVX2)
inline bool tramo_valido(int bits, int cols) { return (bits == 1 || bits == 2 || bits == 4 || bits == 8) && cols > 0 && cols <= 256 && (cols * bits) % 256 == 0; }
inline bool formato_valido(const Formato& f, int D) {
    if (f.tramos <= 0 || f.tramos > TRAMOS_MAX || f.filas < 0) return false;
    int cols = 0;
    for (int g = 0; g < f.tramos; ++g) {
        if (!tramo_valido(f.bits[g], f.cols[g])) return false;
        cols += f.cols[g];
    }
    return cols == D;
}
inline bool cabecera_valida(const Cabecera& c) {
    if (c.magia != MAGIA || c.version != 3 || c.V <= 0 || c.D <= 0 || c.clases <= 0 || c.clases > CLASES_MAX) return false;
    int64_t filas = 0;
    for (int k = 0; k < c.clases; ++k) {
        if (!formato_valido(c.f[k], c.D)) return false;
        filas += c.f[k].filas;
    }
    return filas == c.V;
}
// «8x64,4x1984» → tramos de ≤ 256 columnas (cada clase de columnas se parte en trozos de 256 y un resto)
inline bool tramos_de_esquema(const std::string& esquema, int D, Formato& f) {
    f.tramos = 0;
    int total = 0;
    for (size_t p = 0; p <= esquema.size();) {
        const size_t q = std::min(esquema.find(',', p), esquema.size());
        const std::string s = esquema.substr(p, q - p);
        const size_t x = s.find('x');
        if (x == std::string::npos) return false;
        const int bits = std::atoi(s.c_str());
        int cols = std::atoi(s.c_str() + x + 1);
        if (cols <= 0) return false;
        total += cols;
        while (cols > 0) {
            const int k = std::min(cols, 256);
            if (f.tramos >= TRAMOS_MAX || !tramo_valido(bits, k)) return false;
            f.bits[f.tramos] = bits, f.cols[f.tramos] = k, ++f.tramos, cols -= k;
        }
        p = q + 1;
    }
    return total == D;
}

struct Clase {
    std::vector<int32_t> fila;      // fila de lm_head de cada una (creciente)
    std::vector<float> R;           // filas × tramos
    uint8_t* cod = nullptr;         // filas × bytes_fila (alineado, fijado en RAM si se puede)
    size_t cod_bytes = 0;
    std::vector<size_t> off;        // byte de cada tramo dentro de la fila (tramos + 1)
    std::vector<int> col0;          // primera columna de cada tramo (tramos + 1)
    std::vector<int16_t> tramo_de;  // tramo de cada columna
    bool fijada = false;
};

struct Tabla {
    Cabecera c;
    std::vector<float> U;        // D × D, fila i = dirección i (energía decreciente)
    std::vector<double> temblor; // D
    std::vector<float> norma;    // V: N_v ≥ máx(‖w_v‖, ‖w_v − w̄‖)
    Clase cl[CLASES_MAX];

    Tabla() = default;
    Tabla(const Tabla&) = delete;
    Tabla& operator=(const Tabla&) = delete;
    ~Tabla() { soltar(); }
    void soltar() {
        for (auto& k : cl) {
            if (!k.cod) continue;
#ifdef _WIN32
            if (k.fijada) VirtualUnlock(k.cod, k.cod_bytes);
            VirtualFree(k.cod, 0, MEM_RELEASE);
#else
            std::free(k.cod);
#endif
            k.cod = nullptr, k.cod_bytes = 0, k.fijada = false;
        }
    }
    // con c.V, c.D, c.clases y los formatos (tramos, bits, cols, filas) puestos: desplazamientos y memoria
    bool reservar() {
        soltar();
        for (int k = 0; k < c.clases; ++k) {
            Formato& f = c.f[k];
            if (!formato_valido(f, c.D)) return false;
            Clase& K = cl[k];
            K.off.assign(f.tramos + 1, 0), K.col0.assign(f.tramos + 1, 0), K.tramo_de.assign(c.D, 0);
            for (int g = 0; g < f.tramos; ++g) {
                K.off[g + 1] = K.off[g] + static_cast<size_t>(f.cols[g]) * f.bits[g] / 8, K.col0[g + 1] = K.col0[g] + f.cols[g];
                for (int i = K.col0[g]; i < K.col0[g + 1]; ++i) K.tramo_de[i] = static_cast<int16_t>(g);
            }
            f.bytes_fila = K.off[f.tramos];
            K.cod_bytes = (static_cast<size_t>(f.filas) * f.bytes_fila + 4095 + 64) / 4096 * 4096;
#ifdef _WIN32
            K.cod = static_cast<uint8_t*>(VirtualAlloc(nullptr, K.cod_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
            K.cod = static_cast<uint8_t*>(std::aligned_alloc(4096, K.cod_bytes));
#endif
            if (!K.cod) return false;
            K.fila.resize(f.filas), K.R.assign(static_cast<size_t>(f.filas) * f.tramos, 0.f);
        }
        return cabecera_valida(c);
    }
    size_t bytes_ram() const {
        size_t b = U.size() * 4 + norma.size() * 4 + temblor.size() * 8;
        for (int k = 0; k < c.clases; ++k) b += cl[k].cod_bytes + cl[k].R.size() * 4 + cl[k].fila.size() * 4;
        return b;
    }
    bool fijada() const {
        for (int k = 0; k < c.clases; ++k)
            if (!cl[k].fijada) return false;
        return true;
    }

    bool guardar(const std::string& ruta) const {
        if (FILE* e = std::fopen(ruta.c_str(), "rb")) { std::fclose(e); std::printf("%s ya existe: no se sobrescribe\n", ruta.c_str()); return false; }
        FILE* f = std::fopen(ruta.c_str(), "wb");
        if (!f) return false;
        std::vector<uint8_t> cab(4096, 0);
        std::memcpy(cab.data(), &c, sizeof c);
        bool ok = std::fwrite(cab.data(), 1, 4096, f) == 4096;
        ok = ok && std::fwrite(U.data(), 4, U.size(), f) == U.size();
        ok = ok && std::fwrite(temblor.data(), 8, temblor.size(), f) == temblor.size();
        ok = ok && std::fwrite(norma.data(), 4, norma.size(), f) == norma.size();
        for (int k = 0; k < c.clases; ++k) {
            const Clase& K = cl[k];
            const size_t n = static_cast<size_t>(c.f[k].filas) * c.f[k].bytes_fila;
            ok = ok && std::fwrite(K.fila.data(), 4, K.fila.size(), f) == K.fila.size();
            ok = ok && std::fwrite(K.R.data(), 4, K.R.size(), f) == K.R.size();
            ok = ok && std::fwrite(K.cod, 1, n, f) == n;
        }
        return std::fclose(f) == 0 && ok;
    }
    bool cargar(const std::string& ruta, bool fijar, std::string* err = nullptr) {
        FILE* f = std::fopen(ruta.c_str(), "rb");
        if (!f) { if (err) *err = "no se puede abrir " + ruta; return false; }
        std::vector<uint8_t> cab(4096);
        bool ok = std::fread(cab.data(), 1, 4096, f) == 4096;
        uint32_t magia = 0, version = 0;
        if (ok) std::memcpy(&magia, cab.data(), 4), std::memcpy(&version, cab.data() + 4, 4);
        ok = ok && magia == MAGIA && (version == 2 || version == 3);
        uint64_t bf[CLASES_MAX] = {};
        if (ok && version == 3) {
            std::memcpy(&c, cab.data(), sizeof c);
            for (int k = 0; k < CLASES_MAX; ++k) bf[k] = c.f[k].bytes_fila;
        } else if (ok) {  // versión 2: una sola clase con todas las filas
            CabeceraV2 v;
            std::memcpy(&v, cab.data(), sizeof v);
            c = Cabecera{};
            c.V = v.V, c.D = v.D, c.clases = 1, c.eps_U = v.eps_U, c.semilla = v.semilla, c.n_cal = v.n_cal, c.centrada = v.centrada;
            std::memcpy(c.origen, v.origen, sizeof c.origen);
            ok = v.tramos > 0 && v.tramos <= TRAMOS_MAX;
            c.f[0].tramos = v.tramos, c.f[0].filas = v.V, bf[0] = v.bytes_fila;
            for (int g = 0; ok && g < v.tramos; ++g) c.f[0].bits[g] = v.bits[g], c.f[0].cols[g] = v.cols[g];
        }
        ok = ok && c.V > 0 && c.D > 0 && c.clases > 0 && c.clases <= CLASES_MAX;
        if (ok) U.resize(static_cast<size_t>(c.D) * c.D), temblor.resize(c.D), norma.resize(c.V);
        ok = ok && reservar();
        for (int k = 0; ok && k < c.clases; ++k) ok = c.f[k].bytes_fila == bf[k];
        if (!ok) { std::fclose(f); if (err) *err = ruta + ": no es una tabla de cabeza2 válida"; return false; }
        ok = std::fread(U.data(), 4, U.size(), f) == U.size() && std::fread(temblor.data(), 8, temblor.size(), f) == temblor.size();
        if (version == 2) {  // U | temblor | R | norma | códigos
            Clase& K = cl[0];
            const size_t n = static_cast<size_t>(c.V) * c.f[0].bytes_fila;
            ok = ok && std::fread(K.R.data(), 4, K.R.size(), f) == K.R.size() && std::fread(norma.data(), 4, norma.size(), f) == norma.size();
            ok = ok && std::fread(K.cod, 1, n, f) == n;
            for (int i = 0; i < c.V; ++i) K.fila[i] = i;
        } else {  // U | temblor | norma | por clase: filas, R, códigos
            ok = ok && std::fread(norma.data(), 4, norma.size(), f) == norma.size();
            for (int k = 0; ok && k < c.clases; ++k) {
                Clase& K = cl[k];
                const size_t n = static_cast<size_t>(c.f[k].filas) * c.f[k].bytes_fila;
                ok = std::fread(K.fila.data(), 4, K.fila.size(), f) == K.fila.size() && std::fread(K.R.data(), 4, K.R.size(), f) == K.R.size() && std::fread(K.cod, 1, n, f) == n;
            }
        }
        std::fclose(f);
        if (!ok) { if (err) *err = ruta + ": tabla truncada"; return false; }
        // valores válidos (una tabla con NaN o con filas repetidas daría candidatos sin sentido, no un error)
        std::vector<char> vista(c.V, 0);
        for (int k = 0; k < c.clases; ++k) {
            for (float v : cl[k].R) ok = ok && std::isfinite(v) && v >= 0;
            for (int32_t v : cl[k].fila) {
                ok = ok && v >= 0 && v < c.V && !vista[v];
                if (ok) vista[v] = 1;
            }
        }
        for (float v : norma) ok = ok && std::isfinite(v) && v >= 0;
        for (double v : temblor) ok = ok && v >= -0.5 && v <= 0.5;
        ok = ok && std::isfinite(c.eps_U) && c.eps_U >= 0 && c.eps_U < 1e-2;
        if (!ok) { if (err) *err = ruta + ": tabla con valores no válidos"; return false; }
#ifdef _WIN32
        if (fijar) {
            size_t total = 0;
            for (int k = 0; k < c.clases; ++k) total += cl[k].cod_bytes;
            SIZE_T mn = 0, mx = 0;
            HANDLE hp = GetCurrentProcess();
            if (GetProcessWorkingSetSize(hp, &mn, &mx)) SetProcessWorkingSetSize(hp, mn + total + (16u << 20), mx + total + (16u << 20));
            for (int k = 0; k < c.clases; ++k) cl[k].fijada = VirtualLock(cl[k].cod, cl[k].cod_bytes) != 0;
        }
#else
        (void)fijar;
#endif
        return true;
    }
};

// bytes de RAM que ocupará la tabla de `ruta` (sólo lee la cabecera); 0 si no es una tabla
inline size_t bytes_ram_de(const std::string& ruta) {
    FILE* f = std::fopen(ruta.c_str(), "rb");
    if (!f) return 0;
    std::vector<uint8_t> cab(4096);
    const bool ok = std::fread(cab.data(), 1, 4096, f) == 4096;
    std::fclose(f);
    if (!ok) return 0;
    uint32_t magia, version;
    std::memcpy(&magia, cab.data(), 4), std::memcpy(&version, cab.data() + 4, 4);
    if (magia != MAGIA) return 0;
    if (version == 2) {
        CabeceraV2 v;
        std::memcpy(&v, cab.data(), sizeof v);
        if (v.V <= 0 || v.D <= 0 || v.tramos <= 0 || v.tramos > TRAMOS_MAX) return 0;
        return static_cast<size_t>(v.V) * (v.bytes_fila + static_cast<size_t>(v.tramos) * 4 + 8) + static_cast<size_t>(v.D) * v.D * 4 + static_cast<size_t>(v.D) * 8;
    }
    Cabecera c;
    std::memcpy(&c, cab.data(), sizeof c);
    if (!cabecera_valida(c)) return 0;
    size_t b = static_cast<size_t>(c.D) * c.D * 4 + static_cast<size_t>(c.V) * 4 + static_cast<size_t>(c.D) * 8;
    for (int k = 0; k < c.clases; ++k) b += static_cast<size_t>(c.f[k].filas) * (c.f[k].bytes_fila + static_cast<size_t>(c.f[k].tramos) * 4 + 4);
    return b;
}

// ----------------------------------------------------------------------------- construcción
// máx |w'| de cada tramo del formato f (redondeado hacia arriba a float): los R de la fila
inline void escalas_fila(const Formato& f, const double* w, float* R) {
    for (int g = 0, c0 = 0; g < f.tramos; c0 += f.cols[g], ++g) {
        double mx = 0;
        for (int i = 0; i < f.cols[g]; ++i) mx = std::max(mx, std::fabs(w[c0 + i]));
        float Rf = static_cast<float>(mx);
        if (static_cast<double>(Rf) < mx) Rf = std::nextafter(Rf, std::numeric_limits<float>::infinity());  // R ≥ máx: no satura
        R[g] = Rf;
    }
}
// códigos de una fila girada (w': D doubles) con el formato de la clase k, en `fila` (bytes_fila); devuelve sus R
inline void cuantizar_fila(const Tabla& T, int k, const double* w, uint8_t* fila, float* R) {
    const Formato& f = T.c.f[k];
    const Clase& K = T.cl[k];
    escalas_fila(f, w, R);
    for (int g = 0; g < f.tramos; ++g) {
        const int b = f.bits[g], C = f.cols[g], n1 = (1 << b) - 1, por_byte = 8 / b;
        const double* wg = w + K.col0[g];
        const double* dg = &T.temblor[K.col0[g]];
        uint8_t* cg = fila + K.off[g];
        std::memset(cg, 0, K.off[g + 1] - K.off[g]);
        if (R[g] <= 0) continue;
        const double paso = 2.0 * static_cast<double>(R[g]) / n1;
        for (int i = 0; i < C; ++i) {
            double cc = std::nearbyint(wg[i] / paso + 0.5 * n1 + dg[i]);
            cc = std::min(static_cast<double>(n1), std::max(0.0, cc));  // (sólo actúa por redondeo en el borde exacto)
            // la columna i del tramo va en el byte i / por_byte, en los bits b·(i % por_byte)
            cg[i / por_byte] |= static_cast<uint8_t>(static_cast<unsigned>(cc) << (b * (i % por_byte)));
        }
    }
}
inline int codigo(const Tabla& T, int k, const uint8_t* fila, int col) {
    const Clase& K = T.cl[k];
    const int g = K.tramo_de[col], i = col - K.col0[g], b = T.c.f[k].bits[g], por_byte = 8 / b;
    return (fila[K.off[g] + i / por_byte] >> (b * (i % por_byte))) & ((1 << b) - 1);
}
// valor reconstruido ŵ' de la columna, de la fila i-ésima de la clase k (para pruebas)
inline double reconstruido(const Tabla& T, int k, int i, int col) {
    const Clase& K = T.cl[k];
    const int g = K.tramo_de[col], n1 = (1 << T.c.f[k].bits[g]) - 1;
    const double paso = 2.0 * static_cast<double>(K.R[static_cast<size_t>(i) * T.c.f[k].tramos + g]) / n1;
    return (codigo(T, k, K.cod + static_cast<size_t>(i) * T.c.f[k].bytes_fila, col) - 0.5 * n1 - T.temblor[col]) * paso;
}

// ----------------------------------------------------------------------------- consulta
struct Consulta {  // de una clase
    // Y entero de 16 bits, por tramo y DESENTRELAZADO: dentro del tramo g (que empieza en col0[g]),
    // Y[col0 + k·(C/por_byte) + j] = Y de la columna por_byte·j + k (el código de esa columna está en el byte j, subposición k)
    std::vector<int16_t> Y;
    double S[TRAMOS_MAX] = {}, K[TRAMOS_MAX] = {}, E[TRAMOS_MAX] = {};  // escala, Σ ((n−1)/2 + d_i)·Y_i y Σ (Y_i/S)²
    double dif = 0;  // ‖x' − x''‖
};
struct Pregunta {
    std::vector<double> xr;  // x' = U·x
    double norma_x = 0, kappa = 0;
    Consulta q[CLASES_MAX];
};
inline double kappa_de(int V, double delta) { return std::sqrt(2.0 * std::log(2.0 * V / delta)); }

// x' (D doubles) → consulta de la clase k
inline void consulta_clase(const Tabla& T, int k, const double* xr, Consulta& q) {
    const Formato& f = T.c.f[k];
    const Clase& K = T.cl[k];
    q.Y.assign(static_cast<size_t>(T.c.D), 0);
    double dif2 = 0;
    for (int g = 0; g < f.tramos; ++g) {
        const int b = f.bits[g], C = f.cols[g], n1 = (1 << b) - 1, por_byte = 8 / b, c0 = K.col0[g];
        // tope de |Y|: la suma entera del tramo no desborda int32: n1·Ymáx·C < 2³¹
        const double tope = std::min(32767.0, std::floor(2147483647.0 / (static_cast<double>(n1) * C)));
        double ymx = 0;
        for (int i = 0; i < C; ++i) ymx = std::max(ymx, std::fabs(xr[c0 + i]) / n1);
        const double S = ymx > 0 ? tope / ymx : 1.0;
        q.S[g] = S;
        double Kg = 0, E = 0;
        for (int i = 0; i < C; ++i) {
            const double Yi = std::nearbyint(xr[c0 + i] / n1 * S);
            const double x2 = Yi / S * n1;  // x''_i
            dif2 += (xr[c0 + i] - x2) * (xr[c0 + i] - x2);
            Kg += (0.5 * n1 + T.temblor[c0 + i]) * Yi, E += (Yi / S) * (Yi / S);
            q.Y[static_cast<size_t>(c0) + static_cast<size_t>(i % por_byte) * (C / por_byte) + i / por_byte] = static_cast<int16_t>(Yi);
        }
        q.K[g] = Kg, q.E[g] = E;
    }
    q.dif = std::sqrt(dif2);
}
// x (D floats) → pregunta (x' en double y la consulta de cada clase)
// para(n, f): reparto en hilos de las filas de U (cada una por su cuenta: mismos bits)
template <typename Para>
inline void preparar(const Tabla& T, const float* x, double delta, Pregunta& P, Para&& para) {
    const int D = T.c.D;
    P.xr.resize(D);
    double nx = 0;
    for (int i = 0; i < D; ++i) nx += static_cast<double>(x[i]) * x[i];
    P.norma_x = std::sqrt(nx);
    para(D, [&](int i0, int i1) { for (int i = i0; i < i1; ++i) {  // x' = U·x, acumulado en double
        const float* u = &T.U[static_cast<size_t>(i) * D];
        __m256d a0 = _mm256_setzero_pd(), a1 = a0;
        for (int k = 0; k < D; k += 8) {
            a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(u + k)), _mm256_cvtps_pd(_mm_loadu_ps(x + k)), a0);
            a1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(u + k + 4)), _mm256_cvtps_pd(_mm_loadu_ps(x + k + 4)), a1);
        }
        const __m256d s = _mm256_add_pd(a0, a1);
        const __m128d h = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
        P.xr[i] = _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
    } });
    for (int k = 0; k < T.c.clases; ++k) consulta_clase(T, k, P.xr.data(), P.q[k]);
    P.kappa = kappa_de(T.c.V, delta);
}

inline void preparar(const Tabla& T, const float* x, double delta, Pregunta& P) {
    preparar(T, x, delta, P, [](int n, auto&& f) { f(0, n); });
}

inline int32_t hsuma_i32(__m256i v) {
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1));
    return _mm_cvtsi128_si32(a);
}
// Σ c·Y de un tramo (suma entera exacta). cg: sus nb bytes (múltiplo de 32); Y: desentrelazado
inline int32_t suma_tramo(const uint8_t* cg, int bits, int nb, const int16_t* Y) {
    const int por_byte = 8 / bits;
    const __m256i mascara = _mm256_set1_epi8(static_cast<char>((1 << bits) - 1));
    __m256i acc = _mm256_setzero_si256();
    for (int j = 0; j < nb; j += 32) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cg + j));
        for (int k = 0; k < por_byte; ++k) {
            // subposición k de cada byte (srl de 16 bits + máscara por byte: los bits que cruzan se enmascaran)
            const __m256i ck = bits == 8 ? v : _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(bits * k)), mascara);
            const int16_t* yk = Y + static_cast<size_t>(k) * nb + j;  // nb = C / por_byte
            const __m256i lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(ck)), hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(ck, 1));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yk))));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yk + 16))));
        }
    }
    return hsuma_i32(acc);
}
// filas [i0, i1) de la clase k: cota superior u_v = ã + κσ + h y cota inferior l_v = ã − κσ − h, en sup[v] e inf[v]
// (v = fila de lm_head; en float, redondeadas hacia fuera)
inline void cotas(const Tabla& T, const Pregunta& P, int k, int i0, int i1, float* sup, float* inf) {
    const Formato& f = T.c.f[k];
    const Clase& K = T.cl[k];
    const Consulta& q = P.q[k];
    const int G = f.tramos;
    double fs[TRAMOS_MAX], fe[TRAMOS_MAX];
    int nb[TRAMOS_MAX];
    for (int g = 0; g < G; ++g) fs[g] = 2.0 / q.S[g], fe[g] = 4.0 * q.E[g] / 12.0, nb[g] = static_cast<int>(K.off[g + 1] - K.off[g]);
    const double hk = T.c.eps_U * P.norma_x + (1.0 + T.c.eps_U) * q.dif + GAMMA_MOTOR * P.norma_x;
    for (int i = i0; i < i1; ++i) {
        const uint8_t* fila = K.cod + static_cast<size_t>(i) * f.bytes_fila;
        const float* R = &K.R[static_cast<size_t>(i) * G];
        const int v = K.fila[i];
        double a = 0, s2 = 0;
        for (int g = 0; g < G; ++g) {
            const double Rg = R[g];
            a += Rg * fs[g] * (static_cast<double>(suma_tramo(fila + K.off[g], f.bits[g], nb[g], &q.Y[static_cast<size_t>(K.col0[g])])) - q.K[g]);
            s2 += Rg * Rg * fe[g];
        }
        const double t = P.kappa * std::sqrt(s2) + static_cast<double>(T.norma[v]) * hk;
        const double holg = 1e-6 * (std::fabs(a) + t) + 1e-30;  // el paso a float, hacia fuera
        sup[v] = static_cast<float>(a + t + holg), inf[v] = static_cast<float>(a - t - holg);
        if (static_cast<double>(sup[v]) < a + t) sup[v] = std::nextafter(sup[v], std::numeric_limits<float>::infinity());
        if (static_cast<double>(inf[v]) > a - t) inf[v] = std::nextafter(inf[v], -std::numeric_limits<float>::infinity());
    }
}
// todas las filas, con un reparto en paralelo (`para(n, f)`: f(a, b) sobre [0, n) por trozos)
template <typename Para>
inline void cotas_todas(const Tabla& T, const Pregunta& P, float* sup, float* inf, Para&& para) {
    for (int k = 0; k < T.c.clases; ++k) {
        const int n = T.c.f[k].filas;
        para((n + 1023) / 1024, [&, k, n](int b0, int b1) { cotas(T, P, k, b0 * 1024, std::min(n, b1 * 1024), sup, inf); });
    }
}

// docs/122: finalistas SIN certificado (para una propuesta que luego comprueba el modelo): los M tokens con mejor nota de la
// tabla entre los de id < limite (el BPE numera antes las uniones más frecuentes) y los de `vistos` (ids ≥ limite que ya
// han salido en el texto). Cribar por columnas no sirve: las direcciones con más energía son casi las mismas para todos.
template <typename Para>
inline std::vector<int> finalistas(const Tabla& T, const Pregunta& P, int limite, const std::vector<int>& vistos, int M, Para&& para) {
    std::vector<std::pair<float, int>> todos;  // (nota, token)
    std::mutex mx;
    const auto mayor = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
    for (int k = 0; k < T.c.clases; ++k) {
        const Formato& f = T.c.f[k];
        const Clase& K = T.cl[k];
        const Consulta& q = P.q[k];
        std::vector<int> filas;  // las filas de esta clase con esos ids altos (K.fila es creciente)
        for (int v : vistos) {
            const auto it = std::lower_bound(K.fila.begin(), K.fila.end(), v);
            if (v >= limite && it != K.fila.end() && *it == v) filas.push_back(static_cast<int>(it - K.fila.begin()));
        }
        const int n0 = static_cast<int>(std::lower_bound(K.fila.begin(), K.fila.end(), limite) - K.fila.begin()), n = n0 + static_cast<int>(filas.size());
        para((n + 255) / 256, [&, n0, n](int b0, int b1) {
            std::vector<std::pair<float, int>> m;  // montículo con los M mejores de este hilo (el peor, arriba)
            for (int r = b0 * 256; r < std::min(n, b1 * 256); ++r) {
                const int i = r < n0 ? r : filas[static_cast<size_t>(r - n0)];
                const uint8_t* fila = K.cod + static_cast<size_t>(i) * f.bytes_fila;
                double s = 0;
                for (int g = 0; g < f.tramos; ++g)
                    s += static_cast<double>(K.R[static_cast<size_t>(i) * f.tramos + g]) * (2.0 / q.S[g]) *
                         (static_cast<double>(suma_tramo(fila + K.off[g], f.bits[g], static_cast<int>(K.off[g + 1] - K.off[g]), &q.Y[static_cast<size_t>(K.col0[g])])) - q.K[g]);
                const std::pair<float, int> a{static_cast<float>(s), K.fila[i]};
                if (static_cast<int>(m.size()) < M) m.push_back(a), std::push_heap(m.begin(), m.end(), mayor);
                else if (a.first > m[0].first) std::pop_heap(m.begin(), m.end(), mayor), m.back() = a, std::push_heap(m.begin(), m.end(), mayor);
            }
            std::lock_guard<std::mutex> g(mx);
            todos.insert(todos.end(), m.begin(), m.end());
        });
    }
    std::sort(todos.begin(), todos.end(), mayor);
    if (static_cast<int>(todos.size()) > M) todos.resize(static_cast<size_t>(M));
    std::vector<int> r;
    for (const auto& t : todos) r.push_back(t.second);
    return r;
}

}  // namespace ng::cabeza2
