// Nex Gen (Claude) — nucleo/cache_expertos.hpp
// Caché de expertos de UNA capa con C huecos (docs/24 §3). Política por defecto: frecuencia con decaimiento
// (LRFU, Lee et al. 2001; es la política del «torus cache» de Gemini, aquí con el parámetro medido):
//   puntuación(e) = Σ_usos 2^(−(ahora − t_uso)/h)  (se lleva en forma recursiva: crf ← crf·2^(−Δ/h) + 1)
//   se echa al de menor puntuación. El tiempo cuenta PASADAS (tokens en la generación), no llamadas.
// Medido en las rutas reales (mediciones/politicas_cache.cpp, h elegido en el ajuste y evaluado aparte):
//   C = 16: LRU 70,6 % → 74,0 % (h = 32), 11,4 % menos lecturas; C = 32: 82,1 → 84,9 % (h = 128); C = 64: 92,0 → 93,3 %.
//   Belady (cota, sabiendo el futuro): 79,6 / 89,9 / 95,8 %.
// Reglas que garantizan lo mismo que en la medida y punteros válidos:
//   · el historial (crf, último uso) es por EXPERTO (los 256), no por hueco: sobrevive a que lo echen;
//   · nunca se echa a uno pedido en la llamada en curso (sus bytes se están usando);
//   · se prefiere no echar a uno pedido en la pasada en curso (si no queda otro, sí).
// La pasada nueva la anuncia el motor con la lista entera de expertos de la capa (`anunciar`); si no, empieza cuando el
// primer experto pedido no es mayor que el de la llamada anterior (los tramos van en orden creciente, nucleo/qwen4.hpp).
#pragma once
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace ng {

struct CacheExpertos {
    enum class Politica { lru, lfu };
    // h medido para cada tamaño (docs/24 §3); entre medias, el del tamaño medido más cercano por debajo
    static double h_por_defecto(int C) { return C >= 64 ? 256 : C >= 32 ? 128 : 32; }

    int C = 0;
    double h = 32;
    Politica pol = Politica::lfu;
    struct Hueco { int e = -1; uint64_t llamada = 0, pasada = 0; };
    struct Hist { double ult = -1e18, crf = 0; };
    std::vector<Hueco> huecos;
    std::vector<Hist> hist;
    std::vector<int> donde;  // experto → hueco (−1 si no está)
    uint64_t pasada = 0, llamada = 0;
    int ult_e0 = INT_MAX;

    void iniciar(int huecos_, int expertos, Politica p, double h_ = 0) {
        C = huecos_, pol = p, h = h_ > 0 ? h_ : h_por_defecto(huecos_);
        huecos.assign(C, Hueco{});
        hist.assign(expertos, Hist{});
        donde.assign(expertos, -1);
        pasada = llamada = 0, ult_e0 = INT_MAX, anunciada = false;
    }
    // al empezar la pasada de esta capa, con TODOS los expertos que va a pedir: los que ya están quedan protegidos
    // (sin esto, un tramo puede echar a uno que pide el tramo siguiente del mismo token: medido, 71,7 % en vez de 74,0 %
    // con C = 16)
    bool anunciada = false;
    void anunciar(const std::vector<int>& pedidos) {
        ++pasada, anunciada = true;
        for (int e : pedidos)
            if (donde[e] >= 0) huecos[donde[e]].pasada = pasada;
    }
    // al empezar cada llamada con los expertos e0… (si nadie anunció la pasada, se deduce del orden creciente)
    void llamar(int e0) {
        if (!anunciada && e0 <= ult_e0) ++pasada;
        ult_e0 = e0, ++llamada;
    }
    double puntuacion(int e) const {
        const Hist& x = hist[e];
        if (pol == Politica::lru) return x.ult;
        return x.ult < -1e17 ? 0 : x.crf * std::exp2(-(static_cast<double>(pasada) - x.ult) / h);
    }
    // registra el uso de e en la pasada actual (una vez por pasada)
    void usar(int e) {
        Hist& x = hist[e];
        if (x.ult == static_cast<double>(pasada)) return;
        x.crf = (x.ult < -1e17 ? 0 : x.crf * std::exp2(-(static_cast<double>(pasada) - x.ult) / h)) + 1;
        x.ult = static_cast<double>(pasada);
    }
    // hueco de e si está (acierto: se marca); −1 si no
    int buscar(int e) {
        const int s = donde[e];
        if (s < 0) return -1;
        huecos[s].llamada = llamada, huecos[s].pasada = pasada;
        usar(e);
        return s;
    }
    // hueco para e (que no está): uno libre o el de menor puntuación; −1 si todos están en uso en esta llamada.
    // usar_ya = false (traído por predicción, docs/28 §2): no cuenta como uso hasta que se pida de verdad
    int meter(int e, bool usar_ya = true) {
        int v = -1;
        bool v_pasada = true;
        double m = 0;
        for (int s = 0; s < C; ++s) {
            const Hueco& x = huecos[s];
            if (x.e < 0) { v = s; break; }
            if (x.llamada == llamada) continue;
            const bool en_pasada = x.pasada == pasada;
            const double p = puntuacion(x.e);
            // primero los que no son de esta pasada; entre ellos, la menor puntuación
            if (v < 0 || (v_pasada && !en_pasada) || (v_pasada == en_pasada && p < m)) v = s, v_pasada = en_pasada, m = p;
        }
        if (v < 0) return -1;
        if (huecos[v].e >= 0) donde[huecos[v].e] = -1;
        huecos[v] = {e, llamada, pasada};
        donde[e] = v;
        if (usar_ya) usar(e);
        return v;
    }
    // docs/123: cambia el número de huecos entre dos pasadas (nadie usa ahora los bytes). Al encoger se quedan los de mayor
    // puntuación; los que vivían en huecos que desaparecen pasan a otro: devuelve (de, a), y quien llama copia los bytes
    // ANTES de soltar la memoria. El historial es por experto y no se pierde. h_fija: el h dado a mano (0: el del tamaño)
    std::vector<std::pair<int, int>> redimensionar(int nuevo, double h_fija = 0) {
        std::vector<std::pair<int, int>> mover;
        if (nuevo < C) {
            std::vector<int> v;  // los huecos ocupados, de mayor a menor puntuación (a igualdad, el de menor número)
            for (int s = 0; s < C; ++s)
                if (huecos[s].e >= 0) v.push_back(s);
            std::vector<double> p(static_cast<size_t>(C), 0);
            for (int s : v) p[static_cast<size_t>(s)] = puntuacion(huecos[s].e);
            std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return p[static_cast<size_t>(a)] > p[static_cast<size_t>(b)]; });
            for (size_t i = static_cast<size_t>(nuevo); i < v.size(); ++i) donde[huecos[v[i]].e] = -1, huecos[v[i]] = Hueco{};
            int a = 0;
            for (int s = nuevo; s < C; ++s) {
                if (huecos[s].e < 0) continue;
                while (huecos[a].e >= 0) ++a;  // siempre hay: quedan como mucho `nuevo` expertos
                huecos[a] = huecos[s], donde[huecos[a].e] = a, mover.push_back({s, a});
            }
        }
        huecos.resize(static_cast<size_t>(nuevo));
        C = nuevo, h = h_fija > 0 ? h_fija : h_por_defecto(nuevo);
        return mover;
    }
};

}  // namespace ng
