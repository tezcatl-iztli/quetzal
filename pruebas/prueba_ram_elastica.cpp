// Nex Gen (Claude) — pruebas/prueba_ram_elastica.cpp  (docs/123)
// 1. La decisión (piezas/ram_elastica.hpp) en equipos simulados: no oscila sola, suelta a tiempo y no baja del mínimo.
// 2. La caché (nucleo/cache_expertos.hpp) al cambiar de tamaño: nunca da por presente un experto que no está en su hueco.
// g++ -std=c++20 -O2 -Wall -Wextra -static pruebas/prueba_ram_elastica.cpp -o build/prueba_ram_elastica.exe
#include <cstdio>
#include <random>
#include <set>
#include <string>

#include "../nucleo/cache_expertos.hpp"
#include "../piezas/ram_elastica.hpp"

static int bien = 0, mal = 0;
static void comprobar(bool c, const std::string& que) {
    if (c) ++bien;
    else ++mal, std::printf("FALLA  %s\n", que.c_str());
}

int main() {
    using ng::piezas::RamElastica;
    const double p = 65.3;
    for (double total : {4096.0, 7373.0, 16384.0, 32768.0, 65536.0}) {
        RamElastica R;
        R.preparar(total, p, 8, 256);
        const std::string n = std::to_string(static_cast<int>(total / 1024)) + " GB: ";
        comprobar(R.techo_mb - R.suelo_mb >= 2 * p, n + "techo y suelo separados por dos huecos");
        // sola: con lo demás quieto sube, se para y no vuelve a bajar
        const double otros = total * 0.35, denso = 1800;
        int C = 8, bajadas = 0, cambios_final = 0;
        for (int i = 0; i < 4000; ++i) {
            const double libre = total - otros - denso - C * p;
            const int N = R.decidir(C, std::max(0.0, libre), i * 0.25);
            bajadas += N < C, cambios_final += i > 3000 && N != C;
            C = N;
        }
        const double libre = total - otros - denso - C * p;
        comprobar(bajadas == 0 || C == 8, n + "sola no baja");
        comprobar(cambios_final == 0, n + "sola se queda quieta");
        comprobar(C == 8 || libre >= R.suelo_mb, n + "deja libre el suelo");
        comprobar(C == 256 || C == 8 || libre < R.techo_mb + 2 * p, n + "usa lo que sobra (C = " + std::to_string(C) + ")");
        // otro programa pide de golpe: en UNA decisión se vuelve al suelo o se llega al mínimo
        for (double pide : {300.0, 1500.0, 6000.0, 40000.0}) {
            const double l1 = total - otros - denso - C * p - pide;
            // el sistema nunca dice menos de 0 libres: si falta más que eso, cada paso devuelve al menos el suelo
            const int pasos_max = 1 + static_cast<int>(std::ceil(std::max(0.0, -l1) / R.suelo_mb));
            int N = C, pasos = 0;
            for (double l = l1; pasos < pasos_max; ++pasos) N = R.decidir(N, std::max(0.0, l), 5000 + pasos * 0.25), l = total - otros - denso - N * p - pide;
            const double l2 = total - otros - denso - N * p - pide;
            comprobar(N == 8 || l2 >= R.suelo_mb - 1e-6, n + "salda lo pedido en " + std::to_string(pasos_max) + " paso(s)");
            comprobar(N >= 8 && N <= 256, n + "dentro de los límites");
            comprobar(N == 8 || l2 < R.techo_mb + p || N == C, n + "no suelta de más");
        }
    }
    // al azar: otros programas que entran y salen; nunca sale de los límites ni toma en los 10 s siguientes a soltar
    {
        std::mt19937_64 g(123);
        RamElastica R;
        R.preparar(16384, p, 8, 256);
        double otros = 5000, ult_baja = -1e18;
        int C = 8;
        bool ok = true;
        for (int i = 0; i < 200000; ++i) {
            const double t = i * 0.25;
            if (g() % 40 == 0) otros = 2000 + static_cast<double>(g() % 12000);
            const double libre = std::max(0.0, 16384 - otros - 1800 - C * p);
            const int N = R.decidir(C, libre, t);
            ok = ok && N >= 8 && N <= 256 && !(N > C && t - ult_baja < 10) && N - C <= 4;
            if (N > C) ok = ok && 16384 - otros - 1800 - N * p >= R.suelo_mb;
            if (libre < R.suelo_mb) ult_baja = t;
            C = N;
        }
        comprobar(ok, "200 000 decisiones al azar: límites, calma y suelo");
    }
    // un sistema que recorta: cuando queda poco libre manda a disco parte de los demás, y «libre» sube sin que nadie devuelva nada
    for (double total : {7373.0, 16384.0}) {
        RamElastica R;
        R.preparar(total, p, 8, 256);
        const std::string n = std::to_string(static_cast<int>(total / 1024)) + " GB que recorta: ";
        double pedido = total * 0.45, en_ram = pedido;  // los demás
        int C = 8;
        auto vivir = [&](double t0, int pasos, int& maxC) {
            for (int i = 0; i < pasos; ++i) {
                double libre = total - 1200 - en_ram - C * p;
                if (libre < 0.12 * total) en_ram -= std::min(en_ram * 0.3, 0.05 * total);  // el recorte
                libre = std::max(0.0, total - 1200 - en_ram - C * p);
                C = R.decidir(C, libre, t0 + i * 0.25, pedido), maxC = std::max(maxC, C);
            }
        };
        int m0 = 0, m1 = 0, m2 = 0;
        vivir(0, 2000, m0);
        const int antes = C;
        pedido += 0.3 * total, en_ram += 0.3 * total;
        int c1 = 256;
        for (int i = 0; i < 200; ++i) { int x = 0; vivir(1000 + i * 0.25, 1, x), c1 = std::min(c1, C); }
        vivir(2000, 4000, m1);
        comprobar(c1 < antes || antes == 8, n + "suelta (" + std::to_string(antes) + " a " + std::to_string(c1) + ")");
        comprobar(m1 <= c1, n + "no se queda con lo que el sistema quitó a los demás (" + std::to_string(m1) + ")");
        pedido -= 0.3 * total, en_ram = std::max(0.0, en_ram - 0.3 * total);
        vivir(4000, 4000, m2);
        comprobar(C > c1, n + "recupera cuando el otro termina (" + std::to_string(C) + ")");
        comprobar(C <= c1 + 0.3 * total / p + 1e-9, n + "y no más de lo que el otro devolvió");
    }
    comprobar(RamElastica{}.decidir(20, -1, 0) == 20, "sin medida de RAM no se mueve");
    // la caché: se simulan los bytes de cada hueco (qué experto hay de verdad) y se cambia de tamaño a menudo
    for (auto pol : {ng::CacheExpertos::Politica::lfu, ng::CacheExpertos::Politica::lru}) {
        std::mt19937_64 g(7);
        ng::CacheExpertos L;
        L.iniciar(8, 256, pol);
        std::vector<int> bytes(256, -1);
        bool ok = true, orden = true;
        for (int paso = 0; paso < 30000 && ok; ++paso) {
            if (g() % 5 == 0) {
                const int N = 8 + static_cast<int>(g() % (g() % 3 ? 40 : 249));
                std::vector<std::pair<double, int>> antes;
                for (int s = 0; s < L.C; ++s)
                    if (L.huecos[s].e >= 0) antes.push_back({L.puntuacion(L.huecos[s].e), L.huecos[s].e});
                for (const auto& [de, a] : L.redimensionar(N)) ok = ok && a < N && de >= N, bytes[a] = bytes[de];
                for (int s = N; s < 256; ++s) bytes[s] = -1;  // la memoria devuelta ya no tiene nada
                double peor_dentro = 1e300, mejor_fuera = -1e300;
                for (const auto& [v, e] : antes) (L.donde[e] >= 0 ? peor_dentro : mejor_fuera) = L.donde[e] >= 0 ? std::min(peor_dentro, v) : std::max(mejor_fuera, v);
                orden = orden && mejor_fuera <= peor_dentro;
            }
            std::set<int> u;
            while (u.size() < 8) u.insert(static_cast<int>(std::min<uint64_t>(255, (g() % 256) * (g() % 256) / 256)));
            const std::vector<int> v(u.begin(), u.end());
            L.anunciar(v), L.llamar(v[0]);
            std::vector<int> sitio;
            for (int e : v) sitio.push_back(L.buscar(e));
            for (size_t k = 0; k < v.size(); ++k)
                if (sitio[k] < 0) {
                    sitio[k] = L.meter(v[k]);
                    if (sitio[k] < 0) { ok = false; break; }
                    bytes[sitio[k]] = v[k];
                }
            for (size_t k = 0; k < v.size() && ok; ++k) ok = sitio[k] < L.C && bytes[sitio[k]] == v[k];
            for (int e = 0; e < 256 && ok; ++e) ok = L.donde[e] < 0 || (L.donde[e] < L.C && L.huecos[L.donde[e]].e == e && bytes[L.donde[e]] == e);
        }
        const std::string n = pol == ng::CacheExpertos::Politica::lfu ? "frecuencia" : "LRU";
        comprobar(ok, n + ": 30 000 pasadas con cambios de tamaño, cada hueco tiene su experto");
        comprobar(orden, n + ": al encoger se quedan los más usados");
    }
    std::printf("RAM elástica: %d bien, %d mal\n", bien, mal);
    return mal ? 1 : 0;
}
