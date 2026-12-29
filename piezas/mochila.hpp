// Nex Gen (Claude) — piezas/mochila.hpp  (pieza desacoplable; docs/75 y docs/76)
// Elegir, con un presupuesto, el conjunto de más valor — y decir cuánto le puede faltar para el óptimo.
//
// Es el núcleo común del RAG (qué líneas de los documentos entran en el mensaje) y de las herramientas (qué líneas de
// la salida de una terminal se le enseñan al modelo). En los dos casos leer cuesta ≈ 0,3 s por token, así que el
// presupuesto son bytes y el valor es la probabilidad de que lo que hace falta esté dentro.
//
// (a) Valor aditivo. Si cada elemento i tiene una probabilidad p_i de ser «el que hace falta» y son excluyentes, la
//     probabilidad de que esté en el conjunto S es Σ_{i∈S} p_i: una mochila 0/1.
// (b) Voraz por densidad p_i / c_i con costes MARGINALES (añadir una línea vecina de otra ya elegida es más barato:
//     comparte cabecera), más la comparación con el mejor elemento solo (así vale al menos la mitad del óptimo cuando
//     los costes son aditivos).
// (c) Certificado por caso (Dantzig 1957, relajación lineal de la mochila): ordenados por densidad con el coste MÍNIMO
//     posible de cada uno, se llena el presupuesto y el último entra en fracción. Ese valor acota el de CUALQUIER
//     conjunto que quepa, porque el coste verdadero de un conjunto nunca baja de la suma de sus costes mínimos. La
//     razón valor/cota dice, para esta consulta concreta, cuánto se pudo haber dejado en la mesa.
// (d) Parada por umbral: si el valor llega a `umbral` se deja de añadir aunque quede presupuesto (el umbral sale de un
//     cuantil conforme: piezas/conforme.hpp).
// Lo que NO hace: decidir los valores (eso es de quien llama) ni garantizar nada si los p_i están mal calibrados.
#pragma once
#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

namespace ng::piezas {

struct Eleccion {
    std::vector<int> elegidos;  // en el orden en que entraron
    double valor = 0;           // Σ de los valores elegidos
    double coste = 0;           // lo gastado (con costes marginales)
    double cota = 0;            // ningún conjunto que quepa en `coste_cota` vale más que esto
    double coste_cota = 0;      // el presupuesto con el que se calculó la cota (lo gastado, o el presupuesto entero)
    bool por_umbral = false;    // paró porque el valor llegó al umbral
};

// cota de Dantzig: máximo de Σ x_i v_i con Σ x_i c_i ≤ B, 0 ≤ x_i ≤ 1. v_i ≥ 0, c_i > 0.
inline double cota_dantzig(const std::vector<double>& valor, const std::vector<double>& coste, const std::vector<int>& candidatos, double presupuesto) {
    std::vector<int> o;
    o.reserve(candidatos.size());
    for (int i : candidatos)
        if (valor[static_cast<size_t>(i)] > 0 && coste[static_cast<size_t>(i)] > 0) o.push_back(i);
    std::sort(o.begin(), o.end(), [&](int a, int b) {
        const double da = valor[static_cast<size_t>(a)] * coste[static_cast<size_t>(b)], db = valor[static_cast<size_t>(b)] * coste[static_cast<size_t>(a)];
        return da != db ? da > db : a < b;
    });
    double v = 0, queda = presupuesto;
    for (int i : o) {
        const double c = coste[static_cast<size_t>(i)];
        if (queda <= 0) break;
        if (c <= queda) v += valor[static_cast<size_t>(i)], queda -= c;
        else { v += valor[static_cast<size_t>(i)] * queda / c; queda = 0; }
    }
    return v;
}

// Costes: `double marginal(int i) const` (lo que costaría añadir i ahora, ≥ coste_min[i]) y `void anadir(int i)`.
// candidatos: los índices que se pueden elegir. umbral: parar cuando el valor llegue ahí (∞ = no parar).
template <class Costes>
Eleccion elegir(const std::vector<double>& valor, const std::vector<double>& coste_min, const std::vector<int>& candidatos, double presupuesto, double umbral,
                Costes& C) {
    Eleccion E;
    std::vector<char> dentro(valor.size(), 0);
    // el mejor elemento solo que quepa (con el estado vacío)
    int unico = -1;
    for (int i : candidatos)
        if (valor[static_cast<size_t>(i)] > 0 && C.marginal(i) <= presupuesto && (unico < 0 || valor[static_cast<size_t>(i)] > valor[static_cast<size_t>(unico)])) unico = i;
    for (;;) {
        if (E.valor >= umbral) { E.por_umbral = true; break; }
        int mejor = -1;
        double dm = 0, cm = 0;
        for (int i : candidatos) {
            const double v = valor[static_cast<size_t>(i)];
            if (dentro[static_cast<size_t>(i)] || v <= 0) continue;
            const double c = C.marginal(i);
            if (c <= 0 || E.coste + c > presupuesto) continue;
            const double d = v / c;
            if (mejor < 0 || d > dm || (d == dm && i < mejor)) mejor = i, dm = d, cm = c;
        }
        if (mejor < 0) break;
        C.anadir(mejor);
        dentro[static_cast<size_t>(mejor)] = 1;
        E.elegidos.push_back(mejor), E.valor += valor[static_cast<size_t>(mejor)], E.coste += cm;
    }
    // el voraz puede perder contra un solo elemento grande: se queda el mejor de los dos (quien llama rehace el estado)
    if (unico >= 0 && valor[static_cast<size_t>(unico)] > E.valor && !E.por_umbral) {
        E.elegidos.assign(1, unico);
        E.valor = valor[static_cast<size_t>(unico)];
        E.coste = -1;  // señal: el estado de costes hay que rehacerlo con sólo ese elemento
    }
    E.coste_cota = E.por_umbral && E.coste > 0 ? E.coste : presupuesto;
    E.cota = cota_dantzig(valor, coste_min, candidatos, E.coste_cota);
    if (E.cota < E.valor) E.cota = E.valor;  // por redondeo
    return E;
}

}  // namespace ng::piezas
