// qrope_exacto.hpp -- codificacion posicional rotatoria (RoPE) sobre bloques de 4 dimensiones con
// cuaterniones, y con fase ENTERA exacta para cualquier posicion de 64 bits.
//
// Operador (por bloque k de 4 numeros, tratado como cuaternion v = w + x i + y j + z k):
//     v' = e^{i alfa_k(K)} (x) v (x) e^{j beta_k(K)}      alfa_k(K) = K*a_k,  beta_k(K) = K*b_k
// DOS lados, no uno: con v' = q(K) (x) v (q = e^{i alfa} e^{j beta}, la forma de la propuesta
// original) q(K1)* q(K2) = e^{-j b1} e^{i da} e^{j b2} depende de la posicion ABSOLUTA (i y j no
// conmutan) y se pierde la propiedad que define a RoPE (medido: el puntaje cambia hasta 16.9 al
// desplazar ambas posiciones). Las multiplicaciones por la izquierda (eje i) conmutan entre si, y
// las de la derecha (eje j) tambien, asi que con dos lados <v1', v2'> depende solo de K2 - K1.
//
// Lo que es, sin adornos: una rotacion doble de R^4. El plano {(1+k)/sqrt2, (i-j)/sqrt2} gira
// alfa-beta y el plano {(1-k)/sqrt2, (i+j)/sqrt2} gira alfa+beta (verificado en el check). Es
// RoPE estandar de 2 planos con frecuencias a-b y a+b en una base fija: misma expresividad, otra
// forma de escribirlo. espectro_geometrico() elige a, b para reproducir el espectro de RoPE
// (theta_i = base^(-2i/d)).
//
// Lo nuevo es la fase: cada frecuencia se DEFINE como un numero diadico de 64 bits en vueltas
// (a_k * 2^-64 vueltas por posicion), y el angulo es K*a_k mod 2^64 -- multiplicacion entera, que
// desborda exactamente en "una vuelta". Sin error para ningun K < 2^64; el unico redondeo es el
// final, al pasar un numero en [0,1) vuelta a punto flotante (<= 2^-53 vueltas en double, <= 2^-24
// en float), independiente de la posicion. Calcular el angulo como (posicion * frecuencia) en
// punto flotante, en cambio, pierde ~1 ulp del producto, que crece con la posicion.

#pragma once

#include "../../nucleo/mates.hpp"  // docs/128: mismos bits en Windows y Linux
#include <cmath>
#include <cstdint>
#include <vector>

namespace qrope_exacto {

constexpr double DOS_PI = 6.283185307179586476925286766559;
constexpr double DOS_A_LA_64 = 18446744073709551616.0;

struct EspectroQ {
    std::vector<uint64_t> a, b;  // por bloque: vueltas por posicion * 2^64 (aritmetica mod 2^64)
};

// frecuencia en radianes por posicion -> diadico de 64 bits en vueltas (negativas: complemento a 2)
inline uint64_t a_diadico(double radianes_por_posicion) {
    const double vueltas = radianes_por_posicion / DOS_PI;
    const double fr = vueltas - std::floor(vueltas);
    const double escalado = fr * DOS_A_LA_64;
    return escalado >= DOS_A_LA_64 ? 0 : static_cast<uint64_t>(escalado);  // fr redondeado a 1.0 == 0 vueltas
}

inline double vueltas_a_radianes(uint64_t t) { return static_cast<double>(t) / DOS_A_LA_64 * DOS_PI; }

// Espectro de RoPE para d = 4*bloques dimensiones: planos i = 0..2*bloques-1 con
// theta_i = base^(-2i/d). El bloque k lleva los planos 2k y 2k+1: alfa-beta = theta_{2k},
// alfa+beta = theta_{2k+1}.
inline EspectroQ espectro_geometrico(int bloques, double base = 10000.0) {
    EspectroQ e;
    const int d = 4 * bloques;
    for (int k = 0; k < bloques; ++k) {
        const double t0 = ng::mates::pow(base, -2.0 * (2 * k) / d), t1 = ng::mates::pow(base, -2.0 * (2 * k + 1) / d);
        e.a.push_back(a_diadico(0.5 * (t0 + t1)));
        e.b.push_back(a_diadico(0.5 * (t1 - t0)));
    }
    return e;
}

// Angulos exactos del bloque k en la posicion K (radianes en [0, 2pi)).
inline void angulos(const EspectroQ& e, int k, uint64_t K, double& alfa, double& beta) {
    alfa = vueltas_a_radianes(K * e.a[static_cast<size_t>(k)]);  // uint64: desborde == mod 1 vuelta
    beta = vueltas_a_radianes(K * e.b[static_cast<size_t>(k)]);
}

struct Q { double w, x, y, z; };

inline Q hamilton(const Q& p, const Q& q) {
    return {p.w * q.w - p.x * q.x - p.y * q.y - p.z * q.z, p.w * q.x + p.x * q.w + p.y * q.z - p.z * q.y,
            p.w * q.y - p.x * q.z + p.y * q.w + p.z * q.x, p.w * q.z + p.x * q.y - p.y * q.x + p.z * q.w};
}

// v' = e^{i alfa} v e^{j beta}
inline Q rotar_bloque(const Q& v, double alfa, double beta) {
    return hamilton(hamilton(Q{ng::mates::cos(alfa), ng::mates::sin(alfa), 0.0, 0.0}, v), Q{ng::mates::cos(beta), 0.0, ng::mates::sin(beta), 0.0});
}

// Rota un vector de 4*bloques numeros (bloque k = componentes 4k..4k+3) a la posicion K.
inline std::vector<double> rotar(const EspectroQ& e, uint64_t K, const std::vector<double>& v) {
    std::vector<double> out(v.size());
    for (size_t k = 0; k < e.a.size(); ++k) {
        double alfa, beta;
        angulos(e, static_cast<int>(k), K, alfa, beta);
        const Q r = rotar_bloque(Q{v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]}, alfa, beta);
        out[4 * k] = r.w; out[4 * k + 1] = r.x; out[4 * k + 2] = r.y; out[4 * k + 3] = r.z;
    }
    return out;
}

}  // namespace qrope_exacto
