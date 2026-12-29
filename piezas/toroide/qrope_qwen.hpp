// Yóllotl Quetzalcoatl (Claude) — piezas/toroide/qrope_qwen.hpp  (docs/99)
// El núcleo del toroide del usuario (copia literal de phi_procesador/nucleo_phi/qrope_exacto.hpp, en esta carpeta) colocando
// las posiciones de Qwen4 al leer el modelo, sin reentrenar nada.
//
// Qwen4 gira, en sus 10 capas de atención completa, 64 de las 256 dimensiones de cada cabeza: 32 planos, el plano i es el par
// (r[i], r[i+32]) y gira θ_i·posición con θ_i = TETA^(−2i/64), TETA = 10^7.
// El núcleo del usuario gira bloques de 4 números como un cuaternión, v' = e^{iα}·v·e^{jβ}: el plano {(1+k), (i−j)} gira α−β y
// el plano {(1−k), (i+j)} gira α+β. espectro_geometrico(16, TETA) da exactamente α−β = θ_{2k} y α+β = θ_{2k+1}: cada
// cuaternión lleva DOS planos de Qwen (2k y 2k+1). La fase es la del núcleo: K·a mod 2^64 (entera, sin error para ninguna
// posición); el único redondeo es el final (double → float).
//
// Cambio de base (fijo, sin raíces): con u1 = (1+k)/√2, u2 = (i−j)/√2, u3 = (1−k)/√2, u4 = (i+j)/√2,
//     √2·(a1·u1 + b1·u2 + a2·u3 + b2·u4) = (a1+a2) + (b1+b2) i + (b2−b1) j + (a1−a2) k
// y de vuelta a1 = (w+z)/2, a2 = (w−z)/2, b1 = (x−y)/2, b2 = (x+y)/2 (el √2 se cancela: ida sin factor, vuelta con ½, exacto).
// (a1, b1) = plano 2k y (a2, b2) = plano 2k+1 de Qwen.
//
// Con posiciones distintas por plano (M-RoPE de las imágenes, docs/69) el bloque no tiene una sola K: cada plano lleva su fase
// φA = pA·(a−b), φB = pB·(a+b) (mod 2^64) y α = (φA+φB)/2 con el bit de acarreo (65 bits), β = α − φA. Con pA == pB se usa
// tal cual angulos() del núcleo.
#pragma once

#include <cstdint>

#include "qrope_exacto.hpp"

namespace ng::toroide {

constexpr int PLANOS = 32, BLOQUES = PLANOS / 2, MITAD = PLANOS;  // r[i] y r[i + 32]

struct RopeQwen {
    qrope_exacto::EspectroQ e;
    uint64_t cA[BLOQUES], cB[BLOQUES];  // frecuencias de los planos 2k y 2k+1 en vueltas·2^64 (= a−b y a+b del núcleo)
    explicit RopeQwen(double teta) : e(qrope_exacto::espectro_geometrico(BLOQUES, teta)) {
        for (int k = 0; k < BLOQUES; ++k) cA[k] = e.a[k] - e.b[k], cB[k] = e.a[k] + e.b[k];
    }
};

inline const RopeQwen& rope_qwen(double teta = 1e7) {
    static const RopeQwen R(teta);
    return R;
}

// ángulos α, β del bloque k con el plano 2k en la posición pA y el 2k+1 en pB
inline void angulos_planos(const RopeQwen& R, int k, int64_t pA, int64_t pB, double& alfa, double& beta) {
    if (pA == pB) { qrope_exacto::angulos(R.e, k, static_cast<uint64_t>(pA), alfa, beta); return; }  // el núcleo, tal cual
    const uint64_t fA = static_cast<uint64_t>(pA) * R.cA[k], fB = static_cast<uint64_t>(pB) * R.cB[k];
    const uint64_t s = fA + fB, acarreo = s < fA ? 1u : 0u;
    const uint64_t a = (s >> 1) | (acarreo << 63), b = a - fA;
    alfa = qrope_exacto::vueltas_a_radianes(a), beta = qrope_exacto::vueltas_a_radianes(b);
}

// gira las 64 dimensiones rotatorias de una cabeza (r[0..32) y r[32..64)); pos[i] = posición del plano i (nullptr: todas p)
inline void girar(float* r, int64_t p, const int64_t* pos = nullptr) {
    const RopeQwen& R = rope_qwen();
    for (int k = 0; k < BLOQUES; ++k) {
        const int iA = 2 * k, iB = 2 * k + 1;
        const double a1 = r[iA], b1 = r[iA + MITAD], a2 = r[iB], b2 = r[iB + MITAD];
        double al, be;
        angulos_planos(R, k, pos ? pos[iA] : p, pos ? pos[iB] : p, al, be);
        const qrope_exacto::Q w = qrope_exacto::rotar_bloque(qrope_exacto::Q{a1 + a2, b1 + b2, b2 - b1, a1 - a2}, al, be);
        r[iA] = static_cast<float>(0.5 * (w.w + w.z)), r[iB] = static_cast<float>(0.5 * (w.w - w.z));
        r[iA + MITAD] = static_cast<float>(0.5 * (w.x - w.y)), r[iB + MITAD] = static_cast<float>(0.5 * (w.x + w.y));
    }
}

}  // namespace ng::toroide
