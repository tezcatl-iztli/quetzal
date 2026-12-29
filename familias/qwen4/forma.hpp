// Yóllotl Quetzalcoatl (Claude) — familias/qwen4/forma.hpp  (docs/112: el modelo separado del núcleo)
// La forma del Qwen4-35B-A3B: lo único que el núcleo (nucleo/motor/) necesita saber de este modelo para reservar y
// recorrer. Antes estaba en las líneas 51–56 de nucleo/qwen4.hpp; mismos valores. El motor la contrasta al cargar con la
// cabecera del archivo (nucleo/motor/forma_modelo.hpp): si el archivo es de otra forma, lo dice en vez de calcular basura.
#pragma once

namespace ng::qwen4 {

constexpr int D = 2048, HC = 4, DH = HC * D, CAPAS = 40, EXPERTOS = 256, ACTIVOS = 8, INTER = 512, BAJO = 256;
constexpr int LK = 16, LV = 32, LKD = 128, LVD = 128, LQKV = 2 * LK * LKD + LV * LVD;  // atención lineal: 8192
constexpr int NQ = 16, NKV = 2, HD = 256, ROT = 64;                                    // atención completa
constexpr int EOS = 248044, VOCAB = 248320;
constexpr float EPS = 1e-6f;
constexpr double TETA = 1e7;
// el patrón de capas: atención completa cada cuarta capa (3, 7, …, 39); las demás, atención lineal (Gated DeltaNet)
constexpr bool capa_completa(int l) { return l % 4 == 3; }
constexpr int CAPAS_COMPLETAS = CAPAS / 4, CAPAS_LINEALES = CAPAS - CAPAS_COMPLETAS;
constexpr int CONV = 4;      // núcleo de la convolución corta de la atención lineal
constexpr int CAPA_PLE = 1;  // la capa con la memoria de n-gramas (Engram, «ple»)
constexpr const char* FAMILIA = "qwen4-nxlm2";

}  // namespace ng::qwen4

#include "../../nucleo/motor/forma_modelo.hpp"
namespace ng::qwen4 {
// lo que el núcleo comprueba contra la cabecera del archivo al cargar
inline constexpr motor::FormaModelo forma_modelo() { return {FAMILIA, VOCAB, D, CAPAS, NQ, NKV, HD, EXPERTOS, ACTIVOS, INTER, 4}; }
}  // namespace ng::qwen4
