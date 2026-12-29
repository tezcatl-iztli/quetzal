// Yóllotl Quetzalcoatl (Claude) — familias/qwen4/plantilla.hpp  (docs/112: el modelo separado del núcleo)
// La plantilla de conversación de Qwen4 (ChatML con <think> vacío) y sus tokens especiales. Antes estaban escritos a mano
// dentro de servir_quetzal (mediciones/qwen4.cpp); mismos textos, así que se tokenizan igual (mismas huellas). Otro modelo
// trae su propia plantilla en su carpeta de familias/.
#pragma once
#include "forma.hpp"

namespace ng::qwen4::plantilla {

constexpr int FIN_TURNO = 248046;          // <|im_end|>
constexpr int FIN_TEXTO = EOS;             // <|endoftext|>
constexpr int FIN_LLAMADA = 248059;        // </tool_call>: la interfaz ejecuta la herramienta y vuelve con la respuesta
constexpr int VISION_ABRE = 248053;        // <|vision_start|>
constexpr int VISION_CIERRA = 248054;      // <|vision_end|>
inline constexpr const char* SISTEMA = "<|im_start|>system\n";
inline constexpr const char* USUARIO = "<|im_start|>user\n";
inline constexpr const char* USUARIO_SIN_SALTO = "<|im_start|>user";
inline constexpr const char* ASISTENTE = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
inline constexpr const char* CIERRE = "<|im_end|>\n";
inline constexpr const char* LLAMADA = "<tool_call>";
inline constexpr const char* RESPUESTA_ABRE = "\n<tool_response>\n";
inline constexpr const char* RESPUESTA_CIERRA = "\n</tool_response>";
// lo que un texto ajeno no puede escribir tal cual (sólo llega como token especial desde el sistema o lo generado)
inline constexpr const char* RESERVADAS[] = {"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"};

}  // namespace ng::qwen4::plantilla
