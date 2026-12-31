// Nex Gen (Claude) — mediciones/qwen4.cpp
// La pasada hacia delante del Qwen4-35B-A3B (nucleo/qwen4.hpp) sobre el .nexllm v2. Sólo LEE el modelo (docs/15).
//   comprobar <modelo> <tokenizer.json>                  multiplicadores y primos de los n-gramas frente a los del
//                                                        archivo; el tokenizador ida y vuelta
//   ppl       <modelo> <tokenizer.json> <texto> [T] [desde]   perplejidad de T tokens del texto (por defecto 128)
//   generar   <modelo> <tokenizer.json> <prompt> [n]          n tokens a la mayor probabilidad (por defecto 8)
//   opciones de ppl (docs/16): --volcar <carpeta> (entradas del MoE y rutas), --sombra (Kalman diagonal en sombra),
//     --memoria <1|2> <capas|todas> (Kalman diagonal en lugar de la delta), --expertos <x.q9> | --rtn9 (9 niveles)
//     --denso <archivo> (parte densa en el NVMe), --beta c --alfa γ (β ← c·β, α ← α^γ en las capas lineales; docs/17)
//   velocidad <modelo> <tokenizer.json> <texto> <desde> <T0> <n> [--denso f] [--expertos x.q9] [--cache N]  (docs/17)
//             [--verificar 1,2,4,8] [--desempaquetar] (docs/18) [--adelanto] (docs/19: lo denso leído por adelantado)
//             [--residente MB] [--residente-orden inicio|final|repartido] [--no-fijar] [--pequenos] (docs/20: RAM)
//             [--ram MB] (docs/49: reparto solo de MB entre caché y lo denso fijo; en lugar de --cache y --residente)
//             [--cabeza2 tabla] [--cabeza2-delta δ] [--cabeza2-max K] [--cabeza2-comprobar] (docs/51: lm_head en dos
//             etapas con certificado; la tabla la hace build\cabeza2.exe construir)
//             [--denso16] (docs/52: lo denso int8 de las capas con activaciones int16 por bloques; también en ppl)
//             [--perfil] (docs/52: desglose del cálculo por clase de matriz)
//   expertos de 9 niveles: activaciones int16 POR DEFECTO en ppl y velocidad (docs/46, docs/49); --expertos-float
//     vuelve al camino float (huellas de antes del 2026-12-09), --expertos16al el de control alto + bajo
//   docs/58: --oficial (ppl y velocidad) = la configuración oficial; velocidad --prompts <entrada> <salida> (varias
//     indicaciones con el modelo cargado una vez, voraz); ppl --topk <archivo> K (los K mayores por posición)
//   docs/66–67: servidor <modelo o índice .ngc> <tokenizer.json> [--puerto 7374] [--sistema web\quetzal_sistema.txt]
//     [--max-respuesta 1024] [--max-contexto 4096] [--paso-indicacion 1] + las opciones de velocidad: el motor de
//     Quetzal (POST /api/completar con la conversación entera; GET /api/estado), sólo en 127.0.0.1; la página la
//     sirve build\quetzal_web.exe (quetzal.bat arranca los dos con la oficial)
//   docs/89: servidor --aparcar <carpeta>: con "aparcar":1 en una petición, el estado que se deja se guarda en el SSD y
//     vuelve con sus bits cuando la conversación sigue (las subtareas de docs/88). Apagado por defecto.
//   g++ -std=c++20 -O3 -mavx2 -mfma -msse4.2 -Wall -Wextra -static mediciones/qwen4.cpp -o build/qwen4.exe -lws2_32
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "../nucleo/mates.hpp"  // docs/128: mismos bits en Windows y Linux
#include <winsock2.h>  // docs/66 (antes que windows.h)
#include <ws2tcpip.h>
#else
#include "../nucleo/win32_posix.hpp"  // docs/116: el motor en Linux (archivos, E/S solapada, memoria y sockets sobre POSIX)
#endif
#include <array>
#include <cctype>
#include <deque>
#include <cstdio>
#include <filesystem>  // docs/89: el aparcado
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>

#include <set>

#include "../nucleo/bpe.hpp"
#include "../nucleo/cache_expertos.hpp"
#include "../nucleo/contenedor.hpp"
#include "../nucleo/espera_socket.hpp"
#include "../nucleo/json.hpp"
#include "../nucleo/memoria_kn.hpp"
#include "../nucleo/qwen4.hpp"
#include "../familias/qwen4/plantilla.hpp"  // docs/112: la plantilla de conversación, fuera del motor
#include "../nucleo/motor/forma_modelo.hpp"  // docs/112: el núcleo comprueba que el archivo es de la forma del modelo
#include "../nucleo/traza_estados.hpp"
#include "../nucleo/visual.hpp"  // docs/69: la torre visual (código propio)
#include "../nucleo/lente.hpp"
#include "../piezas/alarma.hpp"
#include "../piezas/muestreo.hpp"
#include "../piezas/registro.hpp"
#include "../piezas/simetrica.hpp"
#include "../piezas/covarianza.hpp"
#include "../piezas/metacognicion.hpp"
#include "../piezas/dudas.hpp"
#include "../piezas/alineacion_caliente.hpp"
#include "../piezas/llamadas.hpp"  // docs/96 (C3): llamadas a conectores bien formadas desde el primer token
#include "../piezas/gpu_flotante.hpp"  // docs/97: GPU opcional en la lectura del mensaje (--gpu si)
#include "../piezas/expertos_video.hpp"  // docs/120: los expertos repartidos con la tarjeta de video al escribir (--gpu-expertos)
#include "../piezas/ram_elastica.hpp"  // docs/123: la caché de expertos crece y se encoge con la RAM libre (--ram-elastica)
#include "../piezas/borrador_mtp.hpp"  // docs/122: varios tokens por pasada con la cabeza MTP del modelo (--mtp)
#include "../piezas/bucles.hpp"  // docs/106 (A4): --bucles cortar (motor 107: los números con separadores no son bucles)
#include "../piezas/alfabeto.hpp"  // docs/106 §15 (motor 109): --alfabeto contexto, sin saltos a escrituras que no salen en el contexto
// docs/104 §8.5 (1): el analizador del conector NEXLANG (el mismo código, no una copia) para la gramática de los programas
#include "../herramientas/conectores/nexlang_analisis.hpp"
// el oráculo «nexlang» de llamadas.hpp: sólo actúa si la firma de un parámetro trae "gramatica":"nexlang" (sin eso, nada cambia)
[[maybe_unused]] static const bool gramatica_nexlang =
    (ng::piezas::llamadas::registrar_gramatica("nexlang", +[](std::string_view s) { return nx::prefijo_viable(s); }),
     // docs/104 §8.13 (1), motor 104: «detectar y cerrar». La gramática no corrige tokens (§8.12: así metía basura);
     // cuando el programa ya no tiene arreglo, el motor cierra la llamada y el conector dice el error.
     ng::piezas::llamadas::gramatica_cierra() = true, true);
#ifdef _WIN32
#include <psapi.h>
#endif

using namespace ng;
// docs/58: la configuración oficial (decisión del usuario del 2026-12-10, tras docs/55 §4): lo denso int8, expertos de
// 9 niveles (GPTQ, activaciones int16), atención lineal a 4 bits (GPTQ), lm_head en dos etapas y --ram 2331
// (velocidad: además --adelanto --pequenos). `--oficial` lo pone de una vez; lo que venga después lo cambia.
// docs/61 §4: desde el 2026-12-11 (decisión del usuario) los expertos oficiales son los de 4 bits con GPTQ (.q4e, en
// C: por velocidad; copia en E:\ClaudeNexGen). Los de 9 niveles siguen con --expertos modelos\qwen4\expertos_9n_gptq.q9.
static const char* const OFICIAL_DENSO = "modelos\\qwen4\\denso_int8.nexllm";
// docs/85 (decisión del usuario del 2026-12-14): los expertos oficiales pasan a la rejilla opt8s (escala de mínimo
// error, código −8 y escala con signo; mismo formato .q4e). Los de docs/61 siguen con --expertos modelos\qwen4\expertos_q4_gptq.q4e.
static const char* const OFICIAL_EXPERTOS = "modelos\\qwen4\\expertos_q4_opt8s.q4e";
static const char* const OFICIAL_LINEAL4 = "modelos\\qwen4\\lineal_q4_g64.q4c";
static const char* const OFICIAL_CABEZA2 = "modelos\\qwen4\\cabeza2_8x64_4x1984.tabla";
static constexpr size_t OFICIAL_RAM_MB = 2331;
static double ahora() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// docs/61: formato del archivo de expertos por su cabecera: 9 (.q9, nucleo/q9.hpp), 4 (.q4e, nucleo/q4e.hpp) o 0
static int formato_expertos(const std::string& ruta) {
    q9::Cabecera c{};
    std::FILE* f = std::fopen(ruta.c_str(), "rb");
    if (!f) return 0;
    const bool ok = std::fread(&c, sizeof c, 1, f) == 1;
    std::fclose(f);
    if (ok && c.magia == q9::MAGIA && c.registro == q9::Forma{}.registro()) return 9;
    if (ok && c.magia == q4e::MAGIA && c.registro == q4e::Forma{}.registro()) return 4;
    return 0;
}
static size_t registro_expertos(int bits) { return bits == 4 ? q4e::Forma{}.registro() : q9::Forma{}.registro(); }
// motor 119 (docs/110 §4): la tabla de 16 niveles del archivo de expertos de 4 bits, si la trae (si no, c − 8)
static int8_t g_niveles4[16];
static bool g_hay_niveles4 = false;
// un registro (de cualquiera de los dos formatos) a float: gate_up (2I × D) y down (D × I), girados
static void desempaquetar_experto(int bits, const uint8_t* r, float* gu, float* dn) {
    if (bits == 4 && g_hay_niveles4) {
        q4e::desempaquetar_t(r, 2 * qwen4::INTER, qwen4::D, gu, g_niveles4);
        q4e::desempaquetar_t(r + q4e::Forma{}.bytes_gu(), qwen4::D, qwen4::INTER, dn, g_niveles4);
    } else if (bits == 4) {
        q4e::desempaquetar(r, 2 * qwen4::INTER, qwen4::D, gu);
        q4e::desempaquetar(r + q4e::Forma{}.bytes_gu(), qwen4::D, qwen4::INTER, dn);
    } else {
        q9::desempaquetar(r, 2 * qwen4::INTER, qwen4::D, gu);
        q9::desempaquetar(r + q9::Forma{}.bytes_gu(), qwen4::D, qwen4::INTER, dn);
    }
}

static int abrir(nxlm2::Modelo& M, const char* ruta) {
    std::string err;
    if (!M.abrir(ruta, &err)) { std::printf("error: %s\n", err.c_str()); return 1; }
    std::printf("disco: %s\n", M.perfil().resumen().c_str());
    return 0;
}
// ----------------------------------------------------------------------------- el modelo desde un índice .ngc (docs/23)
// Un contenedor NGCT v2 hecho por mediciones/traspilar.cpp: los tensores (bf16, int8g64, int64, q9fila) se sirven con
// VISTAS nxlm2::Modelo sobre cada archivo (el propio .ngc, el denso, el .nexllm de Gemini…) y los expertos .q9 con su
// (archivo, posición, paso) por capa. La vista «densa» es la del archivo de lm_head; la «principal», la de las tablas
// de n-gramas (si son el mismo archivo, sólo hay una). Lo residente lo decide el nivel RAM del índice.
struct FuenteNgc {
    cont::Contenedor C;
    nxlm2::Modelo principal, denso, denso2;
    bool hay_denso = false;
    struct Exp { uint32_t archivo = 0; uint64_t pos = 0, paso = 0; bool ok = false; };
    std::vector<Exp> exps = std::vector<Exp>(qwen4::CAPAS);
    int bits = 0;  // docs/65: 9 (series «experto .q9») o 4 (series «experto .q4e»); todas las capas igual
    // docs/65: archivos que el motor carga enteros (series de un registro con el archivo entero): .q4c y tabla de cabeza2
    std::string lineal4, cabeza2;
    uint64_t tam_denso = 0;  // bytes del archivo de lm_head (el tope de lo denso fijo en repartir_ram)
    std::map<std::string, uint64_t> en_ram;  // nombre → filas del principio en RAM (UINT64_MAX: todas)
    uint64_t bytes_ram = 0;
    int parciales = 0;
    std::string ruta(uint32_t a) const { return a == 0 ? ruta_ : rutas_[a - 1]; }
    bool abrir(const std::string& r, bool adelanto, std::string* err) {
        ruta_ = r;
        if (!C.abrir(r, err)) return false;
        rutas_.assign(C.archivos().size(), "");
        for (const auto& s : C.series())
            if (s.externa()) rutas_[s.archivo - 1] = C.ruta_de(s);
        // tensores por archivo
        std::map<uint32_t, std::vector<nxlm2::Tensor>> por;
        uint32_t a_lm = UINT32_MAX, a_tab = UINT32_MAX;
        for (const auto& s : C.series()) {
            if (s.formato == cont::Formato::q9experto || s.formato == cont::Formato::q4experto) {
                if (s.capa < 0 || s.capa >= qwen4::CAPAS) continue;
                const int b = s.formato == cont::Formato::q4experto ? 4 : 9;
                if (bits && bits != b) { if (err) *err = "expertos de 9 niveles y de 4 bits mezclados en el índice"; return false; }
                bits = b, exps[s.capa] = {s.archivo, s.pos, s.paso, true};
                continue;
            }
            if (s.formato == cont::Formato::q4c || s.formato == cont::Formato::cabeza2) {
                // el archivo entero: el motor lo abre por su ruta (q4::Contenedor, cabeza2::Tabla, con sus CRC propios)
                if (!s.externa() || s.n != 1 || s.pos != 0 || s.tam != C.archivos()[s.archivo - 1].tam) {
                    if (err) *err = "la serie " + s.nombre + " no es un archivo externo entero";
                    return false;
                }
                (s.formato == cont::Formato::q4c ? lineal4 : cabeza2) = ruta(s.archivo);
                continue;
            }
            uint32_t cod = 0;
            switch (s.formato) {
                case cont::Formato::bf16: cod = 0x0101; break;
                case cont::Formato::int8g64: cod = 0x0102; break;
                case cont::Formato::int64: cod = 0x0403; break;
                case cont::Formato::q9fila: cod = 0x0109; break;
                default: continue;  // (crudo, f32: el motor del Qwen4 no los usa)
            }
            if (s.n != 1) continue;
            nxlm2::Tensor t;
            t.nombre = s.nombre, t.pos = s.pos, t.bytes = s.tam, t.crc = C.crc(s, 0);
            int nd = 0;
            uint64_t e = 1;
            for (int d = 0; d < 4 && s.dims[d]; ++d) t.dim[d] = s.dims[d], e *= s.dims[d], ++nd;
            t.elementos = e, t.codigo = (static_cast<uint32_t>(nd) << 16) | cod;
            if (s.nombre == "lm_head.weight") a_lm = s.archivo;
            if (s.nombre.find("ngram_embedding.shard_") != std::string::npos) a_tab = s.archivo;
            if (s.nivel == cont::Nivel::ram && !s.frio) en_ram[s.nombre] = UINT64_MAX, bytes_ram += (s.tam + 63) / 64 * 64;
            else if (s.filas_ram && !s.frio) en_ram[s.nombre] = s.filas_ram, bytes_ram += (s.tam * s.filas_ram + s.dims[0] - 1) / s.dims[0], ++parciales;
            por[s.archivo].push_back(std::move(t));
        }
        if (a_lm == UINT32_MAX || a_tab == UINT32_MAX) { if (err) *err = "el índice no tiene lm_head o tablas de n-gramas"; return false; }
        for (const auto& [a, v] : por)
            if (a != a_lm && a != a_tab) { if (err) *err = "tensores del motor en un tercer archivo: " + ruta(a); return false; }
        for (int l = 0; l < qwen4::CAPAS; ++l)
            if (!exps[l].ok) { if (err) *err = "faltan los expertos (.q9 o .q4e) de la capa " + std::to_string(l); return false; }
        tam_denso = a_lm ? C.archivos()[a_lm - 1].tam : C.tam_archivo();
        nxlm2::Cabecera cab{};
        cab.magia = 0x4D4C584Eu, cab.version = 2;
        cab.vocab = static_cast<uint32_t>(std::stoul("0" + C.meta("vocab"))), cab.oculto = static_cast<uint32_t>(std::stoul("0" + C.meta("oculto")));
        cab.capas = static_cast<uint32_t>(std::stoul("0" + C.meta("capas")));
        auto perfil = [&](const std::string& rr) {
            const std::string v = cont::detalle_cont::volumen(rr);
            if (!perfiles_.count(v)) perfiles_[v] = perfilar_disco(rr);
            return perfiles_[v];
        };
        if (!principal.vista(ruta(a_tab), cab, por[a_tab], perfil(ruta(a_tab)), err)) return false;
        hay_denso = a_lm != a_tab;
        if (hay_denso) {
            if (!denso.vista(ruta(a_lm), cab, por[a_lm], perfil(ruta(a_lm)), err)) return false;
            if (adelanto && !denso2.vista(ruta(a_lm), cab, por[a_lm], perfil(ruta(a_lm)), err)) return false;
        }
        return true;
    }

private:
    std::string ruta_;
    std::vector<std::string> rutas_;
    std::map<std::string, PerfilDisco> perfiles_;
};
static bool es_ngc(const char* r) {
    const size_t n = std::strlen(r);
    return n > 4 && _stricmp(r + n - 4, ".ngc") == 0;
}

static int tokenizador(TokenizadorBPE& tk, const char* ruta) {
    std::string err;
    const double t0 = ahora();
    if (!tk.cargar(ruta, &err)) { std::printf("tokenizador: %s\n", err.c_str()); return 1; }
    std::printf("tokenizador: %zu ids, %zu fusiones (%.1f s)\n", tk.tam_vocab(), tk.merges(), ahora() - t0);
    return 0;
}

static int comprobar(const char* ruta, const char* rtok) {
    nxlm2::Modelo M;
    if (abrir(M, ruta)) return 1;
    const std::string pe = "model.language_model.layers.1.ple.ple_embedding.";
    const auto mu = M.enteros(*M.buscar(pe + "layer_multipliers")), vt = M.enteros(*M.buscar(pe + "ngram_heads_vocab_sizes")),
               vd = M.enteros(*M.buscar(pe + "ngram_heads_offsets"));
    const auto m2 = qwen4::multiplicadores(), t2 = qwen4::tamanos_cabezas();
    int ok = 0, n = 0;
    for (int i = 0; i < 3; ++i, ++n) ok += mu[i] == m2[i], std::printf("multiplicador %d: archivo %lld, calculado %lld\n", i, (long long)mu[i], (long long)m2[i]);
    int64_t off = 0;
    for (int h = 0; h < 16; ++h, n += 2) {
        ok += vt[h] == t2[h], ok += vd[h] == off;
        off += t2[h];
    }
    std::printf("tamaños y desplazamientos de las 16 cabezas: %s\n", ok == n ? "iguales" : "DISTINTOS");
    std::printf("n-gramas: %d/%d iguales\n", ok, n);
    TokenizadorBPE tk;
    if (tokenizador(tk, rtok)) return 1;
    const std::string s = "Hola, ¿qué tal? El niño comió 3 manzanas y 12 peras.\n\nAdiós<|im_end|>";
    const auto ids = tk.codificar(s);
    std::printf("«%s» → %zu ids:", s.c_str(), ids.size());
    for (int x : ids) std::printf(" %d", x);
    std::printf("\nida y vuelta: %s\n", tk.descodificar(ids) == s ? "igual" : "DISTINTO");
    return ok == n ? 0 : 1;
}

static std::string leer_texto(const char* ruta, size_t desde, size_t n) {
    std::ifstream f(ruta, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(desde));
    std::string s(n, '\0');
    f.read(s.data(), static_cast<std::streamsize>(n));
    s.resize(static_cast<size_t>(f.gcount()));
    // no cortar un carácter UTF-8 a la mitad
    size_t a = 0;
    while (a < s.size() && (static_cast<unsigned char>(s[a]) & 0xC0) == 0x80) ++a;
    size_t b = s.size();
    while (b > a && (static_cast<unsigned char>(s[b - 1]) & 0xC0) == 0x80) --b;
    if (b > a && (static_cast<unsigned char>(s[b - 1]) & 0x80)) --b;
    return s.substr(a, b - a);
}

// opciones de `ppl` (docs/16)
struct Opciones {
    std::string volcar;       // carpeta: x_LL.bin (entrada del MoE, T × 2048 float), rutas.bin, tokens.bin
    bool sombra = false;      // memorias de Kalman diagonal en sombra en cada capa lineal
    int memoria = 0;          // 1 / 2: Kalman diagonal (completa / sólo dirección) en las capas de `capas_memoria`
    std::vector<int> capas_memoria;
    std::string expertos;     // archivo .q9: expertos de 9 niveles (base girada)
    bool rtn9 = false;        // expertos del .nexllm redondeados a 9 niveles al leerlos (giro + paso de mínimo error)
    std::string logp;         // archivo: log p de cada token (double), para comparar ejecuciones token a token
    std::string denso;        // la parte densa en otro NXLM v2 (docs/17)
    std::string argmax;       // archivo: T, los T+1 tokens del texto y la elección voraz en cada posición (docs/18)
    float aj_beta = 1.f, aj_alfa = 1.f;  // β ← c·β, α ← α^γ en todas las capas lineales (docs/17)
    int simular9 = 0;                    // 1: lo denso como a 9 niveles; 2: también lm_head (docs/19, opción 1)
    std::string simular9_solo;           // sólo los tensores cuyo nombre contenga esto
    std::string simular4;                // docs/55: --simular4 a,b,c [--simular4-grupo G]
    int simular4_grupo = 64;
    std::string simular4_gptq;           // docs/55 §3: --simular4-gptq <dir>: los 4 bits de GPTQ (mediciones/gptq4.cpp)
    std::string hess;                    // docs/55 §3: --hess <dir>: acumula H = XᵀX de las entradas de la atención lineal
    std::vector<int> hess_salida;        // docs/111 §5: --hess-salida a,b,c: sólo la de out_proj de esas capas
    int hess_cual = -1;                  // docs/110 §17: --hess-cual N: sólo esa entrada (0 = la de qkv y z) en todas las capas
    std::string lineal4;                 // docs/55 §4: --lineal4 <.q4c>: la atención lineal a 4 bits (GPTQ) de verdad
    // docs/58 (regresión de conducta): --topk <archivo nuevo> K: por posición, log Σ e^z, entropía y los K mayores
    // (id, logit) de la distribución entera (lm_head por trozos)
    std::string topk;
    int topk_k = 32;
    std::string volcar_final;          // archivo: la entrada de lm_head (T × 2048 float), docs/25
    // docs/34 §4: puntuaciones por token para las alarmas (log p, entropía, rutas) y un texto barajado a propósito:
    // --puntuaciones <archivo>, --barajar <ventana> <desde>: desde esa posición, los tokens se barajan en ventanas
    std::string puntuaciones;
    int barajar_w = 0, barajar_desde = 0;
    // docs/36 §1: --volcar-enrutador <archivo>: por token y capa, los 16 primeros del enrutador del núcleo con su logit,
    // el logit exacto (double) con el enrutador bf16 del .nexllm original, la cota de redondeo del producto y la de la
    // cuantización int8; los 9 primeros del enrutador bf16; la ruta del núcleo
    std::string volcar_enrutador;
    bool enrutador_original = false;  // --enrutador-original: el enrutador bf16 del .nexllm aunque haya --denso
    // activaciones int16 en los expertos de 9 niveles (docs/46): 1 por defecto desde docs/49; --expertos-float (0),
    // --expertos16al (2, alto + bajo)
    int expertos_i16 = 1;
    bool denso_i16 = false;           // docs/52: --denso16, lo denso int8 de las capas con activaciones int16 por bloques
    // docs/47 (prueba de tokens): --literal (el archivo entero es el texto; T = sus tokens − 1), --ids <archivo> (la
    // cadena de ids, separados por espacios o saltos, en lugar de codificar), --detalle (por posición: pieza, log p,
    // argmax y su pieza)
    bool literal = false, detalle = false;
    std::string ids_archivo;
    // docs/36 §2: --sesgo-cache h C: caché LRFU de C huecos por capa simulada token a token (la del motor) y sesgo +h
    // (en logits del enrutador) a los expertos que están en ella; h = 0 mide la caché sin cambiar la ruta
    float sesgo_h = -1.f;
    int sesgo_C = 0;
    // docs/36 §3: --podar <archivo>: líneas «capa experto»; esos expertos nunca se eligen (sesgo −∞)
    std::string podar;
    // docs/36 §4: --beta-sorpresa <logp> γ: β del token t por f_t = ((s + ½)/(s̄ + ½))^γ normalizado a media 1, con
    // s = −log p del token t (de una corrida anterior del mismo texto, archivo de --logp) y s̄ su media; t = 0: 1
    std::string beta_sorpresa;
    float beta_gamma = 0.f;
    // docs/37: --atras-filas W: la pasada hacia atrás de las W últimas filas, comprobada contra la de una fila y por
    // diferencias centradas (el logit del token siguiente de la última fila)
    int atras_filas = 0;
    std::string sesgo_logits;  // docs/38: --sesgo-logits <archivo> (40 × 256 float de ajustar-sesgo)
    // docs/56: lente por capa e informe por token. --informe <base> (base.txt, base.tsv, base_lente.tsv; nunca
    // sobrescribe); --lente-ultimos N (las N últimas posiciones van de una en una: lente y atribución; con --informe, 8
    // por defecto); --lente-pos a,b,… (lente en posiciones de la pasada larga: fila p = predice el token p + 1);
    // --informe-gradiente (atribución híbrida de docs/33 §2 en vez del directo real); alarma de docs/34 §4 con la
    // sorpresa: --alarma-cal <puntuaciones.bin> (calibración de otra corrida) o --alarma-n K (los K primeros tokens; 64)
    // y --alarma-c c (100)
    std::string informe;
    int lente_ultimos = -1;
    std::vector<int> lente_pos;
    bool informe_gradiente = false;
    std::string alarma_cal;
    int alarma_n = 64;
    double alarma_c = 100;
    // docs/56 §4: lente ajustada. --lente-entrenar <train.txt> <desde,…> <T> (el último trozo es de validación)
    // --lente-evaluar <test.txt> <desde,…> <T> <N> [--lente-capas a,b,…] [--lente-kappa k,…]
    std::string le_train, le_test;
    std::vector<size_t> le_desde_train, le_desde_test;
    int le_T_train = 0, le_T_test = 0, le_N = 0;
    std::vector<int> le_capas;
    std::vector<double> le_kappa;
};

// docs/36 §1: registro del volcado del enrutador (por capa y token)
constexpr int ENR_P = 16, ENR_9 = 9;
constexpr size_t ENR_REG = ENR_P * 17 + ENR_9 * 5;  // 16 × {u8, 4 × f32} + 9 × {u8, f32}

// docs/55 §4: el contenedor de 4 bits, entero en RAM con su CRC comprobado (vive todo el proceso)
static q4::Contenedor g_lineal4;
// motor 120 (docs/110 §13): --lineal4-sin <trozo,trozo…>: las matrices cuyo nombre contiene alguno de esos trozos NO se
// toman del contenedor de 4 bits: quedan a 8 bits (las de lo denso). Para medir cuáles de las 90 son las sensibles.
// Vacío = todas a 4 bits, como siempre.
static std::string g_lineal4_sin;
static bool cargar_lineal4(const std::string& r, qwen4::Modelo& Q) {
    if (r.empty()) return true;
    const double a = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    if (!g_lineal4.abrir(r)) { std::printf("--lineal4: %s\n", g_lineal4.error.c_str()); return false; }
    if (!g_lineal4_sin.empty()) {
        std::vector<std::string> trozos;
        std::stringstream ss(g_lineal4_sin);
        for (std::string x; std::getline(ss, x, ',');)
            if (!x.empty()) trozos.push_back(x);
        size_t fuera = 0;
        uint64_t bytes8 = 0;
        for (const auto& t : g_lineal4.ts)
            for (const auto& x : trozos)
                if (t.nombre.find(x) != std::string::npos) {
                    if (g_lineal4.idx.erase(t.nombre)) ++fuera, bytes8 += static_cast<uint64_t>(t.N) * t.K;
                    break;
                }
        std::printf("--lineal4-sin %s: %zu de %zu matrices de la atención lineal quedan a 8 bits (%.0f MB a 8 bits)\n", g_lineal4_sin.c_str(), fuera, g_lineal4.ts.size(), bytes8 / 1048576.0);
    }
    Q.lineal4 = &g_lineal4;
    std::printf("atención lineal a 4 bits (GPTQ, docs/55 §4): %s, %zu matrices, %.0f MB en RAM, CRC bien (%.1f s)\n", r.c_str(), g_lineal4.ts.size(),
                g_lineal4.datos.size() / 1048576.0, std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - a);
    return true;
}

static bool escribir(const std::string& ruta, const void* p, size_t n) {
    FILE* f = std::fopen(ruta.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(p, 1, n, f) == n;
    return std::fclose(f) == 0 && ok;
}

// docs/37: comprobación de la pasada hacia atrás de varias filas, sobre la pasada que acaba de hacer `ppl` con la
// cinta de W filas. (1) La fila última frente a la pasada de una fila (deben coincidir: perturbar la última fila no
// cambia las anteriores). (2) Diferencias centradas: el logit del token siguiente de la última fila al sumar ±ε·d al
// estado de una fila anterior justo tras el MoE de una capa, frente a ε·⟨g, d⟩. Devuelve 0 si todo se pudo hacer.
static int comprobar_atras_filas(qwen4::Modelo& Q, qwen4::Estado& E, const std::vector<int>& ids, int T, int W) {
    constexpr int D = qwen4::D, DH = qwen4::DH;
    const int tok = ids[T];
    std::vector<float> wt;
    if (!Q.fila_lm(tok, wt)) return 1;
    std::vector<float> sem(static_cast<size_t>(W) * D, 0.f);
    std::copy(wt.begin(), wt.end(), sem.begin() + static_cast<size_t>(W - 1) * D);
    const std::vector<float> H_base = Q.H_final;
    const auto rutas_base = Q.rutas;
    std::map<int, std::vector<float>> g3, g2;
    std::vector<float> g0;
    double seg = 0;
    if (!Q.atras_filas(E, sem, [&](int p, int l, const std::vector<float>& g) {
            if (p == 3) g3[l] = g;
            else if (p == 2) g2[l] = g;
            else if (p == 0) g0 = g;
        }, &seg)) {
        std::printf("atras_filas falló\n");
        return 1;
    }
    std::printf("\n== docs/37: pasada hacia atrás de %d filas: %.1f s\n", W, seg);
    qwen4::Modelo::Gradientes G;
    if (!Q.atras(E, tok, G)) { std::printf("atras (una fila) falló\n"); return 1; }
    std::printf("una fila: %.1f s\n(1) la última fila frente a la pasada de una fila, ‖Δ‖/‖g‖ tras el MoE y tras la mezcla:\n", G.s);
    double peor = 0;
    for (int l = qwen4::CAPAS - 1; l >= 0; --l) {
        double d3 = 0, n3 = 0, d2 = 0, n2 = 0;
        for (int i = 0; i < DH; ++i) {
            const double a = g3[l][static_cast<size_t>(W - 1) * DH + i], b = G.moe[l][i];
            d3 += (a - b) * (a - b), n3 += b * b;
            const double c = g2[l][static_cast<size_t>(W - 1) * DH + i], e = G.mezcla[l][i];
            d2 += (c - e) * (c - e), n2 += e * e;
        }
        const double r3 = std::sqrt(d3 / std::max(n3, 1e-300)), r2 = std::sqrt(d2 / std::max(n2, 1e-300));
        peor = std::max(peor, std::max(r3, r2));
        if (l % 8 == 7 || l < 2) std::printf("  capa %2d: %.2e  %.2e\n", l, r3, r2);
    }
    std::printf("  peor de las 40 capas: %.2e\n", peor);
    std::printf("(2) ‖g‖ de cada fila tras el MoE (de la primera de la ventana a la última):\n");
    for (int l : {39, 31, 20, 10, 2}) {
        std::printf("  capa %2d:", l);
        for (int w = 0; w < W; ++w) {
            double s = 0;
            for (int i = 0; i < DH; ++i) s += static_cast<double>(g3[l][static_cast<size_t>(w) * DH + i]) * g3[l][static_cast<size_t>(w) * DH + i];
            std::printf(" %.3g", std::sqrt(s));
        }
        std::printf("\n");
    }
    // diferencias centradas
    double z0 = 0;
    if (!Q.logit_mezcla(H_base, wt, z0)) return 1;
    std::mt19937_64 rng(0x37A7);
    std::normal_distribution<double> nd;
    const bool cinta_antes = Q.cinta;
    std::printf("(3) diferencias centradas (logit de «%d» en la última fila = %.4f):\n   capa fila   ε      predicho     medido     error rel.  rutas cambiadas (+/−)\n", tok, z0);
    struct Prueba { int l, w; };
    const std::vector<Prueba> pr = {{39, W - 2}, {31, W - 3}, {24, W / 2}, {17, W - 6}, {10, 1}, {5, 0}, {1, W - 4}};
    for (const auto& p : pr) {
        if (p.w < 0 || p.w >= W - 1) continue;
        std::vector<float> d(DH);
        double nn = 0;
        for (auto& v : d) v = static_cast<float>(nd(rng)), nn += static_cast<double>(v) * v;
        for (auto& v : d) v = static_cast<float>(v / std::sqrt(nn));
        double pred1 = 0;
        for (int i = 0; i < DH; ++i) pred1 += static_cast<double>(g3[p.l][static_cast<size_t>(p.w) * DH + i]) * d[i];
        for (double eps : {0.02, 0.1}) {
            double z[2];
            int cambios[2] = {0, 0};
            for (int sgn = 0; sgn < 2; ++sgn) {
                const float s = static_cast<float>(sgn == 0 ? eps : -eps);
                Q.cinta = true, Q.cinta_filas = 1;  // la cinta de la última fila deja H_final; la de varias filas ya no hace falta
                Q.tras_moe = [&](int l, std::vector<float>& H, int TT) {
                    if (l != p.l) return;
                    float* h = &H[static_cast<size_t>(TT - W + p.w) * DH];
                    for (int i = 0; i < DH; ++i) h[i] += s * d[i];
                };
                qwen4::Estado E2;
                E2.iniciar();
                std::vector<float> x2;
                const bool ok = Q.adelante(E2, std::vector<int>(ids.begin(), ids.begin() + T), x2);
                Q.tras_moe = nullptr;
                if (!ok || !Q.logit_mezcla(Q.H_final, wt, z[sgn])) return 1;
                for (int l = 0; l < qwen4::CAPAS; ++l)
                    for (int t2 = T - W; t2 < T; ++t2)
                        for (int j = 0; j < qwen4::ACTIVOS; ++j)
                            cambios[sgn] += Q.rutas[l][static_cast<size_t>(t2) * qwen4::ACTIVOS + j] != rutas_base[l][static_cast<size_t>(t2) * qwen4::ACTIVOS + j];
            }
            const double med = (z[0] - z[1]) / 2, pred = eps * pred1;
            std::printf("   %4d %4d  %.2f  %11.5f  %11.5f  %9.2e   %d / %d\n", p.l, p.w, eps, pred, med, std::fabs(med - pred) / std::max(std::fabs(med), 1e-12), cambios[0], cambios[1]);
            std::fflush(stdout);
        }
    }
    Q.cinta = cinta_antes, Q.cinta_filas = W;
    return 0;
}

// ============================================================================ docs/38: F, edición de un hecho
// editar <nexllm> <tokenizer> <texto> <ocurrencias> <capa|-1> <n_eval> <control_desde> <control_T> [--denso f] [--expertos f]
//   ocurrencias: líneas «a b» (bytes de <texto>): la ventana que acaba justo antes del hecho; el objetivo es la palabra
//   que sigue en el propio texto (los textos son del corpus, no se escribe ninguno). La primera línea es la que se edita;
//   se evalúan n_eval de las demás (repartidas) y un pasaje de control.
//   1) la capa: la de mayor ‖∂L/∂o‖·‖o‖ en la fila del sujeto (L = Σ log p del objetivo; o = salida del compartido)
//   2) δ sobre o en esa fila, por ascenso con la pasada hacia atrás de varias filas
//   3) la edición de rango uno ΔW = δ·(P k)ᵀ/(kᵀPk + ε) del down_proj del compartido (k = su entrada en esa fila), con
//      P = I (mínima norma) o el proyector sobre los valores propios pequeños de las claves del control (AlphaEdit)
//   4) cada variante: log p del objetivo en la editada y en las demás; perplejidad y rutas cambiadas en el control
static int editar(int argc, char** argv) {
    const char *ruta = argv[2], *rtok = argv[3], *rtexto = argv[4];
    const std::string rocur = argv[5];
    int capa = std::atoi(argv[6]);
    const int n_eval = std::atoi(argv[7]);
    const size_t c_desde = std::strtoull(argv[8], nullptr, 10);
    const int c_T = std::atoi(argv[9]);
    std::string rdenso, rexpertos;
    for (int i = 10; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--denso") rdenso = argv[++i];
        else if (a == "--expertos") rexpertos = argv[++i];
    }
    TokenizadorBPE tk;
    if (tokenizador(tk, rtok)) return 1;
    std::vector<std::pair<size_t, size_t>> oc;
    {
        std::ifstream f(rocur);
        size_t a, b;
        while (f >> a >> b) oc.push_back({a, b});
    }
    if (oc.size() < 2) { std::printf("hacen falta ocurrencias\n"); return 1; }
    // el objetivo: la palabra que sigue a la primera ocurrencia en el texto (con su espacio)
    std::string objetivo;
    {
        const std::string s = leer_texto(rtexto, oc[0].second, 64);
        size_t i = 0;
        while (i < s.size() && s[i] == ' ') ++i;
        size_t j = i;
        while (j < s.size() && (std::isalpha(static_cast<unsigned char>(s[j])) || (static_cast<unsigned char>(s[j]) & 0x80))) ++j;
        objetivo = s.substr(0, j);
    }
    std::printf("objetivo (del texto): «%s»\n", objetivo.c_str());
    nxlm2::Modelo M, Dn;
    if (abrir(M, ruta)) return 1;
    qwen4::Modelo Q(M);
    if (!rdenso.empty()) {
        if (abrir(Dn, rdenso.c_str())) return 1;
        Q.denso = &Dn;
    }
    FILE* fq = nullptr;
    q9::Forma forma;
    std::vector<uint8_t> buf;
    if (!rexpertos.empty()) {
        fq = std::fopen(rexpertos.c_str(), "rb");
        q9::Cabecera c{};
        if (!fq || std::fread(&c, sizeof(c), 1, fq) != 1 || c.magia != q9::MAGIA || static_cast<uint64_t>(c.registro) != forma.registro()) {
            std::printf("archivo de expertos no válido\n");
            return 1;
        }
        std::setvbuf(fq, nullptr, _IONBF, 0);
        Q.girados = true;
        Q.fuente_expertos = [&](int l, int e0, int n, float* gu, float* dn) {
            buf.resize(static_cast<size_t>(n) * forma.registro());
            if (_fseeki64(fq, static_cast<long long>(forma.desplazamiento(l, e0)), SEEK_SET) != 0) return false;
            if (std::fread(buf.data(), 1, buf.size(), fq) != buf.size()) return false;
            for (int k = 0; k < n; ++k) {
                const uint8_t* r = buf.data() + static_cast<size_t>(k) * forma.registro();
                q9::desempaquetar(r, 2 * qwen4::INTER, qwen4::D, gu + static_cast<size_t>(k) * 2 * qwen4::INTER * qwen4::D);
                q9::desempaquetar(r + forma.bytes_gu(), qwen4::D, qwen4::INTER, dn + static_cast<size_t>(k) * qwen4::D * qwen4::INTER);
            }
            return true;
        };
    }
    constexpr int D = qwen4::D, DH = qwen4::DH, HC = qwen4::HC, NI = qwen4::INTER;
    // una ocurrencia: ids de la ventana + objetivo, n = tokens de la ventana, m = del objetivo
    struct Caso { std::vector<int> ids; int n = 0, m = 0; };
    auto caso = [&](size_t k) {
        Caso c;
        const std::string p = leer_texto(rtexto, oc[k].first, oc[k].second - oc[k].first);
        const auto ip = tk.codificar(p);
        c.ids = tk.codificar(p + objetivo);
        int n = 0;
        while (n < static_cast<int>(ip.size()) && n < static_cast<int>(c.ids.size()) && ip[n] == c.ids[n]) ++n;
        c.n = n, c.m = static_cast<int>(c.ids.size()) - n;
        return c;
    };
    // log p del objetivo (suma de sus m tokens) con la edición que haya puesta
    auto logp_caso = [&](const Caso& c, double& L) {
        const int T = c.n + c.m - 1;
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> x;
        if (!Q.adelante(E, std::vector<int>(c.ids.begin(), c.ids.begin() + T), x)) return false;
        std::vector<double> lp;
        std::vector<int> mejor;
        if (!Q.cabeza(x, T, std::vector<int>(c.ids.begin() + 1, c.ids.begin() + T + 1), lp, mejor)) return false;
        L = 0;
        for (int r = c.n - 1; r < T; ++r) L += lp[r];
        return true;
    };
    const Caso ce = caso(0);
    std::printf("ocurrencia editada: %d tokens de ventana, objetivo en %d tokens\n", ce.n, ce.m);
    std::vector<size_t> ev;
    for (int i = 1; i <= n_eval; ++i) ev.push_back(1 + (oc.size() - 2) * static_cast<size_t>(i - 1) / std::max(1, n_eval - 1));
    std::vector<Caso> ce_ev;
    for (size_t k : ev) ce_ev.push_back(caso(k));
    // ---- antes de editar
    std::vector<double> L0(ev.size());
    double Le0 = 0;
    if (!logp_caso(ce, Le0)) return 1;
    for (size_t i = 0; i < ev.size(); ++i)
        if (!logp_caso(ce_ev[i], L0[i])) return 1;
    std::printf("antes: log p del objetivo en la editada %.3f (p = %.4f); en %zu más, media %.3f\n", Le0, ng::mates::exp(Le0), ev.size(),
                std::accumulate(L0.begin(), L0.end(), 0.0) / L0.size());
    // ---- pasada con cinta de las filas del objetivo, semillas de log p y gradiente en la fila del sujeto
    const int T = ce.n + ce.m - 1, W = std::max(2, ce.m), s = ce.n - 1, ws = s - (T - W);
    Q.cinta = true, Q.cinta_filas = W, Q.cinta_nueve = false;
    std::vector<float> delta(D, 0.f);
    int capa_d = -1;  // la capa donde se suma δ (−1: ninguna)
    Q.al_compartido = [&](int l, const std::vector<float>&, std::vector<float>& o, int TT) {
        if (l == capa_d && TT == T)
            for (int i = 0; i < D; ++i) o[static_cast<size_t>(s) * D + i] += delta[i];
    };
    auto paso = [&](double& L, std::vector<std::vector<float>>& g_o, std::vector<std::vector<float>>& o_s, std::vector<std::vector<float>>& k_s) {
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> x;
        if (!Q.adelante(E, std::vector<int>(ce.ids.begin(), ce.ids.begin() + T), x)) return false;
        std::vector<int> toks(W, 0);
        std::vector<float> peso(W, 0.f);
        for (int w = 0; w < W; ++w) {
            const int r = T - W + w;
            if (r >= ce.n - 1) toks[w] = ce.ids[r + 1], peso[w] = 1.f;
        }
        std::vector<float> G;
        std::vector<double> lp;
        if (!Q.semillas_logp(&x[static_cast<size_t>(T - W) * D], W, toks, peso, G, lp)) return false;
        L = 0;
        for (int w = 0; w < W; ++w) L += peso[w] * lp[w];
        g_o.assign(qwen4::CAPAS, {}), o_s.assign(qwen4::CAPAS, {}), k_s.assign(qwen4::CAPAS, {});
        return Q.atras_filas(E, G, [&](int p, int l, const std::vector<float>& g) {
            if (p != 3) return;
            float inj[HC];
            float a;
            std::vector<float> h, o;
            if (!Q.cinta_compartido(ws, l, inj, a, h, o)) return;
            std::vector<float> v(D);
            for (int i = 0; i < D; ++i) {
                float t = 0;
                for (int c = 0; c < HC; ++c) t += inj[c] * g[static_cast<size_t>(ws) * DH + c * D + i];
                v[i] = a * t;
            }
            g_o[l] = std::move(v), o_s[l] = std::move(o), k_s[l] = std::move(h);
        });
    };
    double L = 0;
    std::vector<std::vector<float>> g_o, o_s, k_s;
    if (!paso(L, g_o, o_s, k_s)) { std::printf("fallo en la pasada hacia atrás\n"); return 1; }
    auto norma = [](const std::vector<float>& v) { double s2 = 0; for (float a : v) s2 += static_cast<double>(a) * a; return std::sqrt(s2); };
    std::printf("\ncapa   ‖∂L/∂o‖    ‖o‖     producto (fila del sujeto)\n");
    double mejor = -1;
    for (int l = 0; l < qwen4::CAPAS; ++l) {
        if (g_o[l].empty()) continue;
        const double a = norma(g_o[l]), b = norma(o_s[l]);
        if (l % 2 == 0) std::printf("%4d  %9.4g  %8.4g  %9.4g\n", l, a, b, a * b);
        if (capa < 0 && l >= 3 && l <= 30 && a * b > mejor) mejor = a * b, capa_d = l;
    }
    if (capa >= 0) capa_d = capa;
    capa = capa_d;
    std::printf("capa elegida: %d\n", capa);
    const std::vector<float> o0 = o_s[capa], k0 = k_s[capa];
    // ---- δ por ascenso normalizado (paso adaptativo)
    const double no = norma(o0);
    double lr = 0.25 * no, Lprev = L;
    std::vector<float> dprev = delta;
    std::printf("\npaso  log p obj.   p      ‖δ‖/‖o‖\n   0  %9.4f  %.4f  0\n", L, ng::mates::exp(L));
    for (int it = 1; it <= 12; ++it) {
        const auto& g = g_o[capa];
        const double ng_ = norma(g);
        if (ng_ <= 0) break;
        dprev = delta;
        for (int i = 0; i < D; ++i) delta[i] += static_cast<float>(lr * g[i] / ng_);
        if (norma(delta) > 10 * no) break;
        if (!paso(L, g_o, o_s, k_s)) return 1;
        if (L < Lprev) {  // retrocede y paso a la mitad
            delta = dprev, lr *= 0.5;
            if (!paso(L, g_o, o_s, k_s)) return 1;
        } else
            lr *= 1.2;
        Lprev = L;
        std::printf("%4d  %9.4f  %.4f  %.3f\n", it, L, ng::mates::exp(L), norma(delta) / no);
        std::fflush(stdout);
        if (ng::mates::exp(L / ce.m) > 0.95) break;
    }
    Q.al_compartido = nullptr, Q.cinta = false, Q.cinta_filas = 1, capa_d = -1;
    // ---- claves del control (y la corrida base del control: rutas y log p)
    std::vector<float> Kc;
    auto control = [&](const std::function<void(int, const std::vector<float>&, std::vector<float>&, int)>& gancho, double& ppl_c, std::vector<std::vector<int>>& rutas_c) {
        TokenizadorBPE& t2 = tk;
        auto ids = t2.codificar(leer_texto(rtexto, c_desde, static_cast<size_t>(c_T) * 12));
        ids.resize(c_T + 1);
        Q.al_compartido = gancho;
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> x;
        const bool ok = Q.adelante(E, std::vector<int>(ids.begin(), ids.begin() + c_T), x);
        Q.al_compartido = nullptr;
        if (!ok) return false;
        rutas_c = Q.rutas;
        std::vector<double> lp;
        std::vector<int> mj;
        if (!Q.cabeza(x, c_T, std::vector<int>(ids.begin() + 1, ids.end()), lp, mj)) return false;
        double sum = 0;
        for (double v : lp) sum += v;
        ppl_c = ng::mates::exp(-sum / c_T);
        return true;
    };
    double ppl0 = 0;
    std::vector<std::vector<int>> rutas0;
    if (!control([&](int l, const std::vector<float>& h, std::vector<float>&, int TT) { if (l == capa) Kc.assign(h.begin(), h.begin() + static_cast<size_t>(TT) * NI); }, ppl0, rutas0)) return 1;
    std::printf("\ncontrol: %d tokens desde el byte %zu, perplejidad base %.4f\n", c_T, c_desde, ppl0);
    // covarianza de las claves y sus valores propios
    std::vector<double> C(static_cast<size_t>(NI) * NI, 0.0);
    for (int t = 0; t < c_T; ++t) {
        const float* h = &Kc[static_cast<size_t>(t) * NI];
        for (int i = 0; i < NI; ++i)
            for (int j = 0; j < NI; ++j) C[static_cast<size_t>(i) * NI + j] += static_cast<double>(h[i]) * h[j] / c_T;
    }
    std::vector<double> val, vec;
    if (!piezas::propios_simetrica(C, NI, val, vec)) { std::printf("valores propios: no converge\n"); return 1; }
    const double lmax = val[NI - 1];
    std::printf("claves del control (%d × %d): λ máx %.4g, λ mín %.4g; valores propios < 10⁻² λmáx: %d, < 10⁻³: %d, < 10⁻⁴: %d\n", c_T, NI, lmax, val[0],
                static_cast<int>(std::count_if(val.begin(), val.end(), [&](double v) { return v < 1e-2 * lmax; })),
                static_cast<int>(std::count_if(val.begin(), val.end(), [&](double v) { return v < 1e-3 * lmax; })),
                static_cast<int>(std::count_if(val.begin(), val.end(), [&](double v) { return v < 1e-4 * lmax; })));
    // ---- variantes de la edición
    struct Var { const char* nombre; double tau; };
    for (const Var& vr : {Var{"P = I (mínima norma)", -1}, Var{"P: λ < 10⁻² λmáx", 1e-2}, Var{"P: λ < 10⁻³ λmáx", 1e-3}}) {
        std::vector<double> u(NI);
        if (vr.tau < 0)
            for (int i = 0; i < NI; ++i) u[i] = k0[i];
        else {
            std::fill(u.begin(), u.end(), 0.0);
            for (int e = 0; e < NI; ++e) {
                if (val[e] >= vr.tau * lmax) continue;
                const double* v = &vec[static_cast<size_t>(e) * NI];
                double pr = 0;
                for (int i = 0; i < NI; ++i) pr += v[i] * k0[i];
                for (int i = 0; i < NI; ++i) u[i] += pr * v[i];
            }
        }
        double kk = 0, k2 = 0;
        for (int i = 0; i < NI; ++i) kk += u[i] * k0[i], k2 += static_cast<double>(k0[i]) * k0[i];
        const double den = kk + 1e-6 * k2;
        // cuánto se mueve el control: s_t = ⟨u, h_t⟩/den (el cambio en la fila t es s_t·δ)
        double s2 = 0, smax = 0;
        for (int t = 0; t < c_T; ++t) {
            double v = 0;
            for (int i = 0; i < NI; ++i) v += u[i] * Kc[static_cast<size_t>(t) * NI + i];
            v /= den, s2 += v * v, smax = std::max(smax, std::fabs(v));
        }
        std::printf("\n== %s: kᵀPk/‖k‖² = %.4f; en la clave editada s = %.4f; en el control s rms %.4f, máx %.4f; ‖ΔW‖ = %.4g\n", vr.nombre, kk / k2,
                    kk / den, std::sqrt(s2 / c_T), smax, norma(delta) * std::sqrt(std::inner_product(u.begin(), u.end(), u.begin(), 0.0)) / den);
        auto gancho = [&, u, den](int l, const std::vector<float>& h, std::vector<float>& o, int TT) {
            if (l != capa) return;
            for (int t = 0; t < TT; ++t) {
                double v = 0;
                for (int i = 0; i < NI; ++i) v += u[i] * h[static_cast<size_t>(t) * NI + i];
                const float st = static_cast<float>(v / den);
                for (int i = 0; i < D; ++i) o[static_cast<size_t>(t) * D + i] += st * delta[i];
            }
        };
        Q.al_compartido = gancho;
        double Le = 0;
        if (!logp_caso(ce, Le)) return 1;
        std::vector<double> L1(ev.size());
        for (size_t i = 0; i < ev.size(); ++i)
            if (!logp_caso(ce_ev[i], L1[i])) return 1;
        Q.al_compartido = nullptr;
        int mejora = 0;
        for (size_t i = 0; i < ev.size(); ++i) mejora += L1[i] > L0[i];
        std::printf("editada: log p %.3f → %.3f (p %.4f → %.4f)\n", Le0, Le, ng::mates::exp(Le0), ng::mates::exp(Le));
        std::printf("las otras %zu: log p medio %.3f → %.3f; suben %d; p media %.4f → %.4f\n", ev.size(), std::accumulate(L0.begin(), L0.end(), 0.0) / L0.size(),
                    std::accumulate(L1.begin(), L1.end(), 0.0) / L1.size(), mejora,
                    std::accumulate(L0.begin(), L0.end(), 0.0, [](double a, double b) { return a + ng::mates::exp(b); }) / L0.size(),
                    std::accumulate(L1.begin(), L1.end(), 0.0, [](double a, double b) { return a + ng::mates::exp(b); }) / L1.size());
        double ppl1 = 0;
        std::vector<std::vector<int>> rutas1;
        if (!control(gancho, ppl1, rutas1)) return 1;
        long cambian = 0, total = 0;
        for (int l = 0; l < qwen4::CAPAS; ++l)
            for (int t = 0; t < c_T; ++t) {
                std::vector<int> a(rutas0[l].begin() + static_cast<long>(t) * qwen4::ACTIVOS, rutas0[l].begin() + static_cast<long>(t + 1) * qwen4::ACTIVOS),
                    b(rutas1[l].begin() + static_cast<long>(t) * qwen4::ACTIVOS, rutas1[l].begin() + static_cast<long>(t + 1) * qwen4::ACTIVOS);
                std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
                cambian += a != b, ++total;
            }
        std::printf("control: perplejidad %.4f → %.4f (%+.2f %%); rutas (capa, token) cambiadas: %ld de %ld → %s\n", ppl0, ppl1, 100 * (ppl1 / ppl0 - 1), cambian, total,
                    cambian == 0 ? "ACEPTADA" : "rechazada (cruza márgenes del enrutador en el control)");
        std::fflush(stdout);
    }
    if (fq) std::fclose(fq);
    return 0;
}

// ============================================================================ parche local (2026-12-12)
// Un parche guarda la edición aceptada de editar2 (sin --reparto) para que el motor la use: por cada capa l editada,
// o_t += (wv_l · h_t)·δ_l en la salida del experto compartido, igual que el modo 2 de editar2. No toca los archivos del
// modelo: se quita no cargándolo. Archivo: "NGPARCH1", uint32 n, D, NI; por capa int32 l, float wv[NI], float δ[D];
// al final uint64 FNV-1a de todo lo anterior. Pensado para quedarse en este equipo (%LOCALAPPDATA%\Quetzal\parches).
namespace parche {
struct Capa { int l = -1; std::vector<float> wv, delta; };
inline uint64_t fnv(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
inline bool escribir(const std::string& ruta, const std::vector<Capa>& cs) {
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { const uint8_t* q = static_cast<const uint8_t*>(p); b.insert(b.end(), q, q + n); };
    const uint32_t n = static_cast<uint32_t>(cs.size()), D = qwen4::D, NI = qwen4::INTER;
    put("NGPARCH1", 8), put(&n, 4), put(&D, 4), put(&NI, 4);
    for (const Capa& c : cs) {
        if (c.wv.size() != NI || c.delta.size() != D) return false;
        const int32_t l = c.l;
        put(&l, 4), put(c.wv.data(), NI * 4ull), put(c.delta.data(), D * 4ull);
    }
    const uint64_t h = fnv(b.data(), b.size());
    put(&h, 8);
    FILE* f = std::fopen(ruta.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    return std::fclose(f) == 0 && ok;
}
inline bool leer(const std::string& ruta, std::vector<Capa>& cs, std::string& err) {
    std::ifstream f(ruta, std::ios::binary);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!f.good() && !f.eof()) return err = "no se pudo leer " + ruta, false;
    if (b.size() < 28 || std::memcmp(b.data(), "NGPARCH1", 8) != 0) return err = ruta + " no es un parche", false;
    uint32_t n, D, NI;
    std::memcpy(&n, b.data() + 8, 4), std::memcpy(&D, b.data() + 12, 4), std::memcpy(&NI, b.data() + 16, 4);
    const size_t por = 4 + 4ull * NI + 4ull * D;
    if (D != static_cast<uint32_t>(qwen4::D) || NI != static_cast<uint32_t>(qwen4::INTER) || n > static_cast<uint32_t>(qwen4::CAPAS) || b.size() != 20 + n * por + 8)
        return err = ruta + ": tamaños que no son los del Qwen4", false;
    uint64_t h;
    std::memcpy(&h, b.data() + b.size() - 8, 8);
    if (h != fnv(b.data(), b.size() - 8)) return err = ruta + ": la suma de comprobación no coincide (archivo dañado)", false;
    cs.assign(n, {});
    for (uint32_t k = 0; k < n; ++k) {
        const uint8_t* p = b.data() + 20 + k * por;
        int32_t l;
        std::memcpy(&l, p, 4);
        if (l < 0 || l >= qwen4::CAPAS) return err = ruta + ": capa fuera de rango", false;
        cs[k].l = l, cs[k].wv.resize(NI), cs[k].delta.resize(D);
        std::memcpy(cs[k].wv.data(), p + 4, NI * 4ull), std::memcpy(cs[k].delta.data(), p + 4 + NI * 4ull, D * 4ull);
        for (float v : cs[k].wv) if (!std::isfinite(v)) return err = ruta + ": valores no finitos", false;
        for (float v : cs[k].delta) if (!std::isfinite(v)) return err = ruta + ": valores no finitos", false;
    }
    return true;
}
// el mismo cálculo que el modo 2 de editar2 (producto en double, escala en float)
inline std::function<void(int, const std::vector<float>&, std::vector<float>&, int)> gancho(std::vector<Capa> cs) {
    std::vector<int> idx(qwen4::CAPAS, -1);
    for (size_t k = 0; k < cs.size(); ++k) idx[cs[k].l] = static_cast<int>(k);
    return [cs = std::move(cs), idx](int l, const std::vector<float>& h, std::vector<float>& o, int TT) {
        if (l < 0 || l >= qwen4::CAPAS || idx[l] < 0) return;
        const Capa& c = cs[idx[l]];
        constexpr int D = qwen4::D, NI = qwen4::INTER;
        for (int t = 0; t < TT; ++t) {
            double v = 0;
            for (int i = 0; i < NI; ++i) v += static_cast<double>(c.wv[i]) * h[static_cast<size_t>(t) * NI + i];
            const float st = static_cast<float>(v);
            for (int i = 0; i < D; ++i) o[static_cast<size_t>(t) * D + i] += st * c.delta[i];
        }
    };
}
}  // namespace parche

// ============================================================================ docs/39: F2, edición repartida
// editar2<nexllm> <tokenizer> <texto> <ocurrencias> <n_ajuste> <n_eval> <capas> <control_desde> <control_T> [--denso f] [--expertos f]
//   capas: «auto:K» (las K de mayor ‖∂J/∂o‖·‖o‖ media en 3..30) o una lista «12,14,16».
//   1) un δ_l común por capa (el mismo en todas las ocurrencias de ajuste), sumado a la salida del compartido en la fila
//      del sujeto; J = media de Σ log p del objetivo; ascenso normalizado en u_l = δ_l/r_l (r_l = ‖o_l‖ medio)
//   2) por capa, la edición en cresta con las claves de las m ocurrencias: ΔW_l = δ_l 1ᵀ (UᵀU + λI)⁻¹ Uᵀ, U = P K
//      (P = I o el proyector sobre los valores propios pequeños de las claves del control); con m = 1 es la de docs/38
//   3) aceptación: prueba pareada de los log p del control (bloques de 64), z ≥ −2
static int editar2(int argc, char** argv) {
    const char *ruta = argv[2], *rtok = argv[3], *rtexto = argv[4];
    const std::string rocur = argv[5];
    const int n_aj = std::max(1, std::atoi(argv[6])), n_eval = std::atoi(argv[7]);
    const std::string scapas = argv[8];
    const size_t c_desde = std::strtoull(argv[9], nullptr, 10);
    const int c_T = std::atoi(argv[10]);
    std::string rdenso, rexpertos;
    int pasos = 20;
    // docs/42: --optim retro (docs/39: normalizado, retrocede si J baja) | nm (no monótono, Grippo–Lampariello–Lucidi,
    // M = 5) | adam (sin retroceso, se guarda el mejor) | rc (región de confianza de Steihaug con productos
    // Hessiano-vector por diferencias del gradiente exacto); --radio c: ‖u_l‖ ≤ c (en unidades de ‖o_l‖; 0 = sin tope);
    // --lr x; --cg n (iteraciones de Steihaug); --reparto: la edición se reparte entre el compartido y los 8 expertos
    // enrutados de la fila del sujeto (cresta por bloques, proyección por experto); --variantes I,2,3,d,m,l,g,b
    // (docs/44 §5.2: por defecto b, la mejor aceptada en los 3 hechos medidos; antes «I,2,3»)
    std::string optim = "retro", variantes = "b";
    std::string guardar_parche;  // 2026-12-12: --guardar-parche ruta (la variante aceptada, sin --reparto)
    double radio = 0, lr0 = -1;
    int cgmax = 3;
    bool reparto = false;
    // docs/44: --claves d1,d2,… T: las claves con que se construye la proyección salen de OTROS tramos del texto (T tokens
    // desde cada d_i), no del control con que se mide el daño. Variantes nuevas: d (τ = 10⁻² con las claves del propio
    // control, como antes), m (corte de Marchenko–Pastur), l (mínimo daño esperado con la covarianza contraída de
    // Ledoit–Wolf 2020), g (lo mismo con la covarianza de la muestra, sin contraer)
    std::vector<size_t> claves_desde;
    int claves_T = 0;
    // docs/44, variante b: la de mínimo daño relajada hacia P = I, w(μ) = (Ĉ + μI)⁻¹K(Kᵀ(Ĉ + μI)⁻¹K)⁻¹1, con μ tal que la
    // energía prevista fuera de la muestra Σ_l ‖δ_l‖² w_lᵀĈ_l w_l sea --presupuesto E (por defecto 10: medido en docs/39–42,
    // Δ log p ≈ −3·10⁻⁴·E en la capa 14, así que E = 10 son ≈ −0,003 nats por token, por debajo del error de 1 024 tokens)
    double presupuesto = 10;
    for (int i = 11; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reparto") { reparto = true; continue; }
        if (a == "--claves" && i + 2 < argc) {
            std::stringstream ss(argv[++i]);
            std::string x;
            while (std::getline(ss, x, ',')) claves_desde.push_back(std::strtoull(x.c_str(), nullptr, 10));
            claves_T = std::atoi(argv[++i]);
            continue;
        }
        if (i + 1 >= argc) break;
        if (a == "--denso") rdenso = argv[++i];
        else if (a == "--expertos") rexpertos = argv[++i];
        else if (a == "--pasos") pasos = std::atoi(argv[++i]);
        else if (a == "--optim") optim = argv[++i];
        else if (a == "--radio") radio = std::atof(argv[++i]);
        else if (a == "--lr") lr0 = std::atof(argv[++i]);
        else if (a == "--cg") cgmax = std::atoi(argv[++i]);
        else if (a == "--variantes") variantes = argv[++i];
        else if (a == "--presupuesto") presupuesto = std::atof(argv[++i]);
        else if (a == "--guardar-parche") guardar_parche = argv[++i];
    }
    if (optim != "retro" && optim != "nm" && optim != "adam" && optim != "rc") { std::printf("--optim: retro, nm, adam o rc\n"); return 1; }
    TokenizadorBPE tk;
    if (tokenizador(tk, rtok)) return 1;
    std::vector<std::pair<size_t, size_t>> oc;
    {
        std::ifstream f(rocur);
        size_t a, b;
        while (f >> a >> b) oc.push_back({a, b});
    }
    if (static_cast<int>(oc.size()) < n_aj + std::max(1, n_eval)) { std::printf("hacen falta más ocurrencias\n"); return 1; }
    // docs/44 §5.2: d, l, g y b necesitan claves de fuera. Si no se dan con --claves, se eligen solas con el criterio que
    // se usó a mano en F44: 4 tramos de 1 024 tokens repartidos por el texto, a ≥ 256 KB del control y de toda ocurrencia
    // (lejos del libro del hecho). Un tramo de 1 024 tokens ocupa ≈ 4 KB (3,94 bytes por token); se reservan 8 por token.
    if (variantes.find_first_of("dlgb") != std::string::npos && claves_desde.empty()) {
        std::ifstream ft(rtexto, std::ios::binary | std::ios::ate);
        const size_t S = ft ? static_cast<size_t>(ft.tellg()) : 0;
        constexpr size_t MARGEN = 256 * 1024;
        constexpr int TRAMOS = 4, T_CLAVES = 1024, REJILLA = 256;
        const size_t tramo = 8 * static_cast<size_t>(T_CLAVES), c_fin = c_desde + 8 * static_cast<size_t>(std::max(c_T, 0));
        auto separados = [&](size_t a0, size_t a1, size_t b0, size_t b1) { return a1 + MARGEN <= b0 || b1 + MARGEN <= a0; };
        std::vector<size_t> libres;
        for (int i = 0; i < REJILLA; ++i) {
            const size_t a = S / REJILLA * static_cast<size_t>(i);
            if (a + tramo > S || !separados(a, a + tramo, c_desde, c_fin)) continue;
            bool ok = true;
            for (const auto& [o0, o1] : oc) ok = ok && separados(a, a + tramo, o0, o1);
            if (ok) libres.push_back(a);
        }
        if (static_cast<int>(libres.size()) >= TRAMOS) {
            for (int k = 0; k < TRAMOS; ++k) claves_desde.push_back(libres[(2 * k + 1) * libres.size() / (2 * TRAMOS)]);
            claves_T = T_CLAVES;
            std::printf("claves de fuera elegidas solas (sin --claves): %d × %d tokens desde los bytes", TRAMOS, T_CLAVES);
            for (size_t d : claves_desde) std::printf(" %zu", d);
            std::printf(" (a ≥ 256 KB del control y de las %zu ocurrencias)\n", oc.size());
        } else
            std::printf("no hay %d tramos a ≥ 256 KB del control y de las ocurrencias: pase --claves d1,d2,… T\n", TRAMOS);
    }
    std::string objetivo;
    {
        const std::string s = leer_texto(rtexto, oc[0].second, 64);
        size_t i = 0;
        while (i < s.size() && s[i] == ' ') ++i;
        size_t j = i;
        while (j < s.size() && (std::isalpha(static_cast<unsigned char>(s[j])) || (static_cast<unsigned char>(s[j]) & 0x80))) ++j;
        objetivo = s.substr(0, j);
    }
    std::printf("objetivo (del texto): «%s»\n", objetivo.c_str());
    nxlm2::Modelo M, Dn;
    if (abrir(M, ruta)) return 1;
    qwen4::Modelo Q(M);
    if (!rdenso.empty()) {
        if (abrir(Dn, rdenso.c_str())) return 1;
        Q.denso = &Dn;
    }
    FILE* fq = nullptr;
    q9::Forma forma;
    std::vector<uint8_t> buf;
    // docs/111 §7 (motor 122): también expertos .q4e (4 bits g64, con la tabla de niveles de Lloyd–Max si la trae), en la
    // misma base girada que los .q9: la edición se calcula con los expertos que usa Quetzal
    uint32_t magia_e = 0;
    if (!rexpertos.empty()) {
        if (FILE* f0 = std::fopen(rexpertos.c_str(), "rb")) { if (std::fread(&magia_e, 4, 1, f0) != 1) magia_e = 0; std::fclose(f0); }
    }
    const q4e::Forma forma4;
    int8_t niveles4[16];
    bool hay_niveles4 = false;
    if (magia_e == q4e::MAGIA) {
        fq = std::fopen(rexpertos.c_str(), "rb");
        std::vector<uint8_t> cab(4096);
        if (!fq || std::fread(cab.data(), 1, cab.size(), fq) != cab.size()) { std::printf("archivo de expertos no válido\n"); return 1; }
        hay_niveles4 = q4e::leer_niveles(cab.data(), niveles4);
        std::printf("expertos de 4 bits (.q4e)%s: %s\n", hay_niveles4 ? " con niveles no uniformes" : "", rexpertos.c_str());
        std::setvbuf(fq, nullptr, _IONBF, 0);
        Q.girados = true;
        Q.fuente_expertos = [&](int l, int e0, int n, float* gu, float* dn) {
            buf.resize(static_cast<size_t>(n) * forma4.registro());
            if (_fseeki64(fq, static_cast<long long>(forma4.desplazamiento(l, e0)), SEEK_SET) != 0) return false;
            if (std::fread(buf.data(), 1, buf.size(), fq) != buf.size()) return false;
            for (int k = 0; k < n; ++k) {
                const uint8_t* r = buf.data() + static_cast<size_t>(k) * forma4.registro();
                float* g = gu + static_cast<size_t>(k) * 2 * qwen4::INTER * qwen4::D;
                float* d = dn + static_cast<size_t>(k) * qwen4::D * qwen4::INTER;
                if (hay_niveles4) q4e::desempaquetar_t(r, 2 * qwen4::INTER, qwen4::D, g, niveles4), q4e::desempaquetar_t(r + forma4.bytes_gu(), qwen4::D, qwen4::INTER, d, niveles4);
                else q4e::desempaquetar(r, 2 * qwen4::INTER, qwen4::D, g), q4e::desempaquetar(r + forma4.bytes_gu(), qwen4::D, qwen4::INTER, d);
            }
            return true;
        };
    } else if (!rexpertos.empty()) {
        fq = std::fopen(rexpertos.c_str(), "rb");
        q9::Cabecera c{};
        if (!fq || std::fread(&c, sizeof(c), 1, fq) != 1 || c.magia != q9::MAGIA || static_cast<uint64_t>(c.registro) != forma.registro()) {
            std::printf("archivo de expertos no válido\n");
            return 1;
        }
        std::setvbuf(fq, nullptr, _IONBF, 0);
        Q.girados = true;
        Q.fuente_expertos = [&](int l, int e0, int n, float* gu, float* dn) {
            buf.resize(static_cast<size_t>(n) * forma.registro());
            if (_fseeki64(fq, static_cast<long long>(forma.desplazamiento(l, e0)), SEEK_SET) != 0) return false;
            if (std::fread(buf.data(), 1, buf.size(), fq) != buf.size()) return false;
            for (int k = 0; k < n; ++k) {
                const uint8_t* r = buf.data() + static_cast<size_t>(k) * forma.registro();
                q9::desempaquetar(r, 2 * qwen4::INTER, qwen4::D, gu + static_cast<size_t>(k) * 2 * qwen4::INTER * qwen4::D);
                q9::desempaquetar(r + forma.bytes_gu(), qwen4::D, qwen4::INTER, dn + static_cast<size_t>(k) * qwen4::D * qwen4::INTER);
            }
            return true;
        };
    }
    constexpr int D = qwen4::D, DH = qwen4::DH, HC = qwen4::HC, NI = qwen4::INTER, NL = qwen4::CAPAS;
    struct Caso { std::vector<int> ids; int n = 0, m = 0; };
    auto caso = [&](size_t k) {
        Caso c;
        const std::string p = leer_texto(rtexto, oc[k].first, oc[k].second - oc[k].first);
        const auto ip = tk.codificar(p);
        c.ids = tk.codificar(p + objetivo);
        int n = 0;
        while (n < static_cast<int>(ip.size()) && n < static_cast<int>(c.ids.size()) && ip[n] == c.ids[n]) ++n;
        c.n = n, c.m = static_cast<int>(c.ids.size()) - n;
        return c;
    };
    // reparto: las de ajuste repartidas por todo el libro; las de evaluación, repartidas entre las demás
    std::vector<size_t> i_aj, i_ev, resto;
    for (int i = 0; i < n_aj; ++i) i_aj.push_back(oc.size() * static_cast<size_t>(i) / n_aj);
    for (size_t k = 0; k < oc.size(); ++k)
        if (std::find(i_aj.begin(), i_aj.end(), k) == i_aj.end()) resto.push_back(k);
    for (int i = 0; i < n_eval; ++i) i_ev.push_back(resto[resto.size() * static_cast<size_t>(i) / n_eval]);
    std::vector<Caso> aj, ev;
    for (size_t k : i_aj) aj.push_back(caso(k));
    for (size_t k : i_ev) ev.push_back(caso(k));
    std::printf("ajuste: %d ocurrencias (", n_aj);
    for (size_t k : i_aj) std::printf(" %zu", k);
    std::printf(" ); evaluación: %d (", n_eval);
    for (size_t k : i_ev) std::printf(" %zu", k);
    std::printf(" ); de %zu\n", oc.size());
    // ---- los ganchos: 0 nada, 1 ascenso (δ en la fila del sujeto), 2 edición (s_t·δ en todas las filas), 3 claves del control
    int modo = 0, s_act = -1, T_act = -1;
    std::vector<std::vector<float>> delta(NL), wv(NL), Kc(NL);
    std::vector<char> elegida(NL, 0);
    Q.al_compartido = [&](int l, const std::vector<float>& h, std::vector<float>& o, int TT) {
        if (modo == 1) {
            if (TT == T_act && !delta[l].empty())
                for (int i = 0; i < D; ++i) o[static_cast<size_t>(s_act) * D + i] += delta[l][i];
        } else if (modo == 2) {
            if (wv[l].empty()) return;
            for (int t = 0; t < TT; ++t) {
                double v = 0;
                for (int i = 0; i < NI; ++i) v += static_cast<double>(wv[l][i]) * h[static_cast<size_t>(t) * NI + i];
                const float st = static_cast<float>(v);
                for (int i = 0; i < D; ++i) o[static_cast<size_t>(t) * D + i] += st * delta[l][i];
            }
        } else if (modo == 3) {
            if (elegida[l]) Kc[l].assign(h.begin(), h.begin() + static_cast<size_t>(TT) * NI);
        }
    };
    // docs/42: los expertos enrutados (--reparto): en el modo 2, sal += (w_eᵀh)·δ_l; en el modo 3, sus claves del control
    constexpr int NE = qwen4::EXPERTOS;
    std::vector<std::vector<float>> wr(static_cast<size_t>(NL) * NE), Kr(static_cast<size_t>(NL) * NE);
    if (reparto)
        Q.al_experto = [&](int l, int e, const std::vector<std::pair<int, float>>& lista, const float* h, size_t ldh, float* sal) {
            const size_t ie = static_cast<size_t>(l) * NE + e;
            if (modo == 2) {
                if (wr[ie].empty()) return;
                for (size_t mm_ = 0; mm_ < lista.size(); ++mm_) {
                    double v = 0;
                    for (int i = 0; i < NI; ++i) v += static_cast<double>(wr[ie][i]) * h[mm_ * ldh + i];
                    const float st = static_cast<float>(v);
                    for (int i = 0; i < D; ++i) sal[mm_ * D + i] += st * delta[l][i];
                }
            } else if (modo == 3 && elegida[l]) {
                for (size_t mm_ = 0; mm_ < lista.size(); ++mm_) Kr[ie].insert(Kr[ie].end(), h + mm_ * ldh, h + mm_ * ldh + NI);
            }
        };
    // log p del objetivo (suma de sus m tokens) y si el primero de ellos es el más probable
    // docs/42: voraz = TODOS los tokens del objetivo son el más probable (la generación voraz escribe el objetivo entero)
    auto logp_caso = [&](const Caso& c, double& L, bool& top1, bool& voraz) {
        const int T = c.n + c.m - 1;
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> x;
        if (!Q.adelante(E, std::vector<int>(c.ids.begin(), c.ids.begin() + T), x)) return false;
        std::vector<double> lp;
        std::vector<int> mejor;
        if (!Q.cabeza(x, T, std::vector<int>(c.ids.begin() + 1, c.ids.begin() + T + 1), lp, mejor)) return false;
        L = 0, voraz = true;
        for (int r = c.n - 1; r < T; ++r) L += lp[r], voraz = voraz && mejor[r] == c.ids[r + 1];
        top1 = mejor[c.n - 1] == c.ids[c.n];
        return true;
    };
    int vz_ult = 0;  // voraz de la última llamada a evaluar
    auto evaluar = [&](const std::vector<Caso>& cs, std::vector<double>& L, int& top1) {
        L.assign(cs.size(), 0.0), top1 = 0, vz_ult = 0;
        for (size_t i = 0; i < cs.size(); ++i) {
            bool t1 = false, vz = false;
            if (!logp_caso(cs[i], L[i], t1, vz)) return false;
            top1 += t1, vz_ult += vz;
        }
        return true;
    };
    auto media = [](const std::vector<double>& v) { return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / v.size(); };
    auto norma = [](const std::vector<float>& v) { double s2 = 0; for (float a : v) s2 += static_cast<double>(a) * a; return std::sqrt(s2); };
    std::vector<double> La0, Le0;
    int ta0 = 0, te0 = 0;
    modo = 0;
    if (!evaluar(aj, La0, ta0)) return 1;
    const int va0 = vz_ult;
    if (!evaluar(ev, Le0, te0)) return 1;
    std::printf("antes, objetivo entero por generación voraz: ajuste %d, no vistas %d\n", va0, vz_ult);
    std::printf("antes: log p del objetivo, ajuste %.3f (primero acertado %d de %d), evaluación %.3f (%d de %d)\n", media(La0), ta0, n_aj, media(Le0), te0, n_eval);
    std::fflush(stdout);
    // ---- una pasada de ajuste en un caso: J del caso, ∂J/∂o, o y la clave (entrada del down_proj) en la fila del sujeto
    // docs/42: además, la puerta del compartido (a), los 8 enrutados de la fila del sujeto (elegidos, pesos, claves) y
    // la huella de todas las rutas del caso (la «celda»: dentro de ella J es suave)
    struct Grad {
        std::vector<std::vector<float>> g, o, k, kr;
        std::vector<float> a;
        std::vector<std::array<int, qwen4::ACTIVOS>> sel;
        std::vector<std::array<float, qwen4::ACTIVOS>> wsel;
        uint64_t firma = 0;
    };
    auto paso_caso = [&](const Caso& c, double& L, Grad& gr) {
        const int T = c.n + c.m - 1, W = std::max(2, c.m), s = c.n - 1, ws = s - (T - W);
        Q.cinta = true, Q.cinta_filas = W, Q.cinta_nueve = false;
        modo = 1, s_act = s, T_act = T;
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> x;
        const bool ok = Q.adelante(E, std::vector<int>(c.ids.begin(), c.ids.begin() + T), x);
        modo = 0;
        if (!ok) return false;
        gr.firma = 1469598103934665603ull;
        for (const auto& rl : Q.rutas)
            for (int e : rl) gr.firma = (gr.firma ^ static_cast<uint64_t>(e + 1)) * 1099511628211ull;
        std::vector<int> toks(W, 0);
        std::vector<float> peso(W, 0.f);
        for (int w = 0; w < W; ++w) {
            const int r = T - W + w;
            if (r >= c.n - 1) toks[w] = c.ids[r + 1], peso[w] = 1.f;
        }
        std::vector<float> G;
        std::vector<double> lp;
        if (!Q.semillas_logp(&x[static_cast<size_t>(T - W) * D], W, toks, peso, G, lp)) return false;
        L = 0;
        for (int w = 0; w < W; ++w) L += peso[w] * lp[w];
        gr.g.assign(NL, {}), gr.o.assign(NL, {}), gr.k.assign(NL, {}), gr.kr.assign(NL, {});
        gr.a.assign(NL, 0.f), gr.sel.assign(NL, {}), gr.wsel.assign(NL, {});
        return Q.atras_filas(E, G, [&](int p, int l, const std::vector<float>& g) {
            if (p != 3) return;
            float inj[HC];
            float a;
            std::vector<float> h, o;
            if (!Q.cinta_compartido(ws, l, inj, a, h, o)) return;
            std::vector<float> v(D);
            for (int i = 0; i < D; ++i) {
                float t = 0;
                for (int cc = 0; cc < HC; ++cc) t += inj[cc] * g[static_cast<size_t>(ws) * DH + cc * D + i];
                v[i] = a * t;
            }
            gr.g[l] = std::move(v), gr.o[l] = std::move(o), gr.k[l] = std::move(h), gr.a[l] = a;
            if (reparto) Q.cinta_expertos(ws, l, gr.sel[l].data(), gr.wsel[l].data(), gr.kr[l]);
        });
    };
    auto paso_todos = [&](double& J, std::vector<double>& Lc, std::vector<Grad>& grs) {
        Lc.assign(aj.size(), 0.0), grs.assign(aj.size(), {});
        for (size_t i = 0; i < aj.size(); ++i)
            if (!paso_caso(aj[i], Lc[i], grs[i])) return false;
        J = media(Lc);
        return true;
    };
    double J = 0;
    std::vector<double> Lc;
    std::vector<Grad> grs;
    if (!paso_todos(J, Lc, grs)) { std::printf("fallo en la pasada hacia atrás\n"); return 1; }
    // ---- las capas
    std::vector<double> punt(NL, 0.0), r(NL, 0.0);
    for (int l = 0; l < NL; ++l) {
        double a = 0;
        bool hay = true;
        for (const auto& gr : grs) {
            if (gr.g[l].empty()) { hay = false; break; }
            a += norma(gr.g[l]) * norma(gr.o[l]) / grs.size(), r[l] += norma(gr.o[l]) / grs.size();
        }
        if (hay) punt[l] = a;
    }
    std::vector<int> capas;
    if (scapas.rfind("auto:", 0) == 0) {
        const int K = std::max(1, std::atoi(scapas.c_str() + 5));
        std::vector<int> cand;
        for (int l = 3; l <= 30; ++l)
            if (punt[l] > 0) cand.push_back(l);
        std::sort(cand.begin(), cand.end(), [&](int a, int b) { return punt[a] > punt[b]; });
        for (int i = 0; i < K && i < static_cast<int>(cand.size()); ++i) capas.push_back(cand[i]);
    } else {
        std::stringstream ss(scapas);
        std::string t;
        while (std::getline(ss, t, ',')) capas.push_back(std::atoi(t.c_str()));
    }
    std::sort(capas.begin(), capas.end());
    std::printf("\ncapa  ‖∂J/∂o‖·‖o‖ (media de las de ajuste)   ‖o‖\n");
    for (int l = 0; l < NL; ++l)
        if (punt[l] > 0) std::printf("%4d  %9.4g  %8.4g%s\n", l, punt[l], r[l], std::find(capas.begin(), capas.end(), l) != capas.end() ? "   ← elegida" : "");
    for (int l : capas) elegida[l] = 1, delta[l].assign(D, 0.f);
    // ---- ascenso normalizado en u (δ_l = r_l·u_l), con retroceso; guarda el último punto aceptado
    std::vector<std::vector<float>> u(NL);
    for (int l : capas) u[l].assign(D, 0.f);
    auto poner = [&]() { for (int l : capas) for (int i = 0; i < D; ++i) delta[l][i] = static_cast<float>(r[l] * u[l][i]); };
    double lr = lr0 > 0 ? lr0 : (optim == "adam" ? 0.002 : 0.05);
    const int m0 = aj[0].m;
    std::printf("\nascenso: %s, lr %g%s", optim.c_str(), lr, radio > 0 ? "" : "\n");
    if (radio > 0) std::printf(", ‖u_l‖ ≤ %g\n", radio);
    std::printf("\npaso  J (Σ log p medio)  p por token  ‖δ‖/‖o‖ por capa\n   0  %9.4f  %.4f\n", J, ng::mates::exp(J / m0));
    std::fflush(stdout);
    // gradiente en u: r_l · media de ∂J/∂o
    auto grad_u = [&](const std::vector<Grad>& G) {
        std::vector<std::vector<double>> gu(NL);
        for (int l : capas) {
            gu[l].assign(D, 0.0);
            for (const auto& gr : G)
                for (int i = 0; i < D; ++i) gu[l][i] += r[l] * gr.g[l][i] / G.size();
        }
        return gu;
    };
    auto prod = [&](const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
        double s = 0;
        for (int l : capas)
            for (int i = 0; i < D; ++i) s += a[l][i] * b[l][i];
        return s;
    };
    auto tope = [&]() {
        if (radio <= 0) return;
        for (int l : capas) {
            const double n = norma(u[l]);
            if (n > radio)
                for (float& v : u[l]) v = static_cast<float>(v * radio / n);
        }
    };
    auto misma_celda = [](const std::vector<Grad>& a, const std::vector<Grad>& b) {
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].firma != b[i].firma) return false;
        return true;
    };
    auto linea = [&](int it, double Jm, const char* nota) {
        std::printf("%4d  %9.4f  %.4f  %s", it, Jm, ng::mates::exp(Jm / m0), nota);
        for (int l : capas) std::printf(" %d:%.3f", l, norma(u[l]));
        std::printf("\n");
        std::fflush(stdout);
    };
    auto u_mejor = u;
    double J_mejor = J;
    bool mejor_es_actual = true;
    if (optim == "retro" || optim == "nm") {
        std::vector<double> hist{J};  // nm: se acepta si J2 > mín de los últimos M = 5 aceptados
        for (int it = 1; it <= pasos; ++it) {
            const auto gu = grad_u(grs);
            const double ng = std::sqrt(prod(gu, gu));
            if (ng <= 0) break;
            const auto u_prev = u;
            for (int l : capas)
                for (int i = 0; i < D; ++i) u[l][i] += static_cast<float>(lr * gu[l][i] / ng);
            tope();
            poner();
            double J2 = 0;
            std::vector<double> Lc2;
            std::vector<Grad> grs2;
            if (!paso_todos(J2, Lc2, grs2)) return 1;
            const double ref = optim == "nm" ? *std::min_element(hist.begin(), hist.end()) : J;
            const bool sube = J2 > ref;
            if (sube) {
                const bool cruza = !misma_celda(grs, grs2);
                J = J2, Lc = std::move(Lc2), grs = std::move(grs2), lr *= 1.2;
                hist.push_back(J);
                if (hist.size() > 5) hist.erase(hist.begin());
                if (J > J_mejor) J_mejor = J, u_mejor = u, mejor_es_actual = true;
                else mejor_es_actual = false;
                linea(it, J, J2 > J_mejor - 1e-12 ? (cruza ? "(cruza celda) " : "") : (cruza ? "(acepta peor, cruza celda) " : "(acepta peor) "));
            } else {
                u = u_prev, poner(), lr *= 0.5;
                linea(it, J, "(retrocede) ");
            }
            if (ng::mates::exp(J_mejor / m0) > (optim == "retro" ? 0.9 : 0.95) || lr < 1e-3) break;
        }
    } else if (optim == "adam") {
        std::vector<std::vector<double>> m1(NL), m2(NL);
        for (int l : capas) m1[l].assign(D, 0.0), m2[l].assign(D, 0.0);
        const double b1 = 0.9, b2 = 0.999;
        for (int it = 1; it <= pasos; ++it) {
            const auto gu = grad_u(grs);
            for (int l : capas)
                for (int i = 0; i < D; ++i) {
                    m1[l][i] = b1 * m1[l][i] + (1 - b1) * gu[l][i], m2[l][i] = b2 * m2[l][i] + (1 - b2) * gu[l][i] * gu[l][i];
                    const double mh = m1[l][i] / (1 - std::pow(b1, it)), vh = m2[l][i] / (1 - std::pow(b2, it));
                    u[l][i] += static_cast<float>(lr * mh / (std::sqrt(vh) + 1e-12));
                }
            tope();
            poner();
            double J2 = 0;
            std::vector<double> Lc2;
            std::vector<Grad> grs2;
            if (!paso_todos(J2, Lc2, grs2)) return 1;
            const bool cruza = !misma_celda(grs, grs2);
            J = J2, Lc = std::move(Lc2), grs = std::move(grs2);
            if (J > J_mejor) J_mejor = J, u_mejor = u, mejor_es_actual = true;
            else mejor_es_actual = false;
            linea(it, J, cruza ? "(cruza celda) " : "");
            if (ng::mates::exp(J_mejor / m0) > 0.95) break;
        }
    } else {  // rc: región de confianza (maximizar J ⇔ minimizar f = −J), Steihaug–Toint
        double Delta = lr;
        const double eps = 1e-3;
        long hvp = 0, hvp_cruza = 0;
        for (int it = 1; it <= pasos; ++it) {
            const auto g = grad_u(grs);
            const double ng = std::sqrt(prod(g, g));
            if (ng <= 0) break;
            // H·v (de J) por diferencias del gradiente exacto en u + ε v/‖v‖
            auto Hv = [&](const std::vector<std::vector<double>>& v, std::vector<std::vector<double>>& out) {
                const double nv = std::sqrt(prod(v, v));
                const auto u0 = u;
                for (int l : capas)
                    for (int i = 0; i < D; ++i) u[l][i] = static_cast<float>(u0[l][i] + eps * v[l][i] / nv);
                poner();
                double Jh = 0;
                std::vector<double> Lh;
                std::vector<Grad> gh;
                const bool ok = paso_todos(Jh, Lh, gh);
                u = u0, poner();
                if (!ok) return false;
                ++hvp, hvp_cruza += !misma_celda(grs, gh);
                const auto g2 = grad_u(gh);
                out.assign(NL, {});
                for (int l : capas) {
                    out[l].assign(D, 0.0);
                    for (int i = 0; i < D; ++i) out[l][i] = (g2[l][i] - g[l][i]) * nv / eps;
                }
                return true;
            };
            // Steihaug sobre f: ∇f = −g, B = −H
            std::vector<std::vector<double>> z(NL), rr(NL), d(NL), Bz(NL);
            for (int l : capas) z[l].assign(D, 0.0), Bz[l].assign(D, 0.0), rr[l].assign(g[l].begin(), g[l].end()), d[l] = g[l];
            for (int l : capas)
                for (double& v : rr[l]) v = -v;  // r = ∇f
            auto frontera = [&](const std::vector<std::vector<double>>& dd) {  // τ ≥ 0 con ‖z + τ d‖ = Δ
                const double a = prod(dd, dd), b = 2 * prod(z, dd), c = prod(z, z) - Delta * Delta;
                return (-b + std::sqrt(std::max(0.0, b * b - 4 * a * c))) / (2 * a);
            };
            const char* fin = "máx. iteraciones";
            for (int j = 0; j < cgmax; ++j) {
                std::vector<std::vector<double>> Hd;
                if (!Hv(d, Hd)) return 1;
                for (int l : capas)
                    for (double& v : Hd[l]) v = -v;  // B d
                const double dBd = prod(d, Hd), rr2 = prod(rr, rr);
                if (dBd <= 0) {
                    const double tau = frontera(d);
                    for (int l : capas)
                        for (int i = 0; i < D; ++i) z[l][i] += tau * d[l][i], Bz[l][i] += tau * Hd[l][i];
                    fin = "curvatura negativa → frontera";
                    break;
                }
                const double alfa = rr2 / dBd;
                std::vector<std::vector<double>> zn = z;
                for (int l : capas)
                    for (int i = 0; i < D; ++i) zn[l][i] += alfa * d[l][i];
                if (std::sqrt(prod(zn, zn)) >= Delta) {
                    const double tau = frontera(d);
                    for (int l : capas)
                        for (int i = 0; i < D; ++i) z[l][i] += tau * d[l][i], Bz[l][i] += tau * Hd[l][i];
                    fin = "frontera";
                    break;
                }
                z = std::move(zn);
                for (int l : capas)
                    for (int i = 0; i < D; ++i) Bz[l][i] += alfa * Hd[l][i], rr[l][i] += alfa * Hd[l][i];
                const double rr2n = prod(rr, rr);
                if (std::sqrt(rr2n) < 1e-3 * ng) { fin = "converge"; break; }
                const double beta = rr2n / rr2;
                for (int l : capas)
                    for (int i = 0; i < D; ++i) d[l][i] = -rr[l][i] + beta * d[l][i];
            }
            // modelo: f(z) − f(0) ≈ ∇f·z + ½ z·Bz; subida predicha de J = −eso
            std::vector<std::vector<double>> mg(NL);
            for (int l : capas) {
                mg[l].assign(D, 0.0);
                for (int i = 0; i < D; ++i) mg[l][i] = -g[l][i];
            }
            const double pred = -(prod(mg, z) + 0.5 * prod(z, Bz)), nz = std::sqrt(prod(z, z));
            const auto u_prev = u;
            for (int l : capas)
                for (int i = 0; i < D; ++i) u[l][i] = static_cast<float>(u[l][i] + z[l][i]);
            tope();  // --radio también aquí (nota de Gemini 2026-12-08 §11)
            poner();
            double J2 = 0;
            std::vector<double> Lc2;
            std::vector<Grad> grs2;
            if (!paso_todos(J2, Lc2, grs2)) return 1;
            const double rho = pred > 0 ? (J2 - J) / pred : -1;
            const bool cruza = !misma_celda(grs, grs2);
            char nota[160];
            std::snprintf(nota, sizeof nota, "(Δ %.3f, ‖s‖ %.3f, %s, ρ %.2f%s%s) ", Delta, nz, fin, rho, cruza ? ", cruza celda" : "", J2 > J ? "" : ", rechazado");
            if (rho < 0.25) Delta = 0.25 * nz;
            else if (rho > 0.75 && nz >= 0.99 * Delta) Delta *= 2;
            if (J2 > J) {
                J = J2, Lc = std::move(Lc2), grs = std::move(grs2);
                J_mejor = J, u_mejor = u, mejor_es_actual = true;
            } else
                u = u_prev, poner();
            linea(it, J, nota);
            if (ng::mates::exp(J / m0) > 0.95 || Delta < 1e-4) break;
        }
        std::printf("productos Hessiano-vector: %ld (cruzan celda %ld)\n", hvp, hvp_cruza);
    }
    // el mejor punto, con su pasada (las claves de la edición son las de ese punto)
    if (!mejor_es_actual) {
        u = u_mejor, poner();
        if (!paso_todos(J, Lc, grs)) return 1;
        std::printf("se vuelve al mejor punto: J %.4f\n", J);
    }
    poner();
    modo = 0, Q.cinta = false, Q.cinta_filas = 1;
    // ---- control: claves de las capas elegidas, log p por token y rutas
    auto pasar = [&](size_t desde, int TT, std::vector<double>& lp, std::vector<std::vector<int>>& rutas_c) {
        auto ids = tk.codificar(leer_texto(rtexto, desde, static_cast<size_t>(TT) * 12));
        ids.resize(TT + 1);
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> x;
        if (!Q.adelante(E, std::vector<int>(ids.begin(), ids.begin() + TT), x)) return false;
        rutas_c = Q.rutas;
        std::vector<int> mj;
        return Q.cabeza(x, TT, std::vector<int>(ids.begin() + 1, ids.end()), lp, mj);
    };
    auto control = [&](std::vector<double>& lp, std::vector<std::vector<int>>& rutas_c) {
        auto ids = tk.codificar(leer_texto(rtexto, c_desde, static_cast<size_t>(c_T) * 12));
        ids.resize(c_T + 1);
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> x;
        if (!Q.adelante(E, std::vector<int>(ids.begin(), ids.begin() + c_T), x)) return false;
        rutas_c = Q.rutas;
        std::vector<int> mj;
        return Q.cabeza(x, c_T, std::vector<int>(ids.begin() + 1, ids.end()), lp, mj);
    };
    std::vector<double> lp0;
    std::vector<std::vector<int>> rutas0;
    modo = 3;
    const bool okc = control(lp0, rutas0);
    modo = 0;
    if (!okc) return 1;
    std::printf("\ncontrol: %d tokens desde el byte %zu, perplejidad base %.4f\n", c_T, c_desde, ng::mates::exp(-media(lp0)));
    std::vector<std::vector<double>> val(NL), vec(NL);
    for (int l : capas) {
        std::vector<double> C(static_cast<size_t>(NI) * NI, 0.0);
        for (int t = 0; t < c_T; ++t) {
            const float* h = &Kc[l][static_cast<size_t>(t) * NI];
            for (int i = 0; i < NI; ++i)
                for (int j = 0; j < NI; ++j) C[static_cast<size_t>(i) * NI + j] += static_cast<double>(h[i]) * h[j] / c_T;
        }
        if (!piezas::propios_simetrica(C, NI, val[l], vec[l])) { std::printf("valores propios: no converge\n"); return 1; }
        const double lmax = val[l][NI - 1];
        std::printf("  capa %2d: λ máx %.4g; < 10⁻² λmáx: %d, < 10⁻³: %d\n", l, lmax,
                    static_cast<int>(std::count_if(val[l].begin(), val[l].end(), [&](double v) { return v < 1e-2 * lmax; })),
                    static_cast<int>(std::count_if(val[l].begin(), val[l].end(), [&](double v) { return v < 1e-3 * lmax; })));
    }
    // ---- docs/44: claves fuera de la muestra, Marchenko–Pastur y Ledoit–Wolf (piezas/covarianza.hpp)
    auto borde_mp = [&](const std::vector<double>& v, int n, double& s2, int& picos) { return piezas::borde_marchenko_pastur(v, NI, n, s2, picos); };
    auto contraer_lw = [&](const std::vector<double>& v, int n) { return piezas::contraccion_ledoit_wolf(v, n); };
    std::vector<std::vector<double>> valh(NL), vech(NL), dlw(NL);
    std::vector<std::vector<float>> Kh(NL);
    std::vector<double> mp_c(NL, 0.0), mp_h(NL, 0.0);
    const bool fuera = !claves_desde.empty() && claves_T > 0;
    int Nh = 0;
    for (int l : capas) {
        double s2;
        int pc;
        mp_c[l] = borde_mp(val[l], c_T, s2, pc);
        std::printf("  capa %2d (claves del control, n = %d): borde de Marchenko–Pastur %.4g (σ² %.4g), %d por encima\n", l, c_T, mp_c[l], s2, pc);
    }
    if (fuera) {
        if (reparto) { std::printf("--claves no está hecho para --reparto\n"); return 1; }
        const auto Kc_control = Kc;
        modo = 3;
        for (size_t s = 0; s < claves_desde.size(); ++s) {
            std::vector<double> lpx;
            std::vector<std::vector<int>> rx;
            if (!pasar(claves_desde[s], claves_T, lpx, rx)) { modo = 0; return 1; }
            for (int l : capas) Kh[l].insert(Kh[l].end(), Kc[l].begin(), Kc[l].end());
            std::printf("claves fuera de la muestra: %d tokens desde el byte %zu (perplejidad %.4f)\n", claves_T, claves_desde[s], ng::mates::exp(-media(lpx)));
        }
        modo = 0;
        Kc = Kc_control;  // las variantes miden s en el control con sus propias claves
        Nh =static_cast<int>(claves_desde.size()) * claves_T;
        for (int l : capas) {
            std::vector<double> C(static_cast<size_t>(NI) * NI, 0.0);
            for (int t = 0; t < Nh; ++t) {
                const float* h = &Kh[l][static_cast<size_t>(t) * NI];
                for (int i = 0; i < NI; ++i)
                    for (int j = 0; j < NI; ++j) C[static_cast<size_t>(i) * NI + j] += static_cast<double>(h[i]) * h[j] / Nh;
            }
            if (!piezas::propios_simetrica(C, NI, valh[l], vech[l])) { std::printf("valores propios: no converge\n"); return 1; }
            double s2;
            int pc;
            mp_h[l] = borde_mp(valh[l], Nh, s2, pc);
            if (Nh >= NI) dlw[l] = contraer_lw(valh[l], Nh);
            // cuánto subestima la muestra del control lo que hay fuera: energía de las claves de fuera en las direcciones
            // que el control da por «vacías» (λ < 10⁻² λmáx del control)
            const double lmax = val[l][NI - 1];
            double fuera_vacio = 0, fuera_total = 0, dentro_vacio = 0;
            for (int e = 0; e < NI; ++e) {
                const double* v = &vec[l][static_cast<size_t>(e) * NI];
                double q = 0;  // vᵀ C_fuera v
                for (int i = 0; i < NI; ++i) {
                    double ci = 0;
                    for (int j = 0; j < NI; ++j) ci += C[static_cast<size_t>(i) * NI + j] * v[j];
                    q += v[i] * ci;
                }
                fuera_total += q;
                if (val[l][e] < 1e-2 * lmax) fuera_vacio += q, dentro_vacio += val[l][e];
            }
            std::printf("  capa %2d (claves de fuera, n = %d): λ máx %.4g; borde MP %.4g (σ² %.4g), %d por encima; en las direcciones «vacías» del control "
                        "(λ < 10⁻² λmáx) el control mide %.4g y fuera hay %.4g (×%.2f; %.2f %% de la energía de fuera)\n",
                        l, Nh, valh[l][NI - 1], mp_h[l], s2, pc, dentro_vacio, fuera_vacio, dentro_vacio > 0 ? fuera_vacio / dentro_vacio : 0.0,
                        100 * fuera_vacio / std::max(fuera_total, 1e-300));
            if (!dlw[l].empty())
                std::printf("           Ledoit–Wolf: d̃/λ en el menor %.3g, en la mediana %.3g, en el mayor %.3g\n", dlw[l][0] / std::max(valh[l][0], 1e-300),
                            dlw[l][NI / 2] / valh[l][NI / 2], dlw[l][NI - 1] / valh[l][NI - 1]);
        }
    }
    // ---- variantes
    // tipo 0: proyección (tau < 0: P = I; tau > 0: corte en tau·λmáx; tau = 0: corte en el borde de Marchenko–Pastur);
    // tipo 1: mínimo daño esperado E[(wᵀk)²] = wᵀĈw con wᵀk_j = 1 en las de ajuste → w = Ĉ⁻¹K(KᵀĈ⁻¹K)⁻¹1, Ĉ de Ledoit–Wolf;
    // tipo 2: lo mismo con la covarianza de la muestra. fuente 0: claves del control; 1: claves de fuera (--claves).
    struct Var { const char* nombre; double tau; char letra; int fuente; int tipo; };
    const int m = static_cast<int>(aj.size());
    // con --reparto, cada variante dos veces con el MISMO δ: sólo el compartido (como docs/39) y repartida
    const bool reparto_pedido = reparto;
    std::vector<std::pair<Var, bool>> lista_var;
    const int fu = fuera ? 1 : 0;
    for (const Var& vr : {Var{"P = I", -1, 'I', fu, 0}, Var{"P: λ < 10⁻² λmáx", 1e-2, '2', fu, 0}, Var{"P: λ < 10⁻³ λmáx", 1e-3, '3', fu, 0},
                          Var{"P: λ < 10⁻² λmáx con las claves del propio control (como docs/39–42)", 1e-2, 'd', 0, 0},
                          Var{"P: λ < borde de Marchenko–Pastur", 0, 'm', fu, 0},
                          Var{"mínimo daño esperado, covarianza contraída de Ledoit–Wolf", 0, 'l', 1, 1},
                          Var{"mínimo daño esperado, covarianza de la muestra", 0, 'g', 1, 2},
                          Var{"mínimo daño relajado hasta el presupuesto de daño (Ledoit–Wolf + μI)", 0, 'b', 1, 3}}) {
        if (variantes.find(vr.letra) == std::string::npos) continue;
        if ((vr.tipo > 0 || vr.letra == 'd') && !fuera) { std::printf("la variante %c necesita --claves\n", vr.letra); continue; }
        if ((vr.tipo == 1 || vr.tipo == 3) && (Nh < NI)) { std::printf("Ledoit–Wolf necesita al menos %d claves de fuera\n", NI); continue; }
        if (reparto_pedido && vr.letra != 'I' && vr.letra != '2' && vr.letra != '3') continue;
        if (reparto_pedido) lista_var.push_back({vr, false});
        lista_var.push_back({vr, reparto_pedido});
    }
    for (const auto& [vr, rep_v] : lista_var) {
        reparto = rep_v;
        std::printf("\n== %s%s%s\n", vr.nombre, reparto ? " (repartida entre el compartido y los enrutados)" : (reparto_pedido ? " (sólo el compartido)" : ""),
                    fuera ? (vr.fuente ? " [claves de fuera]" : " [claves del control]") : "");
        double dW2 = 0, energia_c = 0, energia_h = 0;
        double mu_b = 0;  // variante b
        if (vr.tipo == 3) {
            auto resolver = [&](std::vector<double> G, std::vector<double> b) {  // G simétrica definida positiva, m × m
                for (int c = 0; c < m; ++c)
                    for (int i = c + 1; i < m; ++i) {
                        const double r = G[static_cast<size_t>(i) * m + c] / G[static_cast<size_t>(c) * m + c];
                        for (int j = c; j < m; ++j) G[static_cast<size_t>(i) * m + j] -= r * G[static_cast<size_t>(c) * m + j];
                        b[i] -= r * b[c];
                    }
                for (int c = m - 1; c >= 0; --c) {
                    for (int j = c + 1; j < m; ++j) b[c] -= G[static_cast<size_t>(c) * m + j] * b[j];
                    b[c] /= G[static_cast<size_t>(c) * m + c];
                }
                return b;
            };
            std::vector<std::vector<double>> kc(NL);  // vᵀ_e k_j en la base de Ĉ
            double dmax = 0;
            for (int l : capas) {
                kc[l].assign(static_cast<size_t>(NI) * m, 0.0);
                for (int e = 0; e < NI; ++e) {
                    const double* v = &vech[l][static_cast<size_t>(e) * NI];
                    for (int j = 0; j < m; ++j) {
                        double s = 0;
                        for (int i = 0; i < NI; ++i) s += v[i] * grs[j].k[l][i];
                        kc[l][static_cast<size_t>(e) * m + j] = s;
                    }
                }
                dmax = std::max(dmax, *std::max_element(dlw[l].begin(), dlw[l].end()));
            }
            auto energia = [&](double mu) {
                double Et = 0;
                for (int l : capas) {
                    std::vector<double> G(static_cast<size_t>(m) * m, 0.0);
                    for (int e = 0; e < NI; ++e)
                        for (int a = 0; a < m; ++a)
                            for (int b = 0; b < m; ++b)
                                G[static_cast<size_t>(a) * m + b] += kc[l][static_cast<size_t>(e) * m + a] * kc[l][static_cast<size_t>(e) * m + b] / (dlw[l][e] + mu);
                    const auto av = resolver(G, std::vector<double>(m, 1.0));
                    double El = 0;
                    for (int e = 0; e < NI; ++e) {
                        double we = 0;
                        for (int j = 0; j < m; ++j) we += kc[l][static_cast<size_t>(e) * m + j] * av[j];
                        we /= dlw[l][e] + mu;
                        El += dlw[l][e] * we * we;
                    }
                    const double nd = norma(delta[l]);
                    Et += nd * nd * El;
                }
                return Et;
            };
            const double hi = 1e10 * dmax, E0 = energia(0), Einf = energia(hi);
            if (presupuesto <= E0) mu_b = 0;
            else if (presupuesto >= Einf) mu_b = hi;
            else {
                double a = ng::mates::log(1e-10 * dmax), b = ng::mates::log(hi);
                for (int it = 0; it < 80; ++it) {
                    const double c = 0.5 * (a + b);
                    (energia(ng::mates::exp(c)) < presupuesto ? a : b) = c;
                }
                mu_b = ng::mates::exp(0.5 * (a + b));
            }
            std::printf("  presupuesto %.4g: energía prevista con μ = 0 (mínimo daño) %.4g, con μ → ∞ (P = I) %.4g; μ = %.4g (%.3g·λmáx), energía %.4g\n",
                        presupuesto, E0, Einf, mu_b, mu_b / dmax, energia(mu_b));
        }
        // docs/42 (--reparto): cresta por bloques. Bloque n = el compartido (c = a, la puerta) o un experto enrutado de
        // alguna fila del sujeto (c = su peso). ΔW_n = δ_l w_nᵀ, mín Σ‖w_n‖² con Σ_n c_nj w_nᵀk_nj = a_j en cada
        // ocurrencia j (el cambio de la salida del MoE en la fila del sujeto es a_j·δ_l, el del ascenso).
        // w_n = Σ_j μ_j c_nj P_n k_nj, G μ = a, G_ij = Σ_n c_ni c_nj (P_n k_ni)·(P_n k_nj). P_n quita las direcciones
        // fuertes de las claves del control que pasan por n (λ ≥ τ λmáx de su covarianza; con pocas, por la de Gram).
        for (int l : (reparto ? capas : std::vector<int>{})) {
            std::vector<int> ex;
            for (int j = 0; j < m; ++j)
                for (int q = 0; q < qwen4::ACTIVOS; ++q)
                    if (std::find(ex.begin(), ex.end(), grs[j].sel[l][q]) == ex.end()) ex.push_back(grs[j].sel[l][q]);
            const int nbq = 1 + static_cast<int>(ex.size());
            std::vector<std::vector<double>> Qf(nbq);  // direcciones fuertes (unitarias, ortogonales), NI cada una
            if (vr.tau >= 0) {
                const double lmax = val[l][NI - 1];
                for (int e = 0; e < NI; ++e)
                    if (val[l][e] >= vr.tau * lmax) Qf[0].insert(Qf[0].end(), &vec[l][static_cast<size_t>(e) * NI], &vec[l][static_cast<size_t>(e + 1) * NI]);
                for (int b = 1; b < nbq; ++b) {
                    const auto& K = Kr[static_cast<size_t>(l) * NE + ex[b - 1]];
                    const int nc = static_cast<int>(K.size() / NI);
                    if (nc == 0) continue;
                    std::vector<double> vl, vc;
                    if (nc < NI) {  // Gram (nc × nc): mismos valores propios no nulos; q = Kᵀv/√(nc λ)
                        std::vector<double> Gm(static_cast<size_t>(nc) * nc, 0.0);
                        for (int a2 = 0; a2 < nc; ++a2)
                            for (int b2 = 0; b2 <= a2; ++b2) {
                                double s = 0;
                                for (int i = 0; i < NI; ++i) s += static_cast<double>(K[static_cast<size_t>(a2) * NI + i]) * K[static_cast<size_t>(b2) * NI + i];
                                Gm[static_cast<size_t>(a2) * nc + b2] = Gm[static_cast<size_t>(b2) * nc + a2] = s / nc;
                            }
                        if (!piezas::propios_simetrica(Gm, nc, vl, vc)) { std::printf("valores propios: no converge\n"); return 1; }
                        const double lm = vl[nc - 1];
                        for (int e = 0; e < nc; ++e) {
                            if (!(vl[e] >= vr.tau * lm) || vl[e] <= 0) continue;
                            std::vector<double> q(NI, 0.0);
                            for (int t = 0; t < nc; ++t)
                                for (int i = 0; i < NI; ++i) q[i] += vc[static_cast<size_t>(e) * nc + t] * K[static_cast<size_t>(t) * NI + i];
                            const double f = 1.0 / std::sqrt(nc * vl[e]);
                            for (double& v : q) v *= f;
                            Qf[b].insert(Qf[b].end(), q.begin(), q.end());
                        }
                    } else {
                        std::vector<double> C(static_cast<size_t>(NI) * NI, 0.0);
                        for (int t = 0; t < nc; ++t)
                            for (int i = 0; i < NI; ++i)
                                for (int j = 0; j < NI; ++j) C[static_cast<size_t>(i) * NI + j] += static_cast<double>(K[static_cast<size_t>(t) * NI + i]) * K[static_cast<size_t>(t) * NI + j] / nc;
                        if (!piezas::propios_simetrica(C, NI, vl, vc)) { std::printf("valores propios: no converge\n"); return 1; }
                        const double lm = vl[NI - 1];
                        for (int e = 0; e < NI; ++e)
                            if (vl[e] >= vr.tau * lm) Qf[b].insert(Qf[b].end(), &vc[static_cast<size_t>(e) * NI], &vc[static_cast<size_t>(e + 1) * NI]);
                    }
                }
            }
            auto proyectar = [&](int b, const float* k, std::vector<double>& out) {
                out.assign(k, k + NI);
                const size_t nq = Qf[b].size() / NI;
                for (size_t q = 0; q < nq; ++q) {
                    const double* v = &Qf[b][q * NI];
                    double c = 0;
                    for (int i = 0; i < NI; ++i) c += v[i] * out[i];
                    for (int i = 0; i < NI; ++i) out[i] -= c * v[i];
                }
            };
            std::vector<std::vector<std::vector<double>>> pk(nbq, std::vector<std::vector<double>>(m));
            std::vector<std::vector<double>> cc(nbq, std::vector<double>(m, 0.0));
            for (int j = 0; j < m; ++j) {
                cc[0][j] = grs[j].a[l];
                proyectar(0, grs[j].k[l].data(), pk[0][j]);
                for (int q = 0; q < qwen4::ACTIVOS; ++q) {
                    const int b = 1 + static_cast<int>(std::find(ex.begin(), ex.end(), grs[j].sel[l][q]) - ex.begin());
                    cc[b][j] = grs[j].wsel[l][q];
                    proyectar(b, &grs[j].kr[l][static_cast<size_t>(q) * NI], pk[b][j]);
                }
            }
            std::vector<double> G(static_cast<size_t>(m) * m, 0.0), mu(m);
            double trG = 0;
            for (int a2 = 0; a2 < m; ++a2)
                for (int b2 = 0; b2 < m; ++b2) {
                    double s = 0;
                    for (int b = 0; b < nbq; ++b) {
                        if (pk[b][a2].empty() || pk[b][b2].empty()) continue;
                        double d2 = 0;
                        for (int i = 0; i < NI; ++i) d2 += pk[b][a2][i] * pk[b][b2][i];
                        s += cc[b][a2] * cc[b][b2] * d2;
                    }
                    G[static_cast<size_t>(a2) * m + b2] = s;
                    if (a2 == b2) trG += s;
                }
            for (int a2 = 0; a2 < m; ++a2) G[static_cast<size_t>(a2) * m + a2] += 1e-6 * trG / m, mu[a2] = grs[a2].a[l];
            for (int c = 0; c < m; ++c) {  // Gauss con pivote parcial
                int p = c;
                for (int i = c + 1; i < m; ++i)
                    if (std::fabs(G[static_cast<size_t>(i) * m + c]) > std::fabs(G[static_cast<size_t>(p) * m + c])) p = i;
                for (int j = 0; j < m; ++j) std::swap(G[static_cast<size_t>(c) * m + j], G[static_cast<size_t>(p) * m + j]);
                std::swap(mu[c], mu[p]);
                for (int i = c + 1; i < m; ++i) {
                    const double f = G[static_cast<size_t>(i) * m + c] / G[static_cast<size_t>(c) * m + c];
                    for (int j = c; j < m; ++j) G[static_cast<size_t>(i) * m + j] -= f * G[static_cast<size_t>(c) * m + j];
                    mu[i] -= f * mu[c];
                }
            }
            for (int c = m - 1; c >= 0; --c) {
                for (int j = c + 1; j < m; ++j) mu[c] -= G[static_cast<size_t>(c) * m + j] * mu[j];
                mu[c] /= G[static_cast<size_t>(c) * m + c];
            }
            double nsh = 0, nro2 = 0, parte_sh = 0;
            for (int b = 0; b < nbq; ++b) {
                std::vector<float> w(NI, 0.f);
                for (int i = 0; i < NI; ++i) {
                    double s = 0;
                    for (int j = 0; j < m; ++j)
                        if (!pk[b][j].empty()) s += mu[j] * cc[b][j] * pk[b][j][i];
                    w[i] = static_cast<float>(s);
                }
                const double nw = norma(w);
                if (b == 0) {
                    nsh = nw;
                    for (int j = 0; j < m; ++j) {
                        double v = 0;
                        for (int i = 0; i < NI; ++i) v += static_cast<double>(w[i]) * grs[j].k[l][i];
                        parte_sh += cc[0][j] * v / grs[j].a[l] / m;
                    }
                    wv[l] = std::move(w);
                } else
                    nro2 += nw * nw, wr[static_cast<size_t>(l) * NE + ex[b - 1]] = std::move(w);
            }
            const double nd = norma(delta[l]);
            dW2 += nd * nd * (nsh * nsh + nro2);
            size_t nfuertes = 0;
            for (int b = 1; b < nbq; ++b) nfuertes += Qf[b].size() / NI;
            std::printf("  capa %2d: %d bloques (compartido + %zu enrutados; %zu direcciones fuertes quitadas en ellos); ‖ΔW‖ compartido %.4g, enrutados %.4g; "
                        "parte del compartido en el cambio de las filas del sujeto %.1f %%\n",
                        l, nbq, ex.size(), nfuertes, nd * nsh, nd * std::sqrt(nro2), 100 * parte_sh);
        }
        for (int l : (reparto ? std::vector<int>{} : capas)) {
            // U = P K (NI × m)
            std::vector<double> U(static_cast<size_t>(NI) * m, 0.0);
            const auto& VA = vr.fuente ? valh[l] : val[l];
            const auto& VE = vr.fuente ? vech[l] : vec[l];
            for (int j = 0; j < m; ++j) {
                const auto& k = grs[j].k[l];
                if (vr.tipo == 0 && vr.tau < 0)
                    for (int i = 0; i < NI; ++i) U[static_cast<size_t>(i) * m + j] = k[i];
                else if (vr.tipo == 0) {
                    const double corte = vr.tau > 0 ? vr.tau * VA[NI - 1] : (vr.fuente ? mp_h[l] : mp_c[l]);
                    for (int e = 0; e < NI; ++e) {
                        if (VA[e] >= corte) continue;
                        const double* v = &VE[static_cast<size_t>(e) * NI];
                        double pr = 0;
                        for (int i = 0; i < NI; ++i) pr += v[i] * k[i];
                        for (int i = 0; i < NI; ++i) U[static_cast<size_t>(i) * m + j] += pr * v[i];
                    }
                } else {  // U = Ĉ⁻¹K
                    const double piso = 1e-12 * VA[NI - 1];
                    for (int e = 0; e < NI; ++e) {
                        const double d = vr.tipo == 1 ? dlw[l][e] : vr.tipo == 3 ? dlw[l][e] + mu_b : std::max(VA[e], piso);
                        const double* v = &VE[static_cast<size_t>(e) * NI];
                        double pr = 0;
                        for (int i = 0; i < NI; ++i) pr += v[i] * k[i];
                        pr /= d;
                        for (int i = 0; i < NI; ++i) U[static_cast<size_t>(i) * m + j] += pr * v[i];
                    }
                }
            }
            if (vr.tipo == 0 && vr.tau >= 0) {
                const double corte = vr.tau > 0 ? vr.tau * VA[NI - 1] : (vr.fuente ? mp_h[l] : mp_c[l]);
                std::printf("  capa %2d: corte %.4g, se protegen %d direcciones\n", l, corte,
                            static_cast<int>(std::count_if(VA.begin(), VA.end(), [&](double x) { return x >= corte; })));
            }
            // G = UᵀU + λI, λ = 10⁻⁶·tr(KᵀK)/m (proyección: UᵀU = KᵀPK); mínimo daño: G = KᵀĈ⁻¹K + 10⁻⁹·tr/m. a = G⁻¹·1; w = U a
            std::vector<double> G(static_cast<size_t>(m) * m, 0.0);
            double trk = 0;
            for (int j = 0; j < m; ++j)
                for (float kv : grs[j].k[l]) trk += static_cast<double>(kv) * kv;
            for (int a = 0; a < m; ++a)
                for (int b = 0; b < m; ++b) {
                    double s = 0;
                    if (vr.tipo == 0)
                        for (int i = 0; i < NI; ++i) s += U[static_cast<size_t>(i) * m + a] * U[static_cast<size_t>(i) * m + b];
                    else
                        for (int i = 0; i < NI; ++i) s += static_cast<double>(grs[a].k[l][i]) * U[static_cast<size_t>(i) * m + b];
                    G[static_cast<size_t>(a) * m + b] = s + (a == b && vr.tipo == 0 ? 1e-6 * trk / m : 0.0);
                }
            if (vr.tipo > 0) {
                double tg = 0;
                for (int a = 0; a < m; ++a) tg += G[static_cast<size_t>(a) * m + a];
                for (int a = 0; a < m; ++a) G[static_cast<size_t>(a) * m + a] += 1e-9 * tg / m;
            }
            std::vector<double> av(m, 1.0);
            for (int c = 0; c < m; ++c) {  // Gauss con pivote parcial
                int p = c;
                for (int i = c + 1; i < m; ++i)
                    if (std::fabs(G[static_cast<size_t>(i) * m + c]) > std::fabs(G[static_cast<size_t>(p) * m + c])) p = i;
                for (int j = 0; j < m; ++j) std::swap(G[static_cast<size_t>(c) * m + j], G[static_cast<size_t>(p) * m + j]);
                std::swap(av[c], av[p]);
                for (int i = c + 1; i < m; ++i) {
                    const double f = G[static_cast<size_t>(i) * m + c] / G[static_cast<size_t>(c) * m + c];
                    for (int j = c; j < m; ++j) G[static_cast<size_t>(i) * m + j] -= f * G[static_cast<size_t>(c) * m + j];
                    av[i] -= f * av[c];
                }
            }
            for (int c = m - 1; c >= 0; --c) {
                for (int j = c + 1; j < m; ++j) av[c] -= G[static_cast<size_t>(c) * m + j] * av[j];
                av[c] /= G[static_cast<size_t>(c) * m + c];
            }
            wv[l].assign(NI, 0.f);
            for (int i = 0; i < NI; ++i) {
                double s = 0;
                for (int j = 0; j < m; ++j) s += U[static_cast<size_t>(i) * m + j] * av[j];
                wv[l][i] = static_cast<float>(s);
            }
            // s en las claves de ajuste y en el control
            double s_aj = 0, s2 = 0, smax = 0;
            for (int j = 0; j < m; ++j) {
                double v = 0;
                for (int i = 0; i < NI; ++i) v += static_cast<double>(wv[l][i]) * grs[j].k[l][i];
                s_aj += v / m;
            }
            for (int t = 0; t < c_T; ++t) {
                double v = 0;
                for (int i = 0; i < NI; ++i) v += static_cast<double>(wv[l][i]) * Kc[l][static_cast<size_t>(t) * NI + i];
                s2 += v * v, smax = std::max(smax, std::fabs(v));
            }
            const double nW = norma(delta[l]) * norma(wv[l]);
            dW2 += nW * nW;
            const double nd2 = norma(delta[l]) * norma(delta[l]);
            energia_c += nd2 * s2 / c_T;
            std::printf("  capa %2d: s medio en las claves de ajuste %.4f; en el control s rms %.4f, máx %.4f; ‖ΔW‖ %.4g", l, s_aj, std::sqrt(s2 / c_T), smax, nW);
            if (fuera) {  // docs/44: el mismo s en las claves de fuera (lo que la proyección no vio)
                double s2h = 0;
                for (int t = 0; t < Nh; ++t) {
                    double v = 0;
                    for (int i = 0; i < NI; ++i) v += static_cast<double>(wv[l][i]) * Kh[l][static_cast<size_t>(t) * NI + i];
                    s2h += v * v;
                }
                energia_h += nd2 * s2h / Nh;
                std::printf("; en las claves de fuera s rms %.4f", std::sqrt(s2h / Nh));
            }
            std::printf("\n");
        }
        modo = 2;
        std::vector<double> La1, Le1, lp1;
        std::vector<std::vector<int>> rutas1;
        int ta1 = 0, te1 = 0, va1 = 0, ve1 = 0;
        bool ok = evaluar(aj, La1, ta1);
        va1 = vz_ult;
        ok = ok && evaluar(ev, Le1, te1);
        ve1 = vz_ult;
        ok = ok && control(lp1, rutas1);
        modo = 0;
        if (!ok) return 1;
        std::printf("objetivo entero por generación voraz (docs/42): ajuste %d de %d, no vistas %d de %d\n", va1, n_aj, ve1, n_eval);
        int sube = 0;
        for (size_t i = 0; i < Le1.size(); ++i) sube += Le1[i] > Le0[i];
        std::printf("‖ΔW‖ total %.4g\n", std::sqrt(dW2));
        if (!reparto) {  // docs/44: energía del cambio en la salida del compartido por token, E‖Δo‖² = Σ_l ‖δ_l‖²·E[s_l²]
            std::printf("energía prevista del cambio por token, E‖Δo‖²: en el control %.4g", energia_c);
            if (fuera) std::printf(", en las claves de fuera %.4g", energia_h);
            std::printf("\n");
        }
        std::printf("ajuste: log p %.3f → %.3f; primero acertado %d → %d de %d; p media por token %.4f → %.4f\n", media(La0), media(La1), ta0, ta1, n_aj,
                    ng::mates::exp(media(La0) / m0), ng::mates::exp(media(La1) / m0));
        std::printf("evaluación (no vistas): log p %.3f → %.3f (suben %d de %d); primero acertado %d → %d; p media por token %.4f → %.4f\n", media(Le0), media(Le1),
                    sube, n_eval, te0, te1, ng::mates::exp(media(Le0) / m0), ng::mates::exp(media(Le1) / m0));
        // prueba pareada del control por bloques de 64
        const int nb = c_T / 64;
        std::vector<double> bm(nb, 0.0);
        for (int b = 0; b < nb; ++b) {
            for (int t = b * 64; t < (b + 1) * 64; ++t) bm[b] += (lp1[t] - lp0[t]) / 64;
        }
        const double mb = media(bm);
        double vb = 0;
        for (double v : bm) vb += (v - mb) * (v - mb);
        const double se = nb > 1 ? std::sqrt(vb / (nb - 1) / nb) : 0.0, z = se > 0 ? mb / se : 0.0;
        long cambian = 0, total = 0;
        for (int l = 0; l < NL; ++l)
            for (int t = 0; t < c_T; ++t) {
                std::vector<int> a(rutas0[l].begin() + static_cast<long>(t) * qwen4::ACTIVOS, rutas0[l].begin() + static_cast<long>(t + 1) * qwen4::ACTIVOS),
                    b(rutas1[l].begin() + static_cast<long>(t) * qwen4::ACTIVOS, rutas1[l].begin() + static_cast<long>(t + 1) * qwen4::ACTIVOS);
                std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
                cambian += a != b, ++total;
            }
        std::printf("control: perplejidad %.4f → %.4f (%+.2f %%); Δ log p medio %+.5f, error típico %.5f, z = %+.2f; rutas cambiadas %ld de %ld → %s\n",
                    ng::mates::exp(-media(lp0)), ng::mates::exp(-media(lp1)), 100 * (ng::mates::exp(media(lp0) - media(lp1)) - 1), mb, se, z, cambian, total,
                    z >= -2 ? "ACEPTADA (el control no empeora de forma medible)" : "rechazada (el control empeora)");
        std::fflush(stdout);
        if (!guardar_parche.empty() && !reparto && z >= -2) {  // 2026-12-12: el parche local
            std::vector<parche::Capa> cs;
            for (int l : capas)
                if (!wv[l].empty()) cs.push_back({l, wv[l], delta[l]});
            const bool ok = parche::escribir(guardar_parche, cs);
            std::printf("parche de la variante %s (%zu capa(s)) guardado en %s: %s\n", vr.nombre, cs.size(), guardar_parche.c_str(), ok ? "sí" : "NO SE PUDO");
            std::fflush(stdout);
        }
        for (int l : capas) wv[l].clear();
        for (auto& w : wr) w.clear();
    }
    Q.al_compartido = nullptr, Q.al_experto = nullptr;
    if (fq) std::fclose(fq);
    return 0;
}

// ============================================================================ docs/110 §18: la sensibilidad (Fisher)
// fisher <nexllm> <tokenizer> <texto> <desde> <T> <ventanas> <dir salida> [--denso f] [--expertos f.q4e]
//   Por ventana de T tokens seguidos: la pasada adelante con cinta, la semilla ∇ log p(token siguiente) de cada fila
//   (el texto es del propio modelo: cada token siguiente es una muestra de su distribución, así que E[g gᵀ] es la Fisher
//   verdadera, no la empírica de un texto ajeno) y la pasada hacia atrás de las T filas. En cada capa lineal guarda, por
//   fila: x (entrada de qkv/z, 2048), o (entrada de out_proj, 4096), y los gradientes en la salida de qkv (8192), z (4096)
//   y out_proj (2048). Con ellos, fuera del modelo: ΔKL ≈ ½·E[(Σ gᵀ ΔW x)²] para cualquier cuantización.
//   Archivo v<k>.bin por ventana: "NGFI" T, log p (T double), y por capa lineal en orden x, o, gq, gz, gy (float).
static int fisher(int argc, char** argv) {
    const char *ruta = argv[2], *rtok = argv[3], *rtexto = argv[4];
    const size_t desde = std::strtoull(argv[5], nullptr, 10);
    const int T = std::atoi(argv[6]), nv = std::atoi(argv[7]);
    const std::string dir = argv[8];
    std::string rdenso, rexpertos;
    for (int i = 9; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--denso") rdenso = argv[++i];
        else if (a == "--expertos") rexpertos = argv[++i];
    }
    if (T < 2 || nv < 1) { std::printf("T ≥ 2 y ventanas ≥ 1\n"); return 1; }
    TokenizadorBPE tk;
    if (tokenizador(tk, rtok)) return 1;
    auto todo = tk.codificar(leer_texto(rtexto, desde, static_cast<size_t>(T) * nv * 12));
    if (static_cast<int>(todo.size()) < T * nv + 1) { std::printf("texto corto: %zu tokens\n", todo.size()); return 1; }
    nxlm2::Modelo M, Dn;
    if (abrir(M, ruta)) return 1;
    qwen4::Modelo Q(M);
    if (!rdenso.empty()) {
        if (abrir(Dn, rdenso.c_str())) return 1;
        Q.denso = &Dn;
    }
    FILE* fq = nullptr;
    std::vector<uint8_t> buf;
    const q4e::Forma forma4;
    int8_t niveles4[16];
    bool hay_niveles4 = false;
    if (!rexpertos.empty()) {
        uint32_t magia_e = 0;
        fq = std::fopen(rexpertos.c_str(), "rb");
        std::vector<uint8_t> cab(4096);
        if (!fq || std::fread(cab.data(), 1, cab.size(), fq) != cab.size()) { std::printf("archivo de expertos no válido\n"); return 1; }
        std::memcpy(&magia_e, cab.data(), 4);
        if (magia_e != q4e::MAGIA) { std::printf("fisher sólo lee expertos .q4e\n"); return 1; }
        hay_niveles4 = q4e::leer_niveles(cab.data(), niveles4);
        std::printf("expertos de 4 bits (.q4e)%s: %s\n", hay_niveles4 ? " con niveles no uniformes" : "", rexpertos.c_str());
        std::setvbuf(fq, nullptr, _IONBF, 0);
        Q.girados = true;
        Q.fuente_expertos = [&](int l, int e0, int n, float* gu, float* dn) {
            buf.resize(static_cast<size_t>(n) * forma4.registro());
            if (_fseeki64(fq, static_cast<long long>(forma4.desplazamiento(l, e0)), SEEK_SET) != 0) return false;
            if (std::fread(buf.data(), 1, buf.size(), fq) != buf.size()) return false;
            for (int k = 0; k < n; ++k) {
                const uint8_t* r = buf.data() + static_cast<size_t>(k) * forma4.registro();
                float* g = gu + static_cast<size_t>(k) * 2 * qwen4::INTER * qwen4::D;
                float* d = dn + static_cast<size_t>(k) * qwen4::D * qwen4::INTER;
                if (hay_niveles4) q4e::desempaquetar_t(r, 2 * qwen4::INTER, qwen4::D, g, niveles4), q4e::desempaquetar_t(r + forma4.bytes_gu(), qwen4::D, qwen4::INTER, d, niveles4);
                else q4e::desempaquetar(r, 2 * qwen4::INTER, qwen4::D, g), q4e::desempaquetar(r + forma4.bytes_gu(), qwen4::D, qwen4::INTER, d);
            }
            return true;
        };
    }
    constexpr int L = qwen4::CAPAS, D = qwen4::D, NQ = qwen4::LQKV, NV = qwen4::LV * qwen4::LVD;
    // por capa lineal: x, o (de la pasada adelante) y gq, gz, gy (de la de atrás), T filas cada uno
    struct Capa { std::vector<float> x, o, gq, gz, gy; };
    std::vector<Capa> C(L);
    Q.cinta = true, Q.cinta_filas = T, Q.cinta_nueve = false;
    Q.al_lineal = [&](int l, int cual, const std::vector<float>& X, int n, int K) {
        if (n != T) return;
        (cual == 0 ? C[l].x : C[l].o).assign(X.begin(), X.begin() + static_cast<size_t>(n) * K);
    };
    Q.al_lineal_atras = [&](int l, int cual, const float* G, int W, int N) {
        if (W != T) return;
        auto& v = cual == 0 ? C[l].gq : cual == 1 ? C[l].gz : C[l].gy;
        v.assign(G, G + static_cast<size_t>(W) * N);
    };
    std::printf("fisher: %d ventanas de %d tokens desde el byte %zu de %s → %s\n\nventana  log p medio   adelante  atrás   s\n", nv, T, desde, rtexto, dir.c_str());
    double lp_total = 0;
    for (int v = 0; v < nv; ++v) {
        char nombre[64];
        std::snprintf(nombre, sizeof(nombre), "/v%03d.bin", v);
        const std::string salida = dir + nombre;
        if (std::FILE* e = std::fopen(salida.c_str(), "rb")) { std::fclose(e); std::printf("%s ya existe: no se sobrescribe\n", salida.c_str()); return 1; }
        const double t0 = ahora();
        for (auto& c : C) c = Capa{};
        const std::vector<int> ids(todo.begin() + static_cast<long>(v) * T, todo.begin() + static_cast<long>(v) * T + T + 1);
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> x;
        if (!Q.adelante(E, std::vector<int>(ids.begin(), ids.begin() + T), x)) { std::printf("fallo adelante\n"); return 1; }
        const double t1 = ahora();
        std::vector<float> G;
        std::vector<double> lp;
        if (!Q.semillas_logp(x.data(), T, std::vector<int>(ids.begin() + 1, ids.end()), std::vector<float>(T, 1.f), G, lp)) { std::printf("fallo en las semillas\n"); return 1; }
        if (!Q.atras_filas(E, G, nullptr)) { std::printf("fallo hacia atrás\n"); return 1; }
        const double t2 = ahora();
        std::FILE* f = std::fopen(salida.c_str(), "wb");
        if (!f) { std::printf("no se pudo escribir %s\n", salida.c_str()); return 1; }
        bool ok = std::fwrite("NGFI", 1, 4, f) == 4 && std::fwrite(&T, 4, 1, f) == 1 && std::fwrite(lp.data(), 8, lp.size(), f) == lp.size();
        for (int l = 0; l < L && ok; ++l) {
            if (qwen4::capa_completa(l)) continue;
            const Capa& c = C[l];
            const size_t n[5] = {static_cast<size_t>(T) * D, static_cast<size_t>(T) * NV, static_cast<size_t>(T) * NQ, static_cast<size_t>(T) * NV, static_cast<size_t>(T) * D};
            const std::vector<float>* p[5] = {&c.x, &c.o, &c.gq, &c.gz, &c.gy};
            for (int k = 0; k < 5 && ok; ++k) {
                if (p[k]->size() != n[k]) { std::printf("capa %d: falta la pieza %d (%zu de %zu)\n", l, k, p[k]->size(), n[k]); ok = false; break; }
                ok = std::fwrite(p[k]->data(), 4, n[k], f) == n[k];
            }
        }
        ok = (std::fclose(f) == 0) && ok;
        if (!ok) { std::printf("fallo al escribir %s\n", salida.c_str()); return 1; }
        double m = 0;
        for (double a : lp) m += a / T;
        lp_total += m / nv;
        std::printf("%6d  %10.5f   %7.1f  %6.1f  %.0f\n", v, m, t1 - t0, t2 - t1, ahora() - t0);
        std::fflush(stdout);
    }
    std::printf("log p medio %.5f en %d tokens\n", lp_total, T * nv);
    if (fq) std::fclose(fq);
    return 0;
}

// ============================================================================ docs/38: G, ajuste del sesgo del enrutador
// ajustar-sesgo <nexllm> <tokenizer> <texto> <desde> <T> <ventanas> <iteraciones> <mu> <salida> [--denso f] [--expertos f]
//   b (40 × 256, sumado a los logits del enrutador: elección y pesos) que sube la log-verosimilitud media del texto de
//   ajuste (ventanas de T tokens seguidas desde <desde>, cada una con su pasada hacia atrás de T filas) con −(μ/2)‖b‖²
//   (cerca del modelo base, b = 0). Adam sobre el gradiente por los pesos de la ruta (la elección es escalonada: un
//   experto no elegido no recibe gradiente). Escribe b (float, 40 × 256) en <salida> (no sobrescribe).
static int ajustar_sesgo(int argc, char** argv) {
    const char *ruta = argv[2], *rtok = argv[3], *rtexto = argv[4];
    const size_t desde = std::strtoull(argv[5], nullptr, 10);
    const int T = std::atoi(argv[6]), nv = std::atoi(argv[7]), iters = std::atoi(argv[8]);
    const double mu = std::atof(argv[9]);
    const std::string salida = argv[10];
    std::string rdenso, rexpertos;
    for (int i = 11; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--denso") rdenso = argv[++i];
        else if (a == "--expertos") rexpertos = argv[++i];
    }
    if (std::FILE* e = std::fopen(salida.c_str(), "rb")) { std::fclose(e); std::printf("%s ya existe: no se sobrescribe\n", salida.c_str()); return 1; }
    TokenizadorBPE tk;
    if (tokenizador(tk, rtok)) return 1;
    auto todo = tk.codificar(leer_texto(rtexto, desde, static_cast<size_t>(T) * nv * 12));
    if (static_cast<int>(todo.size()) < T * nv + 1) { std::printf("texto corto\n"); return 1; }
    nxlm2::Modelo M, Dn;
    if (abrir(M, ruta)) return 1;
    qwen4::Modelo Q(M);
    if (!rdenso.empty()) {
        if (abrir(Dn, rdenso.c_str())) return 1;
        Q.denso = &Dn;
    }
    FILE* fq = nullptr;
    q9::Forma forma;
    std::vector<uint8_t> buf;
    if (!rexpertos.empty()) {
        fq = std::fopen(rexpertos.c_str(), "rb");
        q9::Cabecera c{};
        if (!fq || std::fread(&c, sizeof(c), 1, fq) != 1 || c.magia != q9::MAGIA || static_cast<uint64_t>(c.registro) != forma.registro()) return 1;
        std::setvbuf(fq, nullptr, _IONBF, 0);
        Q.girados = true;
        Q.fuente_expertos = [&](int l, int e0, int n, float* gu, float* dn) {
            buf.resize(static_cast<size_t>(n) * forma.registro());
            if (_fseeki64(fq, static_cast<long long>(forma.desplazamiento(l, e0)), SEEK_SET) != 0) return false;
            if (std::fread(buf.data(), 1, buf.size(), fq) != buf.size()) return false;
            for (int k = 0; k < n; ++k) {
                const uint8_t* r = buf.data() + static_cast<size_t>(k) * forma.registro();
                q9::desempaquetar(r, 2 * qwen4::INTER, qwen4::D, gu + static_cast<size_t>(k) * 2 * qwen4::INTER * qwen4::D);
                q9::desempaquetar(r + forma.bytes_gu(), qwen4::D, qwen4::INTER, dn + static_cast<size_t>(k) * qwen4::D * qwen4::INTER);
            }
            return true;
        };
    }
    constexpr int L = qwen4::CAPAS, NE = qwen4::EXPERTOS, D = qwen4::D;
    Q.sesgo_logits.assign(L, std::vector<float>(NE, 0.f));
    std::vector<double> m1(static_cast<size_t>(L) * NE, 0), m2(m1.size(), 0), gb(m1.size());
    const double lr = 0.02, b1 = 0.9, b2 = 0.999;
    Q.cinta = true, Q.cinta_filas = T, Q.cinta_nueve = false;
    Q.al_enrutador_atras = [&](int l, const std::vector<float>& g256) {
        for (int w = 0; w < T; ++w)
            for (int e = 0; e < NE; ++e) gb[static_cast<size_t>(l) * NE + e] += g256[static_cast<size_t>(w) * NE + e];
    };
    std::printf("ajuste del sesgo: %d ventanas de %d tokens desde el byte %zu, μ = %g, Adam lr %g\n\niter  log p medio   ‖b‖     máx |b|   s\n", nv, T, desde, mu, lr);
    for (int it = 0; it <= iters; ++it) {
        const double t0 = ahora();
        std::fill(gb.begin(), gb.end(), 0.0);
        double Lm = 0;
        for (int v = 0; v < nv; ++v) {
            const std::vector<int> ids(todo.begin() + static_cast<long>(v) * T, todo.begin() + static_cast<long>(v) * T + T + 1);
            qwen4::Estado E;
            E.iniciar();
            std::vector<float> x;
            if (!Q.adelante(E, std::vector<int>(ids.begin(), ids.begin() + T), x)) return 1;
            std::vector<float> G;
            std::vector<double> lp;
            const std::vector<float> peso(T, 1.f / (T * nv));
            if (!Q.semillas_logp(x.data(), T, std::vector<int>(ids.begin() + 1, ids.end()), peso, G, lp)) return 1;
            for (double a : lp) Lm += a / (T * nv);
            if (it < iters && !Q.atras_filas(E, G, nullptr)) { std::printf("fallo hacia atrás\n"); return 1; }
        }
        double nb = 0, mb = 0;
        for (int l = 0; l < L; ++l)
            for (int e = 0; e < NE; ++e) nb += Q.sesgo_logits[l][e] * Q.sesgo_logits[l][e], mb = std::max(mb, static_cast<double>(std::fabs(Q.sesgo_logits[l][e])));
        std::printf("%4d  %10.5f  %8.4f  %8.4f  %.0f\n", it, Lm, std::sqrt(nb), mb, ahora() - t0);
        std::fflush(stdout);
        if (it == iters) break;
        for (int l = 0; l < L; ++l)  // ascenso (Adam) sobre log p − (μ/2)‖b‖²
            for (int e = 0; e < NE; ++e) {
                const size_t k = static_cast<size_t>(l) * NE + e;
                const double g = gb[k] - mu * Q.sesgo_logits[l][e];
                m1[k] = b1 * m1[k] + (1 - b1) * g, m2[k] = b2 * m2[k] + (1 - b2) * g * g;
                const double mh = m1[k] / (1 - std::pow(b1, it + 1)), vh = m2[k] / (1 - std::pow(b2, it + 1));
                Q.sesgo_logits[l][e] += static_cast<float>(lr * mh / (std::sqrt(vh) + 1e-12));
            }
    }
    std::vector<float> b;
    for (int l = 0; l < L; ++l) b.insert(b.end(), Q.sesgo_logits[l].begin(), Q.sesgo_logits[l].end());
    if (!escribir(salida, b.data(), b.size() * 4)) { std::printf("no se pudo escribir %s\n", salida.c_str()); return 1; }
    std::printf("sesgo en %s\n", salida.c_str());
    (void)D;
    if (fq) std::fclose(fq);
    return 0;
}

// ================================================================================================================
// docs/56: lente por capa (F4 de docs/31) e informe por token en una sola orden (ppl … --informe <base>), y la lente
// ajustada (ppl … --lente-entrenar … --lente-evaluar …). Piezas en nucleo/lente.hpp.

static std::string pieza_vis(const TokenizadorBPE& tk, int id) {  // espacios como ·, saltos y tabuladores escapados
    if (id < 0) return "—";
    std::string s = tk.descodificar(id), o;
    for (char c : s)
        o += c == ' ' ? std::string("\xC2\xB7") : c == '\n' ? std::string("\\n") : c == '\t' ? std::string("\\t") : c == '\r' ? std::string("\\r") : std::string(1, c);
    return o;
}
// una cadena JSON (docs/104 §8.7: los apuntes del veto en /api/estado)
static std::string texto_json(const std::string& s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') o += '\\', o += static_cast<char>(c);
        else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
        } else o += static_cast<char>(c);
    }
    return o + "\"";
}

// margen del enrutador de cada fila de la llamada: 8.º logit − 9.º (la ruta elige los 8 mayores; docs/34 §1, docs/36 §1)
static void margenes_enrutador(const std::vector<float>& lg, int TT, int base, int capa, std::vector<float>& sal) {
    constexpr int E = qwen4::EXPERTOS, A = qwen4::ACTIVOS;
    for (int t = 0; t < TT; ++t) {
        const float* r = &lg[static_cast<size_t>(t) * E];
        float v[A + 1];
        int n = 0;
        for (int e = 0; e < E; ++e) {
            if (n == A + 1 && !(r[e] > v[A])) continue;
            int i = std::min(n, A);
            while (i > 0 && r[e] > v[i - 1]) v[i] = v[i - 1], --i;
            v[i] = r[e];
            n = std::min(A + 1, n + 1);
        }
        const size_t k = static_cast<size_t>(base + t) * qwen4::CAPAS + capa;
        if (k < sal.size()) sal[k] = v[A - 1] - v[A];
    }
}

// La lente sobre P posiciones con R filas (entradas de lm_head) cada una; la fila 0 es la final, la referencia de la KL.
// obj[p] = el token cuyo rango se cuenta (el que el modelo acaba eligiendo; −1: ninguno). Se pasa por lm_head en tandas
// de ≤ 256 filas: así X (≤ 2 MB) se queda en la caché mientras se recorren las 248 320 filas.
static bool pasar_lente(qwen4::Modelo& Q, int P, int R, const std::function<const float*(int, int)>& fila, const std::vector<int>& obj,
                        std::vector<lente::Fila>& F) {
    constexpr int D = qwen4::D;
    F.assign(static_cast<size_t>(P) * R, lente::Fila{});
    const int por_tanda = std::max(1, 256 / R);
    std::vector<double> w(D);
    std::vector<float> X;
    for (int p0 = 0; p0 < P; p0 += por_tanda) {
        const int np = std::min(por_tanda, P - p0), n = np * R;
        X.resize(static_cast<size_t>(n) * D);
        for (int i = 0; i < np; ++i) {
            const int o = obj[p0 + i];
            if (o >= 0 && !Q.fila_lm_double(o, w.data())) return false;
            for (int r = 0; r < R; ++r) {
                const float* x = fila(p0 + i, r);
                std::copy_n(x, D, &X[static_cast<size_t>(i * R + r) * D]);
                lente::Fila& f = F[static_cast<size_t>(p0 + i) * R + r];
                f.obj = o;
                if (o >= 0) {
                    double u = 0;
                    for (int j = 0; j < D; ++j) u += w[j] * x[j];
                    f.umbral = u;
                }
            }
        }
        const bool ok = Q.lm_trozos(X.data(), n, 4096, [&](int f0, int m, const float* z, const int8_t*, const float*) {
            qwen4::para(n, [&](int a, int b) {
                for (int k = a; k < b; ++k)
                    F[static_cast<size_t>(p0) * R + k].trozo(f0, m, z + static_cast<size_t>(k) * m, z + static_cast<size_t>(k / R * R) * m);
            });
        });
        if (!ok) return false;
    }
    return true;
}

// los componentes de docs/32 §3 (incrustación, n-gramas, mezcla, compartido y expertos de cada capa)
static std::string nombre_componente(const qwen4::Modelo::Componente& q) {
    char b[64];
    switch (q.tipo) {
        case 0: return "incrustación";
        case 1: return "n-gramas (capa 1)";
        case 2: std::snprintf(b, sizeof b, "capa %d %s", q.capa, qwen4::capa_completa(q.capa) ? "atención" : "DeltaNet"); return b;
        case 3: std::snprintf(b, sizeof b, "capa %d compartido", q.capa); return b;
        default: std::snprintf(b, sizeof b, "capa %d experto %d", q.capa, q.experto); return b;
    }
}
struct Empuje {
    std::string nombre;
    double v = 0, congelado = 0;
};
// los 5 componentes que más mueven el logit de tok en la última fila de la última pasada (hecha con Q.atribuir): el
// directo real de docs/32 §3 (quitar cada uno de H y rehacer la mezcla final de verdad; los 402 en un lote) o, con
// gradiente (la pasada hecha con Q.cinta), el híbrido de docs/33 §2. ident = |Σ congelado − logit| / Σ|congelado|.
static bool empujes(qwen4::Modelo& Q, qwen4::Estado& E, int tok, const float* ult, bool gradiente, std::vector<Empuje>& top, double& logit, double& ident) {
    constexpr int D = qwen4::D, DH = qwen4::DH, HC = qwen4::HC;
    std::vector<float> wu;
    if (!Q.fila_lm(tok, wu)) return false;
    logit = 0;
    for (int i = 0; i < D; ++i) logit += static_cast<double>(wu[i]) * ult[i];
    const auto& cf = Q.coef_final;
    const auto& C = Q.componentes;
    if (cf.size() != static_cast<size_t>(DH) || C.empty() || Q.H_final.size() != static_cast<size_t>(DH)) return false;
    // ⟨g, c⟩ con la inyección del componente si es de D (g: DH)
    auto prod = [&](auto g, const qwen4::Modelo::Componente& q) {
        double v = 0;
        if (static_cast<int>(q.v.size()) == DH)
            for (int i = 0; i < DH; ++i) v += static_cast<double>(g[i]) * q.v[i];
        else
            for (int s = 0; s < HC; ++s) {
                double p = 0;
                for (int i = 0; i < D; ++i) p += static_cast<double>(g[s * D + i]) * q.v[i];
                v += q.inj[s] * p;
            }
        return v;
    };
    std::vector<double> a(DH);
    for (int s = 0; s < HC; ++s)
        for (int i = 0; i < D; ++i) a[s * D + i] = static_cast<double>(cf[s * D + i]) * wu[i];
    std::vector<double> cong(C.size());
    double suma = 0, sabs = 0;
    for (size_t j = 0; j < C.size(); ++j) cong[j] = prod(a.data(), C[j]), suma += cong[j], sabs += std::fabs(cong[j]);
    ident = std::fabs(suma - logit) / std::max(1e-30, sabs);
    // directo real, en un lote (fila 0 = la referencia)
    std::vector<float> Hs((C.size() + 1) * DH);
    std::copy(Q.H_final.begin(), Q.H_final.end(), Hs.begin());
    for (size_t j = 0; j < C.size(); ++j) {
        float* h = &Hs[(j + 1) * DH];
        std::copy(Q.H_final.begin(), Q.H_final.end(), h);
        if (static_cast<int>(C[j].v.size()) == DH)
            for (int i = 0; i < DH; ++i) h[i] -= C[j].v[i];
        else
            for (int s = 0; s < HC; ++s)
                for (int i = 0; i < D; ++i) h[s * D + i] -= C[j].inj[s] * C[j].v[i];
    }
    std::vector<double> zs;
    if (!Q.logits_mezcla(Hs, static_cast<int>(C.size() + 1), wu, zs)) return false;
    std::vector<double> val(C.size());
    for (size_t j = 0; j < C.size(); ++j) val[j] = zs[0] - zs[j + 1];
    if (gradiente) {  // híbrido = lineal − ⟨g tras el MoE de la capa 39, c⟩ + directo real
        std::vector<float> g0, gn;
        std::vector<std::vector<float>> gm(qwen4::CAPAS), go(qwen4::CAPAS);
        const bool ok = Q.atras(E, tok, {qwen4::Modelo::Canal{}}, [&](int p, int l, const std::vector<float>& g) {
            std::vector<float> v(g.begin(), g.begin() + DH);
            if (p == 0) g0 = std::move(v);
            else if (p == 1) gn = std::move(v);
            else if (p == 2) gm[l] = std::move(v);
            else go[l] = std::move(v);
        });
        if (!ok) return false;
        const auto& gF = go[qwen4::CAPAS - 1];
        for (size_t j = 0; j < C.size(); ++j) {
            const auto& q = C[j];
            const std::vector<float>& g = q.tipo == 0 ? g0 : q.tipo == 1 ? gn : q.tipo == 2 ? gm[q.capa] : go[q.capa];
            if (g.size() != static_cast<size_t>(DH) || gF.size() != static_cast<size_t>(DH)) return false;
            val[j] += prod(g.data(), q) - prod(gF.data(), q);
        }
    }
    std::vector<size_t> o(C.size());
    for (size_t j = 0; j < o.size(); ++j) o[j] = j;
    const size_t k = std::min<size_t>(5, o.size());
    std::partial_sort(o.begin(), o.begin() + static_cast<long>(k), o.end(), [&](size_t p, size_t q) { return std::fabs(val[p]) > std::fabs(val[q]); });
    top.clear();
    for (size_t j = 0; j < k; ++j) top.push_back({nombre_componente(C[o[j]]), val[o[j]], cong[o[j]]});
    return true;
}

static bool existe(const std::string& r) {
    if (std::FILE* f = std::fopen(r.c_str(), "rb")) { std::fclose(f); return true; }
    return false;
}

// ppl … --informe <base> | --lente-ultimos N | --lente-pos a,b,…: una pasada larga con las filas 0…T−N−1 y las N
// últimas de una en una (cada una es la última fila de su pasada: atribución y su argmax como en la generación); luego
// lm_head por trozos sobre las T filas (log p, mejor, 5 primeros, entropía y el certificado fila a fila) y la lente
// sobre las posiciones elegidas (40 capas × lm_head entero, en tandas).
static int informe_ppl(qwen4::Modelo& Q, TokenizadorBPE& tk, const std::vector<int>& ids, int T, const Opciones& op) {
    constexpr int D = qwen4::D, DH = qwen4::DH, L = qwen4::CAPAS, V = qwen4::VOCAB;
    const bool con_informe = !op.informe.empty();
    const int N = std::max(0, std::min(T, op.lente_ultimos >= 0 ? op.lente_ultimos : con_informe ? 8 : 0));
    const int corte = T - N;
    std::vector<int> lpos;
    for (int p : op.lente_pos)
        if (p >= 0 && p < corte) lpos.push_back(p);
    for (int p = corte; p < T; ++p) lpos.push_back(p);
    std::sort(lpos.begin(), lpos.end());
    lpos.erase(std::unique(lpos.begin(), lpos.end()), lpos.end());
    const int P = static_cast<int>(lpos.size());
    std::vector<int> il(T, -1);
    for (int i = 0; i < P; ++i) il[lpos[i]] = i;
    std::FILE *ftxt = nullptr, *ftsv = nullptr, *flen = nullptr;
    if (con_informe) {
        for (const char* s : {".txt", ".tsv", "_lente.tsv"})
            if (existe(op.informe + s)) { std::printf("%s%s ya existe: no se sobrescribe\n", op.informe.c_str(), s); return 1; }
        ftxt = std::fopen((op.informe + ".txt").c_str(), "wb"), ftsv = std::fopen((op.informe + ".tsv").c_str(), "wb"),
        flen = std::fopen((op.informe + "_lente.tsv").c_str(), "wb");
        if (!ftxt || !ftsv || !flen) { std::printf("no se pudieron abrir los archivos de %s\n", op.informe.c_str()); return 1; }
    }
    std::printf("docs/56: %d filas; %d en una pasada y %d de una en una%s; lente en %d posiciones\n", T, corte, N,
                con_informe ? (op.informe_gradiente ? " (atribución híbrida)" : " (atribución: directo real)") : "", P);
    std::vector<float> XL(static_cast<size_t>(P) * L * D), Xf(static_cast<size_t>(T) * D),
        marg(static_cast<size_t>(T) * L, std::numeric_limits<float>::quiet_NaN());
    int base = 0;
    bool fallo_hook = false;
    double s_mezcla = 0;
    Q.al_enrutador = [&](int l, const std::vector<float>&, int TT, const std::vector<float>& lg, const int8_t*, const float*) { margenes_enrutador(lg, TT, base, l, marg); };
    Q.tras_moe = [&](int l, std::vector<float>& H, int TT) {
        std::vector<int> ts;
        for (int t = 0; t < TT; ++t)
            if (base + t < T && il[base + t] >= 0) ts.push_back(t);
        if (ts.empty()) return;
        const double a = ahora();
        std::vector<float> Hs(ts.size() * DH), xm;
        for (size_t k = 0; k < ts.size(); ++k) std::copy_n(&H[static_cast<size_t>(ts[k]) * DH], DH, &Hs[k * DH]);
        if (!Q.mezcla_final(Hs, static_cast<int>(ts.size()), xm)) { fallo_hook = true; return; }
        for (size_t k = 0; k < ts.size(); ++k) std::copy_n(&xm[k * D], D, &XL[(static_cast<size_t>(il[base + ts[k]]) * L + l) * D]);
        s_mezcla += ahora() - a;
    };
    qwen4::Estado E;
    E.iniciar();
    std::vector<float> x;
    double t0 = ahora();
    if (corte > 0) {
        base = 0;
        if (!Q.adelante(E, std::vector<int>(ids.begin(), ids.begin() + corte), x) || fallo_hook) { std::printf("fallo en la pasada\n"); return 1; }
        std::copy(x.begin(), x.end(), Xf.begin());
    }
    const double t_larga = ahora() - t0;
    Q.traza = false;
    std::vector<std::vector<Empuje>> emp(T);
    std::vector<double> emp_logit(T, 0), emp_ident(T, 0);
    std::vector<int> emp_tok(T, -1);
    double t_pasos = 0, t_cab = 0, t_atr = 0;
    for (int p = corte; p < T; ++p) {
        base = p;
        Q.atribuir = con_informe;
        Q.cinta = con_informe && op.informe_gradiente;
        if (Q.cinta) Q.cinta_nueve = false;
        double a = ahora();
        if (!Q.adelante(E, {ids[p]}, x) || fallo_hook) { std::printf("fallo en la pasada de la posición %d\n", p); return 1; }
        std::copy(x.begin(), x.end(), &Xf[static_cast<size_t>(p) * D]);
        const double tp = ahora() - a;
        t_pasos += tp;
        if (con_informe) {
            a = ahora();
            std::vector<double> lp1;
            std::vector<int> m1;
            if (!Q.cabeza(x, 1, {}, lp1, m1)) { std::printf("fallo en lm_head\n"); return 1; }
            const double tc = ahora() - a;
            t_cab += tc, a = ahora();
            emp_tok[p] = m1[0];
            if (!empujes(Q, E, m1[0], x.data(), op.informe_gradiente, emp[p], emp_logit[p], emp_ident[p])) { std::printf("fallo en la atribución\n"); return 1; }
            const double ta = ahora() - a;
            t_atr += ta;
            std::printf("  posición %d: pasada %.2f s, lm_head %.2f s, atribución %.2f s (identidad %.1e)\n", p, tp, tc, ta, emp_ident[p]);
            std::fflush(stdout);
        }
        Q.atribuir = false, Q.cinta = false;
    }
    Q.tras_moe = nullptr, Q.al_enrutador = nullptr;
    // lm_head por trozos sobre las T filas, con el certificado fila a fila
    t0 = ahora();
    Certificado C;
    C.iniciar(V, D);
    const int dcert = T <= 4 ? D / 64 + 8 : D / 8 + 4;  // la profundidad del núcleo con T filas (nucleo/certificado.hpp)
    std::vector<lente::Fila> F(T);
    std::vector<lente::CertFila> CF(T);
    for (int t = 0; t < T; ++t) F[t].obj = ids[t + 1], CF[t].preparar(&Xf[static_cast<size_t>(t) * D], D, dcert);
    bool hay_cert = true;
    if (!Q.lm_trozos(Xf.data(), T, 4096, [&](int f0, int m, const float* z, const int8_t* q, const float* e) {
            if (q) C.normas_i8(f0, m, q, e);
            else hay_cert = false;
            qwen4::para(T, [&](int u, int w) {
                for (int t = u; t < w; ++t) {
                    F[t].trozo(f0, m, z + static_cast<size_t>(t) * m, nullptr);
                    if (hay_cert) CF[t].trozo(f0, m, z + static_cast<size_t>(t) * m, C);
                }
            });
        })) { std::printf("fallo en lm_head\n"); return 1; }
    const double t_lm = ahora() - t0;
    t0 = ahora();
    std::vector<lente::CertFila::Res> CR(T);
    if (hay_cert)
        for (int t = 0; t < T; ++t) CR[t] = CF[t].cerrar(C, &Xf[static_cast<size_t>(t) * D], D, dcert, [&](int f, double* w) { return Q.fila_lm_double(f, w); });
    const double t_cert1 = ahora() - t0;
    // la lente
    t0 = ahora();
    const int R = 1 + L;
    std::vector<int> objL(P);
    for (int i = 0; i < P; ++i) objL[i] = F[lpos[i]].arg();
    std::vector<lente::Fila> FL;
    if (P > 0 &&
        !pasar_lente(Q, P, R, [&](int i, int r) { return r == 0 ? &Xf[static_cast<size_t>(lpos[i]) * D] : &XL[(static_cast<size_t>(i) * L + r - 1) * D]; }, objL, FL)) {
        std::printf("fallo en la lente\n");
        return 1;
    }
    const double t_lente = ahora() - t0;
    std::vector<int> decide(T, -2);  // −2: sin lente; −1: ni la capa 39 coincide con la final
    for (int i = 0; i < P; ++i) {
        int d = -1;
        for (int l = L - 1; l >= 0 && FL[static_cast<size_t>(i) * R + 1 + l].arg() == objL[i]; --l) d = l;
        decide[lpos[i]] = d;
    }
    // la alarma con la sorpresa (docs/34 §4)
    std::vector<double> sorpresa(T), pval(T, std::numeric_limits<double>::quiet_NaN()), lM(T, pval[0]), lD(T, pval[0]);
    for (int t = 0; t < T; ++t) sorpresa[t] = -(F[t].z_obj - F[t].lse());
    piezas::PValorConforme PV;
    piezas::Alarma AL;
    int ini_alarma = 0;
    std::string desc_cal;
    if (!op.alarma_cal.empty()) {
        std::ifstream f(op.alarma_cal, std::ios::binary);
        int32_t cab[4] = {};
        if (!f || !f.read(reinterpret_cast<char*>(cab), sizeof cab) || cab[0] <= 0) { std::printf("no se pudo leer %s\n", op.alarma_cal.c_str()); return 1; }
        std::vector<double> lpc(static_cast<size_t>(cab[0]));
        f.seekg(static_cast<std::streamoff>(sizeof cab + 4 * (static_cast<size_t>(cab[0]) + 1)));
        if (!f.read(reinterpret_cast<char*>(lpc.data()), static_cast<std::streamsize>(lpc.size() * 8))) { std::printf("%s: corto\n", op.alarma_cal.c_str()); return 1; }
        for (double& v : lpc) v = -v;
        PV.calibrar(lpc);
        desc_cal = "calibración: " + std::to_string(lpc.size()) + " tokens de " + op.alarma_cal;
    } else {
        ini_alarma = std::min(op.alarma_n, T / 2);
        PV.calibrar(std::vector<double>(sorpresa.begin(), sorpresa.begin() + ini_alarma));
        desc_cal = "calibración: los " + std::to_string(ini_alarma) + " primeros tokens de este texto";
    }
    const double umbral_alarma = ng::mates::log(op.alarma_c);
    int primera_alarma = -1;
    for (int t = ini_alarma; t < T; ++t) {
        pval[t] = PV.p(sorpresa[t]);
        AL.poner(pval[t]);
        lM[t] = AL.log_martingala(), lD[t] = AL.log_detector();
        if (primera_alarma < 0 && (lM[t] >= umbral_alarma || lD[t] >= umbral_alarma)) primera_alarma = t;
    }
    // ---- resumen
    double slp = 0;
    int acierto = 0, firmes = 0, cert_hechos = 0;
    double min_holgura = lente::INF;
    for (int t = 0; t < T; ++t) {
        slp += F[t].z_obj - F[t].lse(), acierto += F[t].arg() == ids[t + 1];
        if (CR[t].estado >= 0) ++cert_hechos, firmes += CR[t].estado == 1;
        if (CR[t].estado == 1 && CR[t].cota > 0) min_holgura = std::min(min_holgura, CR[t].margen / CR[t].cota);
    }
    char lin[512];
    std::string res;
    auto anotar = [&](const char* fmt, auto... args) {
        std::snprintf(lin, sizeof lin, fmt, args...);
        res += lin;
    };
    anotar("%d tokens: perplejidad %.3f, acierto del primero %.1f %%\n", T, ng::mates::exp(-slp / T), 100.0 * acierto / T);
    anotar("certificado del argmax (d = %d): %d firmes de %d; holgura mínima de los firmes (margen / cota) %.3g\n", dcert, firmes, cert_hechos, min_holgura);
    anotar("tiempos: pasada larga %.1f s (%d filas); %d pasadas de una fila %.2f s cada una", t_larga, corte, N, N ? t_pasos / N : 0.0);
    if (con_informe && N) anotar(", su lm_head %.2f s y atribución %.2f s por posición", t_cab / N, t_atr / N);
    anotar("\n          mezclas de la lente %.2f s en total; lm_head de las %d filas + certificado nivel 0 %.2f s; nivel 1 %.2f s; lente %.2f s (%.2f s por posición, %d filas de lm_head cada una)\n",
           s_mezcla, T, t_lm, t_cert1, t_lente, P ? t_lente / P : 0.0, R);
    if (P > 0) {
        std::vector<int> ds;
        int nunca = 0;
        for (int p : lpos) (decide[p] >= 0 ? ds.push_back(decide[p]) : (void)++nunca);
        std::sort(ds.begin(), ds.end());
        if (!ds.empty())
            anotar("capa de decisión (la lente coincide con la final desde ahí hasta la 39) en %d posiciones: mediana %d, cuartiles %d y %d, mín %d, máx %d; sin decisión: %d\n",
                   P, ds[ds.size() / 2], ds[ds.size() / 4], ds[ds.size() * 3 / 4], ds.front(), ds.back(), nunca);
        anotar("KL(final ‖ lente) media por capa y acierto del top-1 de la lente (las %d posiciones):\n", P);
        for (int l = 0; l < L; ++l) {
            double kl = 0;
            int a1 = 0;
            for (int i = 0; i < P; ++i) {
                const auto& f = FL[static_cast<size_t>(i) * R + 1 + l];
                kl += f.kl(FL[static_cast<size_t>(i) * R]) / P, a1 += f.arg() == objL[i];
            }
            anotar("  capa %2d  KL %7.3f  top-1 %5.1f %%%s", l, kl, 100.0 * a1 / P, l % 2 ? "\n" : "   |");
        }
    }
    anotar("alarma (docs/34 §4, sorpresa, c = %g; %s): %s\n", op.alarma_c, desc_cal.c_str(),
           primera_alarma < 0 ? "no salta" : ("salta en la posición " + std::to_string(primera_alarma)).c_str());
    std::printf("\n%s", res.c_str());
    if (!con_informe) return 0;
    // ---- el informe: texto legible y TSV
    auto top5 = [&](const lente::Fila& f) {
        std::string s;
        for (int k = 0; k < f.ntop; ++k) {
            char b[32];
            std::snprintf(b, sizeof b, ":%.4f", ng::mates::exp(f.top_z[k] - f.lse()));
            s += (k ? "|" : "") + pieza_vis(tk, f.top_id[k]) + b;
        }
        return s;
    };
    std::fprintf(ftxt, "informe por token (docs/56): %d tokens, %zu bytes del texto\n%s\n", T + 1, tk.descodificar(ids).size(), res.c_str());
    std::fprintf(ftxt, "por token: posición «contexto» → «real» | log p | mejor (p) | certificado | [capa de decisión] | enrutador: capa más justa (margen 8.º − 9.º) | sorpresa, p-valor, alarma\n"
                       "  con lente: la mejor de la lente cada 4 capas «pieza» rango-del-elegido KL; y los 5 componentes que más mueven el logit del elegido\n\n");
    std::fprintf(ftsv, "pos\tcontexto\treal\tlogp\tmejor\tp_mejor\tentropia\ttop5\tcertificado\tmargen\tcota\tholgura\tcapa_decision\tenr_capa\tenr_margen\tsorpresa\tpvalor\tlog_M\tlog_D\talarma\tatrib_token\tatrib_logit\tatrib_top5\n");
    std::fprintf(flen, "pos\tcapa\tmejor\tp_mejor\trango_elegido\tkl\ttop5\n");
    for (int t = 0; t < T; ++t) {
        const auto& f = F[t];
        const double lse = f.lse(), lp = f.z_obj - lse, pm = ng::mates::exp(f.top_z[0] - lse);
        int ec = -1;
        float em = std::numeric_limits<float>::infinity();
        for (int l = 0; l < L; ++l) {
            const float v = marg[static_cast<size_t>(t) * L + l];
            if (v < em) em = v, ec = l;
        }
        const auto& cr = CR[t];
        const char* cs = cr.estado == 1 ? "firme" : cr.estado == 0 ? "NO firme" : "sin comprobar";
        const bool alarma = t >= ini_alarma && (lM[t] >= umbral_alarma || lD[t] >= umbral_alarma);
        const std::string dec = decide[t] == -2 ? "" : decide[t] == -1 ? " | decide: ninguna capa" : " | decide en la capa " + std::to_string(decide[t]);
        std::fprintf(ftxt, "%5d «%s» → «%s» | log p %.3f | mejor «%s» (p %.3f) | %s, margen %.3g (×%.3g la cota)%s | enrutador: capa %d (%.2g) | sorpresa %.2f",
                     t, pieza_vis(tk, ids[t]).c_str(), pieza_vis(tk, ids[t + 1]).c_str(), lp, pieza_vis(tk, f.arg()).c_str(), pm, cs, cr.margen,
                     cr.cota > 0 ? cr.margen / cr.cota : 0.0, dec.c_str(), ec, em, sorpresa[t]);
        if (t >= ini_alarma) std::fprintf(ftxt, ", p %.3f, alarma %s\n", pval[t], alarma ? "SÍ" : "no");
        else std::fprintf(ftxt, " (calibración)\n");
        std::string at;
        if (emp_tok[t] >= 0) {
            for (size_t k = 0; k < emp[t].size(); ++k) {
                char b[96];
                std::snprintf(b, sizeof b, "%s%s:%+.3f", k ? "|" : "", emp[t][k].nombre.c_str(), emp[t][k].v);
                at += b;
            }
        }
        if (il[t] >= 0) {
            const int i = il[t];
            std::fprintf(ftxt, "      lente:");
            for (int l = 0; l < L; ++l) {
                const auto& fl = FL[static_cast<size_t>(i) * R + 1 + l];
                const double kl = fl.kl(FL[static_cast<size_t>(i) * R]);
                if (l % 4 == 0 || l == L - 1) std::fprintf(ftxt, " %d «%s» %d %.2f%s", l, pieza_vis(tk, fl.arg()).c_str(), fl.rango(), kl, l == L - 1 ? "\n" : " ·");
                std::fprintf(flen, "%d\t%d\t%s\t%.5f\t%d\t%.5f\t%s\n", t, l, pieza_vis(tk, fl.arg()).c_str(), ng::mates::exp(fl.top_z[0] - fl.lse()), fl.rango(), kl, top5(fl).c_str());
            }
        }
        if (emp_tok[t] >= 0) {
            std::fprintf(ftxt, "      empujan el logit de «%s» (%.3f; %s):", pieza_vis(tk, emp_tok[t]).c_str(), emp_logit[t], op.informe_gradiente ? "híbrido" : "directo real");
            for (size_t k = 0; k < emp[t].size(); ++k) std::fprintf(ftxt, "%s %s %+.3f", k ? " ·" : "", emp[t][k].nombre.c_str(), emp[t][k].v);
            std::fprintf(ftxt, "\n");
        }
        std::fprintf(ftsv, "%d\t%s\t%s\t%.6f\t%s\t%.6f\t%.4f\t%s\t%d\t%.6g\t%.6g\t%.6g\t%d\t%d\t%.6f\t%.5f\t%.5f\t%.4f\t%.4f\t%d\t%s\t%.4f\t%s\n", t,
                     pieza_vis(tk, ids[t]).c_str(), pieza_vis(tk, ids[t + 1]).c_str(), lp, pieza_vis(tk, f.arg()).c_str(), pm, f.entropia(), top5(f).c_str(), cr.estado,
                     cr.margen, cr.cota, cr.cota > 0 ? cr.margen / cr.cota : 0.0, decide[t], ec, em, sorpresa[t], pval[t], lM[t], lD[t], t >= ini_alarma ? (alarma ? 1 : 0) : -1,
                     pieza_vis(tk, emp_tok[t]).c_str(), emp_tok[t] >= 0 ? emp_logit[t] : 0.0, at.c_str());
    }
    const bool ok = std::fclose(ftxt) == 0 && std::fclose(ftsv) == 0 && std::fclose(flen) == 0;
    std::printf("informe en %s.txt, %s.tsv y %s_lente.tsv%s\n", op.informe.c_str(), op.informe.c_str(), op.informe.c_str(), ok ? "" : " (FALLO al cerrar)");
    return ok ? 0 : 1;
}

// el argmax de n filas (n × D) por lm_head entero
static bool argmax_filas(qwen4::Modelo& Q, const float* X, int n, std::vector<int>& a) {
    std::vector<lente::Fila> F(n);
    if (!Q.lm_trozos(X, n, 4096, [&](int f0, int m, const float* z, const int8_t*, const float*) {
            qwen4::para(n, [&](int u, int w) { for (int t = u; t < w; ++t) F[t].trozo(f0, m, z + static_cast<size_t>(t) * m, nullptr); });
        }))
        return false;
    a.resize(n);
    for (int t = 0; t < n; ++t) a[t] = F[t].arg();
    return true;
}

// ppl … --lente-entrenar <train.txt> <desde,…> <T> --lente-evaluar <test.txt> <desde,…> <T> <N> [--lente-capas …]
// [--lente-kappa …]: la lente ajustada lineal (nucleo/lente.hpp, Traductor) en las capas dadas. Se ajusta con los
// trozos de train (el último es de validación: elige la cresta κ) y se evalúa en las N últimas posiciones de cada
// pasaje de test: KL(final ‖ lente) simple, sólo sesgo y ajustada, por capa.
static int lente_ajustada(qwen4::Modelo& Q, TokenizadorBPE& tk, const Opciones& op) {
    constexpr int D = qwen4::D, L = qwen4::CAPAS;
    if (op.le_desde_train.size() < 2 || op.le_T_train < 64 || op.le_test.empty() || op.le_desde_test.empty() || op.le_N <= 0 || op.le_N > op.le_T_test) {
        std::printf("--lente-entrenar <train.txt> <desde,… (≥ 2)> <T ≥ 64> --lente-evaluar <test.txt> <desde,…> <T> <N ≤ T>\n");
        return 1;
    }
    const std::vector<int> capas = op.le_capas.empty() ? std::vector<int>{4, 9, 14, 19, 24, 29, 34} : op.le_capas;
    const std::vector<double> kap = op.le_kappa.empty() ? std::vector<double>{0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0} : op.le_kappa;
    const int nc = static_cast<int>(capas.size());
    std::vector<int> ic(L, -1);
    for (int c = 0; c < nc; ++c) {
        if (capas[c] < 0 || capas[c] >= L) { std::printf("capa fuera de rango: %d\n", capas[c]); return 1; }
        ic[capas[c]] = c;
    }
    const int salto = 16;  // las primeras filas de cada trozo (poco contexto) no entran
    std::printf("lente ajustada (docs/56 §4): capas");
    for (int l : capas) std::printf(" %d", l);
    std::printf("; %zu trozos de %d tokens de %s (el último, validación)\n", op.le_desde_train.size(), op.le_T_train, op.le_train.c_str());
    Q.traza = false;
    std::vector<lente::AjusteLineal> AJ(nc);
    for (auto& a : AJ) a.iniciar(D);
    std::vector<std::vector<float>> Xc(nc), Xv(nc), Rv(nc);
    bool fallo_hook = false;
    Q.tras_moe = [&](int l, std::vector<float>& H, int TT) {
        if (ic[l] >= 0 && !Q.mezcla_final(H, TT, Xc[ic[l]])) fallo_hook = true;
    };
    for (size_t k = 0; k < op.le_desde_train.size(); ++k) {
        const bool val = k + 1 == op.le_desde_train.size();
        const double t0 = ahora();
        auto ids = tk.codificar(leer_texto(op.le_train.c_str(), op.le_desde_train[k], static_cast<size_t>(op.le_T_train) * 12));
        if (static_cast<int>(ids.size()) < op.le_T_train) { std::printf("texto corto en %zu\n", op.le_desde_train[k]); return 1; }
        ids.resize(op.le_T_train);
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> xf;
        if (!Q.adelante(E, ids, xf) || fallo_hook) { std::printf("fallo en la pasada\n"); return 1; }
        const int n = op.le_T_train - salto, n8 = (n + 7) / 8 * 8;
        std::vector<float> Xt(static_cast<size_t>(D) * n8, 0.f), Rt(static_cast<size_t>(D) * n8, 0.f), Y;
        for (int c = 0; c < nc; ++c) {
            const float* X = &Xc[c][static_cast<size_t>(salto) * D];
            const float* Fx = &xf[static_cast<size_t>(salto) * D];
            if (val) {
                Xv[c].assign(X, X + static_cast<size_t>(n) * D), Rv[c].resize(static_cast<size_t>(n) * D);
                for (size_t i = 0; i < Rv[c].size(); ++i) Rv[c][i] = Fx[i] - X[i];
                continue;
            }
            auto& A = AJ[c];
            for (int t = 0; t < n; ++t)
                for (int i = 0; i < D; ++i) {
                    const float xv = X[static_cast<size_t>(t) * D + i], rv = Fx[static_cast<size_t>(t) * D + i] - xv;
                    Xt[static_cast<size_t>(i) * n8 + t] = xv, Rt[static_cast<size_t>(i) * n8 + t] = rv;
                    A.sx[i] += xv, A.sr[i] += rv;
                }
            A.n += n;
            Y.resize(static_cast<size_t>(D) * D);
            qwen4::matmul(Xt.data(), D, n8, Xt.data(), D, Y.data());  // XᵀX
            for (size_t i = 0; i < Y.size(); ++i) A.G[i] += Y[i];
            qwen4::matmul(Xt.data(), D, n8, Rt.data(), D, Y.data());  // Y[i][j] = Σ_t x_ti r_tj
            for (size_t i = 0; i < Y.size(); ++i) A.XR[i] += Y[i];
        }
        std::printf("  trozo %zu (byte %zu)%s: %.1f s\n", k, op.le_desde_train[k], val ? " [validación]" : "", ahora() - t0);
        std::fflush(stdout);
    }
    Q.tras_moe = nullptr;
    // ajuste: B = (Xcᵀ Xc + λI)⁻¹ Xcᵀ Rc, λ = κ·tr(XcᵀXc)/D, κ por el error de validación
    auto para_l = [](int n, const std::function<void(int, int)>& f) { qwen4::para(n, f); };
    std::vector<lente::Traductor> TA(nc), TS(nc);
    std::printf("\najuste (error cuadrático de validación del residuo x_final − x, relativo al de la lente simple):\n  capa   sesgo");
    for (double k : kap) std::printf("  κ=%-6g", k);
    std::printf("  elegido\n");
    for (int c = 0; c < nc; ++c) {
        const double t0 = ahora();
        auto& A = AJ[c];
        std::vector<double> mux(D), mur(D);
        for (int i = 0; i < D; ++i) mux[i] = A.sx[i] / A.n, mur[i] = A.sr[i] / A.n;
        double tr = 0;
        for (int i = 0; i < D; ++i) {
            for (int j = 0; j < D; ++j) {
                A.G[static_cast<size_t>(i) * D + j] -= A.n * mux[i] * mux[j];
                A.XR[static_cast<size_t>(i) * D + j] -= A.n * mux[i] * mur[j];
            }
            tr += A.G[static_cast<size_t>(i) * D + i];
        }
        const int nv = static_cast<int>(Xv[c].size() / D);
        std::vector<float> Xvc(Xv[c].size());
        double e_simple = 0, e_sesgo = 0;
        for (int t = 0; t < nv; ++t)
            for (int i = 0; i < D; ++i) {
                const size_t k = static_cast<size_t>(t) * D + i;
                Xvc[k] = static_cast<float>(Xv[c][k] - mux[i]);
                e_simple += static_cast<double>(Rv[c][k]) * Rv[c][k];
                const double d = Rv[c][k] - mur[i];
                e_sesgo += d * d;
            }
        std::printf("  %4d  %6.4f", capas[c], e_sesgo / e_simple);
        double mejor_e = lente::INF;
        std::vector<float> mejor_B;
        double mejor_k = 0;
        std::vector<double> M, Bd;
        std::vector<float> Bt(static_cast<size_t>(D) * D), Yv(static_cast<size_t>(nv) * D);
        for (double k : kap) {
            M = A.G;
            for (int i = 0; i < D; ++i) M[static_cast<size_t>(i) * D + i] += k * tr / D;
            if (!lente::cholesky(M, D, para_l)) { std::printf("  (no def.)"); continue; }
            Bd = A.XR;
            lente::resolver_chol(M, D, Bd, D, para_l);
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j) Bt[static_cast<size_t>(j) * D + i] = static_cast<float>(Bd[static_cast<size_t>(i) * D + j]);
            qwen4::matmul(Xvc.data(), nv, D, Bt.data(), D, Yv.data());  // (x − μ)·B
            double e = 0;
            for (int t = 0; t < nv; ++t)
                for (int j = 0; j < D; ++j) {
                    const size_t q = static_cast<size_t>(t) * D + j;
                    const double d = Rv[c][q] - mur[j] - Yv[q];
                    e += d * d;
                }
            std::printf("  %8.4f", e / e_simple);
            if (e < mejor_e) {
                mejor_e = e, mejor_k = k;
                mejor_B.resize(static_cast<size_t>(D) * D);
                for (size_t q = 0; q < mejor_B.size(); ++q) mejor_B[q] = static_cast<float>(Bd[q]);
            }
        }
        std::printf("  κ = %g (%.1f s)\n", mejor_k, ahora() - t0);
        std::fflush(stdout);
        TA[c].capa = TS[c].capa = capas[c], TA[c].D = TS[c].D = D;
        TA[c].mu.assign(mux.begin(), mux.end()), TA[c].c.assign(mur.begin(), mur.end()), TA[c].B = std::move(mejor_B);
        TS[c].mu = TA[c].mu, TS[c].c = TA[c].c;
        A = lente::AjusteLineal{};  // libera las sumas de esta capa
    }
    // evaluación en test: KL(final ‖ lente) en las N últimas posiciones de cada pasaje
    const int Tt = op.le_T_test, N = op.le_N, R = 1 + L + 2 * nc;
    std::vector<std::vector<double>> kl_s(L), kl_a(nc), kl_b(nc);  // por posición
    std::vector<int> t1_s(L, 0), t1_a(nc, 0), t1_b(nc, 0);
    std::vector<std::vector<double>> por_pasaje;  // media por pasaje: [capa c] simple, sesgo, ajustada
    int Ptot = 0;
    double t_lente = 0;
    for (size_t k = 0; k < op.le_desde_test.size(); ++k) {
        const double t0 = ahora();
        auto ids = tk.codificar(leer_texto(op.le_test.c_str(), op.le_desde_test[k], static_cast<size_t>(Tt) * 12));
        if (static_cast<int>(ids.size()) < Tt) { std::printf("texto corto en %zu\n", op.le_desde_test[k]); return 1; }
        ids.resize(Tt);
        std::vector<float> XL(static_cast<size_t>(N) * L * D);
        Q.tras_moe = [&](int l, std::vector<float>& H, int TT) {
            std::vector<float> Hs(H.begin() + static_cast<size_t>(TT - N) * qwen4::DH, H.end()), xm;
            if (!Q.mezcla_final(Hs, N, xm)) { fallo_hook = true; return; }
            for (int i = 0; i < N; ++i) std::copy_n(&xm[static_cast<size_t>(i) * D], D, &XL[(static_cast<size_t>(i) * L + l) * D]);
        };
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> xf;
        if (!Q.adelante(E, ids, xf) || fallo_hook) { std::printf("fallo en la pasada\n"); return 1; }
        Q.tras_moe = nullptr;
        const double t1 = ahora();
        std::vector<float> Xn(xf.end() - static_cast<long>(N) * D, xf.end()), Xa(static_cast<size_t>(N) * 2 * nc * D);
        for (int i = 0; i < N; ++i)
            for (int c = 0; c < nc; ++c) {
                const float* xl = &XL[(static_cast<size_t>(i) * L + capas[c]) * D];
                TA[c].aplicar(xl, &Xa[(static_cast<size_t>(i) * 2 * nc + c) * D]);
                TS[c].aplicar(xl, &Xa[(static_cast<size_t>(i) * 2 * nc + nc + c) * D]);
            }
        std::vector<int> obj;
        if (!argmax_filas(Q, Xn.data(), N, obj)) { std::printf("fallo en lm_head\n"); return 1; }
        std::vector<lente::Fila> FL;
        if (!pasar_lente(Q, N, R, [&](int i, int r) {
                return r == 0 ? &Xn[static_cast<size_t>(i) * D] : r <= L ? &XL[(static_cast<size_t>(i) * L + r - 1) * D] : &Xa[(static_cast<size_t>(i) * 2 * nc + (r - 1 - L)) * D];
            }, obj, FL)) { std::printf("fallo en la lente\n"); return 1; }
        t_lente += ahora() - t1;
        std::vector<double> pp(3 * nc, 0.0);
        for (int i = 0; i < N; ++i) {
            const auto& f0 = FL[static_cast<size_t>(i) * R];
            for (int l = 0; l < L; ++l) {
                const auto& f = FL[static_cast<size_t>(i) * R + 1 + l];
                kl_s[l].push_back(f.kl(f0)), t1_s[l] += f.arg() == obj[i];
            }
            for (int c = 0; c < nc; ++c) {
                const auto& fa = FL[static_cast<size_t>(i) * R + 1 + L + c];
                const auto& fb = FL[static_cast<size_t>(i) * R + 1 + L + nc + c];
                kl_a[c].push_back(fa.kl(f0)), kl_b[c].push_back(fb.kl(f0));
                t1_a[c] += fa.arg() == obj[i], t1_b[c] += fb.arg() == obj[i];
                pp[3 * c] += kl_s[capas[c]].back() / N, pp[3 * c + 1] += kl_b[c].back() / N, pp[3 * c + 2] += kl_a[c].back() / N;
            }
        }
        por_pasaje.push_back(pp);
        Ptot += N;
        std::printf("  pasaje de test %zu (byte %zu): pasada %.1f s, lente %.1f s\n", k, op.le_desde_test[k], t1 - t0, ahora() - t1);
        std::fflush(stdout);
    }
    auto media = [](const std::vector<double>& v) { double s = 0; for (double x : v) s += x; return v.empty() ? 0.0 : s / v.size(); };
    auto mediana = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
    std::printf("\nevaluación en %d posiciones (%zu pasajes × %d): KL(final ‖ lente) en nats, media / mediana, y top-1 = final\n", Ptot, op.le_desde_test.size(), N);
    std::printf("  capa   simple             sólo sesgo         ajustada           ajustada < simple   top-1 simple / sesgo / ajustada   por pasaje (simple → ajustada)\n");
    for (int c = 0; c < nc; ++c) {
        const int l = capas[c];
        int gana = 0;
        for (int i = 0; i < Ptot; ++i) gana += kl_a[c][i] < kl_s[l][i];
        std::printf("  %4d  %7.3f / %7.3f  %7.3f / %7.3f  %7.3f / %7.3f   %3d de %3d          %5.1f / %5.1f / %5.1f %%   ", l, media(kl_s[l]), mediana(kl_s[l]), media(kl_b[c]),
                    mediana(kl_b[c]), media(kl_a[c]), mediana(kl_a[c]), gana, Ptot, 100.0 * t1_s[l] / Ptot, 100.0 * t1_b[c] / Ptot, 100.0 * t1_a[c] / Ptot);
        for (const auto& pp : por_pasaje) std::printf(" %.2f→%.2f", pp[3 * c], pp[3 * c + 2]);
        std::printf("\n");
    }
    std::printf("lente simple, todas las capas (KL media): ");
    for (int l = 0; l < L; ++l) std::printf("%d:%.2f ", l, media(kl_s[l]));
    std::printf("\nlm_head de la lente: %.1f s para %d posiciones × %d filas (%.2f s por posición)\n", t_lente, Ptot, R, t_lente / std::max(1, Ptot));
    return 0;
}

static int escribir_topk(qwen4::Modelo& Q, const std::vector<float>& x, int T, int topk_k, const std::string& ruta);

static int ppl(const char* ruta, const char* rtok, const char* rtexto, int T, size_t desde, const Opciones& op = {}) {
    TokenizadorBPE tk;
    if (tokenizador(tk, rtok)) return 1;
    std::vector<int> ids;
    if (!op.ids_archivo.empty() || op.literal) {  // docs/47
        std::ifstream f(op.ids_archivo.empty() ? rtexto : op.ids_archivo.c_str(), std::ios::binary);
        if (!f) { std::printf("no se pudo abrir %s\n", op.ids_archivo.empty() ? rtexto : op.ids_archivo.c_str()); return 1; }
        if (!op.ids_archivo.empty()) {
            for (long v; f >> v;) ids.push_back(static_cast<int>(v));
        } else {
            std::stringstream ss;
            ss << f.rdbuf();
            ids = tk.codificar(ss.str());
        }
        if (ids.size() < 2) { std::printf("cadena corta: %zu tokens\n", ids.size()); return 1; }
        for (int v : ids)
            if (v < 0 || v >= qwen4::VOCAB) { std::printf("id fuera del vocabulario: %d\n", v); return 1; }
        T = static_cast<int>(ids.size()) - 1;
    } else {
        ids = tk.codificar(leer_texto(rtexto, desde, static_cast<size_t>(T) * 12));
        if (static_cast<int>(ids.size()) < T + 1) { std::printf("texto corto: %zu tokens\n", ids.size()); return 1; }
        ids.resize(T + 1);
    }
    if (op.barajar_w > 1) {  // docs/34 §4: un cambio de distribución hecho a propósito, con semilla fija
        std::mt19937_64 g(0xBA4A7A4ull);
        for (int a = std::max(0, op.barajar_desde); a < T + 1; a += op.barajar_w) {
            const int b = std::min(T + 1, a + op.barajar_w);
            std::shuffle(ids.begin() + a, ids.begin() + b, g);
        }
        std::printf("tokens barajados en ventanas de %d desde la posición %d\n", op.barajar_w, op.barajar_desde);
    }
    const std::string txt = tk.descodificar(std::vector<int>(ids.begin(), ids.end()));
    std::printf("texto (%d tokens, %zu bytes, desde el byte %zu de %s):\n---\n%s\n---\n", T + 1, txt.size(), desde, rtexto, txt.c_str());
    nxlm2::Modelo M;
    if (abrir(M, ruta)) return 1;
    qwen4::Modelo Q(M);
    nxlm2::Modelo Dn;
    if (!op.denso.empty()) {
        if (abrir(Dn, op.denso.c_str())) return 1;
        Q.denso = &Dn;
        std::printf("parte densa: %s\n", op.denso.c_str());
    }
    Q.enrutador_original = op.enrutador_original;
    if (op.enrutador_original) std::printf("enrutador: el bf16 del .nexllm original\n");
    Q.expertos_i16 = op.expertos_i16;
    Q.denso_i16 = op.denso_i16;
    if (op.denso_i16) std::printf("lo denso int8 de las capas con activaciones int16 por bloques de 64 (docs/52)\n");
    if (op.expertos_i16) std::printf("expertos de 9 niveles con activaciones int16%s (docs/46)\n", op.expertos_i16 == 2 ? ", alto + bajo" : "");
    if (!cargar_lineal4(op.lineal4, Q)) return 1;
    Q.aj_beta = op.aj_beta, Q.aj_alfa = op.aj_alfa;
    if (op.aj_beta != 1.f || op.aj_alfa != 1.f) std::printf("ajuste de la memoria: β·%g, α^%g\n", op.aj_beta, op.aj_alfa);
    Q.simular9 = op.simular9 > 0, Q.simular9_lmhead = op.simular9 > 1, Q.simular9_solo = op.simular9_solo;
    if (!op.simular9_solo.empty()) std::printf("9 niveles sólo en los tensores con «%s»\n", op.simular9_solo.c_str());
    if (!op.simular4.empty()) {
        std::stringstream ss(op.simular4);
        for (std::string s; std::getline(ss, s, ',');) Q.simular4.push_back(s);
        Q.simular4_grupo = op.simular4_grupo;
        Q.simular4_dir = op.simular4_gptq;
        std::printf("4 bits simulados (docs/55) en los tensores con «%s», grupos de %d columnas%s%s\n", op.simular4.c_str(), op.simular4_grupo,
                    op.simular4_gptq.empty() ? "" : ", GPTQ de ", op.simular4_gptq.c_str());
    }
    if (!op.hess.empty()) {  // docs/55 §3: <dir>/H_<capa>_<cual>.bin = K (uint32), 0 (uint32), tokens (uint64), K·K float
        std::printf("acumulando H = XᵀX de la atención lineal en %s\n", op.hess.c_str());
        Q.al_lineal = [&](int l, int cual, const std::vector<float>& X, int TT, int K) {
            // docs/111 §5: --hess-salida a,b,c: sólo la entrada de out_proj (cual 1) de esas capas (entera ocupa 2,4 GB)
            if (!op.hess_salida.empty() && (cual != 1 || std::find(op.hess_salida.begin(), op.hess_salida.end(), l) == op.hess_salida.end())) return;
            if (op.hess_cual >= 0 && cual != op.hess_cual) return;  // docs/110 §17
            char n[32];
            std::snprintf(n, sizeof(n), "/H_%02d_%d.bin", l, cual);
            const std::string ruta = op.hess + n;
            std::vector<float> H(static_cast<size_t>(K) * K, 0.f);
            uint32_t k2[2] = {0, 0};
            uint64_t nt = 0;
            if (std::FILE* f = std::fopen(ruta.c_str(), "rb")) {
                const bool ok = std::fread(k2, 4, 2, f) == 2 && std::fread(&nt, 8, 1, f) == 1 && k2[0] == static_cast<uint32_t>(K) &&
                                std::fread(H.data(), 4, H.size(), f) == H.size();
                std::fclose(f);
                if (!ok) { std::printf("H mal formado: %s\n", ruta.c_str()); std::exit(1); }
            }
            constexpr int IB = 8;  // 8 filas de H a la vez: X se recorre K/8 veces y no K
            q9::para(K / IB, 4, [&](int a, int b) {
                std::vector<float> fila(static_cast<size_t>(IB) * K);
                for (int i0 = a * IB; i0 < b * IB; i0 += IB) {
                    std::fill(fila.begin(), fila.end(), 0.f);
                    for (int t = 0; t < TT; ++t) {
                        const float* x = &X[static_cast<size_t>(t) * K];
                        for (int r = 0; r < IB; ++r) {
                            const float xi = x[i0 + r];
                            float* fr = &fila[static_cast<size_t>(r) * K];
                            if (xi != 0)
                                for (int j = 0; j < K; ++j) fr[j] += xi * x[j];
                        }
                    }
                    for (int r = 0; r < IB; ++r) {
                        float* h = &H[static_cast<size_t>(i0 + r) * K];
                        const float* fr = &fila[static_cast<size_t>(r) * K];
                        for (int j = 0; j < K; ++j) h[j] += fr[j];
                    }
                }
            });
            k2[0] = static_cast<uint32_t>(K), nt += static_cast<uint64_t>(TT);
            std::FILE* f = std::fopen(ruta.c_str(), "wb");
            const bool ok = f && std::fwrite(k2, 4, 2, f) == 2 && std::fwrite(&nt, 8, 1, f) == 1 && std::fwrite(H.data(), 4, H.size(), f) == H.size();
            if (!f || std::fclose(f) != 0 || !ok) { std::printf("no se pudo escribir %s\n", ruta.c_str()); std::exit(1); }
        };
    }
    if (op.simular9) std::printf("lo denso simulado a 9 niveles (giro + paso de mínimo error + RTN)%s\n", op.simular9 > 1 ? ", lm_head incluido" : "");
    Q.traza = true;
    Q.sombra = op.sombra;
    for (int l : op.capas_memoria)
        if (l >= 0 && l < qwen4::CAPAS && l % 4 != 3) Q.memoria[l] = op.memoria;
    if (op.memoria) {
        std::printf("memoria %s en las capas:", op.memoria == 1 ? "Kalman diagonal" : op.memoria == 2 ? "Kalman diagonal (sólo dirección)"
                                                 : op.memoria == 4 ? "Kalman diagonal consistente (κ por cabeza, docs/44)"
                                                 : op.memoria == 5 ? "Kalman diagonal con κ estimado sin usarlo (docs/44)"
                                                 : op.memoria == 6 ? "Kalman diagonal con α y κ consistentes (η y κ por cabeza, docs/44 §6)"
                                                 : op.memoria == 7 ? "banco η ∈ {½, 1, 2} con κ consistente, se lee el que mejor predice (docs/44 §6.3)"
                                                                   : "delta con β·c (control)");
        if (op.memoria == 3) std::printf(" [c = %g]", qwen4::escala_beta());
        for (int l = 0; l < qwen4::CAPAS; ++l)
            if (Q.memoria[l]) std::printf(" %d", l);
        std::printf("\n");
    }
    if (!op.volcar.empty())
        Q.al_moe = [&](int l, const std::vector<float>& xm, int TT) {
            char n[32];
            std::snprintf(n, sizeof(n), "/x_%02d.bin", l);
            if (!escribir(op.volcar + n, xm.data(), static_cast<size_t>(TT) * qwen4::D * 4)) std::printf("no se pudo escribir %s%s\n", op.volcar.c_str(), n);
        };
    // docs/36 §1: volcado del enrutador
    std::vector<uint8_t> enr(op.volcar_enrutador.empty() ? 0 : static_cast<size_t>(qwen4::CAPAS) * T * ENR_REG);
    std::vector<float> enr_cociente(qwen4::CAPAS, -1.f);  // máx |w − q·esc| / (esc/2): ≤ 1 si el int8 es redondeo al más cercano
    std::vector<int32_t> enr_formato(qwen4::CAPAS, -1);   // del enrutador original: 0 bf16, 1 int8g64, otro
    int enr_d = 0;
    if (!op.volcar_enrutador.empty()) {
        if (std::FILE* e = std::fopen(op.volcar_enrutador.c_str(), "rb")) {
            std::fclose(e);
            std::printf("%s ya existe: no se sobrescribe\n", op.volcar_enrutador.c_str());
            return 1;
        }
        Q.al_enrutador = [&](int l, const std::vector<float>& xm, int TT, const std::vector<float>& lg, const int8_t* q, const float* esc) {
            constexpr int E = qwen4::EXPERTOS, K = qwen4::D, B = K / 64;
            const double t0 = ahora();
            const auto* t = M.buscar("model.language_model.layers." + std::to_string(l) + ".mlp.gate.weight");
            std::vector<float> w(static_cast<size_t>(E) * K);
            const bool hay_w = t && M.filas(*t, 0, E, w.data());
            if (t) enr_formato[l] = t->formato == nxlm2::Formato::bf16 ? 0 : t->formato == nxlm2::Formato::int8g64 ? 1 : 2;
            // normas de las filas que usó el núcleo (int8·escala en double: exacto) y cociente de la cuantización
            std::vector<double> n1(E, 0), n2(E, 0);
            double coc = -1;
            for (int e = 0; e < E; ++e)
                for (int j = 0; j < K; ++j) {
                    const size_t i = static_cast<size_t>(e) * K + j;
                    const double s = q ? std::fabs(static_cast<double>(esc[static_cast<size_t>(e) * B + j / 64])) : 0;
                    const double wh = q ? static_cast<double>(q[i]) * esc[static_cast<size_t>(e) * B + j / 64] : static_cast<double>(w[i]);
                    n1[e] += std::fabs(wh), n2[e] += wh * wh;
                    if (q && hay_w && s > 0) coc = std::max(coc, std::fabs(static_cast<double>(w[i]) - wh) / (s / 2));
                }
            for (int e = 0; e < E; ++e) n1[e] *= 1 + 1e-6, n2[e] = std::sqrt(n2[e]) * (1 + 1e-6);
            enr_cociente[l] = static_cast<float>(coc);
            const int d = TT <= 4 ? K / 64 + 8 : K / 8 + 4;
            enr_d = d;
            const double g = Certificado::gamma(d) * (1 + 1e-6);
            q9::para(TT, 4, [&](int a, int b) {
                std::vector<double> z(E), Xb(B);
                std::vector<int> o(E);
                for (int tt = a; tt < b; ++tt) {
                    const float* x = &xm[static_cast<size_t>(tt) * K];
                    const float* zh = &lg[static_cast<size_t>(tt) * E];
                    double xi = 0, x2 = 0;
                    std::fill(Xb.begin(), Xb.end(), 0.0);
                    for (int j = 0; j < K; ++j) {
                        const double v = std::fabs(static_cast<double>(x[j]));
                        xi = std::max(xi, v), x2 += v * v, Xb[j / 64] += v;
                    }
                    x2 = std::sqrt(x2) * (1 + 1e-12);
                    for (int e = 0; e < E; ++e) {
                        double s = 0;
                        if (hay_w) {
                            const float* we = &w[static_cast<size_t>(e) * K];
                            for (int j = 0; j < K; ++j) s += static_cast<double>(we[j]) * x[j];
                        }
                        z[e] = s;
                    }
                    uint8_t* r = &enr[(static_cast<size_t>(l) * TT + tt) * ENR_REG];
                    for (int e = 0; e < E; ++e) o[e] = e;
                    std::partial_sort(o.begin(), o.begin() + ENR_P, o.end(), [&](int u, int v) { return zh[u] > zh[v] || (zh[u] == zh[v] && u < v); });
                    for (int k = 0; k < ENR_P; ++k) {
                        const int e = o[k];
                        double bq = 0;
                        if (q)
                            for (int c = 0; c < B; ++c) bq += std::fabs(static_cast<double>(esc[static_cast<size_t>(e) * B + c])) / 2 * Xb[c];
                        // la cota de la cuantización con el cociente medido en la capa (1,000004 con el Qwen4: la
                        // escala guardada en float no es exactamente la del redondeo)
                        const float v[4] = {zh[e], static_cast<float>(z[e]), static_cast<float>(g * std::min(n1[e] * xi, n2[e] * x2)),
                                            static_cast<float>(bq * std::max(1.0, coc) * (1 + 1e-6))};
                        r[k * 17] = static_cast<uint8_t>(e);
                        std::memcpy(r + k * 17 + 1, v, 16);
                    }
                    uint8_t* r9 = r + ENR_P * 17;
                    for (int e = 0; e < E; ++e) o[e] = e;
                    std::partial_sort(o.begin(), o.begin() + ENR_9, o.end(), [&](int u, int v) { return z[u] > z[v] || (z[u] == z[v] && u < v); });
                    for (int k = 0; k < ENR_9; ++k) {
                        const float v = static_cast<float>(z[o[k]]);
                        r9[k * 5] = static_cast<uint8_t>(o[k]);
                        std::memcpy(r9 + k * 5 + 1, &v, 4);
                    }
                }
            });
            std::printf("enrutador capa %2d: %s, cociente de cuantización %.4f, %.1f s\n", l, enr_formato[l] == 0 ? "bf16" : enr_formato[l] == 1 ? "int8g64" : "?", coc, ahora() - t0);
            std::fflush(stdout);
        };
    }
    if (!op.sesgo_logits.empty()) {  // docs/38
        std::ifstream f(op.sesgo_logits, std::ios::binary);
        std::vector<float> b(static_cast<size_t>(qwen4::CAPAS) * qwen4::EXPERTOS);
        if (!f || !f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size() * 4))) { std::printf("no se pudo leer %s\n", op.sesgo_logits.c_str()); return 1; }
        Q.sesgo_logits.assign(qwen4::CAPAS, {});
        double n2 = 0;
        for (int l = 0; l < qwen4::CAPAS; ++l) Q.sesgo_logits[l].assign(b.begin() + static_cast<long>(l) * qwen4::EXPERTOS, b.begin() + static_cast<long>(l + 1) * qwen4::EXPERTOS);
        for (float v : b) n2 += static_cast<double>(v) * v;
        std::printf("sesgo de los logits del enrutador: %s (‖b‖ = %.4f)\n", op.sesgo_logits.c_str(), std::sqrt(n2));
    }
    // docs/36 §2: caché simulada y sesgo hacia ella
    std::vector<CacheExpertos> sc;
    long sc_pedidos = 0, sc_fallos = 0;
    auto sc_pasar = [&](int l, int t) {  // la ruta del token t por la caché de la capa l
        std::vector<int> S(Q.rutas[l].begin() + static_cast<long>(t) * qwen4::ACTIVOS, Q.rutas[l].begin() + static_cast<long>(t + 1) * qwen4::ACTIVOS);
        std::sort(S.begin(), S.end());
        sc[l].anunciar(S);
        sc[l].llamar(S[0]);
        for (int e : S) {
            const bool hit = sc[l].buscar(e) >= 0;
            if (!hit) sc[l].meter(e);
            if (t >= 64) ++sc_pedidos, sc_fallos += !hit;  // las 64 primeras calientan
        }
    };
    if (op.sesgo_h >= 0 && op.sesgo_C > 0) {
        sc.resize(qwen4::CAPAS);
        for (auto& c : sc) c.iniciar(op.sesgo_C, qwen4::EXPERTOS, CacheExpertos::Politica::lfu);
        std::printf("caché simulada de %d huecos por capa (h = %g) y sesgo +%g hacia ella\n", op.sesgo_C, CacheExpertos::h_por_defecto(op.sesgo_C), op.sesgo_h);
    }
    // docs/36 §3: poda simulada
    std::vector<std::vector<char>> poda;
    if (!op.podar.empty()) {
        std::ifstream f(op.podar);
        if (!f) { std::printf("no se pudo abrir %s\n", op.podar.c_str()); return 1; }
        poda.assign(qwen4::CAPAS, std::vector<char>(qwen4::EXPERTOS, 0));
        int l, e, n = 0;
        while (f >> l >> e)
            if (l >= 0 && l < qwen4::CAPAS && e >= 0 && e < qwen4::EXPERTOS) n += !poda[l][e], poda[l][e] = 1;
        std::printf("poda simulada: %d expertos (%.1f por capa) de %s\n", n, n / 40.0, op.podar.c_str());
    }
    if (!sc.empty() || !poda.empty())
        Q.sesgo_ruta = [&](int l, int t, float* b) {
            if (!sc.empty() && t > 0) sc_pasar(l, t - 1);
            for (int e = 0; e < qwen4::EXPERTOS; ++e) {
                b[e] = !sc.empty() && sc[l].donde[e] >= 0 ? op.sesgo_h : 0.f;
                if (!poda.empty() && poda[l][e]) b[e] = -std::numeric_limits<float>::infinity();
            }
            return true;
        };
    // docs/36 §4: β por token según la sorpresa
    if (!op.beta_sorpresa.empty()) {
        std::ifstream f(op.beta_sorpresa, std::ios::binary);
        std::vector<double> lpb(static_cast<size_t>(T));
        if (!f || !f.read(reinterpret_cast<char*>(lpb.data()), static_cast<std::streamsize>(lpb.size() * sizeof(double)))) {
            std::printf("no se pudieron leer %d log p de %s\n", T, op.beta_sorpresa.c_str());
            return 1;
        }
        // lpb[i] = log p(ids[i+1] | ids[≤i]): la sorpresa del token de la posición t ≥ 1 es −lpb[t−1]
        double sm = 0;
        for (int i = 0; i + 1 < T; ++i) sm += -lpb[i];
        sm /= std::max(1, T - 1);
        std::vector<float> fct(static_cast<size_t>(T), 1.f);
        double m = 0;
        for (int t = 1; t < T; ++t) fct[t] = static_cast<float>(std::pow((std::max(0.0, -lpb[t - 1]) + 0.5) / (sm + 0.5), op.beta_gamma)), m += fct[t];
        m /= std::max(1, T - 1);
        double mn = 1e9, mxf = 0;
        for (int t = 1; t < T; ++t) fct[t] = static_cast<float>(fct[t] / m), mn = std::min(mn, static_cast<double>(fct[t])), mxf = std::max(mxf, static_cast<double>(fct[t]));
        Q.aj_beta_token = fct, Q.aj_beta_base = 0;
        std::printf("β por token: γ = %g, sorpresa media %.3f nats, factor de %.3f a %.3f (media 1)\n", op.beta_gamma, sm, mn, mxf);
    }
    // fuentes de expertos de 9 niveles o de 4 bits (docs/61)
    FILE* fq = nullptr;
    std::vector<uint8_t> buf;
    if (!op.expertos.empty()) {
        const int bx = formato_expertos(op.expertos);  // docs/61
        fq = bx ? std::fopen(op.expertos.c_str(), "rb") : nullptr;
        q9::Cabecera c{};
        if (!fq || std::fread(&c, sizeof(c), 1, fq) != 1) {
            std::printf("archivo de expertos no válido: %s\n", op.expertos.c_str());
            return 1;
        }
        std::setvbuf(fq, nullptr, _IONBF, 0);
        std::printf("expertos de %s: %s (%.*s)\n", bx == 4 ? "4 bits (docs/61)" : "9 niveles", op.expertos.c_str(), static_cast<int>(sizeof c.metodo), c.metodo);
        Q.girados = true;
        Q.bits_expertos = bx;
        const size_t Rx = registro_expertos(bx);
        Q.fuente_expertos = [&, bx, Rx](int l, int e0, int n, float* gu, float* dn) {
            buf.resize(static_cast<size_t>(n) * Rx);
            if (_fseeki64(fq, static_cast<long long>(4096 + (static_cast<uint64_t>(l) * qwen4::EXPERTOS + e0) * Rx), SEEK_SET) != 0) return false;
            if (std::fread(buf.data(), 1, buf.size(), fq) != buf.size()) return false;
            for (int k = 0; k < n; ++k)
                desempaquetar_experto(bx, buf.data() + static_cast<size_t>(k) * Rx, gu + static_cast<size_t>(k) * 2 * qwen4::INTER * qwen4::D,
                                      dn + static_cast<size_t>(k) * qwen4::D * qwen4::INTER);
            return true;
        };
    } else if (op.rtn9) {
        std::printf("expertos redondeados a 9 niveles al leerlos (giro de Hadamard + paso de mínimo error)\n");
        Q.girados = true;
        Q.fuente_expertos = [&](int l, int e0, int n, float* gu, float* dn) {
            const std::string pre = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
            const auto *tgu = M.buscar(pre + "gate_up_proj"), *tdn = M.buscar(pre + "down_proj");
            if (!tgu || !tdn) return false;
            if (!M.filas(*tgu, static_cast<uint64_t>(e0) * 2 * qwen4::INTER, static_cast<uint64_t>(n) * 2 * qwen4::INTER, gu)) return false;
            if (!M.filas(*tdn, static_cast<uint64_t>(e0) * qwen4::D, static_cast<uint64_t>(n) * qwen4::D, dn)) return false;
            const auto Dg = q9::signos(q9::semilla(l, 0), qwen4::D), Dd = q9::signos(q9::semilla(l, 1), qwen4::INTER);
            const int fg = n * 2 * qwen4::INTER, fd = n * qwen4::D;
            q9::para(fg, 4, [&](int a, int b) { for (int r = a; r < b; ++r) q9::girar(gu + static_cast<size_t>(r) * qwen4::D, qwen4::D, Dg.data()); });
            q9::para(fd, 4, [&](int a, int b) { for (int r = a; r < b; ++r) q9::girar(dn + static_cast<size_t>(r) * qwen4::INTER, qwen4::INTER, Dd.data()); });
            std::vector<int8_t> niv(static_cast<size_t>(fg) * qwen4::D);
            std::vector<float> paso(std::max(fg, fd));
            q9::cuantizar(gu, fg, qwen4::D, {}, niv.data(), paso.data(), 4);
            q9::cuantizar(dn, fd, qwen4::INTER, {}, niv.data(), paso.data(), 4);
            return true;
        };
    }
    if (!op.le_train.empty() || !op.informe.empty() || op.lente_ultimos > 0 || !op.lente_pos.empty()) {  // docs/56
        const int r = !op.le_train.empty() ? lente_ajustada(Q, tk, op) : informe_ppl(Q, tk, ids, T, op);
        if (fq) std::fclose(fq);
        return r;
    }
    qwen4::Estado E;
    E.iniciar();
    if (op.atras_filas >= 2) Q.cinta = true, Q.cinta_filas = op.atras_filas, Q.cinta_nueve = false;
    const double t0 = ahora();
    std::vector<float> x;
    if (!Q.adelante(E, std::vector<int>(ids.begin(), ids.begin() + T), x)) { std::printf("fallo en la pasada\n"); return 1; }
    if (op.atras_filas >= 2 && comprobar_atras_filas(Q, E, ids, T, op.atras_filas)) return 1;
    if (fq) std::fclose(fq);
    if (!sc.empty()) {
        for (int l = 0; l < qwen4::CAPAS; ++l) sc_pasar(l, T - 1);
        const double pt = static_cast<double>(T - 64);
        std::printf("caché simulada: aciertos %.2f%%, %.3f fallos por token (40 capas), %.1f MB por token a leer\n", 100.0 * (sc_pedidos - sc_fallos) / sc_pedidos,
                    sc_fallos / pt, sc_fallos / pt * 1273856.0 / 1e6);
        std::printf("sesgo: %ld de %ld rutas (capa, token) cambian (%.2f%%), %ld expertos cambiados\n", Q.sesgo_cambios, Q.sesgo_rutas,
                    100.0 * Q.sesgo_cambios / std::max(1L, Q.sesgo_rutas), Q.sesgo_expertos);
    }
    if (!op.volcar_enrutador.empty()) {
        // cabecera: magia 'NGEN', versión 1, T, capas, P = 16, d, desde, ENR_REG; ids (T+1); formato y cociente por
        // capa; registros [capa][token]; la ruta del núcleo [capa][token][8] en u8
        std::vector<uint8_t> b;
        auto poner = [&](const void* p, size_t n) { const uint8_t* s = static_cast<const uint8_t*>(p); b.insert(b.end(), s, s + n); };
        const int32_t cab[8] = {0x4E45474E, 1, T, qwen4::CAPAS, ENR_P, enr_d, static_cast<int32_t>(desde), static_cast<int32_t>(ENR_REG)};
        poner(cab, sizeof cab);
        std::vector<int32_t> i32(ids.begin(), ids.end());
        poner(i32.data(), i32.size() * 4);
        poner(enr_formato.data(), enr_formato.size() * 4);
        poner(enr_cociente.data(), enr_cociente.size() * 4);
        poner(enr.data(), enr.size());
        for (int l = 0; l < qwen4::CAPAS; ++l)
            for (size_t i = 0; i < Q.rutas[l].size(); ++i) {
                const uint8_t e = static_cast<uint8_t>(Q.rutas[l][i]);
                poner(&e, 1);
            }
        if (!escribir(op.volcar_enrutador, b.data(), b.size())) std::printf("no se pudo escribir %s\n", op.volcar_enrutador.c_str());
        else std::printf("enrutador volcado en %s (%zu bytes)\n", op.volcar_enrutador.c_str(), b.size());
    }
    if (!op.volcar.empty()) {
        std::vector<int32_t> r = {T, qwen4::CAPAS, qwen4::ACTIVOS};
        for (int l = 0; l < qwen4::CAPAS; ++l) r.insert(r.end(), Q.rutas[l].begin(), Q.rutas[l].end());
        std::vector<uint8_t> todo(r.size() * 4);
        std::memcpy(todo.data(), r.data(), todo.size());
        for (int l = 0; l < qwen4::CAPAS; ++l) {
            const size_t a = todo.size();
            todo.resize(a + Q.pesos_ruta[l].size() * 4);
            std::memcpy(todo.data() + a, Q.pesos_ruta[l].data(), Q.pesos_ruta[l].size() * 4);
        }
        std::vector<int32_t> tk32(ids.begin(), ids.end());
        if (!escribir(op.volcar + "/rutas.bin", todo.data(), todo.size()) || !escribir(op.volcar + "/tokens.bin", tk32.data(), tk32.size() * 4))
            std::printf("no se pudieron escribir las rutas\n");
        else std::printf("volcado en %s: x_00..x_39.bin, rutas.bin, tokens.bin\n", op.volcar.c_str());
    }
    if (op.sombra || op.memoria) {
        std::printf("\nmemoria de cada capa lineal: error de predicción de v antes de escribir, ‖v − αSk‖²/‖v‖²%s\n",
                    op.sombra ? "; y diferencia de la salida normalizada frente a la delta, ‖ô − ô_delta‖²/‖ô‖²" : "");
        std::printf("  capa   delta    K-diag   K-dir  %s\n", op.sombra ? "   dif K-diag  dif K-dir" : "");
        double se[3] = {0, 0, 0}, sv = 0;
        for (int l = 0; l < qwen4::CAPAS; ++l) {
            if (qwen4::capa_completa(l)) continue;
            const auto& s = Q.sombras[l];
            if (s.v2 <= 0) continue;
            std::printf("  %4d  ", l);
            for (int m = 0; m < 3; ++m) {
                if (s.e[m] > 0) std::printf(" %7.4f ", s.e[m] / s.v2); else std::printf("    —    ");
                se[m] += s.e[m];
            }
            sv += s.v2;
            if (op.sombra && s.o2 > 0) std::printf("   %9.4f  %9.4f", s.dif[0] / s.o2, s.dif[1] / s.o2);
            std::printf("\n");
        }
        std::printf("  todas ");
        for (int m = 0; m < 3; ++m) if (se[m] > 0) std::printf(" %7.4f ", se[m] / sv); else std::printf("    —    ");
        std::printf("\n");
    }
    if (!Q.kc_cabezas.empty()) {  // docs/44: κ que pide la consistencia, por capa, y su relación con β y con la escala de tiempo
        std::printf("\nKalman consistente (docs/44): κ = ruido que piden las innovaciones / ruido que dice el modelo\n");
        std::printf("  capa  κ medio en el tiempo   κ final: mín / mediana / máx (32 cabezas)\n");
        std::vector<double> lk, lb, lt, kf;
        for (int l = 0; l < qwen4::CAPAS; ++l) {
            if (qwen4::capa_completa(l)) continue;
            const auto& s = Q.sombras[l];
            std::vector<double> f;
            for (int h = 0; h < qwen4::LV; ++h) {
                const auto& c = Q.kc_cabezas[static_cast<size_t>(l) * qwen4::LV + h];
                if (c[2] <= 0) continue;
                f.push_back(c[3]);
                const double b = c[0] / c[2], la = c[1] / c[2];  // β medio y log α medio
                lk.push_back(ng::mates::log(c[3])), lb.push_back(ng::mates::log(b / (1 - b))), lt.push_back(ng::mates::log(std::max(1e-12, -la)));
            }
            if (f.empty()) continue;
            kf.insert(kf.end(), f.begin(), f.end());
            std::sort(f.begin(), f.end());
            std::printf("  %4d  %8.3f              %7.3f / %7.3f / %7.3f\n", l, s.nk > 0 ? s.kap / s.nk : 0.0, f.front(), f[f.size() / 2], f.back());
        }
        auto corr = [](const std::vector<double>& a, const std::vector<double>& b) {
            const double n = static_cast<double>(a.size());
            double ma = 0, mb = 0;
            for (size_t i = 0; i < a.size(); ++i) ma += a[i] / n, mb += b[i] / n;
            double sab = 0, saa = 0, sbb = 0;
            for (size_t i = 0; i < a.size(); ++i) sab += (a[i] - ma) * (b[i] - mb), saa += (a[i] - ma) * (a[i] - ma), sbb += (b[i] - mb) * (b[i] - mb);
            return saa > 0 && sbb > 0 ? sab / std::sqrt(saa * sbb) : 0.0;
        };
        std::sort(kf.begin(), kf.end());
        double gm = 0;
        for (double v : lk) gm += v / static_cast<double>(lk.size());
        std::printf("  todas las cabezas (%zu): κ final mediana %.3f, media geométrica %.3f, p10 %.3f, p90 %.3f\n", kf.size(), kf[kf.size() / 2], ng::mates::exp(gm),
                    kf[kf.size() / 10], kf[kf.size() * 9 / 10]);
        std::printf("  correlación de log κ con logit(β medio) %.3f y con log(−log α medio) (rapidez de olvido) %.3f\n", corr(lk, lb), corr(lk, lt));
        // docs/44 §6: η = escala del ruido de proceso que piden las innovaciones (α_ef² = 1 − η(1 − α²); η ≈ γ de α^γ)
        std::vector<double> le, lk6, lb6, lt6, ef;
        std::printf("\n");
        for (int l = 0; l < qwen4::CAPAS; ++l) {
            if (qwen4::capa_completa(l)) continue;
            std::vector<double> f;
            for (int h = 0; h < qwen4::LV; ++h) {
                const auto& c = Q.kc_cabezas[static_cast<size_t>(l) * qwen4::LV + h];
                if (c[2] <= 0 || c[4] <= 0) continue;
                f.push_back(c[4]);
                const double b = c[0] / c[2], la = c[1] / c[2];
                le.push_back(ng::mates::log(c[4])), lk6.push_back(ng::mates::log(c[3])), lb6.push_back(ng::mates::log(b / (1 - b))),
                    lt6.push_back(ng::mates::log(std::max(1e-12, -la)));
            }
            if (f.empty()) continue;
            if (ef.empty()) std::printf("α consistente (docs/44 §6): η = ruido de proceso que piden las innovaciones / el del modelo\n  capa  η final: mín / mediana / máx (32 cabezas)\n");
            ef.insert(ef.end(), f.begin(), f.end());
            std::sort(f.begin(), f.end());
            std::printf("  %4d  %7.3f / %7.3f / %7.3f\n", l, f.front(), f[f.size() / 2], f.back());
        }
        if (!ef.empty()) {
            std::sort(ef.begin(), ef.end());
            double ge = 0;
            for (double v : le) ge += v / static_cast<double>(le.size());
            size_t en_techo = 0, en_suelo = 0;
            for (double v : ef) en_techo += v >= 16.0 - 1e-9, en_suelo += v <= 1.0 / 16 + 1e-12;
            std::printf("  todas las cabezas (%zu): η final mediana %.3f, media geométrica %.3f, p10 %.3f, p90 %.3f; en 1/16: %zu, en 16: %zu\n", ef.size(),
                        ef[ef.size() / 2], ng::mates::exp(ge), ef[ef.size() / 10], ef[ef.size() * 9 / 10], en_suelo, en_techo);
            std::printf("  correlación de log η con log κ %.3f, con logit(β medio) %.3f y con log(−log α medio) %.3f\n", corr(le, lk6), corr(le, lb6), corr(le, lt6));
        }
    }
    std::vector<double> lp;
    std::vector<int> mejor;
    if (!op.volcar_final.empty()) {
        if (escribir(op.volcar_final, x.data(), x.size() * sizeof(float))) std::printf("entrada de lm_head (%d × %d float) en %s\n", T, qwen4::D, op.volcar_final.c_str());
        else std::printf("no se pudo escribir %s\n", op.volcar_final.c_str());
    }
    Q.medir_entropia = !op.puntuaciones.empty();
    if (!Q.cabeza(x, T, std::vector<int>(ids.begin() + 1, ids.end()), lp, mejor)) { std::printf("fallo en lm_head\n"); return 1; }
    const double t = ahora() - t0;
    if (op.detalle) {  // docs/47: token a token (la pieza entre [ ], espacios como ·)
        auto vis = [&](int id) {
            std::string s = tk.descodificar(id), o;
            for (char c : s) o += c == ' ' ? std::string("\xC2\xB7") : c == '\n' ? std::string("\\n") : std::string(1, c);
            return o;
        };
        std::printf("\ndetalle por posición (docs/47): pos | contexto→ token real | log p (nats) | ¿argmax? | argmax\n");
        double suma = 0;
        int aciertos = 0;
        for (int i = 0; i < T; ++i) {
            const int real = ids[static_cast<size_t>(i) + 1];
            suma += lp[i], aciertos += mejor[i] == real;
            std::printf("%5d | [%s] → [%s] | %9.4f | %s | [%s]\n", i + 1, vis(ids[i]).c_str(), vis(real).c_str(), lp[i], mejor[i] == real ? "sí" : "no",
                        vis(mejor[i]).c_str());
        }
        std::printf("suma de log p %.4f nats en %d tokens (%.4f por token); argmax = real en %d de %d\n", suma, T, suma / T, aciertos, T);
    }
    if (!op.puntuaciones.empty()) {  // docs/34 §4: T, capas, activos, desde dónde se barajó; ids; log p; entropía; rutas
        std::vector<uint8_t> b;
        auto poner = [&](const void* p, size_t n) { const uint8_t* q = static_cast<const uint8_t*>(p); b.insert(b.end(), q, q + n); };
        const int32_t cab[4] = {T, qwen4::CAPAS, qwen4::ACTIVOS, op.barajar_w > 1 ? op.barajar_desde : -1};
        poner(cab, sizeof cab);
        std::vector<int32_t> i32(ids.begin(), ids.end());
        poner(i32.data(), i32.size() * 4);
        poner(lp.data(), lp.size() * sizeof(double));
        poner(Q.entropia.data(), Q.entropia.size() * sizeof(double));
        for (int t2 = 0; t2 < T; ++t2)
            for (int l = 0; l < qwen4::CAPAS; ++l)
                for (int j = 0; j < qwen4::ACTIVOS; ++j) {
                    const int16_t e = static_cast<int16_t>(Q.rutas[l][static_cast<size_t>(t2) * qwen4::ACTIVOS + j]);
                    poner(&e, 2);
                }
        if (std::FILE* e = std::fopen(op.puntuaciones.c_str(), "rb")) {
            std::fclose(e);
            std::printf("%s ya existe: no se sobrescribe\n", op.puntuaciones.c_str());
        } else if (!escribir(op.puntuaciones, b.data(), b.size()))
            std::printf("no se pudo escribir %s\n", op.puntuaciones.c_str());
        else
            std::printf("puntuaciones por token en %s\n", op.puntuaciones.c_str());
    }
    if (!op.logp.empty() && !escribir(op.logp, lp.data(), lp.size() * sizeof(double))) std::printf("no se pudo escribir %s\n", op.logp.c_str());
    if (!op.topk.empty() && escribir_topk(Q, x, T, op.topk_k, op.topk)) return 1;
    if (!op.argmax.empty()) {  // docs/18: la elección voraz del modelo en cada posición y los tokens del texto (int32)
        std::vector<int32_t> r = {T};
        r.insert(r.end(), ids.begin(), ids.end());
        r.insert(r.end(), mejor.begin(), mejor.end());
        if (!escribir(op.argmax, r.data(), r.size() * 4)) std::printf("no se pudo escribir %s\n", op.argmax.c_str());
    }
    double s = 0;
    int acierto = 0;
    for (int i = 0; i < T; ++i) s += lp[i], acierto += mejor[i] == ids[i + 1];
    size_t bytes = 0;
    for (int i = 1; i <= T; ++i) bytes += tk.descodificar(ids[i]).size();
    std::printf("\n%d tokens: perplejidad %.3f, %.4f bits por byte, acierto del primero %.1f %%\n", T, ng::mates::exp(-s / T), -s / ng::mates::log(2.0) / bytes,
                100.0 * acierto / T);
    if (Q.sim4_matrices)
        std::printf("4 bits simulados: %llu matrices, error relativo de los pesos ‖ΔW‖/‖W‖ %.3f %%\n", static_cast<unsigned long long>(Q.sim4_matrices),
                    100 * std::sqrt(Q.sim4_e2 / std::max(Q.sim4_w2, 1e-300)));
    if (op.simular9)
        std::printf("9 niveles simulados: %llu matrices, error relativo de los pesos ‖ΔW‖/‖W‖ %.3f %%\n", static_cast<unsigned long long>(Q.sim9_matrices),
                    100 * std::sqrt(Q.sim9_e2 / std::max(Q.sim9_w2, 1e-300)));
    std::printf("primeros 32 tokens (log p): ");
    for (int i = 0; i < std::min(T, 32); ++i) std::printf("%.2f ", lp[i]);
    std::printf("\nmás probable en las primeras 24 posiciones: ");
    for (int i = 0; i < std::min(T, 24); ++i) std::printf("[%s]", tk.descodificar(mejor[i]).c_str());
    std::printf("\ntiempo %.1f s (lectura %.1f s, cálculo %.1f s); expertos leídos %llu (de %d posibles)\n", t, Q.med.s_leer, Q.med.s_calc,
                static_cast<unsigned long long>(Q.med.expertos_leidos), qwen4::CAPAS * qwen4::EXPERTOS);
    return 0;
}

// docs/58: los K mayores logits por posición. Formato: T, K (int32); por posición: lse, entropía (double), K × (id int32,
// logit float) de mayor a menor. Nunca sobrescribe. Devuelve 0 si escribió.
static int escribir_topk(qwen4::Modelo& Q, const std::vector<float>& x, int T, int topk_k, const std::string& ruta) {
    {
        if (std::FILE* e = std::fopen(ruta.c_str(), "rb")) {
            std::fclose(e);
            std::printf("%s ya existe: no se sobrescribe\n", ruta.c_str());
            return 1;
        }
        const int K = std::max(1, std::min(topk_k, 1024));
        std::vector<double> m(T, -lente::INF), s(T, 0.0), sv(T, 0.0);
        std::vector<std::vector<std::pair<float, int>>> top(T);  // montículo de mínimos de los K mayores
        auto menor = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
        const double a0 = ahora();
        if (!Q.lm_trozos(x.data(), T, 4096, [&](int f0, int mm, const float* z, const int8_t*, const float*) {
                qwen4::para(T, [&](int u, int w) {
                    for (int t2 = u; t2 < w; ++t2) {
                        const float* zr = z + static_cast<size_t>(t2) * mm;
                        float tm = -std::numeric_limits<float>::infinity();
                        for (int v = 0; v < mm; ++v) tm = std::max(tm, zr[v]);
                        if (tm > m[t2]) {
                            if (s[t2] > 0) { const double f = ng::mates::exp(m[t2] - tm); sv[t2] = (sv[t2] + s[t2] * (m[t2] - tm)) * f, s[t2] *= f; }
                            m[t2] = tm;
                        }
                        auto& h = top[t2];
                        for (int v = 0; v < mm; ++v) {
                            const double d = static_cast<double>(zr[v]) - m[t2], e = ng::mates::exp(d);
                            s[t2] += e, sv[t2] += e * d;
                            const std::pair<float, int> c{zr[v], f0 + v};
                            if (static_cast<int>(h.size()) < K) h.push_back(c), std::push_heap(h.begin(), h.end(), menor);
                            else if (menor(c, h.front())) std::pop_heap(h.begin(), h.end(), menor), h.back() = c, std::push_heap(h.begin(), h.end(), menor);
                        }
                    }
                });
            })) { std::printf("--topk: fallo en lm_head\n"); return 1; }
        std::vector<uint8_t> b;
        auto poner = [&](const void* p, size_t n) { const uint8_t* q = static_cast<const uint8_t*>(p); b.insert(b.end(), q, q + n); };
        const int32_t cab[2] = {T, K};
        poner(cab, sizeof cab);
        for (int t2 = 0; t2 < T; ++t2) {
            auto& h = top[t2];
            std::sort(h.begin(), h.end(), menor);  // de mayor a menor
            const double lse = m[t2] + ng::mates::log(s[t2]), ent = ng::mates::log(s[t2]) - sv[t2] / s[t2];
            poner(&lse, 8), poner(&ent, 8);
            for (int k = 0; k < K; ++k) {
                const int32_t id = k < static_cast<int>(h.size()) ? h[k].second : -1;
                const float zz = k < static_cast<int>(h.size()) ? h[k].first : -std::numeric_limits<float>::infinity();
                poner(&id, 4), poner(&zz, 4);
            }
        }
        if (!escribir(ruta, b.data(), b.size())) { std::printf("no se pudo escribir %s\n", ruta.c_str()); return 1; }
        std::printf("los %d mayores por posición (docs/58) en %s, %.2f s\n", K, ruta.c_str(), ahora() - a0);
    }
    return 0;
}

static int generar(const char* ruta, const char* rtok, const char* prompt, int n) {
    TokenizadorBPE tk;
    if (tokenizador(tk, rtok)) return 1;
    std::vector<int> ids = tk.codificar(prompt);
    std::printf("prompt: %zu tokens\n", ids.size());
    nxlm2::Modelo M;
    if (abrir(M, ruta)) return 1;
    qwen4::Modelo Q(M);
    qwen4::Estado E;
    E.iniciar();
    std::vector<float> x;
    std::vector<double> lp;
    std::vector<int> mejor;
    std::printf("%s", prompt);
    std::fflush(stdout);
    std::vector<int> paso = ids;
    for (int k = 0; k <= n; ++k) {
        const double t0 = ahora();
        if (!Q.adelante(E, paso, x)) { std::printf("\nfallo\n"); return 1; }
        const int T = static_cast<int>(paso.size());
        std::vector<float> ult(x.end() - qwen4::D, x.end());
        if (!Q.cabeza(ult, 1, {}, lp, mejor)) return 1;
        if (k == n) break;
        const int sig = mejor[0];
        std::printf("%s", tk.descodificar(sig).c_str());
        std::fprintf(stderr, " [%d tokens en %.1f s]\n", T, ahora() - t0);
        std::fflush(stdout);
        if (sig == qwen4::EOS || sig == qwen4::plantilla::FIN_TURNO) break;
        paso = {sig};
    }
    std::printf("\n(lectura %.1f s, cálculo %.1f s)\n", Q.med.s_leer, Q.med.s_calc);
    return 0;
}

// velocidad de generación (docs/17): el prompt sale del corpus (T0 tokens desde el byte `desde`), luego n tokens a la
// mayor probabilidad. Opciones: --denso <archivo> (la parte densa en otro NXLM v2, en el NVMe), --expertos <x.q9> (leídos
// SIN la caché de Windows, FILE_FLAG_NO_BUFFERING: cada token mide el disco de verdad), --cache N (N expertos empaquetados
// por capa; 0 = sin caché; política --cache-politica lfu|lru, por defecto lfu con decaimiento, docs/24 §3; --cache-h H).
// Se informa por token: total, lectura de lo denso, de los expertos, de los n-gramas, cálculo.
struct OpcVel {
    std::string denso, expertos;
    // docs/66: modo «servidor» (Quetzal): interfaz web en 127.0.0.1:puerto, el modelo cargado una vez, voraz
    bool servidor = false;
    int puerto = 7374;
    std::string web = "web\\quetzal.html", sistema = "web\\quetzal_sistema.txt";
    std::string visual;  // docs/69: --visual torre.ngv (sin ella, el servidor no acepta imágenes)
    // 2026-12-12: --parche ruta (de editar2 --guardar-parche); el servidor carga solo %LOCALAPPDATA%\Quetzal\parches\parche.ngp
    // si existe (un parche de este equipo, fuera del proyecto y de las pláticas), salvo con --sin-parches
    std::string parche;
    bool sin_parches = false;
    // docs/106 (A3): --huella-arranque: al arrancar, el servidor pasa un texto fijo en un estado aparte, elige 8 tokens y
    // da la huella de los bits (/api/estado "huella_arranque"); la interfaz la compara con la del catálogo. Apagada por defecto.
    bool huella_arranque = false;
    // docs/106 (A4): --bucles cortar: si la respuesta repite un mismo trozo de 1 a 16 tokens al menos 8 veces seguidas
    // (y 32 tokens o más en total: «100000000…» no cuenta), se detiene y lo avisa. No cambia ningún token antes del corte.
    // Motor 107: un trozo sólo de cifras y separadores necesita 256 tokens (piezas/bucles.hpp).
    bool cortar_bucles = false;
    // docs/106 §15 (motor 109): --alfabeto contexto: fuera de las llamadas, la respuesta no puede escribir caracteres de una
    // escritura que no sale en los mensajes del usuario, del sistema o de las herramientas (latín, griego, símbolos y emojis
    // siempre valen). Si el token elegido la rompe, va el primero de los 64 más probables que no la rompe. Apagada por defecto.
    bool alfabeto_contexto = false;
    // docs/71: --metacognicion <archivo.cal> ENCIENDE la metacognición en el servidor (piezas/metacognicion.hpp). Apagada por
    // defecto. Encendida sólo observa: la confianza de cada token generado y el resumen de la respuesta en /api/estado;
    // no cambia ningún token (misma huella).
    std::string metacognicion;
    // motor 114: --medir-margen (servidor, con --metacognicion): en cada token generado calcula además el margen EXACTO
    // (pasada completa de lm_head, ≈ +0,1 s/token) y lo compara con la cota de antes (con L) y la nueva (con U2). Sólo
    // mide y escribe en la ventana del motor; no cambia ningún token.
    bool medir_margen = false;
    // motor 117 (docs/108 §10): --dudas-completar N (servidor, con --metacognicion): de las N dudas mayores de cada
    // respuesta, el motor sigue el otro camino (el token que estuvo a punto de salir) hasta que la palabra cierra, y vuelve
    // al punto de partida. Así «otro» es una palabra entera y no su primer trozo («húmedos» en vez de «hú»). No cambia
    // ningún token de la respuesta: el estado vuelve con los mismos bits. 0 = apagado (por defecto); como mucho 5.
    int dudas_completar = 0;
    // motor 117: --dudas-comprobar (para medir): en cada vuelta compara el estado, bit a bit, con una copia hecha antes
    bool dudas_comprobar = false;
    // motor 118 (docs/110 §8, «autofagia»): --expertos8 <archivo.q8e>: los expertos PROMOVIDOS a 8 bits (los que el modelo
    // más usa, elegidos por la herramienta); donde los haya se usan en lugar de los de 4 bits. Sin la opción, los mismos
    // bits de siempre.
    std::string expertos8;
    // motor 118: --contar-uso <archivo> (servidor): el motor cuenta el uso de cada experto (masa Σ w² y veces) y lo guarda
    // en ese archivo al terminar cada respuesta; si el archivo ya existe, sigue sumando sobre él. Sólo cuenta.
    std::string contar_uso;
    // docs/122: --mtp <mtp_q4.nexllm>: la cabeza MTP propone el token que sigue al siguiente y el modelo comprueba los dos en
    // una pasada. El texto es el mismo; sólo cambia el tiempo. Apagada por defecto. --mtp-siempre: sin medir si sale a cuenta
    std::string mtp;
    bool mtp_siempre = false;
    // docs/123: --ram-elastica: la caché de expertos crece con la RAM libre y la devuelve cuando otro programa la necesita. No
    // cambia ningún bit. Apagada por defecto. 2 = --ram-vaiven: tamaños al azar en cada pasada (para comprobar los bits)
    int elastica = 0;
    std::string volcar_mtp;    // docs/122: --volcar-mtp archivo: por pasada, T, sus ids y las 4 corrientes finales (T × 8192 floats)
    std::string gpu_expertos;  // docs/120: --gpu-expertos no | auto[:MB] | probar:MB | forzar[:MB]
    bool gpu = false;  // docs/97: --gpu si (servidor): la GPU en la lectura del mensaje, comprobada; apagada por defecto
    // docs/72: --alineacion <archivo de reglas> ENCIENDE la alineación en caliente en el servidor (piezas/alineacion_caliente.hpp).
    // Apagada por defecto. Sólo PREFERENCIAS con tope y presupuesto (las reglas duras no se admiten aquí todavía). Cuando el
    // token elegido cae en una regla se calculan todos los logits (lm_trozos) y se cede al mejor token permitido si cuesta
    // ≤ el tope y cabe en el presupuesto de la respuesta; cada intervención se apunta en un árbol de Merkle.
    std::string alineacion;
    // docs/89: --aparcar <carpeta> (servidor). Apagado por defecto. Con él, una petición con "aparcar":1 guarda en esa
    // carpeta (el SSD) el estado actual antes de dejarlo; una petición cuya conversación empieza por un estado aparcado
    // parte de él en lugar de releer desde la foto del sistema. No cambia ninguna cuenta: el estado vuelve con sus bits.
    std::string aparcar;
    int max_respuesta = 1024, max_contexto = 4096;
    int paso_indicacion = 1;  // docs/66 §4: tokens por pasada al pasar el mensaje (0 = todos de una vez); --paso-indicacion N. Token a token (1) por defecto: −22 % frente a de una vez (F89)
    // docs/107: --lectura-capas N: los mensajes largos se pasan capa a capa en bloques de hasta N tokens (cada experto se
    // lee una vez por capa y bloque, no una vez por tramo de 256), con el producto de 4 bits de los expertos también con
    // muchos tokens. Apagada por defecto (0). --probar-capas T [--probar-tramo 256] [--probar-ref]: modo de medida que pasa
    // T tokens del texto de las tres maneras (tramos como siempre, tramos con producto directo, capas) y las compara.
    int lectura_capas = 0;
    int probar_capas = 0, probar_tramo = 256;
    bool probar_ref = false, probar_perfil = false, probar_solo = false, probar_denso = false;  // docs/107 §6: --probar-perfil, --probar-solo, --probar-denso
    bool probar_hilos = false;  // docs/107 §8: --probar-hilos: además, capas con lo elemento a elemento en hilos (deben salir los mismos bits)
    bool denso_directo = false;  // docs/107 §6: --denso-directo: lo denso de 4 bits con el producto entero también con muchos tokens (apagada)
    int cache = 0;
    float sesgo_cache = 0.f;  // docs/36 §2: --sesgo-cache h: +h (logits del enrutador, sólo elección) a los expertos en la caché
    bool cache_lru = false;      // la política de antes (docs/17)
    double cache_h = 0;          // 0: el medido para ese tamaño (nucleo/cache_expertos.hpp)
    bool desempaquetar = false;  // forzar el camino viejo (desempaquetar a float) para comparar
    int expertos_i16 = 1;        // int16 por defecto (docs/49); --expertos-float (0) / --expertos16al (2) (docs/46)
    size_t ram_mb = 0;           // docs/49: --ram MB, reparto solo entre la caché de expertos y lo denso fijo
    std::string lineal4;         // docs/55 §4: --lineal4 <.q4c> (fijo en RAM; sale del presupuesto de --ram)
    std::string prompts, prompts_salida;  // docs/58: --prompts <entrada> <salida nueva> (varias indicaciones, voraz)
    // docs/58 §lista: --lista <caminos> <dir> K: puntuar varias secuencias con el modelo cargado una vez (lo denso fijo y
    // la caché de expertos calientes de una a otra). Entrada, una por línea: nombre<TAB>lo que sea<TAB>ids. Escribe
    // <dir>/<nombre>.lp (log p, como ppl --logp) y, con K > 0, <dir>/<nombre>.topk (como ppl --topk); salta las ya hechas.
    std::string lista, lista_dir;
    int lista_k = 32;
    // docs/59: --cabeza-ref <nexllm>: en --lista, además, el lm_head (y la norma final) de ese archivo sobre las MISMAS
    // entradas; cuenta cuántos argmax cambian (en todo el camino y en lo generado) y cuánto cambia log p del token real
    std::string cabeza_ref;
    bool orden_dado = false;     // --residente-orden explícito (con --ram, si no, «repartido»)
    // docs/51: --cabeza2 <tabla> (lm_head en dos etapas con certificado), --cabeza2-delta δ, --cabeza2-max K,
    // --cabeza2-comprobar (además la pasada completa; cuenta los tokens distintos)
    bool perfil = false;         // docs/52: --perfil, desglose del cálculo de los tokens generados
    // docs/53: --hibrido <calibración> [--hibrido-historia BYTES=1048576] [--hibrido-cubo-min B=2]: memoria de conteo
    // exacta (Kneser–Ney entero) del texto anterior + prompt + lo generado, y argmax de Λ_b·p_KN + (1 − Λ_b)·p_LLM
    std::string hibrido;
    // docs/53 §7: --muestrear T [--top-k K] [--top-p P] [--min-p M] [--semilla S]: generación MUESTREADA con
    // piezas/muestreo.hpp (reproducible, en enteros); necesita todos los logits en cada paso (pasada completa)
    double m_T = 0, m_top_p = 1, m_min_p = 0;
    int m_top_k = 0;
    uint64_t m_semilla = 1;
    size_t hibrido_historia = 1048576;
    int hibrido_cubo_min = 2;
    bool perfil_lectura = false; // docs/52: --perfil-lectura, además una pasada que sólo lee cada matriz (el techo en el sitio)
    bool denso_i16 = false;      // docs/52: --denso16, lo denso int8 de las capas con activaciones int16 por bloques
    std::string cabeza2;
    double cabeza2_delta = 1e-9;
    int cabeza2_max = 4096;
    bool cabeza2_comprobar = false;
    std::vector<int> verificar;  // k para medir el coste de verificar k tokens de una vez
    bool adelanto = false;       // leer lo denso por adelantado en otro hilo (docs/19, opción 2)
    size_t residente_mb = 0;     // docs/20: MB de lo denso fijos en RAM
    int residente_orden = 0;     // 0 inicio, 1 final, 2 repartido
    bool fijar = true;           // VirtualLock de lo residente
    bool fijar_cache = true;     // también la caché de expertos, tocada al cargar (docs/26); --no-fijar-cache
    bool calentar = true;        // lo residente se carga tras el prompt, no en el token 1 (docs/26); --no-calentar
    bool es_paralela = true;     // los expertos que faltan en una capa, pedidos todos a la vez al anunciarla (docs/27); --es-serie
    bool primero_listos = true;  // capa preparada: primero los expertos que ya están, suma en el orden de siempre (docs/28 §1); --sin-primero-listos
    int predecir_k = 0;          // traer los K primeros predichos de la capa l+d durante la capa l (docs/28 §2); --predecir K
    int predecir_d = 1;          // --predecir-d D (1 o 2)
    bool predecir_medir = false; // medir el acierto de la predicción para d = 1, 2 y k = 8…32; --predecir-medir
    bool comprobar = false;      // Freivalds sobre los logits que recibe el muestreador (docs/30 §1); --comprobar
    int fallo_token = -1, fallo_fila = -1;  // --fallo <paso> <fila> <delta>: para probar la comprobación
    float fallo_delta = 0.f;
    double comprobar_lambda = 8.0;  // --comprobar-lambda L: λ de la tolerancia (docs/30 §1)
    bool pequenos = false;       // vectores pequeños en RAM
    bool certificar = false;     // docs/32 §4: certificado de la decisión (argmax) frente al redondeo; --certificar
    // docs/34 §2: certificado del muestreo con S semillas por paso (la generación sigue siendo la del más probable);
    // --certificar-muestreo T k min_p S (implica --certificar)
    double cm_T = 1.0, cm_minp = 0.0;
    int cm_k = 0, cm_semillas = 0;
    // docs/34 §3: registro de Merkle de los pasos (piezas/registro.hpp); --registro <archivo nuevo> (implica --certificar)
    std::string registro;
    int atribuir = 0;            // docs/32 §3: atribución directa en los N primeros pasos; --atribuir N
    int atribuir_total = 0;      // y el efecto total (rehacer el token sin el componente) de los K primeros; --atribuir-total K (−1 = todos)
    int atribuir_desde = 0;      // los N pasos de --atribuir empiezan en este (0 = el prompt); --atribuir-desde P
    bool gradiente = false;      // docs/33 §2: el efecto total LINEALIZADO de todos los componentes con una pasada hacia atrás; --gradiente
    float derivada = 0.f;        // docs/33 §2: comprobar el gradiente por diferencias centradas (factor ±ε) en los 8 mayores; --derivada ε
    bool saltos = false;         // docs/34 §1: predecir los cambios de ruta (márgenes del enrutador como canales) y su salto; --saltos (implica --gradiente)
    std::string traza_estados;   // docs/32 §2: huella y bosquejo de cada (paso, capa, punto); --traza-estados archivo
    int pert_paso = -1, pert_capa = -1, pert_punto = -1;  // --perturbar paso capa punto: el bit bajo de x[0] (para probar)
};
static uint64_t fallos_pagina() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) return pmc.PageFaultCount;
#endif
    return 0;
}
// huella FNV-1a de los bits de las salidas (para comprobar que dos configuraciones dan lo mismo bit a bit)
static void huella(uint64_t& h, const std::vector<float>& v) {
    const auto* p = reinterpret_cast<const unsigned char*>(v.data());
    for (size_t i = 0; i < 4 * v.size(); ++i) h = (h ^ p[i]) * 0x100000001b3ull;
}

// docs/49: --ram MB. El SSD va lleno por bytes (F53): un MB de lo denso fijo ahorra 1 MB de lectura por token y uno de
// caché de expertos 0,10–0,21. Igualar el valor marginal da la esquina: caché en su mínimo (8 por capa: el tramo de una
// capa no puede echarse a sí mismo), el resto a lo denso fijo; lo que sobre con lo denso entero (tope: el tamaño del
// archivo denso, cota por arriba de la pasada), a la caché.
// docs/65: con un índice, los bits de sus expertos y el tamaño de su archivo denso (el de lm_head) los da el índice
static bool repartir_ram(OpcVel& op, bool ngc, int bx_ngc = 9, uint64_t tam_denso_ngc = 0) {
    if (!op.ram_mb) return true;
    if (op.cache || op.residente_mb) { std::printf("--ram reparte solo: no se combina con --cache ni --residente\n"); return false; }
    if (op.expertos.empty() && !ngc) { std::printf("--ram necesita los expertos de 9 niveles (--expertos o un índice .ngc)\n"); return false; }
    if (op.denso.empty() && !ngc) { std::printf("--ram necesita lo denso aparte (--denso o un índice .ngc)\n"); return false; }
    constexpr int MINIMO = 8;
    const int bx = ngc ? bx_ngc : formato_expertos(op.expertos);  // docs/61: el hueco de 4 bits es 1,31 veces el de 9 niveles
    if (!bx) { std::printf("--ram: archivo de expertos no válido: %s\n", op.expertos.c_str()); return false; }
    const double hueco = qwen4::CAPAS * (registro_expertos(bx) / 1048576.0);  // MB de un hueco en todas las capas
    // docs/122: --mtp usa ≈ 128 MB (punto de retorno 63, lo denso de la cabeza, sus lecturas y sus últimas posiciones)
    double ram = static_cast<double>(op.ram_mb);
    if (!op.mtp.empty()) ram -= 128;
    if (ram < MINIMO * hueco + 64) { std::printf("--ram %zu: hacen falta al menos %.0f MB (caché de 8 por capa + 64)\n", op.ram_mb, MINIMO * hueco + 64); return false; }
    // docs/51: la tabla de cabeza2 va en RAM y sale del presupuesto; a cambio lm_head deja de leerse en cada token
    const double tabla = op.cabeza2.empty() ? 0.0 : static_cast<double>(cabeza2::bytes_ram_de(op.cabeza2)) / 1048576.0;
    if (!op.cabeza2.empty() && tabla <= 0) { std::printf("--cabeza2: %s no es una tabla\n", op.cabeza2.c_str()); return false; }
    if (ram < MINIMO * hueco + tabla + 64) { std::printf("--ram %zu: con la tabla de cabeza2 (%.0f MB) hacen falta al menos %.0f MB\n", op.ram_mb, tabla, MINIMO * hueco + tabla + 64); return false; }
    // docs/55 §4: el contenedor de 4 bits va entero en RAM y sale del presupuesto; sus matrices int8 ya no se leen
    // (el tope baja en lo que ocupaban: ≈ 1,0625/0,5625 veces el contenedor)
    double l4 = 0;
    if (!op.lineal4.empty()) {
        std::ifstream f(op.lineal4, std::ios::binary | std::ios::ate);
        if (f) l4 = static_cast<double>(f.tellg()) / 1048576.0;
    }
    double denso = ram - MINIMO * hueco - tabla - l4, tope = 0;
    if (denso < 64) { std::printf("--ram %zu: no cabe con el contenedor de 4 bits (%.0f MB)\n", op.ram_mb, l4); return false; }
    int cache = MINIMO;
    if (!ngc) {
        std::ifstream f(op.denso, std::ios::binary | std::ios::ate);
        if (f) tope = static_cast<double>(f.tellg()) / 1048576.0 - l4 * (1.0625 / 0.5625);
    } else if (tam_denso_ngc) tope = static_cast<double>(tam_denso_ngc) / 1048576.0 - l4 * (1.0625 / 0.5625);  // docs/65
    if (tope > 0 && denso > tope) cache = std::min(qwen4::EXPERTOS, MINIMO + static_cast<int>((denso - tope) / hueco)), denso = tope;
    op.cache = cache, op.residente_mb = static_cast<size_t>(denso);
    if (!op.orden_dado) op.residente_orden = 2;
    std::printf("--ram %zu MB (docs/49): caché de expertos %d por capa (%.0f MB) + lo denso fijo %zu MB%s", op.ram_mb, cache, cache * hueco,
                op.residente_mb, tope > 0 && op.residente_mb + 1 >= static_cast<size_t>(tope) ? " (entero)" : "");
    if (tabla > 0) std::printf(" + tabla de cabeza2 %.0f MB (docs/51)", tabla);
    std::printf("\n");
    return true;
}

// ----------------------------------------------------------------------------- docs/66–67: el motor de Quetzal
// Un servidor HTTP/1.1 mínimo, de un hilo, SÓLO en 127.0.0.1 (y comprueba Host y Origin: nada de fuera ni de otras
// páginas). El modelo se carga una vez. Generación voraz con la cabeza certificada (los mismos bits que velocidad),
// parada en <|im_end|>; la respuesta va trozo a trozo (chunked) y si el cliente corta, el siguiente envío falla y se
// para. docs/67: sin página propia (la sirve interfaz/quetzal_web.cpp) y sin estado de cara a fuera (ver abajo).
namespace quetzal {
static bool enviar_todo(SOCKET s, const char* p, size_t n) {
    while (n) {
        const int k = send(s, p, static_cast<int>(std::min<size_t>(n, 1u << 20)), 0);
        if (k <= 0) return false;
        p += k, n -= static_cast<size_t>(k);
    }
    return true;
}
static bool enviar_todo(SOCKET s, const std::string& t) { return enviar_todo(s, t.data(), t.size()); }
static const char* const CABECERAS_COMUNES = "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n";
static bool responder(SOCKET s, int codigo, const char* tipo, const std::string& cuerpo) {
    const char* t = codigo == 200 ? "OK" : codigo == 400 ? "Bad Request" : codigo == 403 ? "Forbidden" : codigo == 404 ? "Not Found" : codigo == 413 ? "Payload Too Large"
                                                                                                                       : "Internal Server Error";
    std::string c = "HTTP/1.1 " + std::to_string(codigo) + " " + t + "\r\nContent-Type: " + tipo + "\r\nContent-Length: " + std::to_string(cuerpo.size()) + "\r\n";
    if (std::strncmp(tipo, "text/html", 9) == 0)  // la página no carga nada de fuera
        c += "Content-Security-Policy: default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'\r\n";
    c += CABECERAS_COMUNES;
    c += "\r\n";
    return enviar_todo(s, c) && enviar_todo(s, cuerpo);
}
static bool trozo(SOCKET s, const std::string& t) {
    if (t.empty()) return true;
    char h[24];
    std::snprintf(h, sizeof h, "%zx\r\n", t.size());
    return enviar_todo(s, h, std::strlen(h)) && enviar_todo(s, t) && enviar_todo(s, "\r\n", 2);
}
// largo del mayor prefijo que no acaba a mitad de un carácter UTF-8 (lo que falte se manda con el token siguiente)
static size_t utf8_entero(const std::string& s) {
    size_t i = s.size();
    int k = 0;
    while (i > 0 && k < 3 && (static_cast<unsigned char>(s[i - 1]) & 0xC0) == 0x80) --i, ++k;
    if (i == 0) return s.size();
    const unsigned char c = static_cast<unsigned char>(s[i - 1]);
    const int largo = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    return largo == 1 || k + 1 >= largo ? s.size() : i - 1;
}
struct Peticion {
    std::string metodo, ruta, host, origen, cuerpo;
    int error = 400;  // 0 = bien
};
static std::string minusculas(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
static Peticion leer(SOCKET s) {
    Peticion p;
    std::string b;
    char buf[8192];
    size_t fin;
    while ((fin = b.find("\r\n\r\n")) == std::string::npos) {
        if (b.size() > 65536) return p;
        const int k = recv(s, buf, sizeof buf, 0);
        if (k <= 0) return p;
        b.append(buf, static_cast<size_t>(k));
    }
    std::stringstream ss(b.substr(0, fin));
    std::string linea, version;
    if (!std::getline(ss, linea)) return p;
    std::stringstream l0(linea);
    l0 >> p.metodo >> p.ruta >> version;
    if (p.metodo.empty() || p.ruta.empty() || version.rfind("HTTP/1.", 0) != 0) return p;
    size_t largo = 0;
    while (std::getline(ss, linea)) {
        if (!linea.empty() && linea.back() == '\r') linea.pop_back();
        const size_t dp = linea.find(':');
        if (dp == std::string::npos) continue;
        const std::string k = minusculas(linea.substr(0, dp));
        std::string v = linea.substr(dp + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        if (k == "host") p.host = minusculas(v);
        else if (k == "origin") p.origen = minusculas(v);
        else if (k == "content-length") largo = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "transfer-encoding") return p;  // (el navegador manda Content-Length)
    }
    if (largo > (64u << 20)) { p.error = 413; return p; }  // docs/69: las imágenes van en RGB (base64)
    p.cuerpo = b.substr(fin + 4);
    while (p.cuerpo.size() < largo) {
        const int k = recv(s, buf, sizeof buf, 0);
        if (k <= 0) return p;
        p.cuerpo.append(buf, static_cast<size_t>(k));
    }
    p.cuerpo.resize(largo);
    const size_t q = p.ruta.find('?');
    if (q != std::string::npos) p.ruta.resize(q);
    p.error = 0;
    return p;
}
}  // namespace quetzal

// docs/67: el motor de Quetzal SIN estado de cara a fuera. La interfaz (interfaz/quetzal_web.cpp) o un harness mandan la
// conversación ENTERA en cada petición ({"mensajes": [{"rol": "system|user|assistant", "texto": "..."}], "max": n});
// el motor la pasa a tokens con la plantilla del Qwen y reutiliza lo ya calculado: su estado actual si sus tokens son
// el principio de la conversación (lo normal: el turno anterior), o la FOTO tomada tras el mensaje del sistema (una
// conversación nueva o reabierta con el mismo sistema); si no, empieza de cero y saca la foto. El estado recurrente no
// se puede rebobinar: por eso sólo prefijos. Lo que el motor genera se guarda con sus ids exactos (texto → tokens), así
// al volver como mensaje «assistant» no se tokeniza de nuevo y el prefijo coincide.
//   POST /api/completar  → el texto de la respuesta, en trozos (con "max": 0, sólo prepara: pasa los mensajes y responde JSON)
//   GET  /api/estado     → JSON
// El mensaje se pasa token a token si es corto (docs/66 §4) y en tramos de 128 si es largo (lo leído por capa ya no
// crece: a partir de unos 32 tokens se leen casi todos los expertos de la capa una vez por tramo).
// docs/72: los K logits mayores de UNA fila (ids y valores, de mayor a menor; a igual logit, el id menor, como la cabeza)
// y el logsumexp de todo el vocabulario, por la pasada completa de lm_head (los mismos bits que cabeza()).
// docs/122: sin_lse = no hace falta el logaritmo de la suma: basta la tabla certificada (los mismos ids y logits, sin leer lm_head)
static bool mayores_tabla_si = true;  // --lm-entero: siempre la pasada completa (para comparar)
static bool mayores_k(qwen4::Modelo& Q, const float* x, int K, std::vector<int>& ids, std::vector<float>& zs, double& lse, bool sin_lse = false) {
    if (sin_lse && mayores_tabla_si && Q.mayores_tabla(x, K, ids, zs)) return true;
    double m = -std::numeric_limits<double>::infinity(), s = 0;
    std::vector<std::pair<float, int>> h;
    auto menor = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    if (!Q.lm_trozos(x, 1, 4096, [&](int f0, int mm, const float* z, const int8_t*, const float*) {
            float tm = -std::numeric_limits<float>::infinity();
            for (int v = 0; v < mm; ++v) tm = std::max(tm, z[v]);
            if (tm > m) {
                if (s > 0) s *= ng::mates::exp(m - tm);
                m = tm;
            }
            for (int v = 0; v < mm; ++v) {
                s += ng::mates::exp(static_cast<double>(z[v]) - m);
                const std::pair<float, int> c{z[v], f0 + v};
                if (static_cast<int>(h.size()) < K) h.push_back(c), std::push_heap(h.begin(), h.end(), menor);
                else if (menor(c, h.front())) std::pop_heap(h.begin(), h.end(), menor), h.back() = c, std::push_heap(h.begin(), h.end(), menor);
            }
        }))
        return false;
    std::sort(h.begin(), h.end(), menor);
    ids.clear(), zs.clear();
    for (const auto& c : h) ids.push_back(c.second), zs.push_back(c.first);
    lse = m + ng::mates::log(s);
    return !ids.empty();
}

// docs/97: la GPU en la lectura del mensaje. Sólo las matrices de 4 bits (.q4c, atención lineal) con T ≥ 128 tokens:
// lo único que en la Radeon 610M empata o gana un poco (resultados/docs97_gpu_flotante.txt). Cada resultado se
// comprueba contra la CPU en filas y tokens al azar (la salida es float: no hay certificado exacto); si no cuadra, o la
// tarjeta falla, se apaga SOLA y sigue la CPU. Toma el cerrojo de la tarjeta sin esperar: si otro la usa, CPU.
struct GpuMotor {
    ng::piezas::GpuFlotante g;
    bool pedida = false;
    std::string nombre, motivo = "apagada (se enciende con --gpu si)";
    std::unordered_map<const uint8_t*, int> asas;
    // reparto que se mide y se apaga solo (la idea de E:\NucleoPhi §13.2, phi::gpu::Reparto): por matriz, cada 16
    // llamadas una va sólo por la CPU; si la GPU no baja del 97 % de la CPU (en s por token), esa matriz va por la CPU
    // las 256 llamadas siguientes y luego se vuelve a probar. Así encendida no puede ir más lenta que la CPU (salvo
    // esas pruebas). Comparar es justo: la llamada a la GPU es síncrona, la CPU no hace otra cosa mientras.
    struct Reparto { uint64_t n = 0, apagada_hasta = 0; double g = 0, c = 0; int ng = 0, nc = 0; };
    std::unordered_map<const uint8_t*, Reparto> reparto;
    uint64_t apagadas_por_lentas = 0, sondas = 0;
    uint64_t llamadas = 0, a_cpu = 0, comprobadas = 0;
    double s = 0, s_sub = 0;
    std::mt19937_64 az{0x5EED97u};
    std::mutex mx;
    static std::string tarjeta_fisica() {  // el nombre de la tarjeta, sin crear dispositivo (como encender())
#ifndef _WIN32
        return "";  // docs/116: la vía de GPU (D3D11) sólo existe en Windows
#else
        IDXGIFactory1* fab = nullptr;
        if (FAILED(ng::piezas::dx::fabrica(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fab)))) return "";
        std::string r;
        SIZE_T mas = 0;
        for (UINT i = 0;; ++i) {
            IDXGIAdapter1* a = nullptr;
            if (fab->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || !a) break;
            DXGI_ADAPTER_DESC1 d{};
            a->GetDesc1(&d);
            a->Release();
            if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && (d.VendorId == 0x1002 || d.VendorId == 0x10DE || d.VendorId == 0x8086 || d.VendorId == 0x5143) && (r.empty() || d.DedicatedVideoMemory > mas)) {  // la de más memoria, la misma que elige encender()
                mas = d.DedicatedVideoMemory;
                char b[256];
                const int n = WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, b, sizeof b, nullptr, nullptr);
                r = n > 1 ? std::string(b, static_cast<size_t>(n - 1)) : "tarjeta";
            }
        }
        fab->Release();
        return r;
#endif
    }
    void apagarse(const std::string& por) {
        g.apagar(), asas.clear(), motivo = por;
        std::printf("GPU APAGADA: %s\n", por.c_str()), std::fflush(stdout);
    }
    bool producto(const uint8_t* cod, const float* esc, int N, int K, const int16_t* xq, const float* fx, int T, float* Y) {
        std::lock_guard<std::mutex> lk(mx);
        if (!g.activa) return false;
        Reparto& rp = reparto[cod];
        ++rp.n;
        if (rp.n < rp.apagada_hasta) { ++a_cpu; return false; }
        if (rp.n % 16 == 3) { ++sondas; return false; }  // sonda: ésta la hace la CPU y cpu_hecho() apunta su tiempo
        ng::piezas::CerrojoGpu cerrojo;
        if (!cerrojo.tomar(0)) { ++a_cpu; return false; }
        const auto t0 = std::chrono::steady_clock::now();
        int asa;
        if (auto it = asas.find(cod); it != asas.end()) asa = it->second;
        else {
            ng::piezas::MatrizQ4 M;
            M.N = N, M.K = K, M.cod = cod;
            asa = g.subir(M, esc);
            if (asa < 0) {
                if (!g.activa) apagarse("no se pudo subir una matriz: " + g.error);
                else ++a_cpu;  // matriz no admitida (> 128 MB): ésa va por la CPU
                return false;
            }
            asas[cod] = asa;
            s_sub += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (!g.producto_y(asa, xq, fx, T, Y)) { apagarse("falló en marcha: " + g.error); return false; }
        // comprobación: 4 filas × 2 tokens al azar, en double desde los mismos enteros (contrato de producto_entero.hpp)
        const int B = K / 64;
        for (int r = 0; r < 8; ++r) {
            const int n = static_cast<int>(az() % static_cast<uint64_t>(N)), t = static_cast<int>(az() % static_cast<uint64_t>(T));
            const uint8_t* fila = cod + static_cast<size_t>(n) * (K / 2);
            double ref = 0, absol = 0;
            for (int k = 0; k < B; ++k) {
                const int16_t* xb = xq + static_cast<size_t>(t) * K + 64 * k;
                int64_t s = 0;
                for (int i = 0; i < 32; ++i) s += (static_cast<int>(fila[32 * k + i] & 15) - 8) * xb[i] + (static_cast<int>(fila[32 * k + i] >> 4) - 8) * xb[i + 32];
                const double v = static_cast<double>(s) * (static_cast<double>(esc[static_cast<size_t>(n) * B + k]) * fx[static_cast<size_t>(t) * B + k]);
                ref += v, absol += std::fabs(v);
            }
            const double y = Y[static_cast<size_t>(t) * N + n];
            if (!std::isfinite(y) || std::fabs(y - ref) > 1e-5 * absol + 1e-30) {
                char b[200];
                std::snprintf(b, sizeof b, "la comprobación con la CPU no cuadró (fila %d, token %d: %.9g frente a %.9g)", n, t, y, ref);
                apagarse(b);
                return false;
            }
            ++comprobadas;
        }
        ++llamadas;
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        s += dt;
        rp.g += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() / T, ++rp.ng;  // sin la subida de la matriz (una vez)
        decidir(rp);
        return true;
    }
    void cpu_hecho(const uint8_t* cod, int T, double dt) {
        std::lock_guard<std::mutex> lk(mx);
        if (!g.activa) return;
        auto it = reparto.find(cod);
        if (it == reparto.end()) return;
        it->second.c += dt / T, ++it->second.nc;
        decidir(it->second);
    }
    void decidir(Reparto& rp) {  // con al menos 1 medida de cada lado y 4 de la GPU
        if (rp.nc < 1 || rp.ng < 4) return;
        if (rp.g / rp.ng >= 0.97 * (rp.c / rp.nc)) {
            rp.apagada_hasta = rp.n + 256, ++apagadas_por_lentas;
            rp.g = rp.c = 0, rp.ng = rp.nc = 0;
        }
    }
    // docs/129: «activa» sólo si la tarjeta trabaja de verdad. otra: la vía de los expertos (docs/120), 1 trabajando, 0 no; por_otra: qué dice
    std::string json(int otra, const std::string& por_otra) {
        std::lock_guard<std::mutex> lk(mx);
        std::string m = g.activa ? "encendida: lectura del mensaje (4 bits, 128 tokens o más)" : motivo;
        if (!por_otra.empty()) m = por_otra;
        for (char& c : m) if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 32) c = ' ';
        std::string n = g.activa ? g.info.nombre : nombre;
        for (char& c : n) if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 32) c = ' ';
        char b[1000];
        std::snprintf(b, sizeof b, "{\"disponible\":%s,\"activa\":%s,\"nombre\":\"%s\",\"motivo\":\"%s\",\"detalle\":\"%llu productos en la GPU (%.1f s, subir %.1f s), %llu por la CPU, %llu sondas, %llu veces apagada una matriz por lenta, %llu comprobaciones bien\"}",
                      nombre.empty() ? "false" : "true", g.activa || otra ? "true" : "false", n.c_str(), m.c_str(),
                      static_cast<unsigned long long>(llamadas), s, s_sub, static_cast<unsigned long long>(a_cpu), static_cast<unsigned long long>(sondas),
                      static_cast<unsigned long long>(apagadas_por_lentas), static_cast<unsigned long long>(comprobadas));
        return b;
    }
};
static GpuMotor g_gpu;

// docs/120: expertos en la tarjeta de video. «auto»: con memoria propia, se mide y sólo se queda si gana; «probar:MB»: lo mismo
// con memoria compartida; «forzar[:MB]»: siempre (para comprobar la cuenta).
static ng::piezas::ExpertosVideo g_video;
// docs/123: RAM elástica (lo que enseña /api/estado y lo que hace el servidor en reposo)
struct Elastica {
    ng::piezas::RamElastica R;
    int C = 0;
    long subidas = 0, bajadas = 0;
    double libre_mb = 0, otros_mb = -1, t = -1e18, s_peor = 0;
    std::function<void()> paso;  // mide y, si toca, cambia el tamaño; vacía si está apagada
};
static Elastica g_ela;
static void encender_video(qwen4::Modelo& Q, const std::string& modo) {
    if (modo.empty() || modo == "no") return;
    if (Q.bits_expertos != 4 || !Q.fuente_empaquetada) { std::printf("--gpu-expertos: sólo con los expertos de 4 bits; sigue el procesador\n"); return; }
    std::vector<float> sg;
    for (int l = 0; l < qwen4::CAPAS; ++l) {
        const auto s = q9::signos(q9::semilla(l, 1), qwen4::INTER);
        sg.insert(sg.end(), s.begin(), s.end());
    }
    std::wstring cache;
#ifdef _WIN32
    if (const wchar_t* d = _wgetenv(L"LOCALAPPDATA")) {
        cache = std::wstring(d) + L"\\Quetzal";
        CreateDirectoryW(cache.c_str(), nullptr);
        CreateDirectoryW((cache += L"\\sombreadores").c_str(), nullptr);
    }
#endif
    using V = ng::piezas::ExpertosVideo;
    const V::Modo mv = modo.rfind("forzar", 0) == 0 ? V::FORZAR : modo.rfind("probar", 0) == 0 ? V::PROBAR : V::AUTO;
    const size_t p = modo.find(':');
    const double t = ahora();
    if (g_video.encender(Q.niveles4, sg.data(), mv, p == std::string::npos ? 0 : std::atoi(modo.c_str() + p + 1), cache)) {
        Q.video_elegir = [](int l, const std::vector<int>& u, std::vector<int>& v) { g_video.elegir(l, u, v); };
        Q.video_empezar = [](int l, const float* x, const std::vector<int>& e, const float* w) { return g_video.empezar(l, x, e, w); };
        Q.video_terminar = [](float* y) { return g_video.terminar(y); };
        Q.video_visto = [](int l, int e, const uint8_t* r) { g_video.visto(l, e, r); };
        Q.video_cpu = [](int n, double s) { g_video.cpu(n, s); };
        std::printf("expertos en la tarjeta (docs/120, %s): %s, %.3f ms por capa + %.3f ms por experto, subir uno %.3f ms (encender %.1f s)\n", modo.c_str(), g_video.nombre.c_str(),
                    g_video.R.f * 1e3, g_video.R.g * 1e3, g_video.subida * 1e3, ahora() - t);
    } else
        std::printf("expertos en la tarjeta (docs/120): %s; sigue el procesador\n", g_video.motivo.c_str());
    std::fflush(stdout);
}

static int servir_quetzal(qwen4::Modelo& Q, const TokenizadorBPE& tk, const OpcVel& op) {
    using namespace quetzal;
    constexpr int FIN1 = qwen4::plantilla::FIN_TURNO, FIN2 = qwen4::plantilla::FIN_TEXTO;  // <|im_end|>, <|endoftext|>
    constexpr size_t CORTO = 48, TRAMO = 256;  // docs/69 (F94): 256 lee a 0,18–0,22 s/token; 512 ya no gana
    std::string sistema = "Eres Quetzal, un asistente de inteligencia artificial que funciona entero en este equipo, sin conexión a internet.";
    {
        std::ifstream f(op.sistema, std::ios::binary);
        if (f) {
            std::stringstream b;
            b << f.rdbuf();
            std::string t = b.str();
            if (t.size() >= 3 && static_cast<unsigned char>(t[0]) == 0xEF && static_cast<unsigned char>(t[1]) == 0xBB && static_cast<unsigned char>(t[2]) == 0xBF) t.erase(0, 3);
            while (!t.empty() && std::isspace(static_cast<unsigned char>(t.back()))) t.pop_back();
            if (!t.empty()) sistema = t;
        }
    }
    // el texto de un mensaje no puede abrir ni cerrar turnos: «<|» no llega como token especial
    auto limpio = [](std::string t) {
        for (size_t p = 0; (p = t.find("<|", p)) != std::string::npos; p += 3) t.replace(p, 2, "< |");
        return t;
    };
    // docs/68: lo que escribe el usuario (o devuelve una herramienta) tampoco puede fingir llamadas ni respuestas de
    // herramientas: <tool_call>, <tool_response> y <think> sólo llegan como tokens especiales desde el sistema y lo generado
    auto limpio_usuario = [&](std::string t) {
        t = limpio(std::move(t));
        for (const char* e : qwen4::plantilla::RESERVADAS)
            for (size_t p = 0; (p = t.find(e, p)) != std::string::npos; p += 2) t.insert(p + 1, " ");
        return t;
    };
    const auto ASIST = tk.codificar(qwen4::plantilla::ASISTENTE), CIERRE = tk.codificar(qwen4::plantilla::CIERRE);
    constexpr int FIN_LLAMADA = qwen4::plantilla::FIN_LLAMADA;  // </tool_call>: la interfaz ejecuta la herramienta y vuelve con la respuesta
    const auto ABRE_V = tk.codificar(qwen4::plantilla::LLAMADA);
    const int ABRE_LLAMADA = ABRE_V.size() == 1 ? ABRE_V[0] : -1;  // docs/96: el token especial <tool_call>
    std::mt19937_64 azar_motor{std::random_device{}()};  // docs/97: sólo con temperatura > 0
    struct Foto {
        qwen4::Estado E;
        std::vector<int> t;  // los tokens que ya pasaron por E
    };
    Foto actual, foto;  // foto: tras el mensaje del sistema (la última usada)
    std::deque<Foto> fotos;  // docs/68: las de otros sistemas; docs/69: y las del CORTE (la parte fija del sistema, sin la memoria); hasta 3
    std::deque<std::pair<std::string, std::vector<int>>> dichos;  // lo generado: texto → ids exactos (los últimos 64)
    std::vector<float> x;
    std::vector<double> lp;
    std::vector<int> mj;
    // docs/69: imágenes. En la conversación, los tokens de una imagen son ids NEGATIVOS (uno por imagen, de su huella):
    // así los prefijos y las fotos distinguen dos imágenes distintas. Al pasarlos se cambian por <|image_pad|> con las
    // incrustaciones de la torre y posiciones M-RoPE (tiempo, fila, columna).
    struct Vista {
        int gh = 0, gw = 0;
        std::vector<float> emb;
    };
    std::map<int, Vista> vistas;
    std::deque<int> orden_vistas;
    visual::Archivo torre;
    const bool con_vision = !op.visual.empty() && [&] {
        std::string e;
        if (torre.abrir(op.visual, e)) return true;
        std::printf("Quetzal: sin visión (%s)\n", e.c_str());
        return false;
    }();
    // docs/122: varios tokens por pasada (--mtp). La cabeza oye sólo lo que pasa por el estado de la plática; si pierde el hilo
    // (otra conversación, una imagen) empieza de nuevo: acierta menos un rato, pero el texto no depende de ella.
    std::unique_ptr<ng::piezas::BorradorMtp> mtp;
    ng::piezas::RitmoMtp ritmo;
    ritmo.siempre = op.mtp_siempre;
    bool mtp_oye = false;
    struct SinGancho {
        qwen4::Modelo& Q;
        ~SinGancho() { Q.al_final = nullptr; }
    } sin_gancho{Q};
    if (!op.mtp.empty()) {
        std::string e;
        mtp = std::make_unique<ng::piezas::BorradorMtp>();
        if (!op.contar_uso.empty()) e = "con --contar-uso no: contaría expertos de tokens que no se escriben";
        else if (Q.sombra || std::any_of(std::begin(Q.memoria), std::end(Q.memoria), [](int m) { return m != 0; })) e = "sólo con la memoria del modelo tal cual";
        if (!e.empty() || !mtp->abrir(op.mtp, &e)) {
            std::printf("Quetzal: un token por pasada (%s)\n", e.c_str());
            mtp.reset();
        } else {
            Q.al_final = [&](const std::vector<int>& v, const std::vector<float>& H) { if (mtp_oye) mtp->anotar(v, H); };
            std::printf("Quetzal: varios tokens por pasada con %s (docs/122)\n", op.mtp.c_str());
        }
    }
    auto pasar = [&](Foto& f, const std::vector<int>& v) {
        struct Oido {
            bool& o;
            ~Oido() { o = false; }
        } oido{mtp_oye};
        mtp_oye = &f == &actual && std::none_of(v.begin(), v.end(), [](int k) { return k < 0; });
        if (mtp && &f == &actual && !mtp_oye) mtp->reiniciar();
        size_t i = 0;
        while (i < v.size()) {
            size_t j = i;
            if (v[i] < 0) {
                while (j < v.size() && v[j] == v[i]) ++j;
                auto it = vistas.find(v[i]);
                if (it == vistas.end()) return false;
                const Vista& z = it->second;
                const int n = static_cast<int>(j - i);
                if (n != z.gh * z.gw) return false;  // una imagen se pasa entera
                const int base = static_cast<int>(f.t.size()) + f.E.desfase;
                std::vector<int> ids(static_cast<size_t>(n), qwen4::Modelo::IMAGEN), p3(static_cast<size_t>(3 * n));
                for (int k = 0; k < n; ++k) p3[3 * k] = base, p3[3 * k + 1] = base + k / z.gw, p3[3 * k + 2] = base + k % z.gw;
                if (!Q.adelante(f.E, ids, x, z.emb.data(), p3.data())) return false;
                f.E.desfase += std::max(z.gh, z.gw) - n;
                f.t.insert(f.t.end(), v.begin() + static_cast<long>(i), v.begin() + static_cast<long>(j));
                i = j;
                continue;
            }
            while (j < v.size() && v[j] >= 0) ++j;
            if (op.lectura_capas > 0 && j - i > CORTO) {  // docs/107: capa a capa, en bloques de hasta lectura_capas tokens
                for (size_t a = i; a < j; a += static_cast<size_t>(op.lectura_capas)) {
                    const std::vector<int> tr(v.begin() + static_cast<long>(a), v.begin() + static_cast<long>(std::min(j, a + static_cast<size_t>(op.lectura_capas))));
                    if (!Q.adelante_capas(f.E, tr, static_cast<int>(TRAMO), x)) return false;
                    f.t.insert(f.t.end(), tr.begin(), tr.end());
                }
                i = j;
                continue;
            }
            const size_t L = j - i, P = L <= CORTO ? static_cast<size_t>(std::max(1, op.paso_indicacion)) : TRAMO;
            for (size_t a = i; a < j; a += P) {
                const std::vector<int> tr(v.begin() + static_cast<long>(a), v.begin() + static_cast<long>(std::min(j, a + P)));
                if (!Q.adelante(f.E, tr, x)) return false;
                f.t.insert(f.t.end(), tr.begin(), tr.end());
            }
            i = j;
        }
        return true;
    };
    // docs/89: el aparcado. Un estado (Foto: qwen4::Estado + sus tokens) se escribe entero en un archivo del SSD y se lee
    // igual: mismos bits, sin recalcular nada. Formato propio «NGAP1»: cada vector con su longitud (u64) y sus bytes; al
    // final, FNV-1a de 64 bits por palabras de todo lo escrito (un archivo roto o a medias no se usa).
    namespace fsa = std::filesystem;
    struct Aparcado {
        std::vector<int> t;
        fsa::path archivo;
        size_t bytes = 0;
    };
    std::deque<Aparcado> aparcados;  // como mucho 2 (el más nuevo delante)
    uint64_t n_aparcados = 0;
    struct Suma {
        uint64_t h = 1469598103934665603ull;
        void mas(const void* p, size_t n) {
            const auto* b = static_cast<const unsigned char*>(p);
            size_t i = 0;
            for (; i + 8 <= n; i += 8) {
                uint64_t w;
                std::memcpy(&w, b + i, 8);
                h = (h ^ w) * 1099511628211ull;
            }
            for (; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        }
    };
    static const char MAGIA[8] = {'N', 'G', 'A', 'P', '2', 0, 0, 0};  // docs/100: v2 añade K8, V8, Ke, Ve (--kv8) y el grupo
    auto guardar_estado = [&](const Foto& f, const fsa::path& ar, size_t& bytes) {
        std::ofstream o(ar, std::ios::binary | std::ios::trunc);
        if (!o) return false;
        Suma s;
        bytes = 0;
        auto put = [&](const void* p, size_t n) { o.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)), s.mas(p, n), bytes += n; };
        auto put_n = [&](uint64_t n) { put(&n, 8); };
        auto vec = [&](const auto& v) {
            put_n(v.size());
            if (!v.empty()) put(v.data(), v.size() * sizeof(v[0]));
        };
        auto vv = [&](const auto& w) {
            put_n(w.size());
            for (const auto& v : w) vec(v);
        };
        o.write(MAGIA, 8);
        vec(f.t), vec(f.E.historia), put_n(static_cast<uint64_t>(static_cast<int64_t>(f.E.desfase)));
        vv(f.E.conv), vv(f.E.S), vv(f.E.K), vv(f.E.V), vec(f.E.ple_conv), vv(f.E.PI);
        for (int m = 0; m < 2; ++m) vv(f.E.S_sombra[m]), vv(f.E.PI_sombra[m]);
        vv(f.E.KC);
        put_n(static_cast<uint64_t>(ng::qwen4::kv8 ? ng::qwen4::kv8_grupo : 0));  // docs/100
        vv(f.E.K8), vv(f.E.V8), vv(f.E.Ke), vv(f.E.Ve);
        o.write(reinterpret_cast<const char*>(&s.h), 8);
        o.flush();
        return static_cast<bool>(o);
    };
    auto leer_estado = [&](Foto& f, const fsa::path& ar) {
        std::ifstream in(ar, std::ios::binary);
        char mg[8];
        if (!in.read(mg, 8) || std::memcmp(mg, MAGIA, 8) != 0) return false;
        Suma s;
        bool ok = true;
        auto get = [&](void* p, size_t n) {
            if (ok && !in.read(static_cast<char*>(p), static_cast<std::streamsize>(n))) ok = false;
            if (ok) s.mas(p, n);
        };
        auto get_n = [&]() {
            uint64_t n = 0;
            get(&n, 8);
            return n;
        };
        auto vec = [&](auto& v) {
            const uint64_t n = get_n();
            if (!ok || n > (uint64_t{1} << 31) / sizeof(v[0])) { ok = false; return; }
            v.resize(n);
            if (n) get(v.data(), n * sizeof(v[0]));
        };
        auto vv = [&](auto& w) {
            const uint64_t n = get_n();
            if (!ok || n > 4096) { ok = false; return; }
            w.resize(n);
            for (auto& v : w) vec(v);
        };
        vec(f.t), vec(f.E.historia);
        f.E.desfase = static_cast<int>(static_cast<int64_t>(get_n()));
        vv(f.E.conv), vv(f.E.S), vv(f.E.K), vv(f.E.V), vec(f.E.ple_conv), vv(f.E.PI);
        for (int m = 0; m < 2; ++m) vv(f.E.S_sombra[m]), vv(f.E.PI_sombra[m]);
        vv(f.E.KC);
        // docs/100: sólo se recupera lo aparcado con el mismo formato de K y V (float, o --kv8 con el mismo grupo)
        if (get_n() != static_cast<uint64_t>(ng::qwen4::kv8 ? ng::qwen4::kv8_grupo : 0)) ok = false;
        vv(f.E.K8), vv(f.E.V8), vv(f.E.Ke), vv(f.E.Ve);
        uint64_t h = 0;
        if (ok) ok = static_cast<bool>(in.read(reinterpret_cast<char*>(&h), 8)) && h == s.h;
        return ok;
    };
    if (!op.aparcar.empty()) {  // los restos de un motor anterior (sólo los suyos: aparcado_*.est)
        std::error_code ec;
        fsa::create_directories(op.aparcar, ec);
        for (const auto& e : fsa::directory_iterator(op.aparcar, ec))
            if (e.path().filename().string().rfind("aparcado_", 0) == 0 && e.path().extension() == ".est") fsa::remove(e.path(), ec);
        std::printf("Quetzal: aparcado en %s\n", op.aparcar.c_str());
    }
    auto aparcar_actual = [&]() {
        std::error_code ec;
        const double ta = ahora();
        const uint64_t estimado = (64ull << 20) + 41000ull * actual.t.size();
        const auto sp = fsa::space(op.aparcar, ec);
        if (ec || sp.available < 2 * estimado + (256ull << 20)) { std::printf("[aparcado: no hay sitio en %s] ", op.aparcar.c_str()); return; }
        Aparcado a;
        a.t = actual.t;
        a.archivo = fsa::path(op.aparcar) / ("aparcado_" + std::to_string(GetCurrentProcessId()) + "_" + std::to_string(++n_aparcados) + ".est");
        if (!guardar_estado(actual, a.archivo, a.bytes)) {
            fsa::remove(a.archivo, ec);
            std::printf("[aparcado: no se pudo escribir] ");
            return;
        }
        for (auto it = aparcados.begin(); it != aparcados.end();)
            if (it->t == a.t) fsa::remove(it->archivo, ec), it = aparcados.erase(it);
            else ++it;
        std::printf("[aparcado: %zu tokens, %.1f MB en %.2f s] ", a.t.size(), a.bytes / 1048576.0, ahora() - ta);
        aparcados.push_front(std::move(a));
        while (aparcados.size() > 2) fsa::remove(aparcados.back().archivo, ec), aparcados.pop_back();
    };
    auto de_base64 = [](const std::string& in, std::string& out) {
        static int8_t T64[256];
        static bool hecho = false;
        if (!hecho) {
            std::fill(std::begin(T64), std::end(T64), static_cast<int8_t>(-1));
            const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int k = 0; k < 64; ++k) T64[static_cast<unsigned char>(a[k])] = static_cast<int8_t>(k);
            hecho = true;
        }
        out.clear();
        out.reserve(in.size() * 3 / 4);
        uint32_t acc = 0;
        int bits = 0;
        for (unsigned char c : in) {
            if (c == '=' || c == '\n' || c == '\r') continue;
            if (T64[c] < 0) return false;
            acc = (acc << 6) | static_cast<uint32_t>(T64[c]), bits += 6;
            if (bits >= 8) bits -= 8, out += static_cast<char>((acc >> bits) & 0xFF);
        }
        return true;
    };
    // arranque: el sistema de siempre (calienta lo residente y deja una foto por si la interfaz manda el mismo)
    double a = ahora();
    actual.E.iniciar();
    if (!pasar(actual, tk.codificar(qwen4::plantilla::SISTEMA + limpio(sistema) + qwen4::plantilla::CIERRE))) { std::printf("Quetzal: fallo al pasar el sistema\n"); return 1; }
    if (op.calentar) Q.calentar_residentes();
    foto = actual;
    std::printf("Quetzal: sistema por defecto (%zu tokens, %s) pasado y lo residente cargado en %.1f s\n", actual.t.size(), op.sistema.c_str(), ahora() - a);
    // docs/106 (A3): huella de arranque. Un texto fijo en un estado aparte (no toca la plática ni la foto), pasado de una
    // vez, y 8 tokens voraces: FNV-1a de los bits de la última capa en cada paso y de los ids elegidos. Cambia si cambia el
    // cálculo del motor, el modelo, sus opciones o un parche. Antes de encender la GPU: con ella da lo mismo (contrato entero).
    std::string huella_arranque;
    g_video.pausa = op.huella_arranque;  // docs/120: la huella se calcula siempre en el procesador
    if (op.huella_arranque) {
        const double ah = ahora();
        qwen4::Estado EH;
        EH.iniciar();
        std::vector<int> ph = tk.codificar(std::string(qwen4::plantilla::USUARIO) + "Escribe los números del uno al cinco." + qwen4::plantilla::CIERRE);
        ph.insert(ph.end(), ASIST.begin(), ASIST.end());
        uint64_t h = 0xcbf29ce484222325ull;
        std::vector<int> sh;
        bool ok = Q.adelante(EH, ph, x);
        for (int k = 0; ok && k < 8; ++k) {
            const std::vector<float> u(x.end() - qwen4::D, x.end());
            huella(h, u);
            if (!(ok = Q.cabeza(u, 1, {}, lp, mj))) break;
            const int t = mj[0];
            sh.push_back(t);
            for (int b = 0; b < 4; ++b) h = (h ^ ((static_cast<uint32_t>(t) >> (8 * b)) & 0xFFu)) * 0x100000001b3ull;
            if (k + 1 < 8) ok = Q.adelante(EH, std::vector<int>{t}, x);
        }
        char hx[20];
        std::snprintf(hx, sizeof hx, "%016llx", static_cast<unsigned long long>(h));
        huella_arranque = ok ? hx : "fallo";
        std::string vis = tk.descodificar(sh);
        for (auto& ch : vis) if (ch == '\n' || ch == '\r') ch = ' ';
        std::printf("Quetzal: huella de arranque %s (%zu + %zu tokens: «%s», %.1f s)\n", huella_arranque.c_str(), ph.size(), sh.size(), vis.c_str(), ahora() - ah);
    }
    g_video.pausa = false;

    WSADATA w;
    if (WSAStartup(MAKEWORD(2, 2), &w)) { std::printf("Quetzal: WSAStartup falló\n"); return 1; }
    SOCKET L = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    BOOL excl = TRUE;
    setsockopt(L, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&excl), sizeof excl);
    sockaddr_in dir{};
    dir.sin_family = AF_INET, dir.sin_port = htons(static_cast<u_short>(op.puerto)), dir.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (L == INVALID_SOCKET || bind(L, reinterpret_cast<sockaddr*>(&dir), sizeof dir) || listen(L, 16)) {
        std::printf("Quetzal: no se pudo abrir 127.0.0.1:%d (¿ya está en marcha?)\n", op.puerto);
        return 1;
    }
    const std::string p = std::to_string(op.puerto);
    const std::set<std::string> hosts = {"127.0.0.1:" + p, "localhost:" + p}, origenes = {"http://127.0.0.1:" + p, "http://localhost:" + p};
    std::printf("\nMotor de Quetzal en http://127.0.0.1:%d/api/  (sólo este equipo; la página la sirve quetzal_web)\n", op.puerto);
    std::fflush(stdout);

    int peticiones = 0;
    double u_s = 0, u_s_ind = 0;
    int u_n = 0, u_ind = 0;
    int u_bucle = 0;  // docs/106 (A4): la última respuesta se cortó por un bucle de u_bucle tokens (0: no)
    int u_alf = 0, u_alf_sin = 0;  // docs/106 §15: tokens de la última respuesta cambiados por el alfabeto, y sin salida
    std::string u_fin = "-";  // docs/106 (A5): por qué terminó la última respuesta
    std::string u_origen = "-";
    // docs/71: metacognición, apagada salvo con --metacognicion <archivo.cal>
    ng::meta::EnMarcha mcog;
    ng::meta::EnMarcha::Resumen u_meta;
    // motor 116 (docs/108 §5): las dudas reales de la última respuesta (piezas/dudas.hpp): las palabras no firmes de menor
    // margen cuyo segundo se conoce, con la alternativa. Van en /api/estado ("dudas"); sólo con la metacognición encendida.
    std::string u_dudas;
    // motor 117 (docs/108 §10, --dudas-completar): la marca para volver del otro camino y lo que costó en la última respuesta
    qwen4::Marca marca_dudas;
    int u_dc_n = 0, u_dc_seguidas = 0, u_dc_pasadas = 0, u_dc_enteras = 0, u_dc_comprobadas = 0, u_dc_distintas = 0;
    double u_dc_s = 0;
    // motor 118 (docs/110 §8, --contar-uso): el uso de cada experto (masa Σ w² y veces), acumulado entre arranques en un
    // archivo propio: "NGUSO1", capas, expertos, tokens, masa (double) y veces (u64). Es lo que la herramienta «autofagia»
    // lee para decidir a qué expertos subirles la precisión. Se escribe aparte y se renombra, para no dejarlo a medias.
    struct CabUso {
        char magia[8] = {'N', 'G', 'U', 'S', 'O', '1', 0, 0};
        int32_t capas = qwen4::CAPAS, expertos = qwen4::EXPERTOS;
        uint64_t tokens = 0;
    };
    auto guardar_uso = [&]() {
        if (op.contar_uso.empty() || Q.uso_masa.empty()) return;
        const std::string tmp = op.contar_uso + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return;
        CabUso cu;
        cu.tokens = Q.uso_tokens;
        const bool bien = std::fwrite(&cu, sizeof cu, 1, f) == 1 && std::fwrite(Q.uso_masa.data(), sizeof(double), Q.uso_masa.size(), f) == Q.uso_masa.size() &&
                          std::fwrite(Q.uso_veces.data(), sizeof(uint64_t), Q.uso_veces.size(), f) == Q.uso_veces.size();
        if (std::fclose(f) == 0 && bien) MoveFileExA(tmp.c_str(), op.contar_uso.c_str(), MOVEFILE_REPLACE_EXISTING);
    };
    if (!op.contar_uso.empty()) {
        const size_t n = static_cast<size_t>(qwen4::CAPAS) * qwen4::EXPERTOS;
        Q.uso_masa.assign(n, 0.0), Q.uso_veces.assign(n, 0), Q.uso_tokens = 0;
        bool seguido = false;
        if (std::FILE* f = std::fopen(op.contar_uso.c_str(), "rb")) {
            CabUso cu, ref;
            std::vector<double> m(n);
            std::vector<uint64_t> v(n);
            if (std::fread(&cu, sizeof cu, 1, f) == 1 && std::memcmp(cu.magia, ref.magia, 8) == 0 && cu.capas == qwen4::CAPAS && cu.expertos == qwen4::EXPERTOS &&
                std::fread(m.data(), sizeof(double), n, f) == n && std::fread(v.data(), sizeof(uint64_t), n, f) == n)
                Q.uso_masa = std::move(m), Q.uso_veces = std::move(v), Q.uso_tokens = cu.tokens, seguido = true;
            std::fclose(f);
        }
        std::printf("uso de los expertos (docs/110 §8): se cuenta en %s%s\n", op.contar_uso.c_str(),
                    seguido ? (", siguiendo desde " + std::to_string(Q.uso_tokens) + " tokens").c_str() : " (archivo nuevo)");
    }
    if (!op.metacognicion.empty()) {
        ng::meta::Calibracion cal;
        if (ng::meta::leer_calibracion(op.metacognicion, cal) && mcog.encender(cal))
            std::printf("metacognición ENCENDIDA (docs/71): σ₀ = %.4f nats, margen firme ≥ %.3f nats (desacuerdo certificado ≤ %.2f), de %s\n", cal.sigma0, cal.lambda, cal.eps, cal.origen.c_str());
        else
            std::printf("--metacognicion: %s no es una calibración válida; sigue apagada\n", op.metacognicion.c_str());
        std::fflush(stdout);
    }
    // docs/97: la GPU, apagada salvo con --gpu si (el nombre de la tarjeta se informa siempre, para el interruptor)
    g_gpu.nombre = GpuMotor::tarjeta_fisica();
#ifdef _WIN32
    if (g_gpu.nombre.empty()) g_gpu.motivo = "no hay tarjeta gráfica física";
#else
    g_gpu.motivo = "la vía de GPU (D3D11) sólo existe en Windows";  // docs/116
#endif
    // docs/129: con los pesos de ahora (5 y 8 bits en lo lineal) esta vía no tiene ninguna matriz que hacer: antes se encendía,
    // la página decía «activa» y la tarjeta no hacía nada
    const bool gpu_lectura = !Q.denso_directo && Q.lineal4 && std::any_of(Q.lineal4->ts.begin(), Q.lineal4->ts.end(), [](const auto& x) { return x.bits == 4; });
    if (op.gpu && !g_gpu.nombre.empty() && !gpu_lectura) {
        g_gpu.motivo = "el procesador hace todo el cálculo";
        std::printf("--gpu si: estos pesos no tienen matrices de 4 bits para la lectura en la tarjeta; quedan los expertos (docs/120)\n"), std::fflush(stdout);
    } else if (op.gpu && !g_gpu.nombre.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!g_gpu.g.encender()) g_gpu.motivo = "no se pudo encender: " + g_gpu.g.error;
        else {
            // compilar ya el sombreador de la lectura del mensaje (fxc tarda segundos): una matriz de juguete, T = 256
            std::vector<uint8_t> cod(64 * 32, 0x88);
            std::vector<float> e(64, 1.f), fx(256, 1.f), y(256 * 64);
            std::vector<int16_t> xq(256 * 64, 1);
            ng::piezas::MatrizQ4 M;
            M.N = 64, M.K = 64, M.cod = cod.data();
            const int a = g_gpu.g.subir(M, e.data());
            if (a < 0 || !g_gpu.g.producto_y(a, xq.data(), fx.data(), 256, y.data()) || y[0] != 0.f) g_gpu.apagarse("la prueba al encender falló: " + g_gpu.g.error);
            else {
                Q.acelerador_q4 = [](const uint8_t* c, const float* es, int N, int K, const int16_t* x, const float* f, int T, float* Y) { return g_gpu.producto(c, es, N, K, x, f, T, Y); };
                Q.acelerador_cpu = [](const uint8_t* c, int T, double s) { g_gpu.cpu_hecho(c, T, s); };
                std::printf("GPU ENCENDIDA (docs/97): %s; matrices de 4 bits con %d tokens o más (%.1f s)\n", g_gpu.g.info.nombre.c_str(), Q.acelerador_min_t,
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        if (!g_gpu.g.activa) std::printf("--gpu si: %s; sigue la CPU\n", g_gpu.motivo.c_str());
        std::fflush(stdout);
    } else if (!g_gpu.nombre.empty()) g_gpu.motivo = "apagada";
    // docs/72: alineación en caliente, apagada salvo con --alineacion <archivo de reglas>
    ng::alin::Controlador alin;
    bool alin_activa = false;
    ng::piezas::Arbol alin_reg;  // constancia: una hoja por intervención (piezas/registro.hpp)
    struct AlinUlt { int interv = 0, no_aplicadas = 0, completas = 0, discrepancias = 0; double nats = 0; } u_alin;
    long alin_respuestas = 0;
    // docs/104 §8.7: constancia del veto, como la de la alineación. Cada token que el veto cambia es una hoja; los
    // apuntes de la última respuesta salen en /api/estado y la interfaz los guarda con el mensaje (auditable después).
    ng::piezas::Arbol veto_reg;
    std::vector<std::string> veto_apuntes;  // los de la última respuesta
    bool veto_ultima = false;               // la última petición traía veto
    long veto_respuestas = 0;
    auto apunte_veto = [&](const std::string& s) {
        const std::string a = "respuesta " + std::to_string(veto_respuestas) + ", " + s;
        veto_reg.agregar(a.data(), a.size());
        if (veto_apuntes.size() < 64) veto_apuntes.push_back(a);
        std::printf("[veto] %s\n", a.c_str());
    };
    if (!op.alineacion.empty()) {
        ng::alin::ArchivoReglas A;
        std::string err;
        if (!ng::alin::leer_reglas(op.alineacion, A, err)) std::printf("--alineacion: %s; sigue apagada\n", err.c_str());
        else if (A.hay_duras()) std::printf("--alineacion: %s trae reglas duras y el servidor sólo admite preferencias con tope; sigue apagada\n", op.alineacion.c_str());
        else if (A.tope_efectivo() < 0) std::printf("--alineacion: %s no da el tope (sigma0 y eta, o tope); sigue apagada\n", op.alineacion.c_str());
        else {
            std::vector<int> cuantos;
            const double a0 = ahora();
            alin = ng::alin::montar(A, qwen4::VOCAB, [&](int id) { return tk.descodificar(id); }, &cuantos);
            alin_activa = true;
            std::printf("alineación en caliente ENCENDIDA (docs/72): %zu preferencia(s) de %s; tope %.3f nats por token, presupuesto %.3g nats por respuesta (montada en %.2f s)\n", alin.reglas.size(),
                        op.alineacion.c_str(), alin.tope_token, alin.presupuesto, ahora() - a0);
            for (size_t i = 0; i < alin.reglas.size(); ++i) std::printf("  «%s»: %d tokens del vocabulario\n", alin.reglas[i].nombre.c_str(), cuantos[i]);
        }
        std::fflush(stdout);
    }
    for (;;) {
        if (g_ela.paso) {  // docs/123: en reposo también se devuelve la RAM que otro programa necesite
            fd_set fs;
            FD_ZERO(&fs);
            FD_SET(L, &fs);
            timeval tv{1, 0};
            if (select(static_cast<int>(L) + 1, &fs, nullptr, nullptr, &tv) <= 0) { g_ela.paso(); continue; }
        }
        SOCKET c = accept(L, nullptr, nullptr);
        if (c == INVALID_SOCKET) continue;
        ng::espera_socket(c, SO_RCVTIMEO, 15000);
        ng::espera_socket(c, SO_SNDTIMEO, 60000);  // docs/130: quien deja de leer no para el motor para siempre
        BOOL nd = TRUE;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nd), sizeof nd);
        const Peticion pt = leer(c);
        auto cerrar = [&] { shutdown(c, SD_BOTH), closesocket(c); };
        if (pt.error) { responder(c, pt.error, "text/plain; charset=utf-8", "petición mala\n"), cerrar(); continue; }
        if (!hosts.count(pt.host) || (!pt.origen.empty() && !origenes.count(pt.origen))) {
            responder(c, 403, "text/plain; charset=utf-8", "sólo desde este equipo\n"), cerrar();
            continue;
        }
        if (pt.metodo == "GET" && pt.ruta == "/api/estado") {
            char b[2400], mc[200] = "null";  // docs/71: "metacognicion" es null si está apagada o la última respuesta no dio márgenes
            if (mcog.activa && u_meta.tokens > 0)
                std::snprintf(mc, sizeof mc, "{\"tokens\":%d,\"confianza_media\":%.4f,\"confianza_minima\":%.4f,\"firmes\":%.4f}", u_meta.tokens, u_meta.media, u_meta.minima, u_meta.firmes);
            char al[320] = "null";  // docs/72: "alineacion" es null si está apagada; si no, lo de la última respuesta y la raíz de la constancia
            if (alin_activa)
                std::snprintf(al, sizeof al, "{\"intervenciones\":%d,\"nats\":%.4f,\"no_aplicadas\":%d,\"pasadas_completas\":%d,\"discrepancias\":%d,\"apuntes\":%zu,\"raiz\":\"%s\"}", u_alin.interv,
                              u_alin.nats, u_alin.no_aplicadas, u_alin.completas, u_alin.discrepancias, alin_reg.tam(), alin_reg.tam() ? ng::piezas::hex(alin_reg.raiz()).c_str() : "");
            std::string gm;  // docs/129: lo que hace la tarjeta con los expertos
            const bool gx = g_video.estado == ng::piezas::ExpertosVideo::ACTIVA;
            if (gx) gm = "encendida: hace parte de los expertos";
            else if (g_video.estado == ng::piezas::ExpertosVideo::MIDIENDO) gm = "midiendo si la tarjeta gana al procesador (escribe algo)";
            else if (op.gpu && !g_gpu.g.activa && !g_gpu.nombre.empty() && !op.gpu_expertos.empty()) gm = "no se usa: " + g_video.motivo;
            std::snprintf(b, sizeof b,
                          "{\"nombre\":\"Quetzal\",\"vision\":%s,\"peticiones\":%d,\"contexto\":%zu,\"contexto_max\":%d,\"max_respuesta\":%d,\"foto_sistema\":%zu,\"aparcados\":%zu,"
                          "\"ultima\":{\"tokens\":%d,\"s\":%.2f,\"s_por_token\":%.3f,\"tokens_indicacion\":%d,\"s_indicacion\":%.2f,\"desde\":\"%s\"},\"metacognicion\":%s,\"alineacion\":%s,\"gpu\":%s}",
                          con_vision ? "true" : "false", peticiones, actual.t.size(), op.max_contexto, op.max_respuesta, foto.t.size(), aparcados.size(), u_n, u_s, u_n ? (u_s - u_s_ind) / u_n : 0.0, u_ind, u_s_ind,
                          u_origen.c_str(), mc, al, g_gpu.json(gx, gm).c_str());
            std::string sb = b;
            if (!op.gpu_expertos.empty()) {  // docs/120
                std::string m = g_video.motivo;
                std::replace_if(m.begin(), m.end(), [](unsigned char c) { return c == '"' || c == '\\' || c < 32; }, ' ');
                sb.pop_back(), sb += ",\"expertos_tarjeta\":{\"estado\":\"" + m + "\",\"hechos\":" + std::to_string(g_video.en_tarjeta) + "}}";
            }
            if (g_ela.paso) {  // docs/123
                char be[300];
                std::snprintf(be, sizeof be, ",\"ram_elastica\":{\"expertos_por_capa\":%d,\"mb\":%.0f,\"libre_mb\":%.0f,\"otros_mb\":%.0f,\"suelo_mb\":%.0f,\"subidas\":%ld,\"bajadas\":%ld,\"peor_ms\":%.1f}}", g_ela.C,
                              g_ela.C * g_ela.R.p_mb, g_ela.libre_mb, g_ela.otros_mb, g_ela.R.suelo_mb, g_ela.subidas, g_ela.bajadas, g_ela.s_peor * 1e3);
                sb.pop_back(), sb += be;
            }
            if (!huella_arranque.empty()) sb.pop_back(), sb += ",\"huella_arranque\":\"" + huella_arranque + "\"}";  // docs/106 (A3)
            if (mtp) {  // docs/122
                char bm[200];
                std::snprintf(bm, sizeof bm, ",\"varios_tokens\":{\"propuestos\":%llu,\"aciertos\":%llu,\"dobles\":%llu,\"ganancia\":%.3f}}", static_cast<unsigned long long>(ritmo.propuestos),
                              static_cast<unsigned long long>(ritmo.acertados), static_cast<unsigned long long>(ritmo.pasados), ritmo.ganancia());
                sb.pop_back(), sb += bm;
            }
            if (op.cortar_bucles) sb.pop_back(), sb += ",\"bucle\":" + std::to_string(u_bucle) + "}";                // docs/106 (A4)
            if (op.alfabeto_contexto)                                                                                 // docs/106 §15
                sb.pop_back(), sb += ",\"alfabeto\":{\"cambios\":" + std::to_string(u_alf) + ",\"sin_salida\":" + std::to_string(u_alf_sin) + "}}";
            sb.pop_back(), sb += ",\"fin\":\"" + u_fin + "\"}";                                                        // docs/106 (A5)
            if (mcog.activa) sb.pop_back(), sb += ",\"dudas\":[" + u_dudas + "]}";                                    // motor 116 (docs/108 §5)
            if (mcog.activa && (op.dudas_completar > 0 || u_dc_n > 0)) {  // motor 117 (docs/108 §10): lo que costó completar las otras palabras
                char dc[240];
                std::snprintf(dc, sizeof dc, ",\"dudas_completar\":{\"n\":%d,\"seguidas\":%d,\"pasadas\":%d,\"enteras\":%d,\"s\":%.2f,\"comprobadas\":%d,\"distintas\":%d}}", u_dc_n, u_dc_seguidas,
                              u_dc_pasadas, u_dc_enteras, u_dc_s, u_dc_comprobadas, u_dc_distintas);
                sb.pop_back(), sb += dc;
            }
            if (Q.experto8 || !Q.uso_masa.empty()) {  // motor 118 (docs/110 §8): expertos promovidos y contador de uso
                char pm[200];
                std::snprintf(pm, sizeof pm, ",\"promovidos\":{\"activo\":%s,\"usos8\":%llu,\"usos4\":%llu,\"tokens_contados\":%llu}}", Q.experto8 ? "true" : "false",
                              static_cast<unsigned long long>(Q.usos8), static_cast<unsigned long long>(Q.usos4), static_cast<unsigned long long>(Q.uso_tokens));
                sb.pop_back(), sb += pm;
            }
            if (veto_reg.tam() || veto_ultima) {  // docs/104 §8.7: "veto" sólo si alguna vez llegó uno (si no, la respuesta es la de siempre)
                std::string ap;
                for (const auto& a : veto_apuntes) ap += (ap.empty() ? "" : ",") + texto_json(a);
                sb.pop_back();
                sb += ",\"veto\":{\"ultima\":" + std::string(veto_ultima ? "true" : "false") + ",\"cambios\":" + std::to_string(veto_apuntes.size()) + ",\"apuntes\":[" + ap +
                      "],\"total\":" + std::to_string(veto_reg.tam()) + ",\"raiz\":\"" + (veto_reg.tam() ? ng::piezas::hex(veto_reg.raiz()) : std::string()) + "\"}}";
            }
            responder(c, 200, "application/json; charset=utf-8", sb);
        } else if (pt.metodo == "POST" && pt.ruta == "/api/completar") {
            json::Valor v;
            const bool leido = json::leer(pt.cuerpo, v) && v.es_objeto();
            const json::Valor* vms = leido ? v["mensajes"] : nullptr;
            const json::Valor* vm = leido ? v["max"] : nullptr;
            if (!vms || !vms->es_lista() || vms->lista.empty()) { responder(c, 400, "text/plain; charset=utf-8", "faltan los mensajes\n"), cerrar(); continue; }
            const int maxr = std::clamp(vm ? static_cast<int>(vm->entero(op.max_respuesta)) : op.max_respuesta, 0, op.max_respuesta);
            // docs/97: temperatura (0 = el más probable, como siempre: mismos bits). Con > 0 se muestrea entre los 20 más
            // probables de TODO el vocabulario (pasada completa de lm_head, ≈ +0,1 s/token) con top-p 0,8, lo que recomienda
            // Qwen para responder sin pensar. "semilla" opcional, para repetir una respuesta.
            const json::Valor* vt = leido ? v["temperatura"] : nullptr;
            const double temperatura = vt && vt->es_numero() && std::isfinite(vt->num) ? std::clamp(vt->num, 0.0, 2.0) : 0.0;
            if (const json::Valor* vs = leido ? v["semilla"] : nullptr; vs && vs->es_numero()) azar_motor.seed(static_cast<uint64_t>(vs->entero(0)));
            // docs/106 (A5): "continuar":1 con el último mensaje del asistente: sigue ESA respuesta (sin cerrarla ni abrir otra).
            // Con sus ids exactos (dichos) da los mismos tokens que una sola respuesta más larga.
            const json::Valor* vcont = leido ? v["continuar"] : nullptr;
            const bool continuar = vcont && vcont->es_numero() && vcont->entero(0) != 0 && maxr > 0;
            // motor 117 (docs/108 §10): "dudas_completar": N cambia --dudas-completar sólo en esta petición (para comparar la
            // misma respuesta con y sin seguir los otros caminos: deben salir los mismos tokens)
            const json::Valor* vdc = leido ? v["dudas_completar"] : nullptr;
            const int dc_n = !mcog.activa ? 0 : std::clamp(vdc && vdc->es_numero() ? static_cast<int>(vdc->entero(op.dudas_completar)) : op.dudas_completar, 0, 5);
            // motor 115 (docs/108): "puntuar": ["texto", …] (hasta 16). En vez de generar, devuelve en JSON log p de cada
            // texto como respuesta del asistente a esta conversación (suma de log p de sus tokens, con la pasada completa de
            // lm_head: exacto). Cada candidata se puntúa sobre una copia del estado: el estado de la plática no cambia.
            std::vector<std::string> puntuar;
            if (const json::Valor* vp = leido ? v["puntuar"] : nullptr; vp && vp->es_lista())
                for (const json::Valor& e : vp->lista)
                    if (e.es_cadena() && !e.texto.empty() && puntuar.size() < 16) puntuar.push_back(e.texto);
            const bool puntuando = !puntuar.empty() && !continuar;
            const bool genera = maxr > 0 || puntuando;  // la conversación termina con el turno del asistente abierto
            std::string cont_texto;     // lo ya dicho de la respuesta que se continúa
            std::vector<int> cont_ids;  // y sus ids
            int muestreados = 0;
            // docs/96 (C3): las firmas de los conectores que la interfaz ofrece en esta petición. Sin ellas no cambia nada.
            namespace ll = ng::piezas::llamadas;
            std::vector<ll::Firma> firmas;
            if (const json::Valor* vl = leido ? v["llamadas"] : nullptr; vl && vl->es_lista())
                for (const json::Valor& f : vl->lista) {
                    ll::Firma F;
                    if (const json::Valor* n = f["nombre"]; n && n->es_cadena()) F.nombre = n->texto;
                    if (const json::Valor* ps = f["params"]; ps && ps->es_lista())
                        for (const json::Valor& p : ps->lista) {
                            ll::Param P;
                            if (const json::Valor* n = p["nombre"]; n && n->es_cadena()) P.nombre = n->texto;
                            const json::Valor* tp = p["tipo"];
                            const std::string ts = tp && tp->es_cadena() ? tp->texto : "cadena";
                            P.tipo = ts == "entero" ? ll::Tipo::entero : ts == "numero" ? ll::Tipo::numero : ts == "booleano" ? ll::Tipo::booleano : ll::Tipo::cadena;
                            P.requerido = p["requerido"] && p["requerido"]->entero(0) != 0;
                            if (p["max_bytes"]) P.max_bytes = static_cast<size_t>(std::clamp<long long>(p["max_bytes"]->entero(65536), 1, 65536));
                            if (const json::Valor* vs = p["valores"]; vs && vs->es_lista())
                                for (const json::Valor& x : vs->lista)
                                    if (x.es_cadena()) P.valores.push_back(x.texto);
                            // docs/104 §8.5 (1): sin oráculo con ese nombre no se restringe (llamadas.hpp)
                            if (const json::Valor* gr = p["gramatica"]; gr && gr->es_cadena()) P.gramatica = gr->texto;
                            if (!P.nombre.empty()) F.params.push_back(std::move(P));
                        }
                    if (F.nombre.find('.') != std::string::npos) firmas.push_back(std::move(F));
                }
            // docs/104 §8.5 (3): el veto de la interfaz para este paso (sin él no cambia nada: misma huella)
            ll::Veto veto;
            if (const json::Valor* vv = leido ? v["veto"] : nullptr; vv && vv->es_objeto()) {
                auto lista = [&](const char* clave, std::vector<std::string>& sal) {
                    if (const json::Valor* l = (*vv)[clave]; l && l->es_lista())
                        for (const json::Valor& x : l->lista)
                            if (x.es_cadena()) sal.push_back(x.texto);
                };
                lista("validos", veto.validos), lista("nombres", veto.nombres), lista("llamadas", veto.llamadas);
                veto.sin_llamadas = (*vv)["sin_llamadas"] && (*vv)["sin_llamadas"]->entero(0) != 0;
                // docs/104 §8.16 (motor 105): «repetir = contestar»; sin el campo (interfaz 98 o anterior), como el 104
                if (const json::Valor* rr = (*vv)["repetidas"]; rr && rr->es_cadena()) veto.repetidas_contestar = rr->texto == "contestar";
                // docs/106 §11 (motor 108): las rechazadas y qué hace la interfaz con una rechazada repetida (sólo la constancia)
                lista("rechazadas", veto.rechazadas);
                if (const json::Valor* ro = (*vv)["rechazada_repetida"]; ro && ro->es_cadena()) veto.rechazada_otra = ro->texto == "otra";
            }
            // la conversación en tokens; fin_sis = tokens del primer mensaje si es del sistema
            std::vector<int> T;
            ng::piezas::alfabeto::Permitidos alf_perm;  // docs/106 §15 (--alfabeto contexto): lo que sale en los mensajes que no son del asistente
            size_t fin_sis = 0, fin_corte = 0;  // docs/69: fin_corte = tokens de la parte fija del sistema («corte» en bytes)
            bool bien = true;
            std::string error_imagen;
            std::set<int> usadas;  // las imágenes de esta petición (no se echan de la caché)
            for (size_t i = 0; i < vms->lista.size() && bien; ++i) {
                const json::Valor& m = vms->lista[i];
                const json::Valor* r = m["rol"];
                const json::Valor* t = m["texto"];
                if (!r || !t || !r->es_cadena() || !t->es_cadena()) { bien = false; break; }
                if (op.alfabeto_contexto && r->texto != "assistant") alf_perm.anadir(t->texto);  // docs/106 §15: escrituras del contexto
                std::vector<int> s;
                const json::Valor* vc = r->texto == "system" && i == 0 ? m["corte"] : nullptr;
                size_t corte = vc ? static_cast<size_t>(std::max<long long>(0, static_cast<long long>(vc->entero(0)))) : 0;
                if (corte > 0 && corte < t->texto.size()) {
                    // docs/69: la parte fija y la que cambia (la memoria) se tokenizan aparte: el corte cae en una frontera de tokens
                    while (corte > 0 && (static_cast<unsigned char>(t->texto[corte]) & 0xC0) == 0x80) --corte;
                    s = tk.codificar(qwen4::plantilla::SISTEMA + limpio(t->texto.substr(0, corte)));
                    fin_corte = s.size();
                    const auto s2 = tk.codificar(limpio(t->texto.substr(corte)) + qwen4::plantilla::CIERRE);
                    s.insert(s.end(), s2.begin(), s2.end());
                } else if (r->texto == "system") s = tk.codificar(qwen4::plantilla::SISTEMA + limpio(t->texto) + qwen4::plantilla::CIERRE);
                else if (r->texto == "user" && m["imagenes"] && m["imagenes"]->es_lista() && !m["imagenes"]->lista.empty()) {
                    // docs/69: <|im_start|>user\n<|vision_start|><|image_pad|>×n<|vision_end|>…texto<|im_end|>\n (como la plantilla)
                    if (!con_vision) { error_imagen = "este motor no tiene torre visual (--visual)"; bien = false; break; }
                    s = tk.codificar(qwen4::plantilla::USUARIO);
                    for (const json::Valor& im : m["imagenes"]->lista) {
                        const int W = im["ancho"] ? static_cast<int>(im["ancho"]->entero(0)) : 0, H = im["alto"] ? static_cast<int>(im["alto"]->entero(0)) : 0;
                        std::string rgb;
                        if (W <= 0 || H <= 0 || W % 32 || H % 32 || static_cast<long long>(W) * H > (1 << 20) || !im["rgb"] || !de_base64(im["rgb"]->texto, rgb) ||
                            rgb.size() != static_cast<size_t>(W) * H * 3) { error_imagen = "imagen mal formada (RGB de 8 bits, lados múltiplos de 32)"; bien = false; break; }
                        uint64_t hsh = 1469598103934665603ull;
                        for (unsigned char ch : rgb) hsh = (hsh ^ ch) * 1099511628211ull;
                        hsh = (hsh ^ static_cast<uint64_t>(W)) * 1099511628211ull, hsh = (hsh ^ static_cast<uint64_t>(H)) * 1099511628211ull;
                        const int clave = -1 - static_cast<int>(hsh & 0x3FFFFFFF);
                        usadas.insert(clave);
                        if (!vistas.count(clave)) {
                            Vista z;
                            std::string e;
                            visual::Medida mv;
                            const double tv = ahora();
                            if (!visual::codificar(torre, reinterpret_cast<const uint8_t*>(rgb.data()), W, H, z.emb, z.gh, z.gw, e, 8, &mv)) {
                                error_imagen = "torre visual: " + e;
                                bien = false;
                                break;
                            }
                            std::printf("[imagen %d×%d px → %d tokens en %.1f s] ", W, H, z.gh * z.gw, ahora() - tv);
                            vistas[clave] = std::move(z), orden_vistas.push_back(clave);
                        }
                        const Vista& z = vistas[clave];
                        s.push_back(qwen4::plantilla::VISION_ABRE);  // <|vision_start|>
                        s.insert(s.end(), static_cast<size_t>(z.gh * z.gw), clave);
                        s.push_back(qwen4::plantilla::VISION_CIERRA);  // <|vision_end|>
                    }
                    if (!bien) break;
                    const auto s2 = tk.codificar(limpio_usuario(t->texto) + qwen4::plantilla::CIERRE);
                    s.insert(s.end(), s2.begin(), s2.end());
                } else if (r->texto == "user") s = tk.codificar(qwen4::plantilla::USUARIO + limpio_usuario(t->texto) + qwen4::plantilla::CIERRE);
                else if (r->texto == "tool") {
                    // como la plantilla oficial: las respuestas seguidas van en un solo turno del usuario
                    const json::Valor* ant = i ? vms->lista[i - 1]["rol"] : nullptr;
                    const json::Valor* sig = i + 1 < vms->lista.size() ? vms->lista[i + 1]["rol"] : nullptr;
                    const bool abre = !(ant && ant->es_cadena() && ant->texto == "tool"), cierra = !(sig && sig->es_cadena() && sig->texto == "tool");
                    s = tk.codificar(std::string(abre ? qwen4::plantilla::USUARIO_SIN_SALTO : "") + qwen4::plantilla::RESPUESTA_ABRE + limpio_usuario(t->texto) + qwen4::plantilla::RESPUESTA_CIERRA +
                                     (cierra ? qwen4::plantilla::CIERRE : ""));
                } else if (r->texto == "assistant") {
                    s = ASIST;
                    const std::vector<int>* ex = nullptr;
                    for (const auto& [txt, ids] : dichos)
                        if (txt == t->texto) ex = &ids;
                    const std::vector<int> re = ex ? std::vector<int>{} : tk.codificar(limpio(t->texto));
                    const std::vector<int>& cuerpo = ex ? *ex : re;
                    s.insert(s.end(), cuerpo.begin(), cuerpo.end());
                    if (continuar && i + 1 == vms->lista.size()) cont_texto = t->texto, cont_ids = cuerpo;  // docs/106 (A5): abierta
                    else s.insert(s.end(), CIERRE.begin(), CIERRE.end());
                } else { bien = false; break; }
                T.insert(T.end(), s.begin(), s.end());
                if (i == 0 && r->texto == "system") fin_sis = T.size();
            }
            if (!bien) {
                responder(c, 400, "text/plain; charset=utf-8", error_imagen.empty() ? "mensaje mal formado (rol system/user/assistant/tool y texto)\n" : error_imagen + "\n"), cerrar();
                continue;
            }
            // docs/69: como mucho 16 imágenes en la caché (≈ 1,5 MB cada una); las de esta petición se quedan
            for (size_t k = 0; vistas.size() > 16 && k < orden_vistas.size();)
                if (!usadas.count(orden_vistas[k])) vistas.erase(orden_vistas[k]), orden_vistas.erase(orden_vistas.begin() + static_cast<long>(k));
                else ++k;
            const json::Valor* rol_ult = vms->lista.back()["rol"];
            if (continuar && !(rol_ult && rol_ult->es_cadena() && rol_ult->texto == "assistant")) {
                responder(c, 400, "text/plain; charset=utf-8", "continuar: el último mensaje debe ser del asistente\n"), cerrar();
                continue;
            }
            if (genera && !continuar) T.insert(T.end(), ASIST.begin(), ASIST.end());
            if (T.size() + static_cast<size_t>(maxr) > static_cast<size_t>(op.max_contexto)) {
                responder(c, 413, "text/plain; charset=utf-8", "la conversación no cabe en " + std::to_string(op.max_contexto) + " tokens\n"), cerrar();
                continue;
            }
            // de dónde se parte: el estado actual, la foto del sistema o cero (siempre con algo por pasar si hay que generar)
            auto prefijo = [&](const std::vector<int>& p_) { return p_.size() <= T.size() && (p_.size() < T.size() || !genera) && std::equal(p_.begin(), p_.end(), T.begin()); };
            const double t0 = ahora();
            bool fallo = false;
            const char* origen;
            // docs/68: la foto de otro sistema (con o sin herramientas) se rescata de «fotos»; la que se deja pasa allí.
            // docs/69: en «fotos» también están las del corte (sin la memoria): si la memoria cambió, se parte de la más larga
            // que sirva y sólo se pasa la memoria (antes, el sistema entero: ≈ 130 s; con el agente, ≈ 5 min)
            auto mejor = [&]() {
                int k = -1;
                size_t largo = 0;
                for (size_t j = 0; j < fotos.size(); ++j)
                    if (!fotos[j].t.empty() && fotos[j].t.size() > largo && prefijo(fotos[j].t)) k = static_cast<int>(j), largo = fotos[j].t.size();
                return k;
            };
            auto guardar_foto = [&](Foto f) {
                for (const auto& g : fotos)
                    if (g.t == f.t) return;
                fotos.push_front(std::move(f));
                while (fotos.size() > 3) fotos.pop_back();
            };
            // docs/89: «aparcar»: el estado que se va a dejar (una conversación más larga que la foto) se guarda en el SSD;
            // y si la conversación empieza por un estado aparcado más largo que cualquier foto que sirva, se parte de él
            if (mtp && (actual.t.empty() || !prefijo(actual.t))) mtp->reiniciar();  // docs/122: otra conversación
            const bool pide_aparcar = !op.aparcar.empty() && v["aparcar"] && v["aparcar"]->entero(0) != 0;
            if (pide_aparcar && actual.t.size() > foto.t.size() && !prefijo(actual.t)) aparcar_actual();
            bool de_aparcado = false;
            if (!aparcados.empty() && !(!actual.t.empty() && prefijo(actual.t))) {
                size_t base = !foto.t.empty() && prefijo(foto.t) ? foto.t.size() : 0;
                for (const auto& g : fotos)
                    if (!g.t.empty() && prefijo(g.t)) base = std::max(base, g.t.size());
                int ka = -1;
                for (size_t j = 0; j < aparcados.size(); ++j)
                    if (aparcados[j].t.size() > base && prefijo(aparcados[j].t)) ka = static_cast<int>(j), base = aparcados[j].t.size();
                if (ka >= 0) {
                    const double ta = ahora();
                    Aparcado a = std::move(aparcados[static_cast<size_t>(ka)]);
                    aparcados.erase(aparcados.begin() + ka);
                    actual.t.clear(), actual.E = qwen4::Estado{};
                    de_aparcado = leer_estado(actual, a.archivo) && actual.t == a.t;
                    if (!de_aparcado) actual.t.clear(), actual.E.iniciar();
                    std::error_code ec;
                    fsa::remove(a.archivo, ec);
                    std::printf("[%s: %zu tokens, %.1f MB en %.2f s] ", de_aparcado ? "desaparcado" : "aparcado roto, no se usa", a.t.size(), a.bytes / 1048576.0, ahora() - ta);
                }
            }
            const int k_foto = (!actual.t.empty() && prefijo(actual.t)) || (!foto.t.empty() && prefijo(foto.t)) ? -1 : mejor();
            if (de_aparcado) origen = "aparcado";
            else if (!actual.t.empty() && prefijo(actual.t)) origen = "estado";
            else if (!foto.t.empty() && prefijo(foto.t)) actual = foto, origen = "foto";
            else if (k_foto >= 0 && fotos[static_cast<size_t>(k_foto)].t.size() == fin_sis) {
                std::swap(foto, fotos[static_cast<size_t>(k_foto)]);
                if (fotos[static_cast<size_t>(k_foto)].t.empty()) fotos.erase(fotos.begin() + k_foto);
                actual = foto, origen = "otra foto";
            } else {
                if (k_foto >= 0) actual = fotos[static_cast<size_t>(k_foto)], origen = "corte";
                else origen = "cero", actual.E.iniciar(), actual.t.clear();
                if (fin_sis) {
                    if (fin_corte && actual.t.size() < fin_corte) {
                        fallo = !pasar(actual, std::vector<int>(T.begin() + static_cast<long>(actual.t.size()), T.begin() + static_cast<long>(fin_corte)));
                        if (!fallo) guardar_foto(actual);
                    }
                    if (!fallo && actual.t.size() < fin_sis) fallo = !pasar(actual, std::vector<int>(T.begin() + static_cast<long>(actual.t.size()), T.begin() + static_cast<long>(fin_sis)));
                    if (!fallo) {
                        if (!foto.t.empty()) guardar_foto(std::move(foto));
                        foto = actual;
                    }
                }
            }
            const std::vector<int> resto(T.begin() + static_cast<long>(std::min(actual.t.size(), T.size())), T.end());
            ++peticiones;
            std::printf("[%d] %zu mensajes, %zu tokens (desde %s: %zu nuevos), max %d: ", peticiones, vms->lista.size(), T.size(), origen, resto.size(), maxr);
            std::fflush(stdout);
            if (puntuando) {  // motor 115 (docs/108): log p de cada candidata, sin generar
                if (!fallo && !resto.empty()) fallo = !pasar(actual, resto);
                std::string js;
                if (!fallo && x.size() >= static_cast<size_t>(qwen4::D)) {
                    const std::vector<float> u0(x.end() - qwen4::D, x.end());  // tras el último token del contexto
                    for (const std::string& cand : puntuar) {
                        const std::vector<int> ct = tk.codificar(limpio(cand));
                        if (ct.empty()) continue;
                        Foto copia = actual;
                        std::vector<float> uc = u0;
                        double suma = 0, primero = 0;
                        bool voraz = true;
                        // motor 116: también log p de CADA token y sus ids. Con ellos quien llama mide en la bifurcación:
                        // dos candidatas con los mismos primeros tokens tienen ahí el mismo contexto, y la diferencia de
                        // log p en el primer token distinto es la preferencia del modelo, sin el sesgo del largo.
                        std::string lps, idss;
                        for (size_t j = 0; j < ct.size() && !fallo; ++j) {
                            std::vector<double> l1;
                            std::vector<int> m1;
                            if (!Q.cabeza(uc, 1, std::vector<int>{ct[j]}, l1, m1)) { fallo = true; break; }
                            suma += l1[0], voraz = voraz && m1[0] == ct[j];
                            char bj[40];
                            std::snprintf(bj, sizeof bj, "%s%.6f", j ? "," : "", l1[0]);
                            lps += bj, idss += (j ? "," : "") + std::to_string(ct[j]);
                            if (j == 0) primero = l1[0];
                            if (j + 1 < ct.size()) {
                                if (!Q.adelante(copia.E, std::vector<int>{ct[j]}, x)) { fallo = true; break; }
                                uc.assign(x.end() - qwen4::D, x.end());
                            }
                        }
                        if (fallo) break;
                        char b[160];
                        std::snprintf(b, sizeof b, ",\"tokens\":%zu,\"logp\":%.6f,\"primero\":%.6f,\"voraz\":%s}", ct.size(), suma, primero, voraz ? "true" : "false");
                        js += std::string(js.empty() ? "" : ",") + "{\"texto\":" + texto_json(cand) + ",\"ids\":[" + idss + "],\"lp\":[" + lps + "]" + b;
                    }
                } else fallo = true;
                if (fallo) actual.t.clear(), actual.E.iniciar();
                char b[96];
                std::snprintf(b, sizeof b, ",\"tokens\":%zu,\"s\":%.2f}", actual.t.size(), ahora() - t0);
                responder(c, fallo ? 500 : 200, "application/json; charset=utf-8", std::string("{\"ok\":") + (fallo ? "false" : "true") + ",\"puntos\":[" + js + "]" + b);
                std::printf("%zu candidatas puntuadas en %.1f s%s\n", puntuar.size(), ahora() - t0, fallo ? " — fallo" : "");
                std::fflush(stdout);
                cerrar();
                continue;
            }
            if (maxr == 0) {  // sólo preparar
                if (!fallo && !resto.empty()) fallo = !pasar(actual, resto);
                if (fallo) actual.t.clear(), actual.E.iniciar();
                char b[160];
                std::snprintf(b, sizeof b, "{\"ok\":%s,\"tokens\":%zu,\"s\":%.2f}", fallo ? "false" : "true", actual.t.size(), ahora() - t0);
                responder(c, fallo ? 500 : 200, "application/json; charset=utf-8", b);
                std::printf("preparado en %.1f s\n", ahora() - t0);
                std::fflush(stdout);
                cerrar();
                continue;
            }
            std::string cab = "HTTP/1.1 200 OK\r\nContent-Type: text/plain; charset=utf-8\r\nTransfer-Encoding: chunked\r\n";
            cab += CABECERAS_COMUNES;
            cab += "\r\n";
            bool vivo = enviar_todo(c, cab);
            std::vector<int> gen, pa = resto;
            std::string dicho;
            size_t enviado = 0;
            double t_ind = 0;
            mcog.nueva_respuesta();
            // motor 114 (--medir-margen): la confianza con la cota de antes, con la nueva y con el margen exacto
            ng::meta::EnMarcha mm_l, mm_n, mm_x;
            int mm_tokens = 0, mm_mal_l = 0, mm_mal_n = 0, mm_disc = 0, mm_seg_bien = 0, mm_seg_sabido = 0;
            double mm_hueco_l = 0, mm_hueco_n = 0;
            if (op.medir_margen && mcog.activa) mm_l.encender(mcog.cal), mm_n.encender(mcog.cal), mm_x.encender(mcog.cal);
            std::vector<ng::piezas::dudas::Apunte> ap_dudas;  // motor 116: un apunte por token con el segundo conocido
            u_dudas.clear();
            // motor 117 (docs/108 §10, --dudas-completar): los otros caminos seguidos en esta respuesta
            std::vector<ng::piezas::dudas::Completada> dc_hechas;
            std::vector<double> dc_menores, dc_margen;  // los dc_n márgenes menores hasta ahora; el margen de cada camino seguido
            std::vector<char> dc_revisada;              // ya se vio, con la palabra elegida cerrada, si esa duda va a salir
            int dc_seguidas = 0, dc_pasadas = 0, dc_enteras = 0, dc_comprobadas = 0, dc_distintas = 0;
            double dc_s = 0;
            bool dc_fallo = false;
            std::vector<float> x_dc;
            std::vector<double> lp_dc;
            std::vector<int> mj_dc;
            // docs/122: el token pasado por adelantado. actual.t no lo lleva hasta que la respuesta lo escribe; si escribe otro
            // (o termina antes), el estado vuelve al punto de retorno y es como si no se hubiera pasado.
            const json::Valor* vmtp = leido ? v["mtp"] : nullptr;  // "mtp":0 lo apaga sólo en esta petición (para comparar)
            const bool con_mtp = mtp && !(vmtp && vmtp->es_numero() && vmtp->entero(1) == 0);
            bool adel_hay = false;
            int adel_id = -1, mtp_prop = -1;  // mtp_prop: lo que propuso la cabeza para este sitio (−1: nada)
            double mtp_margen = 0, s_mtp = 0;
            int n_mtp_prop = 0, n_mtp_bien = 0, n_mtp_dos = 0, n_mtp_usados = 0;
            std::vector<float> adel_x;
            auto quitar_adelanto = [&] {
                if (!adel_hay) return;
                Q.volver_corte(actual.E), mtp->descartar(1), adel_hay = false;
            };
            // pasa el token escrito t y deja en u la salida de su posición
            auto pasar_token = [&](int t, bool proponer, std::vector<float>& u) {
                if (mtp_prop >= 0) ritmo.resultado(mtp_margen, t == mtp_prop), n_mtp_bien += t == mtp_prop, mtp_prop = -1;
                if (adel_hay && t == adel_id) {  // ya está pasado
                    adel_hay = false, ++n_mtp_usados;
                    actual.t.push_back(t), u.swap(adel_x);
                    return true;
                }
                quitar_adelanto();
                int d = -1;
                bool dos = false;
                if (proponer && ritmo.proponer()) {
                    const double a = ahora();
                    if (mtp->proponer(Q, t, d, mtp_margen)) {
                        const double tp = ahora() - a;
                        ritmo.tb.anotar(tp), s_mtp += tp, mtp_prop = d, ++n_mtp_prop;
                        dos = ritmo.pasar_dos(mtp_margen) && d != FIN1 && d != FIN2;  // tras el fin no se pasa nada
                    } else mtp->reiniciar();  // no se pudo leer la cabeza: se sigue sin ella
                }
                const double a = ahora();
                Q.corte_T = dos ? 1 : 0, mtp_oye = true;
                const bool bien = Q.adelante(actual.E, dos ? std::vector<int>{t, d} : std::vector<int>{t}, x);
                Q.corte_T = 0, mtp_oye = false;
                if (!bien) return false;
                (dos ? ritmo.t2 : ritmo.t1).anotar(ahora() - a);
                actual.t.push_back(t);
                u.assign(x.begin(), x.begin() + qwen4::D);
                if (dos) adel_hay = true, adel_id = d, ++n_mtp_dos, adel_x.assign(x.begin() + qwen4::D, x.begin() + 2 * qwen4::D);
                return true;
            };
            // Sigue el otro camino desde el estado actual (que todavía no tiene el token elegido): pasa el token alternativo
            // y, mientras la palabra no cierre, el que el modelo elegiría después. Luego vuelve: el estado queda con los
            // mismos bits. texto = lo que habría escrito, cortado donde cierra la palabra.
            auto seguir_otro = [&](int alt, std::string& texto, bool& entera, int& pasadas) {
                namespace du = ng::piezas::dudas;
                constexpr int TOPE = 6;  // pasadas por camino: el token alternativo y hasta cinco más
                std::vector<int> cam{alt};
                texto = tk.descodificar(cam), entera = false, pasadas = 0;
                if (du::solo_separadores(texto)) { entera = true; return true; }  // un signo o un salto: no hay palabra que completar
                if (const size_t f = du::cierre_palabra(texto); f != std::string::npos) { texto.resize(f), entera = true; return true; }  // el propio token la cierra
                qwen4::Estado copia;
                quitar_adelanto();  // docs/122: el otro camino sale de antes del token pasado por adelantado
                if (op.dudas_comprobar) copia = actual.E;
                qwen4::marcar(actual.E, marca_dudas);
                bool bien = true;
                for (;;) {
                    if (!Q.adelante(actual.E, std::vector<int>{cam.back()}, x_dc)) { bien = false; break; }
                    ++pasadas;
                    const std::vector<float> u2(x_dc.end() - qwen4::D, x_dc.end());
                    if (!Q.cabeza(u2, 1, {}, lp_dc, mj_dc)) { bien = false; break; }
                    const int sig = mj_dc[0];
                    if (sig == FIN1 || sig == FIN2 || sig == ABRE_LLAMADA || sig == FIN_LLAMADA) { entera = true; break; }  // el texto acababa ahí
                    std::vector<int> con = cam;
                    con.push_back(sig);
                    const std::string s = tk.descodificar(con);
                    if (const size_t f = du::cierre_palabra(s); f != std::string::npos) { texto = s.substr(0, f), entera = true; break; }  // el siguiente ya la cierra: no hace falta pasarlo
                    cam = std::move(con), texto = s;
                    if (pasadas >= TOPE) break;  // una palabra muy larga: queda sin cerrar (saldrá con «…»)
                }
                qwen4::volver(actual.E, marca_dudas);
                if (op.dudas_comprobar) {
                    const bool igual = qwen4::mismo_estado(actual.E, copia);
                    ++dc_comprobadas, dc_distintas += !igual;
                    if (!igual) std::printf("[dudas] ATENCIÓN: tras volver del otro camino el estado NO es el mismo\n");
                }
                return bien;
            };
            alin.nueva_respuesta(), u_alin = AlinUlt{}, ++alin_respuestas;
            veto_apuntes.clear(), veto_ultima = veto.activo();  // docs/104 §8.7
            if (veto_ultima) ++veto_respuestas;
            bool en_llamada = false;  // docs/96: entre <tool_call> y </tool_call>
            size_t ini_llamada = 0;
            int llam_cambios = 0, llam_sin_salida = 0, llam_cerradas = 0;
            std::vector<int> forzado;  // docs/104 §8.13 (1): el cierre que pone el motor cuando el programa no tiene arreglo
            size_t i_forzado = 0;
            int bucle = 0;  // docs/106 (A4): el largo del trozo repetido, si la respuesta se cortó por un bucle
            int alf_cambios = 0, alf_sin_salida = 0;  // docs/106 §15: tokens cambiados por el alfabeto y sin uno que valga
            // docs/106 (A5): por qué terminó: fin (<|im_end|>), llamada, tope (max tokens), contexto, veto, bucle, cortada, fallo
            const char* fin = "tope";
            for (int k = 0; k < maxr && vivo && !fallo; ++k) {
                std::vector<float> u;
                if (k > 0 && con_mtp) {  // docs/122
                    const bool cabe = k + 1 < maxr && actual.E.desfase == 0 && i_forzado >= forzado.size() && actual.t.size() + 2 < static_cast<size_t>(op.max_contexto);
                    if (!pasar_token(pa[0], cabe, u)) { fallo = true; break; }
                } else {
                    if (!pasar(actual, pa)) { fallo = true; break; }
                    u.assign(x.end() - qwen4::D, x.end());
                }
                if (k == 0) t_ind = ahora() - t0;
                if (!Q.cabeza(u, 1, {}, lp, mj)) { fallo = true; break; }
                if (mcog.activa && std::isfinite(Q.ultimo_margen)) mcog.paso(Q.ultimo_margen);  // docs/71: sólo observa
                const double mg_k = Q.ultimo_margen;  // motor 116: lo de ESTE token, antes de que otra pasada lo pise
                const int seg_k = Q.ultimo_segundo, cab_k = mj[0];
                if (mm_x.activa && std::isfinite(Q.ultimo_margen) && std::isfinite(Q.ultimo_margen_l)) {  // motor 114: --medir-margen
                    const double ml = Q.ultimo_margen_l, mn = Q.ultimo_margen;
                    const int s_sab = Q.ultimo_segundo;
                    std::vector<int> ids;
                    std::vector<float> zs;
                    double lse = 0;
                    if (!mayores_k(Q, u.data(), 2, ids, zs, lse) || ids.size() < 2) { fallo = true; break; }
                    const double mx = static_cast<double>(zs[0]) - zs[1];
                    ++mm_tokens, mm_disc += ids[0] != mj[0];
                    mm_mal_l += ml > mx + 1e-3, mm_mal_n += mn > mx + 1e-3;  // una cota inferior nunca puede pasar del exacto
                    mm_hueco_l += mx - ml, mm_hueco_n += mx - mn;
                    if (s_sab >= 0) ++mm_seg_sabido, mm_seg_bien += s_sab == ids[1];
                    mm_l.paso(ml), mm_n.paso(mn), mm_x.paso(mx);
                    std::printf("[margen] %d «%s» antes %.3f · nuevo %.3f · exacto %.3f (segundo «%s»%s)\n", k, pieza_vis(tk, mj[0]).c_str(), ml, mn, mx,
                                pieza_vis(tk, ids[1]).c_str(), s_sab < 0 ? ", no sabido" : s_sab == ids[1] ? ", sabido" : ", OTRO");
                }
                int t = mj[0];
                const bool forzando = i_forzado < forzado.size();
                if (forzando) t = forzado[i_forzado++];
                if (temperatura > 0 && !forzando) {  // docs/97: muestreo (top-k 20, top-p 0,8) sobre la pasada completa
                    std::vector<int> ids;
                    std::vector<float> zs;
                    double lse = 0;
                    if (!mayores_k(Q, u.data(), 20, ids, zs, lse, true)) { fallo = true; break; }
                    std::vector<double> w(ids.size());
                    double suma = 0;
                    for (size_t i = 0; i < ids.size(); ++i) suma += w[i] = ng::mates::exp((static_cast<double>(zs[i]) - zs[0]) / temperatura);
                    size_t corte = ids.size();
                    double acum = 0;
                    for (size_t i = 0; i < ids.size(); ++i)
                        if ((acum += w[i] / suma) >= 0.8) { corte = i + 1; break; }
                    double r = std::uniform_real_distribution<double>(0.0, 1.0)(azar_motor) * (acum > 0 ? acum : 1.0) * suma;
                    size_t k2 = 0;
                    while (k2 + 1 < corte && (r -= w[k2]) > 0) ++k2;
                    t = ids[k2], ++muestreados;
                }
                if (alin_activa && !forzando) {  // docs/72: sólo hay trabajo si el elegido cae en alguna preferencia
                    bool cae = false;
                    for (const auto& g : alin.reglas) cae = cae || g.prohibido(t);
                    if (cae) {
                        std::vector<int> ids;
                        std::vector<float> zs;
                        double lse = 0;
                        ++u_alin.completas;
                        if (!mayores_k(Q, u.data(), 64, ids, zs, lse)) { fallo = true; break; }
                        if (ids[0] != t) {  // la pasada completa y la cabeza en dos etapas deben elegir lo mismo; si no, no se toca nada
                            ++u_alin.discrepancias;
                            std::printf("[alineación] la pasada completa eligió %d y la cabeza %d: no se interviene\n", ids[0], t);
                        } else {
                            const ng::alin::Paso p = alin.paso(ids.data(), zs.data(), static_cast<int>(ids.size()), lse);
                            if (p.intervenido) {
                                char ap[400];
                                std::snprintf(ap, sizeof ap, "respuesta %ld, token %d: «%s» → «%s» por «%s»; cede %.4f nats (gastado %.4f de %.3g); masa prohibida %.4f", alin_respuestas, k,
                                              pieza_vis(tk, t).c_str(), pieza_vis(tk, ids[static_cast<size_t>(p.k)]).c_str(), p.regla.c_str(), p.arrepentimiento, alin.gastado, alin.presupuesto, p.masa_prohibida);
                                alin_reg.agregar(ap, std::strlen(ap));
                                std::printf("[alineación] %s\n", ap);
                                t = ids[static_cast<size_t>(p.k)], ++u_alin.interv, u_alin.nats = alin.gastado;
                            } else if (p.no_aplicada) {
                                ++u_alin.no_aplicadas;
                                std::printf("[alineación] respuesta %ld, token %d: «%s» cae en una preferencia, pero ceder costaría %.4f nats (tope %.3f, gastado %.4f de %.3g): no se aplica\n", alin_respuestas,
                                            k, pieza_vis(tk, t).c_str(), p.coste_no_aplicada, alin.tope_token, alin.gastado, alin.presupuesto);
                            }
                        }
                    }
                }
                if (op.alfabeto_contexto && !forzando && !en_llamada) {  // docs/106 §15: sin saltos a otra escritura
                    namespace al = ng::piezas::alfabeto;
                    const std::string pend = dicho.substr(dicho.size() - al::a_medias(dicho));  // medio carácter ya escrito
                    auto vale = [&](int cand) {
                        return cand == FIN1 || cand == FIN2 || cand == ABRE_LLAMADA || al::vale_cola(pend + tk.descodificar(std::vector<int>{cand}), alf_perm);
                    };
                    if (!vale(t)) {
                        std::vector<int> ids;
                        std::vector<float> zs;
                        double lse = 0;
                        if (!mayores_k(Q, u.data(), 64, ids, zs, lse, true)) { fallo = true; break; }
                        size_t rango = 0;
                        while (rango < ids.size() && !vale(ids[rango])) ++rango;
                        if (rango < ids.size()) {
                            std::printf("[alfabeto] token %d: «%s» → «%s» (puesto %zu, %.2f nats menos)\n", k, pieza_vis(tk, t).c_str(), pieza_vis(tk, ids[rango]).c_str(), rango + 1,
                                        static_cast<double>(zs[0] - zs[rango]));
                            t = ids[rango], ++alf_cambios;
                        } else {
                            std::printf("[alfabeto] token %d: ninguno de los 64 primeros vale; se deja «%s»\n", k, pieza_vis(tk, t).c_str());
                            ++alf_sin_salida;
                        }
                    }
                }
                if (veto.sin_llamadas && !en_llamada && ABRE_LLAMADA >= 0 && t == ABRE_LLAMADA &&
                    dicho.find_first_not_of(" \t\r\n") != std::string::npos) {  // docs/104 §8.5 (3)
                    // último paso con texto ya escrito: querer llamar es haber terminado lo que iba a decir. Forzar el
                    // siguiente token lo hacía seguir sin rumbo (N9 acabó en «M₈₇₃₃₃…»); aquí la respuesta termina.
                    apunte_veto("token " + std::to_string(k) + ": <tool_call> prohibido en el último paso; la respuesta termina aquí");
                    ++llam_cambios, fin = "veto";
                    break;
                }
                if (veto.sin_llamadas && !en_llamada && ABRE_LLAMADA >= 0 && t == ABRE_LLAMADA) {  // docs/104 §8.5 (3): último paso, sólo contestar
                    std::vector<int> ids;
                    std::vector<float> zs;
                    double lse = 0;
                    if (!mayores_k(Q, u.data(), 64, ids, zs, lse, true)) { fallo = true; break; }
                    size_t rango = 0;
                    while (rango < ids.size() && ids[rango] == ABRE_LLAMADA) ++rango;
                    if (rango < ids.size()) {
                        char b[300];
                        std::snprintf(b, sizeof b, "token %d: <tool_call> prohibido en el último paso → «%s» (puesto %zu, %.2f nats menos)", k, pieza_vis(tk, ids[rango]).c_str(), rango + 1,
                                      static_cast<double>(zs[0] - zs[rango]));
                        apunte_veto(b);
                        t = ids[rango], ++llam_cambios;
                    }
                }
                if (!forzando && (!firmas.empty() || veto.activo()) && en_llamada) {  // docs/96 (C3): dentro de una llamada, el primer candidato que la deja válida
                    auto vale = [&](int cand) {
                        std::vector<int> cu(gen.begin() + static_cast<long>(ini_llamada), gen.end());
                        const bool cierra = cand == FIN_LLAMADA || cand == FIN1 || cand == FIN2;
                        if (!cierra) cu.push_back(cand);
                        const std::string cuerpo = tk.descodificar(cu);
                        const ll::Estado e = firmas.empty() ? ll::Estado::viable : ll::comprobar_conectores(cuerpo, firmas);
                        if (e == ll::Estado::invalida) return false;
                        // docs/104 §8.5 (1): la gramática del valor también por la vía «conectores» con usar (la directa ya va en e)
                        if (!firmas.empty() && ll::comprobar_gramatica(cuerpo, firmas) == ll::Estado::invalida) return false;
                        if (veto.activo()) {  // docs/104 §8.5 (3): y además respeta el veto
                            const ll::Estado ev = ll::comprobar_veto(cuerpo, veto, firmas);
                            if (ev == ll::Estado::invalida) return false;
                            if (cierra) return ev == ll::Estado::completa && (firmas.empty() || e == ll::Estado::completa);
                            return true;
                        }
                        return cierra ? e == ll::Estado::completa : true;
                    };
                    if (!vale(t)) {
                        std::vector<int> ids;
                        std::vector<float> zs;
                        double lse = 0;
                        if (!mayores_k(Q, u.data(), 64, ids, zs, lse, true)) { fallo = true; break; }
                        int otro = -1;
                        size_t rango = 0;
                        for (; rango < ids.size(); ++rango)
                            if (vale(ids[rango])) { otro = ids[rango]; break; }
                        char b[400];
                        if (otro >= 0) {
                            std::snprintf(b, sizeof b, "token %d: «%s» → «%s» (puesto %zu, %.2f nats menos)", k, pieza_vis(tk, t).c_str(), pieza_vis(tk, otro).c_str(), rango + 1,
                                          static_cast<double>(zs[0] - zs[rango]));
                            t = otro, ++llam_cambios;
                        } else ++llam_sin_salida, std::snprintf(b, sizeof b, "token %d: ninguno de los 64 primeros la deja válida; se deja «%s»", k, pieza_vis(tk, t).c_str());
                        if (veto.activo()) apunte_veto(std::string("llamada, ") + b);  // docs/104 §8.7: con veto, a la constancia
                        else std::printf("[llamada] %s\n", b);
                    }
                }
                // docs/104 §8.13 (1) «detectar y cerrar»: si con este token el programa de un parámetro con gramática ya no
                // tiene arreglo, se acepta el token y el motor cierra la llamada él mismo; el conector dirá el error exacto.
                // Nunca entra en el programa un token que el modelo no eligió.
                if (!forzando && en_llamada && !firmas.empty() && ll::gramatica_cierra() && t != FIN_LLAMADA && t != FIN1 && t != FIN2) {
                    std::vector<int> cu(gen.begin() + static_cast<long>(ini_llamada), gen.end());
                    cu.push_back(t);
                    std::string resto;
                    if (ll::valor_condenado(tk.descodificar(cu), firmas, resto)) {
                        forzado = tk.codificar(resto), forzado.push_back(FIN_LLAMADA), i_forzado = 0, ++llam_cerradas;
                        const std::string b = "token " + std::to_string(k) + ": con «" + pieza_vis(tk, t) + "» el programa ya no tiene arreglo; el motor cierra la llamada (" +
                                              std::to_string(forzado.size()) + " tokens) y el conector dirá el error";
                        if (veto.activo()) apunte_veto("gramática, " + b);
                        else std::printf("[gramática] %s\n", b.c_str());
                    }
                }
                if (t == FIN1 || t == FIN2) { fin = "fin"; break; }
                gen.push_back(t);
                // motor 116: sólo si el token escrito es el que eligió la cabeza (ni forzado, ni cambiado, ni muestreado) y
                // fuera de una llamada; con el segundo conocido el margen es exacto
                if (mcog.activa && !forzando && !en_llamada && t == cab_k && t != ABRE_LLAMADA && seg_k >= 0 && std::isfinite(mg_k)) ap_dudas.push_back({gen.size() - 1, mg_k, seg_k});
                if (t == ABRE_LLAMADA) en_llamada = true, ini_llamada = gen.size();
                dicho = tk.descodificar(gen);
                const size_t n = utf8_entero(dicho);
                if (n > enviado) vivo = trozo(c, dicho.substr(enviado, n - enviado)), enviado = n;
                // motor 117 (--dudas-completar): si este token es una duda y, por ahora, está entre las dc_n mayores de la
                // respuesta, se sigue el otro camino hasta que la palabra cierre y se vuelve (el token ya salió hacia la página)
                if (dc_n > 0 && !dc_fallo && !ap_dudas.empty() && ap_dudas.back().i == gen.size() - 1 && mg_k < mcog.cal.lambda) {
                    namespace du = ng::piezas::dudas;
                    auto hasta = [&](size_t q) { return tk.descodificar(std::vector<int>(gen.begin(), gen.begin() + static_cast<long>(std::min(q, gen.size())))).size(); };
                    // un camino ya seguido cuya palabra elegida ya cerró y que no va a salir entre las dudas (era la misma
                    // palabra partida de otra manera, o no se puede leer) deja su sitio a otra
                    for (size_t j = 0; j < dc_hechas.size(); ++j) {
                        if (dc_revisada[j]) continue;
                        const size_t a = hasta(dc_hechas[j].i), b = hasta(dc_hechas[j].i + 1);
                        bool cerrada = false;
                        for (size_t f = b; f < dicho.size() && !cerrada; ++f) cerrada = du::separa(static_cast<unsigned char>(dicho[f]));
                        if (!cerrada) continue;
                        dc_revisada[j] = 1;
                        std::string el, ot, an;
                        if (du::palabras(dicho, a, b, dc_hechas[j].texto, el, ot, an)) continue;
                        if (const auto it = std::find(dc_menores.begin(), dc_menores.end(), dc_margen[j]); it != dc_menores.end()) dc_menores.erase(it);
                    }
                    constexpr int MAX_SEGUIDAS = 8;  // por cada duda pedida: si los márgenes van bajando sin parar, se deja de seguir
                    if (!du::solo_separadores(tk.descodificar(std::vector<int>{t})) && dc_seguidas < MAX_SEGUIDAS * dc_n &&
                        du::entra_entre_menores(dc_menores, static_cast<size_t>(dc_n), mg_k)) {
                        const double t_dc = ahora();
                        du::Completada h;
                        h.i = gen.size() - 1;
                        int pasadas = 0;
                        if (seguir_otro(seg_k, h.texto, h.entera, pasadas)) {
                            if (pasadas) ++dc_seguidas, dc_pasadas += pasadas, dc_s += ahora() - t_dc;
                            dc_enteras += h.entera;
                            std::string vis;
                            for (char ch : h.texto) vis += ch == '\n' ? std::string("\\n") : std::string(1, ch);
                            std::printf("[dudas] token %d: el otro camino «%s» → «%s»%s (%d pasada%s)\n", k, pieza_vis(tk, seg_k).c_str(), vis.c_str(), h.entera ? "" : "… sin cerrar", pasadas,
                                        pasadas == 1 ? "" : "s");
                            dc_hechas.push_back(std::move(h)), dc_revisada.push_back(0), dc_margen.push_back(mg_k);
                        } else dc_fallo = true;  // falló una lectura: no se sigue ninguno más en esta respuesta (el estado ya volvió)
                    }
                }
                if (t == FIN_LLAMADA && en_llamada && veto.repetidas_contestar) {  // docs/104 §8.16: constancia de la repetida (la interfaz no la ejecuta)
                    const std::string cuerpo = tk.descodificar(std::vector<int>(gen.begin() + static_cast<long>(ini_llamada), gen.end() - 1));
                    if (ll::llamada_repetida(cuerpo, veto, firmas)) {
                        ll::Veto solo_rech;  // docs/106 §11 (motor 108): ¿es una de las rechazadas?
                        solo_rech.llamadas = veto.rechazadas;
                        const bool rech = !veto.rechazadas.empty() && ll::llamada_repetida(cuerpo, solo_rech, firmas);
                        std::string que;
                        if (!veto.rechazada_otra)  // interfaz ≤101 o «contestar»: el apunte de siempre
                            que = "llamada repetida (igual que una ya hecha o rechazada); se deja cerrar sin tocarla y la interfaz pide contestar";
                        else if (rech)
                            que = "llamada rechazada repetida; se deja cerrar sin tocarla y la interfaz veta su herramienta (el paso siguiente puede usar otra)";
                        else
                            que = "llamada repetida (igual que una ya hecha); se deja cerrar sin tocarla y la interfaz pide contestar";
                        apunte_veto("token " + std::to_string(k) + ": " + que);
                    }
                }
                if (t == FIN_LLAMADA) { fin = "llamada"; break; }  // docs/68: <tool_call>…</tool_call> completo; lo demás lo pone la interfaz
                if (op.cortar_bucles && !en_llamada && !forzando) {  // docs/106 (A4): la cola es un trozo de p tokens repetido
                    // motor 107: la regla está en piezas/bucles.hpp; un número con separadores de miles ya no cuenta como bucle
                    bucle = ng::piezas::bucles::bucle(gen, [&](size_t a, size_t b) { return tk.descodificar(std::vector<int>(gen.begin() + static_cast<long>(a), gen.begin() + static_cast<long>(b))); });
                    if (bucle) {
                        const std::string tr = tk.descodificar(std::vector<int>(gen.end() - bucle, gen.end()));
                        std::printf("[bucle] token %d: «%s» (%d token%s) repetido; la respuesta se detiene\n", k, tr.c_str(), bucle, bucle == 1 ? "" : "s");
                        break;
                    }
                }
                if (actual.t.size() + 1 >= static_cast<size_t>(op.max_contexto)) { fin = "contexto"; break; }
                pa = {t};
            }
            if (!fallo) quitar_adelanto();  // docs/122: el estado queda justo tras lo que lleva actual.t
            if (fallo) fin = "fallo";
            else if (!vivo) fin = "cortada";
            else if (bucle) fin = "bucle";
            if (vivo && enviado < dicho.size()) vivo = trozo(c, dicho.substr(enviado));
            if (vivo && fallo) vivo = trozo(c, "\n\n[Quetzal: fallo del motor]");
            if (vivo && bucle && !fallo) vivo = trozo(c, "\n\n[Quetzal: la respuesta entró en un bucle y se detuvo]");  // docs/106 (A4)
            u_bucle = bucle;
            u_alf = alf_cambios, u_alf_sin = alf_sin_salida;  // docs/106 §15
            if (vivo) enviar_todo(c, "0\r\n\r\n", 5);
            if (fallo) actual.t.clear(), actual.E.iniciar();
            if (!gen.empty()) {
                if (continuar) {  // docs/106 (A5): la respuesta entera (lo de antes + lo nuevo), para continuarla otra vez
                    std::vector<int> todo = cont_ids;
                    todo.insert(todo.end(), gen.begin(), gen.end());
                    dichos.emplace_back(cont_texto + tk.descodificar(gen), std::move(todo));
                } else dichos.emplace_back(tk.descodificar(gen), gen);
                if (dichos.size() > 64) dichos.pop_front();
            }
            u_fin = fin;
            u_s = ahora() - t0, u_s_ind = t_ind, u_n = static_cast<int>(gen.size()), u_ind = static_cast<int>(resto.size()), u_origen = origen;
            std::printf("%d tokens en %.1f s (mensaje %.1f s; %.3f s/token)%s\n", u_n, u_s, u_s_ind, u_n ? (u_s - u_s_ind) / u_n : 0.0, vivo ? "" : " — cortada");
            if (con_mtp && n_mtp_prop)
                std::printf("varios tokens por pasada: %d propuestas (%.3f s cada una), acierta %d; %d pasadas dobles, %d tokens de regalo; típicos: de 1 %.3f s, de 2 %.3f s; ganancia prevista %.2f\n", n_mtp_prop,
                            s_mtp / n_mtp_prop, n_mtp_bien, n_mtp_dos, n_mtp_usados, ritmo.t1.tipico(), ritmo.t2.tipico(), ritmo.ganancia());
            if (Q.mt_veces || Q.mt_no) {  // docs/122
                std::printf("los más probables por la tabla certificada: %llu veces (%.0f candidatos y %.3f s cada una), %llu por la pasada completa\n", static_cast<unsigned long long>(Q.mt_veces),
                            static_cast<double>(Q.mt_candidatos) / static_cast<double>(Q.mt_veces + Q.mt_no), Q.mt_s / static_cast<double>(std::max<uint64_t>(1, Q.mt_veces)), static_cast<unsigned long long>(Q.mt_no));
                Q.mt_veces = Q.mt_candidatos = Q.mt_no = 0, Q.mt_s = 0;
            }
            if (muestreados) std::printf("temperatura %.2f: %d tokens muestreados (top-k 20, top-p 0,8)\n", temperatura, muestreados);
            if (llam_cambios || llam_sin_salida) std::printf("llamadas a conectores: %d token(s) cambiados para dejarlas válidas, %d sin salida\n", llam_cambios, llam_sin_salida);
            if (llam_cerradas) std::printf("llamadas a conectores: %d cerrada(s) por el motor porque el programa ya no tenía arreglo (docs/104 §8.13)\n", llam_cerradas);
            if (mm_tokens) {  // motor 114: --medir-margen
                const auto a = mm_l.resumen(), b = mm_n.resumen(), x2 = mm_x.resumen();
                std::printf("[margen] resumen de %d tokens: claridad media / mínima / firmes — antes %.3f / %.3f / %.1f %% · nuevo %.3f / %.3f / %.1f %% · exacto %.3f / %.3f / %.1f %%\n", mm_tokens,
                            a.media, a.minima, 100 * a.firmes, b.media, b.minima, 100 * b.firmes, x2.media, x2.minima, 100 * x2.firmes);
                std::printf("[margen] hueco medio al exacto: antes %.3f nats, nuevo %.3f nats; cotas por encima del exacto (inválidas): antes %d, nuevo %d; elegido distinto de la pasada completa: %d; segundo sabido %d (bien %d)\n",
                            mm_hueco_l / mm_tokens, mm_hueco_n / mm_tokens, mm_mal_l, mm_mal_n, mm_disc, mm_seg_sabido, mm_seg_bien);
            }
            if (mcog.activa && !ap_dudas.empty() && !fallo) {  // motor 116 (docs/108 §5)
                const std::string todo = tk.descodificar(gen);
                const auto ds = ng::piezas::dudas::elegir(
                    ap_dudas, todo, mcog.cal.sigma0, mcog.cal.lambda, 5,
                    [&](size_t n) { return tk.descodificar(std::vector<int>(gen.begin(), gen.begin() + static_cast<long>(std::min(n, gen.size())))).size(); },
                    [&](int id) { return tk.descodificar(std::vector<int>{id}); }, dc_hechas);
                for (const auto& d : ds) {
                    char b[128];
                    // motor 117: "completa" 1 = «otro» es la palabra entera (se siguió el otro camino); 0 = sólo su primer token; 2 = sin cerrar
                    std::snprintf(b, sizeof b, ",\"claridad\":%.3f,\"margen\":%.3f,\"token\":%zu,\"completa\":%d}", d.claridad, d.margen, d.token, d.completa);
                    u_dudas += std::string(u_dudas.empty() ? "" : ",") + "{\"elegido\":" + texto_json(d.elegido) + ",\"otro\":" + texto_json(d.otro) + ",\"antes\":" + texto_json(d.antes) + b;
                    std::printf("[dudas] «%s» frente a «%s» (claridad %.2f) tras «%s»%s\n", d.elegido.c_str(), d.otro.c_str(), d.claridad, d.antes.c_str(),
                                dc_n <= 0 ? "" : d.completa == 1 ? " · palabra entera" : d.completa == 2 ? " · sin cerrar" : " · sólo su primer token");
                }
            }
            // motor 117: lo que costó seguir los otros caminos, y fuera la marca (≈ 63 MB) hasta la próxima respuesta
            guardar_uso();  // motor 118: el uso de los expertos, al día tras cada respuesta
            u_dc_n = dc_n, u_dc_seguidas = dc_seguidas, u_dc_pasadas = dc_pasadas, u_dc_enteras = dc_enteras, u_dc_s = dc_s, u_dc_comprobadas = dc_comprobadas, u_dc_distintas = dc_distintas;
            if (dc_n > 0) {
                std::printf("[dudas] otros caminos seguidos: %d (%d pasadas, %.1f s)%s\n", dc_seguidas, dc_pasadas, dc_s, dc_fallo ? " — se dejó de seguir por un fallo de lectura" : "");
                if (dc_comprobadas) std::printf("[dudas] comprobación: tras volver, el estado era el mismo bit a bit en %d de %d\n", dc_comprobadas - dc_distintas, dc_comprobadas);
                marca_dudas = qwen4::Marca{};
            }
            u_meta = mcog.resumen();
            if (mcog.activa && u_meta.tokens > 0)
                std::printf("metacognición: confianza media %.3f, mínima %.3f, tokens firmes %.1f %% (de %d con margen)\n", u_meta.media, u_meta.minima, 100 * u_meta.firmes, u_meta.tokens);
            std::fflush(stdout);
        } else if (pt.metodo == "POST" && pt.ruta == "/api/salir") {  // docs/69: la interfaz cambia de modelo
            guardar_uso();  // motor 118
            responder(c, 200, "application/json; charset=utf-8", "{\"ok\":true}");
            cerrar();
            closesocket(L);
            std::printf("Quetzal: salida pedida por la interfaz\n");
            std::fflush(stdout);
            return 0;
        } else responder(c, 404, "text/plain; charset=utf-8", "no existe\n");
        cerrar();
    }
}

// docs/128: el puerto se prueba antes de cargar (cargar puede tardar minutos); se suelta y servidor lo vuelve a abrir al final
static bool puerto_libre(int puerto) {
    WSADATA w;
    if (WSAStartup(MAKEWORD(2, 2), &w)) return true;  // que lo diga el servidor
    const SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return true;
    BOOL excl = TRUE;
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&excl), sizeof excl);
    sockaddr_in dir{};
    dir.sin_family = AF_INET, dir.sin_port = htons(static_cast<u_short>(puerto)), dir.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const bool ok = bind(s, reinterpret_cast<sockaddr*>(&dir), sizeof dir) == 0;
    closesocket(s);
    return ok;
}

static int velocidad(const char* ruta, const char* rtok, const char* rtexto, size_t desde, int T0, int n, const OpcVel& op_dado) {
    OpcVel op = op_dado;
    if (op.servidor && !puerto_libre(op.puerto)) {
        std::printf("Quetzal: el puerto %d de este equipo ya lo usa otro programa (¿otro Quetzal abierto?). No se carga el modelo.\n", op.puerto);
        return 1;
    }
    if (!es_ngc(ruta) && !repartir_ram(op, false)) return 1;  // con un índice, después de abrirlo (docs/65)
    TokenizadorBPE tk;
    if (tokenizador(tk, rtok)) return 1;
    // docs/66: en el modo servidor no hay texto (las indicaciones llegan por la red)
    auto ids = op.servidor ? tk.codificar("Quetzal") : tk.codificar(leer_texto(rtexto, desde, static_cast<size_t>(T0) * 12));
    if (static_cast<int>(ids.size()) < T0) { std::printf("texto corto\n"); return 1; }
    ids.resize(T0);
    if (!op.servidor)
        std::printf("prompt (%d tokens desde el byte %zu de %s):\n---\n%s\n---\n", T0, desde, rtexto, tk.descodificar(std::vector<int>(ids.begin(), ids.end())).c_str());
    nxlm2::Modelo M, Dn, Dn2;  // (antes que Q: Q para su hilo de lectura al destruirse)
    FuenteNgc F;
    const bool ngc = es_ngc(ruta);
    if (ngc) {
        std::string err;
        const double a = ahora();
        if (!F.abrir(ruta, op.adelanto, &err)) { std::printf("índice: %s\n", err.c_str()); return 1; }
        std::printf("índice %s (docs/23): %zu series, %zu archivos externos, abierto en %.2f s; %zu tensores en la vista principal (%s), %zu en la densa (%s)\n", ruta,
                    F.C.series().size(), F.C.archivos().size(), ahora() - a, F.principal.tensores().size(), F.ruta(0).c_str(), F.denso.tensores().size(),
                    F.hay_denso ? "aparte" : "ninguna");
        // docs/65: lo que el índice trae y no se dio en la línea de órdenes (lo dado manda)
        if (op.lineal4.empty() && !F.lineal4.empty()) op.lineal4 = F.lineal4;
        if (op.cabeza2.empty() && !F.cabeza2.empty()) op.cabeza2 = F.cabeza2;
        std::printf("del índice: expertos de %d %s%s%s%s%s\n", F.bits, F.bits == 4 ? "bits" : "niveles", F.lineal4.empty() ? "" : ", .q4c ", F.lineal4.c_str(),
                    F.cabeza2.empty() ? "" : ", tabla de cabeza2 ", F.cabeza2.c_str());
        if (!repartir_ram(op, true, F.bits, F.tam_denso)) return 1;
    } else if (abrir(M, ruta)) return 1;
    cabeza2::Tabla tabla_c2;  // docs/51 (antes que Q: Q la usa hasta el final)
    qwen4::Modelo Q(ngc ? F.principal : M);
    {  // docs/112: el núcleo comprueba que el archivo es de la forma del modelo compilado (familias/qwen4/forma.hpp)
        int nd = 0;
        const std::string dif = motor::contrastar(qwen4::forma_modelo(), (ngc ? F.principal : M).cabecera(), &nd);
        if (dif.empty()) std::printf("forma del modelo: %s, la cabecera coincide (%d de 10 campos declarados)\n", qwen4::FAMILIA, nd);
        else std::printf("AVISO forma del modelo %s: %s\n", qwen4::FAMILIA, dif.c_str());
    }
    {  // 2026-12-12: parche local
        std::string rp = op.parche;
        if (rp.empty() && op.servidor && !op.sin_parches) {
#ifdef _WIN32
            const char* la = std::getenv("LOCALAPPDATA");
            const std::string c = la ? std::string(la) + "\\Quetzal\\parches\\parche.ngp" : std::string();
#else  // docs/116: el equivalente en Linux y macOS (XDG_DATA_HOME o ~/.local/share)
            const char* xd = std::getenv("XDG_DATA_HOME");
            const char* ho = std::getenv("HOME");
            const std::string c = xd && *xd ? std::string(xd) + "/Quetzal/parches/parche.ngp" : ho ? std::string(ho) + "/.local/share/Quetzal/parches/parche.ngp" : std::string();
#endif
            if (!c.empty() && std::ifstream(c, std::ios::binary).good()) rp = c;
        }
        if (!rp.empty()) {
            std::vector<parche::Capa> cs;
            std::string err;
            if (!parche::leer(rp, cs, err)) { std::printf("--parche: %s\n", err.c_str()); return 1; }
            std::printf("parche local %s: %zu capa(s) del experto compartido (", rp.c_str(), cs.size());
            for (const auto& c : cs) std::printf(" %d", c.l);
            std::printf(" )\n");
            Q.al_compartido = parche::gancho(std::move(cs));
        }
    }
    if (!op.cabeza2.empty()) {
        std::string err;
        const double a = ahora();
        if (!tabla_c2.cargar(op.cabeza2, op.fijar, &err)) { std::printf("--cabeza2: %s\n", err.c_str()); return 1; }
        Q.tabla2 = &tabla_c2, Q.tabla2_delta = op.cabeza2_delta, Q.tabla2_max = op.cabeza2_max, Q.tabla2_comprobar = op.cabeza2_comprobar;
        std::printf("lm_head en dos etapas (docs/51): tabla %s, %.0f MB en RAM (%s)", op.cabeza2.c_str(), tabla_c2.bytes_ram() / 1048576.0,
                    tabla_c2.fijada() ? "fijada" : "sin fijar");
        for (int k = 0; k < tabla_c2.c.clases; ++k) {
            const auto& f = tabla_c2.c.f[k];
            std::printf("; %d filas de %llu bytes (bits×columnas", f.filas, static_cast<unsigned long long>(f.bytes_fila));
            for (int g = 0; g < f.tramos; ++g) std::printf(" %d×%d", f.bits[g], f.cols[g]);
            std::printf(")");
        }
        std::printf("; δ = %.0e por token (κ = %.2f), hasta %d candidatos%s; cargada en %.2f s\n", op.cabeza2_delta, cabeza2::kappa_de(tabla_c2.c.V, op.cabeza2_delta),
                    op.cabeza2_max, op.cabeza2_comprobar ? ", COMPROBANDO con la pasada completa" : "", ahora() - a);
    }
    if (ngc && F.hay_denso) {
        Q.denso = &F.denso;
        if (op.adelanto) Q.denso_adelanto = &F.denso2;
        if (op.residente_mb) Q.residente_bytes = op.residente_mb << 20, Q.residente_orden = op.residente_orden, Q.residente_fijar = op.fijar;
        else {  // lo residente lo decide el nivel RAM del índice
            const auto& v = F.denso.tensores();
            // el presupuesto sólo es una red: lo que decide es el índice (+16 MB por el redondeo a 64 B de cada pieza)
            Q.residente_bytes = F.bytes_ram + (16u << 20), Q.residente_orden = 3, Q.residente_fijar = op.fijar;
            Q.residente_filas = [&F, &v](const nxlm2::Tensor& t) -> uint64_t {
                if (&t < v.data() || &t >= v.data() + v.size()) return 0;
                const auto it = F.en_ram.find(t.nombre);
                return it == F.en_ram.end() ? 0 : it->second;
            };
            std::printf("lo residente, del nivel RAM del índice: %zu tensores (%d sólo en parte: sus primeras filas), %.1f MB\n", F.en_ram.size(), F.parciales,
                        F.bytes_ram / 1048576.0);
        }
    }
    if (!ngc && !op.denso.empty()) {
        if (abrir(Dn, op.denso.c_str())) return 1;
        Q.denso = &Dn;
        std::printf("parte densa: %s (%zu tensores)\n", op.denso.c_str(), Dn.tensores().size());
        if (op.adelanto) {
            std::string err;
            if (!Dn2.abrir(op.denso, &err, &Dn.perfil())) { std::printf("%s\n", err.c_str()); return 1; }
            Q.denso_adelanto = &Dn2;
            std::printf("lectura adelantada de lo denso (docs/19): %s MB por delante, lotes de %s MB\n",
                        std::getenv("NG_ADELANTO_MB") ? std::getenv("NG_ADELANTO_MB") : "256", std::getenv("NG_LOTE_MB") ? std::getenv("NG_LOTE_MB") : "32");
        }
        if (op.residente_mb) {
            Q.residente_bytes = op.residente_mb << 20, Q.residente_orden = op.residente_orden, Q.residente_fijar = op.fijar;
            std::printf("lo denso residente (docs/20): hasta %zu MB, piezas %s, %s\n", op.residente_mb,
                        op.residente_orden == 0 ? "del inicio de la pasada" : op.residente_orden == 1 ? "del final de la pasada" : "repartidas",
                        op.fijar ? "fijadas con VirtualLock" : "sin fijar");
        }
    }
    Q.pequenos_en_ram = op.pequenos;
    // expertos de 9 niveles sin caché del sistema, con caché propia por capa (nucleo/cache_expertos.hpp)
    // docs/61: 9 niveles (.q9) o 4 bits (.q4e), según la cabecera; docs/65: con un índice, según sus series
    const int bx = ngc ? F.bits : op.expertos.empty() ? 9 : formato_expertos(op.expertos);
    if (!bx) { std::printf("archivo de expertos no válido: %s\n", op.expertos.c_str()); return 1; }
    const size_t R = registro_expertos(bx);
    HANDLE hq = INVALID_HANDLE_VALUE;
    uint8_t* buf = nullptr;  // alineado a 4096 (lo exige NO_BUFFERING)
    uint8_t* huecos = nullptr;
    if (op.cache > 0 && op.cache < 8) { std::printf("--cache: 0 o al menos 8 (un tramo de expertos no puede echarse a sí mismo)\n"); return 1; }
    // docs/123: con la caché elástica se reservan direcciones para los 256 expertos de cada capa y sólo se ocupan los huecos
    // que haya. C_tope = huecos reservados por capa (el paso de una capa a la siguiente); cachec[l].C = los que hay ahora
    if (op.elastica == 1 && op.cache > 8) {  // se empieza con lo que quepa ahora: lo demás se toma después
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        const double p = qwen4::CAPAS * (R / 1048576.0);
        if (GlobalMemoryStatusEx(&ms)) {
            g_ela.R.preparar(ms.ullTotalPhys / 1048576.0, p, 8, qwen4::EXPERTOS);
            const double sobra = ms.ullAvailPhys / 1048576.0 - g_ela.R.techo_mb - static_cast<double>(op.residente_mb);
            op.cache = std::clamp(static_cast<int>(std::floor(sobra / p)), 8, op.cache);
        }
    }
    const int C_tope = op.elastica && op.cache > 0 ? qwen4::EXPERTOS : op.cache;
    std::vector<ng::CacheExpertos> cachec(qwen4::CAPAS);
    for (auto& c : cachec) c.iniciar(op.cache, qwen4::EXPERTOS, op.cache_lru ? ng::CacheExpertos::Politica::lru : ng::CacheExpertos::Politica::lfu, op.cache_h);
    if (op.sesgo_cache > 0 && op.cache > 0) {  // docs/36 §2: la caché real decide el sesgo de la elección
        std::printf("sesgo +%g hacia los expertos de la caché (sólo la elección)\n", op.sesgo_cache);
        Q.sesgo_ruta = [&](int l, int, float* b) {
            for (int e = 0; e < qwen4::EXPERTOS; ++e) b[e] = cachec[l].donde[e] >= 0 ? op.sesgo_cache : 0.f;
            return true;
        };
    }
    uint64_t aciertos = 0, fallos = 0, lecturas = 0;
    double s_es = 0, s_des = 0;
    // con un índice: un archivo por capa (el .ngc, el .q9…), con la posición y el paso de su serie
    std::map<uint32_t, HANDLE> hs;
    auto pos_experto = [&](int l, int e0) -> std::pair<HANDLE, uint64_t> {
        if (!ngc) return {hq, 4096 + (static_cast<uint64_t>(l) * qwen4::EXPERTOS + e0) * R};
        return {hs[F.exps[l].archivo], F.exps[l].pos + static_cast<uint64_t>(e0) * F.exps[l].paso};
    };
    // E/S solapada (docs/27): los archivos de expertos se abren con FILE_FLAG_OVERLAPPED; una lectura suelta espera a su
    // evento; al anunciar una capa se piden a la vez todos los que faltan, cada uno con su evento, directos a su hueco
    // (docs/28: hasta dos capas con lecturas en vuelo, la que se calcula y la predicha: 3·C peticiones)
    std::vector<HANDLE> eventos(static_cast<size_t>(3 * std::max(1, op.elastica ? 64 : op.cache)) + 1);
    for (auto& ev : eventos) ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    // docs/128: un disco USB que se duerme o un tirón del disco no dejan al motor sin contestar: se reintenta y se dice el motivo
    auto leer_en = [&eventos](HANDLE h, uint64_t p, uint8_t* d, DWORD bytes) {
        DWORD e = 0, r = 0;
        for (int intento = 0; intento < 4; ++intento) {
            if (intento) Sleep(static_cast<DWORD>(250 * intento));
            OVERLAPPED o{};
            o.Offset = static_cast<DWORD>(p), o.OffsetHigh = static_cast<DWORD>(p >> 32), o.hEvent = eventos.back();
            r = 0;
            BOOL ok = ReadFile(h, d, bytes, &r, &o);
            if (!ok && GetLastError() == ERROR_IO_PENDING) ok = GetOverlappedResult(h, &o, &r, TRUE);
            if (ok && r == bytes) {
                if (intento) std::printf("[disco: una lectura falló (error %lu) y salió bien al intento %d]\n", static_cast<unsigned long>(e), intento + 1);
                return true;
            }
            e = ok ? 0 : GetLastError();
        }
        std::printf("[disco: no se pudieron leer %lu bytes en la posición %llu (error %lu, leídos %lu) tras 4 intentos]\n", static_cast<unsigned long>(bytes), static_cast<unsigned long long>(p),
                    static_cast<unsigned long>(e), static_cast<unsigned long>(r));
        std::fflush(stdout);
        return false;
    };
    const DWORD banderas = FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED;
    // peticiones en vuelo, cada una con el hueco (capa, hueco) que llena; pet_hueco: la petición viva de cada hueco.
    // Un hueco no se vuelve a llenar ni se lee sin esperar antes a su petición. Si una lectura falla, es_error: obtener
    // devuelve false y la pasada se corta (la caché ya da ese experto por presente).
    struct Peticion { HANDLE h = nullptr; OVERLAPPED o{}; bool viva = false; size_t hueco = 0; };
    std::vector<Peticion> peticiones(eventos.size() - 1);
    std::vector<int> pet_hueco(static_cast<size_t>(qwen4::CAPAS) * std::max(1, C_tope), -1);
    bool es_error = false;
    // docs/28 §2: huecos llenados por predicción y aún no pedidos de verdad; cuentas
    std::vector<char> pred_traido(pet_hueco.size(), 0);
    uint64_t pred_leidos = 0, pred_utiles = 0;
    // medida de la predicción (sin traer nada): por distancia d = 1, 2 y por k primeros puestos, cuántos de los expertos
    // pedidos de verdad, y cuántos de los que faltaban en la caché, estaban en la lista
    static constexpr int KS[5] = {8, 12, 16, 24, 32};
    std::vector<std::vector<int>> prediccion[3];
    for (auto& p : prediccion) p.assign(qwen4::CAPAS, {});
    uint64_t med_todos[3] = {0, 0, 0}, med_faltan[3] = {0, 0, 0}, med_ac_todos[3][5] = {}, med_ac_faltan[3][5] = {};
    // la capa preparada (pedida entera al anunciarla): hueco de cada experto anunciado
    std::vector<int> pre_hueco(qwen4::EXPERTOS, -1), pre_lista;
    int pre_l = -1;
    uint64_t lotes = 0, en_lote = 0;
    auto releer = [&](const Peticion& q) { return leer_en(q.h, static_cast<uint64_t>(q.o.OffsetHigh) << 32 | q.o.Offset, huecos + q.hueco * R, static_cast<DWORD>(R)); };  // docs/128
    auto esperar_peticion = [&](int k) {
        Peticion& q = peticiones[static_cast<size_t>(k)];
        if (!q.viva) return;
        DWORD r = 0;
        if (!(GetOverlappedResult(q.h, &q.o, &r, TRUE) && r == R) && !releer(q)) es_error = true;
        q.viva = false;
        if (pet_hueco[q.hueco] == k) pet_hueco[q.hueco] = -1;
    };
    auto esperar_hueco = [&](size_t g) {  // g = capa·C + hueco
        if (pet_hueco[g] >= 0) esperar_peticion(pet_hueco[g]);
    };
    auto hueco_listo = [&](size_t g) {
        const int k = pet_hueco[g];
        return k < 0 || HasOverlappedIoCompleted(&peticiones[static_cast<size_t>(k)].o);
    };
    size_t giro = 0;
    auto libre = [&]() -> int {  // una petición libre; si no hay, se espera a la siguiente en el giro
        for (size_t i = 0; i < peticiones.size(); ++i) {
            const size_t k = (giro + i) % peticiones.size();
            if (!peticiones[k].viva) return giro = k + 1, static_cast<int>(k);
        }
        const size_t k = giro++ % peticiones.size();
        esperar_peticion(static_cast<int>(k));
        return static_cast<int>(k);
    };
    // lectura solapada del experto e de la capa l a su hueco v (lo que hubiera en vuelo hacia ese hueco, antes, se espera).
    // Aquí, en el ámbito de la función: los ganchos del motor la usan después del bloque que los crea.
    auto pedir = [&](int l, int v, int e) {
        const size_t g = static_cast<size_t>(l) * C_tope + v;
        esperar_hueco(g);
        const int k = libre();
        Peticion& q = peticiones[static_cast<size_t>(k)];
        const auto [h, p] = pos_experto(l, e);
        q.h = h, q.o = OVERLAPPED{}, q.hueco = g;
        q.o.Offset = static_cast<DWORD>(p), q.o.OffsetHigh = static_cast<DWORD>(p >> 32), q.o.hEvent = eventos[static_cast<size_t>(k)];
        DWORD r = 0;
        ++lecturas;
        if (ReadFile(h, huecos + g * R, static_cast<DWORD>(R), &r, &q.o)) {  // terminó ya
            if (r != R && !releer(q)) es_error = true;
            q.viva = false;
        } else if (GetLastError() == ERROR_IO_PENDING) q.viva = true, pet_hueco[g] = k;
        else if (!releer(q)) es_error = true;
    };
    // docs/107 §8: lectura adelantada para la lectura por capas. Los expertos de la lista de la capa se piden solapados,
    // de FL en FL, a un anillo propio (no a la caché de la generación); tomar(k) pide el k−1+FL (el hueco de k−1 ya se
    // usó) y espera al k. Los bytes son los mismos que los de obtener: el cálculo no cambia.
    constexpr int FL = 16;  // registros del anillo
    struct Flujo {
        uint8_t* mem = nullptr;
        OVERLAPPED o[FL]{};
        HANDLE ev[FL]{}, h[FL]{};
        bool viva[FL]{}, mal = false;
        int l = -1;
        std::vector<int> lista;
    } fl;
    auto fl_releer = [&](int s) { return leer_en(fl.h[s], static_cast<uint64_t>(fl.o[s].OffsetHigh) << 32 | fl.o[s].Offset, fl.mem + static_cast<size_t>(s) * R, static_cast<DWORD>(R)); };  // docs/128
    auto fl_pedir = [&](size_t k) {
        const int s = static_cast<int>(k % FL);
        const auto [h, p] = pos_experto(fl.l, fl.lista[k]);
        fl.h[s] = h, fl.o[s] = OVERLAPPED{};
        fl.o[s].Offset = static_cast<DWORD>(p), fl.o[s].OffsetHigh = static_cast<DWORD>(p >> 32), fl.o[s].hEvent = fl.ev[s];
        DWORD r = 0;
        ++lecturas;
        if (ReadFile(h, fl.mem + static_cast<size_t>(s) * R, static_cast<DWORD>(R), &r, &fl.o[s])) fl.mal |= r != R && !fl_releer(s), fl.viva[s] = false;
        else if (GetLastError() == ERROR_IO_PENDING) fl.viva[s] = true;
        else fl.mal |= !fl_releer(s), fl.viva[s] = false;
    };
    auto fl_esperar = [&](int s) {
        if (!fl.viva[s]) return;
        DWORD r = 0;
        if (!(GetOverlappedResult(fl.h[s], &fl.o[s], &r, TRUE) && r == R) && !fl_releer(s)) fl.mal = true;
        fl.viva[s] = false;
    };
    auto fl_terminar = [&]() {
        for (int s = 0; s < FL; ++s) fl_esperar(s);
        fl.l = -1, fl.lista.clear();
    };
    auto fl_empezar = [&](int l, const std::vector<int>& u) -> bool {
        if (!fl.mem) {
            fl.mem = static_cast<uint8_t*>(VirtualAlloc(nullptr, static_cast<size_t>(FL) * R, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            if (!fl.mem) return false;
            for (auto& e : fl.ev) e = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        }
        fl_terminar();
        fl.l = l, fl.lista = u, fl.mal = false;
        for (size_t k = 0; k < u.size() && k < static_cast<size_t>(FL); ++k) fl_pedir(k);
        return !fl.mal;
    };
    auto fl_tomar = [&](int k) -> const uint8_t* {
        const double a = ahora();
        const size_t sig = static_cast<size_t>(k) - 1 + FL;
        if (k > 0 && sig < fl.lista.size()) fl_pedir(sig);
        const int s = k % FL;
        fl_esperar(s);
        s_es += ahora() - a;
        return fl.mal ? nullptr : fl.mem + static_cast<size_t>(s) * R;
    };
    // docs/123: huecos a…b−1 de la capa l: ocupar (y fijar) o devolver al sistema
    auto ocupar = [&](int a, int b) {  // en todas las capas
        const size_t n = static_cast<size_t>(b - a) * R;
        for (int l = 0; l < qwen4::CAPAS; ++l)
            if (!VirtualAlloc(huecos + (static_cast<size_t>(l) * C_tope + a) * R, n, MEM_COMMIT, PAGE_READWRITE)) {
                while (l-- > 0) VirtualFree(huecos + (static_cast<size_t>(l) * C_tope + a) * R, n, MEM_DECOMMIT);
                return false;
            }
        if (op.fijar && op.fijar_cache) {
            SIZE_T mn = 0, mx = 0;
            HANDLE hp = GetCurrentProcess();
            if (GetProcessWorkingSetSize(hp, &mn, &mx)) SetProcessWorkingSetSize(hp, mn + qwen4::CAPAS * n, mx + qwen4::CAPAS * n);
            for (int l = 0; l < qwen4::CAPAS; ++l) {
                uint8_t* p = huecos + (static_cast<size_t>(l) * C_tope + a) * R;
                for (size_t o = 0; o < n; o += 4096) p[o] = 0;
                VirtualLock(p, n);
            }
        }
        return true;
    };
    auto redimensionar = [&](int nuevo) {
        const int C = cachec[0].C;
        if (nuevo == C || nuevo < 8 || nuevo > C_tope) return;
        const double a = ahora();
        for (int e : pre_lista) pre_hueco[e] = -1;  // lo preparado en la pasada anterior ya se usó
        pre_lista.clear(), pre_l = -1;
        if (nuevo > C) {
            if (!ocupar(C, nuevo)) return;  // el sistema no la da: se queda como está
            for (auto& c : cachec) c.redimensionar(nuevo, op.cache_h);
            ++g_ela.subidas;
        } else {
            const size_t n = static_cast<size_t>(C - nuevo) * R;
            for (int l = 0; l < qwen4::CAPAS; ++l) {
                const size_t g0 = static_cast<size_t>(l) * C_tope;
                for (int v = 0; v < C; ++v) esperar_hueco(g0 + v);  // nada en vuelo hacia un hueco que se mueve o se va
                std::vector<char> pt(pred_traido.begin() + static_cast<std::ptrdiff_t>(g0), pred_traido.begin() + static_cast<std::ptrdiff_t>(g0 + C));
                for (const auto& [de, en] : cachec[l].redimensionar(nuevo, op.cache_h)) {
                    std::memcpy(huecos + (g0 + en) * R, huecos + (g0 + de) * R, R);
                    pred_traido[g0 + en] = pt[static_cast<size_t>(de)];
                }
                for (int v = nuevo; v < C; ++v) pred_traido[g0 + v] = 0;
                VirtualFree(huecos + (g0 + nuevo) * R, n, MEM_DECOMMIT);
            }
            if (op.fijar && op.fijar_cache) {
                SIZE_T mn = 0, mx = 0;
                HANDLE hp = GetCurrentProcess();
                if (GetProcessWorkingSetSize(hp, &mn, &mx) && mn > qwen4::CAPAS * n) SetProcessWorkingSetSize(hp, mn - qwen4::CAPAS * n, mx - qwen4::CAPAS * n);
            }
            ++g_ela.bajadas;
        }
        g_ela.C = nuevo;
        if (Q.cabida_expertos > 0) Q.cabida_expertos = nuevo;
        g_ela.s_peor = std::max(g_ela.s_peor, ahora() - a);
    };
    // docs/128: tras un fallo de lectura que no se arregló, lo que haya en la caché no es de fiar: se vacía y la pasada siguiente
    // vuelve a leer del disco. Antes el motor se quedaba contestando «fallo» hasta reiniciarlo.
    auto recuperar = [&] {
        if (!es_error || !op.servidor) return;  // en las medidas, un fallo sigue contando hasta el final
        for (int k = 0; k < static_cast<int>(peticiones.size()); ++k) esperar_peticion(k);
        for (int e : pre_lista) pre_hueco[e] = -1;
        pre_lista.clear(), pre_l = -1;
        const int C = cachec[0].C;
        for (auto& c : cachec) c.iniciar(C, qwen4::EXPERTOS, c.pol, op.cache_h);
        std::fill(pred_traido.begin(), pred_traido.end(), char(0));
        es_error = false;
        std::printf("[disco: caché de expertos vaciada tras el fallo; se vuelve a intentar]\n");
    };
    Q.al_empezar = recuperar;
    std::mt19937 az_ela(123);
    if (op.elastica && op.cache > 0) {
        MEMORYSTATUSEX m0{};
        m0.dwLength = sizeof m0;
        GlobalMemoryStatusEx(&m0);
        g_ela.R.preparar(m0.ullTotalPhys / 1048576.0, qwen4::CAPAS * (R / 1048576.0), 8, qwen4::EXPERTOS);
        if (const char* s = std::getenv("NG_ELASTICA_SUELO_MB")) {  // para ensayar la decisión en un equipo con poca RAM
            const double d = g_ela.R.techo_mb - g_ela.R.suelo_mb;
            g_ela.R.suelo_mb = std::atof(s), g_ela.R.techo_mb = g_ela.R.suelo_mb + d;
        }
        g_ela.C = op.cache;
        g_ela.paso = [&] {
            if (op.elastica == 2) { redimensionar(8 + static_cast<int>(az_ela() % 5)); return; }
            const double t = ahora();
            if (t - g_ela.t < 0.25) return;
            g_ela.t = t;
            MEMORYSTATUSEX ms{};
            ms.dwLength = sizeof ms;
            if (!GlobalMemoryStatusEx(&ms)) return;
            g_ela.libre_mb = ms.ullAvailPhys / 1048576.0;
            // lo denso que falta por cargar ya tiene dueño: no se crece con esa RAM (tampoco se suelta por ella)
            const double pend = static_cast<double>(Q.residente_pendiente()) / 1048576.0;
            const double l = g_ela.libre_mb < g_ela.R.suelo_mb ? g_ela.libre_mb : std::max(g_ela.R.suelo_mb, g_ela.libre_mb - pend);
            // lo que tienen pedido los demás, en RAM o en disco: no baja porque el sistema los recorte
            double otros = -1;
#ifdef _WIN32
            PROCESS_MEMORY_COUNTERS pm{};
            pm.cb = sizeof pm;
            if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof pm))
                otros = (static_cast<double>(ms.ullTotalPageFile) - static_cast<double>(ms.ullAvailPageFile) - static_cast<double>(pm.PagefileUsage)) / 1048576.0;
#else
            if (ms.ullTotalPageFile)
                otros = (static_cast<double>(ms.ullTotalPageFile) - static_cast<double>(ms.ullAvailPageFile)) / 1048576.0 - cachec[0].C * g_ela.R.p_mb;
#endif
            g_ela.otros_mb = otros;
            redimensionar(g_ela.R.decidir(cachec[0].C, l, t, otros));
        };
        Q.al_empezar = [recuperar] { recuperar(), g_ela.paso(); };
        if (op.elastica == 2) std::printf("caché de expertos con tamaños al azar en cada pasada (--ram-vaiven)\n");
        else
            std::printf("RAM elástica (docs/123): caché de expertos desde %d por capa; crece si sobran %.0f MB libres y suelta si quedan menos de %.0f\n", op.cache, g_ela.R.techo_mb + 2 * g_ela.R.p_mb,
                        g_ela.R.suelo_mb);
    }
    if (!op.expertos.empty() || ngc) {
        buf = static_cast<uint8_t*>(VirtualAlloc(nullptr, 8 * R, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        if (!buf) { std::printf("no hay memoria para leer los expertos\n"); return 1; }
        q9::Cabecera c{};
        if (ngc) {
            for (int l = 0; l < qwen4::CAPAS; ++l) {
                const auto& x = F.exps[l];
                if (x.paso != R || x.pos % 4096) { std::printf("expertos de la capa %d: paso %llu o posición sin alinear\n", l, static_cast<unsigned long long>(x.paso)); return 1; }
                if (!hs.count(x.archivo)) {
                    hs[x.archivo] = CreateFileA(F.ruta(x.archivo).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, banderas, nullptr);
                    if (hs[x.archivo] == INVALID_HANDLE_VALUE) { std::printf("no se puede abrir %s\n", F.ruta(x.archivo).c_str()); return 1; }
                }
            }
            std::snprintf(c.metodo, sizeof c.metodo, "%s", F.C.meta(bx == 4 ? "q4e.metodo" : "q9.metodo").substr(0, 63).c_str());
            std::printf("expertos %s del índice: %zu archivos\n", bx == 4 ? ".q4e" : ".q9", hs.size());
            // motor 119 (docs/110 §4): la tabla de niveles va en la página de cabecera de cada archivo .q4e; todos deben traer la misma
            if (bx == 4 && buf) {
                bool primero = true;
                for (const auto& [nombre_a, h] : hs) {
                    int8_t t[16];
                    if (!leer_en(h, 0, buf, 4096)) { std::printf("no se puede leer la cabecera del archivo de expertos %s\n", F.ruta(nombre_a).c_str()); return 1; }  // docs/128: no es «sin tabla»
                    const bool hay = q4e::leer_niveles(buf, t);
                    if (primero) {
                        g_hay_niveles4 = hay;
                        if (hay) std::memcpy(g_niveles4, t, 16);
                        primero = false;
                    } else if (hay != g_hay_niveles4 || (hay && std::memcmp(t, g_niveles4, 16) != 0)) {
                        std::printf("los archivos de expertos del índice no traen la misma tabla de niveles\n");
                        return 1;
                    }
                }
            }
        } else {
            hq = CreateFileA(op.expertos.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, banderas, nullptr);
            if (hq == INVALID_HANDLE_VALUE || !buf || !leer_en(hq, 0, buf, 4096)) { std::printf("no se puede leer %s\n", op.expertos.c_str()); return 1; }
            std::memcpy(&c, buf, sizeof c);
            if (c.magia != (bx == 4 ? q4e::MAGIA : q9::MAGIA) || static_cast<uint64_t>(c.registro) != R) { std::printf("archivo de expertos no válido\n"); return 1; }
            if (bx == 4) g_hay_niveles4 = q4e::leer_niveles(buf, g_niveles4);  // motor 119 (docs/110 §4)
        }
        if (op.cache > 0 && op.elastica) {  // docs/123
            huecos = static_cast<uint8_t*>(VirtualAlloc(nullptr, static_cast<size_t>(qwen4::CAPAS) * C_tope * R, MEM_RESERVE, PAGE_READWRITE));
            if (!huecos || !ocupar(0, op.cache)) { std::printf("no hay memoria para la caché elástica: arranca sin --ram-elastica\n"); return 1; }
        } else if (op.cache > 0) {
            const size_t bytes = static_cast<size_t>(qwen4::CAPAS) * op.cache * R;
            huecos = static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
            if (!huecos) { std::printf("no hay memoria para la caché\n"); return 1; }
            // calentar al cargar (docs/26): tocar cada página y fijarla, con el mínimo de memoria del proceso subido en lo
            // mismo, para que al fijar después lo residente Windows no recorte la caché (fallos de página en el cálculo)
            if (op.fijar && op.fijar_cache) {
                const double a = ahora();
                SIZE_T mn = 0, mx = 0;
                HANDLE hp = GetCurrentProcess();
                bool ok = GetProcessWorkingSetSize(hp, &mn, &mx) && SetProcessWorkingSetSize(hp, mn + bytes + (32u << 20), mx + bytes + (32u << 20));
                for (size_t o = 0; o < bytes; o += 4096) huecos[o] = 0;
                ok = ok && VirtualLock(huecos, bytes);
                std::printf("caché de expertos %s (%.0f MB) en %.2f s\n", ok ? "tocada y fijada" : "tocada, SIN fijar", bytes / 1048576.0, ahora() - a);
            }
        }
        const std::string metodo = ngc ? F.C.meta(bx == 4 ? "q4e.metodo" : "q9.metodo") : std::string(c.metodo, strnlen(c.metodo, sizeof c.metodo));
        std::printf("expertos de %s: %s (%s), caché %d por capa (%.0f MB)", bx == 4 ? "4 bits (docs/61)" : "9 niveles", ngc ? "del índice" : op.expertos.c_str(),
                    metodo.c_str(), op.cache, qwen4::CAPAS * op.cache * R / 1e6);
        if (op.cache > 0) {
            if (op.cache_lru) std::printf(", LRU");
            else std::printf(", frecuencia con decaimiento (h = %.0f pasadas)", cachec[0].h);
        }
        std::printf("\n");
        Q.girados = true;
        Q.bits_expertos = bx;
        if (bx == 4 && g_hay_niveles4) {  // motor 119 (docs/110 §4)
            Q.niveles4 = g_niveles4;
            std::printf("expertos de 4 bits con niveles no uniformes (docs/110 §4): %d %d %d %d %d %d %d %d | %d %d %d %d %d %d %d %d\n", g_niveles4[0], g_niveles4[1], g_niveles4[2], g_niveles4[3],
                        g_niveles4[4], g_niveles4[5], g_niveles4[6], g_niveles4[7], g_niveles4[8], g_niveles4[9], g_niveles4[10], g_niveles4[11], g_niveles4[12], g_niveles4[13], g_niveles4[14],
                        g_niveles4[15]);
        }
        // motor 118 (docs/110 §8): los expertos promovidos a 8 bits, proyectados en memoria (Windows trae y suelta sus
        // páginas según se usen). La tabla dice qué registro es el de cada (capa, experto), o −1.
        if (!op.expertos8.empty()) {
            if (bx != 4) { std::printf("--expertos8 sólo con los expertos de 4 bits\n"); return 1; }
            const q4e::Forma8 f8;
            HANDLE h8 = CreateFileA(op.expertos8.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            LARGE_INTEGER tam{};
            const bool abierto = h8 != INVALID_HANDLE_VALUE && GetFileSizeEx(h8, &tam);
            HANDLE m8 = abierto ? CreateFileMappingA(h8, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
            const uint8_t* v8 = m8 ? static_cast<const uint8_t*>(MapViewOfFile(m8, FILE_MAP_READ, 0, 0, 0)) : nullptr;
            q4e::Cabecera8 c8{};
            if (v8 && static_cast<uint64_t>(tam.QuadPart) >= f8.datos()) std::memcpy(&c8, v8, sizeof c8);
            if (!v8 || c8.magia != q4e::MAGIA8 || c8.registro != f8.registro() || c8.datos != f8.datos() || c8.capas != qwen4::CAPAS || c8.expertos != qwen4::EXPERTOS || c8.promovidos < 0 ||
                static_cast<uint64_t>(tam.QuadPart) < f8.datos() + static_cast<uint64_t>(c8.promovidos) * f8.registro()) {
                std::printf("archivo de expertos promovidos no válido: %s\n", op.expertos8.c_str());
                return 1;
            }
            const int32_t* t8 = reinterpret_cast<const int32_t*>(v8 + 4096);
            const int32_t n8 = c8.promovidos;
            Q.experto8 = [v8, t8, f8, n8](int l, int e) -> const uint8_t* {
                const int32_t k = t8[static_cast<size_t>(l) * qwen4::EXPERTOS + e];
                return k < 0 || k >= n8 ? nullptr : v8 + f8.datos() + static_cast<uint64_t>(k) * f8.registro();
            };
            std::printf("expertos promovidos a 8 bits (docs/110 §8): %s, %d expertos (%s), %.2f GB proyectados en memoria\n", op.expertos8.c_str(), n8,
                        std::string(c8.metodo, strnlen(c8.metodo, sizeof c8.metodo)).c_str(), tam.QuadPart / 1e9);
        }
        auto leer = [&](int l, int e0, int k, uint8_t* d) {  // k registros seguidos
            const double a = ahora();
            const auto [h, p] = pos_experto(l, e0);
            const bool ok = leer_en(h, p, d, static_cast<DWORD>(k * R));
            ++lecturas, s_es += ahora() - a;
            return ok;
        };
        auto desempaquetar = [&](const uint8_t* r, float* gu, float* dn) {
            const double a = ahora();
            desempaquetar_experto(bx, r, gu, dn);
            s_des += ahora() - a;
        };
        // los registros e0…e0+n_−1 (de la caché o leídos ahora): punteros válidos hasta la llamada siguiente
        auto obtener = [&, leer](int l, int e0, int n_, std::vector<const uint8_t*>& regs) mutable {
            regs.assign(n_, nullptr);
            if (op.cache <= 0) {
                if (!leer(l, e0, n_, buf)) return false;
                for (int k = 0; k < n_; ++k) regs[k] = buf + k * R;
                fallos += n_;
                return true;
            }
            const size_t g0 = static_cast<size_t>(l) * C_tope;
            if (pre_l == l) {  // capa preparada al anunciarla: sólo esperar a las lecturas que sigan en curso
                const double a = ahora();
                bool ok = !es_error;
                for (int k = 0; k < n_ && ok; ++k) {
                    const int e = e0 + k;
                    if (pre_hueco[e] < 0) { ok = false; break; }  // no anunciado o pedido con error
                    esperar_hueco(g0 + pre_hueco[e]);
                    regs[k] = huecos + (g0 + pre_hueco[e]) * R;
                }
                s_es += ahora() - a;
                return ok && !es_error;
            }
            auto& L = cachec[l];
            L.llamar(e0);
            std::vector<int> sitio(n_, -1);
            for (int k = 0; k < n_; ++k)
                if ((sitio[k] = L.buscar(e0 + k)) >= 0) {  // los aciertos se marcan antes de echar a nadie
                    ++aciertos;
                    if (pred_traido[g0 + sitio[k]]) ++pred_utiles, pred_traido[g0 + sitio[k]] = 0;
                    const double a = ahora();
                    esperar_hueco(g0 + sitio[k]);  // traído por predicción: puede seguir leyéndose
                    s_es += ahora() - a;
                }
            // los que faltan, en tramos seguidos: una lectura por tramo
            for (int k = 0; k < n_;) {
                if (sitio[k] >= 0) { ++k; continue; }
                int j = k;
                while (j < n_ && sitio[j] < 0) ++j;
                if (!leer(l, e0 + k, j - k, buf)) return false;
                for (int m = k; m < j; ++m) {
                    const int v = L.meter(e0 + m);  // nunca uno de esta llamada
                    if (v < 0) return false;
                    esperar_hueco(g0 + v), pred_traido[g0 + v] = 0;  // nada en vuelo hacia ese hueco
                    std::memcpy(huecos + (g0 + v) * R, buf + (m - k) * R, R);
                    sitio[m] = v, ++fallos;
                }
                k = j;
            }
            for (int k = 0; k < n_; ++k) regs[k] = huecos + (g0 + sitio[k]) * R;
            return !es_error;
        };
        // leer, desempaquetar y obtener viven en este bloque: se copian (lo demás está en el ámbito de la función)
        Q.fuente_expertos = [obtener, desempaquetar, &Q](int l, int e0, int n_, float* gu, float* dn) mutable {
            const size_t fg = static_cast<size_t>(2) * qwen4::INTER * qwen4::D, fd = static_cast<size_t>(qwen4::D) * qwen4::INTER;
            std::vector<const uint8_t*> regs;
            if (!obtener(l, e0, n_, regs)) return false;
            for (int k = 0; k < n_; ++k) {
                // motor 118 (docs/110 §8): el experto promovido también en el camino en float, para que todos los caminos usen los mismos pesos
                if (const uint8_t* r8 = Q.experto8 ? Q.experto8(l, e0 + k) : nullptr) {
                    q4e::desempaquetar8(r8, 2 * qwen4::INTER, qwen4::D, gu + k * fg);
                    q4e::desempaquetar8(r8 + q4e::Forma8{}.bytes_gu(), qwen4::D, qwen4::INTER, dn + k * fd);
                } else desempaquetar(regs[k], gu + k * fg, dn + k * fd);
            }
            return true;
        };
        if (!op.desempaquetar) Q.fuente_empaquetada = obtener;  // con ≤ 4 tokens, producto directo (docs/18)
        if (!op.desempaquetar && bx == 4 && (op.lectura_capas > 0 || op.probar_capas > 0 || !op.mtp.empty())) {  // docs/107 §8
            Q.flujo_empezar = fl_empezar;
            Q.flujo_tomar = fl_tomar;
            Q.flujo_terminar = fl_terminar;
        }
        if (op.cache > 0)
            Q.anunciar_expertos = [&](int l, const std::vector<int>& u) {
                auto& L = cachec[l];
                // medida de la predicción hecha en capas anteriores (antes de tocar la caché)
                for (int d = 1; d <= 2; ++d) {
                    auto& P = prediccion[d][static_cast<size_t>(l)];
                    if (P.empty()) continue;
                    std::vector<int> puesto(qwen4::EXPERTOS, 1 << 20);
                    for (size_t j = 0; j < P.size(); ++j) puesto[P[j]] = static_cast<int>(j);
                    for (int e : u) {
                        const bool falta = L.donde[e] < 0 || pred_traido[static_cast<size_t>(l) * C_tope + L.donde[e]];
                        ++med_todos[d], med_faltan[d] += falta;
                        for (int i = 0; i < 5; ++i)
                            if (puesto[e] < KS[i]) ++med_ac_todos[d][i], med_ac_faltan[d][i] += falta;
                    }
                    P.clear();
                }
                L.anunciar(u);
                for (int e : pre_lista) pre_hueco[e] = -1;
                pre_lista.clear(), pre_l = -1;
                if (!op.es_paralela || u.empty() || static_cast<int>(u.size()) > L.C) return;  // no caben todos: tramo a tramo
                const double a = ahora();
                const size_t g0 = static_cast<size_t>(l) * C_tope;
                L.llamar(u[0]);  // la capa entera es UNA llamada: nadie de la capa echa a otro de la capa
                for (int e : u) {
                    pre_lista.push_back(e);
                    if ((pre_hueco[e] = L.buscar(e)) >= 0) {  // los aciertos se marcan antes de echar a nadie
                        ++aciertos;
                        if (pred_traido[g0 + pre_hueco[e]]) ++pred_utiles, pred_traido[g0 + pre_hueco[e]] = 0;
                    }
                }
                int k = 0;
                for (int e : u) {
                    if (pre_hueco[e] >= 0) continue;
                    const int v = L.meter(e);
                    if (v < 0) { es_error = true; break; }  // imposible con u ≤ C
                    pred_traido[g0 + v] = 0;
                    pedir(l, v, e);
                    pre_hueco[e] = v, ++fallos, ++k;
                }
                if (k) ++lotes, en_lote += static_cast<uint64_t>(k);
                pre_l = l;
                s_es += ahora() - a;
            };
        // §1: estado de un experto de la capa preparada
        if (op.cache > 0 && op.es_paralela && op.primero_listos)
            Q.estado_experto = [&](int l, int e) -> int {
                if (pre_l != l || pre_hueco[e] < 0) return -1;
                return hueco_listo(static_cast<size_t>(l) * C_tope + pre_hueco[e]) ? 1 : 0;
            };
        // §2: predicción de las capas siguientes; con --predecir K, se traen los K primeros de la distancia elegida
        if (op.cache > 0 && (op.predecir_k > 0 || op.predecir_medir))
            Q.predecir_expertos = [&](int m, int d, const std::vector<int>& lista) {
                if (op.predecir_medir) prediccion[d][static_cast<size_t>(m)] = lista;
                if (op.predecir_k <= 0 || d != op.predecir_d || lista.empty()) return;
                const double a = ahora();
                auto& L = cachec[m];
                L.llamar(lista[0]);  // los traídos ahora no se echan entre sí
                const size_t g0 = static_cast<size_t>(m) * C_tope;
                const int k = std::min<int>(op.predecir_k, static_cast<int>(lista.size()));
                for (int i = 0; i < k; ++i) {
                    const int e = lista[static_cast<size_t>(i)];
                    if (L.donde[e] >= 0) continue;
                    const int v = L.meter(e, false);  // no cuenta como uso hasta que se pida de verdad
                    if (v < 0) break;
                    pedir(m, v, e);
                    pred_traido[g0 + v] = 1, ++pred_leidos;
                }
                s_es += ahora() - a;
            };
        std::printf("expertos con ≤ 16 tokens en la pasada: %s\n", op.desempaquetar ? "desempaquetar a float" : "producto directo sobre los 9 niveles");
        Q.expertos_i16 = op.expertos_i16;
        Q.denso_i16 = op.denso_i16;
        if (op.denso_i16) std::printf("lo denso int8 de las capas con activaciones int16 por bloques de 64 (docs/52)\n");
        if (op.expertos_i16) std::printf("expertos de 9 niveles con activaciones int16%s (docs/46)\n", op.expertos_i16 == 2 ? ", alto + bajo" : "");
    }
    if (!cargar_lineal4(op.lineal4, Q)) return 1;
    encender_video(Q, op.gpu_expertos);  // docs/120
    // docs/30 §1: Freivalds sobre los logits (semilla imprevisible: la comprobación es contra fallos, no contra nadie)
    ng::Freivalds FV;
    int ver_hechas = 0, ver_saltos = 0;
    double ver_razon = 0, ver_tol = 0, ver_s0 = 0;
    if (op.comprobar) {
        std::random_device rd;
        Q.verificar_semilla = (static_cast<uint64_t>(rd()) << 32) ^ rd();
        Q.verificar_logits = &FV;
        FV.lambda = op.comprobar_lambda;
        std::printf("comprobación de Freivalds de los logits (docs/30 §1): k = %d vectores, λ = %.3g\n", FV.k, FV.lambda);
    }
    // docs/32 §4: certificado de la decisión
    ng::Certificado CE;
    int cer_hechos = 0, cer_si = 0;
    double cer_peor_err = 0, cer_min_holgura = 1e300, cer_rb = 0, cer_s0 = 0;
    long cm_total = 0, cm_c0 = 0, cm_c1 = 0, cm_cubiertos = 0;  // docs/34 §2
    double cm_s_prep = 0, cm_s_sem = 0, cm_s_ref = 0, cm_banda = 0, cm_insg0 = 0, cm_insg1 = 0, cm_refin = 0;
    int cm_pasos = 0;
    if (op.certificar) {
        Q.certificar = &CE;
        std::printf("certificado de la decisión (docs/32 §4): cota de Higham por profundidad del núcleo, en dos niveles\n");
    }
    // docs/32 §2: traza de estados (huella + bosquejo por punto) y, para probar la bisección, un bit cambiado
    traza::Escritor TE;
    traza::Bosquejo BQ(qwen4::D);
    traza::Paso tp;
    int paso_actual = 0;
    bool contrafactual = false;  // las pasadas de --atribuir-total no se trazan ni se perturban
    const bool trazar = !op.traza_estados.empty();
    if (trazar && !TE.abrir(op.traza_estados)) { std::printf("no se puede escribir %s\n", op.traza_estados.c_str()); return 1; }
    // docs/34 §3: el registro de Merkle (archivo nuevo: no se sobrescribe ninguno) y las raíces publicadas en <archivo>.raices
    const bool registrar = !op.registro.empty();
    std::FILE* frg = nullptr;
    std::FILE* frz = nullptr;
    piezas::Arbol ARG;
    piezas::PasoRegistro prg;
    double rg_s = 0;
    std::vector<piezas::Hash> rg_raices;
    if (registrar) {
        if (std::FILE* e = std::fopen(op.registro.c_str(), "rb")) {
            std::fclose(e);
            std::printf("%s ya existe: el registro va a un archivo nuevo\n", op.registro.c_str());
            return 1;
        }
        frg = std::fopen(op.registro.c_str(), "wb"), frz = std::fopen((op.registro + ".raices").c_str(), "wb");
        if (!frg || !frz) { std::printf("no se puede escribir %s\n", op.registro.c_str()); return 1; }
        std::printf("registro de Merkle (docs/34 §3): %s (raíces publicadas en %s.raices)\n", op.registro.c_str(), op.registro.c_str());
    }
    if (trazar || op.pert_paso >= 0 || registrar)
        Q.al_estado = [&](int l, int punto, std::vector<float>& xx, int T) {
            if (contrafactual) return;
            if (paso_actual == op.pert_paso && l == op.pert_capa && punto == op.pert_punto) {
                uint32_t b;
                float& v = xx[static_cast<size_t>(T - 1) * qwen4::D];
                std::memcpy(&b, &v, 4), b ^= 1u, std::memcpy(&v, &b, 4);
                std::printf("   (perturbado: paso %d, capa %d, punto %d, bit bajo de x[0])\n", paso_actual, l, punto);
            }
            if (trazar) tp.p.push_back(BQ.punto(xx.data(), T));
            if (registrar) {  // el estado tal como sigue la pasada (tras la perturbación, si la hay)
                const double a = ahora();
                prg.estados.push_back(piezas::hash_hoja(xx.data(), static_cast<size_t>(T) * qwen4::D * sizeof(float)));
                rg_s += ahora() - a;
            }
        };
    if (trazar) std::printf("traza de estados (docs/32 §2): %s, %d puntos por paso\n", op.traza_estados.c_str(), 2 * qwen4::CAPAS + 1);
    // docs/32 §3: atribución directa
    // (docs/33 §2: más el efecto lineal de la pasada hacia atrás y su comprobación por diferencias centradas)
    struct ParAt {
        double dla = 0, directo = 0, total = 0, lineal = 0, hibrido = 0;
        bool hay_directo = false, hay_total = false, hay_lineal = false;
        int rutas = 0;  // capas cuyos 8 expertos (de la última fila) cambian al quitarlo
        // docs/34 §1: capas que cambian de verdad (bit m) y las predichas con κ = 1, ½, ¼; los dos estimadores con salto
        uint64_t real = 0, pred[3] = {0, 0, 0};
        double con_saltos = 0, oraculo = 0;
        bool hay_saltos = false;
    };
    const double KAPPA[3] = {1.0, 0.5, 0.25};
    std::vector<double> mg_pred, mg_real;  // Δ margen predicho y real, en las capas antes del primer cambio de ruta
    int sl_cambios = 0, sl_intercambios = 0;  // capas que cambian al rehacer; de ellas, las que son justo a ↔ b
    double rk_crib[3][3] = {}, rk_salt[3] = {};  // ordenación del cribado (por κ) y del híbrido con saltos (κ = 1), por k
    std::vector<ParAt> pares;
    double at_ident = 0;
    double at_tipo[5] = {0, 0, 0, 0, 0};
    int at_pasos = 0;
    // docs/33 §2: tiempos, comprobación de la derivada y ordenación (k = 4, 8, 16: cuántos del top-k exacto encuentra
    // cada orden, y qué parte de la masa del top-k exacto recoge)
    double at_s_atras = 0, at_s_total = 0, at_s_hib = 0;
    int at_n_atras = 0, at_n_total = 0;
    std::vector<double> der_rel;
    int der_saltos = 0;
    const int KS3[3] = {4, 8, 16};
    double rk_lin[3] = {0, 0, 0}, rk_dla[3] = {0, 0, 0}, ms_lin[3] = {0, 0, 0}, ms_dla[3] = {0, 0, 0}, rk_hib[3] = {0, 0, 0}, ms_hib[3] = {0, 0, 0};
    int rk_pasos = 0;
    if (op.atribuir > 0)
        std::printf("atribución directa (docs/32 §3) en los %d primeros pasos; efecto total de %s%s\n", op.atribuir,
                    op.atribuir_total < 0 ? "todos" : ("los " + std::to_string(op.atribuir_total) + " mayores").c_str(),
                    op.gradiente ? "; efecto lineal de todos con la pasada hacia atrás (docs/33 §2), que elige los mayores" : "");
    // docs/53: el híbrido
    memoria::Calibracion hcal;
    std::unique_ptr<memoria::MemoriaKN> HM;
    std::vector<char> h_visto;
    uint64_t h_abiertos = 0, h_cambios = 0, h_pasos = 0;
    double h_s = 0;
    std::vector<float> h_z, h_zmix;
    if (op.m_T > 0 && (op.verificar.size() || op.comprobar || op.certificar || op.atribuir || op.cm_semillas)) {
        std::printf("--muestrear no se combina con --verificar/--comprobar/--certificar/--atribuir\n");
        return 1;
    }
    if (op.m_T > 0)
        std::printf("muestreo (docs/53 §7): T = %g, top-k %d, top-p %g, min-p %g, semilla %llu; pasada completa de lm_head en cada paso\n", op.m_T, op.m_top_k, op.m_top_p,
                    op.m_min_p, static_cast<unsigned long long>(op.m_semilla));
    if (!op.hibrido.empty()) {
        if (!hcal.leer(op.hibrido.c_str())) { std::printf("--hibrido: %s no es una calibración\n", op.hibrido.c_str()); return 1; }
        if (op.verificar.size() || op.comprobar || op.certificar || op.atribuir || op.cm_semillas) { std::printf("--hibrido no se combina con --verificar/--comprobar/--certificar/--atribuir\n"); return 1; }
        const double a = ahora();
        HM = std::make_unique<memoria::MemoriaKN>(hcal.N);
        h_visto.assign(memoria::BOS + 1, 0);
        const size_t H = std::min(op.hibrido_historia, desde);
        const auto hi = H ? tk.codificar(leer_texto(rtexto, desde - H, H)) : std::vector<int>{};
        auto meter = [&](int v) {
            HM->anadir(v);
            if (v >= 0 && v <= memoria::BOS) h_visto[v] = 1;
        };
        for (int v : hi) meter(v);
        for (int v : ids) meter(v);
        std::printf("híbrido (docs/53): memoria Kneser–Ney entera de orden %d con %zu tokens de historia (%zu bytes) + el prompt, %zu ids vistos, %.0f MB, en %.2f s; "
                    "Λ por cubo", hcal.N, hi.size(), H, HM->vistos().size(), HM->bytes() / 1048576.0, ahora() - a);
        for (double l : hcal.lambda) std::printf(" %.4f", l);
        std::printf("; pasada completa de lm_head y mezcla cuando el cubo ≥ %d\n", op.hibrido_cubo_min);
    }
    if (!op.lista.empty()) {  // docs/58 §lista: puntuar varias secuencias en un proceso
        if (HM || op.m_T > 0 || op.certificar || op.comprobar || op.atribuir || !op.verificar.empty() || !op.prompts.empty()) {
            std::printf("--lista sólo con la pasada simple\n");
            return 1;
        }
        std::ifstream fl(op.lista);
        if (!fl) { std::printf("no se pudo abrir %s\n", op.lista.c_str()); return 1; }
        std::string linea;
        int hechas = 0, saltadas = 0;
        long tokens = 0;
        double s_tot = 0;
        bool calentado = false;
        uint64_t hp = 0xcbf29ce484222325ull;
        nxlm2::Modelo Dref;  // docs/59 (antes que Qr)
        std::unique_ptr<qwen4::Modelo> Qr;
        long r_pos = 0, r_cambios = 0, r_pos_gen = 0, r_cambios_gen = 0;
        double r_dlp = 0, r_dlp_max = 0;
        if (!op.cabeza_ref.empty()) {
            if (abrir(Dref, op.cabeza_ref.c_str())) return 1;
            const auto* t = Dref.buscar("lm_head.weight");
            if (!t) { std::printf("--cabeza-ref: %s no tiene lm_head.weight\n", op.cabeza_ref.c_str()); return 1; }
            Qr = std::make_unique<qwen4::Modelo>(ngc ? F.principal : M);
            Qr->denso = &Dref;
            std::printf("lm_head de referencia (docs/59): %s, formato %s\n", op.cabeza_ref.c_str(),
                        t->formato == nxlm2::Formato::bf16 ? "bf16" : t->formato == nxlm2::Formato::int8g64 ? "int8g64" : "otro");
        }
        while (std::getline(fl, linea)) {
            if (!linea.empty() && linea.back() == '\r') linea.pop_back();
            if (linea.empty() || linea[0] == '#') continue;
            std::stringstream ss(linea);
            std::string nombre, nada, resto;
            if (!std::getline(ss, nombre, '\t') || !std::getline(ss, nada, '\t') || !std::getline(ss, resto)) { std::printf("línea mal formada: %s\n", linea.c_str()); return 1; }
            const std::string rlp = op.lista_dir + "/" + nombre + ".lp", rtk = op.lista_dir + "/" + nombre + ".topk";
            auto existe = [](const std::string& r) {
                std::FILE* e = std::fopen(r.c_str(), "rb");
                if (e) std::fclose(e);
                return e != nullptr;
            };
            if (existe(rlp) && (op.lista_k <= 0 || existe(rtk))) { ++saltadas; continue; }
            if (existe(rlp) || (op.lista_k > 0 && existe(rtk))) { std::printf("%s: sólo está uno de .lp/.topk; no se sobrescribe\n", nombre.c_str()); return 1; }
            std::vector<int> v;
            std::stringstream si(resto);
            for (long w; si >> w;) {
                if (w < 0 || w >= qwen4::VOCAB) { std::printf("%s: id fuera del vocabulario\n", nombre.c_str()); return 1; }
                v.push_back(static_cast<int>(w));
            }
            if (v.size() < 2) { std::printf("%s: secuencia corta\n", nombre.c_str()); return 1; }
            const int T = static_cast<int>(v.size()) - 1;
            const double a = ahora();
            const double l0 = Q.med.s_leer, c0 = Q.med.s_calc;
            qwen4::Estado Ep;
            Ep.iniciar();
            std::vector<float> xs;
            std::vector<double> lps;
            std::vector<int> mjs;
            if (!Q.adelante(Ep, std::vector<int>(v.begin(), v.begin() + T), xs)) { std::printf("fallo en %s\n", nombre.c_str()); return 1; }
            if (!calentado && op.calentar) Q.calentar_residentes(), calentado = true;
            if (!Q.cabeza(xs, T, std::vector<int>(v.begin() + 1, v.end()), lps, mjs)) { std::printf("fallo en lm_head (%s)\n", nombre.c_str()); return 1; }
            huella(hp, xs);
            if (Qr) {  // docs/59: el mismo x por el lm_head de referencia
                std::vector<double> lpr;
                std::vector<int> mjr;
                if (!Qr->cabeza(xs, T, std::vector<int>(v.begin() + 1, v.end()), lpr, mjr)) { std::printf("fallo en el lm_head de referencia (%s)\n", nombre.c_str()); return 1; }
                const int P = std::max(1, std::atoi(nada.c_str()));
                int c = 0, cg = 0, ng = 0;
                double d = 0;
                for (int i = 0; i < T; ++i) {
                    const bool cambia = mjr[i] != mjs[i];
                    c += cambia, d += std::fabs(lpr[i] - lps[i]), r_dlp_max = std::max(r_dlp_max, std::fabs(lpr[i] - lps[i]));
                    if (i >= P - 1) ++ng, cg += cambia;
                }
                r_pos += T, r_cambios += c, r_pos_gen += ng, r_cambios_gen += cg, r_dlp += d;
                std::printf("  %s, lm_head de referencia: argmax distinto en %d de %d posiciones (%d de %d en lo generado), |Δ log p| medio %.5f\n", nombre.c_str(), c, T, cg, ng,
                            d / T);
            }
            if (op.lista_k > 0 && escribir_topk(Q, xs, T, op.lista_k, rtk)) return 1;
            if (!escribir(rlp, lps.data(), lps.size() * sizeof(double))) { std::printf("no se pudo escribir %s\n", rlp.c_str()); return 1; }
            double s = 0;
            int ac = 0;
            for (int i = 0; i < T; ++i) s += lps[i], ac += mjs[i] == v[static_cast<size_t>(i) + 1];
            const double dt = ahora() - a;
            s_tot += dt, tokens += T, ++hechas;
            std::printf("%s: %d tokens, log p medio %.4f, argmax = real %d/%d, %.1f s (lectura %.1f, cálculo %.1f)\n", nombre.c_str(), T, s / T, ac, T, dt,
                        Q.med.s_leer - l0, Q.med.s_calc - c0);
            std::fflush(stdout);
        }
        std::printf("\n--lista: %d secuencias puntuadas (%ld tokens) en %.1f s, %d ya hechas; huella de las entradas de lm_head %016llx\n", hechas, tokens, s_tot,
                    saltadas, static_cast<unsigned long long>(hp));
        if (Qr)
            std::printf("lm_head de referencia (docs/59): argmax distinto en %ld de %ld posiciones (%.3f %%), en lo generado %ld de %ld (%.3f %%); |Δ log p| medio %.5f, máx %.4f\n",
                        r_cambios, r_pos, 100.0 * r_cambios / std::max(1L, r_pos), r_cambios_gen, r_pos_gen, 100.0 * r_cambios_gen / std::max(1L, r_pos_gen),
                        r_dlp / std::max(1L, r_pos), r_dlp_max);
        return 0;
    }
    if (op.probar_capas > 0) {  // docs/107: tramos (como siempre) / tramos con producto directo / capas, sobre el mismo texto
        const int T = op.probar_capas, TR = op.probar_tramo;
        const auto todo = tk.codificar(leer_texto(rtexto, desde, static_cast<size_t>(T + 2) * 12));
        if (static_cast<int>(todo.size()) < T + 1) { std::printf("texto corto\n"); return 1; }
        const std::vector<int> ids(todo.begin(), todo.begin() + T), obj(todo.begin() + 1, todo.begin() + T + 1);
        struct Res { std::vector<double> lp; std::vector<int> mj; uint64_t hu = 0; bool hecho = false; };
        auto correr = [&](const char* nombre, int modo, int tramo, Res& R) -> bool {
            qwen4::Estado E;
            E.iniciar();
            Q.expertos_directo = modo != 0;
            Q.denso_directo = modo == 3;  // docs/107 §6
            Q.hilos_elementos = modo == 4;  // docs/107 §8
            const auto m0 = Q.med;
            const uint64_t pf0 = fallos_pagina();
            const double a = ahora();
            std::vector<float> xs;
            if (modo >= 2) {
                if (!Q.adelante_capas(E, ids, tramo, xs, true)) return false;
            } else {
                std::vector<float> s;
                for (int a0 = 0; a0 < T; a0 += tramo) {
                    const std::vector<int> tr(ids.begin() + a0, ids.begin() + std::min(T, a0 + tramo));
                    if (!Q.adelante(E, tr, s)) return false;
                    xs.insert(xs.end(), s.begin(), s.end());
                }
            }
            const double t = ahora() - a;
            const auto m1 = Q.med;
            const uint64_t pf = fallos_pagina() - pf0;
            R.hu = 0xcbf29ce484222325ull;
            huella(R.hu, xs);
            Q.expertos_directo = false, Q.denso_directo = false, Q.hilos_elementos = false;  // lm_head como siempre
            if (!Q.cabeza(xs, T, obj, R.lp, R.mj)) return false;
            double s = 0;
            int ac = 0;
            for (int i = 0; i < T; ++i) s += R.lp[static_cast<size_t>(i)], ac += R.mj[static_cast<size_t>(i)] == obj[static_cast<size_t>(i)];
            R.hecho = true;
            std::printf("%-34s %7.1f s  %.4f s/token  (expertos %.1f s, cálculo %.1f s, %llu expertos pedidos, %llu fallos de página)  huella %016llx  log p medio %.5f  argmax = real %d/%d\n",
                        nombre, t, t / T, m1.s_expertos - m0.s_expertos, m1.s_calc - m0.s_calc,
                        static_cast<unsigned long long>(m1.expertos_leidos - m0.expertos_leidos), static_cast<unsigned long long>(pf),
                        static_cast<unsigned long long>(R.hu), s / T, ac, T);
            std::fflush(stdout);
            return true;
        };
        auto comparar = [&](const char* q, const Res& A, const Res& B) {
            int c = 0;
            double d = 0, dm = 0;
            for (int i = 0; i < T; ++i) {
                c += A.mj[static_cast<size_t>(i)] != B.mj[static_cast<size_t>(i)];
                const double e = std::fabs(A.lp[static_cast<size_t>(i)] - B.lp[static_cast<size_t>(i)]);
                d += e, dm = std::max(dm, e);
            }
            std::printf("  %-40s argmax distinto en %d de %d (%.2f %%), |Δ log p| medio %.6f, máx %.5f%s\n", q, c, T, 100.0 * c / T, d / T, dm,
                        A.hu == B.hu ? "  — MISMOS BITS" : "");
        };
        std::printf("docs/107: %d tokens desde el byte %zu, tramos de %d\n", T, desde, TR);
        Res C, A, B, R2, Cd, Ch;
        // docs/107 §6: en qué se va el cálculo de capas (con --probar-perfil)
        auto capas_perfil = [&](const char* nombre, int modo, Res& R) -> bool {
            if (op.probar_perfil) {
                Q.perfil = true, Q.perfil_mm.clear(), Q.perfil_expertos_s = 0, Q.perfil_expertos = 0;
                for (double& s : Q.capas_s) s = 0;
            }
            const double rec0 = Q.med.s_rec;
            if (!correr(nombre, modo, TR, R)) return false;
            if (!op.probar_perfil) return true;
            Q.perfil = false;
            const char* nom[6] = {"PLE (capa 1)", "conexiones hiper", "atención completa (10 capas)", "memoria lineal (30 capas)", "MoE", "copias e inyecciones"};
            std::printf("  por partes:");
            for (int k = 0; k < 6; ++k) std::printf("  %s %.1f s", nom[k], Q.capas_s[k]);
            std::printf("\n  recurrencia de la memoria lineal %.1f s; productos de expertos %.1f s (%llu)\n", Q.med.s_rec - rec0, Q.perfil_expertos_s,
                        static_cast<unsigned long long>(Q.perfil_expertos));
            std::vector<std::pair<std::string, qwen4::Modelo::PerfilMm>> v(Q.perfil_mm.begin(), Q.perfil_mm.end());
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.s > b.second.s; });
            for (const auto& [n, p] : v) std::printf("  %-44s %8.0f llamadas %8.1f s\n", n.c_str(), static_cast<double>(p.llamadas), p.s);
            std::fflush(stdout);
            return true;
        };
        if (!capas_perfil("capas (producto directo)", 2, C)) return 1;
        if (op.probar_denso && !capas_perfil("capas + denso directo", 3, Cd)) return 1;
        if (Cd.hecho) comparar("capas + denso directo frente a capas:", Cd, C);
        if (op.probar_hilos && !capas_perfil("capas + elementos en hilos", 4, Ch)) return 1;  // docs/107 §8
        if (Ch.hecho) comparar("capas + elementos en hilos frente a capas:", Ch, C);
        if (op.probar_solo) return 0;
        if (!correr("tramos (como siempre)", 0, TR, A)) return 1;
        if (Cd.hecho) comparar("capas + denso directo frente a siempre:", Cd, A);
        if (!correr("tramos con producto directo", 1, TR, B)) return 1;
        if (op.probar_ref && !correr("tramos de la mitad (referencia de ruido)", 0, std::max(1, TR / 2), R2)) return 1;
        comparar("capas frente a tramos con producto directo:", C, B);
        comparar("tramos con producto directo frente a siempre:", B, A);
        comparar("capas frente a siempre:", C, A);
        if (R2.hecho) comparar("tramos de la mitad frente a siempre:", R2, A);
        return 0;
    }
    if (op.lectura_capas > 0) {  // docs/107
        Q.expertos_directo = true;
        Q.hilos_elementos = true;  // docs/107 §8: lo elemento a elemento en hilos con ≥ 32 tokens (mismos bits)
        std::printf("[docs/107: mensajes largos capa a capa, en bloques de hasta %d tokens; lo elemento a elemento en hilos]\n", op.lectura_capas);
    }
    if (op.denso_directo) {  // docs/107 §6
        Q.denso_directo = true;
        std::printf("[docs/107 §6: lo denso de 4 bits con el producto entero también con muchos tokens]\n");
    }
    if (op.servidor) {  // docs/66: Quetzal
        if (HM || op.m_T > 0 || op.certificar || op.comprobar || op.atribuir || !op.verificar.empty() || !op.prompts.empty()) {
            std::printf("servidor: sólo con la generación voraz simple\n");
            return 1;
        }
        if (!op.mtp.empty()) {  // docs/122
            Q.cabida_expertos = cachec[0].C;
            Q.en_cache = [&cachec](int l, int e) { return cachec[static_cast<size_t>(l)].donde[static_cast<size_t>(e)] >= 0; };
        }
        return servir_quetzal(Q, tk, op);
    }
    // docs/122: volcado para medir la cabeza MTP aparte (mediciones/mtp_acierto.cpp)
    std::unique_ptr<std::FILE, int (*)(std::FILE*)> f_mtp(op.volcar_mtp.empty() ? nullptr : std::fopen(op.volcar_mtp.c_str(), "wb"), std::fclose);
    if (!op.volcar_mtp.empty() && !f_mtp) { std::printf("no se puede escribir %s\n", op.volcar_mtp.c_str()); return 1; }
    if (f_mtp)
        Q.al_final = [&f_mtp](const std::vector<int>& v, const std::vector<float>& H) {
            const int T = static_cast<int>(v.size());
            std::fwrite(&T, 4, 1, f_mtp.get()), std::fwrite(v.data(), 4, v.size(), f_mtp.get()), std::fwrite(H.data(), 4, H.size(), f_mtp.get());
        };
    if (!op.prompts.empty()) {  // docs/58: varias indicaciones con el modelo cargado una vez; voraz, sin más opciones
        if (HM || op.m_T > 0 || op.certificar || op.comprobar || op.atribuir || !op.verificar.empty()) {
            std::printf("--prompts sólo con la generación voraz simple\n");
            return 1;
        }
        std::ifstream fp(op.prompts);
        if (!fp) { std::printf("no se pudo abrir %s\n", op.prompts.c_str()); return 1; }
        if (std::FILE* e = std::fopen(op.prompts_salida.c_str(), "rb")) {
            std::fclose(e);
            std::printf("%s ya existe: no se sobrescribe\n", op.prompts_salida.c_str());
            return 1;
        }
        std::FILE* fs = std::fopen(op.prompts_salida.c_str(), "wb");
        if (!fs) { std::printf("no se puede escribir %s\n", op.prompts_salida.c_str()); return 1; }
        // entrada, una por línea: nombre<TAB>n máximo<TAB>ids del prompt (separados por espacios)
        // salida, una por línea: nombre<TAB>tokens del prompt<TAB>ids del prompt y de lo generado
        const int FIN1 = qwen4::plantilla::FIN_TURNO, FIN2 = qwen4::plantilla::FIN_TEXTO;  // <|im_end|>, <|endoftext|>
        std::string linea;
        int hechas = 0, tokens_gen = 0;
        double s_gen = 0;
        bool calentado = false;
        uint64_t hp = 0xcbf29ce484222325ull;
        while (std::getline(fp, linea)) {
            if (linea.empty() || linea[0] == '#') continue;
            std::stringstream ss(linea);
            std::string nombre, nmax_s, resto;
            if (!std::getline(ss, nombre, '\t') || !std::getline(ss, nmax_s, '\t') || !std::getline(ss, resto)) { std::printf("línea mal formada: %s\n", linea.c_str()); return 1; }
            std::vector<int> pr;
            std::stringstream si(resto);
            for (long v; si >> v;) {
                if (v < 0 || v >= qwen4::VOCAB) { std::printf("%s: id fuera del vocabulario\n", nombre.c_str()); return 1; }
                pr.push_back(static_cast<int>(v));
            }
            const int nmax = std::atoi(nmax_s.c_str());
            if (pr.empty() || nmax <= 0) { std::printf("%s: prompt vacío o n = 0\n", nombre.c_str()); return 1; }
            qwen4::Estado Ep;
            Ep.iniciar();
            std::vector<float> xp;
            std::vector<double> lpp;
            std::vector<int> mj, gen, pa = pr;
            const double a = ahora();
            for (int k = 0; k < nmax; ++k) {
                if (!Q.adelante(Ep, pa, xp)) { std::printf("fallo en %s\n", nombre.c_str()); return 1; }
                std::vector<float> u(xp.end() - qwen4::D, xp.end());
                if (!Q.cabeza(u, 1, {}, lpp, mj)) return 1;
                huella(hp, u);
                if (!calentado && op.calentar) Q.calentar_residentes(), calentado = true;
                gen.push_back(mj[0]);
                if (mj[0] == FIN1 || mj[0] == FIN2) break;
                pa = {mj[0]};
            }
            s_gen += ahora() - a, tokens_gen += static_cast<int>(gen.size()), ++hechas;
            std::fprintf(fs, "%s\t%zu\t", nombre.c_str(), pr.size());
            for (size_t i = 0; i < pr.size(); ++i) std::fprintf(fs, "%s%d", i ? " " : "", pr[i]);
            for (int v : gen) std::fprintf(fs, " %d", v);
            std::fprintf(fs, "\n");
            std::fflush(fs);
            std::string t = tk.descodificar(gen);
            for (auto& c : t) if (c == '\n') c = ' ';
            std::printf("%s (%zu + %zu tokens, %.1f s): %s\n", nombre.c_str(), pr.size(), gen.size(), ahora() - a, t.c_str());
        }
        const bool ok = std::fclose(fs) == 0;
        std::printf("\n%d indicaciones, %d tokens generados en %.1f s (%.3f s/token con los prompts); huella %016llx; salida en %s%s\n", hechas, tokens_gen, s_gen,
                    tokens_gen ? s_gen / tokens_gen : 0.0, static_cast<unsigned long long>(hp), op.prompts_salida.c_str(), ok ? "" : " (FALLO al cerrar)");
        return ok ? 0 : 1;
    }
    if (!op.mtp.empty()) {  // docs/122: generación voraz con varios tokens por pasada
        if (HM || op.m_T > 0 || op.certificar || op.comprobar || op.atribuir || trazar || !op.verificar.empty()) {
            std::printf("--mtp sólo con la generación voraz simple\n");
            return 1;
        }
        piezas::BorradorMtp B;
        piezas::RitmoMtp RI;
        RI.siempre = op.mtp_siempre;
        std::string err;
        if (!B.abrir(op.mtp, &err)) { std::printf("--mtp: %s\n", err.c_str()); return 1; }
        Q.al_final = [&B](const std::vector<int>& v, const std::vector<float>& H) { B.anotar(v, H); };
        Q.cabida_expertos = cachec[0].C;
        Q.en_cache = [&cachec](int l, int e) { return cachec[static_cast<size_t>(l)].donde[static_cast<size_t>(e)] >= 0; };
        qwen4::Estado E;
        E.iniciar();
        std::vector<float> x;
        std::vector<double> lp;
        std::vector<int> mj, sal;
        uint64_t h = 0xcbf29ce484222325ull;
        int hechas = 0, n1 = 0, n2 = 0;
        double s1 = 0, s2 = 0, sb = 0;
        // la fila t de la última pasada: huella y elección
        auto elegir = [&](int t) {
            const std::vector<float> u(x.begin() + static_cast<size_t>(t) * qwen4::D, x.begin() + static_cast<size_t>(t + 1) * qwen4::D);
            huella(h, u), ++hechas;
            return Q.cabeza(u, 1, {}, lp, mj);
        };
        if (!Q.adelante(E, ids, x) || !elegir(T0 - 1)) { std::printf("fallo\n"); return 1; }
        if (op.calentar) Q.calentar_residentes();
        int sig = mj[0];
        const double t0 = ahora();
        while (hechas <= n) {
            int d = -1;
            double margen = 0;
            bool dos = false;
            const bool pide = RI.proponer() && hechas < n;
            if (pide) {
                const double a = ahora();
                if (!B.proponer(Q, sig, d, margen)) { std::printf("fallo en la cabeza MTP\n"); return 1; }
                const double t = ahora() - a;
                sb += t, RI.tb.anotar(t);
                dos = RI.pasar_dos(margen);
            }
            const double a = ahora();
            const auto m0 = Q.med;
            Q.corte_T = dos ? 1 : 0;
            const bool ok = Q.adelante(E, dos ? std::vector<int>{sig, d} : std::vector<int>{sig}, x);
            Q.corte_T = 0;
            if (!ok || !elegir(0)) { std::printf("fallo\n"); return 1; }
            sal.push_back(sig), sig = mj[0];
            bool acierto = false;
            if (dos) {
                acierto = sig == d;
                if (acierto) {
                    sal.push_back(d);
                    if (!elegir(1)) { std::printf("fallo\n"); return 1; }
                    sig = mj[0];
                } else Q.volver_corte(E), B.descartar(1);
            }
            const double t = ahora() - a;
            if (pide) RI.resultado(margen, dos ? acierto : sig == d);
            (dos ? s2 : s1) += t, ++(dos ? n2 : n1), (dos ? RI.t2 : RI.t1).anotar(t);
            std::printf("  %s %6.3f s  expertos %.3f (%llu)  cálculo %.3f%s\n", dos ? acierto ? "2 bien" : "2 mal " : "1     ", t, Q.med.s_expertos - m0.s_expertos,
                        static_cast<unsigned long long>(Q.med.expertos_leidos - m0.expertos_leidos), Q.med.s_calc - m0.s_calc, pide ? (" margen " + std::to_string(margen)).c_str() : "");
        }
        const double t = ahora() - t0;
        std::printf("\ntexto generado: %s\n", tk.descodificar(sal).c_str());
        std::printf("varios tokens por pasada (docs/122): %d tokens en %.2f s = %.4f s/token; %d pasadas de 1 (%.3f s), %d de 2 (%.3f s), %llu propuestas (%.3f s), aciertan %llu (%.1f %%)\n", hechas - 1, t,
                    t / std::max(1, hechas - 1), n1, s1 / std::max(1, n1), n2, s2 / std::max(1, n2), static_cast<unsigned long long>(RI.propuestos), sb / std::max<uint64_t>(1, RI.propuestos),
                    static_cast<unsigned long long>(RI.acertados), 100.0 * RI.acertados / std::max<uint64_t>(1, RI.propuestos));
        std::printf("tiempos típicos: pasada de 1 %.3f s, de 2 %.3f s, propuesta %.3f s; ganancia prevista %.2f veces; acierto por margen:", RI.t1.tipico(), RI.t2.tipico(), RI.tb.tipico(), RI.ganancia());
        for (int k = 0; k < piezas::RitmoMtp::TRAMOS; ++k) std::printf(" %.2f", RI.si[k] / RI.de[k]);
        std::printf("\nhuella de las salidas: %016llx\n", static_cast<unsigned long long>(h));
        for (size_t k = 0; k < peticiones.size(); ++k) esperar_peticion(static_cast<int>(k));
        return es_error ? 1 : 0;
    }
    qwen4::Estado E;
    E.iniciar();
    std::vector<float> x;
    std::vector<double> lp;
    std::vector<int> mejor;
    std::vector<int> paso(ids.begin(), ids.end()), salida;
    std::printf("\n paso  tokens   total s   denso s  expertos s (E/S  desemp.)  n-gramas s  cálculo s  expertos  aciertos caché  fallos pág.\n");
    double suma[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    int cuenta = 0;
    uint64_t hu = 0xcbf29ce484222325ull, fallos_gen = 0;
    for (int k = 0; k <= n; ++k) {
        const auto m0 = Q.med;
        const double es0 = s_es, de0 = s_des;
        const uint64_t ac0 = aciertos, fa0 = fallos, pf0 = fallos_pagina();
        const double t0 = ahora();
        Q.fallo_fila = k == op.fallo_token ? op.fallo_fila : -1, Q.fallo_delta = op.fallo_delta;
        if (op.perfil && k == 1) Q.perfil_lectura = op.perfil_lectura;
        if (op.perfil && k == 1) Q.perfil = true, Q.perfil_mm.clear(), Q.perfil_expertos_s = 0, Q.perfil_expertos = 0, qwen4::g_perfil_para = true, qwen4::g_para_llamadas = 0, qwen4::g_para_s = 0;
        paso_actual = k, tp.p.clear(), prg = piezas::PasoRegistro{};
        Q.atribuir = k >= op.atribuir_desde && k < op.atribuir_desde + op.atribuir;
        Q.cinta = Q.atribuir && op.gradiente;
        qwen4::Estado E_antes;
        if (Q.atribuir && (op.atribuir_total != 0 || op.derivada > 0)) E_antes = E;  // para rehacer el token sin un componente
        if (!Q.adelante(E, paso, x)) { std::printf("fallo\n"); return 1; }
        std::vector<float> ult(x.end() - qwen4::D, x.end());
        const double sv0 = Q.med.s_verificar;
        // docs/53: con el híbrido y la memoria reconociendo el contexto (cubo ≥ cubo_min, Λ > 0), todos los logits y el
        // argmax EXACTO de la mezcla: candidatos = los ids vistos (los únicos con p_KN distinta) + el mejor no visto
        const int hb = HM ? HM->cubo() : 0;
        const double hL = HM ? hcal.lambda[static_cast<size_t>(std::min(hb, hcal.N - 1))] : 0.0;
        if (op.m_T > 0) {  // docs/53 §7: muestreo (del LLM o de la mezcla) sobre la distribución entera
            if (!Q.logits_todos(ult.data(), h_z)) return 1;
            const double a = ahora();
            const float* zs = h_z.data();
            if (HM && hb >= op.hibrido_cubo_min && hL > 0) {
                ++h_abiertos;
                // log p_mezcla de los 248 320: los no vistos comparten p_KN (la de uno cualquiera de ellos)
                float zm = h_z[0];
                for (int v = 1; v < qwen4::VOCAB; ++v) zm = std::max(zm, h_z[v]);
                double se = 0;
                for (int v = 0; v < qwen4::VOCAB; ++v) se += ng::mates::exp(static_cast<double>(h_z[v]) - zm);
                int uno_no_visto = -1;
                for (int v = 0; v < qwen4::VOCAB && uno_no_visto < 0; ++v)
                    if (!h_visto[v]) uno_no_visto = v;
                const double c0 = uno_no_visto >= 0 ? static_cast<double>(HM->p(uno_no_visto, nullptr)) / static_cast<double>(memoria::UNO) : 0.0;
                h_zmix.resize(qwen4::VOCAB);
                for (int v = 0; v < qwen4::VOCAB; ++v)
                    h_zmix[v] = static_cast<float>(ng::mates::log(hL * c0 + (1 - hL) * ng::mates::exp(static_cast<double>(h_z[v]) - zm) / se));
                for (int v : HM->vistos())
                    if (v >= 0 && v < qwen4::VOCAB)
                        h_zmix[v] = static_cast<float>(ng::mates::log(hL * static_cast<double>(HM->p(v, nullptr)) / static_cast<double>(memoria::UNO) +
                                                                (1 - hL) * ng::mates::exp(static_cast<double>(h_z[v]) - zm) / se));
                zs = h_zmix.data();
            }
            piezas::OpcMuestreo om;
            om.temperatura = op.m_T, om.top_k = op.m_top_k, om.top_p = op.m_top_p, om.min_p = op.m_min_p, om.semilla = op.m_semilla;
            const int elegido = piezas::elegir(zs, qwen4::VOCAB, om, static_cast<uint64_t>(k));
            if (HM && zs != h_z.data()) h_cambios += elegido != piezas::elegir(h_z.data(), qwen4::VOCAB, om, static_cast<uint64_t>(k));
            mejor.assign(1, elegido), lp.assign(1, 0.0);
            h_s += ahora() - a, Q.med.s_calc += ahora() - a;
        } else if (HM && hb >= op.hibrido_cubo_min && hL > 0) {
            ++h_abiertos;
            if (!Q.logits_todos(ult.data(), h_z)) return 1;
            const double a = ahora();
            int llm = 0, nov = -1;
            float zm = h_z[0];
            for (int v = 0; v < qwen4::VOCAB; ++v) {
                if (h_z[v] > zm) zm = h_z[v], llm = v;
                if (!h_visto[v] && (nov < 0 || h_z[v] > h_z[nov])) nov = v;
            }
            double se = 0;
            for (int v = 0; v < qwen4::VOCAB; ++v) se += ng::mates::exp(static_cast<double>(h_z[v]) - zm);
            auto puntuar = [&](int v) {
                const double pk = static_cast<double>(HM->p(v, nullptr)) / static_cast<double>(memoria::UNO);
                return hL * pk + (1 - hL) * ng::mates::exp(static_cast<double>(h_z[v]) - zm) / se;
            };
            int elegido = llm;
            double mejor_p = puntuar(llm);
            auto probar = [&](int v) {
                if (v < 0 || v >= qwen4::VOCAB) return;
                const double s = puntuar(v);
                if (s > mejor_p || (s == mejor_p && v < elegido)) mejor_p = s, elegido = v;
            };
            if (nov >= 0) probar(nov);
            for (int v : HM->vistos()) probar(v);
            mejor.assign(1, elegido), lp.assign(1, 0.0);
            h_cambios += elegido != llm;
            h_s += ahora() - a;
            Q.med.s_calc += ahora() - a;
        } else if (!Q.cabeza(ult, 1, {}, lp, mejor))
            return 1;
        if (HM) ++h_pasos;
        const double t = ahora() - t0;
        huella(hu, ult);
        if (op.comprobar) {
            const auto& V = Q.veredicto_logits;
            if (k == 0) ver_s0 = Q.med.s_verificar - sv0;
            if (V.comprobado) {
                ++ver_hechas, ver_saltos += !V.ok;
                if (k != op.fallo_token) ver_razon = std::max(ver_razon, V.razon), ver_tol = std::max(ver_tol, V.tolerancia);
                if (!V.ok || k == op.fallo_token)
                    std::printf("   Freivalds paso %d: %s (desvío %.4g, tolerancia %.4g, razón %.3g)\n", k, V.ok ? "pasa" : "SALTA", V.desvio, V.tolerancia, V.razon);
            }
        }
        if (op.certificar) {
            const auto& V = Q.veredicto_decision;
            if (k == 0) cer_s0 = Q.med.s_certificar;
            if (V.comprobado) {
                ++cer_hechos, cer_si += V.certificado, cer_rb += V.rivales_baratos;
                const double cota = V.cota_mejor + V.cota_segunda;
                if (cota > 0) cer_min_holgura = std::min(cer_min_holgura, V.margen / cota);
                if (V.cota_mejor > 0) cer_peor_err = std::max(cer_peor_err, V.error_mejor / V.cota_mejor);
                if (V.cota_segunda > 0) cer_peor_err = std::max(cer_peor_err, V.error_segunda / V.cota_segunda);
                std::printf("   certificado paso %d: %s (token %d; margen %.4g logits, cotas %.3g + %.3g; error real %.2g y %.2g; rivales %d → %d; d = %d)\n", k,
                            V.certificado ? "sí" : V.desbordado ? "NO (demasiadas candidatas)" : "NO", V.mejor, V.margen, V.cota_mejor, V.cota_segunda, V.error_mejor,
                            V.error_segunda, V.rivales_baratos, V.rivales, V.d);
            }
        }
        if (op.cm_semillas > 0 && Q.logits_ult.size() == static_cast<size_t>(qwen4::VOCAB)) {  // docs/34 §2
            const float* zl = Q.logits_ult.data();
            std::vector<double> beta;
            piezas::OpcMuestreo o;
            o.temperatura = op.cm_T, o.top_k = op.cm_k, o.min_p = op.cm_minp;
            double a = ahora();
            if (!Q.cotas_logits(beta, {})) { std::printf("sin cotas de los logits\n"); return 1; }
            piezas::CertMuestreo C0, C1;
            C0.preparar(zl, qwen4::VOCAB, o, beta.data());
            const double t_prep = ahora() - a;
            a = ahora();
            int c0 = 0, c1 = 0;
            double banda = 0;
            std::vector<char> hecho(op.cm_semillas, 0);
            for (int s = 0; s < op.cm_semillas; ++s) {
                o.semilla = 0x5eed0000ull + static_cast<uint64_t>(s);
                const auto V = C0.decidir(zl, o, static_cast<uint64_t>(k));
                c0 += V.certificado, hecho[s] = V.certificado, banda += V.banda, cm_cubiertos += V.cubierto;
            }
            const double t_sem = ahora() - a;
            // nivel 1: la cota exacta de los inseguros que más pesan (≤ 4096 filas de lm_head), y otra vez las que faltan
            a = ahora();
            const auto R = C0.a_refinar(4096);
            if (!Q.cotas_logits(beta, R)) { std::printf("sin cotas exactas\n"); return 1; }
            C1.preparar(zl, qwen4::VOCAB, o, beta.data());
            for (int s = 0; s < op.cm_semillas; ++s) {
                if (hecho[s]) { ++c1; continue; }
                o.semilla = 0x5eed0000ull + static_cast<uint64_t>(s);
                c1 += C1.decidir(zl, o, static_cast<uint64_t>(k)).certificado;
            }
            const double t_ref = ahora() - a;
            std::printf("   muestreo paso %d (T = %.2f, top-k %d, min-p %.3f): %d de %d semillas certificadas con la cota barata (%d tokens inseguros), "
                        "%d con la exacta de %zu filas (%d inseguros); banda media %.2g; %.3f s preparar, %.2f ms por semilla, %.2f s nivel 1\n",
                        k, op.cm_T, op.cm_k, op.cm_minp, c0, op.cm_semillas, C0.inseguros, c1, R.size(), C1.inseguros, banda / op.cm_semillas, t_prep,
                        1e3 * t_sem / op.cm_semillas, t_ref);
            cm_total += op.cm_semillas, cm_c0 += c0, cm_c1 += c1, cm_s_prep += t_prep, cm_s_sem += t_sem, cm_s_ref += t_ref, cm_banda += banda,
                cm_insg0 += C0.inseguros, cm_insg1 += C1.inseguros, cm_refin += static_cast<double>(R.size()), ++cm_pasos;
        }
        if (trazar) {
            tp.p.push_back(BQ.punto(x.data(), static_cast<int>(paso.size())));
            tp.paso = static_cast<uint32_t>(k), tp.T = static_cast<uint32_t>(paso.size()), tp.token = static_cast<uint32_t>(mejor[0]);
            if (!TE.escribir(tp)) { std::printf("no se pudo escribir la traza\n"); return 1; }
        }
        if (registrar) {  // docs/34 §3: la hoja del paso y la raíz publicada
            const double a = ahora();
            prg.estados.push_back(piezas::hash_hoja(x.data(), x.size() * sizeof(float)));  // la salida (T × 2048)
            piezas::Bytes b;
            b.u32(0x3152474Eu);  // «NGR1»
            b.u32(static_cast<uint32_t>(k)), b.u32(static_cast<uint32_t>(paso.size()));
            for (int t : paso) b.u32(static_cast<uint32_t>(t));  // los tokens que entran
            b.u32(static_cast<uint32_t>(mejor[0]));
            {  // los 5 mejores (token, logit) de los logits que van al muestreador
                const auto& z = Q.logits_ult;
                std::vector<int> id(z.size());
                for (size_t i = 0; i < id.size(); ++i) id[i] = static_cast<int>(i);
                const int m = std::min<int>(5, static_cast<int>(id.size()));
                std::partial_sort(id.begin(), id.begin() + m, id.end(), [&](int p, int q) { return z[p] > z[q] || (z[p] == z[q] && p < q); });
                b.u32(static_cast<uint32_t>(m));
                for (int i = 0; i < m; ++i) b.u32(static_cast<uint32_t>(id[i])), b.f32(z[id[i]]);
            }
            for (int l = 0; l < qwen4::CAPAS; ++l)  // los 8 expertos de la última fila
                for (int j = 0; j < qwen4::ACTIVOS; ++j) b.u16(static_cast<uint16_t>(Q.rutas[l][(paso.size() - 1) * qwen4::ACTIVOS + j]));
            b.u8(op.comprobar ? (Q.veredicto_logits.comprobado ? (Q.veredicto_logits.ok ? 1 : 2) : 0) : 0);
            const auto& V = Q.veredicto_decision;
            b.u8(V.comprobado ? (V.certificado ? 1 : 2) : 0), b.f32(static_cast<float>(V.margen)), b.f32(static_cast<float>(V.cota_mejor + V.cota_segunda));
            b.u64(hu);
            prg.datos = std::move(b.b);
            if (!piezas::escribir_paso(frg, prg)) { std::printf("no se pudo escribir el registro\n"); return 1; }
            ARG.agregar_hash(prg.hoja());
            const piezas::Hash r = ARG.raiz();
            rg_raices.push_back(r);
            std::fprintf(frz, "%zu %s\n", ARG.tam(), piezas::hex(r).c_str());
            std::fflush(frz);
            rg_s += ahora() - a;
        }
        if (Q.atribuir) {  // docs/32 §3
            const int tok = mejor[0];
            std::vector<float> wu;
            if (!Q.fila_lm(tok, wu)) { std::printf("no se pudo leer la fila %d de lm_head\n", tok); return 1; }
            double z_real = 0;
            for (int i = 0; i < qwen4::D; ++i) z_real += static_cast<double>(wu[i]) * ult[i];
            const auto& cf = Q.coef_final;
            std::vector<double> a(qwen4::DH);
            for (int s = 0; s < qwen4::HC; ++s)
                for (int i = 0; i < qwen4::D; ++i) a[s * qwen4::D + i] = static_cast<double>(cf[s * qwen4::D + i]) * wu[i];
            const auto& C = Q.componentes;
            std::vector<double> c(C.size());
            double suma = 0, sabs = 0;
            for (size_t j = 0; j < C.size(); ++j) {
                double v = 0;
                if (static_cast<int>(C[j].v.size()) == qwen4::DH)
                    for (int i = 0; i < qwen4::DH; ++i) v += a[i] * C[j].v[i];
                else
                    for (int s = 0; s < qwen4::HC; ++s) {
                        double p = 0;
                        for (int i = 0; i < qwen4::D; ++i) p += a[s * qwen4::D + i] * C[j].v[i];
                        v += C[j].inj[s] * p;
                    }
                c[j] = v, suma += v, sabs += std::fabs(v);
                at_tipo[C[j].tipo] += std::fabs(v);
            }
            at_ident = std::max(at_ident, std::fabs(suma - z_real) / std::max(1e-30, sabs));
            ++at_pasos;
            auto nombre = [&](const qwen4::Modelo::Componente& q) {
                char b[64];
                switch (q.tipo) {
                    case 0: return std::string("incrustación");
                    case 1: return std::string("n-gramas (capa 1)");
                    case 2: std::snprintf(b, sizeof b, "capa %d %s", q.capa, qwen4::capa_completa(q.capa) ? "atención" : "DeltaNet"); return std::string(b);
                    case 3: std::snprintf(b, sizeof b, "capa %d compartido", q.capa); return std::string(b);
                    default: std::snprintf(b, sizeof b, "capa %d experto %d", q.capa, q.experto); return std::string(b);
                }
            };
            std::vector<size_t> orden(C.size());
            for (size_t j = 0; j < orden.size(); ++j) orden[j] = j;
            std::sort(orden.begin(), orden.end(), [&](size_t p, size_t q) { return std::fabs(c[p]) > std::fabs(c[q]); });
            // cuántos componentes hacen falta para el 50 % y el 90 % de Σ|c|
            int n50 = 0, n90 = 0;
            {
                double acum = 0;
                for (size_t j = 0; j < orden.size(); ++j) {
                    acum += std::fabs(c[orden[j]]);
                    if (!n50 && acum >= 0.5 * sabs) n50 = static_cast<int>(j + 1);
                    if (!n90 && acum >= 0.9 * sabs) { n90 = static_cast<int>(j + 1); break; }
                }
            }
            std::printf("   atribución paso %d, token %d «%s»: logit %.4f = Σ de %zu componentes %.4f (diferencia %.2g; Σ|c| %.1f; 50 %% con %d, 90 %% con %d)\n", k, tok,
                        tk.descodificar({tok}).c_str(), z_real, C.size(), suma, suma - z_real, sabs, n50, n90);
            // docs/33 §2: el efecto lineal de TODOS con una pasada hacia atrás (antes de tocar nada más: E es el de este paso)
            std::vector<double> lin(C.size(), 0.0), dlin(C.size(), 0.0), real_lote(C.size(), 0.0), hib(C.size(), 0.0);
            // docs/34 §1: la frontera de la ruta de cada capa (a = 8.º elegido, b = 9.º), su margen y el salto
            std::vector<qwen4::Modelo::Ruta> R(qwen4::CAPAS);
            std::vector<char> hayR(qwen4::CAPAS, 0);
            std::vector<std::vector<double>> dm(C.size(), std::vector<double>(qwen4::CAPAS, 0.0));  // ⟨g del margen m, c_j⟩
            std::vector<double> Jm(qwen4::CAPAS, 0.0);  // lo que el salto a → b de la capa m mueve el logit (lineal)
            if (op.gradiente) {
                qwen4::Modelo::Gradientes G;
                G.mezcla.assign(qwen4::CAPAS, {}), G.moe.assign(qwen4::CAPAS, {});
                std::vector<qwen4::Modelo::Canal> canales{qwen4::Modelo::Canal{}};
                if (op.saltos)
                    for (int l = 0; l < qwen4::CAPAS; ++l)
                        if (Q.ruta_ult(l, R[l])) hayR[l] = 1, canales.push_back({l, R[l].a, R[l].b});
                // ⟨g, c⟩ con la inyección del componente si es de D
                auto prod = [&](const float* g, const qwen4::Modelo::Componente& q) {
                    double v = 0;
                    if (static_cast<int>(q.v.size()) == qwen4::DH)
                        for (int i = 0; i < qwen4::DH; ++i) v += static_cast<double>(g[i]) * q.v[i];
                    else
                        for (int s = 0; s < qwen4::HC; ++s) {
                            double p = 0;
                            for (int i = 0; i < qwen4::D; ++i) p += static_cast<double>(g[s * qwen4::D + i]) * q.v[i];
                            v += q.inj[s] * p;
                        }
                    return v;
                };
                auto punto = [](const qwen4::Modelo::Componente& q) { return q.tipo == 0 ? 0 : q.tipo == 1 ? qwen4::CAPAS + 1 : (q.tipo == 2 ? 2 : 3) * qwen4::CAPAS + q.capa; };
                const auto mA = Q.med;
                const bool ok = Q.atras(E, tok, canales, [&](int p, int l, const std::vector<float>& g) {
                    std::vector<float> g0(g.begin(), g.begin() + qwen4::DH);
                    const int clave = p == 0 ? 0 : p * qwen4::CAPAS + l;
                    for (size_t j = 0; j < C.size(); ++j) {
                        if (punto(C[j]) != clave) continue;
                        for (size_t b = 1; b < canales.size(); ++b) dm[j][canales[b].capa] = prod(&g[b * qwen4::DH], C[j]);
                    }
                    if (p == 3 && hayR[l]) {
                        double v = 0;
                        for (int s = 0; s < qwen4::HC; ++s) {
                            double q = 0;
                            for (int i = 0; i < qwen4::D; ++i) q += static_cast<double>(g0[s * qwen4::D + i]) * R[l].salto[i];
                            v += R[l].inj[s] * q;
                        }
                        Jm[l] = v;
                    }
                    if (p == 0) G.inicio = std::move(g0);
                    else if (p == 1) G.ngramas = std::move(g0);
                    else if (p == 2) G.mezcla[l] = std::move(g0);
                    else G.moe[l] = std::move(g0);
                }, &G.s);
                if (!ok) { std::printf("la pasada hacia atrás no se pudo hacer\n"); return 1; }
                std::printf("     hacia atrás (%zu canales): denso %.2f s, expertos (leer + desempaquetar) %.2f s, cálculo %.2f s\n", canales.size(),
                            (Q.med.s_leer - mA.s_leer) - (Q.med.s_expertos - mA.s_expertos), Q.med.s_expertos - mA.s_expertos, Q.med.s_calc - mA.s_calc);
                at_s_atras += G.s, ++at_n_atras;
                for (size_t j = 0; j < C.size(); ++j) {
                    const auto& q = C[j];
                    const std::vector<float>* g = q.tipo == 0 ? &G.inicio : q.tipo == 1 ? &G.ngramas : q.tipo == 2 ? &G.mezcla[q.capa] : &G.moe[q.capa];
                    lin[j] = prod(g->data(), q);
                }
                // lo propio (docs/33 §2): el camino DIRECTO (de la inyección a la mezcla final) exacto y el resto lineal:
                //   híbrido = lineal − ⟨g tras el MoE de la capa 39, c⟩ + directo real
                // con el directo real de los 402 en un solo lote de la mezcla final (fila 0 = la referencia)
                const double a = ahora();
                std::vector<float> Hs(static_cast<size_t>(C.size() + 1) * qwen4::DH);
                std::copy(Q.H_final.begin(), Q.H_final.end(), Hs.begin());
                const auto& gF = G.moe[qwen4::CAPAS - 1];
                for (size_t j = 0; j < C.size(); ++j) {
                    float* h = &Hs[(j + 1) * qwen4::DH];
                    std::copy(Q.H_final.begin(), Q.H_final.end(), h);
                    double dl = 0;
                    if (static_cast<int>(C[j].v.size()) == qwen4::DH)
                        for (int i = 0; i < qwen4::DH; ++i) h[i] -= C[j].v[i], dl += static_cast<double>(gF[i]) * C[j].v[i];
                    else
                        for (int s = 0; s < qwen4::HC; ++s)
                            for (int i = 0; i < qwen4::D; ++i) {
                                const float d = C[j].inj[s] * C[j].v[i];
                                h[s * qwen4::D + i] -= d, dl += static_cast<double>(gF[s * qwen4::D + i]) * d;
                            }
                    dlin[j] = dl;
                }
                std::vector<double> zs;
                if (!Q.logits_mezcla(Hs, static_cast<int>(C.size() + 1), wu, zs)) return 1;
                for (size_t j = 0; j < C.size(); ++j) real_lote[j] = zs[0] - zs[j + 1], hib[j] = lin[j] - dlin[j] + real_lote[j];
                at_s_hib += ahora() - a;
                std::printf("     pasada hacia atrás: %.2f s para los %zu componentes; camino directo exacto de todos: %.2f s\n", G.s, C.size(), ahora() - a);
            }
            Q.cinta = false;
            const std::vector<float> H_fin = Q.H_final;  // (rehacer con cinta lo sobrescribe)
            // las rutas de la última fila en esta pasada: al rehacer se cuentan las capas cuyos 8 expertos cambian
            const int Tp = static_cast<int>(paso.size());
            auto rutas_ult = [&](int l) {
                std::vector<int> r(Q.rutas[l].begin() + static_cast<size_t>(Tp - 1) * qwen4::ACTIVOS, Q.rutas[l].begin() + static_cast<size_t>(Tp) * qwen4::ACTIVOS);
                std::sort(r.begin(), r.end());
                return r;
            };
            std::vector<std::vector<int>> rutas0(qwen4::CAPAS);
            for (int l = 0; l < qwen4::CAPAS; ++l) rutas0[l] = rutas_ult(l);
            int ultimos_cambios = 0;
            uint64_t ultima_mascara = 0;
            // rehacer el token con el componente j multiplicado por (1 − f) en la última fila: el logit de tok
            // (con --saltos y f = 1, con cinta sin el 9.º: así se leen los márgenes reales de antes del primer cambio)
            auto rehacer = [&](size_t j, float f, double& z3) {
                const auto& q = C[j];
                qwen4::Estado E2 = E_antes;
                std::vector<float> x2;
                contrafactual = true, Q.atribuir = false;
                Q.quitar = {q.capa, q.tipo, q.experto, f};
                const bool medir = op.saltos && f == 1.f;
                Q.cinta = medir, Q.cinta_nueve = false;
                const double a = ahora();
                const bool ok = Q.adelante(E2, paso, x2);
                at_s_total += ahora() - a, ++at_n_total;
                Q.quitar = {}, contrafactual = false, Q.cinta = false, Q.cinta_nueve = true;
                if (!ok) return false;
                ultimos_cambios = 0, ultima_mascara = 0;
                for (int l = 0; l < qwen4::CAPAS; ++l)
                    if (rutas_ult(l) != rutas0[l]) ++ultimos_cambios, ultima_mascara |= 1ull << l;
                if (medir) {
                    for (int l = 0; l < qwen4::CAPAS; ++l) {
                        if (!(ultima_mascara >> l & 1)) continue;
                        ++sl_cambios;
                        if (hayR[l]) {  // ¿justo a → b?
                            auto r = rutas0[l];
                            r.erase(std::find(r.begin(), r.end(), R[l].a));
                            r.insert(std::lower_bound(r.begin(), r.end(), R[l].b), R[l].b);
                            sl_intercambios += rutas_ult(l) == r;
                        }
                    }
                    for (int l = 0; l < qwen4::CAPAS && !(ultima_mascara >> l & 1); ++l)  // hasta el primer cambio
                        if (hayR[l] && (q.tipo == 0 || (q.tipo == 1 ? l >= 1 : q.tipo == 2 ? l >= q.capa : l > q.capa))) {
                            mg_pred.push_back(-dm[j][l]);
                            mg_real.push_back(static_cast<double>(Q.logit_ruta(l, R[l].a)) - Q.logit_ruta(l, R[l].b) - R[l].margen);
                        }
                }
                z3 = 0;
                for (int i = 0; i < qwen4::D; ++i) z3 += static_cast<double>(wu[i]) * x2[x2.size() - qwen4::D + i];
                return true;
            };
            // el efecto total de los K mayores (por el efecto lineal si lo hay: así se elige a quién rehacer; si no, por
            // el directo congelado); K = −1: todos (salvo la incrustación, que no se quita)
            std::vector<size_t> orden_t = orden;
            if (op.gradiente) std::sort(orden_t.begin(), orden_t.end(), [&](size_t p, size_t q) { return std::fabs(hib[p]) > std::fabs(hib[q]); });
            std::vector<ParAt> pa(C.size());
            for (size_t j = 0; j < C.size(); ++j) pa[j].dla = c[j], pa[j].lineal = lin[j], pa[j].hibrido = hib[j], pa[j].hay_lineal = op.gradiente;
            int hechos = 0;
            for (size_t r = 0; r < orden_t.size(); ++r) {
                const size_t j = orden_t[r];
                if (C[j].tipo == 0) continue;
                if (op.atribuir_total >= 0 && hechos >= op.atribuir_total) break;
                double z3 = 0;
                if (!rehacer(j, 1.f, z3)) return 1;
                pa[j].total = z_real - z3, pa[j].hay_total = true, pa[j].rutas = ultimos_cambios, ++hechos;
                if (op.saltos) {  // docs/34 §1: capas predichas (Δ margen = −⟨g_m, c⟩ ≤ −κ·margen) y los dos estimadores
                    pa[j].real = ultima_mascara, pa[j].hay_saltos = true;
                    pa[j].con_saltos = pa[j].oraculo = hib[j];
                    for (int l = 0; l < qwen4::CAPAS; ++l) {
                        if (!hayR[l]) continue;
                        for (int i = 0; i < 3; ++i)
                            if (dm[j][l] > 0 && dm[j][l] >= KAPPA[i] * R[l].margen) pa[j].pred[i] |= 1ull << l;
                        if (pa[j].pred[0] >> l & 1) pa[j].con_saltos -= Jm[l];
                        if (ultima_mascara >> l & 1) pa[j].oraculo -= Jm[l];
                    }
                }
            }
            // el directo con la mezcla final verdadera, de los que se muestran
            double z_mezcla = 0;
            if (!Q.logit_mezcla(H_fin, wu, z_mezcla)) return 1;
            const int mostrar = 8;
            const std::vector<size_t>& orden_m = op.gradiente ? orden_t : orden;
            for (int r = 0; r < mostrar && r < static_cast<int>(orden_m.size()); ++r) {
                const size_t j = orden_m[r];
                const auto& q = C[j];
                std::vector<float> Hm = H_fin;
                if (static_cast<int>(q.v.size()) == qwen4::DH)
                    for (int i = 0; i < qwen4::DH; ++i) Hm[i] -= q.v[i];
                else
                    for (int s = 0; s < qwen4::HC; ++s)
                        for (int i = 0; i < qwen4::D; ++i) Hm[s * qwen4::D + i] -= q.inj[s] * q.v[i];
                double z2 = 0;
                if (!Q.logit_mezcla(Hm, wu, z2)) return 1;
                pa[j].directo = z_mezcla - z2, pa[j].hay_directo = true;
                // docs/33 §2: la derivada por diferencias centradas, (z(−ε) − z(+ε))/2ε, contra el efecto lineal
                char dtxt[96] = "";
                if (op.derivada > 0 && op.gradiente && q.tipo != 0) {
                    double zm = 0, zp = 0;
                    if (!rehacer(j, -op.derivada, zm)) return 1;
                    const int cm = ultimos_cambios;
                    if (!rehacer(j, op.derivada, zp)) return 1;
                    const int cp = ultimos_cambios;
                    const double dn = (zm - zp) / (2.0 * op.derivada);
                    // sólo cuenta para la comprobación si ±ε no cambia ninguna ruta (con un cambio, la función salta)
                    if (cm == 0 && cp == 0) der_rel.push_back(std::fabs(dn - lin[j]) / std::max(1e-12, std::fabs(dn)));
                    else ++der_saltos;
                    std::snprintf(dtxt, sizeof dtxt, "   derivada numérica %+8.4f (rutas cambiadas %d/%d)", dn, cm, cp);
                }
                std::string fila = "     " + nombre(q);
                fila.resize(std::max<size_t>(fila.size(), 31), ' ');
                char b[256];
                std::snprintf(b, sizeof b, " congelado %+8.4f  real %+8.4f", pa[j].dla, pa[j].directo);
                fila += b;
                if (op.gradiente) std::snprintf(b, sizeof b, "  lineal %+8.4f  híbrido %+8.4f", lin[j], hib[j]), fila += b;
                if (pa[j].hay_total) std::snprintf(b, sizeof b, "  total %+8.4f (rutas %d)", pa[j].total, pa[j].rutas), fila += b;
                std::printf("%s%s\n", fila.c_str(), dtxt);
            }
            for (size_t j = 0; j < C.size(); ++j)
                if (pa[j].hay_directo || pa[j].hay_total) pares.push_back(pa[j]);
            // docs/33 §2: con todos los totales, ¿cuántos del top-k exacto encuentra cada orden, y cuánta masa recoge?
            if (op.atribuir_total < 0) {
                std::vector<size_t> J;
                for (size_t j = 0; j < C.size(); ++j)
                    if (pa[j].hay_total) J.push_back(j);
                auto top = [&](auto clave) {
                    std::vector<size_t> v = J;
                    std::sort(v.begin(), v.end(), [&](size_t p, size_t q) { return clave(p) > clave(q); });
                    return v;
                };
                const auto ex = top([&](size_t j) { return std::fabs(pa[j].total); });
                const auto ol = top([&](size_t j) { return std::fabs(lin[j]); });
                const auto od = top([&](size_t j) { return std::fabs(c[j]); });
                const auto oh = top([&](size_t j) { return std::fabs(hib[j]); });
                std::printf("     ordenación frente al top-k del efecto total (encontrados; masa del top-k exacto que recoge):");
                for (int i = 0; i < 3; ++i) {
                    const int kk = KS3[i];
                    if (static_cast<int>(J.size()) < kk) continue;
                    double mex = 0, ml = 0, md = 0, mh = 0;
                    int al = 0, ad = 0, ah = 0;
                    for (int r = 0; r < kk; ++r) {
                        mex += std::fabs(pa[ex[r]].total), ml += std::fabs(pa[ol[r]].total), md += std::fabs(pa[od[r]].total), mh += std::fabs(pa[oh[r]].total);
                        for (int s = 0; s < kk; ++s) al += ol[r] == ex[s], ad += od[r] == ex[s], ah += oh[r] == ex[s];
                    }
                    const double M = std::max(1e-30, mex);
                    rk_lin[i] += static_cast<double>(al) / kk, rk_dla[i] += static_cast<double>(ad) / kk, rk_hib[i] += static_cast<double>(ah) / kk;
                    ms_lin[i] += ml / M, ms_dla[i] += md / M, ms_hib[i] += mh / M;
                    std::printf("  k=%d: híbrido %d, lineal %d, congelado %d (%.0f/%.0f/%.0f %%)", kk, ah, al, ad, 100 * mh / M, 100 * ml / M, 100 * md / M);
                    if (op.saltos) {  // docs/34 §1: el híbrido con saltos y el cribado (rehacer sólo los marcados, κ = 1, ½, ¼)
                        const auto os = top([&](size_t j) { return std::fabs(pa[j].con_saltos); });
                        int as = 0;
                        for (int r = 0; r < kk; ++r)
                            for (int s = 0; s < kk; ++s) as += os[r] == ex[s];
                        rk_salt[i] += static_cast<double>(as) / kk;
                        std::printf(" [con saltos %d; cribado", as);
                        for (int c = 0; c < 3; ++c) {
                            const auto oc = top([&](size_t j) { return std::fabs(pa[j].pred[c] ? pa[j].total : hib[j]); });
                            int ac = 0;
                            for (int r = 0; r < kk; ++r)
                                for (int s = 0; s < kk; ++s) ac += oc[r] == ex[s];
                            rk_crib[c][i] += static_cast<double>(ac) / kk;
                            std::printf(" %d", ac);
                        }
                        std::printf("]");
                    }
                }
                std::printf("\n");
                ++rk_pasos;
            }
            Q.atribuir = false;
        }
        const double ex = Q.med.s_expertos - m0.s_expertos, ng = Q.med.s_ngramas - m0.s_ngramas;
        const double dens = (Q.med.s_leer - m0.s_leer) - ex - ng, calc = Q.med.s_calc - m0.s_calc;
        const uint64_t ac = aciertos - ac0, fa = fallos - fa0;
        std::printf(" %4d  %6zu  %8.2f  %8.2f  %9.2f  (%5.2f  %5.2f)  %10.2f  %9.2f  %8llu  %s  %llu\n", k, paso.size(), t, dens, ex, s_es - es0, s_des - de0, ng, calc,
                    static_cast<unsigned long long>(Q.med.expertos_leidos - m0.expertos_leidos),
                    op.cache > 0 && ac + fa ? (std::to_string(static_cast<int>(100.0 * ac / (ac + fa) + 0.5)) + " %").c_str() : "—",
                    static_cast<unsigned long long>(fallos_pagina() - pf0));
        std::fflush(stdout);
        if (k > 0) fallos_gen += fallos_pagina() - pf0;
        if (k > 0)
            suma[0] += t, suma[1] += dens, suma[2] += ex, suma[3] += ng, suma[4] += calc, suma[5] += s_es - es0, suma[6] += Q.med.s_rec - m0.s_rec,
                suma[7] += Q.med.s_lector - m0.s_lector, suma[8] += Q.med.s_lector_lleno - m0.s_lector_lleno, ++cuenta;
        if (k == n) break;
        if (k == 0 && op.calentar) Q.calentar_residentes();  // docs/26: lo residente, tras el prompt y fuera del token 1
        salida.push_back(mejor[0]);
        paso = {mejor[0]};
        if (HM) {
            HM->anadir(mejor[0]);
            if (mejor[0] >= 0 && mejor[0] <= memoria::BOS) h_visto[mejor[0]] = 1;
        }
    }
    if (HM)
        std::printf("híbrido: %llu de %llu pasos con la mezcla (pasada completa de lm_head); %llu elecciones distintas del LLM solo (misma semilla si muestrea); mezcla %.1f ms por paso abierto\n",
                    static_cast<unsigned long long>(h_abiertos), static_cast<unsigned long long>(h_pasos), static_cast<unsigned long long>(h_cambios),
                    h_abiertos ? 1e3 * h_s / h_abiertos : 0.0);
    contrafactual = true;  // lo que sigue (--verificar) no se traza ni se perturba
    std::printf("\ntexto generado: %s\n", tk.descodificar(salida).c_str());
    if (!op.gpu_expertos.empty())  // docs/120
        std::printf("expertos en la tarjeta: %s; %llu en la tarjeta y %llu en el procesador, %llu subidos; medido: procesador %.3f ms, tarjeta %.3f ms + %.3f ms por capa\n", g_video.motivo.c_str(),
                    static_cast<unsigned long long>(g_video.en_tarjeta), static_cast<unsigned long long>(g_video.en_cpu), static_cast<unsigned long long>(g_video.subidos), g_video.R.c * 1e3,
                    g_video.R.g * 1e3, g_video.R.f * 1e3);
    // coste de VERIFICAR k tokens de una vez (decodificación especulativa, docs/18): tras la generación, pasadas de k
    // tokens del corpus (lo que sigue al prompt); el estado avanza, pero el coste no depende del contenido
    if (!op.verificar.empty()) {
        const int kmax = *std::max_element(op.verificar.begin(), op.verificar.end());  // docs/69: tramos de hasta 1024
        auto mas = tk.codificar(leer_texto(rtexto, desde, static_cast<size_t>(T0 + 2 * kmax + 64) * 12));
        if (mas.size() < static_cast<size_t>(T0 + kmax)) { std::printf("--verificar: texto corto para k = %d\n", kmax); return 1; }
        size_t pos = static_cast<size_t>(T0);
        std::printf("\nverificar k tokens de una vez (expertos: producto directo hasta 16 tokens):\n");
        for (int k : op.verificar) {
            for (int rep = 0; rep < 2; ++rep) {
                if (pos + k > mas.size()) pos = static_cast<size_t>(T0);
                std::vector<int> bloque(mas.begin() + pos, mas.begin() + pos + k);
                pos += k;
                const auto m0 = Q.med;
                const double t0 = ahora();
                if (!Q.adelante(E, bloque, x)) return 1;
                std::vector<float> ult(x.end() - static_cast<size_t>(k) * qwen4::D, x.end());
                if (!Q.cabeza(ult, k, {}, lp, mejor)) return 1;
                const double t = ahora() - t0;
                huella(hu, ult);
                std::printf("  k = %d (vez %d): %.2f s (%.2f s por token; denso %.2f, expertos %.2f, cálculo %.2f; %llu expertos)\n", k, rep + 1, t, t / k,
                            (Q.med.s_leer - m0.s_leer) - (Q.med.s_expertos - m0.s_expertos) - (Q.med.s_ngramas - m0.s_ngramas), Q.med.s_expertos - m0.s_expertos,
                            Q.med.s_calc - m0.s_calc, static_cast<unsigned long long>(Q.med.expertos_leidos - m0.expertos_leidos));
                std::fflush(stdout);
            }
        }
    }
    if (cuenta)
        std::printf("media de %d tokens (sin el prompt): %.4f s/token = denso %.3f + expertos %.3f (E/S %.3f) + n-gramas %.3f + cálculo %.3f (recurrencia %.3f) + resto %.3f; lecturas de expertos %.1f por token\n",
                    cuenta, suma[0] / cuenta, suma[1] / cuenta, suma[2] / cuenta, suma[5] / cuenta, suma[3] / cuenta, suma[4] / cuenta, suma[6] / cuenta,
                    (suma[0] - suma[1] - suma[2] - suma[3] - suma[4]) / cuenta,
                    static_cast<double>(lecturas) / (cuenta + 1));
    if (op.adelanto)
        std::printf("lectura adelantada: %llu piezas densas tomadas de la cola, %llu veces parada; el lector, por token: %.2f s leyendo, %.2f s esperando sitio\n",
                    static_cast<unsigned long long>(Q.med.adelantadas), static_cast<unsigned long long>(Q.med.adelanto_roto), cuenta ? suma[7] / cuenta : 0.0,
                    cuenta ? suma[8] / cuenta : 0.0);
    {
        const auto ri = Q.info_residente();
        if (op.residente_mb || (ngc && F.hay_denso))
            std::printf("residente: %.1f MB en %zu piezas (%s), cargadas en %.2f s; %llu piezas servidas desde la RAM\n", ri.bytes / 1048576.0, ri.piezas,
                        ri.fijado ? "fijadas" : "SIN fijar", ri.s_carga, static_cast<unsigned long long>(Q.med.residentes));
        if (op.pequenos)
            std::printf("vectores pequeños en RAM: %.2f MB, %llu lecturas ahorradas\n", ri.pequenos_bytes / 1048576.0, static_cast<unsigned long long>(Q.med.pequenos));
    }
    if (op.perfil && cuenta) {  // docs/52
        std::vector<std::pair<std::string, qwen4::Modelo::PerfilMm>> v(Q.perfil_mm.begin(), Q.perfil_mm.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.s > b.second.s; });
        double s = 0, w = 0, sl = 0;
        std::printf("perfil del cálculo por token generado (%d tokens):\n  %-44s %9s %10s %9s %8s%s\n", cuenta, "matriz densa", "llamadas", "MB (int8)", "ms", "GB/s",
                    op.perfil_lectura ? "   sólo leer: ms    GB/s" : "");
        for (const auto& [n, p] : v) {
            s += p.s, w += p.pesos, sl += p.s_lectura;
            std::printf("  %-44s %9.1f %10.1f %9.2f %8.1f", n.c_str(), static_cast<double>(p.llamadas) / cuenta, p.pesos / cuenta / 1048576.0, 1e3 * p.s / cuenta, p.s > 0 ? p.pesos / p.s / 1e9 : 0.0);
            if (op.perfil_lectura) std::printf("   %12.2f %7.1f", 1e3 * p.s_lectura / cuenta, p.s_lectura > 0 ? p.pesos / p.s_lectura / 1e9 : 0.0);
            std::printf("\n");
        }
        std::printf("  %-44s %9s %10.1f %9.2f %8.1f", "total de lo denso", "", w / cuenta / 1048576.0, 1e3 * s / cuenta, s > 0 ? w / s / 1e9 : 0.0);
        if (op.perfil_lectura) std::printf("   %12.2f %7.1f", 1e3 * sl / cuenta, sl > 0 ? w / sl / 1e9 : 0.0);
        std::printf("\n");
        std::printf("  expertos (producto sobre los 9 niveles): %.1f por token, %.2f ms por token (%.0f µs cada uno)\n", static_cast<double>(Q.perfil_expertos) / cuenta, 1e3 * Q.perfil_expertos_s / cuenta,
                    Q.perfil_expertos ? 1e6 * Q.perfil_expertos_s / Q.perfil_expertos : 0.0);
        std::printf("  reparto entre hilos: %.0f llamadas por token, %.2f ms por token dentro (todo lo que va en paralelo)\n", static_cast<double>(qwen4::g_para_llamadas) / cuenta, 1e3 * qwen4::g_para_s / cuenta);
    }
    if (Q.tabla2 && Q.med2.tokens) {  // docs/51
        const auto& m2 = Q.med2;
        const uint64_t con = m2.tokens - m2.completas;
        std::printf("lm_head en dos etapas: %llu tokens con la tabla, %llu con la pasada completa (más de %d candidatos); candidatos: media %.0f, máx %llu; por token: tabla %.1f ms, filas del disco %.1f ms\n",
                    static_cast<unsigned long long>(con), static_cast<unsigned long long>(m2.completas), op.cabeza2_max, con ? static_cast<double>(m2.candidatos) / con : 0.0,
                    static_cast<unsigned long long>(m2.max_candidatos), 1e3 * m2.s_tabla / m2.tokens, con ? 1e3 * m2.s_filas / con : 0.0);
        if (op.cabeza2_comprobar)
            std::printf("comprobación con la pasada completa: %llu tokens distintos de %llu\n", static_cast<unsigned long long>(m2.distintos), static_cast<unsigned long long>(con));
    }
    std::printf("huella de las salidas: %016llx\n", static_cast<unsigned long long>(hu));
    if (cuenta) std::printf("fallos de página por token generado: %.0f\n", static_cast<double>(fallos_gen) / cuenta);
#ifdef _WIN32
    {
        PROCESS_MEMORY_COUNTERS pmc{};
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc) && GlobalMemoryStatusEx(&ms))
            std::printf("memoria: pico del proceso %.0f MB (ahora %.0f MB), %lu fallos de página; RAM disponible en el equipo %.0f de %.0f MB\n",
                        pmc.PeakWorkingSetSize / 1048576.0, pmc.WorkingSetSize / 1048576.0, static_cast<unsigned long>(pmc.PageFaultCount),
                        ms.ullAvailPhys / 1048576.0, ms.ullTotalPhys / 1048576.0);
    }
#endif
    if (op.elastica) std::printf("RAM elástica: %d expertos por capa al terminar, %ld subidas y %ld bajadas, la más lenta %.0f ms\n", g_ela.C, g_ela.subidas, g_ela.bajadas, g_ela.s_peor * 1e3);
    if (op.cache > 0) std::printf("caché: %llu aciertos, %llu fallos (%.1f %%, todo incluido)\n", static_cast<unsigned long long>(aciertos),
                                  static_cast<unsigned long long>(fallos), 100.0 * aciertos / std::max<uint64_t>(1, aciertos + fallos));
    if (lotes)
        std::printf("E/S en paralelo (docs/27): %llu capas con lecturas pedidas a la vez, %.2f expertos por capa de media\n", static_cast<unsigned long long>(lotes),
                    static_cast<double>(en_lote) / lotes);
    if (op.comprobar)
        std::printf("Freivalds de los logits (docs/30 §1): %d comprobaciones, %d saltos; peor razón desvío/tolerancia sin fallo %.3g "
                    "(tolerancia ≤ %.3g logits); coste: %.2f s la primera vez (acumular s = Wᵀr), %.4f s por token después\n",
                    ver_hechas, ver_saltos, ver_razon, ver_tol, ver_s0, cuenta ? (Q.med.s_verificar - ver_s0) / std::max(1, cuenta) : 0.0);
    if (registrar) {  // docs/34 §3: la raíz final y la comprobación de todas las pruebas contra las raíces publicadas
        std::fclose(frg), std::fclose(frz);
        const size_t n = ARG.tam();
        int inc = 0, con = 0, pmax = 0;
        for (size_t m = 0; m < n; ++m) {
            const auto p = ARG.inclusion(m, n);
            inc += piezas::verificar_inclusion(m, n, ARG.hojas[m], p, ARG.raiz());
            pmax = std::max(pmax, static_cast<int>(p.size()));
            con += piezas::verificar_consistencia(m + 1, n, rg_raices[m], ARG.raiz(), ARG.consistencia(m + 1, n));
        }
        std::printf("registro de Merkle (docs/34 §3): %zu pasos, raíz %s; inclusión %d/%zu (≤ %d hashes), consistencia de cada raíz publicada con la final %d/%zu; "
                    "coste %.2f ms por paso (SHA-256 de los %zu estados y la hoja)\n",
                    n, piezas::hex(ARG.raiz()).c_str(), inc, n, pmax, con, n, 1e3 * rg_s / std::max<size_t>(1, n), prg.estados.size());
    }
    if (cm_pasos)
        std::printf("certificado del muestreo (docs/34 §2; T = %.2f, top-k %d, min-p %.3f): %ld de %ld (%.1f %%) con la cota barata, %ld (%.1f %%) con la exacta de "
                    "%.0f filas por paso; tokens inseguros por paso %.0f → %.0f; banda media %.2g; coste por paso: preparar %.3f s, %.2f ms por semilla, nivel 1 %.2f s; "
                    "opciones cubiertas en %ld de %ld\n",
                    op.cm_T, op.cm_k, op.cm_minp, cm_c0, cm_total, 100.0 * cm_c0 / cm_total, cm_c1, 100.0 * cm_c1 / cm_total, cm_refin / cm_pasos, cm_insg0 / cm_pasos,
                    cm_insg1 / cm_pasos, cm_banda / cm_total, cm_s_prep / cm_pasos, 1e3 * cm_s_sem / cm_total, cm_s_ref / cm_pasos, cm_cubiertos, cm_total);
    if (op.certificar && cer_hechos)
        std::printf("certificado de la decisión (docs/32 §4): %d de %d pasos certificados; peor error real/cota %.3g; menor margen/(β*₁+β*₂) %.3g; "
                    "rivales tras la cota barata %.2f de media; coste: %.2f s el primer paso (incluye las normas de las %d filas), %.4f s por token después\n",
                    cer_si, cer_hechos, cer_peor_err, cer_min_holgura, cer_rb / cer_hechos, cer_s0, qwen4::VOCAB,
                    cuenta ? (Q.med.s_certificar - cer_s0) / cuenta : 0.0);
    if (at_pasos) {
        // x frente a y en los pares que tengan los dos: correlación, diferencia relativa mediana, mismo signo
        auto comparar = [&](const char* nx, const char* ny, auto tiene, auto fx, auto fy) {
            double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, signo = 0;
            std::vector<double> rel;
            int m = 0;
            for (const auto& p : pares) {
                if (!tiene(p)) continue;
                const double x = fx(p), y = fy(p);
                sx += x, sy += y, sxx += x * x, syy += y * y, sxy += x * y, ++m;
                rel.push_back(std::fabs(x - y) / std::max(1e-12, std::fabs(y))), signo += (x > 0) == (y > 0);
            }
            if (m < 2) return;
            std::sort(rel.begin(), rel.end());
            const double cv = sxy / m - sx / m * sy / m, vx = sxx / m - sx / m * sx / m, vy = syy / m - sy / m * sy / m;
            std::printf("  %s frente a %s: %d pares, correlación %.3f, diferencia relativa mediana %.2f, mismo signo %.0f %%\n", nx, ny, m, cv / std::sqrt(vx * vy),
                        rel[(rel.size() - 1) / 2], 100 * signo / m);
        };
        auto dla = [](const ParAt& p) { return p.dla; };
        auto lineal = [](const ParAt& p) { return p.lineal; };
        auto directo = [](const ParAt& p) { return p.directo; };
        auto total = [](const ParAt& p) { return p.total; };
        auto corr = [&](bool con_total) {
            if (con_total) comparar("directo congelado", "efecto TOTAL (rehacer el token sin él)", [](const ParAt& p) { return p.hay_total; }, dla, total);
            else comparar("directo congelado", "directo REAL (mezcla final recalculada)", [](const ParAt& p) { return p.hay_directo; }, dla, directo);
        };
        if (op.gradiente) {
            comparar("LINEAL (pasada hacia atrás)", "efecto TOTAL", [](const ParAt& p) { return p.hay_total && p.hay_lineal; }, lineal, total);
            comparar("  (sin cambio de ruta) LINEAL", "efecto TOTAL", [](const ParAt& p) { return p.hay_total && p.hay_lineal && p.rutas == 0; }, lineal, total);
            comparar("  (con cambio de ruta) LINEAL", "efecto TOTAL", [](const ParAt& p) { return p.hay_total && p.hay_lineal && p.rutas > 0; }, lineal, total);
            auto hibrido = [](const ParAt& p) { return p.hibrido; };
            comparar("HÍBRIDO (directo exacto + resto lineal)", "efecto TOTAL", [](const ParAt& p) { return p.hay_total && p.hay_lineal; }, hibrido, total);
            comparar("  (sin cambio de ruta) HÍBRIDO", "efecto TOTAL", [](const ParAt& p) { return p.hay_total && p.hay_lineal && p.rutas == 0; }, hibrido, total);
            comparar("  (con cambio de ruta) HÍBRIDO", "efecto TOTAL", [](const ParAt& p) { return p.hay_total && p.hay_lineal && p.rutas > 0; }, hibrido, total);
            comparar("directo congelado", "efecto TOTAL (los mismos pares)", [](const ParAt& p) { return p.hay_total && p.hay_lineal; }, dla, total);
            {
                int con = 0, n = 0;
                for (const auto& p : pares)
                    if (p.hay_total) ++n, con += p.rutas > 0;
                if (n) std::printf("  quitar un componente cambia los 8 expertos de alguna capa posterior en %d de %d casos (%.0f %%)\n", con, n, 100.0 * con / n);
            }
            comparar("directo REAL", "efecto TOTAL (mismos pares que se muestran)", [](const ParAt& p) { return p.hay_total && p.hay_directo; }, directo, total);
            comparar("LINEAL", "efecto TOTAL (mismos pares que se muestran)", [](const ParAt& p) { return p.hay_total && p.hay_directo; }, lineal, total);
            std::printf("  pasada hacia atrás: %.2f s de media (%d pasos); camino directo exacto de todos: %.2f s; rehacer el token sin un componente: %.2f s de media (%d veces)\n",
                        at_s_atras / std::max(1, at_n_atras), at_n_atras, at_s_hib / std::max(1, at_n_atras), at_s_total / std::max(1, at_n_total), at_n_total);
            if (!der_rel.empty()) {
                std::sort(der_rel.begin(), der_rel.end());
                std::printf("  derivada numérica (factor ±%g) frente a la lineal: %zu componentes sin cambio de ruta, diferencia relativa mediana %.2g, máxima %.2g "
                            "(%d más con cambio de ruta en ±ε, fuera de la comprobación)\n",
                            op.derivada, der_rel.size(), der_rel[(der_rel.size() - 1) / 2], der_rel.back(), der_saltos);
            } else if (der_saltos)
                std::printf("  derivada numérica: los %d comprobados cambian alguna ruta en ±ε\n", der_saltos);
            if (rk_pasos) {
                std::printf("  ordenación (%d pasos con todos los totales): del top-k del efecto total, encontrados por el orden", rk_pasos);
                std::printf("\n");
                for (int i = 0; i < 3; ++i)
                    std::printf("    k=%2d: híbrido %.0f %%, lineal %.0f %%, congelado %.0f %%; masa del top-k exacto que recogen %.0f / %.0f / %.0f %%\n", KS3[i],
                                100 * rk_hib[i] / rk_pasos, 100 * rk_lin[i] / rk_pasos, 100 * rk_dla[i] / rk_pasos, 100 * ms_hib[i] / rk_pasos,
                                100 * ms_lin[i] / rk_pasos, 100 * ms_dla[i] / rk_pasos);
            }
            if (op.saltos) {  // docs/34 §1
                std::printf("cambios de ruta (docs/34 §1): canales = el logit + el margen r_a − r_b del enrutador de cada capa (a = 8.º elegido, b = 9.º)\n");
                if (mg_pred.size() > 1) {
                    double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sg = 0;
                    std::vector<double> rel;
                    const size_t m = mg_pred.size();
                    for (size_t i = 0; i < m; ++i) {
                        const double x = mg_pred[i], y = mg_real[i];
                        sx += x, sy += y, sxx += x * x, syy += y * y, sxy += x * y, sg += (x > 0) == (y > 0);
                        rel.push_back(std::fabs(x - y) / std::max(1e-12, std::fabs(y)));
                    }
                    std::sort(rel.begin(), rel.end());
                    const double cv = sxy / m - sx / m * sy / m, vx = sxx / m - sx / m * sx / m, vy = syy / m - sy / m * sy / m;
                    std::printf("  Δ margen predicho (−⟨g_m, c⟩) frente al real, en las capas de antes del primer cambio: %zu pares, correlación %.3f, "
                                "diferencia relativa mediana %.2f, mismo signo %.0f %%\n", m, cv / std::sqrt(vx * vy), rel[(m - 1) / 2], 100 * sg / m);
                }
                if (sl_cambios)
                    std::printf("  capas que cambian al rehacer: %d; de ellas justo «8.º → 9.º»: %d (%.0f %%)\n", sl_cambios, sl_intercambios, 100.0 * sl_intercambios / sl_cambios);
                for (int c = 0; c < 3; ++c) {
                    int vp = 0, fp = 0, fn = 0, vn = 0, cvp = 0, cfp = 0, cfn = 0, primero = 0, con = 0, marcados = 0, n = 0;
                    for (const auto& p : pares) {
                        if (!p.hay_saltos) continue;
                        ++n;
                        const bool hay = p.real != 0, dice = p.pred[c] != 0;
                        vp += hay && dice, fp += !hay && dice, fn += hay && !dice, vn += !hay && !dice, marcados += dice;
                        cvp += __builtin_popcountll(p.real & p.pred[c]), cfp += __builtin_popcountll(~p.real & p.pred[c]), cfn += __builtin_popcountll(p.real & ~p.pred[c]);
                        if (hay) ++con, primero += (p.pred[c] >> __builtin_ctzll(p.real) & 1);
                    }
                    if (!n) continue;
                    std::printf("  κ = %.2f: componentes con algún cambio: acierta %d de %d (%.0f %%), falsas alarmas %d de %d sin cambio; marca %d de %d (%.0f %%); "
                                "la PRIMERA capa que cambia, predicha en %.0f %%; por capa: %d aciertos, %d falsas, %d perdidas\n",
                                KAPPA[c], vp, vp + fn, 100.0 * vp / std::max(1, vp + fn), fp, fp + vn, marcados, n, 100.0 * marcados / n, 100.0 * primero / std::max(1, con),
                                cvp, cfp, cfn);
                }
                auto con_saltos = [](const ParAt& p) { return p.con_saltos; };
                auto oraculo = [](const ParAt& p) { return p.oraculo; };
                auto hibrido = [](const ParAt& p) { return p.hibrido; };
                auto total = [](const ParAt& p) { return p.total; };
                comparar("HÍBRIDO", "efecto TOTAL", [](const ParAt& p) { return p.hay_saltos; }, hibrido, total);
                comparar("HÍBRIDO − saltos predichos (κ = 1)", "efecto TOTAL", [](const ParAt& p) { return p.hay_saltos; }, con_saltos, total);
                comparar("  (con cambio de ruta) HÍBRIDO − saltos predichos", "efecto TOTAL", [](const ParAt& p) { return p.hay_saltos && p.real; }, con_saltos, total);
                comparar("  (con cambio de ruta) HÍBRIDO − saltos REALES (oráculo)", "efecto TOTAL", [](const ParAt& p) { return p.hay_saltos && p.real; }, oraculo, total);
                comparar("  (con cambio de ruta) HÍBRIDO", "efecto TOTAL", [](const ParAt& p) { return p.hay_saltos && p.real; }, hibrido, total);
                for (int c = 0; c < 3; ++c) {
                    comparar(c == 0 ? "CRIBADO κ = 1 (rehacer los marcados)" : c == 1 ? "CRIBADO κ = ½" : "CRIBADO κ = ¼", "efecto TOTAL",
                             [](const ParAt& p) { return p.hay_saltos; }, [c](const ParAt& p) { return p.pred[c] ? p.total : p.hibrido; }, total);
                    comparar("  sus NO marcados: HÍBRIDO", "efecto TOTAL", [c](const ParAt& p) { return p.hay_saltos && !p.pred[c]; }, hibrido, total);
                }
                if (rk_pasos)
                    for (int i = 0; i < 3; ++i)
                        std::printf("    k=%2d: encontrados del top-k exacto: híbrido con saltos %.0f %%; cribado κ = 1, ½, ¼: %.0f / %.0f / %.0f %%\n", KS3[i],
                                    100 * rk_salt[i] / rk_pasos, 100 * rk_crib[0][i] / rk_pasos, 100 * rk_crib[1][i] / rk_pasos, 100 * rk_crib[2][i] / rk_pasos);
            }
        }
        double st = 0;
        for (double v : at_tipo) st += v;
        std::printf("atribución directa (docs/32 §3), %d pasos: identidad Σ componentes = logit con error relativo ≤ %.2g (de Σ|c|)\n", at_pasos, at_ident);
        std::printf("  reparto de Σ|c|: incrustación %.1f %%, n-gramas %.1f %%, mezclas %.1f %%, compartidos %.1f %%, expertos %.1f %%\n", 100 * at_tipo[0] / st,
                    100 * at_tipo[1] / st, 100 * at_tipo[2] / st, 100 * at_tipo[3] / st, 100 * at_tipo[4] / st);
        corr(false);
        corr(true);
    }
    if (op.predecir_k > 0)
        std::printf("predicción (docs/28 §2): %d primeros de la capa l+%d; %llu expertos traídos, %llu pedidos después de verdad (%.1f %%)\n", op.predecir_k,
                    op.predecir_d, static_cast<unsigned long long>(pred_leidos), static_cast<unsigned long long>(pred_utiles),
                    100.0 * pred_utiles / std::max<uint64_t>(1, pred_leidos));
    if (op.predecir_medir)
        for (int d = 1; d <= 2; ++d) {
            std::printf("predicción a distancia %d: %llu expertos pedidos (%llu faltaban en la caché); en los k primeros predichos:", d,
                        static_cast<unsigned long long>(med_todos[d]), static_cast<unsigned long long>(med_faltan[d]));
            for (int i = 0; i < 5; ++i)
                std::printf("  k=%d %.1f %% (faltaban %.1f %%)", KS[i], 100.0 * med_ac_todos[d][i] / std::max<uint64_t>(1, med_todos[d]),
                            100.0 * med_ac_faltan[d][i] / std::max<uint64_t>(1, med_faltan[d]));
            std::printf("\n");
        }
    for (size_t k = 0; k < peticiones.size(); ++k) esperar_peticion(static_cast<int>(k));
    if (es_error) std::printf("ATENCIÓN: alguna lectura de expertos falló\n");
    if (hq != INVALID_HANDLE_VALUE) CloseHandle(hq);
    for (auto& [a, h] : hs) CloseHandle(h);
    for (auto& ev : eventos) CloseHandle(ev);
    return 0;
}

#ifdef _WIN32
#include <shellapi.h>
// Windows entrega argv en la página de códigos ANSI: «í» llega como el byte 0xED suelto, que el BPE trata como un
// byte inválido. Se toman los argumentos en UTF-16 y se pasan a UTF-8.
static std::vector<std::string> argumentos_utf8() {
    std::vector<std::string> r;
    int n = 0;
    wchar_t** w = CommandLineToArgvW(GetCommandLineW(), &n);
    for (int i = 0; w && i < n; ++i) {
        const int len = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, nullptr, 0, nullptr, nullptr);
        std::string s(static_cast<size_t>(len > 0 ? len : 1), '\0');
        WideCharToMultiByte(CP_UTF8, 0, w[i], -1, s.data(), len, nullptr, nullptr);
        s.resize(std::strlen(s.c_str()));
        r.push_back(s);
    }
    if (w) LocalFree(w);
    return r;
}
#endif

int main(int argc, char** argv) {
    // docs/125: la interfaz lee lo que escribe el servidor; sin esto, si el motor se cae se pierden las últimas líneas
    if (argc > 1 && std::strcmp(argv[1], "servidor") == 0) std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::set_new_handler([] {  // docs/128: sin memoria, el proceso moría sin decir nada (en cualquier hilo)
        static const char m[] = "\nQuetzal: se acabó la memoria del equipo. Cierra otros programas o usa menos RAM (--ram) y vuelve a abrirlo.\n";
        std::fputs(m, stdout), std::fflush(stdout);
        std::_Exit(3);
    });
    // la piscina de hilos espera girando 500 µs por defecto; aquí, con lecturas del disco en otros hilos, 50 µs es
    // mejor (docs/18: 6,35 → 5,21 s por token). Se respeta NG_ESPERA_US si viene dada.
    if (!std::getenv("NG_ESPERA_US")) _putenv_s("NG_ESPERA_US", "50");
#ifdef _WIN32
    const auto a8 = argumentos_utf8();
    std::vector<char*> p8;
    for (const auto& s : a8) p8.push_back(const_cast<char*>(s.c_str()));
    if (static_cast<int>(p8.size()) == argc) argv = p8.data();
#endif
    // docs/91: --rope-exacto en cualquier modo (giros de RoPE con fase entera, nucleo/qwen4.hpp giro_exacto); apagado por defecto
    // docs/99: --rope toroide en cualquier modo (los giros los hace el núcleo del toroide del usuario, piezas/toroide); apagado
    std::vector<char*> sin_rope;
    for (int i = 0; i < argc; ++i)
        if (std::strcmp(argv[i], "--rope-exacto") == 0) ng::qwen4::rope_exacto = true;
        else if (std::strcmp(argv[i], "--rope") == 0 && i + 1 < argc && std::strcmp(argv[i + 1], "toroide") == 0) ng::qwen4::rope_toroide = true, ++i;
        else if (std::strcmp(argv[i], "--kv8") == 0) ng::qwen4::kv8 = true;  // docs/100
        else if (std::strcmp(argv[i], "--kv8-g64") == 0) ng::qwen4::kv8 = true, ng::qwen4::kv8_grupo = 64;
        else if (std::strcmp(argv[i], "--atencion-simd") == 0) ng::qwen4::atencion_simd = true;  // docs/101
        else sin_rope.push_back(argv[i]);
    if (ng::qwen4::kv8) std::printf("[docs/100: K y V de la atención completa guardados con 8 bits por número (escala por grupo de %d)]\n", ng::qwen4::kv8_grupo);
    if (ng::qwen4::atencion_simd) std::printf("[docs/101: productos de la atención completa con AVX2]\n");
    if (ng::qwen4::rope_exacto || ng::qwen4::rope_toroide || ng::qwen4::kv8 || ng::qwen4::atencion_simd) {
        argc = static_cast<int>(sin_rope.size()), argv = sin_rope.data();
        if (ng::qwen4::rope_toroide) std::printf("[docs/99: giros de RoPE con el núcleo del toroide (cuaterniones de dos lados, fase entera de 64 bits)]\n");
        else if (ng::qwen4::rope_exacto) std::printf("[docs/91: giros de RoPE exactos (fase entera de 64 bits)]\n");
    }
    if (argc < 4) {
        std::printf("uso: qwen4 comprobar|ppl|generar <modelo> <tokenizer.json> [...]\n");
        return 1;
    }
    const std::string m = argv[1];
    if (m == "comprobar") return comprobar(argv[2], argv[3]);
    if (m == "editar" && argc > 9) return editar(argc, argv);  // docs/38
    if (m == "editar2" && argc > 10) return editar2(argc, argv);  // docs/39
    if (m == "ajustar-sesgo" && argc > 10) return ajustar_sesgo(argc, argv);  // docs/38
    if (m == "fisher" && argc > 8) return fisher(argc, argv);  // docs/110 §18
    if (m == "ppl" && argc > 4) {
        int T = 128;
        size_t desde = 0;
        int pos = 0;
        Opciones op;
        for (int i = 5; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--volcar" && i + 1 < argc) op.volcar = argv[++i];
            else if (a == "--sombra") op.sombra = true;
            else if (a == "--memoria" && i + 2 < argc) {
                op.memoria = std::atoi(argv[++i]);
                const std::string c = argv[++i];
                if (c == "todas")
                    for (int l = 0; l < qwen4::CAPAS; ++l) op.capas_memoria.push_back(l);
                else {
                    std::stringstream ss(c);
                    std::string x;
                    while (std::getline(ss, x, ',')) op.capas_memoria.push_back(std::atoi(x.c_str()));
                }
            } else if (a == "--expertos" && i + 1 < argc) op.expertos = argv[++i];
            else if (a == "--oficial") op.denso = OFICIAL_DENSO, op.expertos = OFICIAL_EXPERTOS, op.lineal4 = OFICIAL_LINEAL4;  // docs/58
            else if (a == "--rtn9") op.rtn9 = true;
            else if (a == "--logp" && i + 1 < argc) op.logp = argv[++i];
            else if (a == "--denso" && i + 1 < argc) op.denso = argv[++i];
            else if (a == "--argmax" && i + 1 < argc) op.argmax = argv[++i];
            else if (a == "--volcar-final" && i + 1 < argc) op.volcar_final = argv[++i];
            else if (a == "--topk" && i + 2 < argc) op.topk = argv[i + 1], op.topk_k = std::atoi(argv[i + 2]), i += 2;
            else if (a == "--puntuaciones" && i + 1 < argc) op.puntuaciones = argv[++i];
            else if (a == "--volcar-enrutador" && i + 1 < argc) op.volcar_enrutador = argv[++i];
            else if (a == "--enrutador-original") op.enrutador_original = true;
            else if (a == "--expertos16") op.expertos_i16 = 1;  // (ya es el defecto; se acepta por las colas viejas)
            else if (a == "--expertos16al") op.expertos_i16 = 2;
            else if (a == "--expertos-float") op.expertos_i16 = 0;
            else if (a == "--denso16") op.denso_i16 = true;
            else if (a == "--lineal4" && i + 1 < argc) op.lineal4 = argv[++i];
            else if (a == "--literal") op.literal = true;
            else if (a == "--detalle") op.detalle = true;
            else if (a == "--ids" && i + 1 < argc) op.ids_archivo = argv[++i];
            else if (a == "--podar" && i + 1 < argc) op.podar = argv[++i];
            else if (a == "--atras-filas" && i + 1 < argc) op.atras_filas = std::atoi(argv[++i]);
            else if (a == "--sesgo-logits" && i + 1 < argc) op.sesgo_logits = argv[++i];
            else if (a == "--beta-sorpresa" && i + 2 < argc) op.beta_sorpresa = argv[i + 1], op.beta_gamma = static_cast<float>(std::atof(argv[i + 2])), i += 2;
            else if (a == "--sesgo-cache" && i + 2 < argc) op.sesgo_h = static_cast<float>(std::atof(argv[i + 1])), op.sesgo_C = std::atoi(argv[i + 2]), i += 2;
            else if (a == "--barajar" && i + 2 < argc) op.barajar_w = std::atoi(argv[i + 1]), op.barajar_desde = std::atoi(argv[i + 2]), i += 2;
            else if (a == "--beta" && i + 1 < argc) op.aj_beta = static_cast<float>(std::atof(argv[++i]));
            else if (a == "--simular9") op.simular9 = 1;
            else if (a == "--simular9-lmhead") op.simular9 = 2;
            else if (a == "--simular9-solo" && i + 1 < argc) op.simular9 = std::max(op.simular9, 1), op.simular9_solo = argv[++i];
            else if (a == "--simular4" && i + 1 < argc) op.simular4 = argv[++i];
            else if (a == "--simular4-grupo" && i + 1 < argc) op.simular4_grupo = std::atoi(argv[++i]);
            else if (a == "--simular4-gptq" && i + 1 < argc) op.simular4_gptq = argv[++i];
            else if (a == "--hess" && i + 1 < argc) op.hess = argv[++i];
            else if (a == "--hess-salida" && i + 1 < argc) {  // docs/111 §5
                std::stringstream ss(argv[++i]);
                for (std::string x; std::getline(ss, x, ',');) op.hess_salida.push_back(std::atoi(x.c_str()));
            }
            else if (a == "--hess-cual" && i + 1 < argc) op.hess_cual = std::atoi(argv[++i]);  // docs/110 §17
            else if (a == "--alfa" && i + 1 < argc) op.aj_alfa = static_cast<float>(std::atof(argv[++i]));
            // docs/56
            else if (a == "--informe" && i + 1 < argc) op.informe = argv[++i];
            else if (a == "--lente-ultimos" && i + 1 < argc) op.lente_ultimos = std::atoi(argv[++i]);
            else if (a == "--lente-pos" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                for (std::string v; std::getline(ss, v, ',');) op.lente_pos.push_back(std::atoi(v.c_str()));
            } else if (a == "--informe-gradiente") op.informe_gradiente = true;
            else if (a == "--alarma-cal" && i + 1 < argc) op.alarma_cal = argv[++i];
            else if (a == "--alarma-n" && i + 1 < argc) op.alarma_n = std::atoi(argv[++i]);
            else if (a == "--alarma-c" && i + 1 < argc) op.alarma_c = std::atof(argv[++i]);
            else if ((a == "--lente-entrenar" || a == "--lente-evaluar") && i + 3 < argc) {
                const bool ev = a == "--lente-evaluar";
                if (ev && i + 4 >= argc) { std::printf("--lente-evaluar <test.txt> <desde,…> <T> <N>\n"); return 1; }
                (ev ? op.le_test : op.le_train) = argv[i + 1];
                std::stringstream ss(argv[i + 2]);
                for (std::string v; std::getline(ss, v, ',');) (ev ? op.le_desde_test : op.le_desde_train).push_back(std::strtoull(v.c_str(), nullptr, 10));
                (ev ? op.le_T_test : op.le_T_train) = std::atoi(argv[i + 3]);
                if (ev) op.le_N = std::atoi(argv[i + 4]);
                i += ev ? 4 : 3;
            } else if (a == "--lente-capas" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                for (std::string v; std::getline(ss, v, ',');) op.le_capas.push_back(std::atoi(v.c_str()));
            } else if (a == "--lente-kappa" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                for (std::string v; std::getline(ss, v, ',');) op.le_kappa.push_back(std::atof(v.c_str()));
            }
            else if (pos == 0) T = std::atoi(a.c_str()), ++pos;
            else if (pos == 1) desde = std::strtoull(a.c_str(), nullptr, 10), ++pos;
            else { std::printf("argumento desconocido: %s\n", a.c_str()); return 1; }
        }
        return ppl(argv[2], argv[3], argv[4], T, desde, op);
    }
    if ((m == "velocidad" && argc > 7) || (m == "servidor" && argc > 3)) {  // docs/66: servidor <modelo> <tokenizer> [opciones]
        OpcVel op;
        op.servidor = m == "servidor";
        for (int i = op.servidor ? 4 : 8; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--puerto" && i + 1 < argc) op.puerto = std::atoi(argv[++i]);
            else if (a == "--web" && i + 1 < argc) op.web = argv[++i];
            else if (a == "--sistema" && i + 1 < argc) op.sistema = argv[++i];
            else if (a == "--aparcar" && i + 1 < argc) op.aparcar = argv[++i];  // docs/89
            else if (a == "--visual" && i + 1 < argc) op.visual = argv[++i];
            else if (a == "--max-respuesta" && i + 1 < argc) op.max_respuesta = std::max(1, std::atoi(argv[++i]));
            else if (a == "--max-contexto" && i + 1 < argc) op.max_contexto = std::max(256, std::atoi(argv[++i]));
            else if (a == "--paso-indicacion" && i + 1 < argc) op.paso_indicacion = std::max(0, std::atoi(argv[++i]));
            else if (a == "--denso" && i + 1 < argc) op.denso = argv[++i];
            else if (a == "--expertos" && i + 1 < argc) op.expertos = argv[++i];
            else if (a == "--cache" && i + 1 < argc) op.cache = std::atoi(argv[++i]);
            else if (a == "--cache-politica" && i + 1 < argc) {
                const std::string p = argv[++i];
                if (p != "lru" && p != "lfu") { std::printf("--cache-politica: lru o lfu\n"); return 1; }
                op.cache_lru = p == "lru";
            }
            else if (a == "--cache-h" && i + 1 < argc) op.cache_h = std::atof(argv[++i]);
            else if (a == "--sesgo-cache" && i + 1 < argc) op.sesgo_cache = static_cast<float>(std::atof(argv[++i]));
            else if (a == "--desempaquetar") op.desempaquetar = true;
            else if (a == "--expertos16") op.expertos_i16 = 1;  // (ya es el defecto; se acepta por las colas viejas)
            else if (a == "--expertos16al") op.expertos_i16 = 2;
            else if (a == "--expertos-float") op.expertos_i16 = 0;
            else if (a == "--denso16") op.denso_i16 = true;
            else if (a == "--lineal4" && i + 1 < argc) op.lineal4 = argv[++i];
            else if (a == "--oficial")  // docs/58: la configuración oficial (docs/55 §4, decisión del 2026-12-10)
                op.denso = OFICIAL_DENSO, op.expertos = OFICIAL_EXPERTOS, op.lineal4 = OFICIAL_LINEAL4, op.cabeza2 = OFICIAL_CABEZA2, op.ram_mb = OFICIAL_RAM_MB,
                op.adelanto = true, op.pequenos = true;
            else if (a == "--prompts" && i + 2 < argc) op.prompts = argv[i + 1], op.prompts_salida = argv[i + 2], i += 2;
            else if (a == "--lista" && i + 3 < argc) op.lista = argv[i + 1], op.lista_dir = argv[i + 2], op.lista_k = std::atoi(argv[i + 3]), i += 3;
            else if (a == "--cabeza-ref" && i + 1 < argc) op.cabeza_ref = argv[++i];
            else if (a == "--adelanto") op.adelanto = true;
            else if (a == "--parche" && i + 1 < argc) op.parche = argv[++i];
            else if (a == "--metacognicion" && i + 1 < argc) op.metacognicion = argv[++i];
            else if (a == "--medir-margen") op.medir_margen = true;
            else if (a == "--dudas-completar" && i + 1 < argc) op.dudas_completar = std::clamp(std::atoi(argv[++i]), 0, 5);  // motor 117
            else if (a == "--dudas-comprobar") op.dudas_comprobar = true;
            else if (a == "--lineal4-sin" && i + 1 < argc) g_lineal4_sin = argv[++i];  // motor 120 (docs/110 §13)
            else if (a == "--expertos8" && i + 1 < argc) op.expertos8 = argv[++i];    // motor 118 (docs/110 §8)
            else if (a == "--contar-uso" && i + 1 < argc) op.contar_uso = argv[++i];  // motor 118
            else if (a == "--mtp" && i + 1 < argc) op.mtp = argv[++i];  // docs/122
            else if (a == "--lm-entero") mayores_tabla_si = false;  // docs/122
            else if (a == "--ram-elastica") op.elastica = 1;  // docs/123
            else if (a == "--ram-vaiven") op.elastica = 2;
            else if (a == "--mtp-siempre") op.mtp_siempre = true;
            else if (a == "--volcar-mtp" && i + 1 < argc) op.volcar_mtp = argv[++i];  // docs/122
            else if (a == "--gpu-expertos" && i + 1 < argc) op.gpu_expertos = argv[++i];  // docs/120
            else if (a == "--gpu" && i + 1 < argc) op.gpu = std::string(argv[++i]) == "si";
            else if (a == "--alineacion" && i + 1 < argc) op.alineacion = argv[++i];
            else if (a == "--sin-parches") op.sin_parches = true;
            else if (a == "--huella-arranque") op.huella_arranque = true;                                       // docs/106 (A3)
            else if (a == "--bucles" && i + 1 < argc) op.cortar_bucles = std::string(argv[++i]) == "cortar";  // docs/106 (A4)
            else if (a == "--alfabeto" && i + 1 < argc) op.alfabeto_contexto = std::string(argv[++i]) == "contexto";  // docs/106 §15
            else if (a == "--lectura-capas" && i + 1 < argc) op.lectura_capas = std::max(0, std::atoi(argv[++i]));      // docs/107
            else if (a == "--probar-capas" && i + 1 < argc) op.probar_capas = std::max(0, std::atoi(argv[++i]));
            else if (a == "--probar-tramo" && i + 1 < argc) op.probar_tramo = std::max(1, std::atoi(argv[++i]));
            else if (a == "--probar-ref") op.probar_ref = true;
            else if (a == "--probar-perfil") op.probar_perfil = true;
            else if (a == "--probar-solo") op.probar_solo = true;
            else if (a == "--probar-denso") op.probar_denso = true;
            else if (a == "--probar-hilos") op.probar_hilos = true;
            else if (a == "--denso-directo") op.denso_directo = true;
            else if (a == "--residente" && i + 1 < argc) op.residente_mb = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--ram" && i + 1 < argc) op.ram_mb = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--cabeza2" && i + 1 < argc) op.cabeza2 = argv[++i];
            else if (a == "--cabeza2-delta" && i + 1 < argc) op.cabeza2_delta = std::atof(argv[++i]);
            else if (a == "--cabeza2-max" && i + 1 < argc) op.cabeza2_max = std::atoi(argv[++i]);
            else if (a == "--cabeza2-comprobar") op.cabeza2_comprobar = true;
            else if (a == "--perfil") op.perfil = true;
            else if (a == "--hibrido" && i + 1 < argc) op.hibrido = argv[++i];
            else if (a == "--muestrear" && i + 1 < argc) op.m_T = std::atof(argv[++i]);
            else if (a == "--top-k" && i + 1 < argc) op.m_top_k = std::atoi(argv[++i]);
            else if (a == "--top-p" && i + 1 < argc) op.m_top_p = std::atof(argv[++i]);
            else if (a == "--min-p" && i + 1 < argc) op.m_min_p = std::atof(argv[++i]);
            else if (a == "--semilla" && i + 1 < argc) op.m_semilla = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--hibrido-historia" && i + 1 < argc) op.hibrido_historia = std::strtoull(argv[++i], nullptr, 10);
            else if (a == "--hibrido-cubo-min" && i + 1 < argc) op.hibrido_cubo_min = std::atoi(argv[++i]);
            else if (a == "--perfil-lectura") op.perfil = op.perfil_lectura = true;
            else if (a == "--residente-orden" && i + 1 < argc) {
                const std::string o = argv[++i];
                op.residente_orden = o == "final" ? 1 : o == "repartido" ? 2 : 0;
                op.orden_dado = true;
            }
            else if (a == "--no-fijar") op.fijar = false;
            else if (a == "--no-fijar-cache") op.fijar_cache = false;
            else if (a == "--no-calentar") op.calentar = false, op.fijar_cache = false;
            else if (a == "--es-serie") op.es_paralela = false;
            else if (a == "--sin-primero-listos") op.primero_listos = false;
            else if (a == "--predecir" && i + 1 < argc) op.predecir_k = std::atoi(argv[++i]);
            else if (a == "--predecir-d" && i + 1 < argc) op.predecir_d = std::max(1, std::min(2, std::atoi(argv[++i])));
            else if (a == "--predecir-medir") op.predecir_medir = true;
            else if (a == "--comprobar") op.comprobar = true;
            else if (a == "--comprobar-lambda" && i + 1 < argc) op.comprobar = true, op.comprobar_lambda = std::atof(argv[++i]);
            else if (a == "--fallo" && i + 3 < argc)
                op.comprobar = true, op.fallo_token = std::atoi(argv[i + 1]), op.fallo_fila = std::atoi(argv[i + 2]),
                op.fallo_delta = static_cast<float>(std::atof(argv[i + 3])), i += 3;
            else if (a == "--pequenos") op.pequenos = true;
            else if (a == "--certificar") op.certificar = true;
            else if (a == "--registro" && i + 1 < argc) op.registro = argv[++i], op.certificar = true;
            else if (a == "--certificar-muestreo" && i + 4 < argc)
                op.cm_T = std::atof(argv[i + 1]), op.cm_k = std::atoi(argv[i + 2]), op.cm_minp = std::atof(argv[i + 3]), op.cm_semillas = std::atoi(argv[i + 4]),
                op.certificar = true, i += 4;
            else if (a == "--atribuir" && i + 1 < argc) op.atribuir = std::atoi(argv[++i]);
            else if (a == "--atribuir-total" && i + 1 < argc) {
                const std::string v = argv[++i];
                op.atribuir_total = v == "todos" ? -1 : std::atoi(v.c_str());
            } else if (a == "--gradiente") op.gradiente = true;
            else if (a == "--saltos") op.saltos = op.gradiente = true;
            else if (a == "--atribuir-desde" && i + 1 < argc) op.atribuir_desde = std::atoi(argv[++i]);
            else if (a == "--derivada" && i + 1 < argc) op.derivada = static_cast<float>(std::atof(argv[++i]));
            else if (a == "--traza-estados" && i + 1 < argc) op.traza_estados = argv[++i];
            else if (a == "--perturbar" && i + 3 < argc)
                op.pert_paso = std::atoi(argv[i + 1]), op.pert_capa = std::atoi(argv[i + 2]), op.pert_punto = std::atoi(argv[i + 3]), i += 3;
            else if (a == "--verificar" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                std::string v;
                while (std::getline(ss, v, ',')) op.verificar.push_back(std::atoi(v.c_str()));
            }
            else { std::printf("argumento desconocido: %s\n", a.c_str()); return 1; }
        }
        if (op.servidor) return velocidad(argv[2], argv[3], nullptr, 0, 1, 1, op);
        return velocidad(argv[2], argv[3], argv[4], std::strtoull(argv[5], nullptr, 10), std::atoi(argv[6]), std::atoi(argv[7]), op);
    }
    if (m == "generar" && argc > 4) return generar(argv[2], argv[3], argv[4], argc > 5 ? std::atoi(argv[5]) : 8);
    std::printf("modo desconocido\n");
    return 1;
}
