// Nex Gen (Claude) — nucleo/contenedor.hpp
// Contenedor propio con el «orden por coste» de docs/13 §2 (docs/14). Escritor y lector. Sólo Windows (lee con
// lector.hpp, sin caché del sistema).
//
// Reglas que aplica (docs/13 §2):
//   1. Registro = lo que se lee junto (firma de acceso): la parte densa de una capa con sus pasos por fila, por grupo y
//      sus atípicos; un experto; una página de filas de una tabla. Un registro se lee con UNA lectura.
//   2. Recorrido monótono: dentro de cada nivel, los registros van en el orden del cálculo (capa, orden).
//   3. Nivel por densidad de acceso: cada serie lleva sus accesos por token y por registro (p ∈ [0, 1]: la fracción de
//      sus bytes que se lee por token). Con las capacidades de RAM y de disco rápido, el reparto es el de la mochila
//      fraccionaria (por p decreciente, del nivel más rápido al más lento). Lo frío (p = 0) va al final del archivo.
//      Una clase de igual p que no cabe entera en la RAM se reparte a lo largo de la pasada (docs/20 §3.2, docs/22).
//   El archivo queda: [RAM, en orden de cálculo][disco rápido, ídem][disco lento, ídem][frío]. Con un solo disco
//   (capacidad de RAM 0) es el orden M de docs/13 §3.
//
// Disposición (little-endian, todo alineado a 4096):
//   cabecera (4096 B):
//     0 magia 'NGCT'   4 versión (1)   8 tamaño de la cabecera (4096)   12 nº de series
//     16 posición de la tabla   24 bytes de la tabla   32 posición de los CRC   40 nº de CRC   48 posición de los datos
//     56 tamaño del archivo   64 CRC32C de la tabla + los CRC   68 CRC32C de la cabecera (con este campo a 0)
//     72 alineación (4096)   76 bytes por entrada de la tabla (128)   80 capacidad de RAM   88 de disco rápido
//     96 bytes de metadatos   128… metadatos en texto «clave=valor\n» (UTF-8, ≤ 3968 B)
//   tabla: una entrada de 128 B por SERIE (n registros del mismo tamaño, seguidos, con paso fijo):
//     0 nombre[48]   48 capa (int32)   52 orden   56 tipo (u16)   58 nivel (u8)   59 banderas (bit 0: frío)
//     60 n   64 posición del registro 0   72 paso (múltiplo de 4096)   80 bytes útiles por registro   88 índice del
//     primer CRC   96 accesos por registro y token (double)   104 bytes por fila   108 filas por registro
//     112 filas en total
//   CRC: un CRC32C (uint32) por registro, sobre sus bytes útiles.
//   datos: registro i de la serie s en s.pos + i·s.paso (dirección aritmética); fila r de una serie de filas en
//     posicion(r / filas_por_registro) + (r % filas_por_registro)·bytes_por_fila.
//
// Versión 2 (docs/21–22; se leen la 1 y la 2, se escribe la 2):
//   cabecera: lo mismo y además 76 = 256 (bytes por entrada)   100 nº de archivos externos (u32)
//     104 posición de la lista de archivos (u64)   112 bytes de la lista (u64). El CRC32C del campo 64 cubre la tabla,
//     los CRC y la lista de archivos: [posición de la tabla, posición de los datos).
//   orden: cabecera | tabla | CRC | lista de archivos | datos.
//   lista de archivos: 512 B por archivo: ruta[440] (UTF-8; relativa = a la carpeta del contenedor)   440 tamaño (u64)
//     448 CRC32C de sus primeros 4096 B   452 CRC32C de sus últimos 4096 B (si mide menos, de todo). Al abrir se
//     comprueban los tres: si el archivo cambió, el contenedor no abre.
//   tabla: una entrada de 256 B por serie:
//     0 nombre[96]   96 capa (int32)   100 orden   104 tipo (u16)   106 nivel (u8)   107 banderas (bit 0 frío, bit 1
//     externa)   108 n   112 posición del registro 0   120 paso   128 bytes útiles por registro   136 índice del primer CRC
//     144 accesos (double)   152 bytes por fila   156 filas por registro   160 filas en total   168 archivo (0 = este; k =
//     el k-ésimo de la lista)   172 formato de los datos (u16)   176 dims[4] (u64)   208 semilla (u64)   216 filas en
//     RAM (u64; docs/23: una serie que no está entera en RAM puede tener en RAM sus primeras filas de dims[0]; 0 = nada;
//     los archivos v2 anteriores tienen ahí ceros)   224… ceros.
//   Serie EXTERNA: sus registros están en otro archivo (posición y paso en ese archivo, sin exigir alineación); el
//     contenedor guarda su CRC32C por registro. Sirve para indexar un modelo repartido en varios discos sin copiarlo.
//   Formato de los datos (informativo para el motor; el contenedor sólo lo usa en leer_filas_f32): crudo, bf16,
//     int8g64 (palabras de 4 B por bloque de 64 rellenas a 64 B y después los q; nxlm2.hpp), int64, q9fila, registro
//     de experto .q9 (gate_up 2I × D y down D × I por filas de q9.hpp), f32; docs/65: registro de experto .q4e, un
//     contenedor .q4c entero, una tabla de cabeza2 entera. dims = (filas, columnas, …).
//
// Tipos de registro:
//   piezas: [magia 'NGPZ', nº de piezas, bytes usados (u64)] + 64 B por pieza (nombre[24], tipo u16, banderas u16,
//           dim[4] u32, extra u32, posición u64, bytes u64) + las piezas alineadas a 64 B. Una pieza es un tensor (f32,
//           int8…) o una matriz del motor base 3 (3 / 9 / 27 niveles) con sus pasos, sus signos de Hadamard, sus pasos
//           por grupo y sus atípicos CSR, en una disposición que sale de las dimensiones (disposicion_motor).
//   filas:  páginas de filas de tamaño fijo, sin cabecera (n-gramas, embebido).
//   crudo:  bytes sin estructura.
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include "win32_posix.hpp"  // docs/116: lo de Windows que usa esto, sobre POSIX
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "base3.hpp"
#include "lector.hpp"
#include "nxlm2.hpp"  // crc32c (SSE4.2)

namespace ng::cont {

using nxlm2::crc32c;

constexpr uint32_t kMagia = 'N' | ('G' << 8) | ('C' << 16) | (static_cast<uint32_t>('T') << 24);
constexpr uint32_t kMagiaPiezas = 'N' | ('G' << 8) | ('P' << 16) | (static_cast<uint32_t>('Z') << 24);
constexpr uint32_t kVersion = 2;
constexpr uint64_t kPagina = 4096;
constexpr uint32_t kEntrada1 = 128, kEntrada = 256;  // bytes por entrada de la tabla: versión 1 y versión 2
constexpr uint32_t kArchivo = 512, kRutaMax = 439;   // lista de archivos externos (v2)
constexpr uint32_t kNombreMax = 95;                  // nombre de serie (v2; en la v1, 47)
constexpr uint32_t kMetaPos = 128, kMetaMax = 4096 - 128;

inline uint64_t redondear(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

enum class Tipo : uint16_t { piezas = 1, filas = 2, crudo = 3 };
enum class Nivel : uint8_t { ram = 0, rapido = 1, lento = 2 };
inline const char* nombre_nivel(Nivel n) { return n == Nivel::ram ? "RAM" : n == Nivel::rapido ? "disco rápido" : "disco lento"; }
inline const char* nombre_tipo(Tipo t) { return t == Tipo::piezas ? "piezas" : t == Tipo::filas ? "filas" : "crudo"; }
// formato de los datos de una serie (v2)
// docs/65: q4experto = registro de experto .q4e (4 bits por grupos de 64, nucleo/q4e.hpp; misma disposición de
// archivo que el .q9: cabecera de 4096 B y registros de paso fijo); q4c = un contenedor .q4c ENTERO (las matrices de
// la atención lineal a 4 bits, nucleo/q4.hpp; el motor lo carga en RAM); cabeza2 = una tabla de lm_head en dos etapas
// ENTERA (nucleo/cabeza2.hpp; el motor la carga en RAM). Las dos últimas son series de un registro: el archivo entero.
enum class Formato : uint16_t { crudo = 0, bf16 = 1, int8g64 = 2, int64 = 3, q9fila = 4, q9experto = 5, f32 = 6, q4experto = 7, q4c = 8, cabeza2 = 9 };
inline const char* nombre_formato(Formato f) {
    switch (f) {
        case Formato::crudo: return "crudo";
        case Formato::bf16: return "bf16";
        case Formato::int8g64: return "int8g64";
        case Formato::int64: return "int64";
        case Formato::q9fila: return "q9fila";
        case Formato::q9experto: return "experto .q9";
        case Formato::f32: return "f32";
        case Formato::q4experto: return "experto .q4e";
        case Formato::q4c: return "contenedor .q4c";
        case Formato::cabeza2: return "tabla cabeza2";
    }
    return "?";
}
// un archivo externo (v2)
struct ArchivoExterno {
    std::string ruta;  // como se guardó
    uint64_t tam = 0;
    uint32_t crc_ini = 0, crc_fin = 0;
};

struct Capacidades {
    uint64_t ram = 1ull << 30;      // docs/13 §3: lo denso a 9 niveles del Qwen4 (1,02 GB) en RAM
    uint64_t rapido = 24ull << 30;  // el NVMe interno (24,5 GB de expertos + n-gramas)
};

// Una serie: n registros del mismo tamaño máximo (los más cortos se rellenan con ceros), seguidos y con paso fijo.
struct Serie {
    std::string nombre;
    int32_t capa = 0;
    uint32_t orden = 0;        // orden del cálculo dentro de la capa
    Tipo tipo = Tipo::piezas;
    uint32_t n = 1;            // registros
    uint64_t tam = 0;          // bytes útiles por registro
    double accesos = 1.0;      // lecturas esperadas de CADA registro por token (0 = frío)
    uint32_t tam_fila = 0, filas_por_registro = 0;  // sólo en series de filas
    uint64_t filas_total = 0;
    // v2: formato de los datos, dimensiones y semilla (p. ej. la del giro de Hadamard)
    Formato formato = Formato::crudo;
    uint64_t dims[4] = {0, 0, 0, 0};
    uint64_t semilla = 0;
    // v2 (docs/23): si la serie no está entera en RAM (nivel ≠ ram), sus primeras filas_ram filas de dims[0] sí lo están
    uint64_t filas_ram = 0;
    // ¿se puede tener en RAM una parte (un prefijo de filas)? Una matriz de un registro en un formato por filas
    bool divisible() const {
        return n == 1 && tipo != Tipo::filas && dims[0] >= 2 &&
               (formato == Formato::bf16 || formato == Formato::int8g64 || formato == Formato::f32 || formato == Formato::q9fila);
    }
    // v2, serie EXTERNA: archivo = índice de Escritor::archivo_externo (1, 2…); pos y paso en ESE archivo los pone
    // quien la añade; nivel_externo = el nivel del disco donde está (si no va a RAM); crcs: los CRC32C de sus registros
    // si ya se conocen (p. ej. los de la tabla del NXLM v2); si no, el escritor los calcula leyendo el archivo.
    uint32_t archivo = 0;
    Nivel nivel_externo = Nivel::lento;
    std::vector<uint32_t> crcs;
    bool externa() const { return archivo != 0; }
    // lo pone el escritor (o se lee de la tabla)
    Nivel nivel = Nivel::lento;
    bool frio = false;
    uint64_t pos = 0, paso = 0, crc0 = 0;
    // escritor: llena los tam bytes del registro i (el búfer llega a cero)
    std::function<void(uint32_t, uint8_t*)> generar;
    // igual, pero puede fallar (p. ej. al leer la fuente de un traspilado): si devuelve false, el escritor para y falla
    std::function<bool(uint32_t, uint8_t*)> producir;

    uint64_t posicion(uint32_t i) const { return pos + static_cast<uint64_t>(i) * paso; }
    uint64_t posicion_fila(uint64_t r) const { return posicion(static_cast<uint32_t>(r / filas_por_registro)) + (r % filas_por_registro) * tam_fila; }
    uint64_t bytes_en_disco() const { return static_cast<uint64_t>(n) * paso; }
    uint64_t bytes_datos() const { return n ? static_cast<uint64_t>(n - 1) * paso + tam : 0; }  // del primer byte al último útil
};

// Una tabla de filas en páginas: cada registro es una página de ⌊4096/tam_fila⌋ filas (una fila por registro si no
// cabe). filas_por_token: filas que se leen por token en toda la tabla (embebido: 1–2; n-gramas: 16).
inline Serie serie_filas(std::string nombre, int32_t capa, uint32_t orden, uint64_t filas, uint32_t tam_fila, double filas_por_token,
                         std::function<void(uint64_t, uint8_t*)> fila) {
    Serie s;
    s.nombre = std::move(nombre), s.capa = capa, s.orden = orden, s.tipo = Tipo::filas;
    s.tam_fila = tam_fila, s.filas_total = filas;
    s.filas_por_registro = static_cast<uint32_t>(std::max<uint64_t>(1, kPagina / tam_fila));
    s.n = static_cast<uint32_t>((filas + s.filas_por_registro - 1) / s.filas_por_registro);
    s.tam = static_cast<uint64_t>(s.filas_por_registro) * tam_fila;
    s.accesos = filas ? std::min(1.0, filas_por_token * s.filas_por_registro / static_cast<double>(filas)) : 0.0;
    const uint32_t fpr = s.filas_por_registro;
    s.generar = [fila, fpr, filas, tam_fila](uint32_t i, uint8_t* d) {
        for (uint32_t k = 0; k < fpr; ++k) {
            const uint64_t r = static_cast<uint64_t>(i) * fpr + k;
            if (r < filas) fila(r, d + static_cast<uint64_t>(k) * tam_fila);
        }
    };
    return s;
}

// ----------------------------------------------------------------------------- matrices del motor base 3
// Una matriz del motor como se usa en el cálculo: niveles (3 = ternario, 9, 27), filas (salidas) × K (entradas
// rellenas a múltiplo de 160), con el paso por fila, los signos de Hadamard (si los hay), los pasos por grupo de
// 16 o 32 (si los hay) y los atípicos CSR (si los hay).
struct MatrizMotor {
    int niveles = 9, filas = 0, K = 0, entradas = 0, g = 0;
    bool hadamard = false;
    PesosB3 p3;
    PesosB9 p9;
    PesosB27 p27;
    std::vector<float> paso;      // por fila
    std::vector<int8_t> signos;   // D (±1) por entrada, si hadamard
    PasosGrupoB3 grupos;          // si g > 0
    AtipicosB3 atip;              // si natip() > 0
    int planos() const { return niveles == 3 ? 1 : niveles == 9 ? 2 : 3; }
    uint32_t natip() const { return atip.filas ? static_cast<uint32_t>(atip.col.size()) : 0u; }
    PesosB3& plano(int j) { return niveles == 3 ? p3 : niveles == 9 ? (j == 0 ? p9.p1 : p9.p2) : p27.p[j]; }
    const PesosB3& plano(int j) const { return const_cast<MatrizMotor*>(this)->plano(j); }
    std::vector<int32_t>* su() { return niveles == 9 ? &p9.su : niveles == 27 ? &p27.su : nullptr; }
};

struct DispMotor {
    uint64_t z[3] = {0, 0, 0}, sd[3] = {0, 0, 0}, su = 0, paso = 0, signos = 0, gd = 0, gesc = 0, gcorr = 0, ptr = 0, col = 0, val = 0, total = 0;
};
// Posiciones de cada campo dentro de la pieza (alineadas a 64 B): salen sólo de las dimensiones
inline DispMotor disposicion_motor(int niveles, uint64_t filas, uint64_t K, uint64_t entradas, int g, bool had, uint64_t natip) {
    DispMotor d;
    uint64_t o = 0;
    auto tomar = [&](uint64_t n) { const uint64_t r = o; o = redondear(o + n, 64); return r; };
    const int pl = niveles == 3 ? 1 : niveles == 9 ? 2 : 3;
    for (int j = 0; j < pl; ++j) d.z[j] = tomar(filas * K / 5);
    for (int j = 0; j < pl; ++j) d.sd[j] = tomar(filas * 4);
    if (pl > 1) d.su = tomar(filas * 4);
    d.paso = tomar(filas * 4);
    if (had) d.signos = tomar(entradas);
    if (g > 0) {
        const uint64_t ngr = K / g;
        d.gd = tomar(filas * ngr), d.gesc = tomar(filas * 8), d.gcorr = tomar(filas * 8);
    }
    if (natip) d.ptr = tomar((filas + 1) * 4), d.col = tomar(natip * 2), d.val = tomar(natip * 2);
    d.total = o;
    return d;
}

enum class TipoPieza : uint16_t { f32 = 1, f64 = 2, i8 = 3, u8 = 4, i16 = 5, u16 = 6, i32 = 7, u32 = 8, i64 = 9, motor3 = 20, motor9 = 21, motor27 = 22 };
inline bool es_motor(TipoPieza t) { return t == TipoPieza::motor3 || t == TipoPieza::motor9 || t == TipoPieza::motor27; }
inline const char* nombre_pieza(TipoPieza t) {
    switch (t) {
        case TipoPieza::f32: return "f32";
        case TipoPieza::f64: return "f64";
        case TipoPieza::i8: return "i8";
        case TipoPieza::u8: return "u8";
        case TipoPieza::i16: return "i16";
        case TipoPieza::u16: return "u16";
        case TipoPieza::i32: return "i32";
        case TipoPieza::u32: return "u32";
        case TipoPieza::i64: return "i64";
        case TipoPieza::motor3: return "motor ternario";
        case TipoPieza::motor9: return "motor 9 niveles";
        case TipoPieza::motor27: return "motor 27 niveles";
    }
    return "?";
}

struct Pieza {
    std::string nombre;
    TipoPieza tipo = TipoPieza::u8;
    uint16_t banderas = 0;          // motor: bit 0 = Hadamard
    uint32_t dim[4] = {0, 0, 0, 0};  // tensor: dimensiones; motor: filas, K, entradas, g
    uint32_t extra = 0;              // motor: nº de atípicos
    uint64_t off = 0, bytes = 0;     // dentro del registro
};

// Escribe la matriz en dst (disposicion_motor(...).total bytes, a cero)
inline void volcar_motor(const MatrizMotor& M, uint8_t* dst) {
    const DispMotor d = disposicion_motor(M.niveles, M.filas, M.K, M.entradas, M.g, M.hadamard, M.natip());
    for (int j = 0; j < M.planos(); ++j) {
        const PesosB3& P = M.plano(j);
        std::memcpy(dst + d.z[j], P.z.data(), P.z.size());
        std::memcpy(dst + d.sd[j], P.sd.data(), P.sd.size() * 4);
    }
    if (M.planos() > 1) {
        const std::vector<int32_t>& su = M.niveles == 9 ? M.p9.su : M.p27.su;
        std::memcpy(dst + d.su, su.data(), su.size() * 4);
    }
    std::memcpy(dst + d.paso, M.paso.data(), M.paso.size() * 4);
    if (M.hadamard) std::memcpy(dst + d.signos, M.signos.data(), M.signos.size());
    if (M.g > 0) {
        std::memcpy(dst + d.gd, M.grupos.d.data(), M.grupos.d.size());
        std::memcpy(dst + d.gesc, M.grupos.esc.data(), M.grupos.esc.size() * 8);
        std::memcpy(dst + d.gcorr, M.grupos.corr.data(), M.grupos.corr.size() * 8);
    }
    if (M.natip()) {
        std::memcpy(dst + d.ptr, M.atip.ptr.data(), M.atip.ptr.size() * 4);
        std::memcpy(dst + d.col, M.atip.col.data(), M.atip.col.size() * 2);
        std::memcpy(dst + d.val, M.atip.val.data(), M.atip.val.size() * 2);
    }
}

// Lee una pieza de tipo motor (src = inicio del registro) y comprueba su coherencia
inline bool leer_motor(const uint8_t* reg, const Pieza& p, MatrizMotor& M, std::string* error = nullptr) {
    auto mal = [&](const std::string& m) { if (error) *error = "pieza " + p.nombre + ": " + m; return false; };
    if (!es_motor(p.tipo)) return mal("no es una matriz del motor");
    M = MatrizMotor{};
    M.niveles = p.tipo == TipoPieza::motor3 ? 3 : p.tipo == TipoPieza::motor9 ? 9 : 27;
    M.filas = static_cast<int>(p.dim[0]), M.K = static_cast<int>(p.dim[1]), M.entradas = static_cast<int>(p.dim[2]), M.g = static_cast<int>(p.dim[3]);
    M.hadamard = p.banderas & 1;
    const uint32_t na = p.extra;
    if (M.filas <= 0 || M.K <= 0 || M.K % 160 || M.entradas <= 0 || M.entradas > M.K) return mal("dimensiones incoherentes");
    if (M.g != 0 && ((M.g != 16 && M.g != 32) || M.K % M.g)) return mal("grupo incoherente");
    const DispMotor d = disposicion_motor(M.niveles, M.filas, M.K, M.entradas, M.g, M.hadamard, na);
    if (d.total != p.bytes) return mal("tamaño incoherente con las dimensiones");
    const uint8_t* s = reg + p.off;
    const size_t F = static_cast<size_t>(M.filas), B = static_cast<size_t>(M.K) / 160;
    for (int j = 0; j < M.planos(); ++j) {
        PesosB3& P = M.plano(j);
        P.filas = M.filas, P.K = M.K, P.bloques = static_cast<int>(B);
        P.z.assign(reinterpret_cast<const int8_t*>(s + d.z[j]), reinterpret_cast<const int8_t*>(s + d.z[j]) + F * B * 32);
        P.sd.resize(F);
        std::memcpy(P.sd.data(), s + d.sd[j], F * 4);
    }
    if (std::vector<int32_t>* su = M.su()) {
        su->resize(F);
        std::memcpy(su->data(), s + d.su, F * 4);
    }
    M.paso.resize(F);
    std::memcpy(M.paso.data(), s + d.paso, F * 4);
    if (M.hadamard) {
        M.signos.assign(reinterpret_cast<const int8_t*>(s + d.signos), reinterpret_cast<const int8_t*>(s + d.signos) + M.entradas);
        for (int8_t x : M.signos)
            if (x != 1 && x != -1) return mal("signos de Hadamard que no son ±1");
    }
    if (M.g > 0) {
        PasosGrupoB3& G = M.grupos;
        G.filas = M.filas, G.K = M.K, G.g = M.g, G.ngr = M.K / M.g;
        G.d.assign(s + d.gd, s + d.gd + F * G.ngr);
        G.esc.resize(F), G.corr.resize(F);
        std::memcpy(G.esc.data(), s + d.gesc, F * 8), std::memcpy(G.corr.data(), s + d.gcorr, F * 8);
    }
    if (na) {
        AtipicosB3& A = M.atip;
        A.filas = M.filas;
        A.ptr.resize(F + 1), A.col.resize(na), A.val.resize(na);
        std::memcpy(A.ptr.data(), s + d.ptr, (F + 1) * 4), std::memcpy(A.col.data(), s + d.col, na * 2), std::memcpy(A.val.data(), s + d.val, na * 2);
        if (A.ptr[0] != 0 || A.ptr[F] != na) return mal("CSR de atípicos incoherente");
        for (size_t r = 0; r < F; ++r)
            if (A.ptr[r] > A.ptr[r + 1]) return mal("CSR de atípicos incoherente");
        for (uint16_t c : A.col)
            if (c >= M.entradas) return mal("columna de atípico fuera de la matriz");
    }
    return true;
}

// ----------------------------------------------------------------------------- registros de piezas
// Constructor: se añaden las piezas en el orden del cálculo; volcar() escribe el registro.
class Registro {
public:
    void tensor(const std::string& nombre, TipoPieza t, std::initializer_list<uint32_t> dims, const void* datos, uint64_t bytes) {
        Pieza p;
        p.nombre = nombre, p.tipo = t, p.bytes = bytes;
        int k = 0;
        for (uint32_t x : dims)
            if (k < 4) p.dim[k++] = x;
        const uint8_t* b = static_cast<const uint8_t*>(datos);
        piezas_.push_back({p, std::vector<uint8_t>(b, b + bytes)});
    }
    void motor(const std::string& nombre, const MatrizMotor& M) {
        Pieza p;
        p.nombre = nombre;
        p.tipo = M.niveles == 3 ? TipoPieza::motor3 : M.niveles == 9 ? TipoPieza::motor9 : TipoPieza::motor27;
        p.banderas = M.hadamard ? 1 : 0;
        p.dim[0] = static_cast<uint32_t>(M.filas), p.dim[1] = static_cast<uint32_t>(M.K), p.dim[2] = static_cast<uint32_t>(M.entradas), p.dim[3] = static_cast<uint32_t>(M.g);
        p.extra = M.natip();
        p.bytes = disposicion_motor(M.niveles, M.filas, M.K, M.entradas, M.g, M.hadamard, p.extra).total;
        std::vector<uint8_t> b(p.bytes, 0);
        volcar_motor(M, b.data());
        piezas_.push_back({p, std::move(b)});
    }
    uint64_t bytes() const {
        uint64_t o = redondear(16 + 64ull * piezas_.size(), 64);
        for (const auto& x : piezas_) o = redondear(o + x.second.size(), 64);
        return o;
    }
    void volcar(uint8_t* dst) const {  // dst: bytes() bytes a cero
        const uint32_t np = static_cast<uint32_t>(piezas_.size());
        uint64_t o = redondear(16 + 64ull * np, 64);
        const uint64_t total = bytes();
        std::memcpy(dst, &kMagiaPiezas, 4), std::memcpy(dst + 4, &np, 4), std::memcpy(dst + 8, &total, 8);
        for (uint32_t k = 0; k < np; ++k) {
            const Pieza& p = piezas_[k].first;
            uint8_t* e = dst + 16 + 64ull * k;
            std::memcpy(e, p.nombre.data(), std::min<size_t>(p.nombre.size(), 23));
            const uint16_t t = static_cast<uint16_t>(p.tipo);
            std::memcpy(e + 24, &t, 2), std::memcpy(e + 26, &p.banderas, 2), std::memcpy(e + 28, p.dim, 16), std::memcpy(e + 44, &p.extra, 4);
            std::memcpy(e + 48, &o, 8), std::memcpy(e + 56, &p.bytes, 8);
            if (!piezas_[k].second.empty()) std::memcpy(dst + o, piezas_[k].second.data(), piezas_[k].second.size());
            o = redondear(o + p.bytes, 64);
        }
    }

private:
    std::vector<std::pair<Pieza, std::vector<uint8_t>>> piezas_;
};

// Lee el índice de piezas de un registro (n = bytes del registro)
inline bool leer_piezas(const uint8_t* r, uint64_t n, std::vector<Pieza>& out, std::string* error = nullptr) {
    auto mal = [&](const std::string& m) { if (error) *error = m; return false; };
    out.clear();
    if (n < 16) return mal("registro de piezas demasiado corto");
    uint32_t mg, np;
    uint64_t usados;
    std::memcpy(&mg, r, 4), std::memcpy(&np, r + 4, 4), std::memcpy(&usados, r + 8, 8);
    if (mg != kMagiaPiezas) return mal("el registro no empieza por NGPZ");
    if (usados > n || 16 + 64ull * np > usados) return mal("índice de piezas incoherente");
    for (uint32_t k = 0; k < np; ++k) {
        const uint8_t* e = r + 16 + 64ull * k;
        Pieza p;
        p.nombre.assign(reinterpret_cast<const char*>(e), strnlen(reinterpret_cast<const char*>(e), 24));
        uint16_t t;
        std::memcpy(&t, e + 24, 2), std::memcpy(&p.banderas, e + 26, 2), std::memcpy(p.dim, e + 28, 16), std::memcpy(&p.extra, e + 44, 4);
        std::memcpy(&p.off, e + 48, 8), std::memcpy(&p.bytes, e + 56, 8);
        p.tipo = static_cast<TipoPieza>(t);
        if (p.off < 16 + 64ull * np || p.off % 64 || p.off > usados || p.bytes > usados - p.off) return mal("pieza fuera del registro: " + p.nombre);
        out.push_back(std::move(p));
    }
    return true;
}
inline const Pieza* buscar_pieza(const std::vector<Pieza>& v, const std::string& nombre) {
    for (const auto& p : v)
        if (p.nombre == nombre) return &p;
    return nullptr;
}

// ----------------------------------------------------------------------------- escritor
namespace detalle_cont {
inline bool escribir_en(HANDLE h, uint64_t pos, const void* b, uint64_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(b);
    while (n) {
        const DWORD k = static_cast<DWORD>(std::min<uint64_t>(n, 1u << 30));
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(pos), ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        DWORD hecho = 0;
        if (!WriteFile(h, p, k, &hecho, &ov) || hecho != k) return false;
        p += k, pos += k, n -= k;
    }
    return true;
}
template <class T>
inline void poner(uint8_t* b, size_t o, T v) { std::memcpy(b + o, &v, sizeof v); }
template <class T>
inline T tomar(const uint8_t* b, size_t o) { T v; std::memcpy(&v, b + o, sizeof v); return v; }
inline uint32_t crc_cabecera(const uint8_t* c) {  // sobre los 4096 B con el campo 68 a cero
    uint8_t t[4096];
    std::memcpy(t, c, 4096);
    std::memset(t + 68, 0, 4);
    return crc32c(t, 4096);
}
// la carpeta de una ruta («a\b\c.ngc» → «a\b\»; sin carpeta → «»)
inline std::string carpeta(const std::string& r) {
    const size_t p = r.find_last_of("\\/");
    return p == std::string::npos ? std::string() : r.substr(0, p + 1);
}
inline bool es_absoluta(const std::string& r) { return (r.size() > 1 && r[1] == ':') || (!r.empty() && (r[0] == '\\' || r[0] == '/')); }
// ruta de un archivo externo vista desde el contenedor
inline std::string resolver(const std::string& externo, const std::string& contenedor) {
    return es_absoluta(externo) ? externo : carpeta(contenedor) + externo;
}
// tamaño y CRC32C de los primeros y los últimos 4096 B (lectura normal, con la caché del sistema: son dos páginas)
inline bool huella_archivo(const std::string& ruta, uint64_t& tam, uint32_t& ini, uint32_t& fin) {
    HANDLE h = CreateFileA(ruta.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    LARGE_INTEGER t{};
    bool ok = GetFileSizeEx(h, &t) != 0;
    tam = static_cast<uint64_t>(t.QuadPart);
    auto crc_en = [&](uint64_t pos, uint64_t n, uint32_t& c) {
        std::vector<uint8_t> b(n);
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(pos), ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        DWORD got = 0;
        if (n && (!ReadFile(h, b.data(), static_cast<DWORD>(n), &got, &ov) || got != n)) return false;
        c = crc32c(b.data(), n);
        return true;
    };
    const uint64_t k = std::min<uint64_t>(tam, 4096);
    ok = ok && crc_en(0, k, ini) && crc_en(tam - k, k, fin);
    CloseHandle(h);
    return ok;
}
// el volumen de una ruta («C:\»), para compartir el perfil del disco entre archivos del mismo volumen
inline std::string volumen(const std::string& ruta) {
    char v[MAX_PATH];
    if (GetVolumePathNameA(ruta.c_str(), v, MAX_PATH)) return v;
    return ruta.size() > 1 && ruta[1] == ':' ? ruta.substr(0, 2) : ruta;
}
}  // namespace detalle_cont

// Reparto por niveles (mochila fraccionaria con series enteras): por accesos decrecientes, cada serie al nivel más
// rápido donde aún cabe; p = 0 → frío (disco lento, al final del archivo).
// Una CLASE (series con los mismos accesos, p. ej. todo lo denso con p = 1) que no cabe entera en la RAM que queda
// no llena la RAM con sus primeras capas: la parte que cabe se REPARTE a lo largo de la pasada (en el orden del
// cálculo, una fracción R/B de los bytes de cada tramo). Así, mientras se calcula una serie fija, el lector trae la
// siguiente que no lo está. Medido en el Qwen4 (docs/20 §3.2): repartido le gana a fijar el principio o el final.
// Las series DIVISIBLES de más de kTramoRam (lm_head, embebidos densos…) no van todo o nada: cuando les llega el
// turno toman como PREFIJO de filas lo que la cuota tiene pendiente (filas_ram), igual que el motor reparte por piezas
// (docs/23 §3: sin esto, el lm_head del Qwen4, 509 MB al final de la pasada, nunca cabía y se leía entero cada token).
constexpr uint64_t kTramoRam = 64ull << 20;
inline void asignar_niveles(std::vector<Serie>& s, const Capacidades& cap) {
    for (auto& x : s) x.filas_ram = 0;
    std::vector<size_t> idx(s.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        if (s[a].accesos != s[b].accesos) return s[a].accesos > s[b].accesos;
        return std::make_pair(s[a].capa, s[a].orden) < std::make_pair(s[b].capa, s[b].orden);
    });
    auto bytes = [&](Serie& x) {  // bytes que ocupa en RAM (externa) o en disco (interna, con su paso)
        if (x.externa()) return static_cast<uint64_t>(x.n) * x.tam;
        x.paso = redondear(std::max<uint64_t>(x.tam, 1), kPagina);
        return x.bytes_en_disco();
    };
    uint64_t ram = 0, rap = 0;
    std::vector<char> en_ram(s.size(), 0);  // 1 = entera, 2 = un prefijo de filas
    // sólo las que se leen ENTERAS en cada token (accesos ≥ 1): en una tabla de filas sueltas (embebido, n-gramas) un
    // prefijo no ahorra lecturas
    auto partible = [&](const Serie& x) { return x.divisible() && x.accesos >= 1.0 && bytes(const_cast<Serie&>(x)) > kTramoRam; };
    // bytes de las primeras r filas (por fila: los bytes de la serie entre sus filas, redondeado hacia arriba)
    auto bytes_filas = [&](Serie& x, uint64_t r) { return (bytes(x) * r + x.dims[0] - 1) / x.dims[0]; };
    for (size_t g0 = 0; g0 < idx.size();) {
        size_t g1 = g0 + 1;
        while (g1 < idx.size() && s[idx[g1]].accesos == s[idx[g0]].accesos) ++g1;
        const bool frio = !(s[idx[g0]].accesos > 0);
        // pasadas de reparto sobre las series de la clase que aún no están en RAM, hasta que no entre ninguna más: si
        // una serie grande no cabe, la RAM que sobra se reparte otra vez entre las pendientes
        for (bool avanza = !frio; avanza;) {
            const uint64_t libre = cap.ram - ram;  // las que ya no caben en lo que queda no cuentan para la fracción (salvo las partibles)
            uint64_t B = 0;
            for (size_t k = g0; k < g1; ++k)
                if (!en_ram[idx[k]] && (bytes(s[idx[k]]) <= libre || partible(s[idx[k]]))) B += bytes(s[idx[k]]);
            if (B == 0) break;
            const bool entera = B <= libre;
            const double f = entera ? 1.0 : static_cast<double>(libre) / static_cast<double>(B);
            double cuota = 0;  // bytes que le tocarían a la RAM hasta aquí (f · bytes vistos de las pendientes)
            uint64_t tomado = 0;
            avanza = false;
            for (size_t k = g0; k < g1; ++k) {
                Serie& x = s[idx[k]];
                if (en_ram[idx[k]] || (bytes(x) > libre && !partible(x))) continue;
                const uint64_t b = bytes(x);
                cuota += f * static_cast<double>(b);
                // regla del motor (docs/20 §3.2, qwen4.hpp «repartido»): entra si CABE ENTERA en la cuota. Favorece las
                // series pequeñas: cada una que no se fija es una lectura más por token compitiendo en el disco con los
                // expertos (con «media serie» el índice del Qwen4 dejaba 356 lecturas densas por token frente a 70, docs/23 §3)
                if (ram + b <= cap.ram && (entera || static_cast<double>(tomado + b) <= cuota)) {
                    en_ram[idx[k]] = 1, ram += b, tomado += b, avanza = true;
                } else if (partible(x)) {  // un prefijo: lo pendiente de la cuota, en filas enteras
                    const double pend = std::min(cuota - static_cast<double>(tomado), static_cast<double>(cap.ram - ram));
                    uint64_t r = pend > 0 ? static_cast<uint64_t>(pend / (static_cast<double>(b) / static_cast<double>(x.dims[0]))) : 0;
                    r = std::min<uint64_t>(r, x.dims[0] - 1);
                    while (r && ram + bytes_filas(x, r) > cap.ram) --r;
                    if (r && bytes_filas(x, r) >= (1u << 20)) {  // menos de 1 MB no compensa
                        const uint64_t pb = bytes_filas(x, r);
                        x.filas_ram = r, en_ram[idx[k]] = 2, ram += pb, tomado += pb, avanza = true;
                    }
                }
            }
            if (entera) break;
        }
        for (size_t k = g0; k < g1 && !frio; ++k)  // lo que aún quepa (la cuota de las pequeñas no llega a media serie)
            if (!en_ram[idx[k]] && ram + bytes(s[idx[k]]) <= cap.ram) en_ram[idx[k]] = 1, ram += bytes(s[idx[k]]);
        for (size_t k = g0; k < g1; ++k) {
            Serie& x = s[idx[k]];
            x.frio = frio;
            const uint64_t b = bytes(x);
            // un prefijo en RAM (en_ram 2): el resto sigue en su disco, y filas_ram dice cuántas filas
            if (en_ram[idx[k]] == 1) x.nivel = Nivel::ram;
            else if (x.externa()) x.nivel = frio ? Nivel::lento : x.nivel_externo;  // ya está en su disco: se queda en ese nivel
            else if (frio) x.nivel = Nivel::lento;
            else if (rap + b <= cap.rapido) x.nivel = Nivel::rapido, rap += b;
            else x.nivel = Nivel::lento;
        }
        g0 = g1;
    }
}
// Orden del archivo: (frío, nivel, capa, orden); a igualdad, el orden en que se añadieron
inline bool antes(const Serie& a, const Serie& b) {
    return std::make_tuple(a.frio, static_cast<int>(a.nivel), a.capa, a.orden) < std::make_tuple(b.frio, static_cast<int>(b.nivel), b.capa, b.orden);
}

class Escritor {
public:
    void metadato(const std::string& clave, const std::string& valor) { meta_ += clave + "=" + valor + "\n"; }
    void agregar(Serie s) { series_.push_back(std::move(s)); }
    const std::vector<Serie>& series() const { return series_; }  // tras escribir: con nivel y posición
    // v2: registra un archivo externo (sólo se LEE) y devuelve su índice para Serie::archivo (1, 2…); 0 si no se puede
    // leer. ruta: como se guardará (absoluta, o relativa a la carpeta del contenedor; aquí se resuelve con base).
    uint32_t archivo_externo(const std::string& ruta, const std::string& base = "") {
        ArchivoExterno a;
        a.ruta = ruta;
        const std::string r = detalle_cont::es_absoluta(ruta) || base.empty() ? ruta : detalle_cont::carpeta(base) + ruta;
        if (ruta.empty() || ruta.size() > kRutaMax || !detalle_cont::huella_archivo(r, a.tam, a.crc_ini, a.crc_fin)) return 0;
        for (size_t k = 0; k < archivos_.size(); ++k)
            if (archivos_[k].ruta == ruta) return static_cast<uint32_t>(k + 1);
        archivos_.push_back(a), rutas_abs_.push_back(r);
        return static_cast<uint32_t>(archivos_.size());
    }
    const std::vector<ArchivoExterno>& archivos() const { return archivos_; }
    // perfil de disco para leer los externos al calcular sus CRC (si no se da, se calibra cada volumen una vez)
    void perfil_externo(const std::string& vol, const PerfilDisco& p) { perfiles_[vol] = p; }

    // Asigna niveles, ordena, escribe. Nunca sobrescribe: si el archivo ya existe, falla (CREATE_NEW).
    bool escribir(const std::string& ruta, const Capacidades& cap = {}, std::string* error = nullptr) {
        using namespace detalle_cont;
        auto mal = [&](const std::string& m) { if (error) *error = m; return false; };
        if (meta_.size() > kMetaMax) return mal("metadatos demasiado largos");
        for (const auto& s : series_) {
            if (s.nombre.empty() || s.nombre.size() > kNombreMax) return mal("nombre de serie vacío o de más de 95 bytes: " + s.nombre);
            if (s.n == 0 || s.tam == 0 || (!s.externa() && !s.generar && !s.producir)) return mal("serie vacía o sin datos: " + s.nombre);
            if (s.tipo == Tipo::filas && (s.tam_fila == 0 || s.filas_por_registro == 0)) return mal("serie de filas sin tamaño de fila: " + s.nombre);
            if (s.externa()) {
                if (s.archivo > archivos_.size()) return mal("serie externa con un archivo que no está en la lista: " + s.nombre);
                const uint64_t T = archivos_[s.archivo - 1].tam;
                if (s.paso < s.tam || s.pos > T || s.tam > T - s.pos || static_cast<uint64_t>(s.n - 1) > (T - s.pos - s.tam) / s.paso)
                    return mal("serie externa fuera de su archivo: " + s.nombre);
                if (!s.crcs.empty() && s.crcs.size() != s.n) return mal("serie externa con un nº de CRC distinto de sus registros: " + s.nombre);
            }
        }
        for (size_t a = 0; a < series_.size(); ++a)
            for (size_t b = a + 1; b < series_.size(); ++b)
                if (series_[a].capa == series_[b].capa && series_[a].nombre == series_[b].nombre) return mal("serie repetida: " + series_[a].nombre);
        asignar_niveles(series_, cap);
        std::stable_sort(series_.begin(), series_.end(), antes);
        const uint32_t ns = static_cast<uint32_t>(series_.size());
        uint64_t ncrc = 0;
        for (auto& s : series_) s.crc0 = ncrc, ncrc += s.n;
        const uint64_t pos_tabla = kPagina, bytes_tabla = redondear(std::max<uint64_t>(1, ns) * kEntrada, kPagina);
        const uint64_t pos_crc = pos_tabla + bytes_tabla, bytes_crc = redondear(std::max<uint64_t>(1, ncrc) * 4, kPagina);
        const uint32_t narch = static_cast<uint32_t>(archivos_.size());
        const uint64_t pos_arch = pos_crc + bytes_crc, bytes_arch = redondear(static_cast<uint64_t>(narch) * kArchivo, kPagina);
        const uint64_t pos_datos = pos_arch + bytes_arch;
        uint64_t o = pos_datos;
        for (auto& s : series_)
            if (!s.externa()) s.pos = o, o += s.bytes_en_disco();
        const uint64_t tam_archivo = o;

        // CRC de las series externas: los dados, o leyendo su archivo (antes de crear el contenedor: si falla, nada)
        std::vector<uint32_t> crcs(ncrc, 0);
        for (const auto& s : series_)
            if (s.externa()) {
                if (!s.crcs.empty()) std::copy(s.crcs.begin(), s.crcs.end(), crcs.begin() + static_cast<std::ptrdiff_t>(s.crc0));
                else if (!crc_externa(s, &crcs[s.crc0])) return mal("no se puede leer el archivo externo de la serie " + s.nombre);
            }

        HANDLE h = CreateFileA(ruta.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE)
            return mal(GetLastError() == ERROR_FILE_EXISTS ? "ya existe " + ruta + " (no se sobrescribe)" : "no se puede crear " + ruta);
        bool ok = true;
        std::string fallo;
        std::vector<uint8_t> buf;
        for (const auto& s : series_) {
            if (s.externa() || !ok) continue;
            buf.resize(s.paso);
            for (uint32_t i = 0; i < s.n && ok; ++i) {
                std::fill(buf.begin(), buf.end(), 0);
                if (s.producir) {
                    if (!s.producir(i, buf.data())) { ok = false, fallo = "no se pudo producir el registro " + std::to_string(i) + " de " + s.nombre; break; }
                } else s.generar(i, buf.data());
                crcs[s.crc0 + i] = crc32c(buf.data(), s.tam);
                ok = escribir_en(h, s.posicion(i), buf.data(), s.paso);
            }
        }
        if (!ok) {  // a medias: se cierra y se deja como está (no se borra nada); la cabecera queda a cero → no abre
            CloseHandle(h);
            return mal(fallo.empty() ? "error al escribir " + ruta : fallo + " (" + ruta + " quedó a medias y no abre)");
        }
        // tabla + CRC + lista de archivos (v2)
        std::vector<uint8_t> t(bytes_tabla + bytes_crc + bytes_arch, 0);
        for (uint32_t k = 0; k < ns; ++k) {
            const Serie& s = series_[k];
            uint8_t* e = &t[static_cast<size_t>(k) * kEntrada];
            std::memcpy(e, s.nombre.data(), s.nombre.size());
            poner<int32_t>(e, 96, s.capa), poner<uint32_t>(e, 100, s.orden), poner<uint16_t>(e, 104, static_cast<uint16_t>(s.tipo));
            poner<uint8_t>(e, 106, static_cast<uint8_t>(s.nivel)), poner<uint8_t>(e, 107, static_cast<uint8_t>((s.frio ? 1 : 0) | (s.externa() ? 2 : 0)));
            poner<uint32_t>(e, 108, s.n), poner<uint64_t>(e, 112, s.pos), poner<uint64_t>(e, 120, s.paso), poner<uint64_t>(e, 128, s.tam);
            poner<uint64_t>(e, 136, s.crc0), poner<double>(e, 144, s.accesos), poner<uint32_t>(e, 152, s.tam_fila), poner<uint32_t>(e, 156, s.filas_por_registro);
            poner<uint64_t>(e, 160, s.filas_total), poner<uint32_t>(e, 168, s.archivo), poner<uint16_t>(e, 172, static_cast<uint16_t>(s.formato));
            for (int d = 0; d < 4; ++d) poner<uint64_t>(e, 176 + 8 * d, s.dims[d]);
            poner<uint64_t>(e, 208, s.semilla), poner<uint64_t>(e, 216, s.filas_ram);
        }
        if (ncrc) std::memcpy(&t[bytes_tabla], crcs.data(), ncrc * 4);
        for (uint32_t k = 0; k < narch; ++k) {
            uint8_t* e = &t[bytes_tabla + bytes_crc + static_cast<size_t>(k) * kArchivo];
            std::memcpy(e, archivos_[k].ruta.data(), archivos_[k].ruta.size());
            poner<uint64_t>(e, 440, archivos_[k].tam), poner<uint32_t>(e, 448, archivos_[k].crc_ini), poner<uint32_t>(e, 452, archivos_[k].crc_fin);
        }
        const uint32_t crc_tabla = crc32c(t.data(), t.size());
        ok = ok && escribir_en(h, pos_tabla, t.data(), t.size());
        // barrera (docs/24 §4, el guardado atómico de AetherSymplecta hecho sin copia temporal): datos y tabla en el
        // disco ANTES de la cabecera. Sin ella el sistema puede grabar la cabecera primero y un corte deja un archivo que
        // abre con una tabla que no es la suya
        ok = ok && FlushFileBuffers(h);
        // cabecera
        std::vector<uint8_t> c(4096, 0);
        poner<uint32_t>(c.data(), 0, kMagia), poner<uint32_t>(c.data(), 4, kVersion), poner<uint32_t>(c.data(), 8, 4096), poner<uint32_t>(c.data(), 12, ns);
        poner<uint64_t>(c.data(), 16, pos_tabla), poner<uint64_t>(c.data(), 24, bytes_tabla), poner<uint64_t>(c.data(), 32, pos_crc), poner<uint64_t>(c.data(), 40, ncrc);
        poner<uint64_t>(c.data(), 48, pos_datos), poner<uint64_t>(c.data(), 56, tam_archivo), poner<uint32_t>(c.data(), 64, crc_tabla);
        poner<uint32_t>(c.data(), 72, static_cast<uint32_t>(kPagina)), poner<uint32_t>(c.data(), 76, kEntrada);
        poner<uint64_t>(c.data(), 80, cap.ram), poner<uint64_t>(c.data(), 88, cap.rapido), poner<uint32_t>(c.data(), 96, static_cast<uint32_t>(meta_.size()));
        poner<uint32_t>(c.data(), 100, narch), poner<uint64_t>(c.data(), 104, pos_arch), poner<uint64_t>(c.data(), 112, bytes_arch);
        std::memcpy(&c[kMetaPos], meta_.data(), meta_.size());
        poner<uint32_t>(c.data(), 68, crc_cabecera(c.data()));
        ok = ok && escribir_en(h, 0, c.data(), c.size());
        ok = ok && FlushFileBuffers(h);
        CloseHandle(h);
        if (!ok) return mal("error al escribir " + ruta);
        return true;
    }

private:
    // CRC32C de cada registro de una serie externa, leyendo su archivo sin caché del sistema (tandas de ≤ 64 MB; un
    // registro mayor se encadena por trozos)
    bool crc_externa(const Serie& s, uint32_t* out) {
        const std::string& r = rutas_abs_[s.archivo - 1];
        const std::string vol = detalle_cont::volumen(r);
        if (!perfiles_.count(vol)) perfiles_[vol] = perfilar_disco(r);
        LectorPesos L(r, perfiles_[vol]);
        const uint64_t tanda = 64ull << 20;
        std::vector<uint8_t> b;
        auto leer = [&](uint64_t pos, uint64_t n) {
            b.resize(n);
            std::vector<LectorPesos::Pedido> ped;
            for (uint64_t o = 0; o < n; o += 8ull << 20) ped.push_back({pos + o, static_cast<uint32_t>(std::min<uint64_t>(8ull << 20, n - o)), b.data() + o});
            return L.leer(ped);
        };
        if (s.tam > tanda) {
            for (uint32_t i = 0; i < s.n; ++i) {
                uint32_t c = 0;
                for (uint64_t o = 0; o < s.tam; o += tanda) {
                    const uint64_t n = std::min(tanda, s.tam - o);
                    if (!leer(s.posicion(i) + o, n)) return false;
                    c = crc32c(b.data(), n, c);
                }
                out[i] = c;
            }
            return true;
        }
        const uint32_t por = static_cast<uint32_t>(std::max<uint64_t>(1, tanda / s.paso));
        for (uint32_t i0 = 0; i0 < s.n; i0 += por) {
            const uint32_t m = std::min(por, s.n - i0);
            if (!leer(s.posicion(i0), static_cast<uint64_t>(m - 1) * s.paso + s.tam)) return false;
            for (uint32_t j = 0; j < m; ++j) out[i0 + j] = crc32c(&b[static_cast<size_t>(j) * s.paso], s.tam);
        }
        return true;
    }
    std::string meta_;
    std::vector<Serie> series_;
    std::vector<ArchivoExterno> archivos_;
    std::vector<std::string> rutas_abs_;
    std::map<std::string, PerfilDisco> perfiles_;
};

// ----------------------------------------------------------------------------- lector
class Contenedor {
public:
    struct Cargado {
        const Serie* s = nullptr;
        uint32_t i = 0;
        std::vector<uint8_t> datos;  // s->tam bytes
    };

    // Abre, comprueba magia, versión, CRC de la cabecera y de la tabla, y la coherencia de la tabla. Lee la cabecera,
    // la tabla y los CRC con una lectura si caben en 16 KB. perfil: el de lector.hpp (si no se da, se calibra el disco).
    bool abrir(const std::string& ruta, std::string* error = nullptr, const PerfilDisco* perfil = nullptr) {
        using namespace detalle_cont;
        auto mal = [&](const std::string& m) { if (error) *error = m; return false; };
        ruta_ = ruta, series_.clear(), crcs_.clear(), indice_.clear(), meta_.clear(), archivos_.clear(), externos_.clear();
        HANDLE h = CreateFileA(ruta.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) return mal("no se puede abrir " + ruta);
        LARGE_INTEGER tam{};
        GetFileSizeEx(h, &tam);
        CloseHandle(h);
        tam_ = static_cast<uint64_t>(tam.QuadPart);
        if (tam_ < 4096 || tam_ % kPagina) return mal("tamaño de archivo que no es múltiplo de 4096");
        perfil_ = perfil ? *perfil : perfilar_disco(ruta);
        lector_ = std::make_unique<LectorPesos>(ruta, perfil_);
        const uint64_t primero = std::min<uint64_t>(tam_, 16384);
        std::vector<uint8_t> b(primero);
        if (!leer_tramo(0, primero, b.data())) return mal("no se puede leer la cabecera");
        const uint8_t* c = b.data();
        if (tomar<uint32_t>(c, 0) != kMagia) return mal("no es un contenedor NGCT (magia distinta)");
        version_ = tomar<uint32_t>(c, 4);
        if (version_ != 1 && version_ != 2) return mal("versión " + std::to_string(version_) + ", se esperaba 1 o 2");
        if (tomar<uint32_t>(c, 68) != crc_cabecera(c)) return mal("cabecera dañada (CRC32C)");
        const uint32_t ns = tomar<uint32_t>(c, 12);
        const uint64_t pos_tabla = tomar<uint64_t>(c, 16), bytes_tabla = tomar<uint64_t>(c, 24), pos_crc = tomar<uint64_t>(c, 32), ncrc = tomar<uint64_t>(c, 40);
        pos_datos_ = tomar<uint64_t>(c, 48);
        const uint64_t tam_dicho = tomar<uint64_t>(c, 56);
        cap_.ram = tomar<uint64_t>(c, 80), cap_.rapido = tomar<uint64_t>(c, 88);
        const uint32_t bm = tomar<uint32_t>(c, 96);
        const uint32_t ent = version_ == 1 ? kEntrada1 : kEntrada;
        const uint32_t narch = version_ == 1 ? 0 : tomar<uint32_t>(c, 100);
        const uint64_t pos_arch = version_ == 1 ? 0 : tomar<uint64_t>(c, 104), bytes_arch = version_ == 1 ? 0 : tomar<uint64_t>(c, 112);
        if (tomar<uint32_t>(c, 8) != 4096 || tomar<uint32_t>(c, 72) != kPagina || tomar<uint32_t>(c, 76) != ent) return mal("cabecera con tamaños inesperados");
        if (tam_dicho != tam_) return mal("el archivo no mide lo que dice la cabecera (cortado o con cola)");
        const uint64_t fin_crc = pos_crc + redondear(std::max<uint64_t>(1, ncrc) * 4, kPagina);
        const bool arch_ok = version_ == 1 ? pos_datos_ == fin_crc
                                           : pos_arch == fin_crc && bytes_arch == redondear(static_cast<uint64_t>(narch) * kArchivo, kPagina) && pos_datos_ == pos_arch + bytes_arch;
        if (pos_tabla != kPagina || bytes_tabla % kPagina || bytes_tabla < static_cast<uint64_t>(ns) * ent || pos_crc != pos_tabla + bytes_tabla || !arch_ok ||
            pos_datos_ > tam_ || bm > kMetaMax)
            return mal("cabecera incoherente");
        meta_.assign(reinterpret_cast<const char*>(c + kMetaPos), bm);
        // tabla + CRC: [pos_tabla, pos_datos)
        std::vector<uint8_t> t(pos_datos_ - pos_tabla);
        if (pos_datos_ <= primero) std::memcpy(t.data(), &b[pos_tabla], t.size());
        else if (!leer_tramo(pos_tabla, t.size(), t.data())) return mal("no se puede leer la tabla");
        if (crc32c(t.data(), t.size()) != tomar<uint32_t>(c, 64)) return mal("tabla dañada (CRC32C)");
        crcs_.resize(ncrc);
        if (ncrc) std::memcpy(crcs_.data(), &t[bytes_tabla], ncrc * 4);
        // archivos externos (v2): ruta, tamaño y huella; si alguno cambió, no se abre
        for (uint32_t k = 0; k < narch; ++k) {
            const uint8_t* e = &t[(pos_arch - pos_tabla) + static_cast<size_t>(k) * kArchivo];
            ArchivoExterno a;
            a.ruta.assign(reinterpret_cast<const char*>(e), strnlen(reinterpret_cast<const char*>(e), kRutaMax + 1));
            a.tam = tomar<uint64_t>(e, 440), a.crc_ini = tomar<uint32_t>(e, 448), a.crc_fin = tomar<uint32_t>(e, 452);
            const std::string r = resolver(a.ruta, ruta);
            uint64_t tam_real = 0;
            uint32_t ini = 0, fin = 0;
            if (!huella_archivo(r, tam_real, ini, fin)) return mal("no se puede abrir el archivo externo " + r);
            if (tam_real != a.tam || ini != a.crc_ini || fin != a.crc_fin) return mal("el archivo externo cambió (tamaño o huella): " + r);
            archivos_.push_back(std::move(a));
            externos_.push_back({r, nullptr});
        }
        for (uint32_t k = 0; k < ns; ++k) {
            const uint8_t* e = &t[static_cast<size_t>(k) * ent];
            Serie s;
            if (version_ == 1) {
                s.nombre.assign(reinterpret_cast<const char*>(e), strnlen(reinterpret_cast<const char*>(e), 48));
                s.capa = tomar<int32_t>(e, 48), s.orden = tomar<uint32_t>(e, 52), s.tipo = static_cast<Tipo>(tomar<uint16_t>(e, 56));
                s.nivel = static_cast<Nivel>(tomar<uint8_t>(e, 58)), s.frio = tomar<uint8_t>(e, 59) & 1, s.n = tomar<uint32_t>(e, 60);
                s.pos = tomar<uint64_t>(e, 64), s.paso = tomar<uint64_t>(e, 72), s.tam = tomar<uint64_t>(e, 80), s.crc0 = tomar<uint64_t>(e, 88);
                s.accesos = tomar<double>(e, 96), s.tam_fila = tomar<uint32_t>(e, 104), s.filas_por_registro = tomar<uint32_t>(e, 108), s.filas_total = tomar<uint64_t>(e, 112);
            } else {
                s.nombre.assign(reinterpret_cast<const char*>(e), strnlen(reinterpret_cast<const char*>(e), kNombreMax + 1));
                s.capa = tomar<int32_t>(e, 96), s.orden = tomar<uint32_t>(e, 100), s.tipo = static_cast<Tipo>(tomar<uint16_t>(e, 104));
                s.nivel = static_cast<Nivel>(tomar<uint8_t>(e, 106));
                const uint8_t b = tomar<uint8_t>(e, 107);
                s.frio = b & 1, s.n = tomar<uint32_t>(e, 108);
                s.pos = tomar<uint64_t>(e, 112), s.paso = tomar<uint64_t>(e, 120), s.tam = tomar<uint64_t>(e, 128), s.crc0 = tomar<uint64_t>(e, 136);
                s.accesos = tomar<double>(e, 144), s.tam_fila = tomar<uint32_t>(e, 152), s.filas_por_registro = tomar<uint32_t>(e, 156), s.filas_total = tomar<uint64_t>(e, 160);
                s.archivo = tomar<uint32_t>(e, 168), s.formato = static_cast<Formato>(tomar<uint16_t>(e, 172));
                for (int d = 0; d < 4; ++d) s.dims[d] = tomar<uint64_t>(e, 176 + 8 * d);
                s.semilla = tomar<uint64_t>(e, 208), s.filas_ram = tomar<uint64_t>(e, 216);
                if (s.filas_ram && (s.nivel == Nivel::ram || s.filas_ram >= s.dims[0])) return mal("filas en RAM incoherentes en la serie " + s.nombre);
                if (((b & 2) != 0) != (s.archivo != 0) || s.archivo > narch) return mal("archivo externo incoherente en la serie " + s.nombre);
                if (static_cast<uint16_t>(s.formato) > static_cast<uint16_t>(Formato::cabeza2)) return mal("formato desconocido en la serie " + s.nombre);
                if (s.externa()) s.nivel_externo = s.nivel;
            }
            const auto tp = static_cast<uint16_t>(s.tipo);
            if (tp < 1 || tp > 3 || static_cast<int>(s.nivel) > 2) return mal("tipo o nivel desconocido en la serie " + s.nombre);
            if (s.crc0 > ncrc || s.n > ncrc - s.crc0) return mal("serie fuera de sitio: " + s.nombre);
            if (s.externa()) {
                const uint64_t T = archivos_[s.archivo - 1].tam;
                if (s.n == 0 || s.tam == 0 || s.paso < s.tam || s.pos > T || s.tam > T - s.pos || static_cast<uint64_t>(s.n - 1) > (T - s.pos - s.tam) / s.paso)
                    return mal("serie externa fuera de su archivo: " + s.nombre);
            } else if (s.n == 0 || s.tam == 0 || s.paso % kPagina || s.pos % kPagina || s.tam > s.paso || s.pos < pos_datos_ || s.paso > tam_ ||
                       static_cast<uint64_t>(s.n) > (tam_ - s.pos) / s.paso)
                return mal("serie fuera de sitio: " + s.nombre);
            if (s.tipo == Tipo::filas && (s.tam_fila == 0 || s.filas_por_registro == 0 || static_cast<uint64_t>(s.filas_por_registro) * s.tam_fila > s.tam ||
                                          s.filas_total > static_cast<uint64_t>(s.n) * s.filas_por_registro))
                return mal("serie de filas incoherente: " + s.nombre);
            series_.push_back(std::move(s));
        }
        {  // las internas: en orden y sin solaparse
            const Serie* ant = nullptr;
            for (const auto& s : series_) {
                if (s.externa()) continue;
                if (ant && s.pos < ant->pos + ant->bytes_en_disco()) return mal("series solapadas o desordenadas en el archivo");
                ant = &s;
            }
        }
        for (size_t k = 0; k < series_.size(); ++k) {
            const auto clave = std::make_pair(series_[k].capa, series_[k].nombre);
            if (indice_.count(clave)) return mal("serie repetida: " + series_[k].nombre);
            indice_[clave] = k;
        }
        return true;
    }

    const std::vector<Serie>& series() const { return series_; }
    const std::string& meta_texto() const { return meta_; }
    std::string meta(const std::string& clave) const {
        size_t p = 0;
        while (p < meta_.size()) {
            const size_t f = meta_.find('\n', p), fin = f == std::string::npos ? meta_.size() : f;
            const size_t ig = meta_.find('=', p);
            if (ig != std::string::npos && ig < fin && meta_.compare(p, ig - p, clave) == 0 && ig - p == clave.size()) return meta_.substr(ig + 1, fin - ig - 1);
            p = fin + 1;
        }
        return "";
    }
    const Capacidades& capacidades() const { return cap_; }
    const PerfilDisco& perfil() const { return perfil_; }
    uint64_t tam_archivo() const { return tam_; }
    uint64_t pos_datos() const { return pos_datos_; }
    uint64_t lecturas_hechas() const { return lector_ ? lector_->lecturas_hechas() : 0; }
    uint32_t crc(const Serie& s, uint32_t i) const { return crcs_[s.crc0 + i]; }
    // (capa, nombre) → serie: búsqueda en el índice; dentro de la serie la dirección es aritmética (posicion(i))
    const Serie* buscar(int32_t capa, const std::string& nombre) const {
        const auto it = indice_.find(std::make_pair(capa, nombre));
        return it == indice_.end() ? nullptr : &series_[it->second];
    }

    uint32_t version() const { return version_; }
    const std::vector<ArchivoExterno>& archivos() const { return archivos_; }
    // la ruta (resuelta) del archivo donde están los registros de s
    std::string ruta_de(const Serie& s) const { return s.externa() ? externos_[s.archivo - 1].ruta : ruta_; }

    // Un registro (tam bytes); con verificar, comprueba su CRC32C
    bool leer(const Serie& s, uint32_t i, std::vector<uint8_t>& out, bool verificar = false, std::string* error = nullptr) {
        if (i >= s.n) { if (error) *error = "registro fuera de la serie " + s.nombre; return false; }
        out.resize(s.tam);
        if (!leer_tramo(s, s.posicion(i), s.tam, out.data())) { if (error) *error = "no se puede leer " + s.nombre; return false; }
        if (verificar && crc32c(out.data(), out.size()) != crc(s, i)) {
            if (error) *error = "registro dañado (CRC32C): " + s.nombre + " #" + std::to_string(i);
            return false;
        }
        return true;
    }
    // n bytes de la serie s a partir de `off` (contado desde el primer byte del registro 0), sin CRC: un trozo de un
    // registro grande o las palabras de una fila de un tensor int8g64
    bool leer_en_serie(const Serie& s, uint64_t off, uint64_t n, void* destino) {
        if (off > s.bytes_datos() || n > s.bytes_datos() - off) return false;
        return n == 0 || leer_tramo(s, s.pos + off, n, destino);
    }
    // CRC32C de un registro a demanda (por trozos de ≤ 64 MB: sirve para registros de GB)
    bool verificar(const Serie& s, uint32_t i, uint32_t* calculado = nullptr) {
        uint32_t c = 0;
        if (!crc_registro(s, i, c)) return false;
        if (calculado) *calculado = c;
        return c == crc(s, i);
    }
    // Filas sueltas en float de una serie de UN registro con formato bf16 o int8g64 y dims = (filas, columnas) —
    // un tensor del NXLM v2 tal cual (las tablas de n-gramas, el embebido): destino = idx.size() × columnas. La
    // conversión es la de nxlm2.hpp (bf16 → float; int8g64: q · (máx en bf16)/127), así que da los mismos bits.
    bool leer_filas_f32(const Serie& s, const std::vector<uint64_t>& idx, float* salida) {
        const uint64_t F = s.dims[0], C = s.dims[1];
        if (s.n != 1 || C == 0 || F == 0) return false;
        std::vector<LectorPesos::Pedido> ped;
        if (s.formato == Formato::bf16) {
            if (s.tam != F * C * 2) return false;
            std::vector<uint16_t> b(idx.size() * C);
            for (size_t k = 0; k < idx.size(); ++k) {
                if (idx[k] >= F) return false;
                ped.push_back({s.pos + idx[k] * C * 2, static_cast<uint32_t>(C * 2), &b[k * C]});
            }
            if (!lector_de(s).leer(ped)) return false;
            for (size_t i = 0; i < b.size(); ++i) salida[i] = nxlm2::bf16_a_float(b[i]);
            return true;
        }
        if (s.formato == Formato::int8g64) {
            const uint64_t bpf = C / 64, e = F * C;
            if (C % 64 || s.tam < e + 4 * (e / 64) || s.tam >= e + 4 * (e / 64) + 64) return false;
            const uint64_t pos_q = s.pos + s.tam - e;  // los q van al final del tensor (nxlm2.hpp)
            std::vector<uint32_t> m(idx.size() * bpf);
            std::vector<int8_t> q(idx.size() * C);
            for (size_t k = 0; k < idx.size(); ++k) {
                if (idx[k] >= F) return false;
                ped.push_back({s.pos + idx[k] * bpf * 4, static_cast<uint32_t>(bpf * 4), &m[k * bpf]});
                ped.push_back({pos_q + idx[k] * C, static_cast<uint32_t>(C), &q[k * C]});
            }
            if (!lector_de(s).leer(ped)) return false;
            for (size_t b = 0; b < m.size(); ++b) {
                const float esc = nxlm2::bf16_a_float(static_cast<uint16_t>(m[b])) / 127.f;
                for (int i = 0; i < 64; ++i) salida[64 * b + i] = esc * q[64 * b + i];
            }
            return true;
        }
        return false;
    }
    // Filas sueltas de una serie de filas (desordenadas, repetidas…): destino[k] = fila idx[k]. El lector las ordena y
    // fusiona según el disco. Sin CRC (para eso, leer la página entera con leer(…, true)).
    bool leer_filas(const Serie& s, const std::vector<uint64_t>& idx, void* destino) {
        if (s.tipo != Tipo::filas) return false;
        std::vector<LectorPesos::Pedido> ped;
        uint8_t* d = static_cast<uint8_t*>(destino);
        for (size_t k = 0; k < idx.size(); ++k) {
            if (idx[k] >= s.filas_total) return false;
            ped.push_back({s.posicion_fila(idx[k]), s.tam_fila, d + k * s.tam_fila});
        }
        return lector_de(s).leer(ped);
    }
    // Carga en bloque, en el orden del archivo (= orden del cálculo dentro de cada nivel), todos los registros de las
    // series elegidas: UNA llamada al lector, que fusiona lo contiguo. Con verificar, comprueba cada CRC.
    bool cargar(const std::function<bool(const Serie&)>& elegir, std::vector<Cargado>& out, bool verificar = false, std::string* error = nullptr) {
        out.clear();
        size_t total = 0;
        for (const auto& s : series_)
            if (elegir(s)) total += s.n;
        out.resize(total);
        std::map<uint32_t, std::vector<LectorPesos::Pedido>> ped;  // por archivo: una llamada al lector de cada uno
        size_t k = 0;
        for (const auto& s : series_) {
            if (!elegir(s)) continue;
            for (uint32_t i = 0; i < s.n; ++i, ++k) {
                out[k].s = &s, out[k].i = i, out[k].datos.resize(s.tam);
                trocear(ped[s.archivo], s.posicion(i), s.tam, out[k].datos.data());
            }
        }
        for (auto& [a, p] : ped)
            if (!lector_archivo(a).leer(p)) { if (error) *error = "error de lectura"; return false; }
        if (verificar)
            for (const auto& c : out)
                if (crc32c(c.datos.data(), c.datos.size()) != crc(*c.s, c.i)) {
                    if (error) *error = "registro dañado (CRC32C): " + c.s->nombre + " #" + std::to_string(c.i);
                    return false;
                }
        return true;
    }
    bool cargar_nivel(Nivel n, std::vector<Cargado>& out, bool verificar = false, std::string* error = nullptr) {
        return cargar([n](const Serie& s) { return !s.frio && s.nivel == n; }, out, verificar, error);
    }
    // Todos los registros, por tandas de ≤ 64 MB en el orden del archivo; malos: los que no coinciden
    bool verificar_todo(std::vector<std::string>* malos = nullptr, uint64_t* comprobados = nullptr,
                        const std::function<bool(const Serie&)>& elegir = nullptr) {
        uint64_t nmal = 0, ncomp = 0;
        std::vector<uint8_t> b;
        for (const auto& s : series_) {
            if (elegir && !elegir(s)) continue;
            if (s.tam > (64ull << 20)) {  // registros grandes: CRC por trozos
                for (uint32_t i = 0; i < s.n; ++i, ++ncomp) {
                    uint32_t c = 0;
                    if (!crc_registro(s, i, c)) return false;
                    if (c != crc(s, i)) {
                        ++nmal;
                        if (malos) malos->push_back(s.nombre + " #" + std::to_string(i));
                    }
                }
                continue;
            }
            const uint32_t por_tanda = static_cast<uint32_t>(std::max<uint64_t>(1, (64ull << 20) / s.paso));
            for (uint32_t i0 = 0; i0 < s.n; i0 += por_tanda) {
                const uint32_t m = std::min(por_tanda, s.n - i0);
                const uint64_t nb = static_cast<uint64_t>(m - 1) * s.paso + s.tam;  // (una externa puede acabar justo tras el último útil)
                b.resize(static_cast<size_t>(m) * s.paso);
                std::vector<LectorPesos::Pedido> ped;
                trocear(ped, s.posicion(i0), nb, b.data());
                if (!lector_de(s).leer(ped)) return false;
                for (uint32_t j = 0; j < m; ++j, ++ncomp)
                    if (crc32c(&b[static_cast<size_t>(j) * s.paso], s.tam) != crc(s, i0 + j)) {
                        ++nmal;
                        if (malos) malos->push_back(s.nombre + " #" + std::to_string(i0 + j));
                    }
            }
        }
        if (comprobados) *comprobados = ncomp;
        return nmal == 0;
    }
    // ¿Respeta el archivo las reglas? alineación a 4096 y orden (frío, nivel, capa, orden) creciente con la posición
    bool orden_correcto(std::string* motivo = nullptr) const {
        for (size_t k = 0; k < series_.size(); ++k) {
            const Serie& s = series_[k];
            if (!s.externa() && (s.pos % kPagina || s.paso % kPagina)) { if (motivo) *motivo = "sin alinear: " + s.nombre; return false; }
            if (k && antes(s, series_[k - 1])) { if (motivo) *motivo = "fuera del orden del cálculo: " + s.nombre; return false; }
            if (s.frio && s.accesos > 0) { if (motivo) *motivo = "frío con accesos: " + s.nombre; return false; }
        }
        return true;
    }

private:
    static void trocear(std::vector<LectorPesos::Pedido>& ped, uint64_t pos, uint64_t n, void* destino) {
        const uint64_t trozo = 8ull << 20;  // ≤ 8 MB por pedido, como nxlm2.hpp
        for (uint64_t o = 0; o < n; o += trozo)
            ped.push_back({pos + o, static_cast<uint32_t>(std::min(trozo, n - o)), static_cast<uint8_t*>(destino) + o});
    }
    bool leer_tramo(uint64_t pos, uint64_t n, void* destino) {
        std::vector<LectorPesos::Pedido> ped;
        trocear(ped, pos, n, destino);
        return lector_->leer(ped);
    }
    bool leer_tramo(const Serie& s, uint64_t pos, uint64_t n, void* destino) {
        std::vector<LectorPesos::Pedido> ped;
        trocear(ped, pos, n, destino);
        return lector_de(s).leer(ped);
    }
    bool crc_registro(const Serie& s, uint32_t i, uint32_t& c) {
        if (i >= s.n) return false;
        const uint64_t tanda = 64ull << 20;
        std::vector<uint8_t> b(std::min(tanda, s.tam));
        c = 0;
        for (uint64_t o = 0; o < s.tam; o += tanda) {
            const uint64_t n = std::min(tanda, s.tam - o);
            if (!leer_tramo(s, s.posicion(i) + o, n, b.data())) return false;
            c = crc32c(b.data(), n, c);
        }
        return true;
    }
    // el lector del archivo de una serie: el propio o el del externo (creado la primera vez; el perfil del disco se
    // calibra una vez por volumen, y el del volumen del contenedor se reutiliza)
    LectorPesos& lector_archivo(uint32_t a) {
        if (a == 0) return *lector_;
        auto& x = externos_[a - 1];
        if (!x.lector) {
            const std::string vol = detalle_cont::volumen(x.ruta);
            if (!perfiles_vol_.count(vol)) perfiles_vol_[vol] = vol == detalle_cont::volumen(ruta_) ? perfil_ : perfilar_disco(x.ruta);
            x.lector = std::make_unique<LectorPesos>(x.ruta, perfiles_vol_[vol]);
        }
        return *x.lector;
    }
    LectorPesos& lector_de(const Serie& s) { return lector_archivo(s.archivo); }
    struct Externo {
        std::string ruta;  // resuelta
        std::unique_ptr<LectorPesos> lector;
    };
    std::vector<ArchivoExterno> archivos_;
    std::vector<Externo> externos_;
    std::map<std::string, PerfilDisco> perfiles_vol_;
    uint32_t version_ = 0;
    std::string ruta_, meta_;
    uint64_t tam_ = 0, pos_datos_ = 0;
    Capacidades cap_;
    std::vector<Serie> series_;
    std::vector<uint32_t> crcs_;
    std::map<std::pair<int32_t, std::string>, size_t> indice_;
    PerfilDisco perfil_;
    std::unique_ptr<LectorPesos> lector_;
};

// Rehace la residencia (nivel y filas en RAM de cada serie) de un contenedor v2 para otras capacidades, reescribiendo
// SÓLO la cabecera y la tabla: los datos no se tocan ni se mueven (la posición de cada serie está en su entrada; el
// orden del archivo deja de ser «RAM primero», lo que sólo importaba para leer de corrido). Antes de escribir copia
// [0, inicio de los datos) a `copia` (CREATE_NEW: si ya existe, no hace nada). Sirve para llevar un .ngc a un equipo
// con otra RAM, o aplicar una regla de residencia nueva, sin volver a escribir los GB de datos (docs/23).
inline bool reasignar(const std::string& ruta, const Capacidades& cap, const std::string& copia, std::string* error = nullptr) {
    using namespace detalle_cont;
    auto mal = [&](const std::string& m) { if (error) *error = m; return false; };
    std::vector<Serie> v;
    uint64_t pos_datos = 0;
    {
        Contenedor C;
        if (!C.abrir(ruta, error)) return false;
        if (C.version() != 2) return mal("sólo contenedores v2");
        v = C.series(), pos_datos = C.pos_datos();
        // las externas que estaban en RAM: el nivel de su disco, medido (HDD → lento; si no, rápido)
        std::map<std::string, Nivel> por_vol;
        for (auto& s : v) {
            if (!s.externa()) continue;
            if (s.nivel != Nivel::ram) { s.nivel_externo = s.nivel; continue; }
            const std::string r = C.ruta_de(s), vol = volumen(r);
            if (!por_vol.count(vol)) por_vol[vol] = perfilar_disco(r).tipo == TipoDisco::hdd ? Nivel::lento : Nivel::rapido;
            s.nivel_externo = por_vol[vol];
        }
    }
    asignar_niveles(v, cap);
    HANDLE h = CreateFileA(ruta.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return mal("no se puede abrir para escribir " + ruta + " (¿lo tiene abierto otro proceso?)");
    std::vector<uint8_t> b(pos_datos), viejo;
    DWORD rd = 0;
    bool ok = true;
    for (uint64_t o = 0; o < pos_datos && ok;) {
        const DWORD n = static_cast<DWORD>(std::min<uint64_t>(pos_datos - o, 1u << 24));
        ok = ReadFile(h, b.data() + o, n, &rd, nullptr) && rd == n, o += n;
    }
    if (!ok) { CloseHandle(h); return mal("no se puede leer la tabla de " + ruta); }
    viejo = b;
    for (size_t k = 0; k < v.size(); ++k) {
        uint8_t* e = &b[kPagina + k * kEntrada];
        poner<uint8_t>(e, 106, static_cast<uint8_t>(v[k].nivel));
        poner<uint8_t>(e, 107, static_cast<uint8_t>((v[k].frio ? 1 : 0) | (v[k].externa() ? 2 : 0)));
        poner<uint64_t>(e, 216, v[k].filas_ram);
    }
    poner<uint64_t>(b.data(), 80, cap.ram), poner<uint64_t>(b.data(), 88, cap.rapido);
    poner<uint32_t>(b.data(), 64, crc32c(b.data() + kPagina, pos_datos - kPagina));
    poner<uint32_t>(b.data(), 68, 0);
    poner<uint32_t>(b.data(), 68, crc_cabecera(b.data()));
    if (b == viejo) { CloseHandle(h); return true; }  // nada cambia
    HANDLE hc = CreateFileA(copia.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hc == INVALID_HANDLE_VALUE) { CloseHandle(h); return mal("no se puede crear la copia " + copia + " (¿ya existe?)"); }
    ok = escribir_en(hc, 0, viejo.data(), viejo.size()) && FlushFileBuffers(hc);
    CloseHandle(hc);
    if (!ok) { CloseHandle(h); return mal("no se pudo escribir la copia " + copia + "; el contenedor no se tocó"); }
    // la tabla primero y la cabecera al final: si algo falla a medias, el CRC no cuadra y el contenedor no abre (la copia lo repone)
    // (con barrera entre las dos: la tabla en el disco antes que la cabecera, docs/24 §4)
    ok = escribir_en(h, kPagina, b.data() + kPagina, pos_datos - kPagina) && FlushFileBuffers(h) && escribir_en(h, 0, b.data(), kPagina) && FlushFileBuffers(h);
    CloseHandle(h);
    return ok ? true : mal("error al escribir " + ruta + "; la copia de la cabecera y la tabla está en " + copia);
}

}  // namespace ng::cont
