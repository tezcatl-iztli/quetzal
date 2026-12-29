// Nex Gen (Claude) — nucleo/nxlm2.hpp
// Lector propio del formato NXLM versión 2 de Gemini (el del Qwen4-35B-A3B.nexllm; docs/12). Sólo LEE: abre con
// GENERIC_READ y nunca escribe en el archivo. Gemini no tiene lector de la v2; el formato se dedujo de los bytes y del
// núcleo de GPU de Gemini (nexgen_d3d11_gpu.hpp, warp_dot_int8_g64), y se comprueba con invariantes (docs/12 §1):
//
//   cabecera (4096 B): magia 'NXLM', versión 2, vocab, oculto, capas, cabezas q / kv, dim. cabeza, expertos, activos,
//     intermedio MoE, intervalo de atención completa (uint32 desde el byte 0); nº de tensores (uint32 en 56); posición
//     y tamaño de la tabla (uint64 en 64 y 72).
//   tabla (al final del archivo): una entrada de 256 B por tensor:
//     +8  dims[4] (uint64; 0 = no hay)      +40 elementos   +48 posición (múltiplo de 4096)   +56 bytes
//     +72 CRC32C (Castagnoli) de los bytes del tensor (uint32)
//     +76 tamaño de bloque (64 en los int8)  +88 código = (ndim << 16) | formato   +92 nº de bloques   +96 nombre
//   formatos: 0x0101 = bf16; 0x0102 = int8 por bloques de 64 («8,5 bits»); 0x0403 = int64.
//   int8 por bloques de 64: [una palabra de 4 B por bloque para TODO el tensor, rellenas hasta múltiplo de 64 B]
//     [los int8 de todo el tensor]. Palabra:
//     mitad baja = máx|w| del bloque en bf16, mitad alta = Σq del bloque (int16). w = q · máx/127; en cada bloque
//     |q| llega a 127. Los bloques recorren el tensor en orden C (fila mayor; la fila es la última dimensión).
#pragma once
#include <nmmintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "lector.hpp"

namespace ng::nxlm2 {

// q9fila (código 0x0109, nuestro; docs/19): por fila, paso (float) + niveles −4…4 de 5 en 5 en palabras de 16 bits
// (nucleo/q9.hpp), con la fila girada por Hadamard con signos de la semilla fnv(nombre). bytes = filas·(4 + 2·⌈C/5⌉).
enum class Formato { bf16, int8g64, int64, otro, q9fila };
inline uint64_t bytes_fila_q9(uint64_t C) { return 4 + 2 * ((C + 4) / 5); }

struct Tensor {
    std::string nombre;
    int ndim = 0;
    uint64_t dim[4] = {0, 0, 0, 0};
    uint64_t elementos = 0, pos = 0, bytes = 0;
    uint32_t codigo = 0, crc = 0, bloque = 0, bloques = 0;
    uint64_t pos_q = 0;  // int8: dónde empiezan los q (tras las palabras de los bloques, alineado a 64 B)
    Formato formato = Formato::otro;
    uint64_t columnas() const { return ndim ? dim[ndim - 1] : 0; }        // la última dimensión
    uint64_t filas() const { return columnas() ? elementos / columnas() : 0; }  // todas las demás, aplanadas
};

struct Cabecera {
    uint32_t magia, version, vocab, oculto, capas, cabezas_q, cabezas_kv, dim_cabeza, expertos, activos, inter_moe, intervalo_atn;
};

inline float bf16_a_float(uint16_t u) {
    const uint32_t x = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

inline uint32_t crc32c(const void* datos, size_t n, uint32_t c = 0) {  // SSE4.2; c = valor previo (encadenable)
    const uint8_t* p = static_cast<const uint8_t*>(datos);
    uint64_t r = ~c & 0xFFFFFFFFu;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        r = _mm_crc32_u64(r, v);
    }
    uint32_t r32 = static_cast<uint32_t>(r);
    for (; i < n; ++i) r32 = _mm_crc32_u8(r32, p[i]);
    return ~r32;
}

class Modelo {
public:
    // abre el archivo y lee cabecera y tabla; perfil: el de lector.hpp (si no se da, se calibra el disco: 2–7 s)
    bool abrir(const std::string& ruta, std::string* error = nullptr, const PerfilDisco* perfil = nullptr) {
        auto mal = [&](const std::string& m) { if (error) *error = m; return false; };
        ruta_ = ruta;
        HANDLE h = CreateFileA(ruta.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) return mal("no se puede abrir " + ruta);
        LARGE_INTEGER tam{};
        GetFileSizeEx(h, &tam);
        tam_ = static_cast<uint64_t>(tam.QuadPart);
        std::vector<uint8_t> c(4096);
        if (!detalle_lector::leer_en(h, 0, c.data(), 4096)) { CloseHandle(h); return mal("no se puede leer la cabecera"); }
        std::memcpy(&cab_, c.data(), sizeof cab_);
        uint32_t nt;
        uint64_t pt, tt;
        std::memcpy(&nt, &c[56], 4), std::memcpy(&pt, &c[64], 8), std::memcpy(&tt, &c[72], 8);
        if (cab_.magia != 0x4D4C584Eu) { CloseHandle(h); return mal("no es NXLM"); }
        if (cab_.version != 2) { CloseHandle(h); return mal("versión " + std::to_string(cab_.version) + ", se esperaba 2"); }
        if (nt == 0 || tt % nt || tt / nt < 128 || pt + tt > tam_) { CloseHandle(h); return mal("tabla de tensores incoherente"); }
        std::vector<uint8_t> t(tt);
        if (!detalle_lector::leer_en(h, pt, t.data(), static_cast<DWORD>(tt))) { CloseHandle(h); return mal("no se puede leer la tabla"); }
        CloseHandle(h);
        const size_t ent = tt / nt;
        tens_.clear();
        for (uint32_t e = 0; e < nt; ++e) {
            const uint8_t* p = &t[e * ent];
            Tensor x;
            x.nombre.assign(reinterpret_cast<const char*>(p + 96), strnlen(reinterpret_cast<const char*>(p + 96), ent - 96));
            std::memcpy(x.dim, p + 8, 32), std::memcpy(&x.elementos, p + 40, 8), std::memcpy(&x.pos, p + 48, 8), std::memcpy(&x.bytes, p + 56, 8);
            std::memcpy(&x.crc, p + 72, 4), std::memcpy(&x.bloque, p + 76, 4), std::memcpy(&x.codigo, p + 88, 4), std::memcpy(&x.bloques, p + 92, 4);
            x.ndim = static_cast<int>(x.codigo >> 16);
            uint64_t prod = 1;
            for (int i = 0; i < x.ndim && i < 4; ++i) prod *= x.dim[i];
            // más de 4 dimensiones (la convolución 3D de la torre visual): la tabla guarda sólo 4; se deja como «otro»
            if (x.ndim < 1 || x.ndim > 4 || prod != x.elementos) {
                x.ndim = std::min(std::max(x.ndim, 1), 4), x.formato = Formato::otro;
                tens_.push_back(std::move(x));
                continue;
            }
            if (x.pos + x.bytes > pt) return mal("tensor fuera de sitio: " + x.nombre);
            switch (x.codigo & 0xFFFF) {
                case 0x0101: x.formato = Formato::bf16; break;
                case 0x0102: x.formato = Formato::int8g64; break;
                case 0x0403: x.formato = Formato::int64; break;
                case 0x0109: x.formato = Formato::q9fila; break;
                default: x.formato = Formato::otro;
            }
            const bool ok = x.formato == Formato::bf16    ? x.bytes == 2 * x.elementos
                            : x.formato == Formato::int64 ? x.bytes == 8 * x.elementos
                            : x.formato == Formato::q9fila ? x.bytes == x.filas() * bytes_fila_q9(x.columnas())
                            : x.formato == Formato::int8g64
                                ? x.bloque == 64 && x.elementos % 64 == 0 && x.bloques == x.elementos / 64 && x.bytes >= x.elementos + 4ull * x.bloques && x.bytes < x.elementos + 4ull * x.bloques + 64 &&
                                      x.columnas() % 64 == 0
                                : true;
            if (!ok) return mal("tamaño incoherente con el formato en " + x.nombre);
            // las palabras se rellenan hasta múltiplo de 64 B y los q van al final del tensor (medido: con los q justo
            // tras las palabras fallan las invariantes en las tablas de n-gramas, cuyo nº de bloques no es múltiplo de 16)
            x.pos_q = x.pos + x.bytes - x.elementos;
            tens_.push_back(std::move(x));
        }
        perfil_ = perfil ? *perfil : perfilar_disco(ruta);
        lector_ = std::make_unique<LectorPesos>(ruta, perfil_);
        return true;
    }

    // Una VISTA: los tensores los da otra tabla (el índice de un contenedor NGCT v2, docs/23) en lugar de la del archivo,
    // que puede no ser un NXLM v2 (un .ngc, un .q9…). Los tensores deben estar en `ruta`; se comprueba que caben y que
    // sus bytes cuadran con el formato. Las lecturas son las de siempre (mismos bits).
    bool vista(const std::string& ruta, const Cabecera& cab, std::vector<Tensor> tens, const PerfilDisco& perfil, std::string* error = nullptr) {
        auto mal = [&](const std::string& m) { if (error) *error = m; return false; };
        ruta_ = ruta, cab_ = cab, tens_ = std::move(tens);
        HANDLE h = CreateFileA(ruta.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (h == INVALID_HANDLE_VALUE) return mal("no se puede abrir " + ruta);
        LARGE_INTEGER tam{};
        GetFileSizeEx(h, &tam);
        CloseHandle(h);
        tam_ = static_cast<uint64_t>(tam.QuadPart);
        for (auto& x : tens_) {
            x.ndim = static_cast<int>(x.codigo >> 16);
            uint64_t prod = 1;
            for (int i = 0; i < x.ndim && i < 4; ++i) prod *= x.dim[i];
            if (x.ndim < 1 || x.ndim > 4 || prod != x.elementos || x.pos > tam_ || x.bytes > tam_ - x.pos) return mal("tensor fuera de sitio en la vista: " + x.nombre);
            switch (x.codigo & 0xFFFF) {
                case 0x0101: x.formato = Formato::bf16; break;
                case 0x0102: x.formato = Formato::int8g64, x.bloque = 64, x.bloques = static_cast<uint32_t>(x.elementos / 64); break;
                case 0x0403: x.formato = Formato::int64; break;
                case 0x0109: x.formato = Formato::q9fila; break;
                default: x.formato = Formato::otro;
            }
            const bool ok = x.formato == Formato::bf16    ? x.bytes == 2 * x.elementos
                            : x.formato == Formato::int64 ? x.bytes == 8 * x.elementos
                            : x.formato == Formato::q9fila ? x.bytes == x.filas() * bytes_fila_q9(x.columnas())
                            : x.formato == Formato::int8g64
                                ? x.elementos % 64 == 0 && x.bytes >= x.elementos + 4 * (x.elementos / 64) && x.bytes < x.elementos + 4 * (x.elementos / 64) + 64 &&
                                      x.columnas() % 64 == 0
                                : true;
            if (!ok) return mal("tamaño incoherente con el formato en la vista: " + x.nombre);
            x.pos_q = x.pos + x.bytes - x.elementos;
        }
        perfil_ = perfil;
        lector_ = std::make_unique<LectorPesos>(ruta, perfil_);
        return true;
    }

    const Cabecera& cabecera() const { return cab_; }
    const std::vector<Tensor>& tensores() const { return tens_; }
    const PerfilDisco& perfil() const { return perfil_; }
    uint64_t lecturas_hechas() const { return lector_ ? lector_->lecturas_hechas() : 0; }
    const Tensor* buscar(const std::string& nombre) const {
        for (const auto& x : tens_)
            if (x.nombre == nombre) return &x;
        return nullptr;
    }

    // filas sueltas (índices sobre filas(), p. ej. las de los n-gramas o de embed_tokens), en float: salida[i][columnas]
    bool filas(const Tensor& t, const std::vector<uint64_t>& idx, float* salida) {
        const uint64_t C = t.columnas();
        if (t.formato == Formato::bf16) {
            std::vector<uint16_t> b(idx.size() * C);
            std::vector<LectorPesos::Pedido> ped;
            for (size_t i = 0; i < idx.size(); ++i) trocear(ped, t.pos + idx[i] * C * 2, C * 2, &b[i * C]);
            if (!lector_->leer(ped)) return false;
            for (size_t i = 0; i < b.size(); ++i) salida[i] = bf16_a_float(b[i]);
            return true;
        }
        if (t.formato == Formato::int8g64) {
            const uint64_t bpf = C / 64;  // bloques por fila
            std::vector<uint32_t> m(idx.size() * bpf);
            std::vector<int8_t> q(idx.size() * C);
            std::vector<LectorPesos::Pedido> ped;
            for (size_t i = 0; i < idx.size(); ++i) {
                trocear(ped, t.pos + idx[i] * bpf * 4, bpf * 4, &m[i * bpf]);
                trocear(ped, t.pos_q + idx[i] * C, C, &q[i * C]);
            }
            if (!lector_->leer(ped)) return false;
            descodificar(m.data(), q.data(), idx.size() * C, salida);
            return true;
        }
        return false;
    }
    // filas sueltas de VARIOS tensores (bf16 o int8g64) con UNA llamada al lector (docs/20: las 16 filas de n-gramas de
    // un token, repartidas en trozos distintos): salida = las filas una tras otra, cada una con las columnas de su tensor
    struct Fila { const Tensor* t; uint64_t fila; };
    bool filas_varias(const std::vector<Fila>& fs, float* salida) {
        std::vector<LectorPesos::Pedido> ped;
        std::vector<size_t> off(fs.size() + 1, 0);
        for (size_t i = 0; i < fs.size(); ++i) {
            const Tensor& t = *fs[i].t;
            if (fs[i].fila >= t.filas() || (t.formato != Formato::bf16 && t.formato != Formato::int8g64)) return false;
            off[i + 1] = off[i] + t.columnas();
        }
        std::vector<uint16_t> b(off.back());
        std::vector<int8_t> q(off.back());
        std::vector<uint32_t> m(off.back() / 64 + fs.size());
        size_t mo = 0;
        std::vector<size_t> mi(fs.size(), 0);
        for (size_t i = 0; i < fs.size(); ++i) {
            const Tensor& t = *fs[i].t;
            const uint64_t C = t.columnas(), r = fs[i].fila;
            if (t.formato == Formato::bf16) {
                trocear(ped, t.pos + r * C * 2, C * 2, &b[off[i]]);
            } else {
                const uint64_t bpf = C / 64;
                mi[i] = mo;
                trocear(ped, t.pos + r * bpf * 4, bpf * 4, &m[mo]);
                trocear(ped, t.pos_q + r * C, C, &q[off[i]]);
                mo += bpf;
            }
        }
        if (!lector_->leer(ped)) return false;
        for (size_t i = 0; i < fs.size(); ++i) {
            const uint64_t C = fs[i].t->columnas();
            if (fs[i].t->formato == Formato::bf16)
                for (uint64_t k = 0; k < C; ++k) salida[off[i] + k] = bf16_a_float(b[off[i] + k]);
            else
                descodificar(&m[mi[i]], &q[off[i]], C, salida + off[i]);
        }
        return true;
    }
    // filas seguidas [f0, f0 + n) (una matriz de expertos: f0 = e·dim[1], n = dim[1]), en float
    bool filas(const Tensor& t, uint64_t f0, uint64_t n, float* salida) {
        const uint64_t C = t.columnas();
        if (f0 + n > t.filas()) return false;
        if (t.formato == Formato::bf16) {
            std::vector<uint16_t> b(n * C);
            std::vector<LectorPesos::Pedido> ped;
            trocear(ped, t.pos + f0 * C * 2, n * C * 2, b.data());
            if (!lector_->leer(ped)) return false;
            for (size_t i = 0; i < b.size(); ++i) salida[i] = bf16_a_float(b[i]);
            return true;
        }
        if (t.formato == Formato::int8g64) {
            std::vector<int8_t> q(n * C);
            std::vector<float> e(n * C / 64);
            if (!int8_crudo(t, f0, n, q.data(), e.data())) return false;
            for (uint64_t b = 0; b < e.size(); ++b)
                for (int i = 0; i < 64; ++i) salida[64 * b + i] = e[b] * q[64 * b + i];
            return true;
        }
        return false;
    }
    // filas seguidas de un tensor bf16, en crudo (sin pasar a float): destino n × columnas uint16
    bool crudo_bf16(const Tensor& t, uint64_t f0, uint64_t n, uint16_t* destino) {
        const uint64_t C = t.columnas();
        if (t.formato != Formato::bf16 || f0 + n > t.filas()) return false;
        std::vector<LectorPesos::Pedido> ped;
        trocear(ped, t.pos + f0 * C * 2, n * C * 2, destino);
        return lector_->leer(ped);
    }
    // filas seguidas de un tensor q9fila, en crudo (n registros de bytes_fila_q9(C) bytes)
    bool crudo_q9(const Tensor& t, uint64_t f0, uint64_t n, uint8_t* destino) {
        const uint64_t R = bytes_fila_q9(t.columnas());
        if (t.formato != Formato::q9fila || f0 + n > t.filas()) return false;
        std::vector<LectorPesos::Pedido> ped;
        trocear(ped, t.pos + f0 * R, n * R, destino);
        return lector_->leer(ped);
    }
    // lo mismo, en crudo para int8g64: q (n × columnas) y escala por bloque (máx/127); para bf16 rellena sólo salida
    bool int8_crudo(const Tensor& t, uint64_t f0, uint64_t n, int8_t* q, float* escala, int16_t* suma = nullptr) {
        if (t.formato != Formato::int8g64) return false;
        const uint64_t C = t.columnas(), bpf = C / 64;
        std::vector<uint32_t> m(n * bpf);
        std::vector<LectorPesos::Pedido> ped;
        trocear(ped, t.pos + f0 * bpf * 4, n * bpf * 4, m.data());
        trocear(ped, t.pos_q + f0 * C, n * C, q);
        if (!lector_->leer(ped)) return false;
        for (size_t b = 0; b < m.size(); ++b) {
            escala[b] = bf16_a_float(static_cast<uint16_t>(m[b])) / 127.f;
            if (suma) suma[b] = static_cast<int16_t>(m[b] >> 16);
        }
        return true;
    }
    // varias piezas (filas seguidas de tensores bf16 o int8g64) en crudo con UNA llamada al lector (docs/19, opción 2):
    // en SSD se trocea a 1 MB para que trabajen todos los lectores a la vez. bf16: destino = n × columnas uint16;
    // int8g64: destino = q (n × columnas) y escala = una por bloque (máx/127). El tensor puede ser de otra instancia
    // abierta sobre el MISMO archivo (sólo se usan posiciones y formas).
    struct Pieza { const Tensor* t; uint64_t f0, n; void* destino; float* escala; };
    bool crudo_varios(const std::vector<Pieza>& ps) {
        const uint64_t trozo = perfil_.tipo == TipoDisco::hdd ? (8ull << 20) : (1ull << 20);
        std::vector<LectorPesos::Pedido> ped;
        std::vector<std::vector<uint32_t>> ms(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) {
            const Tensor& t = *ps[i].t;
            const uint64_t C = t.columnas(), f0 = ps[i].f0, n = ps[i].n;
            if (f0 + n > t.filas()) return false;
            if (t.formato == Formato::bf16) {
                trocear(ped, t.pos + f0 * C * 2, n * C * 2, ps[i].destino, trozo);
            } else if (t.formato == Formato::q9fila) {
                trocear(ped, t.pos + f0 * bytes_fila_q9(C), n * bytes_fila_q9(C), ps[i].destino, trozo);
            } else if (t.formato == Formato::int8g64) {
                const uint64_t bpf = C / 64;
                ms[i].resize(n * bpf);
                trocear(ped, t.pos + f0 * bpf * 4, n * bpf * 4, ms[i].data(), trozo);
                trocear(ped, t.pos_q + f0 * C, n * C, ps[i].destino, trozo);
            } else
                return false;
        }
        if (!lector_->leer(ped)) return false;
        for (size_t i = 0; i < ps.size(); ++i)
            for (size_t b = 0; b < ms[i].size(); ++b) ps[i].escala[b] = bf16_a_float(static_cast<uint16_t>(ms[i][b])) / 127.f;
        return true;
    }
    // tensores enteros pequeños (int64)
    std::vector<int64_t> enteros(const Tensor& t) {
        std::vector<int64_t> v(t.formato == Formato::int64 ? t.elementos : 0);
        if (v.empty()) return v;
        std::vector<LectorPesos::Pedido> ped;
        trocear(ped, t.pos, t.bytes, v.data());
        if (!lector_->leer(ped)) v.clear();
        return v;
    }
    // CRC32C de los bytes del tensor, leído entero por trozos de 8 MB (secuencial); true si coincide con la tabla
    bool verificar(const Tensor& t, uint32_t* calculado = nullptr) {
        const uint64_t trozo = 8ull << 20;
        std::vector<uint8_t> b(std::min<uint64_t>(trozo, t.bytes));
        uint32_t c = 0;
        for (uint64_t o = 0; o < t.bytes; o += trozo) {
            const uint64_t n = std::min(trozo, t.bytes - o);
            std::vector<LectorPesos::Pedido> ped{{t.pos + o, static_cast<uint32_t>(n), b.data()}};
            if (!lector_->leer(ped)) return false;
            c = crc32c(b.data(), n, c);
        }
        if (calculado) *calculado = c;
        return c == t.crc;
    }

private:
    // ≤ 8 MB por pedido: el búfer del lector no crece sin límite
    static void trocear(std::vector<LectorPesos::Pedido>& ped, uint64_t pos, uint64_t n, void* destino, uint64_t trozo = 8ull << 20) {
        for (uint64_t o = 0; o < n; o += trozo)
            ped.push_back({pos + o, static_cast<uint32_t>(std::min(trozo, n - o)), static_cast<uint8_t*>(destino) + o});
    }
    static void descodificar(const uint32_t* m, const int8_t* q, uint64_t n, float* salida) {
        for (uint64_t b = 0; b < n / 64; ++b) {
            const float s = bf16_a_float(static_cast<uint16_t>(m[b])) / 127.f;
            for (int i = 0; i < 64; ++i) salida[64 * b + i] = s * q[64 * b + i];
        }
    }
    std::string ruta_;
    uint64_t tam_ = 0;
    Cabecera cab_{};
    std::vector<Tensor> tens_;
    PerfilDisco perfil_;
    std::unique_ptr<LectorPesos> lector_;
};

}  // namespace ng::nxlm2
