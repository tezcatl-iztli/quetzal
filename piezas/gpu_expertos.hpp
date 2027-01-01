// Nex Gen (Claude) — piezas/gpu_expertos.hpp  (pieza desacoplable, con interruptor; docs/120)
// Los expertos de una capa calculados ENTEROS dentro de la tarjeta de video, al escribir (un token): una subida (la x de la
// capa, ya girada y redondeada: 2048 float) y una bajada (la suma pesada de los expertos: 2048 float). Lo de docs/97 subía y
// bajaba por matriz y sólo servía para leer mensajes largos.
// Los pesos residen en la memoria de la tarjeta por ranuras (un registro .q4e cada una: 1 671 168 bytes) en bloques de 128 MB:
// caben tantos expertos como diga la memoria que se le dé. Quién reside lo decide quien llama.
// La cuenta es la de Modelo::experto9 (nucleo/qwen4.hpp): gate_up → silu(g)·u → giro de Hadamard con signos → redondeo a int16
// por bloques de 64 → down → suma con los pesos del enrutador. Se hace en float: no da los mismos bits que la CPU, sí el mismo
// valor salvo redondeo (herramientas/gpu/gpu_expertos_check.cpp mide cuánto).
// `activa` apagada por defecto; si la tarjeta falla en marcha, se apaga sola y capa() devuelve false: sigue la CPU.
#pragma once
#ifdef _WIN32
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <string>
#include <thread>
#include <vector>

#include "dx_carga.hpp"

namespace ng::piezas {

class GpuExpertos {
public:
    static constexpr int D = 2048, I = 512, EMAX = 8;
    static constexpr UINT REGISTRO = 1671168, POR_BLOQUE = 80;  // 80 registros = 133 693 440 bytes (≤ 128 MB por recurso)
    bool activa = false;
    std::wstring cache;  // carpeta (ya creada) donde guardar los sombreadores compilados; vacía = no se guardan
    std::string error, nombre;
    uint64_t dedicada = 0, compartida = 0;

    GpuExpertos() = default;
    GpuExpertos(const GpuExpertos&) = delete;
    GpuExpertos& operator=(const GpuExpertos&) = delete;
    ~GpuExpertos() { apagar(); }

    // niveles: la tabla de 16 niveles del .q4e (nullptr = −8…7); signos: capas × 512 (los de down, q9::semilla(capa, 1))
    bool encender(const int8_t* niveles, const float* signos, int capas) {
        apagar();
        IDXGIFactory1* fab = nullptr;
        if (FAILED(dx::fabrica(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fab)))) return falla("sin DXGI");
        IDXGIAdapter1* mejor = nullptr;
        for (UINT i = 0;; ++i) {
            IDXGIAdapter1* a = nullptr;
            if (fab->EnumAdapters1(i, &a) != S_OK || !a) break;
            DXGI_ADAPTER_DESC1 d{};
            a->GetDesc1(&d);
            const bool fisica = !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && (d.VendorId == 0x1002 || d.VendorId == 0x10DE || d.VendorId == 0x8086 || d.VendorId == 0x5143);
            if (fisica && (!mejor || d.DedicatedVideoMemory > dedicada)) {
                suelta(mejor);
                mejor = a, dedicada = d.DedicatedVideoMemory, compartida = d.SharedSystemMemory, nombre.clear();
                for (const wchar_t* p = d.Description; *p; ++p) nombre += *p < 128 ? static_cast<char>(*p) : '?';
            } else
                a->Release();
        }
        fab->Release();
        if (!mejor) return falla("no hay tarjeta de video física");
        const D3D_FEATURE_LEVEL nv = D3D_FEATURE_LEVEL_11_0;
        const HRESULT hr = dx::dispositivo(mejor, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, &nv, 1, D3D11_SDK_VERSION, &dev_, nullptr, &ctx_);
        mejor->Release();
        if (FAILED(hr)) return falla("D3D11CreateDevice", hr);
        std::string fuente = "static const float NIV[16] = {";
        for (int c = 0; c < 16; ++c) fuente += (c ? "," : "") + std::to_string(niveles ? niveles[c] : c - 8) + ".0";
        fuente += std::string("};\n") + HLSL;
        // los tres a la vez, y guardados ya compilados en `cache`: el siguiente arranque no los vuelve a compilar
        const char* const entradas[3] = {"abrir", "girar", "cerrar"};
        std::string obra[3], mal[3];
        std::vector<std::thread> hilos;
        for (int k = 0; k < 3; ++k) hilos.emplace_back([&, k] { codigo(fuente, entradas[k], obra[k], mal[k]); });
        for (auto& h : hilos) h.join();
        for (int k = 0; k < 3; ++k) {
            if (obra[k].empty()) return falla(std::string("el sombreador «") + entradas[k] + "» no compila: " + mal[k]);
            HRESULT h2 = dev_->CreateComputeShader(obra[k].data(), obra[k].size(), nullptr, &cs_[k]);
            if (FAILED(h2) && !cache.empty()) {  // guardado dañado: se compila otra vez y se sustituye
                DeleteFileW(archivo_cache(fuente, entradas[k]).c_str());
                codigo(fuente, entradas[k], obra[k], mal[k]);
                h2 = dev_->CreateComputeShader(obra[k].data(), obra[k].size(), nullptr, &cs_[k]);
            }
            if (FAILED(h2)) return falla("CreateComputeShader", h2);
        }
        constexpr UINT SRV = D3D11_BIND_SHADER_RESOURCE, UAV = D3D11_BIND_UNORDERED_ACCESS;
        const bool ok = bufer(sizeof(Param), 0, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, nullptr, cb_) &&
                        bufer(D * 4, 16, D3D11_USAGE_DYNAMIC, SRV, D3D11_CPU_ACCESS_WRITE, nullptr, bx_) && vista(bx_, sx_) &&
                        bufer(static_cast<UINT>(capas * I * 4), 4, D3D11_USAGE_IMMUTABLE, SRV, 0, signos, bd_) && vista(bd_, sd_) &&
                        bufer(EMAX * I * 4, 16, D3D11_USAGE_DEFAULT, SRV | UAV, 0, nullptr, bh_) && vista(bh_, sh_) && salida(bh_, uh_) &&
                        bufer(EMAX * I * 4, 16, D3D11_USAGE_DEFAULT, SRV | UAV, 0, nullptr, bg_) && vista(bg_, sg_) && salida(bg_, ug_) &&
                        bufer(D * 4, 4, D3D11_USAGE_DEFAULT, UAV, 0, nullptr, by_) && salida(by_, uy_) &&
                        bufer(D * 4, 0, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, nullptr, bl_);
        if (!ok) return false;
        activa = true, error.clear();
        return true;
    }
    void apagar() {
        for (auto& b : bloques_) suelta(b.v), suelta(b.b);
        bloques_.clear();
        for (auto& c : cs_) suelta(c);
        suelta(sx_), suelta(sd_), suelta(sh_), suelta(sg_), suelta(uh_), suelta(ug_), suelta(uy_);
        suelta(cb_), suelta(bx_), suelta(bd_), suelta(bh_), suelta(bg_), suelta(by_), suelta(bl_), suelta(ctx_), suelta(dev_);
        activa = false;
    }
    // reserva sitio para n expertos; devuelve cuántos caben (se detiene donde la tarjeta diga que no)
    int reservar(int n) {
        while (activa && static_cast<int>(bloques_.size() * POR_BLOQUE) < n) {
            Bloque b;
            D3D11_BUFFER_DESC d{};
            d.ByteWidth = REGISTRO * POR_BLOQUE, d.Usage = D3D11_USAGE_DEFAULT, d.BindFlags = D3D11_BIND_SHADER_RESOURCE, d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            if (FAILED(dev_->CreateBuffer(&d, nullptr, &b.b))) break;
            D3D11_SHADER_RESOURCE_VIEW_DESC v{};
            v.Format = DXGI_FORMAT_R32_TYPELESS, v.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
            v.BufferEx.NumElements = d.ByteWidth / 4, v.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
            if (FAILED(dev_->CreateShaderResourceView(b.b, &v, &b.v))) { suelta(b.b); break; }
            bloques_.push_back(b);
        }
        return static_cast<int>(bloques_.size() * POR_BLOQUE);
    }
    bool subir(int ranura, const uint8_t* registro) {
        const size_t b = static_cast<size_t>(ranura) / POR_BLOQUE;
        if (!activa || ranura < 0 || b >= bloques_.size()) return false;
        const UINT a = static_cast<UINT>(ranura) % POR_BLOQUE * REGISTRO;
        const D3D11_BOX caja = {a, 0, 0, a + REGISTRO, 1, 1};
        ctx_->UpdateSubresource(bloques_[b].b, 0, &caja, registro, 0, 0);
        return true;
    }
    // y = Σ_i pesos[i] · experto(ranuras[i])(x); x: D float ya girados y redondeados como los ve la CPU. n ≤ EMAX.
    // empezar() deja el trabajo en marcha (la CPU puede hacer otros expertos mientras) y terminar() espera y copia.
    bool empezar(int capa, const float* x, const int* ranuras, const float* pesos, int n) {
        if (!activa || n < 1 || n > EMAX) return false;
        Param p{};
        p.capa = static_cast<UINT>(capa), p.n = static_cast<UINT>(n);
        ID3D11ShaderResourceView* v[12] = {};
        for (int i = 0; i < n; ++i) {
            const size_t b = static_cast<size_t>(ranuras[i]) / POR_BLOQUE;
            if (ranuras[i] < 0 || b >= bloques_.size()) return false;
            v[i] = bloques_[b].v, p.e[i][0] = static_cast<UINT>(ranuras[i]) % POR_BLOQUE * REGISTRO;
            std::memcpy(&p.e[i][1], &pesos[i], 4);
        }
        v[8] = sx_, v[9] = sd_, v[10] = sg_;
        if (!escribir(cb_, &p, sizeof p) || !escribir(bx_, x, D * 4)) return caida("Map de la entrada");
        ctx_->CSSetConstantBuffers(0, 1, &cb_);
        paso(0, v, ug_, I / 64, static_cast<UINT>(n));
        paso(1, v, uh_, static_cast<UINT>(n), 1);
        v[10] = sh_;
        paso(2, v, uy_, D / 64, 1);
        ctx_->CopyResource(bl_, by_);
        ctx_->Flush();
        return true;
    }
    bool terminar(float* y) {
        D3D11_MAPPED_SUBRESOURCE m{};
        if (!activa) return false;
        if (FAILED(dx::leer(ctx_, bl_, &m))) return caida("Map de la salida");
        std::memcpy(y, m.pData, D * 4);
        ctx_->Unmap(bl_, 0);
        return SUCCEEDED(dev_->GetDeviceRemovedReason()) || caida("la tarjeta se perdió durante el cálculo");
    }
    bool capa(int l, const float* x, const int* ranuras, const float* pesos, int n, float* y) { return empezar(l, x, ranuras, pesos, n) && terminar(y); }

private:
    struct Param { UINT capa, n, r0, r1, e[EMAX][4]; };
    struct Bloque { ID3D11Buffer* b = nullptr; ID3D11ShaderResourceView* v = nullptr; };
    ID3D11Device* dev_ = nullptr;
    ID3D11DeviceContext* ctx_ = nullptr;
    ID3D11ComputeShader* cs_[3] = {};
    ID3D11Buffer *cb_ = nullptr, *bx_ = nullptr, *bd_ = nullptr, *bh_ = nullptr, *bg_ = nullptr, *by_ = nullptr, *bl_ = nullptr;
    ID3D11ShaderResourceView *sx_ = nullptr, *sd_ = nullptr, *sh_ = nullptr, *sg_ = nullptr;
    ID3D11UnorderedAccessView *uh_ = nullptr, *ug_ = nullptr, *uy_ = nullptr;
    std::vector<Bloque> bloques_;

    template <class T>
    static void suelta(T*& p) {
        if (p) p->Release();
        p = nullptr;
    }
    bool falla(const std::string& q, HRESULT hr = S_OK) {
        char b[24];
        std::snprintf(b, sizeof b, " (0x%08lx)", static_cast<unsigned long>(hr));
        const std::string e = q + (FAILED(hr) ? b : "");
        apagar();
        error = e;
        return false;
    }
    bool caida(const std::string& q) { return falla(q, dev_ ? dev_->GetDeviceRemovedReason() : S_OK); }
    bool bufer(UINT bytes, UINT paso_, D3D11_USAGE uso, UINT liga, UINT cpu, const void* datos, ID3D11Buffer*& b) {
        D3D11_BUFFER_DESC d{};
        d.ByteWidth = bytes, d.Usage = uso, d.BindFlags = liga, d.CPUAccessFlags = cpu, d.StructureByteStride = paso_, d.MiscFlags = paso_ ? D3D11_RESOURCE_MISC_BUFFER_STRUCTURED : 0;
        D3D11_SUBRESOURCE_DATA s{};
        s.pSysMem = datos;
        const HRESULT hr = dev_->CreateBuffer(&d, datos ? &s : nullptr, &b);
        return SUCCEEDED(hr) || falla("CreateBuffer", hr);
    }
    bool vista(ID3D11Buffer* b, ID3D11ShaderResourceView*& v) {
        const HRESULT hr = dev_->CreateShaderResourceView(b, nullptr, &v);
        return SUCCEEDED(hr) || falla("vista", hr);
    }
    bool salida(ID3D11Buffer* b, ID3D11UnorderedAccessView*& v) {
        const HRESULT hr = dev_->CreateUnorderedAccessView(b, nullptr, &v);
        return SUCCEEDED(hr) || falla("salida", hr);
    }
    bool escribir(ID3D11Buffer* b, const void* p, size_t n) {
        D3D11_MAPPED_SUBRESOURCE m{};
        if (FAILED(ctx_->Map(b, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return false;
        std::memcpy(m.pData, p, n);
        ctx_->Unmap(b, 0);
        return true;
    }
    void paso(int k, ID3D11ShaderResourceView* const* v, ID3D11UnorderedAccessView* s, UINT gx, UINT gy) {
        ID3D11ShaderResourceView* nada[12] = {};
        ID3D11UnorderedAccessView* cero = nullptr;
        ctx_->CSSetShader(cs_[k], nullptr, 0);
        ctx_->CSSetUnorderedAccessViews(0, 1, &s, nullptr);
        ctx_->CSSetShaderResources(0, 12, v);
        ctx_->Dispatch(gx, gy, 1);
        ctx_->CSSetUnorderedAccessViews(0, 1, &cero, nullptr);
        ctx_->CSSetShaderResources(0, 12, nada);
    }
    std::wstring archivo_cache(const std::string& f, const char* entrada) const {
        uint64_t h = 1469598103934665603ull;  // FNV-1a de la fuente entera: si cambia la cuenta o los niveles, cambia el nombre
        for (const char c : f + '|' + entrada) h = (h ^ static_cast<uint8_t>(c)) * 1099511628211ull;
        wchar_t b[40];
        std::swprintf(b, 40, L"\\exp_%08lx%08lx.cso", static_cast<unsigned long>(h >> 32), static_cast<unsigned long>(h & 0xFFFFFFFFu));
        return cache + b;
    }
    // el sombreador compilado: del guardado si está; si no, se compila y se guarda (primero aparte y luego se renombra)
    void codigo(const std::string& f, const char* entrada, std::string& obra, std::string& mal) const {
        obra.clear();
        const std::wstring ruta = cache.empty() ? L"" : archivo_cache(f, entrada);
        if (!ruta.empty())
            if (std::FILE* a = _wfopen(ruta.c_str(), L"rb")) {
                char b[4096];
                for (size_t n; (n = std::fread(b, 1, sizeof b, a)) > 0;) obra.append(b, n);
                std::fclose(a);
                if (obra.size() > 32 && obra.compare(0, 4, "DXBC") == 0) return;
                obra.clear();
            }
        ID3DBlob *c = nullptr, *e = nullptr;
        const HRESULT hr = dx::compilar(f.data(), f.size(), entrada, nullptr, nullptr, entrada, "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &c, &e);
        if (e) mal.assign(static_cast<const char*>(e->GetBufferPointer()), e->GetBufferSize());
        if (SUCCEEDED(hr) && c) obra.assign(static_cast<const char*>(c->GetBufferPointer()), c->GetBufferSize());
        suelta(e), suelta(c);
        if (obra.empty() || ruta.empty()) return;
        const std::wstring aparte = ruta + L"." + std::to_wstring(GetCurrentProcessId());
        if (std::FILE* a = _wfopen(aparte.c_str(), L"wb")) {
            const bool bien = std::fwrite(obra.data(), 1, obra.size(), a) == obra.size();
            if (std::fclose(a) != 0 || !bien || !MoveFileExW(aparte.c_str(), ruta.c_str(), MOVEFILE_REPLACE_EXISTING)) DeleteFileW(aparte.c_str());
        }
    }
    // Un registro: gate_up (códigos 1024 × 1024 B, escalas 1024 × 32 bf16), down (códigos 2048 × 256 B, escalas 2048 × 8 bf16).
    static constexpr const char* HLSL = R"HLSL(
cbuffer Param : register(b0) { uint capa, n, r0, r1; uint4 e[8]; };
ByteAddressBuffer P0 : register(t0); ByteAddressBuffer P1 : register(t1); ByteAddressBuffer P2 : register(t2); ByteAddressBuffer P3 : register(t3);
ByteAddressBuffer P4 : register(t4); ByteAddressBuffer P5 : register(t5); ByteAddressBuffer P6 : register(t6); ByteAddressBuffer P7 : register(t7);
StructuredBuffer<float4> X : register(t8);
StructuredBuffer<float> S : register(t9);
StructuredBuffer<float4> H : register(t10);
RWStructuredBuffer<float4> G : register(u0);
RWStructuredBuffer<float> Y : register(u0);
groupshared float4 gx[1024];
float4 niv(uint w) { return float4(NIV[w & 15], NIV[(w >> 8) & 15], NIV[(w >> 16) & 15], NIV[(w >> 24) & 15]); }
float bf(uint par, uint k) { return asfloat((k & 1) ? (par & 0xFFFF0000u) : (par << 16)); }
// una fila de B bloques de 64: códigos en c, escalas en s; la entrada empieza en gx[x0]
float fila(ByteAddressBuffer P, uint c, uint s, uint B, uint x0) {
    float y = 0;
    [loop] for (uint k = 0; k < B; ++k) {
        const uint4 a = P.Load4(c + 32 * k), b = P.Load4(c + 32 * k + 16);
        const uint q = x0 + 16 * k;
        const float z = dot(niv(a.x), gx[q]) + dot(niv(a.y), gx[q + 1]) + dot(niv(a.z), gx[q + 2]) + dot(niv(a.w), gx[q + 3])
                + dot(niv(b.x), gx[q + 4]) + dot(niv(b.y), gx[q + 5]) + dot(niv(b.z), gx[q + 6]) + dot(niv(b.w), gx[q + 7])
                + dot(niv(a.x >> 4), gx[q + 8]) + dot(niv(a.y >> 4), gx[q + 9]) + dot(niv(a.z >> 4), gx[q + 10]) + dot(niv(a.w >> 4), gx[q + 11])
                + dot(niv(b.x >> 4), gx[q + 12]) + dot(niv(b.y >> 4), gx[q + 13]) + dot(niv(b.z >> 4), gx[q + 14]) + dot(niv(b.w >> 4), gx[q + 15]);
        y += z * bf(P.Load((s + 2 * k) & ~3u), k);
    }
    return y;
}
float2 par(ByteAddressBuffer P, uint o, uint r) {
    return float2(fila(P, o + r * 1024, o + 1048576 + r * 64, 32, 0), fila(P, o + (r + 512) * 1024, o + 1048576 + (r + 512) * 64, 32, 0));
}
groupshared float gg[64];
[numthreads(64, 1, 1)] void abrir(uint3 g : SV_GroupID, uint i : SV_GroupIndex) {
    [loop] for (uint j = i; j < 512; j += 64) gx[j] = X[j];
    GroupMemoryBarrierWithGroupSync();
    const uint r = g.x * 64 + i, o = e[g.y].x;
    float2 v = 0;
    [branch] switch (g.y) {
        case 0: v = par(P0, o, r); break;
        case 1: v = par(P1, o, r); break;
        case 2: v = par(P2, o, r); break;
        case 3: v = par(P3, o, r); break;
        case 4: v = par(P4, o, r); break;
        case 5: v = par(P5, o, r); break;
        case 6: v = par(P6, o, r); break;
        default: v = par(P7, o, r); break;
    }
    gg[i] = v.x / (1.0 + exp(-v.x)) * v.y;
    GroupMemoryBarrierWithGroupSync();
    if (i < 16) G[g.y * 128 + g.x * 16 + i] = float4(gg[4 * i], gg[4 * i + 1], gg[4 * i + 2], gg[4 * i + 3]);
}
groupshared float gh[512];
[numthreads(128, 1, 1)] void girar(uint3 g : SV_GroupID, uint i : SV_GroupIndex) {
    const float4 v = H[g.x * 128 + i];
    const uint s0 = capa * 512 + 4 * i;
    gh[4 * i] = v.x * S[s0];
    gh[4 * i + 1] = v.y * S[s0 + 1];
    gh[4 * i + 2] = v.z * S[s0 + 2];
    gh[4 * i + 3] = v.w * S[s0 + 3];
    [unroll] for (uint l = 1; l < 512; l <<= 1) {
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint t = 0; t < 2; ++t) {
            const uint m = i + 128 * t, p = ((m & ~(l - 1)) << 1) | (m & (l - 1));
            const float a = gh[p], b = gh[p + l];
            gh[p] = a + b;
            gh[p + l] = a - b;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // redondeo a int16 por bloque de 64 (cuantizar_x16): cada hilo busca el máximo de su bloque
    const uint b0 = (i / 16) * 64;
    float mx = 0;
    [loop] for (uint k = 0; k < 64; ++k) mx = max(mx, abs(gh[b0 + k]));
    const float r = 0.044194173824159216;  // 1/√512
    const float4 w = float4(gh[4 * i], gh[4 * i + 1], gh[4 * i + 2], gh[4 * i + 3]);
    G[g.x * 128 + i] = mx > 0 ? clamp(round(w * (32767.0 / mx)), -32767, 32767) * (mx * r / 32767.0) : 0;
}
float baja(ByteAddressBuffer P, uint k, uint r) { return asfloat(e[k].y) * fila(P, e[k].x + 1114112 + r * 256, e[k].x + 1638400 + r * 16, 8, k * 128); }
[numthreads(64, 1, 1)] void cerrar(uint3 g : SV_GroupID, uint i : SV_GroupIndex) {
    [loop] for (uint j = i; j < n * 128; j += 64) gx[j] = H[j];
    GroupMemoryBarrierWithGroupSync();
    const uint r = g.x * 64 + i;
    float y = baja(P0, 0, r);
    [branch] if (n > 1) y += baja(P1, 1, r);
    [branch] if (n > 2) y += baja(P2, 2, r);
    [branch] if (n > 3) y += baja(P3, 3, r);
    [branch] if (n > 4) y += baja(P4, 4, r);
    [branch] if (n > 5) y += baja(P5, 5, r);
    [branch] if (n > 6) y += baja(P6, 6, r);
    [branch] if (n > 7) y += baja(P7, 7, r);
    Y[r] = y;
}
)HLSL";
};

}  // namespace ng::piezas
#endif
