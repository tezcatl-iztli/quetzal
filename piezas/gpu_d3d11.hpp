// Nex Gen (Claude) — piezas/gpu_d3d11.hpp  (pieza desacoplable, con interruptor; docs/73)
// La GPU como coprocesador OPCIONAL y NO CONFIABLE para el producto entero por bloques (piezas/producto_entero.hpp).
//   · DESACOPLADA: no depende del motor. Sólo Windows + Direct3D 11 (cs_5_0), sin SDK ni bibliotecas de terceros.
//   · INTERRUPTOR: `activa` (apagada por defecto). Apagada no crea dispositivo ni toca la tarjeta. encender() la prepara;
//     apagar() lo suelta todo. Si algo falla en marcha (dispositivo perdido, Map que falla) se apaga SOLA y producto()
//     devuelve false: quien llama sigue por la CPU. Nunca devuelve datos a medias.
//   · Lo que hace la GPU es sólo la parte ENTERA (int32 exacto por especificación: iadd/imul de SM5 dan el resultado de
//     32 bits correcto). La parte en coma flotante NO se hace aquí: D3D11 no garantiza los mismos bits (tolerancia en
//     ULP, mul+add fundido o no, desnormalizados a cero).
//   · Lo que devuelve se comprueba en la CPU con CertificadoProducto (Freivalds modular, error ≤ 1/p). Antecedente:
//     Slalom (Tramèr y Boneh, ICLR 2019) delega las capas lineales a una GPU no confiable y las verifica así.
// Trampas ya pagadas en este equipo (docs/73 §1): elegir el adaptador por fabricante (hay un adaptador virtual IddCx),
// recursos PERSISTENTES (crear y destruir en cada llamada colgó el driver), comprobar GetDeviceRemovedReason, y cada
// Dispatch muy por debajo de los 2 s del TDR. Límite garantizado por recurso en una integrada: 128 MB.
// Origen: los arneses D3D11 de fibonacci_procesador y `RadeonComputeBackend` de AetherSymplecta (igpu_d3d11.hpp), que
// crean recursos por llamada y no verifican lo que devuelve la tarjeta.
#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "producto_entero.hpp"

namespace ng::piezas {

// El cerrojo de la tarjeta: mutex con nombre, el mismo protocolo que `ta/util.py::cerrojo_gpu` (0 = obtenido, 0x80 =
// abandonado, que también vale). Quien use la GPU lo toma mientras dure el trabajo.
struct CerrojoGpu {
    HANDLE h = nullptr;
    bool tomado = false;
    bool tomar(DWORD espera_ms = 30000) {
        soltar();
        h = CreateMutexW(nullptr, FALSE, L"Global\\gcq_gpu_lock");
        if (!h) return false;
        const DWORD r = WaitForSingleObject(h, espera_ms);
        tomado = r == WAIT_OBJECT_0 || r == WAIT_ABANDONED;
        if (!tomado) CloseHandle(h), h = nullptr;
        return tomado;
    }
    void soltar() {
        if (tomado) ReleaseMutex(h);
        if (h) CloseHandle(h);
        h = nullptr, tomado = false;
    }
    ~CerrojoGpu() { soltar(); }
};

class GpuD3D11 {
public:
    bool activa = false;  // el interruptor
    std::string error;
    struct Info {
        std::string nombre, saltados;
        unsigned fabricante = 0, dispositivo = 0, nivel = 0;
        uint64_t dedicada = 0, compartida = 0;
        int adaptadores = 0, memoria_unificada = -1, mapa_sin_copia = -1;  // −1 = el controlador no lo dice
    } info;

    GpuD3D11() = default;
    GpuD3D11(const GpuD3D11&) = delete;
    GpuD3D11& operator=(const GpuD3D11&) = delete;
    ~GpuD3D11() { apagar(); }

    bool encender() {
        apagar();
        info = Info{};
        IDXGIFactory1* fab = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fab)))) return falla("sin DXGI");
        IDXGIAdapter1* mejor = nullptr;
        DXGI_ADAPTER_DESC1 dm{};
        for (UINT i = 0;; ++i) {
            IDXGIAdapter1* a = nullptr;
            if (fab->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || !a) break;
            DXGI_ADAPTER_DESC1 d{};
            a->GetDesc1(&d);
            ++info.adaptadores;
            // sólo tarjetas de verdad: ni el rasterizador de Microsoft ni adaptadores virtuales (IddCx)
            const bool fisico = !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && (d.VendorId == 0x1002 || d.VendorId == 0x10DE || d.VendorId == 0x8086 || d.VendorId == 0x5143);
            if (fisico && (!mejor || d.DedicatedVideoMemory > dm.DedicatedVideoMemory)) {
                if (mejor) mejor->Release();
                mejor = a, dm = d;
            } else {
                info.saltados += estrecha(d.Description) + "; ";
                a->Release();
            }
        }
        fab->Release();
        if (!mejor) return falla("no hay ninguna tarjeta física (AMD, NVIDIA, Intel o Qualcomm)");
        const D3D_FEATURE_LEVEL niveles[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        D3D_FEATURE_LEVEL nv{};
        HRESULT hr = D3D11CreateDevice(mejor, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, niveles, 2, D3D11_SDK_VERSION, &dev_, &nv, &ctx_);
        if (hr == E_INVALIDARG) hr = D3D11CreateDevice(mejor, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, niveles + 1, 1, D3D11_SDK_VERSION, &dev_, &nv, &ctx_);
        mejor->Release();
        if (FAILED(hr)) return falla("D3D11CreateDevice", hr);
        info.nombre = estrecha(dm.Description), info.fabricante = dm.VendorId, info.dispositivo = dm.DeviceId, info.nivel = static_cast<unsigned>(nv);
        info.dedicada = dm.DedicatedVideoMemory, info.compartida = dm.SharedSystemMemory;
        {
            D3D11_FEATURE_DATA_D3D11_OPTIONS1 o1{};
            if (SUCCEEDED(dev_->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS1, &o1, sizeof o1))) info.mapa_sin_copia = o1.MapOnDefaultBuffers ? 1 : 0;
            D3D11_FEATURE_DATA_D3D11_OPTIONS2 o2{};
            if (SUCCEEDED(dev_->CheckFeatureSupport(D3D11_FEATURE_D3D11_OPTIONS2, &o2, sizeof o2))) info.memoria_unificada = o2.UnifiedMemoryArchitecture ? 1 : 0;
        }
        ID3DBlob *cod = nullptr, *err = nullptr;
        hr = D3DCompile(HLSL, std::strlen(HLSL), "producto_entero", nullptr, nullptr, "main", "cs_5_0", D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cod, &err);
        if (FAILED(hr)) {
            error = "el shader no compila: " + (err ? std::string(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize()) : std::string("?"));
            if (err) err->Release();
            apagar();
            return false;
        }
        if (err) err->Release();
        hr = dev_->CreateComputeShader(cod->GetBufferPointer(), cod->GetBufferSize(), nullptr, &cs_);
        cod->Release();
        if (FAILED(hr)) return falla("CreateComputeShader", hr);
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = 32, bd.Usage = D3D11_USAGE_DEFAULT, bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        if (FAILED(hr = dev_->CreateBuffer(&bd, nullptr, &cb_))) return falla("búfer de constantes", hr);
        activa = true, error.clear();
        return true;
    }

    void apagar() {
        for (auto& m : mats_) suelta(m.srv), suelta(m.cod);
        mats_.clear();
        suelta(sx_), suelta(bx_), suelta(us_), suelta(bs_), suelta(bst_), suelta(cb_), suelta(cs_), suelta(ctx_), suelta(dev_);
        cap_x_ = cap_s_ = 0, activa = false;
    }

    // deja la matriz residente en la tarjeta; devuelve su asa (≥ 0) o −1
    int subir(const MatrizQ4& M) {
        if (!activa) return -1;
        const uint64_t bytes = static_cast<uint64_t>(M.N) * (M.K / 2);
        if (M.N <= 0 || M.K <= 0 || M.K % 64 || bytes > (128ull << 20)) {
            error = "matriz no admitida (K múltiplo de 64 y ≤ 128 MB por recurso; trocear no está hecho)";
            return -1;
        }
        Mat m;
        m.N = M.N, m.K = M.K;
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = static_cast<UINT>(bytes), bd.Usage = D3D11_USAGE_IMMUTABLE, bd.BindFlags = D3D11_BIND_SHADER_RESOURCE, bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        D3D11_SUBRESOURCE_DATA sd{};
        sd.pSysMem = M.cod;
        HRESULT hr = dev_->CreateBuffer(&bd, &sd, &m.cod);
        if (FAILED(hr)) { caida("no se pudo subir la matriz", hr); return -1; }
        if (FAILED(hr = dev_->CreateShaderResourceView(m.cod, &vista_cruda(static_cast<UINT>(bytes / 4)), &m.srv))) {
            suelta(m.cod);
            caida("vista de la matriz", hr);
            return -1;
        }
        mats_.push_back(m);
        return static_cast<int>(mats_.size()) - 1;
    }

    // xq: T × K int16 → S: T × N × B int32 (exacto). false = no hay resultado (y `error` dice por qué): seguir por la CPU.
    bool producto(int asa, const int16_t* xq, int T, int32_t* S) {
        if (!activa) return false;
        if (asa < 0 || asa >= static_cast<int>(mats_.size()) || T <= 0) { error = "asa o T no válidos"; return false; }
        const Mat& m = mats_[static_cast<size_t>(asa)];
        const UINT B = static_cast<UINT>(m.K / 64);
        const uint64_t total = static_cast<uint64_t>(T) * static_cast<uint64_t>(m.N) * B, xbytes = static_cast<uint64_t>(T) * static_cast<uint64_t>(m.K) * 2;
        if (total > (1ull << 27) || total * 4 > (128ull << 20) || xbytes > (128ull << 20)) { error = "lote demasiado grande para un recurso (128 MB, 2^27 elementos)"; return false; }
        if (!asegurar(xbytes, total)) return false;
        D3D11_MAPPED_SUBRESOURCE mp{};
        HRESULT hr = ctx_->Map(bx_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mp);
        if (FAILED(hr)) return caida("Map de la entrada", hr);
        std::memcpy(mp.pData, xq, xbytes);
        ctx_->Unmap(bx_, 0);
        ID3D11ShaderResourceView* srv[2] = {m.srv, sx_};
        ctx_->CSSetShader(cs_, nullptr, 0);
        ctx_->CSSetShaderResources(0, 2, srv);
        ctx_->CSSetUnorderedAccessViews(0, 1, &us_, nullptr);
        ctx_->CSSetConstantBuffers(0, 1, &cb_);
        const uint64_t POR_DESPACHO = 65535ull * 64;  // 4,19 M hilos × 64 productos: unos pocos ms; muy lejos de los 2 s del TDR
        for (uint64_t base = 0; base < total; base += POR_DESPACHO) {
            const UINT p[8] = {static_cast<UINT>(m.N), static_cast<UINT>(m.K), B, static_cast<UINT>(T), static_cast<UINT>(base), static_cast<UINT>(total), 0, 0};
            ctx_->UpdateSubresource(cb_, 0, nullptr, p, 0, 0);
            ctx_->Dispatch(static_cast<UINT>((std::min(POR_DESPACHO, total - base) + 63) / 64), 1, 1);
        }
        ID3D11UnorderedAccessView* nulo = nullptr;
        ctx_->CSSetUnorderedAccessViews(0, 1, &nulo, nullptr);
        const D3D11_BOX caja = {0, 0, 0, static_cast<UINT>(total * 4), 1, 1};
        ctx_->CopySubresourceRegion(bst_, 0, 0, 0, 0, bs_, 0, &caja);
        if (FAILED(hr = ctx_->Map(bst_, 0, D3D11_MAP_READ, 0, &mp))) return caida("Map de la salida", hr);
        std::memcpy(S, mp.pData, total * 4);
        ctx_->Unmap(bst_, 0);
        if (FAILED(hr = dev_->GetDeviceRemovedReason())) return caida("la tarjeta se perdió durante el cálculo", hr);
        return true;
    }

private:
    struct Mat { ID3D11Buffer* cod = nullptr; ID3D11ShaderResourceView* srv = nullptr; int N = 0, K = 0; };
    ID3D11Device* dev_ = nullptr;
    ID3D11DeviceContext* ctx_ = nullptr;
    ID3D11ComputeShader* cs_ = nullptr;
    ID3D11Buffer *cb_ = nullptr, *bx_ = nullptr, *bs_ = nullptr, *bst_ = nullptr;
    ID3D11ShaderResourceView* sx_ = nullptr;
    ID3D11UnorderedAccessView* us_ = nullptr;
    uint64_t cap_x_ = 0, cap_s_ = 0;  // bytes de entrada y elementos de salida ya reservados (persistentes)
    std::vector<Mat> mats_;
    D3D11_SHADER_RESOURCE_VIEW_DESC vd_{};

    template <class X>
    static void suelta(X*& p) {
        if (p) p->Release(), p = nullptr;
    }
    static std::string estrecha(const wchar_t* w) {
        std::string s;
        for (; *w; ++w) s += *w < 128 ? static_cast<char>(*w) : '?';
        return s;
    }
    const D3D11_SHADER_RESOURCE_VIEW_DESC& vista_cruda(UINT palabras) {
        vd_ = D3D11_SHADER_RESOURCE_VIEW_DESC{};
        vd_.Format = DXGI_FORMAT_R32_TYPELESS, vd_.ViewDimension = D3D11_SRV_DIMENSION_BUFFEREX;
        vd_.BufferEx.FirstElement = 0, vd_.BufferEx.NumElements = palabras, vd_.BufferEx.Flags = D3D11_BUFFEREX_SRV_FLAG_RAW;
        return vd_;
    }
    bool falla(const char* que, HRESULT hr = S_OK) {
        char b[160];
        std::snprintf(b, sizeof b, "%s%s%08lx", que, FAILED(hr) ? ": 0x" : "", FAILED(hr) ? static_cast<unsigned long>(hr) : 0ul);
        error = FAILED(hr) ? b : que;
        apagar();
        return false;
    }
    bool caida(const char* que, HRESULT hr) {  // fallo en marcha: se apaga sola
        HRESULT motivo = dev_ ? dev_->GetDeviceRemovedReason() : S_OK;
        char b[200];
        std::snprintf(b, sizeof b, "%s: 0x%08lx (motivo del dispositivo 0x%08lx); la GPU se apaga", que, static_cast<unsigned long>(hr), static_cast<unsigned long>(motivo));
        apagar();
        error = b;
        return false;
    }
    // búferes de entrada y salida persistentes: sólo se recrean si hace falta más sitio
    bool asegurar(uint64_t xbytes, uint64_t total) {
        HRESULT hr = S_OK;
        if (xbytes > cap_x_) {
            suelta(sx_), suelta(bx_);
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = static_cast<UINT>(xbytes), bd.Usage = D3D11_USAGE_DYNAMIC, bd.BindFlags = D3D11_BIND_SHADER_RESOURCE, bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            if (FAILED(hr = dev_->CreateBuffer(&bd, nullptr, &bx_))) return caida("búfer de entrada", hr);
            if (FAILED(hr = dev_->CreateShaderResourceView(bx_, &vista_cruda(static_cast<UINT>(xbytes / 4)), &sx_))) return caida("vista de la entrada", hr);
            cap_x_ = xbytes;
        }
        if (total > cap_s_) {
            suelta(us_), suelta(bs_), suelta(bst_);
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = static_cast<UINT>(total * 4), bd.Usage = D3D11_USAGE_DEFAULT, bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            if (FAILED(hr = dev_->CreateBuffer(&bd, nullptr, &bs_))) return caida("búfer de salida", hr);
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_R32_SINT, ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER, ud.Buffer.FirstElement = 0, ud.Buffer.NumElements = static_cast<UINT>(total);
            if (FAILED(hr = dev_->CreateUnorderedAccessView(bs_, &ud, &us_))) return caida("vista de la salida", hr);
            D3D11_BUFFER_DESC st{};
            st.ByteWidth = static_cast<UINT>(total * 4), st.Usage = D3D11_USAGE_STAGING, st.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            if (FAILED(hr = dev_->CreateBuffer(&st, nullptr, &bst_))) return caida("búfer de lectura", hr);
            cap_s_ = total;
        }
        return true;
    }

    // Un hilo por (t, n, k). Códigos: el byte i del bloque lleva el elemento i (nibble bajo) y el i+32 (alto), como c + 8.
    // Todo en enteros de 32 bits: |acc| ≤ 64·8·32767 < 2²⁵, sin desbordar.
    static constexpr const char* HLSL = R"(
ByteAddressBuffer Cod : register(t0);
ByteAddressBuffer Xq  : register(t1);
RWBuffer<int>     S   : register(u0);
cbuffer P : register(b0) { uint N; uint K; uint B; uint T; uint base; uint total; uint r0; uint r1; };
int s16lo(uint v) { return ((int)(v << 16)) >> 16; }
int s16hi(uint v) { return ((int)v) >> 16; }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = base + id.x;
    if (i >= total) return;
    uint k = i % B;
    uint n = (i / B) % N;
    uint t = i / (B * N);
    uint pc = n * (K >> 1) + 32u * k;
    uint px = (t * K + 64u * k) * 2u;
    int acc = 0;
    for (uint w = 0u; w < 8u; ++w) {
        uint cw = Cod.Load(pc + 4u * w);
        uint a0 = Xq.Load(px + 8u * w);
        uint a1 = Xq.Load(px + 8u * w + 4u);
        uint b0 = Xq.Load(px + 64u + 8u * w);
        uint b1 = Xq.Load(px + 64u + 8u * w + 4u);
        acc += ((int)( cw         & 15u) - 8) * s16lo(a0) + ((int)((cw >>  4) & 15u) - 8) * s16lo(b0);
        acc += ((int)((cw >>  8)  & 15u) - 8) * s16hi(a0) + ((int)((cw >> 12) & 15u) - 8) * s16hi(b0);
        acc += ((int)((cw >> 16)  & 15u) - 8) * s16lo(a1) + ((int)((cw >> 20) & 15u) - 8) * s16lo(b1);
        acc += ((int)((cw >> 24)  & 15u) - 8) * s16hi(a1) + ((int)( cw >> 28        ) - 8) * s16hi(b1);
    }
    S[i] = acc;
}
)";
};

}  // namespace ng::piezas
#endif  // _WIN32
