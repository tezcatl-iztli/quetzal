// Nex Gen (Claude) — piezas/gpu_flotante.hpp  (pieza desacoplable, con interruptor; docs/97)
// El mismo contrato entero de piezas/producto_entero.hpp, calculado en la tubería de COMA FLOTANTE de la GPU y con tejas
// que reutilizan los pesos entre tokens. Mismo estilo que piezas/gpu_d3d11.hpp (docs/73): `activa` apagada por defecto,
// apagada no crea dispositivo, se apaga SOLA ante un fallo en marcha (y entonces devuelve false: seguir por la CPU),
// recursos persistentes, adaptador físico por fabricante, cerrojo Global\gcq_gpu_lock (CerrojoGpu, de gpu_d3d11.hpp).
//
// 1. Enteros exactos en float. Cada producto c·xq cumple |c·xq| ≤ 8·32768 = 2¹⁸ y cualquier suma parcial de los 64 de un
//    bloque cumple |·| ≤ 64·2¹⁸ = 2²⁴: todo entero de ese tamaño es representable en fp32, así que mad/add en float dan
//    el valor EXACTO sea cual sea el orden, se fundan o no (las reglas de D3D11 sólo dejan libertad en el redondeo, y
//    aquí no hay nada que redondear). Al final se pasa a int: los MISMOS bits que producto_ref, y el certificado
//    (CertificadoProducto) sirve igual. Motivo: en RDNA2 el producto int32 va a un cuarto de ritmo y el float a ritmo pleno.
// 2. Tejas. Un grupo de 64 hilos lleva 64·R filas y TT tokens; recorre los bloques k: carga en memoria compartida los TT
//    trozos de x del bloque (ya en float, convertidos una vez por grupo) y cada hilo aplica los pesos de sus R filas
//    (en registros) a los TT tokens. Los pesos se leen una vez por cada TT tokens (antes: una vez por token).
//    En la tarjeta los códigos se guardan en orden [k][n][32 bytes] (traspuestos al subir) para que las lecturas de un
//    frente de onda sean seguidas. La matriz de la CPU no se toca.
// 3. producto_y(): además aplica el epílogo en la GPU, y[t][n] = Σ_k float(S)·(e[n][k]·fx[t][k]) (mad, en orden de k).
//    Se leen T×N floats en vez de T×N×B enteros. NO da los mismos bits que epilogo() (mad fundido o no según el
//    controlador) y su salida NO se puede certificar con el certificado modular (es float): es una opción aparte.
// Límites: matriz ≤ 128 MB por recurso; la salida se trocea por tokens (≤ 64 MB por trozo); cada Dispatch ≤ 2³⁰
// productos (decenas de ms: muy lejos de los 2 s del TDR). Cada sombreador se compila al primer uso (fxc: 0,4–15 s
// según la teja; desenrollar también el bucle de las 8 palabras llevaba a 80 s o más: por eso ese bucle no se desenrolla).
// Medido en docs/97 (Radeon 610M, con el motor del LLM en marcha): exacta, pero sólo empata o gana por poco con el
// epílogo en la GPU y T ≥ 128 en matrices grandes; el camino verificado pierde siempre. Queda APAGADA.
#pragma once
#ifdef _WIN32
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "gpu_d3d11.hpp"  // CerrojoGpu, GpuD3D11::Info, MatrizQ4 (producto_entero.hpp)

namespace ng::piezas {

class GpuFlotante {
public:
    bool activa = false;  // el interruptor
    std::string error;
    GpuD3D11::Info info;
    struct Teja {
        int R, TT;  // filas por hilo, tokens por grupo (64·R filas × TT tokens por grupo)
        const char* nombre;
    };
    static constexpr int NTEJAS = 6;
    static constexpr Teja TEJAS[NTEJAS] = {{4, 1, "R4xT1"}, {4, 4, "R4xT4"}, {4, 8, "R4xT8"}, {2, 16, "R2xT16"}, {1, 32, "R1xT32"}, {2, 32, "R2xT32"}};
    int teja = -1;  // −1: automática según T (elegir()); 0…NTEJAS−1: fija
    struct Tiempos {
        double subir = 0, calculo = 0, leer = 0;  // segundos: copiar x (y fx) a la tarjeta; Dispatch hasta terminar; copiar y leer la salida
        double total() const { return subir + calculo + leer; }
    };

    GpuFlotante() = default;
    GpuFlotante(const GpuFlotante&) = delete;
    GpuFlotante& operator=(const GpuFlotante&) = delete;
    ~GpuFlotante() { apagar(); }

    // la teja que se usa con T tokens si `teja` es −1. De las medidas de docs/97 (resultados/docs97_gpu_flotante.txt):
    // con T ≥ 32, R4xT8, R2xT16 y R2xT32 quedan a menos de un 15 % entre sí; R1xT32 y R4xT1 pierden siempre.
    static int elegir(int T) {
        if (T <= 1) return 0;   // R4xT1
        if (T <= 4) return 1;   // R4xT4
        if (T <= 16) return 2;  // R4xT8
        return 3;               // R2xT16
    }

    bool encender() {
        apagar();
        info = GpuD3D11::Info{};
        IDXGIFactory1* fab = nullptr;
        if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&fab)))) return falla("sin DXGI");
        IDXGIAdapter1* mejor = nullptr;
        DXGI_ADAPTER_DESC1 dm{};
        for (UINT i = 0;; ++i) {  // como gpu_d3d11.hpp: sólo tarjetas de verdad (ni el rasterizador ni IddCx)
            IDXGIAdapter1* a = nullptr;
            if (fab->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || !a) break;
            DXGI_ADAPTER_DESC1 d{};
            a->GetDesc1(&d);
            ++info.adaptadores;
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
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = 32, bd.Usage = D3D11_USAGE_DEFAULT, bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
        if (FAILED(hr = dev_->CreateBuffer(&bd, nullptr, &cb_))) return falla("búfer de constantes", hr);
        D3D11_QUERY_DESC qd{};
        qd.Query = D3D11_QUERY_EVENT;
        if (FAILED(hr = dev_->CreateQuery(&qd, &fin_))) return falla("consulta de fin", hr);
        activa = true, error.clear();
        if (!sombreador(false, 0)) return false;  // que el compilador de sombreadores funcione ya al encender
        return true;
    }

    void apagar() {
        for (auto& m : mats_) suelta(m.srv), suelta(m.cod), suelta(m.esrv), suelta(m.esc);
        mats_.clear();
        for (auto& f : cs_)
            for (auto& c : f) suelta(c);
        suelta(sx_), suelta(bx_), suelta(sf_), suelta(bf_), suelta(us_), suelta(bs_), suelta(bst_), suelta(fin_), suelta(cb_), suelta(ctx_), suelta(dev_);
        cap_x_ = cap_f_ = cap_s_ = 0, activa = false;
    }

    // deja la matriz residente en la tarjeta (traspuesta a [k][n]); e (N × B escalas, opcional) sólo hace falta para
    // producto_y(). Devuelve su asa (≥ 0) o −1.
    int subir(const MatrizQ4& M, const float* e = nullptr) {
        if (!activa) return -1;
        const uint64_t bytes = static_cast<uint64_t>(M.N) * (M.K / 2);
        if (M.N <= 0 || M.K <= 0 || M.K % 64 || bytes > (128ull << 20)) {
            error = "matriz no admitida (K múltiplo de 64 y ≤ 128 MB por recurso)";
            return -1;
        }
        const int B = M.B();
        std::vector<uint8_t> tr(static_cast<size_t>(bytes));
        for (int n = 0; n < M.N; ++n)
            for (int k = 0; k < B; ++k) std::memcpy(&tr[(static_cast<size_t>(k) * M.N + n) * 32], M.cod + static_cast<size_t>(n) * (M.K / 2) + 32 * k, 32);
        Mat m;
        m.N = M.N, m.K = M.K;
        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = static_cast<UINT>(bytes), bd.Usage = D3D11_USAGE_IMMUTABLE, bd.BindFlags = D3D11_BIND_SHADER_RESOURCE, bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        D3D11_SUBRESOURCE_DATA sd{};
        sd.pSysMem = tr.data();
        HRESULT hr = dev_->CreateBuffer(&bd, &sd, &m.cod);
        if (FAILED(hr)) { caida("no se pudo subir la matriz", hr); return -1; }
        if (FAILED(hr = dev_->CreateShaderResourceView(m.cod, &vista_cruda(static_cast<UINT>(bytes / 4)), &m.srv))) {
            suelta(m.cod);
            caida("vista de la matriz", hr);
            return -1;
        }
        if (e) {
            std::vector<float> et(static_cast<size_t>(M.N) * B);
            for (int n = 0; n < M.N; ++n)
                for (int k = 0; k < B; ++k) et[static_cast<size_t>(k) * M.N + n] = e[static_cast<size_t>(n) * B + k];
            D3D11_BUFFER_DESC be{};
            be.ByteWidth = static_cast<UINT>(et.size() * 4), be.Usage = D3D11_USAGE_IMMUTABLE, be.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            sd.pSysMem = et.data();
            if (FAILED(hr = dev_->CreateBuffer(&be, &sd, &m.esc)) || FAILED(hr = dev_->CreateShaderResourceView(m.esc, &vista_float(static_cast<UINT>(et.size())), &m.esrv))) {
                suelta(m.esrv), suelta(m.esc), suelta(m.srv), suelta(m.cod);
                caida("escalas de la matriz", hr);
                return -1;
            }
        }
        mats_.push_back(m);
        return static_cast<int>(mats_.size()) - 1;
    }

    // EL CONTRATO: xq T × K int16 → S T × N × B int32, exacto (los mismos bits que producto_ref). false = no hay
    // resultado (`error` dice por qué): seguir por la CPU. tm (opcional) recibe el reparto del tiempo.
    bool producto(int asa, const int16_t* xq, int T, int32_t* S, Tiempos* tm = nullptr) { return ejecutar(asa, xq, nullptr, T, S, false, tm); }
    // con el epílogo en la GPU: Y T × N float. NO son los mismos bits que epilogo() y no hay certificado para esto.
    bool producto_y(int asa, const int16_t* xq, const float* fx, int T, float* Y, Tiempos* tm = nullptr) { return ejecutar(asa, xq, fx, T, Y, true, tm); }

private:
    struct Mat {
        ID3D11Buffer *cod = nullptr, *esc = nullptr;
        ID3D11ShaderResourceView *srv = nullptr, *esrv = nullptr;
        int N = 0, K = 0;
    };
    ID3D11Device* dev_ = nullptr;
    ID3D11DeviceContext* ctx_ = nullptr;
    ID3D11ComputeShader* cs_[2][NTEJAS] = {};
    ID3D11Buffer *cb_ = nullptr, *bx_ = nullptr, *bf_ = nullptr, *bs_ = nullptr, *bst_ = nullptr;
    ID3D11ShaderResourceView *sx_ = nullptr, *sf_ = nullptr;
    ID3D11UnorderedAccessView* us_ = nullptr;
    ID3D11Query* fin_ = nullptr;
    uint64_t cap_x_ = 0, cap_f_ = 0, cap_s_ = 0;  // bytes ya reservados (persistentes)
    std::vector<Mat> mats_;
    D3D11_SHADER_RESOURCE_VIEW_DESC vd_{};

    static double ahora() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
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
    const D3D11_SHADER_RESOURCE_VIEW_DESC& vista_float(UINT n) {
        vd_ = D3D11_SHADER_RESOURCE_VIEW_DESC{};
        vd_.Format = DXGI_FORMAT_R32_FLOAT, vd_.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        vd_.Buffer.FirstElement = 0, vd_.Buffer.NumElements = n;
        return vd_;
    }
    bool falla(const char* que, HRESULT hr = S_OK) {
        char b[160];
        std::snprintf(b, sizeof b, "%s%s%08lx", que, FAILED(hr) ? ": 0x" : "", FAILED(hr) ? static_cast<unsigned long>(hr) : 0ul);
        apagar();
        error = FAILED(hr) ? b : que;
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
    // compila (una vez, al primer uso) el sombreador de esa teja; epi: con epílogo
    bool sombreador(bool epi, int j) {
        ID3D11ComputeShader*& cs = cs_[epi ? 1 : 0][j];
        if (cs) return true;
        char r[8], tt[8];
        std::snprintf(r, sizeof r, "%d", TEJAS[j].R), std::snprintf(tt, sizeof tt, "%d", TEJAS[j].TT);
        const D3D_SHADER_MACRO mac[] = {{"R", r}, {"TT", tt}, {"EPI", epi ? "1" : "0"}, {nullptr, nullptr}};
        ID3DBlob *cod = nullptr, *err = nullptr;
        HRESULT hr = D3DCompile(HLSL, std::strlen(HLSL), "gpu_flotante", mac, nullptr, "main", "cs_5_0", D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cod, &err);
        if (FAILED(hr)) {
            const std::string m = "el sombreador no compila: " + (err ? std::string(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize()) : std::string("?"));
            if (err) err->Release();
            apagar();
            error = m;
            return false;
        }
        if (err) err->Release();
        hr = dev_->CreateComputeShader(cod->GetBufferPointer(), cod->GetBufferSize(), nullptr, &cs);
        cod->Release();
        if (FAILED(hr)) return caida("CreateComputeShader", hr);
        return true;
    }
    // búferes persistentes: sólo se recrean si hace falta más sitio
    bool asegurar(uint64_t xbytes, uint64_t fbytes, uint64_t sbytes) {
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
        if (fbytes > cap_f_) {
            suelta(sf_), suelta(bf_);
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = static_cast<UINT>(fbytes), bd.Usage = D3D11_USAGE_DYNAMIC, bd.BindFlags = D3D11_BIND_SHADER_RESOURCE, bd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
            if (FAILED(hr = dev_->CreateBuffer(&bd, nullptr, &bf_))) return caida("búfer de fx", hr);
            if (FAILED(hr = dev_->CreateShaderResourceView(bf_, &vista_float(static_cast<UINT>(fbytes / 4)), &sf_))) return caida("vista de fx", hr);
            cap_f_ = fbytes;
        }
        if (sbytes > cap_s_) {
            suelta(us_), suelta(bs_), suelta(bst_);
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = static_cast<UINT>(sbytes), bd.Usage = D3D11_USAGE_DEFAULT, bd.BindFlags = D3D11_BIND_UNORDERED_ACCESS, bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            if (FAILED(hr = dev_->CreateBuffer(&bd, nullptr, &bs_))) return caida("búfer de salida", hr);
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = DXGI_FORMAT_R32_TYPELESS, ud.ViewDimension = D3D11_UAV_DIMENSION_BUFFER, ud.Buffer.FirstElement = 0, ud.Buffer.NumElements = static_cast<UINT>(sbytes / 4);
            ud.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
            if (FAILED(hr = dev_->CreateUnorderedAccessView(bs_, &ud, &us_))) return caida("vista de la salida", hr);
            D3D11_BUFFER_DESC st{};
            st.ByteWidth = static_cast<UINT>(sbytes), st.Usage = D3D11_USAGE_STAGING, st.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            if (FAILED(hr = dev_->CreateBuffer(&st, nullptr, &bst_))) return caida("búfer de lectura", hr);
            cap_s_ = sbytes;
        }
        return true;
    }

    bool ejecutar(int asa, const int16_t* xq, const float* fx, int T, void* sal, bool epi, Tiempos* tm) {
        if (tm) *tm = Tiempos{};
        if (!activa) return false;
        if (asa < 0 || asa >= static_cast<int>(mats_.size()) || T <= 0) { error = "asa o T no válidos"; return false; }
        const Mat& m = mats_[static_cast<size_t>(asa)];
        if (epi && (!m.esrv || !fx)) { error = "producto_y necesita las escalas al subir la matriz y fx"; return false; }
        const int j = teja >= 0 && teja < NTEJAS ? teja : elegir(T);
        if (!sombreador(epi, j)) return false;
        const int R = TEJAS[j].R, TT = TEJAS[j].TT, B = m.K / 64;
        const uint64_t por_token = epi ? static_cast<uint64_t>(m.N) * 4 : static_cast<uint64_t>(m.N) * B * 4;  // bytes de salida por token
        if (por_token > (64ull << 20)) { error = "la salida de un token no cabe en 64 MB"; return false; }
        uint64_t Tc = std::max<uint64_t>(1, (64ull << 20) / por_token);
        if (Tc >= static_cast<uint64_t>(TT)) Tc -= Tc % TT;
        Tc = std::min<uint64_t>(Tc, static_cast<uint64_t>(T));
        const UINT gx = static_cast<UINT>((m.N + 64 * R - 1) / (64 * R));
        const uint64_t mac_grupo_y = static_cast<uint64_t>(gx) * 64 * R * TT * m.K;  // productos por fila de grupos
        const UINT gy_max = static_cast<UINT>(std::max<uint64_t>(1, (1ull << 30) / mac_grupo_y));
        double a = ahora();
        for (uint64_t t0 = 0; t0 < static_cast<uint64_t>(T); t0 += Tc) {
            const uint64_t tc = std::min<uint64_t>(Tc, static_cast<uint64_t>(T) - t0);
            const uint64_t xbytes = tc * m.K * 2, fbytes = epi ? tc * B * 4 : 4, sbytes = tc * por_token;
            if (!asegurar(xbytes, fbytes, sbytes)) return false;
            D3D11_MAPPED_SUBRESOURCE mp{};
            HRESULT hr = ctx_->Map(bx_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mp);
            if (FAILED(hr)) return caida("Map de la entrada", hr);
            std::memcpy(mp.pData, xq + t0 * m.K, xbytes);
            ctx_->Unmap(bx_, 0);
            if (epi) {
                if (FAILED(hr = ctx_->Map(bf_, 0, D3D11_MAP_WRITE_DISCARD, 0, &mp))) return caida("Map de fx", hr);
                std::memcpy(mp.pData, fx + t0 * B, fbytes);
                ctx_->Unmap(bf_, 0);
            }
            double b = ahora();
            if (tm) tm->subir += b - a;
            a = b;
            ID3D11ShaderResourceView* srv[4] = {m.srv, sx_, epi ? m.esrv : nullptr, epi ? sf_ : nullptr};
            ctx_->CSSetShader(cs_[epi ? 1 : 0][j], nullptr, 0);
            ctx_->CSSetShaderResources(0, 4, srv);
            ctx_->CSSetUnorderedAccessViews(0, 1, &us_, nullptr);
            ctx_->CSSetConstantBuffers(0, 1, &cb_);
            const UINT gy_total = static_cast<UINT>((tc + TT - 1) / TT);
            for (UINT g0 = 0; g0 < gy_total; g0 += gy_max) {
                const UINT p[8] = {static_cast<UINT>(m.N), static_cast<UINT>(m.K), static_cast<UINT>(B), static_cast<UINT>(tc), g0, 0, 0, 0};
                ctx_->UpdateSubresource(cb_, 0, nullptr, p, 0, 0);
                ctx_->Dispatch(gx, std::min(gy_max, gy_total - g0), 1);
            }
            ID3D11UnorderedAccessView* nulo = nullptr;
            ctx_->CSSetUnorderedAccessViews(0, 1, &nulo, nullptr);
            ID3D11ShaderResourceView* nulos[4] = {};
            ctx_->CSSetShaderResources(0, 4, nulos);
            ctx_->End(fin_);
            BOOL hecho = FALSE;
            const double limite = ahora() + 10.0;
            while ((hr = ctx_->GetData(fin_, &hecho, sizeof hecho, 0)) == S_FALSE) {
                if (ahora() > limite) return caida("la tarjeta no termina (10 s)", E_FAIL);
                YieldProcessor();
            }
            if (FAILED(hr)) return caida("esperando a la tarjeta", hr);
            b = ahora();
            if (tm) tm->calculo += b - a;
            a = b;
            const D3D11_BOX caja = {0, 0, 0, static_cast<UINT>(sbytes), 1, 1};
            ctx_->CopySubresourceRegion(bst_, 0, 0, 0, 0, bs_, 0, &caja);
            if (FAILED(hr = ctx_->Map(bst_, 0, D3D11_MAP_READ, 0, &mp))) return caida("Map de la salida", hr);
            std::memcpy(static_cast<uint8_t*>(sal) + t0 * por_token, mp.pData, sbytes);
            ctx_->Unmap(bst_, 0);
            if (FAILED(hr = dev_->GetDeviceRemovedReason())) return caida("la tarjeta se perdió durante el cálculo", hr);
            b = ahora();
            if (tm) tm->leer += b - a;
            a = b;
        }
        return true;
    }

    // Sombreador (macros R, TT, EPI). Grupo de 64 hilos: filas g.x·64R + l + 64r (r < R), tokens (gbase + g.y)·TT + t.
    // Códigos en la tarjeta: [k][n][8 palabras]; la palabra w lleva los elementos 4w…4w+3 (nibbles bajos) y
    // 4w+32…4w+35 (altos), como c + 8. x en memoria compartida como float4: xs[t·16 + q] = elementos 4q…4q+3.
    // Todas las sumas de un bloque son enteros de |·| ≤ 2²⁴: exactos en fp32 (ver arriba).
    static constexpr const char* HLSL = R"(
ByteAddressBuffer   Cod : register(t0);
ByteAddressBuffer   Xq  : register(t1);
Buffer<float>       Et  : register(t2);
Buffer<float>       Fx  : register(t3);
RWByteAddressBuffer Sal : register(u0);
cbuffer P : register(b0) { uint N; uint K; uint B; uint T; uint gbase; uint p0; uint p1; uint p2; };
groupshared float4 xs[TT * 16];
#if EPI
groupshared float fs[TT];
#endif
float s16lo(uint v) { return (float)(((int)(v << 16)) >> 16); }
float s16hi(uint v) { return (float)(((int)v) >> 16); }
#define NP ((TT * 16 + 63) / 64)
// Carga adelantada: los x, los códigos (y en EPI las escalas) del bloque k + 1 se piden ANTES de calcular el bloque k,
// para que la espera de la memoria quede tapada por el cálculo.
[numthreads(64, 1, 1)]
void main(uint3 g : SV_GroupID, uint l : SV_GroupIndex) {
    const uint t0 = (gbase + g.y) * TT;
    const uint nb = g.x * (64u * R) + l;
    uint ad[R];
    [unroll] for (uint r = 0; r < R; ++r) ad[r] = min(nb + 64u * r, N - 1u) * 32u;
    float acc[R * TT];
    uint2 px[NP];
    uint4 pc[2 * R];
#if EPI
    float y[R * TT];
    [unroll] for (uint i0 = 0; i0 < R * TT; ++i0) y[i0] = 0.0f;
    float pf = 0.0f;
    float pe[R];
#endif
    // bloque 0
    [unroll] for (uint p = 0; p < NP; ++p) {
        const uint i = l + 64u * p, tt = t0 + (i >> 4);
        px[p] = uint2(0u, 0u);
        if (i < TT * 16u && tt < T) px[p] = Xq.Load2(tt * K * 2u + 8u * (i & 15u));
    }
    [unroll] for (uint r1 = 0; r1 < R; ++r1) { pc[2 * r1] = Cod.Load4(ad[r1]); pc[2 * r1 + 1] = Cod.Load4(ad[r1] + 16u); }
#if EPI
    if (l < TT && t0 + l < T) pf = Fx[(t0 + l) * B];
    [unroll] for (uint r6 = 0; r6 < R; ++r6) pe[r6] = Et[ad[r6] >> 5];
#endif
    for (uint k = 0; k < B; ++k) {
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint p2 = 0; p2 < NP; ++p2) {
            const uint i = l + 64u * p2;
            if (i < TT * 16u) xs[i] = float4(s16lo(px[p2].x), s16hi(px[p2].x), s16lo(px[p2].y), s16hi(px[p2].y));
        }
        uint4 c[2 * R];
        [unroll] for (uint r7 = 0; r7 < 2 * R; ++r7) c[r7] = pc[r7];
#if EPI
        if (l < TT) fs[l] = pf;
        float e[R];
        [unroll] for (uint r8 = 0; r8 < R; ++r8) e[r8] = pe[r8];
#endif
        GroupMemoryBarrierWithGroupSync();
        if (k + 1u < B) {
            const uint k1 = k + 1u;
            [unroll] for (uint p3 = 0; p3 < NP; ++p3) {
                const uint i = l + 64u * p3, tt = t0 + (i >> 4);
                if (i < TT * 16u && tt < T) px[p3] = Xq.Load2(tt * K * 2u + 128u * k1 + 8u * (i & 15u));
            }
            [unroll] for (uint r9 = 0; r9 < R; ++r9) {
                const uint a = k1 * N * 32u + ad[r9];
                pc[2 * r9] = Cod.Load4(a);
                pc[2 * r9 + 1] = Cod.Load4(a + 16u);
            }
#if EPI
            if (l < TT && t0 + l < T) pf = Fx[(t0 + l) * B + k1];
            [unroll] for (uint r10 = 0; r10 < R; ++r10) pe[r10] = Et[k1 * N + (ad[r10] >> 5)];
#endif
        }
        [unroll] for (uint i1 = 0; i1 < R * TT; ++i1) acc[i1] = 0.0f;
        [loop] for (uint w = 0; w < 8; ++w) {
            float4 lo[R], hi[R];
            [unroll] for (uint r2 = 0; r2 < R; ++r2) {
                const uint cw = c[2 * r2].x;  // la palabra w: los códigos van rodando (índices constantes, sin memoria indexada)
                c[2 * r2] = uint4(c[2 * r2].yzw, c[2 * r2 + 1].x);
                c[2 * r2 + 1] = uint4(c[2 * r2 + 1].yzw, 0u);
                lo[r2] = float4(uint4(cw & 15u, (cw >> 8) & 15u, (cw >> 16) & 15u, (cw >> 24) & 15u)) - 8.0f;
                hi[r2] = float4(uint4((cw >> 4) & 15u, (cw >> 12) & 15u, (cw >> 20) & 15u, cw >> 28)) - 8.0f;
            }
            [unroll] for (uint t = 0; t < TT; ++t) {
                const float4 a = xs[t * 16 + w], b = xs[t * 16 + 8 + w];
                [unroll] for (uint r3 = 0; r3 < R; ++r3) {
                    float s = acc[r3 * TT + t];
                    s = mad(lo[r3].x, a.x, s); s = mad(lo[r3].y, a.y, s); s = mad(lo[r3].z, a.z, s); s = mad(lo[r3].w, a.w, s);
                    s = mad(hi[r3].x, b.x, s); s = mad(hi[r3].y, b.y, s); s = mad(hi[r3].z, b.z, s); s = mad(hi[r3].w, b.w, s);
                    acc[r3 * TT + t] = s;
                }
            }
        }
        [unroll] for (uint r4 = 0; r4 < R; ++r4) {
            const uint n = nb + 64u * r4;
#if EPI
            [unroll] for (uint t2 = 0; t2 < TT; ++t2) y[r4 * TT + t2] = mad(acc[r4 * TT + t2], e[r4] * fs[t2], y[r4 * TT + t2]);
#else
            if (n < N) {
                [unroll] for (uint t2 = 0; t2 < TT; ++t2)
                    if (t0 + t2 < T) Sal.Store((((t0 + t2) * N + n) * B + k) * 4u, asuint((int)acc[r4 * TT + t2]));
            }
#endif
        }
    }
#if EPI
    [unroll] for (uint r5 = 0; r5 < R; ++r5) {
        const uint n = nb + 64u * r5;
        if (n < N) {
            [unroll] for (uint t3 = 0; t3 < TT; ++t3)
                if (t0 + t3 < T) Sal.Store(((t0 + t3) * N + n) * 4u, asuint(y[r5 * TT + t3]));
        }
    }
#endif
}
)";
};

}  // namespace ng::piezas
#else  // docs/116: fuera de Windows no hay D3D11; la pieza existe pero no se enciende nunca y el motor sigue con la CPU
#include <cstdint>
#include <string>

#include "producto_entero.hpp"  // MatrizQ4

namespace ng::piezas {
struct CerrojoGpu {
    bool tomar(unsigned = 30000) { return false; }
};
class GpuFlotante {
public:
    bool activa = false;
    std::string error = "la vía de GPU (D3D11) sólo existe en Windows";
    struct Info { std::string nombre; } info;
    bool encender() { return false; }
    void apagar() { activa = false; }
    int subir(const MatrizQ4&, const float*) { return -1; }
    bool producto_y(int, const int16_t*, const float*, int, float*) { return false; }
};
}  // namespace ng::piezas
#endif  // _WIN32
