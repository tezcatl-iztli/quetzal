// piezas/dx_carga.hpp — DirectX a demanda (docs/130)
// El motor enlazaba d3d11, dxgi y d3dcompiler_47: en un Windows sin alguna de ellas no arrancaba NADA, aunque la GPU
// estuviera apagada. Aquí se cargan (sólo de System32) cuando se enciende la tarjeta; si faltan, se sigue con la CPU.
#pragma once
#ifdef _WIN32
#include <windows.h>

#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>

namespace ng::piezas::dx {

template <class F>
inline F funcion(const wchar_t* dll, const char* nombre) {
    HMODULE m = LoadLibraryExW(dll, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return m ? reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(m, nombre))) : nullptr;
}
inline HRESULT fabrica(REFIID id, void** f) {
    static const auto g = funcion<HRESULT(WINAPI*)(REFIID, void**)>(L"dxgi.dll", "CreateDXGIFactory1");
    return g ? g(id, f) : E_NOINTERFACE;
}
inline HRESULT dispositivo(IDXGIAdapter* a, D3D_DRIVER_TYPE t, HMODULE s, UINT op, const D3D_FEATURE_LEVEL* n, UINT nn, UINT v, ID3D11Device** d, D3D_FEATURE_LEVEL* hay, ID3D11DeviceContext** c) {
    static const auto g = funcion<PFN_D3D11_CREATE_DEVICE>(L"d3d11.dll", "D3D11CreateDevice");
    return g ? g(a, t, s, op, n, nn, v, d, hay, c) : E_NOINTERFACE;
}
inline HRESULT compilar(LPCVOID p, SIZE_T n, LPCSTR nombre, const D3D_SHADER_MACRO* m, ID3DInclude* i, LPCSTR entrada, LPCSTR perfil, UINT o1, UINT o2, ID3DBlob** c, ID3DBlob** e) {
    static const auto g = funcion<pD3DCompile>(L"d3dcompiler_47.dll", "D3DCompile");
    return g ? g(p, n, nombre, m, i, entrada, perfil, o1, o2, c, e) : E_NOINTERFACE;
}
// Map de lectura con límite: si la tarjeta no acaba en 10 s, se da por caída y sigue el procesador
inline HRESULT leer(ID3D11DeviceContext* c, ID3D11Resource* b, D3D11_MAPPED_SUBRESOURCE* m) {
    const ULONGLONG t0 = GetTickCount64();
    for (;;) {
        const HRESULT hr = c->Map(b, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, m);
        if (hr != DXGI_ERROR_WAS_STILL_DRAWING) return hr;
        if (GetTickCount64() - t0 > 10000) return hr;
        SwitchToThread();
    }
}

}  // namespace ng::piezas::dx
#endif
