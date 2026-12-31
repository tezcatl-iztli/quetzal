// Nex Gen (Claude) — herramientas/conectores/web.cpp  (docs/94 C1: conector de ejemplo CON red)
// Lee una página por HTTPS (sólo GET) de uno de los dominios que declara su manifiesto («red» de conector.json, que el
// programa lee de su propia carpeta) y devuelve su texto sin etiquetas. No sigue redirecciones: si la página manda a
// otro sitio, lo dice y no va. Hasta 2 MB de descarga y 8000 bytes de texto devuelto.
//   leer(dominio, ruta) — dominio: uno de los declarados (lista cerrada); ruta: «/wiki/Quetzal»
// La caja (AppContainer con internetClient) le deja salir a Internet; la lista de dominios la imponen este programa y la
// interfaz (el argumento es una lista cerrada), no Windows (docs/94 §2, límite).
// Compilar: g++ -std=c++20 -O2 -static herramientas/conectores/web.cpp -o build/conectores/web.exe -lwinhttp
#include <windows.h>
#include <winhttp.h>

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "mcp_servidor.hpp"

static std::wstring ancho(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}
static std::string estrecho(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}
static std::vector<std::string> dominios() {
    std::ifstream f("conector.json", std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    ng::json::Valor v;
    std::vector<std::string> r;
    if (ng::json::leer(ss.str(), v) && v.es_objeto())
        if (const auto* x = v["red"]; x && x->es_lista())
            for (const auto& d : x->lista)
                if (d.es_cadena()) r.push_back(d.texto);
    return r;
}

// GET https://dominio/ruta → cuerpo (o error)
static bool bajar(const std::string& dom, const std::string& ruta, std::string& cuerpo, int& estado, std::string& destino, std::string& error) {
    HINTERNET s = WinHttpOpen(L"Quetzal-conector-web/1", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!s) s = WinHttpOpen(L"Quetzal-conector-web/1", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!s) { error = "WinHttpOpen falló (" + std::to_string(GetLastError()) + ")"; return false; }
    WinHttpSetTimeouts(s, 10000, 10000, 15000, 20000);
    HINTERNET c = WinHttpConnect(s, ancho(dom).c_str(), INTERNET_DEFAULT_HTTPS_PORT, 0);
    HINTERNET r = c ? WinHttpOpenRequest(c, L"GET", ancho(ruta).c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE) : nullptr;
    auto cerrar = [&] {
        if (r) WinHttpCloseHandle(r);
        if (c) WinHttpCloseHandle(c);
        WinHttpCloseHandle(s);
    };
    if (!r) { error = "no se pudo preparar la petición (" + std::to_string(GetLastError()) + ")"; cerrar(); return false; }
    DWORD nunca = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
    WinHttpSetOption(r, WINHTTP_OPTION_REDIRECT_POLICY, &nunca, sizeof nunca);
    if (!WinHttpSendRequest(r, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) || !WinHttpReceiveResponse(r, nullptr)) {
        error = "sin conexión con " + dom + " (error " + std::to_string(GetLastError()) + ")";
        cerrar();
        return false;
    }
    DWORD st = 0, tam = sizeof st;
    WinHttpQueryHeaders(r, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &st, &tam, WINHTTP_NO_HEADER_INDEX);
    estado = static_cast<int>(st);
    if (st >= 300 && st < 400) {
        wchar_t loc[2048];
        DWORD tl = sizeof loc;
        if (WinHttpQueryHeaders(r, WINHTTP_QUERY_LOCATION, WINHTTP_HEADER_NAME_BY_INDEX, loc, &tl, WINHTTP_NO_HEADER_INDEX)) destino = estrecho(std::wstring(loc, tl / sizeof(wchar_t)));
    }
    for (;;) {
        DWORD hay = 0;
        if (!WinHttpQueryDataAvailable(r, &hay) || hay == 0) break;
        std::string b(hay, '\0');
        DWORD leido = 0;
        if (!WinHttpReadData(r, b.data(), hay, &leido) || leido == 0) break;
        cuerpo.append(b.data(), leido);
        if (cuerpo.size() > (2u << 20)) { cuerpo.resize(2u << 20); break; }
    }
    cerrar();
    return true;
}

// HTML → texto: sin script/style, etiquetas de bloque = salto de línea, entidades básicas, espacios juntados
static std::string a_texto(const std::string& h, std::string& titulo) {
    std::string out;
    auto bajo = [](std::string s) { for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch))); return s; };
    const std::string hl = bajo(h);
    if (const size_t a = hl.find("<title"); a != std::string::npos)
        if (const size_t b = hl.find('>', a), c = hl.find("</title>", a); b != std::string::npos && c != std::string::npos && c > b) titulo = h.substr(b + 1, c - b - 1);
    for (size_t i = 0; i < h.size();) {
        if (h[i] == '<') {
            const size_t f = h.find('>', i);
            if (f == std::string::npos) break;
            const std::string et = hl.substr(i + 1, std::min<size_t>(f - i - 1, 12));
            for (const char* salta : {"script", "style", "noscript", "svg"})
                if (et.rfind(salta, 0) == 0) {
                    const size_t z = hl.find(std::string("</") + salta, f);
                    const size_t g = z == std::string::npos ? z : hl.find('>', z);  // docs/128: cortada ahí, find + 1 daba 0 y no acababa nunca
                    i = g == std::string::npos ? h.size() : g + 1;
                    goto siguiente;
                }
            for (const char* bloque : {"p", "/p", "br", "div", "/div", "li", "h1", "h2", "h3", "h4", "tr", "/tr", "/h1", "/h2", "/h3", "/h4"})
                if (et == bloque || et.rfind(std::string(bloque) + " ", 0) == 0 || et.rfind(std::string(bloque) + "/", 0) == 0) { out += '\n'; break; }
            out += ' ';
            i = f + 1;
        siguiente:
            continue;
        }
        if (h[i] == '&') {
            const size_t f = h.find(';', i);
            if (f != std::string::npos && f - i < 10) {
                const std::string e = h.substr(i + 1, f - i - 1);
                std::string r;
                if (e == "amp") r = "&";
                else if (e == "lt") r = "<";
                else if (e == "gt") r = ">";
                else if (e == "quot") r = "\"";
                else if (e == "#39" || e == "apos") r = "'";
                else if (e == "nbsp") r = " ";
                else if (!e.empty() && e[0] == '#') {
                    const unsigned long cp = e.size() > 1 && (e[1] == 'x' || e[1] == 'X') ? std::strtoul(e.c_str() + 2, nullptr, 16) : std::strtoul(e.c_str() + 1, nullptr, 10);
                    if (cp && cp < 0x110000) r = estrecho(std::wstring(1, static_cast<wchar_t>(cp < 0x10000 ? cp : 0xFFFD)));
                }
                if (!r.empty()) { out += r, i = f + 1; continue; }
            }
        }
        out += h[i++];
    }
    // espacios: uno por tramo; como mucho una línea en blanco seguida
    std::string t;
    int saltos = 0;
    bool esp = false;
    for (char ch : out) {
        if (ch == '\n') { if (saltos < 2 && !t.empty()) t += '\n'; ++saltos, esp = false; continue; }
        if (ch == ' ' || ch == '\t' || ch == '\r') { esp = true; continue; }
        if (esp && saltos == 0 && !t.empty()) t += ' ';
        t += ch, saltos = 0, esp = false;
    }
    return t;
}

int main() {
    const auto doms = dominios();
    mcp::Herramienta h;
    h.nombre = "leer";
    h.descripcion = "Lee una página de un dominio permitido y devuelve su texto";
    h.params = {{"dominio", "string", "uno de los dominios permitidos", true, doms}, {"ruta", "string", "la ruta de la página, empieza por /", true, {}}};
    h.hacer = [doms](const ng::json::Valor& a, bool& error) -> std::string {
        const std::string dom = mcp::arg(a, "dominio"), ruta = mcp::arg(a, "ruta");
        bool permitido = false;
        for (const auto& d : doms) permitido = permitido || d == dom;
        if (!permitido) { error = true; return "dominio no permitido: " + dom; }
        if (ruta.empty() || ruta[0] != '/' || ruta.size() > 500 || ruta.find_first_of(" @\\\r\n") != std::string::npos || ruta.find("//") == 1) {
            error = true;
            return "ruta no válida (debe empezar por / y no llevar espacios, @ ni \\)";
        }
        std::string cuerpo, destino, e;
        int st = 0;
        if (!bajar(dom, ruta, cuerpo, st, destino, e)) { error = true; return e; }
        if (st >= 300 && st < 400) { error = true; return "la página redirige a " + (destino.empty() ? "otro sitio" : destino) + " (no se sigue)"; }
        if (st != 200) { error = true; return "el servidor contestó " + std::to_string(st); }
        std::string titulo;
        std::string t = a_texto(cuerpo, titulo);
        if (t.size() > 8000) {
            size_t k = 8000;
            while (k > 0 && (static_cast<unsigned char>(t[k]) & 0xC0) == 0x80) --k;
            t = t.substr(0, k) + "\n[…recortado: " + std::to_string(t.size()) + " bytes en total]";
        }
        return (titulo.empty() ? "" : "Título: " + titulo + "\n\n") + t;
    };
    return mcp::servir("web", "1", {h});
}
