// Quetzal — pruebas/prueba_guardado_windows.cpp  (docs/128)
// Lo que no debe perder datos: la clave del sello en una ruta con acentos, la huella (deshacer fuera de la carpeta de
// trabajo) con archivos ocupados, los puntos de restauración cortados o dañados, y los documentos rotos.
// Compilar: g++ -std=c++20 -O2 -msse4.2 -Wall -Wextra -static pruebas/prueba_guardado_windows.cpp -o build/prueba_guardado.exe -lcrypt32 -lbcrypt -ladvapi32 -luserenv
// Uso: prueba_guardado.exe    (desde la carpeta de Quetzal; trabaja en una carpeta nueva dentro de %TEMP%\quetzal_pruebas; no borra nada)
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00  // AppContainer
#endif
#define EFECTOS_CON_AYUDANTE
#include "../piezas/efectos.hpp"
#include "../piezas/huella.hpp"
#include "../piezas/puntos.hpp"
#include "../piezas/sello.hpp"
#include "../piezas/transaccion.hpp"
#include "../interfaz/documentos.hpp"
#include "../nucleo/json.hpp"

#include <cstdio>

namespace fs = std::filesystem;
static int bien = 0, mal = 0;
static void ver(bool c, const char* q) { (c ? bien : mal)++, std::printf("%s %s\n", c ? "bien" : "MAL ", q); }
static void poner(const fs::path& r, const std::string& s) { fs::create_directories(r.parent_path()); std::ofstream(r, std::ios::binary) << s; }
static std::string leer(const fs::path& r) { std::ifstream f(r, std::ios::binary); std::stringstream b; b << f.rdbuf(); return b.str(); }
static HANDLE ocupar(const fs::path& r) { return CreateFileW(r.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, 0, nullptr); }  // sin compartir, como Excel

int main() {
    const fs::path base = fs::temp_directory_path() / "quetzal_pruebas" / (L"guardado_ñandú_" + std::to_wstring(GetTickCount64()));
    std::string err;
    {
        namespace S = ng::piezas::sello;
        fs::create_directories(base / L"datos José 你好");
        const std::string d = puntos::u8((base / L"datos José 你好").wstring());
        const auto h = S::huella_equipo("a", "b", "c");
        S::Sello s, t;
        ver(s.abrir(d, h) == S::Estado::nueva, "sello: se crea en una ruta con acentos y otras letras");
        ver(t.abrir(d, h) == S::Estado::este_equipo, "sello: se vuelve a abrir");
        S::Bytes c, k;
        ver(s.cifrar("x", S::Bytes{'h', 'o', 'l', 'a'}, c) && t.descifrar("x", c, k) && k == S::Bytes({'h', 'o', 'l', 'a'}), "sello: lo cifrado antes se lee después");
    }
    {
        huella::Zonas Z;
        Z.espacio = huella::final_de((fs::create_directories(base / "trabajo"), base / "trabajo").wstring());
        Z.permitidas = {huella::final_de(base.wstring())};
        huella::Opciones O;
        O.activa = true;
        const fs::path a = base / "docs" / "uno.txt", b = base / "docs" / "dos.txt";
        poner(a, "A antes"), poner(b, "B antes");
        const std::vector<std::string> rutas = {puntos::u8(a.wstring()), puntos::u8(b.wstring())};
        const std::wstring alm = (base / "almacen").wstring();
        {
            HANDLE h = ocupar(a);
            huella::Huella H;
            ver(!H.preparar(O, Z, rutas, alm, err) && err.find("no se puede leer") != std::string::npos, "huella: con un archivo ocupado se niega (antes seguía sin copia)");
            CloseHandle(h);
        }
        huella::Huella H;
        err.clear();
        const bool p = H.preparar(O, Z, rutas, alm, err) && H.abrir(err);
        ver(p, "huella: se prepara y se abre");
        if (!p) std::printf("     %s\n", err.c_str());
        poner(a, "A orden"), poner(b, "B orden");
        ver(H.cerrar(err), "huella: se cierra");
        // deshacer a medias: el segundo ocupado para escribir, pero legible
        HANDLE h = CreateFileW(b.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        ver(!H.deshacer(err) && leer(a) == "A antes" && leer(b) == "B orden", "huella: con el segundo ocupado, el deshacer queda a medias y lo dice");
        CloseHandle(h);
        ver(H.deshacer(err) && leer(a) == "A antes" && leer(b) == "B antes", "huella: el segundo intento termina (antes se negaba siempre)");
        {  // Quetzal muere con los permisos abiertos: otra ejecución los devuelve
            const fs::path c = base / "docs" / "tres.txt";
            poner(c, "C");
            std::wstring antes_e, medio_e, luego_e;
            huella::Huella M, N;
            const bool ab = huella::leer_etiqueta(c.wstring(), antes_e) && M.preparar(O, Z, {puntos::u8(c.wstring())}, alm, err) && M.abrir(err) && huella::leer_etiqueta(c.wstring(), medio_e) && huella::solo_ml(medio_e) != huella::solo_ml(antes_e);
            ver(ab && N.cargar(M.almacen, err) && N.estado == "abierta" && N.recuperar(err) && huella::leer_etiqueta(c.wstring(), luego_e) && huella::solo_ml(antes_e) == huella::solo_ml(luego_e),
                "huella: tras cerrarse Quetzal a medias, los permisos vuelven a como estaban");
        }
        huella::Huella R;
        ver(R.cargar(H.almacen, err) && R.estado == "deshecha", "huella: el manifiesto se vuelve a leer");
    }
    {
        puntos::Almacen A;
        puntos::Opciones O;
        O.activa = true;
        const fs::path esp = base / "esp", alm = base / "puntos";
        poner(esp / "a.txt", "uno"), poner(esp / "sub" / "b.txt", "dos");
        uint64_t n = 0, n2 = 0, antes = 0;
        std::string inf;
        ver(A.abrir(O, esp.wstring(), alm.wstring(), err) && A.tomar("prueba", n, err), "puntos: se toma uno");
        poner(esp / "a.txt", "cambiado"), poner(esp / "nuevo.txt", "n");
        ver(A.restaurar(n, inf, antes, err) && leer(esp / "a.txt") == "uno" && !fs::exists(esp / "nuevo.txt"), "puntos: volver deja la carpeta como estaba");
        // el contenido guardado se daña: no se pone encima de lo que hay
        poner(esp / "a.txt", "de ahora");
        fs::path obj;
        for (const auto& e : fs::recursive_directory_iterator(alm / "objetos")) if (e.is_regular_file() && leer(e.path()) == "uno") obj = e.path();
        poner(obj, "roto");
        ver(!A.restaurar(n, inf, antes, err) && leer(esp / "a.txt") == "de ahora", "puntos: un contenido dañado no reemplaza al de ahora");
        poner(obj, "uno");
        // un punto cortado a la mitad se rechaza y no borra nada
        ver(A.tomar("otro", n2, err), "puntos: se toma otro");
        wchar_t nom[32];
        std::swprintf(nom, 32, L"%08llu.txt", static_cast<unsigned long long>(n2));
        const std::string m = leer(alm / "puntos" / nom);
        poner(alm / "puntos" / nom, m.substr(0, m.rfind("a\t")));
        ver(!A.restaurar(n2, inf, antes, err) && leer(esp / "a.txt") == "de ahora" && fs::exists(esp / "sub" / "b.txt"), "puntos: uno cortado se rechaza sin borrar nada");
        // uno de antes (sin marca de formato) se sigue leyendo
        std::string v = m.substr(m.find('\n') + 1);
        v = v.substr(0, v.find("#fin"));
        poner(alm / "puntos" / nom, v);
        puntos::Punto P;
        ver(A.leer(n2, P, err) && P.archivos == 2, "puntos: los guardados por versiones anteriores se leen");
    }
    {
        std::string t;
        const std::string cab = "%PDF-1.4\n";
        ver((documentos::a_texto(cab + "1 0 obj <48656c", ".pdf", t, err), true), "documento: PDF cortado dentro de <hex> no tira el programa");
        ver((documentos::a_texto(cab + "1 0 obj << /Length 5 /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns -9 >> >> stream\nxxxxx\nendstream endobj", ".pdf", t, err), true),
            "documento: PDF con columnas negativas no tira el programa");
        ng::json::Valor j;
        ver(ng::json::leer("{\"a\":1e999,\"b\":-1e999,\"c\":12}", j) && j["a"]->entero(7) == 7 && j["b"]->natural(7) == 7 && j["c"]->entero(0) == 12, "json: números fuera de rango dan el valor por defecto");
    }
    {
        namespace T = ng::piezas::trans;
        const fs::path esp = base / "esp_t", alm = base / "alm_t";
        fs::create_directories(esp);
        const std::string e8 = puntos::u8(esp.wstring()), a8 = puntos::u8(alm.wstring());
        auto poner_t = [&](T::Transacciones& t, const char* s) { const auto p = t.proponer_escritura("x.txt", s); return p.ok && t.aplicar(p, p.id, &err); };
        T::Transacciones t;
        t.activa = true;
        ver(t.abrir(e8, a8, &err) && poner_t(t, "1") && poner_t(t, "2"), "transacciones: dos cambios");
        HANDLE h = ocupar(alm / "registro.cabeza");
        ver(poner_t(t, "3") && !poner_t(t, "4") && leer(esp / "x.txt") == "3", "transacciones: sin poder escribir la cabeza, la siguiente no toca nada (antes el registro quedaba inservible)");
        CloseHandle(h);
        ver(poner_t(t, "4") && t.verificar(&err, true), "transacciones: al poder escribir, sigue y el registro verifica");
        h = ocupar(alm / "registro.ngr");
        ver(!poner_t(t, "5") && leer(esp / "x.txt") == "4", "transacciones: con el registro ocupado no se toca el archivo");
        CloseHandle(h);
        T::Transacciones u;
        u.activa = true;
        ver(u.abrir(e8, a8, &err) && u.verificar(&err, true) && u.deshacer(-1, &err) && leer(esp / "x.txt") == "3", "transacciones: al volver a abrir se puede deshacer");
        // un asiento cortado al final (se fue la luz): se aparta y se sigue
        std::ofstream(alm / "registro.ngr", std::ios::binary | std::ios::app) << "a medias";
        T::Transacciones v;
        v.activa = true;
        ver(v.abrir(e8, a8, &err) && poner_t(v, "6") && v.verificar(&err, true), "transacciones: un asiento cortado se aparta y el registro sigue sirviendo");
    }
    {  // docs/129: lo que se ejecuta solo se puede cambiar, pero se reconoce para avisarlo (sólo se clasifica: no se escribe en el perfil)
        const std::wstring p = fs::path(std::getenv("USERPROFILE")).wstring();
        const auto Z = huella::zonas_por_defecto((base / "trabajo").wstring(), (base / "programa").wstring(), (base / "datos").wstring());
        const auto zona = [&](const wchar_t* s) { return huella::clasificar(Z, puntos::u8(p + L"\\" + s)); };
        for (const wchar_t* s : {L"Documents\\WindowsPowerShell\\profile.ps1", L"Documents\\PowerShell\\Microsoft.PowerShell_profile.ps1", L"OneDrive\\Documentos\\WindowsPowerShell\\Modules\\x\\x.psm1",
                                 L"documents\\windowspowershell", L"AppData\\Local\\Programs\\x\\x.exe", L"AppData\\Roaming\\npm\\x.cmd", L"AppData\\Roaming\\Code\\User\\settings.json", L".vscode\\extensions\\x.js", L"proyecto\\.git\\hooks\\pre-commit"}) {
            const auto C = zona(s);
            ver(C.zona == huella::Zona::usuario && !huella::corre_solo(C.final).empty(), ("se ejecuta solo: " + puntos::u8(s)).c_str());
        }
        for (const wchar_t* s : {L"Documents\\cartas\\uno.txt", L"Documents\\apuntes\\PowerShell\\uno.txt", L"Documents\\codigo\\uno.ps1"}) ver(huella::corre_solo(zona(s).final).empty(), ("sin aviso: " + puntos::u8(s)).c_str());
        for (const wchar_t* s : {L"AppData\\Roaming\\Microsoft\\Windows\\Start Menu\\Programs\\Startup\\x.cmd", L".ssh\\config", L".gitconfig"}) ver(zona(s).zona == huella::Zona::prohibida, ("sigue prohibido: " + puntos::u8(s)).c_str());
    }
    {  // docs/130
        puntos::Almacen A;
        puntos::Opciones O;
        O.activa = true;
        const fs::path esp = base / "esp_e", alm = base / "puntos_e", f1 = base / "fuera1", f2 = base / "fuera2";
        poner(esp / "a.txt", "uno"), poner(f1 / "x.txt", "x"), poner(f2 / "y.txt", "y");
        const auto unir = [](const fs::path& de, const fs::path& a) { return _wsystem((L"cmd /c mklink /J \"" + de.wstring() + L"\" \"" + a.wstring() + L"\" >nul").c_str()) == 0; };
        uint64_t n = 0, antes = 0;
        std::string inf;
        ver(unir(esp / "union", f1) && A.abrir(O, esp.wstring(), alm.wstring(), err) && A.tomar("con enlace", n, err), "puntos: se toma uno con un enlace dentro");
        poner(esp / "a.txt", "dos");
        ver(A.restaurar(n, inf, antes, err) && fs::exists(esp / "union" / "x.txt") && leer(esp / "a.txt") == "uno", "puntos: volver no quita un enlace que no cambió (antes lo quitaba)");
        RemoveDirectoryW((esp / "union").c_str());
        ver(unir(esp / "union", f2) && A.restaurar(n, inf, antes, err) && !fs::exists(esp / "union") && fs::exists(f2 / "y.txt"), "puntos: uno que ahora lleva a otro sitio se quita, sin tocar lo de fuera");
        ver(inf.find("no se reponen") != std::string::npos, "puntos: se dice qué enlaces no se reponen");
    }
    {
        namespace J = ng::json;
        J::Valor v;
        const auto vale = [&](const char* s) { return J::leer(s, v); };
        ver(vale("[\"\\uDC00\",\"\\uD83D\",\"\\uD83Dx\",\"\\uD83D\\u0041\"]") && v.lista[0].texto == "\xEF\xBF\xBD" && v.lista[1].texto == "\xEF\xBF\xBD" && v.lista[2].texto == "\xEF\xBF\xBDx" && v.lista[3].texto == "\xEF\xBF\xBD" "A",
            "json: medio emoji suelto se cambia por «�»");
        ver(vale("\"\\uD83D\\uDE00\"") && v.texto == "\xF0\x9F\x98\x80", "json: un emoji entero se lee igual que antes");
        bool buenos = true, malos = false;
        for (const char* s : {"0", "-0", "0.5", "-12.25e+3", "1E5", "10", "[0,1]"}) buenos = buenos && vale(s);
        for (const char* s : {"01", "-01", "1.", ".5", "1e", "1e+", "-", "+1", "1.2.3", "0x1", "1-2"}) malos = malos || vale(s);
        ver(buenos && !malos, "json: los números siguen la gramática de RFC 8259");
    }
    {
        efectos::ayudante::Proceso a;
        std::string r;
        const std::wstring ps1 = fs::absolute("herramientas/efectos/analizar_ast.ps1").wstring();
        SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
        HANDLE lee = nullptr, esc = nullptr;
        CreatePipe(&lee, &esc, &sa, 0);  // un identificador heredable cualquiera (como el de una conexión)
        ver(a.abrir(ps1, true) && a.resumir("Get-Date", r, 30000), "analizador: contesta");
        CloseHandle(esc);
        DWORD hay = 0;
        ver(!PeekNamedPipe(lee, nullptr, 0, nullptr, &hay, nullptr) && GetLastError() == ERROR_BROKEN_PIPE, "analizador: sólo hereda sus tuberías");
        CloseHandle(lee);
        a.cerrar();
        ver(!a.resumir("Get-Date", r, 1000) && a.abrir(ps1, true) && a.resumir("Get-Date", r, 30000), "analizador: cerrado, se vuelve a abrir");
    }
    std::printf("%d bien, %d mal\n", bien, mal);
    return mal != 0;
}
