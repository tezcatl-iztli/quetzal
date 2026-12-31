// Nex Gen (Claude) — interfaz/quetzal_web.cpp  (docs/67, docs/68)
// La interfaz de Quetzal, INDEPENDIENTE del motor: sirve la página, guarda las pláticas, las imágenes, los archivos y la
// memoria en disco y habla con el motor (qwen4 servidor, docs/66–68) por su API. Se puede reiniciar sin recargar el
// modelo, y el motor queda libre para otros clientes (un harness, más adelante).
//   · Sólo 127.0.0.1 (comprueba Host y Origin). Un hilo por conexión; una sola respuesta del motor a la vez.
//   · Pláticas: <datos>/platicas/<id>.json; imágenes: <datos>/imagenes/<id>/; archivos: <datos>/archivos/<id>/;
//     memoria: <datos>/memoria.txt (una línea por plática recordada; se puede editar a mano).
//   · Chat fantasma: vive sólo en la memoria de este proceso (se puede volver a él para revisarlo mientras no se cierre);
//     no se guarda en disco ni pasa a la memoria.
//   · Memoria: al empezar o cambiar de plática, la anterior (si no es fantasma) se resume con el propio modelo en una o dos
//     frases y se añade a memoria.txt; el sistema que se manda al motor lleva las últimas entradas.
//   · Imágenes: se guardan y se muestran; el motor todavía no tiene la torre visual, así que el modelo sólo recibe su
//     nombre y tamaño y sabe que no puede verlas.
//   · docs/68 — archivos y RAG: los archivos de texto (código, notas, CSV, JSON…) se pasan a UTF-8 y se guardan con la
//     plática. Si caben (≤ 6000 bytes entre todos) van enteros en el mensaje; si no, se buscan los fragmentos más
//     parecidos a la pregunta (BM25 sobre trozos de ~1200 bytes) entre los adjuntos de la plática y <datos>/biblioteca.
//   · docs/68 — modo agente: el sistema lleva las herramientas con el formato de la plantilla oficial de Qwen
//     (<tool_call><function=…><parameter=…>); el motor para en </tool_call>, la interfaz la ejecuta y vuelve con
//     <tool_response>. Hasta 10 pasos por mensaje. ejecutar_comando (PowerShell) y escribir_archivo SIEMPRE esperan a
//     que el usuario los apruebe en la página; leer y listar fuera de <datos> también.
// Uso: quetzal_web [--puerto 7373] [--motor 7374] [--datos quetzal_datos] [--web web\quetzal.html]
//                  [--sistema web\quetzal_sistema.txt] [--max-respuesta 1024]
//   g++ -std=c++20 -O2 -msse4.2 -Wall -Wextra -static interfaz/quetzal_web.cpp -o build/quetzal_web.exe -lws2_32 -lwinhttp -ladvapi32 -luserenv -liphlpapi -lcrypt32 -lbcrypt
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <winhttp.h>  // docs/69: descarga de modelos (API de Windows)
#else
// docs/116: en Linux, el chat (página, pláticas, memoria, sello, catálogo y el motor). El modo agente y las piezas que
// dependen de la seguridad de Windows (confinamiento, etiquetas de integridad, AppContainer) quedan fuera por ahora.
#include "../nucleo/win32_posix.hpp"
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
extern char** environ;
#endif
#include <nmmintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>  // docs/87
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../nucleo/espera_socket.hpp"
#include "../nucleo/json.hpp"
#include "../piezas/recuperacion.hpp"    // docs/75: RAG por líneas (interruptor --rag lineas)
#include "../piezas/salida_terminal.hpp" // docs/76: la salida de los comandos, resumida por información (interruptor --salida resumida)
#include "../piezas/transaccion.hpp"     // docs/77: ediciones reversibles ligadas a huella (interruptor --transacciones si)
#include "../piezas/monitor_agente.hpp"  // docs/77: monitor del bucle del agente y postcondiciones (interruptor --monitor si)
#include "../piezas/reloj.hpp"           // docs/78: el tiempo real para el modelo (interruptor --reloj si)
#include "../piezas/huella.hpp"          // docs/79: escribir fuera de la carpeta de trabajo con huella declarada (interruptor --fuera si)
#include "../piezas/cifras.hpp"          // docs/106 (A6): cifras sin respaldo de herramienta (interruptor --cifras si)
#include "../piezas/creativo.hpp"        // docs/106 §16: temperatura para textos creativos (interruptor --creativa T)
#include "../piezas/confinamiento.hpp"   // docs/76: los comandos corren con integridad baja y en un Job (interruptor --confinar si)
#include "../piezas/guardia.hpp"         // docs/83: lo que lanza el agente no puede hablar con la interfaz (siempre)
#include "../piezas/puntos.hpp"          // docs/83: puntos de restauración de la carpeta de trabajo (interruptor --libertad si)
#include "../piezas/lectura.hpp"         // docs/83: lectura declarada para los comandos del contenedor (interruptor --libertad si)
#include "../piezas/capacidades.hpp"     // docs/83: cuándo una llamada pide tarjeta (interruptor --libertad si)
#define EFECTOS_CON_AYUDANTE
#include "../piezas/efectos.hpp"         // docs/76: qué puede hacer un comando, dicho en la tarjeta antes de ejecutarlo (interruptor --efectos si)
#include "../piezas/conectores.hpp"      // docs/94–96: herramientas añadidas sin compilar, cada una en su caja (interruptor --conectores si)
#include "../piezas/macarrones.hpp"      // docs/94 C4: el permiso «en esta plática» de un conector, sólo estrechable
#include "../nucleo/plan_equipo.hpp"     // docs/114: qué equipo es (huella para el sello) y con qué RAM y contexto arranca el motor («--ram auto»)
#include "../piezas/sello.hpp"           // docs/114: lo del usuario cifrado y atado a esta instalación (interruptor --sello si)
#include "documentos.hpp"  // docs/69: PDF, Word, Excel, PowerPoint, OpenDocument y EPUB con código propio

namespace fs = std::filesystem;
namespace rec = ng::piezas::rec;
using ng::json::Valor;

struct Opc {
    int puerto = 7373, motor = 7374, max_respuesta = 1024;
    std::string datos = "quetzal_datos", web = "web\\quetzal.html", sistema = "web\\quetzal_sistema.txt", catalogo = "modelos\\catalogo.json";
    // docs/75–76: piezas nuevas, apagadas si no se piden (apagadas, todo va como en docs/68)
    bool rag_lineas = false;       // --rag lineas: el contexto se arma línea a línea con piezas/recuperacion.hpp
    bool salida_resumida = false;  // --salida resumida: la salida de un comando se resume con piezas/salida_terminal.hpp y se guarda entera
    size_t rag_bytes = 900;        // --rag-bytes: presupuesto del contexto por líneas (docs/75: 900 iguala o supera a los 2500 de trozos)
    // docs/77: modo agente con pasos (apagados, el agente es el de docs/68 y el texto del sistema no cambia ni un byte)
    bool transacciones = false;    // --transacciones si: editar_archivo, y escribir dentro del espacio de trabajo, con deshacer
    bool monitor = false;          // --monitor si: presupuesto, lo rechazado no se repite, ciclos, procedencia; y la herramienta verificar
    bool efectos = false;          // --efectos si: la tarjeta de un comando dice su efecto previsto (se sigue pidiendo aprobación siempre)
    bool reloj = false;            // --reloj si: regla fija en el sistema y una línea [reloj · …] guardada al principio de cada mensaje del usuario
    bool fuera = false;            // --fuera si (exige --confinar si): ejecutar_comando puede declarar qué escribe fuera de la carpeta de trabajo
    bool aislar = false;           // --aislar si (exige --confinar si): los comandos corren en un AppContainer: sin leer lo del usuario y sin red (docs/80)
    bool herramientas2 = false;    // --herramientas 2 (exige --confinar si): terminales en segundo plano y ejecutar_script (docs/80)
    bool confinar = false;         // --confinar si: los comandos no pueden escribir fuera de la carpeta de trabajo (lo impone Windows); falla cerrado
    bool subtareas = false;        // --subtareas si (modo agente): herramienta «subtarea», un encargo en un contexto aparte que devuelve sólo su resumen (docs/88)
    bool aparcar = false;          // --aparcar si (docs/89): el motor (qwen4_91 o posterior) guarda en el SSD el estado de la madre durante la subtarea
    bool reloj_respuesta = false;  // --reloj-respuesta si: la línea del reloj dice también lo que tardó la respuesta anterior (docs/92)
    bool dudas = false;            // --dudas si (docs/108 §5; pide --reloj-respuesta y el motor 116): la línea dice también en qué palabras dudó más y entre cuáles
    bool conectores = false;       // --conectores si (modo agente): los conectores aprobados de <datos>/conectores, cada uno en su caja (docs/96)
    std::string guia;              // --guia <archivo>: guía de la interfaz; sólo el apartado que viene al caso va con el mensaje (docs/103)
    bool sin_parches = false;      // --parches no: el motor arranca con --sin-parches (los ≥86 cargan solos %LOCALAPPDATA%\Quetzal\parches; docs/89 §6)
    bool libertad = false;         // --libertad si (exige --confinar si --aislar si): lo de dentro de la caja sin tarjeta, con punto de restauración; lee/escribe/red declarados (docs/83)
    bool veto = false;             // --veto si: el motor no deja escribir lo que no sirve (puras hechas, rechazadas; último paso sin llamadas) (docs/104 §8.5)
    // --repetidas contestar (con --veto si): una llamada igual a una ya hecha (pura) o rechazada en este mensaje no se
    // impide token a token (la deformaba, docs/104 §8.15): se deja escribir, no se ejecuta y el paso siguiente sólo
    // puede contestar. Necesita el motor 105 (con los anteriores, el veto sigue impidiéndola) (docs/104 §8.16)
    bool repetidas_contestar = false;
    // --repetidas otra (interfaz 102, docs/106 §11): como «contestar», salvo una RECHAZADA repetida: en vez de dejar sólo
    // contestar, esa herramienta queda vetada por nombre el resto del mensaje y el paso siguiente puede llamar a otra (un
    // conector). Al motor le llega lo mismo que con «contestar» (más la lista de rechazadas, para su constancia).
    bool repetidas_otra = false;
    bool repeticiones = false;    // --repeticiones si: la misma llamada a un conector SIN efectos (mismo resultado seguro) no se repite en un mensaje (docs/104 §8)
    bool preferir_conectores = false;  // --preferir-conectores si: el catálogo recomienda los conectores sin efectos para las cuentas (docs/104 §8)
    // docs/106 (A5): --continuar N: si una respuesta se acaba por el tope de tokens (el motor ≥106 lo dice: "fin":"tope") y
    // no deja una llamada a medias, se pide al motor que SIGA esa misma respuesta, hasta N veces (mismos tokens que una
    // respuesta más larga). 0 = como siempre (apagado).
    int continuar = 0;
    bool cifras = false;  // docs/106 (A6): --cifras si: avisa de las cifras de la respuesta que no dio ninguna herramienta (modo agente)
    // docs/106 §16: --creativa T (0 < T ≤ 1,5): si el mensaje pide un texto creativo (piezas/creativo.hpp), la página dejó la
    // temperatura en 0 y no es el modo agente, se responde con temperatura T. 0 = apagado (todo voraz, como siempre).
    double creativa = 0;
    // docs/114: --sello si: la primera ejecución en un equipo crea la clave de la instalación (DPAPI, atada a esta cuenta y
    // a la huella del equipo) y las pláticas, la memoria y las aprobaciones de conectores se guardan cifradas con ella.
    // Copiada a otro equipo, lo de allá se aparta (sin borrar) y la instalación empieza como nueva.
    bool api = false;  // --api si: /v1/chat/completions en 127.0.0.1 (docs/128)
    bool sello = false;
    // docs/120: --video si: si el equipo tiene tarjeta con memoria propia (plan_equipo.hpp) o se pide GPU en la página, el motor
    // (≥134) reparte los expertos entre la tarjeta y el procesador, lo mide y se queda con lo más rápido
    bool video = false;
    // docs/123: --calidad auto: con «--ram auto», los pesos de más calidad del catálogo que quepan en la RAM de este equipo.
    // --ram-elastica si: el motor (≥137) toma y devuelve RAM en marcha según lo que usen los demás programas (mismas respuestas)
    bool calidad = false, elastica = false;
};
static Opc O;
constexpr size_t CABEN_ENTEROS = 3000;   // bytes de archivos que van enteros en el mensaje (leer cuesta ≈ 0,28 s/token, F90)
constexpr size_t BYTES_CONSULTA = 2500;  // bytes de fragmentos que se añaden al mensaje (≈ 700 tokens ≈ 3 min)
constexpr size_t MAX_ARCHIVO = 4u << 20; // por archivo de texto adjunto
constexpr size_t MAX_DOCUMENTO = 30u << 20;  // docs/69: por documento (PDF, Word…) adjunto o en la biblioteca
constexpr int MAX_PASOS = 10;            // pasos del agente por mensaje

// ----------------------------------------------------------------------------- utilidades
static std::string leer_archivo(const fs::path& r, bool* ok = nullptr) {
    std::ifstream f(r, std::ios::binary);
    if (ok) *ok = static_cast<bool>(f);
    if (!f) return "";
    std::stringstream b;
    b << f.rdbuf();
    return b.str();
}
// escribe en <r>.tmp y lo pone en su sitio (así un corte no deja el archivo a medias)
static bool escribir_archivo(const fs::path& r, const std::string& d) {
    std::error_code ec;
    fs::create_directories(r.parent_path(), ec);
#ifndef _WIN32
    // docs/117: temporal nuevo, de nombre propio y sin seguir enlaces: con «<archivo>.tmp» un comando del agente podía dejar
    // ahí un enlace y la interfaz escribía en su destino
    static std::atomic<unsigned long long> serie{0};
    const std::string t = r.string() + ".tmp_" + std::to_string(::getpid()) + "_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" + std::to_string(++serie);
    const int fd = ::open(t.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    bool ok = true;
    for (size_t o = 0; o < d.size() && ok;) {
        const ssize_t n = ::write(fd, d.data() + o, d.size() - o);
        if (n < 0 && errno == EINTR) continue;
        ok = n > 0, o += n > 0 ? static_cast<size_t>(n) : 0;
    }
    ok = ::fsync(fd) == 0 && ok;  // antes de renombrar: tras un corte no queda un archivo vacío
    ::close(fd);
    if (!ok || ::rename(t.c_str(), r.c_str())) return ::unlink(t.c_str()), false;
    return true;
#else
    const fs::path t = r.string() + ".tmp";
    {
        std::ofstream f(t, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(d.data(), static_cast<std::streamsize>(d.size()));
        f.close();  // docs/128: con el disco lleno el fallo sale al vaciar; sin esto, un archivo cortado reemplazaba al bueno
        if (!f) { std::error_code e2; fs::remove(t, e2); return false; }
    }
    return MoveFileExW(t.wstring().c_str(), r.wstring().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#endif
}
// ----------------------------------------------------------------------------- docs/114: el sello de la instalación
static std::string fecha(const char* formato);  // más abajo
namespace sl = ng::piezas::sello;
static sl::Sello sello_inst;
static bool sello_activo = false;
static std::string sello_estado = "apagado", sello_aviso;
// el nombre que se ata a cada archivo cifrado: su ruta dentro de <datos>, con «/» (moverlo de sitio lo invalida)
static std::string rel_datos(const fs::path& r) {
    std::error_code ec;
    const fs::path q = fs::relative(fs::absolute(r, ec), fs::absolute(fs::path(O.datos), ec), ec);
    return ec || q.empty() ? r.filename().generic_string() : q.generic_string();
}
// lo del usuario: cifrado si hay sello; lo que aún está sin cifrar (de antes del sello) se lee tal cual y se cifra al guardarlo
static std::atomic<bool> datos_sin_guardar{false};  // docs/128: la última escritura de lo del usuario falló (disco lleno, permisos): la página lo dice
static std::string leer_dato(const fs::path& r, bool* ok = nullptr) {
    bool k = false;
    const std::string b = leer_archivo(r, &k);
    if (ok) *ok = k;
    if (!k) return b;
    const sl::Bytes v(b.begin(), b.end());
    if (!sl::Sello::es_cifrado(v)) return b;
    sl::Bytes c;
    if (!sello_activo || !sello_inst.descifrar(rel_datos(r), v, c)) {
        if (ok) *ok = false;
        std::printf("[sello: %s está cifrado y no se puede abrir%s]\n", rel_datos(r).c_str(), sello_activo ? "" : " (falta --sello si)");
        return "";
    }
    return std::string(c.begin(), c.end());
}
static bool escribir_dato(const fs::path& r, const std::string& d) {
    // docs/128: un archivo cifrado que aquí no se puede abrir no se pisa: se aparta con su fecha
    bool ok = false;
    std::error_code ec;
    if (fs::exists(r, ec) && (leer_dato(r, &ok), !ok)) {
        const fs::path ap = r.parent_path() / (r.filename().string() + ".sin_abrir_" + fecha("%Y%m%d-%H%M%S"));
        fs::rename(r, ap, ec);
        if (ec) return datos_sin_guardar = true, false;
        std::printf("[sello: %s no se pudo abrir y se apartó como %s]\n", rel_datos(r).c_str(), ap.filename().string().c_str());
    }
    bool bien;
    if (!sello_activo) bien = escribir_archivo(r, d);
    else {
        sl::Bytes c;
        bien = sello_inst.cifrar(rel_datos(r), sl::Bytes(d.begin(), d.end()), c) && escribir_archivo(r, std::string(c.begin(), c.end()));
    }
    datos_sin_guardar = !bien;
    return bien;
}
static std::string jstr(const std::string& s) {
    std::string r = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') r += '\\', r += static_cast<char>(c);
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            r += b;
        } else r += static_cast<char>(c);
    }
    return r + "\"";
}
static std::string fecha(const char* formato = "%Y-%m-%d %H:%M") {
    const std::time_t t = std::time(nullptr);
    std::tm l{};
    localtime_s(&l, &t);
    char b[64];
    std::strftime(b, sizeof b, formato, &l);
    return b;
}
static std::string id_nuevo() {
    static std::mt19937 g(static_cast<unsigned>(std::chrono::steady_clock::now().time_since_epoch().count()));
    char b[16];
    std::snprintf(b, sizeof b, "%04x", static_cast<unsigned>(g() & 0xFFFF));
    return fecha("%Y%m%d-%H%M%S-") + b;
}
static bool nombre_seguro(const std::string& s) {
    if (s.empty() || s.size() > 120 || s.find("..") != std::string::npos) return false;
    for (unsigned char c : s)
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) return false;
    return true;
}
static std::string sanear(const std::string& s, const char* defecto = "imagen") {
    std::string r;
    for (unsigned char c : s) r += (std::isalnum(c) || c == '-' || c == '_') ? static_cast<char>(c) : '_';
    if (r.size() > 40) r.resize(40);
    return r.empty() ? defecto : r;
}
static bool base64(const std::string& in, std::string& out) {
    static int8_t T[256];
    static bool hecho = false;
    if (!hecho) {
        std::fill(std::begin(T), std::end(T), static_cast<int8_t>(-1));
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[static_cast<unsigned char>(a[i])] = static_cast<int8_t>(i);
        hecho = true;
    }
    out.clear();
    out.reserve(in.size() * 3 / 4);
    uint32_t acc = 0;
    int n = 0;
    for (unsigned char c : in) {
        if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
        if (T[c] < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(T[c]), n += 6;
        if (n >= 8) n -= 8, out += static_cast<char>((acc >> n) & 0xFF);
    }
    return true;
}
static std::string a_base64(const std::string& in) {
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string r;
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8) | static_cast<uint8_t>(in[i + 2]);
        r += a[v >> 18], r += a[(v >> 12) & 63], r += a[(v >> 6) & 63], r += a[v & 63];
    }
    if (i + 1 == in.size()) {
        const uint32_t v = static_cast<uint8_t>(in[i]) << 16;
        r += a[v >> 18], r += a[(v >> 12) & 63], r += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8);
        r += a[v >> 18], r += a[(v >> 12) & 63], r += a[(v >> 6) & 63], r += '=';
    }
    return r;
}
static std::string recortar(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    size_t i = 0;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    return s.substr(i);
}
// los primeros n caracteres (no bytes) de un texto UTF-8, en una línea
static std::string primeros(const std::string& s, size_t n) {
    std::string r;
    size_t k = 0;
    for (size_t i = 0; i < s.size() && k < n; ++k) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        const size_t l = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        std::string ch = s.substr(i, l);
        if (ch == "\n" || ch == "\r" || ch == "\t") ch = " ";
        r += ch, i += l;
    }
    return r.size() < s.size() ? recortar(r) + "…" : r;
}
#ifdef _WIN32
static std::wstring ancho(const std::string& s) {
    if (s.empty()) return L"";
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}
static std::string estrecho(const std::wstring& w, UINT cp = CP_UTF8) {
    if (w.empty()) return "";
    const int n = WideCharToMultiByte(cp, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(cp, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}
static std::string ruta_u8(const fs::path& p) { return estrecho(p.wstring()); }
#else
// docs/116: en Linux las rutas ya son bytes UTF-8 y wchar_t es de 32 bits (UTF-32)
static std::wstring ancho(const std::string& s) { return confin::a_ancho(s); }
static std::string estrecho(const std::wstring& w) { return confin::a_utf8(w); }
static std::string ruta_u8(const fs::path& p) { return p.string(); }
#endif
// longitud de la secuencia UTF-8 válida que empieza en i (0 si no lo es)
static size_t utf8_en(const std::string& s, size_t i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) return 1;
    const size_t l = (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
    if (!l || i + l > s.size() || (l == 2 && c < 0xC2)) return 0;
    for (size_t k = 1; k < l; ++k)
        if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) return 0;
    return l;
}
static bool utf8_valido(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const size_t l = utf8_en(s, i);
        if (!l) return false;
        i += l;
    }
    return true;
}
// lo que no sea UTF-8 válido pasa a «?» (salidas de programas en la página de códigos de la consola)
static std::string utf8_sano(const std::string& s) {
    std::string r;
    r.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const size_t l = utf8_en(s, i);
        if (l) r.append(s, i, l), i += l;
        else r += '?', ++i;
    }
    return r;
}
// a lo sumo n bytes, sin partir un carácter
static std::string cortar_utf8(const std::string& s, size_t n) {
    if (s.size() <= n) return s;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
    return s.substr(0, n);
}
// el principio y el final de un texto largo
static std::string cabeza_y_cola(const std::string& s, size_t max) {
    if (s.size() <= max) return s;
    const size_t a = max * 2 / 3, b = max - a;
    std::string fin = s.substr(s.size() - b);
    size_t k = 0;
    while (k < fin.size() && (static_cast<unsigned char>(fin[k]) & 0xC0) == 0x80) ++k;
    return cortar_utf8(s, a) + "\n[… " + std::to_string(s.size() - max) + " bytes omitidos …]\n" + fin.substr(k);
}
// bytes de un archivo → texto UTF-8 (UTF-8 con o sin BOM, UTF-16 LE con BOM o Windows-1252); false si parece binario
static bool a_texto(const std::string& b, std::string& t) {
    t.clear();
    if (b.size() >= 2 && static_cast<unsigned char>(b[0]) == 0xFF && static_cast<unsigned char>(b[1]) == 0xFE) {
        std::wstring w((b.size() - 2) / 2, L'\0');
        std::memcpy(w.data(), b.data() + 2, w.size() * 2);
        t = estrecho(w);
    } else {
        t = b;
        if (t.size() >= 3 && static_cast<unsigned char>(t[0]) == 0xEF && static_cast<unsigned char>(t[1]) == 0xBB && static_cast<unsigned char>(t[2]) == 0xBF) t.erase(0, 3);
        if (t.find('\0') != std::string::npos) return false;
        if (!utf8_valido(t)) {
            const int n = MultiByteToWideChar(1252, 0, t.data(), static_cast<int>(t.size()), nullptr, 0);
            std::wstring w(static_cast<size_t>(n), L'\0');
            MultiByteToWideChar(1252, 0, t.data(), static_cast<int>(t.size()), w.data(), n);
            t = estrecho(w);
        }
    }
    size_t control = 0;
    for (unsigned char c : t)
        if (c < 0x20 && c != '\n' && c != '\r' && c != '\t' && c != '\f') ++control;
    return control * 100 <= t.size();
}
static int contar_lineas(const std::string& t) { return t.empty() ? 0 : static_cast<int>(std::count(t.begin(), t.end(), '\n')) + (t.back() == '\n' ? 0 : 1); }
// docs/69: el texto de un archivo según su extensión (documentos con el lector propio; lo demás, como texto)
static bool texto_de(const std::string& b, const std::string& nombre, std::string& t, std::string& err) {
    std::string ext = ruta_u8(fs::path(ancho(nombre)).extension());
    for (auto& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (documentos::es_documento(ext)) {
        if (!documentos::a_texto(b, ext, t, err)) return false;
        return true;
    }
    if (!a_texto(b, t)) { err = "no es un archivo de texto"; return false; }
    return true;
}
// ¿está p dentro de base? (rutas completas, sin distinguir mayúsculas)
static bool dentro_de(const fs::path& p, const fs::path& base) {
    std::error_code e1, e2;
    std::wstring a = fs::weakly_canonical(fs::absolute(p, e1), e1).wstring(), b = fs::weakly_canonical(fs::absolute(base, e2), e2).wstring();
    if (e1 || e2) return false;
#ifdef _WIN32  // docs/117: en Linux «Espacio» y «espacio» son carpetas distintas
    for (auto& c : a) c = static_cast<wchar_t>(std::towlower(c));
    for (auto& c : b) c = static_cast<wchar_t>(std::towlower(c));
#endif
    while (!b.empty() && (b.back() == L'\\' || b.back() == L'/')) b.pop_back();
    return a == b || (a.size() > b.size() && a.compare(0, b.size(), b) == 0 && (a[b.size()] == L'\\' || a[b.size()] == L'/'));
}

// ----------------------------------------------------------------------------- HTTP (servidor)
static bool enviar_todo(SOCKET s, const char* p, size_t n) {
    while (n) {
        const int k = send(s, p, static_cast<int>(std::min<size_t>(n, 1u << 20)), 0);
        if (k <= 0) return false;
        p += k, n -= static_cast<size_t>(k);
    }
    return true;
}
static bool enviar_todo(SOCKET s, const std::string& t) { return enviar_todo(s, t.data(), t.size()); }
static const char* const COMUNES = "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nConnection: close\r\n";
static bool responder(SOCKET s, int codigo, const std::string& tipo, const std::string& cuerpo, const std::string& extra = "") {
    const char* t = codigo == 200 ? "OK" : codigo == 400 ? "Bad Request" : codigo == 403 ? "Forbidden" : codigo == 404 ? "Not Found" : codigo == 409 ? "Conflict"
                  : codigo == 413 ? "Payload Too Large" : codigo == 415 ? "Unsupported Media Type" : codigo == 502 ? "Bad Gateway" : codigo == 503 ? "Service Unavailable" : "Internal Server Error";
    std::string c = "HTTP/1.1 " + std::to_string(codigo) + " " + t + "\r\nContent-Type: " + tipo + "\r\nContent-Length: " + std::to_string(cuerpo.size()) + "\r\n" + extra;
    if (tipo.rfind("text/html", 0) == 0)
        c += "Content-Security-Policy: default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'\r\n";
    c += COMUNES;
    c += "\r\n";
    return enviar_todo(s, c) && enviar_todo(s, cuerpo);
}
static bool trozo(SOCKET s, const std::string& t) {
    if (t.empty()) return true;
    char h[24];
    std::snprintf(h, sizeof h, "%zx\r\n", t.size());
    return enviar_todo(s, h, std::strlen(h)) && enviar_todo(s, t) && enviar_todo(s, "\r\n", 2);
}
struct Peticion {
    std::string metodo, ruta, consulta, host, origen, cuerpo;
    int error = 400;
};
static std::string minusculas(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
static Peticion leer(SOCKET s, size_t limite) {
    Peticion p;
    std::string b;
    std::vector<char> buf(65536);
    size_t fin;
    while ((fin = b.find("\r\n\r\n")) == std::string::npos) {
        if (b.size() > 65536) return p;
        const int k = recv(s, buf.data(), static_cast<int>(buf.size()), 0);
        if (k <= 0) return p;
        b.append(buf.data(), static_cast<size_t>(k));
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
        else if (k == "transfer-encoding") return p;
    }
    if (largo > limite) { p.error = 413; return p; }
    p.cuerpo = b.substr(fin + 4);
    while (p.cuerpo.size() < largo) {
        const int k = recv(s, buf.data(), static_cast<int>(buf.size()), 0);
        if (k <= 0) return p;
        p.cuerpo.append(buf.data(), static_cast<size_t>(k));
    }
    p.cuerpo.resize(largo);
    const size_t q = p.ruta.find('?');
    if (q != std::string::npos) p.consulta = p.ruta.substr(q + 1), p.ruta.resize(q);
    p.error = 0;
    return p;
}
static std::string desescapar_url(const std::string& s) {
    std::string r;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size() && std::isxdigit(static_cast<unsigned char>(s[i + 1])) && std::isxdigit(static_cast<unsigned char>(s[i + 2])))
            r += static_cast<char>(std::stoi(s.substr(i + 1, 2), nullptr, 16)), i += 2;
        else r += s[i] == '+' ? ' ' : s[i];
    }
    return r;
}
static std::string parametro(const std::string& consulta, const std::string& k) {
    std::stringstream ss(consulta);
    std::string par;
    while (std::getline(ss, par, '&')) {
        const size_t e = par.find('=');
        if (e != std::string::npos && par.substr(0, e) == k) return desescapar_url(par.substr(e + 1));
    }
    return "";
}

// ----------------------------------------------------------------------------- datos
struct Imagen {
    std::string archivo, nombre, tipo;
    int ancho = 0, alto = 0;
    std::shared_ptr<std::string> bytes;  // sólo en el chat fantasma (no va a disco)
    // docs/69: lo que ve el modelo: RGB de 8 bits a rw × rh (múltiplos de 32), calculado por la página al adjuntarla;
    // en disco junto a la imagen («<archivo>.rgb»), en el fantasma en la RAM
    int rw = 0, rh = 0;
    std::string rgb_ruta;
    std::shared_ptr<std::string> rgb;
};
struct Adjunto {  // docs/68: un archivo de texto (ya en UTF-8)
    std::string archivo, nombre;
    size_t bytes = 0;
    int lineas = 0;
    std::shared_ptr<std::string> texto;  // sólo en el chat fantasma
};
struct Mensaje {
    std::string rol, texto, fecha;  // rol: user, assistant o tool (docs/68)
    long long t = 0;                // docs/78: segundos de época (fecha sólo guarda minutos); 0 en pláticas viejas
    std::string motor;              // docs/93: assistant: lo que midió el motor de esa respuesta (con --reloj-respuesta); va en la línea del reloj siguiente
    std::string reloj;              // docs/78: user: la línea del reloj de ese turno (fija: así el motor reutiliza el prefijo)
    std::string catalogo;           // docs/96: user: las líneas del catálogo de conectores para ese mensaje (fijas; no son datos del usuario)
    std::string guia;               // docs/103: user: el apartado de la guía de la interfaz para ese mensaje (fijo; lo escribe la interfaz)
    std::string veto;               // docs/104 §8.7: assistant: la constancia del veto en esa respuesta (cambios del motor y raíz); el modelo no la ve
    std::string cifras;             // docs/106 (A6): assistant: las cifras de la respuesta sin respaldo de herramienta ni del usuario; el modelo no lo ve
    std::vector<Imagen> imgs;
    std::vector<Adjunto> adj;
    std::string contexto;              // user: lo que se añadió de los archivos (fijo: así el motor reutiliza el prefijo)
    std::vector<std::string> fuentes;  // user: de dónde salió el contexto
    std::string herramienta, estado;   // tool: nombre y «hecho», «rechazado» o «error»
    std::vector<std::pair<std::string, std::string>> args;
};
struct Platica {
    std::string id, titulo, creada, actualizada;
    std::vector<Mensaje> ms;
    size_t recordada_hasta = 0;  // mensajes ya resumidos en la memoria
    bool fantasma = false, agente = false;
    std::string madre;           // docs/88: una subtarea guarda la plática de la que sale (no se lista ni se recuerda)
};
static std::mutex m_datos;   // pláticas, fantasma y memoria
static std::timed_mutex m_motor;  // una sola respuesta a la vez (las demás esperan su turno, hasta 15 min)
static std::map<std::string, Platica> platicas;
static Platica fantasma;
static std::vector<std::string> memoria;

static fs::path dir_platicas() { return fs::path(O.datos) / "platicas"; }
static fs::path dir_imagenes(const std::string& id) { return fs::path(O.datos) / "imagenes" / id; }
static fs::path dir_archivos(const std::string& id) { return fs::path(O.datos) / "archivos" / id; }
static fs::path dir_biblioteca() { return fs::path(O.datos) / "biblioteca"; }
static fs::path dir_espacio() { return fs::path(O.datos) / "espacio"; }
#ifdef _WIN32
#define NG_AVISO_FUERA(orden, salida)
#else
#define NG_AVISO_FUERA(orden, salida) +aviso_fuera(orden, salida)
static thread_local const huella::Huella* huella_orden = nullptr;  // docs/117 §6: lo que la orden que se va a lanzar puede escribir fuera
static thread_local bool orden_cortada = false;                    // … y si no llegó a acabar (entonces no se guarda nada de fuera)
// docs/117 §3.2: en la caja lo de fuera no está «prohibido»: no aparece, y el modelo contestaba «el archivo no existe». Si la orden
// nombra una ruta de fuera, se le dice (el texto lo aprobó el usuario). No se mira si esa ruta existe de verdad: el aviso no debe
// revelar lo que la caja oculta. /tmp es otro que el del equipo: sólo cuenta si algo no apareció.
static std::string aviso_fuera(const std::string& orden, const std::string& salida) {
    std::error_code ec;
    const std::string casa = fs::weakly_canonical(dir_espacio(), ec).string();
    const bool falto = salida.find("No such file or directory") != std::string::npos;
    auto cuelga = [](const std::string& r, const std::string& b) { return r.rfind(b, 0) == 0 && (r.size() == b.size() || r[b.size()] == '/' || r[b.size()] == ' '); };
    for (size_t i = 0; i < orden.size(); ++i) {
        if (i && !std::strchr(" \t\n\"'=<>(;&|:`{,", orden[i - 1])) continue;
        const std::string r = orden.substr(i, orden.find_first_of("\n\"'<>;&|`)", i) - i);  // una ruta entre comillas puede llevar espacios
        bool fuera = r == "~" || r == "..";
        for (const char* p : {"~/", "~ ", "$HOME", "${HOME}", "../", ".. "}) fuera = fuera || r.rfind(p, 0) == 0;
        if (r.size() > 1 && r[0] == '/' && !cuelga(r, casa)) {
            const std::string raiz = r.substr(0, r.find_first_of("/ \t*", 1));  // «/home», «/mnt»…; el «/patrón/» de awk no es una carpeta del equipo
            static const std::set<std::string> VE{"/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/dev", "/proc"};
            fuera = raiz == "/tmp" ? falto : !VE.count(raiz) && fs::is_directory(raiz, ec);
            if (huella_orden) {  // lo declarado sí se ve (de una carpeta que sólo se lee, todo menos lo oculto)
                for (const auto& x : huella_orden->lecturas) fuera = fuera && !(cuelga(r, x.ruta) && r.find("/.", x.ruta.size()) == std::string::npos);
                for (const auto& A : huella_orden->archivos) fuera = fuera && !(A.declarado && cuelga(r, ruta_u8(fs::path(A.ruta))));
                for (const auto& K : huella_orden->carpetas) fuera = fuera && !cuelga(r, ruta_u8(fs::path(K.ruta)));
            }
        }
        if (fuera) return "[Los comandos sólo ven la carpeta de trabajo: lo de fuera aparece como si no existiera, aunque exista.]\n";
    }
    return "";
}
#endif
static fs::path archivo_memoria() { return fs::path(O.datos) / "memoria.txt"; }

static std::string args_json(const std::vector<std::pair<std::string, std::string>>& a) {
    std::string r = "{";
    for (size_t i = 0; i < a.size(); ++i) r += (i ? "," : "") + jstr(a[i].first) + ":" + jstr(a[i].second);
    return r + "}";
}
static std::string a_json(const Platica& P, bool completa) {
    std::string r = "{\"id\":" + jstr(P.id) + ",\"titulo\":" + jstr(P.titulo) + ",\"creada\":" + jstr(P.creada) + ",\"actualizada\":" + jstr(P.actualizada) +
                    ",\"fantasma\":" + (P.fantasma ? "true" : "false") + ",\"agente\":" + (P.agente ? "true" : "false") + ",\"n\":" + std::to_string(P.ms.size()) +
                    ",\"recordada_hasta\":" + std::to_string(P.recordada_hasta);
    if (!P.madre.empty()) r += ",\"madre\":" + jstr(P.madre);  // docs/88
    if (completa) {
        r += ",\"mensajes\":[";
        for (size_t i = 0; i < P.ms.size(); ++i) {
            const Mensaje& m = P.ms[i];
            r += std::string(i ? "," : "") + "{\"rol\":" + jstr(m.rol) + ",\"texto\":" + jstr(m.texto) + ",\"fecha\":" + jstr(m.fecha) + ",\"imagenes\":[";
            for (size_t k = 0; k < m.imgs.size(); ++k)
                r += std::string(k ? "," : "") + "{\"archivo\":" + jstr(m.imgs[k].archivo) + ",\"nombre\":" + jstr(m.imgs[k].nombre) + ",\"tipo\":" + jstr(m.imgs[k].tipo) +
                     ",\"ancho\":" + std::to_string(m.imgs[k].ancho) + ",\"alto\":" + std::to_string(m.imgs[k].alto) + ",\"rw\":" + std::to_string(m.imgs[k].rw) +
                ",\"rh\":" + std::to_string(m.imgs[k].rh) + "}";
            r += "],\"archivos\":[";
            for (size_t k = 0; k < m.adj.size(); ++k)
                r += std::string(k ? "," : "") + "{\"archivo\":" + jstr(m.adj[k].archivo) + ",\"nombre\":" + jstr(m.adj[k].nombre) + ",\"bytes\":" + std::to_string(m.adj[k].bytes) +
                     ",\"lineas\":" + std::to_string(m.adj[k].lineas) + "}";
            r += "]";
            if (!m.contexto.empty()) r += ",\"contexto\":" + jstr(m.contexto);
            if (m.t) r += ",\"t\":" + std::to_string(m.t);
            if (!m.reloj.empty()) r += ",\"reloj\":" + jstr(m.reloj);
            if (!m.motor.empty()) r += ",\"motor\":" + jstr(m.motor);  // docs/93
            if (!m.catalogo.empty()) r += ",\"catalogo\":" + jstr(m.catalogo);  // docs/96
            if (!m.guia.empty()) r += ",\"guia\":" + jstr(m.guia);  // docs/103
            if (!m.veto.empty()) r += ",\"veto\":" + jstr(m.veto);  // docs/104 §8.7
            if (!m.cifras.empty()) r += ",\"cifras\":" + jstr(m.cifras);  // docs/106 (A6)
            if (!m.fuentes.empty()) {
                r += ",\"fuentes\":[";
                for (size_t k = 0; k < m.fuentes.size(); ++k) r += (k ? "," : "") + jstr(m.fuentes[k]);
                r += "]";
            }
            if (m.rol == "tool") r += ",\"herramienta\":" + jstr(m.herramienta) + ",\"estado\":" + jstr(m.estado) + ",\"args\":" + args_json(m.args);
            r += "}";
        }
        r += "]";
    }
    return r + "}";
}
static std::string cad(const Valor* v) { return v && v->es_cadena() ? v->texto : ""; }
static bool de_json(const Valor& v, Platica& P) {
    if (!v.es_objeto()) return false;
    P.id = cad(v["id"]), P.titulo = cad(v["titulo"]), P.creada = cad(v["creada"]), P.actualizada = cad(v["actualizada"]);
    P.recordada_hasta = v["recordada_hasta"] ? v["recordada_hasta"]->natural(0) : 0;
    P.agente = v["agente"] && v["agente"]->entero(0) != 0;
    P.madre = cad(v["madre"]);  // docs/88
    const Valor* ms = v["mensajes"];
    if (!nombre_seguro(P.id) || !ms || !ms->es_lista()) return false;
    for (const Valor& m : ms->lista) {
        Mensaje x;
        x.rol = cad(m["rol"]), x.texto = cad(m["texto"]), x.fecha = cad(m["fecha"]), x.contexto = cad(m["contexto"]);
        x.herramienta = cad(m["herramienta"]), x.estado = cad(m["estado"]);
        x.t = m["t"] ? static_cast<long long>(m["t"]->entero(0)) : 0, x.reloj = cad(m["reloj"]), x.motor = cad(m["motor"]);  // docs/93
        x.catalogo = cad(m["catalogo"]);  // docs/96
        x.guia = cad(m["guia"]);  // docs/103
        x.veto = cad(m["veto"]);  // docs/104 §8.7
        x.cifras = cad(m["cifras"]);  // docs/106 (A6)
        if (const Valor* im = m["imagenes"]; im && im->es_lista())
            for (const Valor& i : im->lista) {
                Imagen g;
                g.archivo = cad(i["archivo"]), g.nombre = cad(i["nombre"]), g.tipo = cad(i["tipo"]);
                g.ancho = i["ancho"] ? static_cast<int>(i["ancho"]->entero(0)) : 0, g.alto = i["alto"] ? static_cast<int>(i["alto"]->entero(0)) : 0;
                g.rw = i["rw"] ? static_cast<int>(i["rw"]->entero(0)) : 0, g.rh = i["rh"] ? static_cast<int>(i["rh"]->entero(0)) : 0;
                if (g.rw > 0 && g.rh > 0 && nombre_seguro(g.archivo)) g.rgb_ruta = ruta_u8(dir_imagenes(P.id) / (g.archivo + ".rgb"));
                x.imgs.push_back(g);
            }
        if (const Valor* ad = m["archivos"]; ad && ad->es_lista())
            for (const Valor& i : ad->lista) {
                Adjunto a;
                a.archivo = cad(i["archivo"]), a.nombre = cad(i["nombre"]);
                a.bytes = i["bytes"] ? i["bytes"]->natural(0) : 0, a.lineas = i["lineas"] ? static_cast<int>(i["lineas"]->entero(0)) : 0;
                x.adj.push_back(a);
            }
        if (const Valor* f = m["fuentes"]; f && f->es_lista())
            for (const Valor& i : f->lista) x.fuentes.push_back(cad(&i));
        if (const Valor* a = m["args"]; a && a->es_objeto())
            for (const auto& [k, w] : a->objeto) x.args.emplace_back(k, w.plano());
        if (x.rol == "user" || x.rol == "assistant" || x.rol == "tool") P.ms.push_back(std::move(x));
    }
    P.recordada_hasta = std::min(P.recordada_hasta, P.ms.size());
    return true;
}
static void guardar(const Platica& P) {
    if (P.fantasma) return;
    if (!escribir_dato(dir_platicas() / (P.id + ".json"), a_json(P, true))) std::printf("no se pudo guardar la plática %s\n", P.id.c_str());
}
static void cargar() {
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir_platicas(), ec)) {
        if (e.path().extension() != ".json") continue;
        Valor v;
        Platica P;
        if (ng::json::leer(leer_dato(e.path()), v) && de_json(v, P)) platicas[P.id] = std::move(P);
    }
    std::stringstream ss(leer_dato(archivo_memoria()));
    for (std::string l; std::getline(ss, l);) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (l.size() >= 3 && static_cast<unsigned char>(l[0]) == 0xEF) l.erase(0, 3);  // BOM
        l = recortar(l);
        if (!l.empty() && l[0] != '#') memoria.push_back(l);
    }
    fantasma.id = "fantasma", fantasma.titulo = "Plática fantasma", fantasma.fantasma = true;
}
// ----------------------------------------------------------------------------- docs/78: el reloj de cada turno
static long long hora_de(const Mensaje& m) {
    if (m.t) return m.t;
    std::tm x{};  // pláticas viejas: sólo «YYYY-MM-DD HH:MM»
    if (std::sscanf(m.fecha.c_str(), "%d-%d-%d %d:%d", &x.tm_year, &x.tm_mon, &x.tm_mday, &x.tm_hour, &x.tm_min) != 5) return -1;
    x.tm_year -= 1900, x.tm_mon -= 1, x.tm_isdst = -1;
    return static_cast<long long>(std::mktime(&x));
}
static std::string turno_reloj(const Platica& P, long long ahora);  // con m_datos tomado (abajo, tras las pláticas)
static Platica* buscar_platica(const std::string& id) {  // con m_datos tomado
    if (id == "fantasma") return &fantasma;
    auto it = platicas.find(id);
    return it == platicas.end() ? nullptr : &it->second;
}

// La línea [reloj · …] del mensaje que llega a la plática P (todavía sin añadir). La pausa es desde el último mensaje de
// P (lo normal: la respuesta de Quetzal), o desde la última actividad en cualquier plática si P empieza. La sesión se
// corta donde una pausa pasa del umbral que sale de las pausas de esta persona (piezas/reloj.hpp; ≈ 30 min sin datos).
static std::string turno_reloj(const Platica& P, long long ahora) {
    namespace rl = ng::piezas::reloj;
    std::vector<long long> horas;
    std::vector<double> pausas;
    auto mirar = [&](const Platica& Q) {
        long long previa = -1;
        for (const auto& m : Q.ms) {
            const long long h = hora_de(m);
            if (h < 0) continue;
            if (m.rol == "user" && previa >= 0 && h >= previa) pausas.push_back(static_cast<double>(h - previa));
            horas.push_back(h), previa = h;
        }
    };
    for (const auto& [id, Q] : platicas) mirar(Q);
    if (fantasma.ms.size()) mirar(fantasma);
    std::sort(horas.begin(), horas.end());
    const double u = rl::umbral_seguro(pausas);
    rl::Turno T;
    T.ahora = ahora;
    if (horas.empty()) return rl::linea(T);  // la primera vez: sin pausa, sesión nueva
    long long inicio = horas.front();
    for (size_t i = 1; i < horas.size(); ++i)
        if (static_cast<double>(horas[i] - horas[i - 1]) >= u) inicio = horas[i];
    const double global = static_cast<double>(ahora - horas.back());
    T.nueva_sesion = global >= u;
    T.sesion = T.nueva_sesion ? 0 : static_cast<double>(ahora - inicio);
    const long long previa = P.ms.empty() ? -1 : hora_de(P.ms.back());
    T.pausa = previa >= 0 ? static_cast<double>(ahora - previa) : global;
    T.otra_platica = previa < 0;
    // docs/92: lo que tardó la respuesta anterior = de su mensaje del usuario al final de la respuesta (con herramientas, el turno entero)
    if (O.reloj_respuesta && !P.ms.empty() && P.ms.back().rol == "assistant" && previa >= 0)
        for (size_t i = P.ms.size() - 1; i-- > 0;)
            if (P.ms[i].rol == "user") {
                const long long h = hora_de(P.ms[i]);
                if (h >= 0 && h <= previa) T.respuesta = static_cast<double>(previa - h), T.detalle = P.ms.back().motor;  // docs/93
                break;
            }
    return rl::linea(T);
}

// ----------------------------------------------------------------------------- RAG (docs/68): BM25 sobre trozos
struct Trozo {
    std::string fuente;  // nombre que se muestra
    int l0 = 0, l1 = 0;  // líneas (desde 1)
    std::string texto;
    std::unordered_map<std::string, int> tf;
    int largo = 0;
};
static const std::set<std::string>& vacias() {
    static const std::set<std::string> v = {
        "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un", "para", "con", "no", "una", "su", "al", "lo", "como", "mas", "pero",
        "sus", "le", "ya", "o", "este", "si", "porque", "esta", "entre", "cuando", "muy", "sin", "sobre", "tambien", "me", "hasta", "hay", "donde", "quien",
        "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante", "ellos", "e", "esto", "mi", "antes", "algunos",
        "unos", "yo", "otro", "otras", "otra", "el", "tanto", "esa", "estos", "mucho", "quienes", "nada", "muchos", "cual", "cuales", "poco", "ella", "estar",
        "estas", "algunas", "algo", "nosotros", "mis", "tu", "te", "ti", "tus", "ellas", "es", "son", "fue", "ser", "ha", "han", "dice", "dime", "que", "como",
        "cuanto", "cuantos", "the", "of", "and", "to", "in", "is", "it", "that", "for", "on", "with", "as", "are", "be", "this", "was", "by", "or", "an", "at"};
    return v;
}
// palabras en minúsculas y sin tildes
static std::vector<std::string> terminos(const std::string& s) {
    std::vector<std::string> r;
    std::string w;
    auto cerrar = [&] {
        if (w.size() >= 2 || (!w.empty() && std::isdigit(static_cast<unsigned char>(w[0]))))
            if (!vacias().count(w)) r.push_back(w);
        w.clear();
    };
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            if (std::isalnum(c) || c == '_') w += static_cast<char>(std::tolower(c));
            else cerrar();
            continue;
        }
        const size_t l = utf8_en(s, i);
        if (!l) { cerrar(); continue; }
        if (l == 2 && c == 0xC3) {
            const unsigned char d = static_cast<unsigned char>(s[i + 1]) & 0xDF;  // mayúsculas y minúsculas juntas (0x80–0x9F)
            const char m = d <= 0x85 ? 'a' : d == 0x87 ? 'c' : d <= 0x8B && d >= 0x88 ? 'e' : d <= 0x8F && d >= 0x8C ? 'i' : d == 0x91 ? 'n'
                         : d >= 0x92 && d <= 0x96 ? 'o' : d >= 0x99 && d <= 0x9C ? 'u' : 0;
            if (m) w += m;
            else w.append(s, i, l);
        } else if (l == 3 && c == 0xE2) cerrar();  // comillas, rayas, puntos suspensivos…
        else w.append(s, i, l);
        i += l - 1;
    }
    cerrar();
    return r;
}
static std::vector<Trozo> trocear(const std::string& fuente, const std::string& t) {
    std::vector<Trozo> v;
    Trozo a;
    a.fuente = fuente, a.l0 = 1;
    int linea = 1;
    auto cerrar = [&](int l1) {
        if (recortar(a.texto).empty()) { a.texto.clear(), a.l0 = l1 + 1; return; }
        a.l1 = l1;
        for (const auto& w : terminos(a.texto)) ++a.tf[w], ++a.largo;
        v.push_back(std::move(a));
        a = Trozo{};
        a.fuente = fuente, a.l0 = l1 + 1;
    };
    size_t i = 0;
    while (i < t.size()) {
        size_t e = t.find('\n', i);
        if (e == std::string::npos) e = t.size();
        std::string l = t.substr(i, e - i);
        while (l.size() > 1200) {  // líneas larguísimas (CSV de una línea, minificados)
            a.texto += cortar_utf8(l, 1200) + "\n";
            l.erase(0, cortar_utf8(l, 1200).size());
            if (a.texto.size() >= 1200) cerrar(linea), a.l0 = linea;
        }
        a.texto += l + "\n";
        if (a.texto.size() >= 800) cerrar(linea);
        ++linea, i = e + 1;
    }
    if (!a.texto.empty()) cerrar(linea - 1 < a.l0 ? a.l0 : linea - 1);
    return v;
}
static std::mutex m_rag;
static std::map<std::string, std::shared_ptr<const std::vector<Trozo>>> cache_trozos;  // clave: ruta|tamaño|fecha
static std::shared_ptr<const std::vector<Trozo>> trozos_de(const std::string& clave, const std::string& fuente, const std::function<bool(std::string&)>& texto) {
    {
        std::lock_guard<std::mutex> g(m_rag);
        auto it = cache_trozos.find(clave);
        if (it != cache_trozos.end()) return it->second;
    }
    std::string t;
    if (!texto(t)) return nullptr;
    auto p = std::make_shared<const std::vector<Trozo>>(trocear(fuente, t));
    std::lock_guard<std::mutex> g(m_rag);
    if (cache_trozos.size() > 4000) cache_trozos.clear();
    return cache_trozos[clave] = p;
}
// docs/130: lo leído que no es texto cuenta como vacío (y así queda en la caché: un PDF ilegible no se analiza en cada
// pregunta); sólo se vuelve a intentar lo que no se pudo LEER
static bool texto_biblioteca(const fs::path& r, std::string& t) {
    bool ok = false;
    std::string e;
    const std::string b = leer_archivo(r, &ok);
    if (!ok) return false;
    if (!texto_de(b, ruta_u8(r.filename()), t, e)) t.clear();
    return true;
}
// los archivos de la biblioteca (texto) con su clave
static std::vector<std::pair<fs::path, std::string>> archivos_biblioteca() {
    std::vector<std::pair<fs::path, std::string>> v;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(dir_biblioteca(), ec); !ec && it != fs::recursive_directory_iterator() && v.size() < 500; it.increment(ec)) {
        if (!it->is_regular_file(ec) || it->file_size(ec) > MAX_DOCUMENTO + (2u << 20)) continue;
        const auto t = it->last_write_time(ec).time_since_epoch().count();
        v.emplace_back(it->path(), ruta_u8(it->path()) + "|" + std::to_string(it->file_size(ec)) + "|" + std::to_string(t));
    }
    return v;
}
struct Coleccion {
    std::vector<std::shared_ptr<const std::vector<Trozo>>> partes;
    size_t n = 0;
};
// lo que se puede consultar desde la plática pid: sus adjuntos y la biblioteca
static Coleccion coleccion(const std::string& pid, bool con_biblioteca) {
    Coleccion C;
    std::vector<std::tuple<std::string, std::string, std::shared_ptr<std::string>>> adj;  // clave, nombre, texto en memoria
    {
        std::lock_guard<std::mutex> g(m_datos);
        if (const Platica* P = buscar_platica(pid))
            for (const auto& m : P->ms)
                for (const auto& a : m.adj)
                    adj.emplace_back(pid + "/" + a.archivo + "|" + std::to_string(a.bytes), a.nombre, a.texto);
    }
    for (const auto& [clave, nombre, txt] : adj) {
        const std::string archivo = clave.substr(pid.size() + 1, clave.rfind('|') - pid.size() - 1);
        auto p = trozos_de("adj:" + clave, nombre, [&, txt = txt](std::string& t) {
            if (txt) { t = *txt; return true; }
            bool ok;
            t = leer_archivo(dir_archivos(pid) / archivo, &ok);
            return ok;
        });
        if (p) C.partes.push_back(p), C.n += p->size();
    }
    if (con_biblioteca)
        for (const auto& [ruta, clave] : archivos_biblioteca()) {
            std::error_code ec;
            const std::string nombre = ruta_u8(fs::relative(ruta, dir_biblioteca(), ec));
            auto p = trozos_de("bib:" + clave, nombre, [r = ruta](std::string& t) { return texto_biblioteca(r, t); });
            if (p) C.partes.push_back(p), C.n += p->size();
        }
    return C;
}
// docs/75: el índice por líneas de lo mismo (adjuntos de la plática y biblioteca). Se guarda el último y se rehace sólo si
// cambió la lista de archivos, su tamaño o su fecha.
static std::shared_ptr<const rec::Indice> indice_lineas(const std::string& pid) {
    struct Fuente { std::string clave, nombre; std::function<bool(std::string&)> texto; };
    std::vector<Fuente> fs_;
    {
        std::lock_guard<std::mutex> g(m_datos);
        if (const Platica* P = buscar_platica(pid))
            for (const auto& m : P->ms)
                for (const auto& a : m.adj) {
                    const std::string archivo = a.archivo;
                    const std::shared_ptr<std::string> txt = a.texto;
                    fs_.push_back({"adj:" + pid + "/" + a.archivo + "|" + std::to_string(a.bytes), a.nombre, [pid, archivo, txt](std::string& t) {
                                       if (txt) { t = *txt; return true; }
                                       bool ok;
                                       t = leer_archivo(dir_archivos(pid) / archivo, &ok);
                                       return ok;
                                   }});
                }
    }
    for (const auto& [ruta, clave] : archivos_biblioteca()) {
        std::error_code ec;
        const fs::path r = ruta;
        fs_.push_back({"bib:" + clave, ruta_u8(fs::relative(ruta, dir_biblioteca(), ec)), [r](std::string& t) { return texto_biblioteca(r, t); }});
    }
    std::string clave;
    for (const auto& f : fs_) clave += f.clave + "\n";
    static std::mutex m_ind;
    static std::string clave_ind;
    static std::shared_ptr<const rec::Indice> ind;
    std::lock_guard<std::mutex> g(m_ind);
    if (ind && clave == clave_ind) return ind;
    auto I = std::make_shared<rec::Indice>();
    for (const auto& f : fs_) {
        std::string t;
        if (f.texto(t) && !t.empty()) I->anadir(f.nombre, std::move(t));
    }
    I->cerrar();
    clave_ind = clave, ind = I;
    return ind;
}
struct Hallazgo {
    const Trozo* t;
    double puntos;
    int cubre = 0, terminos = 0;  // palabras distintas de la consulta que aparecen en el trozo / que tiene la consulta
};
static std::vector<Hallazgo> buscar(const Coleccion& C, const std::string& consulta, size_t k) {
    std::vector<Hallazgo> r;
    const auto q = terminos(consulta);
    if (q.empty() || C.n == 0) return r;
    const std::set<std::string> qs(q.begin(), q.end());
    std::map<std::string, int> df;
    double largo = 0;
    for (const auto& p : C.partes)
        for (const auto& t : *p) {
            largo += t.largo;
            for (const auto& w : qs)
                if (t.tf.count(w)) ++df[w];
        }
    const double N = static_cast<double>(C.n), medio = std::max(1.0, largo / N), k1 = 1.2, b = 0.75;
    for (const auto& p : C.partes)
        for (const auto& t : *p) {
            double s = 0;
            int cubre = 0;
            for (const auto& w : qs) {
                auto it = t.tf.find(w);
                if (it == t.tf.end()) continue;
                ++cubre;
                const double idf = std::log(1.0 + (N - df[w] + 0.5) / (df[w] + 0.5)), f = it->second;
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * t.largo / medio));
            }
            if (s > 0) r.push_back({&t, s, cubre, static_cast<int>(qs.size())});
        }
    std::sort(r.begin(), r.end(), [](const Hallazgo& a, const Hallazgo& c) { return a.puntos > c.puntos; });
    if (r.size() > k) r.resize(k);
    return r;
}
static std::string cita(const Trozo& t) { return t.fuente + ":" + std::to_string(t.l0) + "–" + std::to_string(t.l1); }

// ----------------------------------------------------------------------------- el sistema
static const char* const CABECERA_HERRAMIENTAS =  // la de la plantilla oficial (chat_template.jinja de la familia)
    "# Tools\n\nYou have access to the following functions:\n\n<tools>";
static const char* const PIE_HERRAMIENTAS =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n"
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\n"
    "multiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner "
    "<function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide "
    "optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
    "answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
// docs/117: lo que cambia de un sistema a otro en lo que lee el modelo y en la tarjeta (en Windows, los textos de siempre)
#ifdef _WIN32
#define NG_CMD_DESC "Ejecuta un comando de PowerShell 5.1 en Windows, en la carpeta de trabajo, y devuelve lo que escribe (hasta 2 minutos). El usuario lo aprueba antes."
#define NG_CMD_PARAM "El comando o el guion de PowerShell."
#define NG_EQUIPO "Windows 10, PowerShell 5.1"
#define NG_SHELL "PowerShell"
#define NG_CAJA_LISTA "la carpeta de trabajo tiene etiqueta de integridad baja"
#define NG_BARRA "\\"
#define NG_TMP L"\\.tmp"
#else
#define NG_CMD_DESC "Ejecuta un comando de bash en Linux, en la carpeta de trabajo, y devuelve lo que escribe (hasta 2 minutos). El usuario lo aprueba antes. Corre en una caja: sólo ve la carpeta de trabajo y los programas del sistema, sólo escribe en la carpeta de trabajo y no tiene red. Para leer un archivo de fuera usa leer_archivo, no un comando."
#define NG_CMD_PARAM "El comando o el guion de bash."
#define NG_EQUIPO "Linux, bash"
#define NG_SHELL "bash"
#define NG_CAJA_LISTA "los comandos corren en su caja: sólo ven la carpeta de trabajo y el sistema, sin red"
#define NG_BARRA "/"
#define NG_TMP L"/.tmp"
#endif
// como «tool | tojson» de transformers: separadores «, » y «: », sin escapar lo que no es ASCII
static std::string herramienta_json(const char* nombre, const char* descripcion, const std::vector<std::tuple<const char*, const char*, const char*, bool>>& ps) {
    std::string r = "{\"type\": \"function\", \"function\": {\"name\": " + jstr(nombre) + ", \"description\": " + jstr(descripcion) +
                    ", \"parameters\": {\"type\": \"object\", \"properties\": {";
    std::string req;
    for (size_t i = 0; i < ps.size(); ++i) {
        const auto& [n, tipo, d, obligatorio] = ps[i];
        r += std::string(i ? ", " : "") + jstr(n) + ": {\"type\": " + jstr(tipo) + ", \"description\": " + jstr(d) + "}";
        if (obligatorio) req += std::string(req.empty() ? "" : ", ") + jstr(n);
    }
    return r + "}, \"required\": [" + req + "]}}}";
}
static std::wstring unidad_espacio;  // docs/83: con --aislar, «W:\» apunta a la carpeta de trabajo (o vacía); ver poner_unidad
static std::string herramientas() {
    std::string r = CABECERA_HERRAMIENTAS;
    std::vector<std::string> hs;
    for (const auto& h : {
             herramienta_json("buscar_documentos", "Busca en los archivos que el usuario adjuntó a esta plática y en la biblioteca de Quetzal. Devuelve los fragmentos más parecidos a la consulta, con su archivo y sus líneas.",
                              {{"consulta", "string", "Palabras clave o pregunta.", true}}),
             herramienta_json("leer_archivo", "Lee un archivo de texto o un documento (PDF, Word, Excel, PowerPoint, OpenDocument, EPUB). Sirve el nombre de un archivo adjunto, una ruta relativa a la carpeta de trabajo o una ruta completa. Devuelve las líneas numeradas.",
                              {{"ruta", "string", "Nombre o ruta del archivo.", true}, {"desde", "integer", "Primera línea (desde 1).", false}, {"hasta", "integer", "Última línea.", false}}),
             herramienta_json("listar_carpeta", "Lista los archivos y carpetas de una carpeta (por omisión, la carpeta de trabajo).",
                              {{"ruta", "string", "Ruta de la carpeta.", false}}),
             herramienta_json("escribir_archivo", "Escribe un archivo de texto (lo crea o lo reemplaza). El usuario lo aprueba antes.",
                              {{"ruta", "string", "Ruta del archivo (relativa a la carpeta de trabajo o completa).", true}, {"contenido", "string", "El texto completo del archivo.", true}}),
             herramienta_json("ejecutar_comando", NG_CMD_DESC,
                              {{"comando", "string", NG_CMD_PARAM, true}})})
        hs.push_back(h);
    if (O.confinar && (O.fuera || O.herramientas2)) {  // docs/79–80: la misma herramienta con parámetros de más (sustituye a la de arriba)
        std::vector<std::tuple<const char*, const char*, const char*, bool>> ps = {{"comando", "string", NG_CMD_PARAM, true}};
        std::string d = NG_CMD_DESC;
#ifndef _WIN32
        if (O.fuera) {  // docs/117 §6
            d = "Ejecuta un comando de bash en Linux, en la carpeta de trabajo, y devuelve lo que escribe (hasta 2 minutos). El usuario lo aprueba antes. Corre en una caja: sólo ve la carpeta de trabajo, "
                "los programas del sistema y lo que declares en «lee» y en «escribe», y no tiene red. De lo de fuera sólo se guarda lo declarado en «escribe», y se puede deshacer. Si basta con leer "
                "un archivo de fuera, usa leer_archivo, no un comando.";
            ps.emplace_back("lee", "string", "Sólo si el comando necesita LEER archivos o carpetas de fuera de la carpeta de trabajo sin cambiarlos: rutas completas (no «~»), una por línea; usa esas mismas rutas en el "
                                             "comando. Una carpeta incluye lo de dentro. Sólo de la carpeta personal del usuario, y nada oculto.", false);
            ps.emplace_back("escribe", "string", "Sólo si el comando escribe fuera de la carpeta de trabajo: rutas completas (no «~»), una por línea; usa esas mismas rutas en el comando. Un archivo (existente o nuevo) "
                                                 "se puede cambiar, crear o borrar; una carpeta (sin subcarpetas) permite crear archivos dentro. Sólo de la carpeta personal del usuario, y nada oculto.", false);
        }
#else
        if (O.aislar) d += " Sólo lee la carpeta de trabajo y lo del sistema, y no tiene red: para leer un archivo de fuera usa leer_archivo, no un comando.";
        if (O.fuera) {
            d += O.aislar ? " Escribe sólo en la carpeta de trabajo y en lo que declares en «escribe»: cualquier otra escritura la niega Windows. Lo de fuera se puede deshacer."
                          : " Puede leer todo el equipo, pero sólo escribe en la carpeta de trabajo y en lo que declares en «escribe»: cualquier otra escritura la niega Windows. Lo de fuera se puede deshacer.";  // el texto de docs/79, igual
            ps.emplace_back("escribe", "string", "Sólo si el comando escribe fuera de la carpeta de trabajo: rutas completas, una por línea. Un archivo (existente o nuevo) se puede cambiar, "
                                                 "crear o borrar; una carpeta (sin subcarpetas) permite crear archivos dentro. Nada del sistema, de programas ni de otros usuarios.", false);
        }
#endif
        if (O.herramientas2) ps.emplace_back("en_fondo", "boolean", "true para procesos largos: arranca y vuelve enseguida con un número de terminal (léela con leer_terminal).", false);
        if (O.libertad) {  // docs/83: la caja corre sin tarjeta; lo que la amplía se declara
            d = "Ejecuta un comando de PowerShell 5.1 en Windows, en la carpeta de trabajo, y devuelve lo que escribe (hasta 2 minutos). Corre en una caja: lee y escribe "
                "sólo la carpeta de trabajo y lo del sistema, y no tiene red. Dentro de la caja no hace falta pedir permiso: antes de cada comando se guarda un punto de "
                "restauración y el usuario puede devolver la carpeta a como estaba. Lo que sale de la caja se declara y lo aprueba el usuario: «lee» para leer archivos "
                "de fuera, «escribe» para escribir fuera (se puede deshacer), «red» para internet.";
            ps.emplace_back("lee", "string", "Sólo si el comando necesita LEER archivos o carpetas de fuera de la carpeta de trabajo: rutas completas, una por línea (una carpeta incluye lo de dentro). "
                                             "Nada de credenciales, navegadores ni del propio Quetzal.", false);
            ps.emplace_back("red", "boolean", "true sólo si el comando necesita internet (descargar, instalar paquetes, consultar una web). 127.0.0.1 sigue cerrado.", false);
        }
        if (!unidad_espacio.empty()) d += " En los comandos la carpeta de trabajo es también la unidad " + ruta_u8(fs::path(unidad_espacio)) + " (empiezan ahí; usa rutas relativas).";
        hs.back() = herramienta_json("ejecutar_comando", d.c_str(), ps);
    }
    if (O.confinar && O.herramientas2) {  // docs/80
        hs.push_back(herramienta_json("leer_terminal", "Devuelve lo que una terminal en segundo plano escribió desde la última lectura y si sigue viva.", {{"terminal", "integer", "El número de la terminal.", true}}));
        hs.push_back(herramienta_json("detener_terminal", "Para una terminal en segundo plano con todo lo que haya lanzado y devuelve su última salida.", {{"terminal", "integer", "El número de la terminal.", true}}));
        hs.push_back(herramienta_json("ejecutar_script", "Ejecuta un guion de PowerShell (.ps1, hasta 8 KB) de la carpeta de trabajo. El usuario aprueba esos bytes exactos: si el guion cambia antes de ejecutarse, no se ejecuta.",
                                      {{"ruta", "string", "Ruta del guion, relativa a la carpeta de trabajo.", true}, {"argumentos", "string", "Argumentos para el guion, como se escribirían en PowerShell.", false}}));
    }    if (O.transacciones)
        hs.push_back(herramienta_json("editar_archivo", "Cambia una parte de un archivo de texto de la carpeta de trabajo: sustituye el texto exacto de «buscar» (debe aparecer una sola vez) por «reemplazar». "
                                                        "Úsala en vez de reescribir el archivo entero. El usuario ve el cambio y lo aprueba antes; se puede deshacer.",
                                      {{"ruta", "string", "Ruta del archivo, relativa a la carpeta de trabajo.", true},
                                       {"buscar", "string", "El texto exacto que hay ahora, con las líneas que hagan falta para que sea único.", true},
                                       {"reemplazar", "string", "El texto que lo sustituye.", true},
                                       {"todas", "boolean", "true para sustituir todas las apariciones.", false}}));
    if (O.transacciones)
        hs.push_back(herramienta_json("buscar_en_archivo", "Busca un texto dentro de un archivo (adjunto, de la biblioteca o de la carpeta de trabajo) y devuelve las líneas que lo contienen, con su número "
                                                           "(como mucho 50). Úsala para localizar lo que vas a leer o a editar.",
                                      {{"ruta", "string", "Nombre o ruta del archivo.", true}, {"texto", "string", "El texto que se busca (no distingue mayúsculas).", true}}));
    if (O.subtareas)  // docs/88: el mismo sistema en la subtarea (así reutiliza la foto del motor); dentro de ella se niega
        hs.push_back(herramienta_json("subtarea", "Hace un encargo largo en un contexto aparte y te devuelve sólo su conclusión (unas 150 palabras). La subtarea no ve esta plática: "
                                                  "el encargo debe decir todo lo necesario (rutas, qué buscar, qué devolver). Tiene las mismas herramientas y permisos (salvo subtarea). "
                                                  "Úsala cuando el trabajo obligaría a leer mucho (muchos archivos o documentos largos) y sólo necesitas el resultado.",
                                      {{"encargo", "string", "Lo que tiene que hacer y qué debe devolver, completo y por sí mismo.", true}}));
    if (O.monitor)
        hs.push_back(herramienta_json("verificar", (std::string("Comprueba una condición sobre los archivos de la carpeta de trabajo o sobre el último comando, sin ejecutar nada. Úsala para confirmar que "
                                                                "lo que hiciste quedó hecho antes de decirlo. Formas: ") + ng::monitor::FORMAS_VALIDAS + ".").c_str(),
                                      {{"condicion", "string", "La condición, por ejemplo: existe(\"notas.txt\") y contiene(\"notas.txt\", \"listo\")", true}}));
    if (O.conectores)  // docs/96: una sola herramienta fija; los conectores aprobados no entran en el sistema (la foto sigue valiendo)
        hs.push_back(herramienta_json("conectores", "Usa, busca o describe los conectores (herramientas añadidas por el usuario, por ejemplo una calculadora exacta o la lectura de una web). "
                                                    "Para USAR uno: «usar» con su nombre completo «conector.herramienta» y, además, cada parámetro del conector con su nombre "
                                                    "(por ejemplo usar = conector.herramienta y, aparte, cada parámetro que pida). Si el mensaje trae una lista de conectores que pueden servir, úsalos así "
                                                    "sin buscarlos antes.",
                                      {{"usar", "string", "El nombre completo del conector que se quiere usar; sus parámetros van aparte, con sus nombres.", false},
                                       {"buscar", "string", "Lo que se quiere hacer, en palabras (vacío: todos).", false}, {"describir", "string", "El nombre de un conector, para ver sus parámetros.", false}}));
    for (const auto& h : hs) r += "\n" + h;
    return r + PIE_HERRAMIENTAS;
}
// el sistema: (herramientas) + el archivo + lo que Quetzal recuerda (las últimas entradas que quepan)
// docs/69: *corte = bytes de la parte fija (sin la memoria): el motor guarda allí una foto y un cambio de memoria sólo pasa la cola
static std::string sistema(bool con_memoria, bool agente, size_t* corte = nullptr) {
    if (corte) *corte = 0;
    std::string s = recortar(leer_archivo(O.sistema));
    if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF) s.erase(0, 3);
    if (s.empty()) s = "Eres Quetzal, un asistente de inteligencia artificial que funciona entero en este equipo, sin conexión a internet.";
    if (O.reloj) s += std::string("\n\n") + (O.reloj_respuesta ? ng::piezas::reloj::REGLA_CON_RESPUESTA : ng::piezas::reloj::REGLA);  // docs/92  // docs/78: no cambia nunca (la foto del sistema sigue valiendo)
    if (agente)
        s = herramientas() + "\n\n" + s +
            "\n\nModo agente: puedes usar las herramientas de arriba para trabajar en este equipo (" NG_EQUIPO "). Tu carpeta de trabajo es «" +
            ruta_u8(fs::absolute(dir_espacio())) +
            "»; las rutas relativas parten de ella. " +
            std::string(O.libertad ? "Lo que haces dentro de la carpeta de trabajo no pide permiso y el usuario lo puede deshacer; leer o escribir fuera de ella y la red "
                                     "los aprueba el usuario. Si rechaza algo, no insistas con lo mismo."
                                   : "El usuario aprueba cada comando y cada escritura antes de que se ejecute; si rechaza uno, no insistas con lo mismo.") +
            " Haz una llamada cada vez y espera su respuesta. Cuando tengas lo que necesitas, contesta en español sin más llamadas. Para los archivos "
            "adjuntos o de la biblioteca usa buscar_documentos o leer_archivo con su nombre. No inventes resultados de herramientas." +
            // docs/77: los pasos los decide el modelo; esto sólo le dice qué tiene
            std::string(O.transacciones ? " Para cambiar un archivo de la carpeta de trabajo usa editar_archivo con sólo lo que cambia (buscar_en_archivo te dice dónde está)." : "") +
            (O.monitor ? " Antes de dar una tarea por hecha, compruébala con verificar; si una llamada se rechaza o se niega, no la repitas igual." : "") +
            (O.monitor ? " Si la respuesta depende de un archivo o del equipo (cuántas líneas, qué contiene, qué hay en una carpeta), obtenla con una herramienta: no la supongas." : "") +
            (O.confinar && O.herramientas2 ? " Para procesos largos usa ejecutar_comando con en_fondo y luego leer_terminal." : "");
    if (!con_memoria || memoria.empty()) return s;
    std::vector<std::string> v;
    size_t total = 0;
    for (size_t i = memoria.size(); i-- > 0 && v.size() < 20;) {
        if (total + memoria[i].size() > 2500) break;
        total += memoria[i].size(), v.push_back(memoria[i]);
    }
    std::reverse(v.begin(), v.end());
    if (corte) *corte = s.size();
    s += "\n\nTu memoria de pláticas anteriores con este usuario (de la más antigua a la más reciente; úsala cuando venga al caso, sin recitarla):";
    for (const auto& l : v) s += "\n- " + l;
    return s;
}
static bool motor_sin_vision = false;  // docs/69: el motor respondió que no tiene torre visual
static bool imagen_visible(const Imagen& g) { return !motor_sin_vision && g.rw > 0 && g.rh > 0 && (g.rgb || !g.rgb_ruta.empty()); }
static std::string texto_modelo(const Mensaje& m) {
    if (m.rol == "tool" && O.reloj) return ng::piezas::reloj::neutralizar(m.texto);  // docs/78: una herramienta no puede fingir el reloj
    if (m.rol != "user") return m.texto;
    std::string t = m.reloj.empty() ? "" : m.reloj + "\n";  // docs/78: la primera línea del turno
    t += m.contexto.empty() ? "" : (O.reloj ? ng::piezas::reloj::neutralizar(m.contexto) : m.contexto) + "\n\n";
    t += m.guia.empty() ? "" : m.guia + "\n\n";  // docs/103: lo escribe la interfaz con su guía
    t += m.catalogo.empty() ? "" : m.catalogo + "\n\n";  // docs/96: lo escribe la interfaz con lo que el usuario aprobó
    t += O.reloj ? ng::piezas::reloj::neutralizar(m.texto) : m.texto;
    if (!m.adj.empty()) {
        t += std::string(t.empty() ? "" : "\n\n") + "[Archivos adjuntos: ";
        for (size_t i = 0; i < m.adj.size(); ++i)
            t += (i ? "; " : "") + m.adj[i].nombre + " (" + std::to_string(m.adj[i].lineas) + " líneas, " + std::to_string(m.adj[i].bytes) + " bytes)";
        t += "]";
    }
    if (!m.imgs.empty()) {
        t += std::string(t.empty() ? "" : "\n\n") + "[El usuario adjuntó " + std::to_string(m.imgs.size()) + (m.imgs.size() == 1 ? " imagen: " : " imágenes: ");
        for (size_t i = 0; i < m.imgs.size(); ++i)
            t += (i ? "; " : "") + m.imgs[i].nombre + " (" + std::to_string(m.imgs[i].ancho) + "×" + std::to_string(m.imgs[i].alto) + " px)";
        bool todas = true;
        for (const auto& g : m.imgs) todas = todas && imagen_visible(g);
        t += todas ? std::string(".]") : ". Alguna no te llegó (no puedes ver su contenido): si te preguntan por ella, dilo con claridad y no lo inventes.]";
    }
    return t;
}
static std::string sistema_json(const std::string& sis, size_t corte) {
    return "{\"rol\":\"system\",\"texto\":" + jstr(sis) + (corte ? ",\"corte\":" + std::to_string(corte) : std::string()) + "}";
}
static std::string mensajes_json(const std::string& sis, size_t corte, const std::vector<Mensaje>& ms, size_t desde, const std::string& extra_usuario = "") {
    std::string r = "[" + sistema_json(sis, corte);
    for (size_t i = desde; i < ms.size(); ++i) {
        r += ",{\"rol\":" + jstr(ms[i].rol) + ",\"texto\":" + jstr(texto_modelo(ms[i]));
        // docs/69: las imágenes que el modelo puede ver, en RGB (el motor las pone antes del texto, como la plantilla)
        std::string im;
        for (const auto& g : ms[i].imgs) {
            if (ms[i].rol != "user" || !imagen_visible(g)) continue;
            bool ok = true;
            const std::string px = g.rgb ? *g.rgb : leer_archivo(fs::path(ancho(g.rgb_ruta)), &ok);
            if (!ok || px.size() != static_cast<size_t>(g.rw) * g.rh * 3) continue;
            im += std::string(im.empty() ? "" : ",") + "{\"ancho\":" + std::to_string(g.rw) + ",\"alto\":" + std::to_string(g.rh) + ",\"rgb\":\"" + a_base64(px) + "\"}";
        }
        if (!im.empty()) r += ",\"imagenes\":[" + im + "]";
        r += "}";
    }
    if (!extra_usuario.empty()) r += ",{\"rol\":\"user\",\"texto\":" + jstr(extra_usuario) + "}";
    return r + "]";
}

// ----------------------------------------------------------------------------- el motor (cliente)
// pide al motor; con un cuerpo en trozos llama a al_trozo con cada uno (si devuelve false, se corta la conexión)
static bool pedir_motor(const std::string& metodo, const std::string& ruta, const std::string& cuerpo, int& estado, const std::function<bool(const std::string&)>& al_trozo,
                        std::string* todo = nullptr, DWORD espera_ms = 0) {
    estado = 0;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
#ifdef _WIN32
    SetHandleInformation(reinterpret_cast<HANDLE>(s), HANDLE_FLAG_INHERIT, 0);
#else
    fcntl(s, F_SETFD, FD_CLOEXEC);  // docs/116
#endif
    sockaddr_in d{};
    d.sin_family = AF_INET, d.sin_port = htons(static_cast<u_short>(O.motor)), d.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (espera_ms) ng::espera_socket(s, SO_RCVTIMEO, espera_ms);
    if (connect(s, reinterpret_cast<sockaddr*>(&d), sizeof d)) { closesocket(s); return false; }
    const std::string pet = metodo + " " + ruta + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(O.motor) + "\r\nContent-Type: application/json\r\nContent-Length: " +
                            std::to_string(cuerpo.size()) + "\r\nConnection: close\r\n\r\n" + cuerpo;
    bool ok = enviar_todo(s, pet);
    std::string b;
    std::vector<char> buf(16384);
    size_t fin = std::string::npos;
    while (ok && (fin = b.find("\r\n\r\n")) == std::string::npos) {
        const int k = recv(s, buf.data(), static_cast<int>(buf.size()), 0);
        if (k <= 0) ok = false;
        else b.append(buf.data(), static_cast<size_t>(k));
    }
    if (!ok) { closesocket(s); return false; }
    const std::string cab = minusculas(b.substr(0, fin));
    estado = std::atoi(b.substr(9, 3).c_str());
    const bool chunked = cab.find("transfer-encoding: chunked") != std::string::npos;
    std::string resto = b.substr(fin + 4);
    auto mas = [&]() {
        const int k = recv(s, buf.data(), static_cast<int>(buf.size()), 0);
        if (k <= 0) return false;
        resto.append(buf.data(), static_cast<size_t>(k));
        return true;
    };
    if (!chunked) {
        while (mas()) {}
        if (todo) *todo = resto;
        closesocket(s);
        return true;
    }
    for (;;) {
        size_t e;
        while ((e = resto.find("\r\n")) == std::string::npos)
            if (!mas()) { closesocket(s); return false; }
        const size_t n = std::strtoull(resto.substr(0, e).c_str(), nullptr, 16);
        resto.erase(0, e + 2);
        if (n == 0) break;
        while (resto.size() < n + 2)
            if (!mas()) { closesocket(s); return false; }
        const std::string t = resto.substr(0, n);
        resto.erase(0, n + 2);
        if (todo) *todo += t;
        if (!al_trozo(t)) { shutdown(s, SD_BOTH), closesocket(s); return false; }
    }
    closesocket(s);
    return true;
}
static std::string estado_motor() {
    int e = 0;
    std::string t;
    if (!pedir_motor("GET", "/api/estado", "", e, [](const std::string&) { return true; }, &t, 3000) || e != 200) return "null";
    return recortar(t);
}
// docs/93: lo que midió el motor de la última respuesta, en palabras para la línea del reloj: «560 tokens; claridad media 0,91, mínima 0,12;
// 87 % firmes». Sin metacognición en el motor (null), sólo los tokens. La claridad es Φ(margen/σ₀) de docs/71: la probabilidad de que el
// modelo sin cuantizar eligiera la misma palabra (0,5 = margen nulo, 1 = sin duda).
// docs/104 §8.7: la constancia del veto de la última respuesta (los tokens que el motor cambió, con la raíz de su árbol
// de Merkle): al registro de la interfaz y al mensaje, para poder auditar después qué hizo el motor y por qué
static std::string constancia_veto(const std::string& pid, int paso) {
    ng::json::Valor v;
    if (!ng::json::leer(estado_motor(), v) || !v.es_objeto()) return "";
    const ng::json::Valor* x = v["veto"];
    if (!x || !x->es_objeto() || !(*x)["cambios"] || (*x)["cambios"]->entero(0) <= 0) return "";
    std::string r = std::to_string((*x)["cambios"]->entero(0)) + " cambios del veto";
    if (const ng::json::Valor* ap = (*x)["apuntes"]; ap && ap->es_lista())
        for (const auto& a : ap->lista)
            if (a.es_cadena()) r += "\n" + a.texto, std::printf("[%s] paso %d · veto: %s\n", pid.c_str(), paso, a.texto.c_str());
    if (const ng::json::Valor* rz = (*x)["raiz"]; rz && rz->es_cadena())
        r += "\nraíz " + rz->texto + " (" + std::to_string((*x)["total"] ? (*x)["total"]->entero(0) : 0) + " apuntes desde que arrancó el motor)";
    std::fflush(stdout);  // el registro, al día aunque la interfaz se cierre de golpe
    return r;
}
static std::string medida_motor() {
    ng::json::Valor v;
    if (!ng::json::leer(estado_motor(), v) || !v.es_objeto()) return "";
    const ng::json::Valor* u = v["ultima"];
    const ng::json::Valor* n = u ? (*u)["tokens"] : nullptr;
    if (!n || n->entero(0) <= 0) return "";
    std::string r = std::to_string(n->entero(0)) + " tokens";
    const ng::json::Valor* mc = v["metacognicion"];
    if (mc && mc->es_objeto() && (*mc)["confianza_media"] && (*mc)["confianza_minima"] && (*mc)["firmes"]) {
        char b[160];
        std::snprintf(b, sizeof b, "; claridad media %.2f, mínima %.2f; %.0f %% firmes", (*mc)["confianza_media"]->num, (*mc)["confianza_minima"]->num, 100.0 * (*mc)["firmes"]->num);
        std::string s = b;
        for (char& ch : s) if (ch == '.') ch = ',';
        r += s;
    }
    // docs/108 §5 (--dudas si, motor 116): las palabras de esa respuesta donde más dudó y la que estuvo a punto de salir
    // en su lugar (piezas/dudas.hpp, en el motor). Hasta tres; sin dudas que contar no se añade nada.
    if (O.dudas)
        if (const ng::json::Valor* ds = v["dudas"]; ds && ds->es_lista()) {
            std::string d;
            int n = 0;
            for (const auto& x : ds->lista) {
                const ng::json::Valor* e = x["elegido"];
                const ng::json::Valor* o = x["otro"];
                const ng::json::Valor* c = x["claridad"];
                if (!e || !o || !c || !e->es_cadena() || !o->es_cadena() || !c->es_numero() || e->texto.empty() || o->texto.empty()) continue;
                // la línea del reloj es una sola línea entre corchetes: nada de saltos ni de corchetes que la cierren antes
                auto limpia = [](std::string t) {
                    for (char& ch : t)
                        if (ch == '\n' || ch == '\r' || ch == '\t' || ch == '[' || ch == ']') ch = ' ';
                    return t.size() > 40 ? std::string() : t;
                };
                const std::string el = limpia(e->texto), ot = limpia(o->texto);
                if (el.empty() || ot.empty()) continue;
                char b[32];
                std::snprintf(b, sizeof b, "%.2f", std::clamp(c->num, 0.0, 1.0));
                std::string cl = b;
                for (char& ch : cl) if (ch == '.') ch = ',';
                d += std::string(n ? ", " : "") + "«" + el + "» frente a «" + ot + "» (" + cl + ")";
                if (++n == 3) break;
            }
            if (n) r += "; donde más dudaste: " + d;
        }
    return r;
}
static bool aparcar_siguiente = false;  // docs/89: con m_motor tomado (una respuesta a la vez)
static bool continuar_siguiente = false;  // docs/106 (A5): la próxima petición sigue la respuesta del último mensaje (con m_motor)
// docs/106 (A5): por qué terminó la última respuesta del motor ("fin", "tope", "llamada", "bucle"…; "" si no lo dice: motor < 106)
static std::string fin_motor() {
    ng::json::Valor v;
    if (!ng::json::leer(estado_motor(), v) || !v.es_objeto()) return "";
    const ng::json::Valor* f = v["fin"];
    return f && f->es_cadena() ? f->texto : "";
}
// completar con la plática; si no cabe (413), sin los mensajes más antiguos (empezando siempre por uno del usuario)
static std::string firmas_conectores_json();  // docs/96 (C3), con los conectores
static double temperatura_mensaje = 0;        // docs/97: la que pidió la página para este mensaje (0 = el más probable); los resúmenes, siempre 0
static int tokens_mensaje = 0;                // docs/97: trozos que van llegando del motor en este mensaje (uno por token)
// docs/104 §8.5 (3): el veto del paso en curso (lo pone bucle_agente justo antes de completar y lo quita justo después)
struct VetoPaso {
    bool activo = false, sin_llamadas = false;
    std::vector<std::string> nombres, llamadas;
    std::vector<std::string> rechazadas;  // docs/106 §11: de «llamadas», las que el usuario rechazó (sólo para la constancia del motor ≥108)
};
static VetoPaso veto_paso;
static std::vector<std::string> herramientas_de_conectores();  // los nombres «c.h» de los aprobados (más abajo, con los conectores)
// los nombres de herramienta que el modelo tiene en el sistema («"function": {"name": "…"») más los de los conectores
static std::string veto_json(const std::string& sis) {
    if (!veto_paso.activo) return "";
    std::vector<std::string> validos;
    static const std::string MARCA = "{\"type\": \"function\", \"function\": {\"name\": \"";
    for (size_t p = sis.find(MARCA); p != std::string::npos; p = sis.find(MARCA, p + 1)) {
        const size_t a = p + MARCA.size(), b = sis.find('"', a);
        if (b != std::string::npos) validos.push_back(sis.substr(a, b - a));
    }
    if (O.conectores)
        for (auto& n : herramientas_de_conectores()) validos.push_back(std::move(n));
    auto lista = [](const std::vector<std::string>& v) {
        std::string r;
        for (const auto& x : v) r += (r.empty() ? "" : ",") + jstr(x);
        return "[" + r + "]";
    };
    return ",\"veto\":{\"validos\":" + lista(validos) + ",\"nombres\":" + lista(veto_paso.nombres) + ",\"llamadas\":" + lista(veto_paso.llamadas) +
           ",\"sin_llamadas\":" + (veto_paso.sin_llamadas ? "1" : "0") + (O.repetidas_contestar ? ",\"repetidas\":\"contestar\"" : "") +
           (O.repetidas_otra ? ",\"rechazadas\":" + lista(veto_paso.rechazadas) + ",\"rechazada_repetida\":\"otra\"" : "") + "}";  // docs/106 §11
}
static bool completar(const std::vector<Mensaje>& ms, const std::string& extra, int maxr, bool agente, const std::function<bool(const std::string&)>& al_trozo,
                      std::string& texto, std::string& error, size_t* desde_usado = nullptr) {
    std::string sis;
    size_t corte = 0;
    {
        std::lock_guard<std::mutex> g(m_datos);
        sis = sistema(true, agente, &corte);
    }
    const std::string llamadas = O.conectores && agente && maxr > 0 ? firmas_conectores_json() : std::string();  // docs/96: el motor las deja válidas
    for (size_t desde = 0; desde < ms.size() || (ms.empty() && desde == 0);) {
        int e = 0;
        texto.clear();
        // docs/89: la primera petición de una subtarea pide al motor que guarde en el SSD el estado de la madre
        const std::string cuerpo = "{\"mensajes\":" + mensajes_json(sis, corte, ms, desde, extra) + ",\"max\":" + std::to_string(maxr) + (aparcar_siguiente ? ",\"aparcar\":1" : "") + llamadas +
                                   (agente && maxr > 0 ? veto_json(sis) : std::string()) +  // docs/104 §8.5 (3)
                                   (temperatura_mensaje > 0 && maxr > 0 ? ",\"temperatura\":" + std::to_string(temperatura_mensaje) : std::string()) +
                                   (continuar_siguiente && maxr > 0 ? ",\"continuar\":1" : "") + "}";  // docs/106 (A5)
        aparcar_siguiente = false;
        bool lector = true;  // docs/128: ¿lo cortó quien lee (Detener) o se cayó el motor?
        const bool ok = pedir_motor("POST", "/api/completar", cuerpo, e, [&](const std::string& t) { return lector = al_trozo(t); }, &texto);
        if (e == 400 && texto.find("torre visual") != std::string::npos && !motor_sin_vision) {  // docs/69: un motor sin --visual
            motor_sin_vision = true;
            continue;
        }
        if (e == 413) {
            size_t d = desde + 2;
            while (d < ms.size() && ms[d].rol != "user") ++d;
            if (d >= ms.size() && extra.empty()) break;
            desde = d;
            continue;
        }
        if (desde_usado) *desde_usado = desde;
        if (!ok && e == 200 && !lector) return true;  // cortado por quien lee (Detener)
        if (!ok && e == 200) { error = "el motor se cerró a la mitad de la respuesta"; return false; }
        if (!ok) { error = "el motor no responde (¿está en marcha?)"; return false; }
        if (e != 200) { error = "el motor respondió " + std::to_string(e) + ": " + recortar(texto); return false; }
        return true;
    }
    error = "el mensaje no cabe en el contexto del motor";
    return false;
}
// prepara en el motor el sistema con la memoria de ahora (así la plática siguiente no lo calcula al escribir)
static void preparar(bool agente = false) {
    std::string sis;
    size_t corte = 0;
    {
        std::lock_guard<std::mutex> g(m_datos);
        sis = sistema(true, agente, &corte);
    }
    int e = 0;
    std::string t;
    pedir_motor("POST", "/api/completar", "{\"mensajes\":[" + sistema_json(sis, corte) + "],\"max\":0}", e, [](const std::string&) { return true; }, &t);
    std::printf("[preparado el sistema%s con %zu recuerdos: %d %s]\n", agente ? " del agente" : "", memoria.size(), e, recortar(t).c_str());
}

// ----------------------------------------------------------------------------- modelos (docs/69)
// El catálogo (modelos\catalogo.json): los modelos que Quetzal sabe usar, cada uno con sus archivos (tamaño y CRC32C)
// y la liga de descarga (Hugging Face: nuestro formato ya hecho, no hay que cuantizar). La interfaz arranca el motor
// del modelo elegido, descarga lo que falta (WinHTTP, siguiendo donde se quedó: «.parte») y comprueba el CRC32C de
// cada archivo antes de darlo por bueno. Nunca borra: un archivo con el CRC mal se renombra a «.crc_malo».
struct ArchivoModelo {
    std::string nombre;
    uint64_t bytes = 0;
    uint32_t crc = 0;
};
struct ModeloCat {
    std::string id, nombre, carpeta, indice, tokenizador, visual, opciones, sistema, parametros, huella, liga, notas;
    std::string respaldo;  // docs/70: opciones de arranque si `opciones` es «auto» y no está el agente de equipo
    // docs/106 (A3): la huella de arranque que debe dar el motor con este modelo y estas opciones. Con ella, el motor
    // arranca con --huella-arranque y la página avisa si no coincide (otro motor, otro modelo, otras opciones o un parche).
    std::string huella_arranque;
    std::vector<ng::plan::Calidad> calidades;  // docs/123
    int contexto = 8192;   // docs/102: --max-contexto del motor (campo «contexto» del catálogo; sin él, 8192 como antes)
    std::vector<ArchivoModelo> archivos;
};
static std::vector<ModeloCat> catalogo;
static std::string modelo_activo;
static std::mutex m_modelos;
static struct {
    std::string id, archivo, estado, error;  // estado: «bajando», «comprobando», «listo», «error», «cancelado»
    uint64_t hecho = 0, total = 0, archivo_hecho = 0, archivo_total = 0;
    bool activa = false, cancelar = false;
} descarga;  // con m_modelos
#ifdef _WIN32
static HANDLE motor_proceso = nullptr;  // el motor que arrancó esta interfaz (si lo arrancó)
#else
static pid_t motor_pid = 0;  // docs/116: lo mismo en Linux
#endif
// docs/128: calidad de los pesos elegida en la página: «auto» (según la RAM), «normal» o el nombre de una de las del catálogo.
// Se guarda en <datos>/calidad.txt y vale al arrancar el motor; con m_modelos
static std::string calidad_pedida = "auto";
static std::string motor_exe;            // --motor-exe: con él, la interfaz arranca y cambia el motor

__attribute__((target("sse4.2"))) static uint32_t crc32c_mas(uint32_t c, const char* p, size_t n) {
    c = ~c;
    while (n >= 8) {
        uint64_t x;
        std::memcpy(&x, p, 8);
        c = static_cast<uint32_t>(_mm_crc32_u64(c, x));
        p += 8, n -= 8;
    }
    while (n--) c = _mm_crc32_u8(c, static_cast<unsigned char>(*p++));
    return ~c;
}
// CRC32C de un archivo entero (por trozos de 8 MB); avance: bytes leídos
static bool crc_archivo(const fs::path& r, uint32_t& crc, const std::function<void(uint64_t)>& avance = nullptr) {
    std::ifstream f(r, std::ios::binary);
    if (!f) return false;
    std::vector<char> b(8u << 20);
    crc = 0;
    uint64_t n = 0;
    while (f) {
        f.read(b.data(), static_cast<std::streamsize>(b.size()));
        const size_t k = static_cast<size_t>(f.gcount());
        if (!k) break;
        crc = crc32c_mas(crc, b.data(), k), n += k;
        if (avance) avance(n);
    }
    return true;
}
static fs::path ruta_modelo(const ModeloCat& M, const std::string& a) { return fs::path(ancho(M.carpeta)) / fs::path(ancho(a)); }
static void cargar_catalogo(const std::string& ruta) {
    Valor v;
    if (!ng::json::leer(leer_archivo(fs::path(ancho(ruta))), v) || !v["modelos"] || !v["modelos"]->es_lista()) {
        std::printf("sin catálogo de modelos (%s)\n", ruta.c_str());
        return;
    }
    for (const Valor& m : v["modelos"]->lista) {
        ModeloCat M;
        M.id = cad(m["id"]), M.nombre = cad(m["nombre"]), M.carpeta = cad(m["carpeta"]), M.indice = cad(m["indice"]), M.tokenizador = cad(m["tokenizador"]);
        M.visual = cad(m["visual"]), M.opciones = cad(m["opciones"]), M.sistema = cad(m["sistema"]), M.parametros = cad(m["parametros"]), M.huella = cad(m["huella"]);
        M.liga = cad(m["liga"]), M.notas = cad(m["notas"]), M.respaldo = cad(m["opciones_respaldo"]), M.huella_arranque = cad(m["huella_arranque"]);
        if (const Valor* c = m["calidades"]; c && c->es_lista())  // docs/123
            for (const Valor& x : c->lista) {
                ng::plan::Calidad q{cad(x["nombre"]), cad(x["indice"]), cad(x["huella"]), x["ram_minima"] ? static_cast<int>(x["ram_minima"]->natural(0)) : 0};
#ifndef _WIN32
                std::replace(q.indice.begin(), q.indice.end(), '\\', '/');
#endif
                if (!q.indice.empty()) M.calidades.push_back(std::move(q));
            }
#ifndef _WIN32
        // docs/116: los catálogos se escriben en Windows («modelos\\qwen4»); en Linux «\» sería parte del nombre
        for (std::string* r : {&M.carpeta, &M.indice, &M.tokenizador, &M.visual, &M.sistema}) std::replace(r->begin(), r->end(), '\\', '/');
#endif
        if (const Valor* c = m["contexto"]; c && c->es_numero() && std::isfinite(c->num))
            M.contexto = static_cast<int>(std::clamp(c->num, 512.0, 262144.0));
        if (const Valor* a = m["archivos"]; a && a->es_lista())
            for (const Valor& x : a->lista) {
                ArchivoModelo f;
                f.nombre = cad(x["nombre"]), f.bytes = x["bytes"] ? x["bytes"]->natural(0) : 0;
                f.crc = static_cast<uint32_t>(std::strtoul(cad(x["crc32c"]).c_str(), nullptr, 16));
                if (!f.nombre.empty() && f.nombre.find("..") == std::string::npos) M.archivos.push_back(f);
            }
        if (!M.id.empty() && nombre_seguro(M.id)) catalogo.push_back(std::move(M));
    }
    const std::string guardado = recortar(leer_archivo(fs::path(O.datos) / "modelo.txt"));
    if (const std::string q = recortar(leer_archivo(fs::path(O.datos) / "calidad.txt")); !q.empty()) calidad_pedida = q;  // docs/128
    modelo_activo = catalogo.empty() ? "" : catalogo.front().id;
    for (const auto& M : catalogo)
        if (M.id == guardado) modelo_activo = guardado;
}
static const ModeloCat* buscar_modelo(const std::string& id) {
    for (const auto& M : catalogo)
        if (M.id == id) return &M;
    return nullptr;
}
// bytes que faltan (por tamaño: un archivo del tamaño justo se da por bueno; el CRC se comprueba al descargarlo)
static uint64_t faltan(const ModeloCat& M, int* n = nullptr) {
    uint64_t f = 0;
    int k = 0;
    for (const auto& a : M.archivos) {
        std::error_code ec;
        const uint64_t t = fs::file_size(ruta_modelo(M, a.nombre), ec);
        if (ec || t != a.bytes) f += a.bytes, ++k;
    }
    if (n) *n = k;
    return f;
}
static std::string nombre_activo() {
    std::lock_guard<std::mutex> g(m_modelos);
    const ModeloCat* M = buscar_modelo(modelo_activo);
    return M ? M->nombre : "";
}
static std::string modelos_json() {
    std::lock_guard<std::mutex> g(m_modelos);
    std::string r = "{\"activo\":" + jstr(modelo_activo) + ",\"gestiona_motor\":" + (motor_exe.empty() ? "false" : "true") + ",\"modelos\":[";
    for (size_t i = 0; i < catalogo.size(); ++i) {
        const auto& M = catalogo[i];
        int n = 0;
        uint64_t total = 0;
        for (const auto& a : M.archivos) total += a.bytes;
        const uint64_t f = faltan(M, &n);
        r += std::string(i ? "," : "") + "{\"id\":" + jstr(M.id) + ",\"nombre\":" + jstr(M.nombre) + ",\"parametros\":" + jstr(M.parametros) + ",\"notas\":" + jstr(M.notas) +
             ",\"bytes\":" + std::to_string(total) + ",\"faltan\":" + std::to_string(f) + ",\"archivos_faltan\":" + std::to_string(n) + ",\"archivos\":" +
             std::to_string(M.archivos.size()) + ",\"liga\":" + jstr(M.liga) + ",\"vision\":" + (M.visual.empty() ? "false" : "true") + ",\"calidades\":[";
        std::error_code ec;
        for (size_t k = 0; k < M.calidades.size(); ++k)  // docs/128
            r += std::string(k ? "," : "") + "{\"nombre\":" + jstr(M.calidades[k].nombre) + ",\"ram_minima\":" + std::to_string(M.calidades[k].ram_minima) +
                 ",\"instalada\":" + (fs::exists(fs::path(ancho(M.calidades[k].indice)), ec) ? "true" : "false") + "}";
        r += "]}";
    }
    r += "],\"calidad\":" + jstr(calidad_pedida) + ",\"descarga\":{\"id\":" + jstr(descarga.id) + ",\"archivo\":" + jstr(descarga.archivo) + ",\"estado\":" + jstr(descarga.estado) + ",\"error\":" + jstr(descarga.error) +
         ",\"hecho\":" + std::to_string(descarga.hecho) + ",\"total\":" + std::to_string(descarga.total) + ",\"activa\":" + (descarga.activa ? "true" : "false") + "}}";
    return r;
}

// docs/70: el agente de equipo (build\agente.exe, junto al motor) decide las opciones de arranque cuando el catálogo dice
// «auto»: si el equipo puede correr el modelo, con cuánta RAM, y por qué no cuando no puede.
static std::string motor_aviso;  // por qué no se arrancó el motor (vacío = nada que decir); con m_aviso
static std::mutex m_aviso;
static std::mutex m_arranque;  // un solo arranque del motor a la vez (inicio, cambio de modelo y reintento)
static void poner_aviso(const std::string& s) {
    std::lock_guard<std::mutex> g(m_aviso);
    motor_aviso = s;
}
// docs/125: vigilar el motor. Si se cierra al cargar, la página dice por qué; con los ajustes al equipo puestos se intenta una vez
// con lo de siempre (respaldo). Las líneas del motor se guardan sólo mientras carga: después pueden llevar palabras de las pláticas.
static std::atomic<int> motor_vez{0};          // cada arranque o parada pedida cambia el número: el vigilante de antes se retira
static std::atomic<bool> motor_respaldo{false}, motor_caido{false};
static std::mutex m_lineas;
static std::string motor_lineas;  // lo que escribió al cargar
static std::string leer_aviso() {
    std::lock_guard<std::mutex> g(m_aviso);
    return motor_aviso;
}
static std::string leer_lineas() {
    std::lock_guard<std::mutex> g(m_lineas);
    return motor_lineas;
}
// docs/106 (A3): la huella de arranque del motor frente a la del catálogo. "" si coinciden o el catálogo no da ninguna;
// si no, el aviso para la página. Con el motor ocupado o parado (mot = "null") vale el último aviso calculado.
static std::string aviso_huella(const std::string& mot) {
    static std::mutex m;
    static std::string ultimo;
    std::lock_guard<std::mutex> g(m);
    if (mot == "null") return ultimo;
    std::string esperada;
    {
        std::lock_guard<std::mutex> gm(m_modelos);
        if (const ModeloCat* M = buscar_modelo(modelo_activo)) esperada = M->huella_arranque;
    }
    Valor v;
    const Valor* h = !esperada.empty() && ng::json::leer(mot, v) && v.es_objeto() ? v["huella_arranque"] : nullptr;
    std::string a;
    if (esperada.empty()) a.clear();
    else if (!h || !h->es_cadena()) a = "el motor no comprobó su huella al arrancar (es anterior al 106 o no lo arrancó esta interfaz)";
    else if (h->texto != esperada)
        a = "el motor dio la huella de arranque " + h->texto + " y el catálogo espera " + esperada + ": el motor, el modelo, sus opciones o un parche no son los del catálogo";
    if (a != ultimo) std::printf("[huella de arranque: %s]\n", a.empty() ? "coincide con la del catálogo" : a.c_str());
    return ultimo = a;
}
#ifndef _WIN32
// docs/116: la línea de órdenes se parte como la arma esta interfaz (comillas dobles agrupan; sin escapes: ninguna
// ruta del catálogo lleva comillas) y se lanza con posix_spawn, sin shell en medio.
static std::vector<std::string> partir_orden(const std::string& l) {
    std::vector<std::string> v;
    std::string a;
    bool dentro = false, hay = false;
    for (char ch : l) {
        if (ch == '"') dentro = !dentro, hay = true;
        else if (ch == ' ' && !dentro) {
            if (hay) v.push_back(a), a.clear(), hay = false;
        } else a += ch, hay = true;
    }
    if (hay) v.push_back(a);
    return v;
}
// fd_salida >= 0: la salida y los errores del hijo van ahí; -1: hereda los de la interfaz. 0 si no se pudo lanzar.
static pid_t lanzar_orden(const std::string& linea, int fd_salida) {
    const std::vector<std::string> v = partir_orden(linea);
    if (v.empty()) return 0;
    std::vector<char*> argv;
    for (const auto& x : v) argv.push_back(const_cast<char*>(x.c_str()));
    argv.push_back(nullptr);
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (fd_salida >= 0) {
        posix_spawn_file_actions_adddup2(&fa, fd_salida, 1);
        posix_spawn_file_actions_adddup2(&fa, fd_salida, 2);
    }
    pid_t pid = 0;
    const int e = posix_spawn(&pid, argv[0], &fa, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    return e == 0 ? pid : 0;
}
// espera al hijo hasta ms milisegundos; true si terminó (y deja su código)
static bool esperar_hijo(pid_t pid, DWORD ms, DWORD* codigo = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        int st = 0;
        const pid_t r = waitpid(pid, &st, WNOHANG);
        if (r == pid || (r < 0 && errno == ECHILD)) {
            if (codigo) *codigo = r == pid && WIFEXITED(st) ? static_cast<DWORD>(WEXITSTATUS(st)) : 1;
            return true;
        }
        if (std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(ms)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}
static bool capturar(const std::wstring& linea, std::string& salida, DWORD& codigo, DWORD espera_ms = 30000) {
    int p[2];
    if (pipe2(p, O_CLOEXEC) != 0) return false;
    const pid_t pid = lanzar_orden(estrecho(linea), p[1]);
    ::close(p[1]);
    salida.clear(), codigo = 1;
    if (!pid) { ::close(p[0]); return false; }
    const auto t0 = std::chrono::steady_clock::now();
    bool termino = true;
    char b[4096];
    for (;;) {  // se lee mientras corre: un hijo que escriba mucho no se queda bloqueado
        pollfd q{p[0], POLLIN, 0};
        const int k = poll(&q, 1, 100);
        if (k > 0) {
            const ssize_t n = ::read(p[0], b, sizeof b);
            if (n > 0) { salida.append(b, static_cast<size_t>(n)); continue; }
            if (n == 0) break;  // fin: el hijo cerró su salida
        }
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(espera_ms)) { termino = false; break; }
    }
    ::close(p[0]);
    if (!termino) kill(pid, SIGKILL);  // el que acabamos de lanzar
    const bool fin = esperar_hijo(pid, termino ? espera_ms : 5000, &codigo);
    return termino && fin;
}
#else
// ejecuta una línea de órdenes sin ventana y recoge su salida; false si no pudo lanzarla o no terminó a tiempo (se acaba)
static bool capturar(const std::wstring& linea, std::string& salida, DWORD& codigo, DWORD espera_ms = 30000) {
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 1 << 16)) return false;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si{};
    si.cb = sizeof si, si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW, si.wShowWindow = SW_HIDE;
    si.hStdOutput = wr, si.hStdError = wr, si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    std::wstring cmd = linea;
    const BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(wr);
    if (!ok) { CloseHandle(rd); return false; }
    CloseHandle(pi.hThread);
    const bool termino = WaitForSingleObject(pi.hProcess, espera_ms) == WAIT_OBJECT_0;
    if (!termino) TerminateProcess(pi.hProcess, 1);  // el que acabamos de lanzar
    char b[4096];
    DWORD n = 0;
    salida.clear();
    while (ReadFile(rd, b, sizeof b, &n, nullptr) && n) salida.append(b, n);
    codigo = 1;
    GetExitCodeProcess(pi.hProcess, &codigo);
    CloseHandle(pi.hProcess), CloseHandle(rd);
    return termino;
}
#endif
// opts: las opciones del motor que dio el agente (o el respaldo del catálogo si no hay agente); false con el motivo en aviso
static bool opciones_auto(const ModeloCat& M, std::string& opts, std::string& aviso) {
#ifdef _WIN32
    const fs::path ag = fs::path(ancho(motor_exe)).parent_path() / L"agente.exe";
#else
    const fs::path ag = fs::path(ancho(motor_exe)).parent_path() / L"agente";  // docs/116
#endif
    std::error_code ec;
    if (!fs::exists(ag, ec)) {
        if (!M.respaldo.empty()) {
            opts = M.respaldo;
            std::printf("[sin agente.exe junto al motor: se usan las opciones de respaldo del catálogo: %s]\n", opts.c_str());
            return true;
        }
        aviso = "falta agente.exe junto al motor (el agente de equipo) y el catálogo no trae opciones de respaldo";
        return false;
    }
    std::string sal;
    DWORD cod = 0;
    if (!capturar(L"\"" + ag.wstring() + L"\" --indice \"" + ancho(M.indice) + L"\"", sal, cod)) { aviso = "el agente de equipo no contestó"; return false; }
    std::string ops, motivos;
    std::stringstream ss(sal);
    std::string l;
    const std::string punto = "  · ";  // «  · motivo» (el punto medio es UTF-8)
    while (std::getline(ss, l)) {
        while (!l.empty() && (l.back() == '\r' || l.back() == '\n')) l.pop_back();
        if (l.rfind("OPCIONES: ", 0) == 0) ops = l.substr(10);
        else if (l.rfind(punto, 0) == 0) motivos += (motivos.empty() ? "" : " ") + l.substr(punto.size());
    }
    if (cod == 0 && !ops.empty()) {
        for (char ch : ops)  // sólo opciones de motor: letras, cifras, espacios y guiones
            if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == ' ' || ch == '-' || ch == '_' || ch == '.')) { aviso = "el agente dio opciones no válidas"; return false; }
        opts = ops;
        return true;
    }
    if (cod == 2) aviso = motivos.empty() ? "este equipo no puede correr el modelo" : motivos;
    else aviso = "el agente de equipo falló (código " + std::to_string(cod) + ")" + (sal.empty() ? "" : ": " + sal.substr(0, 200));
    return false;
}

// docs/97: aceleración GPU pedida desde la página; se guarda en <datos>/gpu.txt («si» o «no») y vale al arrancar el motor
static bool gpu_pedida = false;
// el motor: parar (le pide que salga) y arrancar el del modelo elegido
static void parar_motor() {
    ++motor_vez;
    int e = 0;
    std::string t;
    const bool oyo = pedir_motor("POST", "/api/salir", "{}", e, [](const std::string&) { return true; }, &t, 5000);
    // docs/128: mientras carga no oye; antes se le soltaba y quedaban dos motores cargando a la vez. Es nuestro proceso: se termina
#ifdef _WIN32
    if (motor_proceso) {
        if (WaitForSingleObject(motor_proceso, oyo ? 60000 : 0) == WAIT_TIMEOUT) TerminateProcess(motor_proceso, 1), WaitForSingleObject(motor_proceso, 30000);
        CloseHandle(motor_proceso), motor_proceso = nullptr;
    } else
#else
    if (motor_pid) {
        if (!esperar_hijo(motor_pid, oyo ? 60000 : 0)) kill(motor_pid, SIGKILL), esperar_hijo(motor_pid, 30000);
        motor_pid = 0;
    } else
#endif
        for (int i = 0; i < 60 && estado_motor() != "null"; ++i) Sleep(1000);
}
// docs/124: el motor corre en la misma carpeta que la interfaz; en Windows se le da la ruta tal cual (relativa si lo era), porque la
// completa puede llevar letras que su línea de órdenes, que no es UTF-8, no representa («C:\Users\José\...»)
static fs::path ruta_motor(const fs::path& p) {
#ifdef _WIN32
    return p;
#else
    std::error_code ec;
    return fs::absolute(p, ec);
#endif
}
static bool arrancar_motor(const ModeloCat& M, std::string& err);
static std::string causa_motor(long codigo) {
    std::string ult;
    {
        std::lock_guard<std::mutex> g(m_lineas);
        std::istringstream s(motor_lineas);
        for (std::string l; std::getline(s, l);)
            if (l.find_first_not_of(" \r\t") != std::string::npos) ult = l;
    }
    while (!ult.empty() && (ult.back() == '\r' || ult.back() == ' ')) ult.pop_back();
    char b[64];
    std::snprintf(b, sizeof b, "código %lX", static_cast<unsigned long>(codigo) & 0xFFFFFFFFul);
    std::string s = b;
#ifndef _WIN32
    if (codigo >= 0x100) {  // docs/128: lo terminó una señal
        const int sg = static_cast<int>(codigo - 0x100);
        s = "señal " + std::to_string(sg) + (sg == SIGKILL ? ": lo cerró el sistema, casi siempre por falta de memoria" : sg == SIGILL ? ": el procesador no tiene una instrucción que hace falta (AVX2 o FMA)" : sg == SIGBUS ? ": no se pudo leer el disco" : "");
    }
#endif
#ifdef _WIN32
    switch (static_cast<unsigned long>(codigo)) {
        case 0xC000001Dul: s += ": el procesador no tiene una instrucción que hace falta (AVX2 o FMA)"; break;
        case 0xC0000135ul: s += ": falta un componente de Windows (DLL)"; break;
        case 0xC0000005ul: s += ": error de memoria"; break;
        case 0xC0000017ul: case 0xC000012Dul: s += ": Windows se quedó sin memoria"; break;
        case 0xC0000006ul: s += ": no se pudo leer el disco"; break;
        default: break;
    }
#endif
    return s + (ult.empty() ? "" : "; lo último que dijo: " + ult.substr(0, 300));
}
// el motor terminó sin que se le pidiera (vez = la de su arranque)
static void motor_termino(int vez, long codigo, bool contesto) {
    if (motor_vez != vez) return;
    const std::string por = causa_motor(codigo);
    std::printf("[el motor se cerró (%s)]\n", por.c_str());
    std::fflush(stdout);
#ifdef _WIN32
    const bool a_mano = static_cast<unsigned long>(codigo) == 0xC000013Aul;  // cerraron su ventana
#else
    const bool a_mano = false;
#endif
    motor_caido = true;
    if (a_mano) { poner_aviso("Se cerró la ventana del motor (qwen4). Cierra Quetzal y vuelve a abrirlo."); return; }
    if (!contesto && (O.elastica || O.calidad || gpu_pedida) && !motor_respaldo.exchange(true)) {
        std::lock_guard<std::mutex> arranque(m_arranque);
        if (motor_vez != vez) return;
        ModeloCat M;
        {
            std::lock_guard<std::mutex> g(m_modelos);
            const ModeloCat* p = buscar_modelo(modelo_activo);
            if (!p) return;
            M = *p;
        }
        std::printf("[se vuelve a arrancar sin los ajustes al equipo (docs/125)]\n");
        std::string err;
        if (arrancar_motor(M, err)) return;
        poner_aviso(err);
        return;
    }
#ifdef _WIN32
    poner_aviso("El motor se cerró (" + por + "). Cierra Quetzal y vuelve a abrirlo; si se repite, abre DIAGNOSTICO y manda el resultado.");
#else
    poner_aviso("El motor se cerró (" + por + "). Cierra Quetzal y vuelve a abrirlo; si se repite, copia lo que salió en la terminal y cuéntalo en Issues.");
#endif
}
static bool arrancar_motor(const ModeloCat& M, std::string& err) {
    if (motor_exe.empty()) { err = "la interfaz no gestiona el motor (falta --motor-exe)"; return false; }
    if (faltan(M) > 0) { err = "faltan archivos del modelo: descárgalos en el panel «Modelos»"; poner_aviso(err); return false; }  // docs/128: antes la página decía «cargando» para siempre
    const int vez = ++motor_vez;
    motor_caido = false;
    {
        std::lock_guard<std::mutex> g(m_lineas);
        motor_lineas.clear();
    }
    std::string opts = M.opciones;
    if (opts == "auto") {  // docs/70
        std::string aviso;
        if (!opciones_auto(M, opts, aviso)) { poner_aviso(aviso), err = aviso; return false; }
        std::printf("[agente de equipo: %s]\n", opts.c_str());
    }
    std::error_code ec;
    int contexto = M.contexto;
    const bool gpu_ahora = gpu_pedida && !motor_respaldo;  // docs/128: el segundo intento va sólo con el procesador
    bool hay_video = false;                                // docs/120
    std::string pedida;
    {
        std::lock_guard<std::mutex> g(m_modelos);
        pedida = calidad_pedida;
    }
    std::string indice = M.indice;
    if (const size_t k = opts.find("--ram auto"); k != std::string::npos) {  // docs/114: RAM y contexto según el equipo (nucleo/plan_equipo.hpp)
        auto Pe = ng::perfil::leer(ruta_u8(fs::absolute(fs::path(ancho(M.carpeta)), ec)));
        if (const char* s = std::getenv("NG_ENSAYO_RAM_MB")) Pe.ram_total = static_cast<uint64_t>(std::max(0.0, std::atof(s))) << 20;  // docs/123: ensayar el plan de otro equipo
        const auto L = ng::plan::planificar(Pe, {}, true);
        if (!L.corre) {
            std::string m;
            for (const auto& x : L.motivos) m += (m.empty() ? "" : "; ") + x;
            err = "este equipo no puede correr el modelo: " + m;
            poner_aviso(err);
            return false;
        }
        const int ram = motor_respaldo ? std::min(L.ram_mb, 2331) : L.ram_mb;  // docs/125: la medida en el equipo de referencia
        opts.replace(k, 10, "--ram " + std::to_string(ram));
        contexto = std::min(contexto, L.contexto);
        hay_video = hay_video || L.probar_video;
        std::printf("[equipo: %d núcleos de rendimiento, %s de RAM → --ram %d, contexto %d (los hilos los elige el motor ≥131)]\n", L.hilos,
                    ng::perfil::gb(Pe.ram_total).c_str(), ram, contexto);
        for (const auto& a : L.avisos) std::printf("[equipo: %s]\n", a.c_str());
        if (O.calidad && pedida == "auto" && !motor_respaldo && M.huella_arranque.empty()) {  // docs/123 (la huella de arranque del catálogo es la del índice de siempre)
            const int q = ng::plan::elegir_calidad(M.calidades, L.ram_mb, [&](const std::string& i) { return fs::exists(fs::path(ancho(i)), ec); });
            if (q >= 0) {
                indice = M.calidades[static_cast<size_t>(q)].indice;
                std::printf("[pesos de calidad «%s»: caben en %d MB]\n", M.calidades[static_cast<size_t>(q)].nombre.c_str(), L.ram_mb);
            }
        }
    }
    if (pedida != "auto" && !motor_respaldo && M.huella_arranque.empty())  // docs/128: la que eligió el usuario, si está descargada
        for (const auto& q : M.calidades)
            if (q.nombre == pedida && fs::exists(fs::path(ancho(q.indice)), ec)) {
                indice = q.indice;
                std::printf("[pesos de calidad «%s», elegida en la página]\n", q.nombre.c_str());
            }
    if (O.elastica && !motor_respaldo && opts.find("--ram-elastica") == std::string::npos) opts += " --ram-elastica";  // docs/123
    std::string args = "servidor \"" + indice + "\" \"" + M.tokenizador + "\" " + opts + " --puerto " + std::to_string(O.motor) + " --max-contexto " + std::to_string(contexto);
    if (!M.visual.empty() && fs::exists(fs::path(ancho(M.visual)), ec)) args += " --visual \"" + M.visual + "\"";
    if (!M.sistema.empty()) args += " --sistema \"" + M.sistema + "\"";
    if (O.aparcar) args += " --aparcar \"" + ruta_u8(ruta_motor(fs::path(O.datos) / "aparcado")) + "\"";  // docs/89
    if (O.sin_parches) args += " --sin-parches";  // docs/89 §6
    if (gpu_ahora) args += " --gpu si";           // docs/97: el interruptor de la página (el motor decide si puede)
    if ((gpu_ahora || (O.video && hay_video && !motor_respaldo)) && opts.find("--gpu-expertos") == std::string::npos) {  // docs/120: el motor mide y decide
        args += " --gpu-expertos auto";
        std::printf("[tarjeta de video: el motor la mide y reparte con ella los expertos si gana]\n");
    }
    if (!M.huella_arranque.empty()) args += " --huella-arranque";  // docs/106 (A3)
    // docs/93: con --reloj-respuesta el motor mide la claridad de cada palabra (metacognición de docs/71; no cambia ningún token)
    if (O.reloj_respuesta) {
        const fs::path cal = fs::path(ancho(M.indice)).parent_path() / "metacognicion.cal";
        if (fs::exists(cal, ec)) args += " --metacognicion \"" + ruta_u8(ruta_motor(cal)) + "\"";
    }
#ifdef _WIN32
    std::wstring cmd = L"\"" + ancho(motor_exe) + L"\" " + ancho(args);
    STARTUPINFOW si{};
    si.cb = sizeof si, si.dwFlags = STARTF_USESHOWWINDOW, si.wShowWindow = SW_SHOWMINNOACTIVE;
    PROCESS_INFORMATION pi{};
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    const bool tubo = CreatePipe(&rd, &wr, &sa, 1 << 16);
    if (tubo) {
        SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
        si.dwFlags |= STARTF_USESTDHANDLES, si.hStdOutput = wr, si.hStdError = wr;
    }
    const BOOL nacio = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, tubo, CREATE_NEW_CONSOLE, nullptr, nullptr, &si, &pi);
    const DWORD e_nacer = GetLastError();
    if (tubo) CloseHandle(wr);
    if (!nacio) {
        if (tubo) CloseHandle(rd);
        err = "no se pudo arrancar " + motor_exe + " (error " + std::to_string(e_nacer) + " de Windows)" +
              (e_nacer == 2 || e_nacer == 3 || e_nacer == 5 || e_nacer == 225 ? ": puede que el antivirus lo haya borrado o detenido; permite la carpeta de Quetzal y abre INSTALAR" : "");
        poner_aviso(err);
        return false;
    }
    CloseHandle(pi.hThread);
    auto contesto = std::make_shared<std::atomic<bool>>(false);
    if (tubo) std::thread([rd, contesto] {  // lo que escribe el motor sale en la ventana de la interfaz; se guarda sólo mientras carga
        char b[4096];
        DWORD n = 0;
        while (ReadFile(rd, b, sizeof b, &n, nullptr) && n) {
            std::fwrite(b, 1, n, stdout), std::fflush(stdout);
            if (!*contesto) {
                std::lock_guard<std::mutex> g(m_lineas);
                if (motor_lineas.size() < 65536) motor_lineas.append(b, n);
            }
        }
        CloseHandle(rd);
    }).detach();
    HANDLE vigila = nullptr;
    if (DuplicateHandle(GetCurrentProcess(), pi.hProcess, GetCurrentProcess(), &vigila, 0, FALSE, DUPLICATE_SAME_ACCESS)) std::thread([vigila, vez, contesto] {
        while (WaitForSingleObject(vigila, 1000) == WAIT_TIMEOUT)
            if (!*contesto && motor_vez == vez && estado_motor() != "null") *contesto = true;
        DWORD cod = 1;
        GetExitCodeProcess(vigila, &cod);
        CloseHandle(vigila);
        Sleep(300);  // que se termine de leer lo último que escribió
        motor_termino(vez, static_cast<long>(cod), *contesto);
    }).detach();
    poner_aviso("");
    if (motor_proceso) CloseHandle(motor_proceso);
    motor_proceso = pi.hProcess;
#else
    // docs/116: el motor escribe en la misma terminal que la interfaz (en Windows tiene su propia ventana, minimizada)
    if (motor_pid) esperar_hijo(motor_pid, 0);  // recoge al anterior si ya terminó
    const pid_t pid = lanzar_orden("\"" + motor_exe + "\" " + args, -1);
    if (!pid) { err = "no se pudo arrancar " + motor_exe; poner_aviso(err); return false; }
    poner_aviso("");
    motor_pid = pid;
    std::thread([pid, vez] {
        bool contesto = false;
        for (;;) {
            siginfo_t s{};
            if (waitid(P_PID, static_cast<id_t>(pid), &s, WEXITED | WNOHANG | WNOWAIT) != 0) return;  // ya lo recogió quien lo paró
            if (s.si_pid == pid) { motor_termino(vez, s.si_code == CLD_EXITED ? s.si_status : 0x100 + s.si_status, contesto); return; }
            if (!contesto && motor_vez == vez && estado_motor() != "null") contesto = true;
            Sleep(1000);
        }
    }).detach();
#endif
    std::printf("[motor de «%s» arrancado: %s %s]\n", M.nombre.c_str(), motor_exe.c_str(), args.c_str());
    // en cuanto responda, se le prepara el sistema con la memoria
    std::thread([vez] {
        while (motor_vez == vez && !motor_caido) {  // docs/128: mientras ese motor viva (desde un USB puede tardar más de 15 min)
            if (estado_motor() != "null") {
                std::lock_guard<std::timed_mutex> g(m_motor);
                preparar();
                return;
            }
            Sleep(1000);
        }
    }).detach();
    return true;
}

// descarga de un archivo con WinHTTP, siguiendo donde se quedó (<destino>.parte); avance: bytes del archivo
#ifndef _WIN32
// docs/116: la descarga usa WinHTTP (TLS de Windows); en Linux no hay TLS propio todavía. Se dice dónde ponerlo: al
// volver a cargar, la interfaz comprueba los CRC de lo que se haya bajado a mano.
static bool bajar(const std::string& url, const fs::path& destino, uint64_t, std::string& err, const std::function<bool(uint64_t)>&) {
    err = "en Linux la interfaz no descarga (docs/116): baja " + url + " a mano (curl o wget) y déjalo en " + ruta_u8(destino);
    return false;
}
#else
static bool bajar(const std::string& url, const fs::path& destino, uint64_t total, std::string& err, const std::function<bool(uint64_t)>& avance) {
    const std::wstring u = ancho(url);
    URL_COMPONENTS uc{};
    wchar_t host[256], camino[4096], extra[2048];
    uc.dwStructSize = sizeof uc;
    uc.lpszHostName = host, uc.dwHostNameLength = 256, uc.lpszUrlPath = camino, uc.dwUrlPathLength = 4096, uc.lpszExtraInfo = extra, uc.dwExtraInfoLength = 2048;
    if (!WinHttpCrackUrl(u.c_str(), 0, 0, &uc)) { err = "liga mal formada: " + url; return false; }
    const std::wstring ruta = std::wstring(camino) + extra;
    const fs::path parte = destino.wstring() + L".parte";
    std::error_code ec;
    fs::create_directories(destino.parent_path(), ec);
    uint64_t ya = fs::exists(parte, ec) ? fs::file_size(parte, ec) : 0;
    if (ya > total) ya = 0;
    auto poner = [&] {
        if (fs::exists(destino, ec)) fs::rename(destino, destino.wstring() + L".anterior_" + ancho(fecha("%Y%m%d%H%M%S")), ec);  // nunca se borra
        fs::rename(parte, destino, ec);
        if (ec) { err = "no se pudo poner en su sitio " + ruta_u8(destino); return false; }
        return true;
    };
    if (ya && ya == total) return poner();  // ya estaba entero (se apagó antes de ponerlo en su sitio); el CRC lo comprueba quien llama
    HINTERNET s = WinHttpOpen(L"Quetzal/1.0", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    HINTERNET c = s ? WinHttpConnect(s, host, uc.nPort, 0) : nullptr;
    HINTERNET r = c ? WinHttpOpenRequest(c, L"GET", ruta.c_str(), nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, uc.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0)
                  : nullptr;
    auto cerrar = [&] {
        if (r) WinHttpCloseHandle(r);
        if (c) WinHttpCloseHandle(c);
        if (s) WinHttpCloseHandle(s);
    };
    if (!r) { err = "no se pudo conectar con " + estrecho(host); cerrar(); return false; }
    const std::wstring rango = ya ? L"Range: bytes=" + std::to_wstring(ya) + L"-" : L"";
    if (!WinHttpSendRequest(r, rango.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : rango.c_str(), rango.empty() ? 0 : static_cast<DWORD>(-1L), WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(r, nullptr)) {
        err = "sin respuesta de " + estrecho(host) + " (error " + std::to_string(GetLastError()) + ")";
        cerrar();
        return false;
    }
    DWORD estado = 0, tam = sizeof estado;
    WinHttpQueryHeaders(r, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX, &estado, &tam, WINHTTP_NO_HEADER_INDEX);
    if (estado == 200) ya = 0;
    else if (estado != 206) { err = "el servidor respondió " + std::to_string(estado) + " para " + url; cerrar(); return false; }
    std::ofstream f(parte, std::ios::binary | (ya ? std::ios::app : std::ios::trunc));
    if (!f) { err = "no se puede escribir " + ruta_u8(parte); cerrar(); return false; }
    std::vector<char> b(1u << 20);
    uint64_t n = ya;
    bool seguir = avance(n);
    for (DWORD k = 0; seguir;) {
        if (!WinHttpReadData(r, b.data(), static_cast<DWORD>(b.size()), &k)) { err = "se cortó la descarga (error " + std::to_string(GetLastError()) + ")"; break; }
        if (!k) break;
        if (!f.write(b.data(), k)) { err = "no se pudo escribir en el disco (¿está lleno?)"; break; }
        n += k;
        seguir = avance(n);
    }
    f.close();
    cerrar();
    if (err.empty() && !f) err = "no se pudo escribir en el disco (¿está lleno?)";
    if (!err.empty()) return false;
    if (!seguir) { err = "cancelada"; return false; }
    if (n != total) { err = "tamaño distinto: " + std::to_string(n) + " de " + std::to_string(total) + " bytes"; return false; }
    return poner();
}

#endif
// baja (en otro hilo) los archivos que faltan de un modelo y comprueba sus CRC
static void descargar_modelo(std::string id) {
    ModeloCat M;
    {
        std::lock_guard<std::mutex> g(m_modelos);
        const ModeloCat* p = buscar_modelo(id);
        if (!p) { descarga.activa = false, descarga.estado = "error", descarga.error = "no existe ese modelo"; return; }
        M = *p;
        descarga.hecho = 0, descarga.total = faltan(M);
    }
    std::string base = M.liga;
    if (!base.empty() && base.back() != '/') base += '/';
    uint64_t hechos_antes = 0;
    for (const auto& a : M.archivos) {
        std::error_code ec;
        const fs::path dest = ruta_modelo(M, a.nombre);
        if (fs::file_size(dest, ec) == a.bytes && !ec) continue;
        {
            std::lock_guard<std::mutex> g(m_modelos);
            descarga.archivo = a.nombre, descarga.estado = "bajando";
        }
        std::string err;
        const bool ok = bajar(base + a.nombre, dest, a.bytes, err, [&](uint64_t n) {
            std::lock_guard<std::mutex> g(m_modelos);
            descarga.hecho = hechos_antes + n;
            return !descarga.cancelar;
        });
        if (ok) {
            {
                std::lock_guard<std::mutex> g(m_modelos);
                descarga.estado = "comprobando";
            }
            uint32_t crc = 0;
            if (!crc_archivo(dest, crc) || crc != a.crc) {
                fs::rename(dest, dest.wstring() + L".crc_malo", ec);
                err = a.nombre + ": el CRC32C no coincide (se dejó como .crc_malo)";
            }
        }
        if (!err.empty()) {
            std::lock_guard<std::mutex> g(m_modelos);
            descarga.estado = descarga.cancelar ? "cancelado" : "error", descarga.error = a.nombre + ": " + err, descarga.activa = false, descarga.cancelar = false;
            return;
        }
        hechos_antes += a.bytes;
    }
    std::lock_guard<std::mutex> g(m_modelos);
    descarga.estado = "listo", descarga.archivo.clear(), descarga.activa = false, descarga.hecho = descarga.total;
}

// ----------------------------------------------------------------------------- herramientas (docs/68)
struct Llamada {
    std::string nombre;
    std::vector<std::pair<std::string, std::string>> args;
    std::string arg(const std::string& k) const {
        for (const auto& [a, v] : args)
            if (a == k) return v;
        return "";
    }
};
// <tool_call>\n<function=x>\n<parameter=p>\nvalor\n</parameter>\n</function>\n</tool_call> (o el JSON de Qwen 2.5)
static bool analizar_llamada(const std::string& d, Llamada& L) {
    const size_t a = d.find("<tool_call>");
    if (a == std::string::npos) return false;
    const size_t b = d.find("</tool_call>", a);
    const std::string in = d.substr(a + 11, b == std::string::npos ? std::string::npos : b - a - 11);
    const size_t f = in.find("<function=");
    if (f != std::string::npos) {
        const size_t e = in.find('>', f);
        if (e == std::string::npos) return false;
        L.nombre = recortar(in.substr(f + 10, e - f - 10));
        for (size_t p = e; (p = in.find("<parameter=", p)) != std::string::npos;) {
            const size_t q = in.find('>', p);
            if (q == std::string::npos) break;
            const std::string k = recortar(in.substr(p + 11, q - p - 11));
            const size_t z = in.find("</parameter>", q);
            std::string v = in.substr(q + 1, z == std::string::npos ? std::string::npos : z - q - 1);
            if (!v.empty() && v[0] == '\n') v.erase(0, 1);
            if (!v.empty() && v.back() == '\n') v.pop_back();
            L.args.emplace_back(k, v);
            p = z == std::string::npos ? in.size() : z + 12;
        }
        return !L.nombre.empty();
    }
    Valor v;
    if (!ng::json::leer(recortar(in), v) || !v.es_objeto()) return false;
    L.nombre = cad(v["name"]);
    if (const Valor* ar = v["arguments"]; ar && ar->es_objeto())
        for (const auto& [k, x] : ar->objeto) L.args.emplace_back(k, x.plano());
    return !L.nombre.empty();
}
// una ruta que dio el modelo: adjunto por nombre, relativa a la carpeta de trabajo o completa
static fs::path resolver(const std::string& r) {
    const fs::path p = fs::path(ancho(r));
#ifdef _WIN32
    return p.is_absolute() ? p : dir_espacio() / p;
#else
    // docs/117: la ruta de verdad, con los enlaces resueltos: un comando puede crear un enlace hacia fuera sin permisos
    // especiales, y lo que enseña la tarjeta (y lo que decide si hace falta) tiene que ser lo que se va a abrir
    std::error_code ec;
    const fs::path q = p.is_absolute() ? p : dir_espacio() / p, w = fs::weakly_canonical(fs::absolute(q, ec), ec);
    return ec ? q : w;
#endif
}
// docs/118: ¿escribir en esa ruta saldría de la carpeta de trabajo? En Windows, con la ruta final (una unión dentro de la carpeta
// puede llevar fuera, y la comparación de textos de dentro_de no lo ve); ante la duda, fuera.
static bool fuera_del_espacio(const std::string& r) {
#ifdef _WIN32
    std::error_code ec;
    return !ng::piezas::trans::ruta_dentro(ruta_u8(fs::absolute(dir_espacio(), ec)), r).dentro;
#else
    return !dentro_de(resolver(r), dir_espacio());
#endif
}
static bool texto_adjunto(const std::string& pid, const std::string& nombre, std::string& t) {
    std::string archivo;
    std::shared_ptr<std::string> mem;
    {
        std::lock_guard<std::mutex> g(m_datos);
        const Platica* P = buscar_platica(pid);
        if (!P) return false;
        for (const auto& m : P->ms)
            for (const auto& a : m.adj)
                if (a.nombre == nombre || a.archivo == nombre) archivo = a.archivo, mem = a.texto;
    }
    if (archivo.empty()) return false;
    if (mem) { t = *mem; return true; }
    bool ok;
    t = leer_archivo(dir_archivos(pid) / archivo, &ok);
    return ok;
}
static std::string numerar(const std::string& t, int desde, int hasta, size_t max) {
    std::string r;
    int n = 1;
    size_t i = 0;
    while (i <= t.size() && n <= hasta) {
        size_t e = t.find('\n', i);
        if (e == std::string::npos) e = t.size();
        if (n >= desde) {
            std::string l = t.substr(i, e - i);
            if (!l.empty() && l.back() == '\r') l.pop_back();
            r += std::to_string(n) + "| " + l + "\n";
            if (r.size() > max) { r = cortar_utf8(r, max) + "\n[… recortado: pide menos líneas con «desde» y «hasta» …]"; break; }
        }
        if (e == t.size()) break;
        ++n, i = e + 1;
    }
    return r;
}
// PowerShell sin ventana, sin heredar nada más que sus tuberías; se lee sin bloquear (un hijo que se quede abierto no
// cuelga la interfaz); a los 2 minutos se cierra el trabajo entero
static HANDLE job_agente = nullptr;  // docs/83: el Job padre de todo lo que lanza el agente (guardia de la API)
static std::string ejecutar_ps(const std::string& comando, int& codigo, bool& agotado) {
    codigo = -1, agotado = false;
#ifndef _WIN32
    (void)comando;
    return "No se ejecutó: los comandos del agente (PowerShell, confinados por Windows) no están disponibles en Linux (docs/116).";
#else
    const std::string guion = "$ProgressPreference='SilentlyContinue'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; $OutputEncoding=[Text.Encoding]::UTF8\n& {\n" +
                              comando + "\n} *>&1 | Out-String -Width 160\nif ($LASTEXITCODE) { exit $LASTEXITCODE }";
    const std::wstring w = ancho(guion);
    const std::wstring linea = L"powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand " +
                               ancho(a_base64(std::string(reinterpret_cast<const char*>(w.data()), w.size() * 2)));
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return "no se pudo crear la tubería";
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    SIZE_T tam = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &tam);
    std::vector<char> lista(tam);
    auto* atr = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(lista.data());
    HANDLE heredar[2] = {wr, nul};
    InitializeProcThreadAttributeList(atr, 1, 0, &tam);
    UpdateProcThreadAttribute(atr, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, heredar, sizeof heredar, nullptr, nullptr);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.StartupInfo.wShowWindow = SW_HIDE;
    si.StartupInfo.hStdInput = nul, si.StartupInfo.hStdOutput = wr, si.StartupInfo.hStdError = wr;
    si.lpAttributeList = atr;
    PROCESS_INFORMATION pi{};
    std::vector<wchar_t> cl(linea.begin(), linea.end());
    cl.push_back(0);
    std::error_code ec;
    fs::create_directories(dir_espacio(), ec);
    const std::wstring cwd = fs::absolute(dir_espacio()).wstring();
    const BOOL ok = CreateProcessW(nullptr, cl.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED | EXTENDED_STARTUPINFO_PRESENT, nullptr, cwd.c_str(),
                                   &si.StartupInfo, &pi);
    DeleteProcThreadAttributeList(atr);
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        CloseHandle(rd);
        return "no se pudo arrancar PowerShell (error " + std::to_string(GetLastError()) + ")";
    }
    if (job_agente) AssignProcessToJobObject(job_agente, pi.hProcess);  // docs/83: también sin confinar es del agente
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job) AssignProcessToJobObject(job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    std::string salida;
    const auto t0 = std::chrono::steady_clock::now();
    char buf[8192];
    for (bool termino = false;;) {
        DWORD hay = 0, n = 0;
        if (PeekNamedPipe(rd, nullptr, 0, nullptr, &hay, nullptr) && hay) {
            if (ReadFile(rd, buf, std::min<DWORD>(hay, sizeof buf), &n, nullptr) && n && salida.size() < (8u << 20)) salida.append(buf, n);
            continue;
        }
        if (termino) break;
        if (WaitForSingleObject(pi.hProcess, 30) == WAIT_OBJECT_0) { termino = true; continue; }  // una vuelta más para vaciar la tubería
        if (std::chrono::steady_clock::now() - t0 > std::chrono::minutes(2)) {
            agotado = true;
            if (job) TerminateJobObject(job, 1);
            else TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 5000);
            termino = true;
        }
    }
    DWORD c = 0;
    GetExitCodeProcess(pi.hProcess, &c);
    codigo = static_cast<int>(c);
    CloseHandle(pi.hProcess), CloseHandle(rd);
    if (job) CloseHandle(job);
    return utf8_sano(salida);
#endif
}
static bool confin_listo = false;  // docs/76: con --confinar si, la carpeta de trabajo quedó etiquetada al arrancar
static PSID sid_agente = nullptr;   // docs/80: con --aislar si, el AppContainer de los comandos
static std::string confin_error;
static thread_local bool orden_con_red = false;  // docs/83: la orden que se va a lanzar tiene la capacidad de red (concedida)
static thread_local int etiqueta_orden = 0;      // docs/86: la etiqueta con la que se autorizó (la de su canal, si es una terminal)
// docs/83: dentro del contenedor, PowerShell y cmd comprueban las carpetas por encima de la de trabajo (C:\, C:\Users\…),
// que el contenedor no puede leer: Remove-Item, del y Set-Location fallaban con «Acceso denegado» aunque el permiso sobre
// el archivo estaba. Con la carpeta de trabajo como raíz de una letra de unidad (lo que hace subst) no hay carpetas por
// encima. La letra se define en la sesión del usuario (se ve en el Explorador mientras Quetzal está abierto) y se quita al salir.
static std::wstring raiz_comandos() {
    std::error_code ec;
    return unidad_espacio.empty() ? fs::absolute(dir_espacio(), ec).wstring() : unidad_espacio;
}
#ifndef _WIN32
[[maybe_unused]] static void quitar_unidad() {}  // docs/116: en Linux no hay letras de unidad
[[maybe_unused]] static bool poner_unidad() { return false; }
#else
static void quitar_unidad() {
    if (unidad_espacio.empty()) return;
    std::error_code ec;
    const std::wstring destino = fs::absolute(dir_espacio(), ec).wstring();
    DefineDosDeviceW(DDD_REMOVE_DEFINITION | DDD_EXACT_MATCH_ON_REMOVE, unidad_espacio.substr(0, 2).c_str(), destino.c_str());
    unidad_espacio.clear();
}
static bool poner_unidad() {
    std::error_code ec;
    const std::wstring destino = fs::absolute(dir_espacio(), ec).wstring();
    const DWORD hay = GetLogicalDrives();
    for (wchar_t l = L'W'; l >= L'J'; --l) {  // de la W hacia atrás; nunca D, E ni I (unidades del usuario que a veces no están)
        const std::wstring d = std::wstring(1, l) + L":";
        wchar_t t[1024];
        const DWORD n = QueryDosDeviceW(d.c_str(), t, 1024);
        if (n && _wcsicmp(t, (L"\\??\\" + destino).c_str()) == 0) { unidad_espacio = d + L"\\"; return true; }  // ya era nuestra (la interfaz murió sin quitarla)
        if (n || (hay & (1u << (l - L'A')))) continue;
        if (DefineDosDeviceW(0, d.c_str(), destino.c_str())) { unidad_espacio = d + L"\\"; return true; }
    }
    return false;
}
#endif
static std::string espacio_abs();  // (más abajo)
// docs/82: un booleano como lo escriba el modelo («true», «True», «1», «sí»)
static bool es_verdad(std::string s) {
    s = recortar(s);
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "true" || s == "1" || s == "si" || s == "sí" || s == "yes";
}
// docs/80: terminales en segundo plano. Cada una es una orden confinada (en su Job) que sigue corriendo; un hilo lee su
// salida. Como mucho 3 vivas, 30 min de vida, 8 MiB de salida guardada. Mueren con la interfaz (cierre del Job).
struct Terminal {
    int id = 0;
    bool red = false;  // docs/86 H2: canal con red, autorizado con la etiqueta `etiqueta`
    int etiqueta = 0;
    std::string comando;
    confin::Proceso p;
    std::mutex m;
    std::string salida;
    size_t leido = 0, perdidos = 0;
    bool viva = true, parar = false;
    int codigo = -1;
    std::chrono::steady_clock::time_point t0;
};
static std::mutex m_term;
static std::map<int, std::shared_ptr<Terminal>> terminales;
[[maybe_unused]] static int prox_terminal = 1;  // (en Linux no se usa: no hay terminales)
static std::string abrir_terminal(const std::string& comando, bool& error) {
    error = true;
#ifndef _WIN32
    (void)comando;
    return "No se ejecutó: las terminales en segundo plano no están disponibles en Linux (docs/116).";
#else
    if (!O.confinar || !confin_listo) return "No se ejecutó: las terminales en segundo plano exigen que los comandos estén confinados (--confinar si).";
    {
        std::lock_guard<std::mutex> g(m_term);
        int vivas = 0;
        for (const auto& [i, T] : terminales) {
            std::lock_guard<std::mutex> g2(T->m);
            vivas += T->viva;
        }
        if (vivas >= 3) return "No se ejecutó: ya hay 3 terminales vivas; lee o detén alguna (detener_terminal).";
    }
    auto T = std::make_shared<Terminal>();
    confin::Confinamiento cf;
    cf.activa = true, cf.temporales = fs::absolute(dir_espacio()).wstring() + L"\\.tmp", cf.carpeta = raiz_comandos(), cf.plazo = std::chrono::minutes(30), cf.contenedor = sid_agente;
    cf.job_padre = job_agente;  // docs/83
    cf.red = orden_con_red, cf.entorno_minimo = O.libertad;
    confin::Resultado r;
    if (!confin::arrancar(confin::orden_powershell(comando, false), cf, T->p, r)) return "No se pudo arrancar la terminal (" + r.donde + ").";
    T->comando = comando, T->t0 = std::chrono::steady_clock::now();
    T->red = orden_con_red, T->etiqueta = etiqueta_orden;
    {
        std::lock_guard<std::mutex> g(m_term);
        T->id = prox_terminal++;
        terminales[T->id] = T;
    }
    std::thread([T] {
        char buf[8192];
        for (bool fin = false;;) {
            DWORD hay = 0, n = 0;
            if (PeekNamedPipe(T->p.lee, nullptr, 0, nullptr, &hay, nullptr) && hay && ReadFile(T->p.lee, buf, std::min<DWORD>(hay, sizeof buf), &n, nullptr) && n) {
                std::lock_guard<std::mutex> g(T->m);
                if (T->salida.size() < (8u << 20)) T->salida.append(buf, n);
                else T->perdidos += n;
                continue;
            }
            if (fin) break;
            bool parar;
            {
                std::lock_guard<std::mutex> g(T->m);
                parar = T->parar;
            }
            if (parar || std::chrono::steady_clock::now() - T->t0 > std::chrono::minutes(30)) TerminateJobObject(T->p.job, 1);
            if (WaitForSingleObject(T->p.proceso, 100) == WAIT_OBJECT_0) fin = true;  // una vuelta más para vaciar la tubería
        }
        DWORD c = 0;
        GetExitCodeProcess(T->p.proceso, &c);
        TerminateJobObject(T->p.job, 1);  // lo que quedara del árbol
        std::lock_guard<std::mutex> g(T->m);
        T->viva = false, T->codigo = static_cast<int>(c);
        T->p.soltar();
    }).detach();
    error = false;
    return "Terminal " + std::to_string(T->id) + " en marcha. Lee lo que va escribiendo con leer_terminal(" + std::to_string(T->id) + ") y párala con detener_terminal(" + std::to_string(T->id) + ").";
#endif
}
static std::string leer_terminal(int id, bool detener, bool& error) {
    std::shared_ptr<Terminal> T;
    {
        std::lock_guard<std::mutex> g(m_term);
        if (auto it = terminales.find(id); it != terminales.end()) T = it->second;
    }
    error = !T;
    if (!T) return "No existe la terminal " + std::to_string(id) + ".";
    if (detener) {
        {
            std::lock_guard<std::mutex> g(T->m);
            T->parar = true;
        }
        for (int i = 0; i < 50; ++i) {
            {
                std::lock_guard<std::mutex> g(T->m);
                if (!T->viva) break;
            }
            Sleep(100);
        }
    }
    std::lock_guard<std::mutex> g(T->m);
    const std::string nuevo = utf8_sano(T->salida.substr(T->leido));
    T->leido = T->salida.size();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - T->t0).count();
    std::string r = "terminal " + std::to_string(id) + ": " + (T->viva ? "sigue viva (lleva " + std::to_string(static_cast<long long>(s)) + " s)" : "terminó con código " + std::to_string(T->codigo)) +
                    (T->perdidos ? "; se perdieron " + std::to_string(T->perdidos) + " bytes (pasó de 8 MiB)" : "") + "\n";
    if (nuevo.empty()) return r + "(nada nuevo desde la última lectura)";
    if (O.salida_resumida) {
        ng::piezas::salida::Opciones So;
        So.activa = true;
        const auto R = ng::piezas::salida::resumir(recortar(nuevo), T->comando, So);
        return r + R.texto;
    }
    return r + cabeza_y_cola(recortar(nuevo), 2500);
}
// docs/86 H2: el canal con red de una terminal se autorizó con una etiqueta; si la carpeta va a recibir algo más
// sensible, la terminal se para ANTES (y se espera a que muera: su Job se cierra). Devuelve la nota para el modelo.
static std::string parar_terminales_con_red(int nivel_nuevo) {
    std::vector<std::shared_ptr<Terminal>> v;
    {
        std::lock_guard<std::mutex> g(m_term);
        for (const auto& [i, T] : terminales) {
            std::lock_guard<std::mutex> g2(T->m);
            if (T->viva && T->red && T->etiqueta < nivel_nuevo) T->parar = true, v.push_back(T);
        }
    }
    std::string nota;
    for (const auto& T : v) {
        bool viva = true;
        for (int i = 0; i < 100 && viva; ++i) {
            {
                std::lock_guard<std::mutex> g(T->m);
                viva = T->viva;
            }
            if (viva) Sleep(50);
        }
        if (viva) {  // no murió a tiempo: se cierra su Job desde aquí (con el cerrojo: el hilo lector suelta las asas con él)
            std::lock_guard<std::mutex> g(T->m);
#ifdef _WIN32
            if (T->viva) TerminateJobObject(T->p.job, 1), WaitForSingleObject(T->p.proceso, 2000);
#endif  // docs/116: en Linux no hay terminales (abrir_terminal se niega)
        }
        nota += (nota.empty() ? "" : " ") + std::string("Se paró la terminal ") + std::to_string(T->id) +
                " (tenía red y la carpeta de trabajo iba a recibir datos más sensibles que cuando se aprobó).";
    }
    return nota;
}
// docs/80: ejecutar_script. Lo aprobado es la huella SHA-256 de los bytes del guion; al ejecutar se vuelven a leer y, si
// no son los mismos, no se ejecuta. Se ejecutan esos bytes (no el archivo): un bloque codificado en la orden.
struct Guion {
    bool ok = false;
    std::string error, bytes, hex;
    fs::path ruta;
};
static Guion leer_guion(const std::string& ruta) {
    Guion G;
    const auto rd = ng::piezas::trans::ruta_dentro(espacio_abs(), ruta);
    if (!rd.dentro) { G.error = "ejecutar_script sólo corre guiones de la carpeta de trabajo (" + rd.motivo + ")."; return G; }
    G.ruta = fs::path(ancho(rd.canonica));
    if (G.ruta.extension() != L".ps1") { G.error = "sólo guiones de PowerShell (.ps1)."; return G; }
    bool ok;
    G.bytes = leer_archivo(G.ruta, &ok);
    if (!ok) { G.error = "no se puede leer " + rd.relativa; return G; }
    if (G.bytes.size() > 8192) { G.error = "el guion pasa de 8 KB; pártelo o usa ejecutar_comando."; return G; }
    ng::piezas::Sha256 s;
    s.poner(G.bytes.data(), G.bytes.size());
    G.hex = ng::piezas::hex(s.final());
    G.ok = true;
    return G;
}
// ----------------------------------------------------------------------------- docs/96: conectores (docs/94 C1, C2, C4, C5)
// Con --conectores si (modo agente): <datos>/conectores/<nombre>/ con su manifiesto; sólo corren los que el usuario aprobó
// en el panel (huellas.json: nombre → huella de Merkle de la carpeta) y cuya carpeta no cambió desde entonces.
//   · El sistema sólo gana la herramienta fija «conectores» (buscar/describir): no crece con el número de conectores y la
//     foto del motor sigue valiendo. Las líneas del catálogo que vienen al caso van en el contexto del mensaje (C2).
//   · Una llamada «conector.herramienta»: argumentos contra la firma, orden de pasos (C5), permiso, y la caja propia (C1).
//   · Permiso: sin efectos (o sólo «lee», que en su caja no ve nada tuyo) no hay tarjeta; si no, tarjeta. «Sí, en esta
//     plática» acuña un macarrón (C4) atado a la plática, al conector, a esos efectos, a ese dominio y a 30 minutos; si se
//     concedió dentro de una subtarea, además a las subtareas. La clave raíz es nueva en cada arranque.
namespace cx = ng::piezas::conectores;
namespace mac = ng::piezas::macarrones;
static std::mutex m_con;
static std::vector<cx::Conector> con_leidos;                                    // los manifiestos válidos
static std::vector<std::pair<std::string, std::string>> con_malos;               // carpeta, por qué no vale
static std::map<std::string, std::string> con_aprobadas;                         // nombre → huella aprobada
static std::map<std::string, std::map<std::string, std::string>> con_estados;    // plática raíz → conector → estado (C5)
static std::map<std::string, std::vector<mac::Macarron>> con_permisos;           // plática raíz → permisos (C4)
static ng::piezas::Hash con_clave{};
static unsigned long long con_acunados = 0;
static fs::path dir_conectores() { return fs::path(O.datos) / "conectores"; }
// docs/102: actualizaciones. Una versión nueva de un conector se deja en <conectores>/actualizaciones-pendientes/<nombre>/
// (a mano o, algún día, con un descargador); el panel la enseña junto a la que está en uso, avisa si pide más permisos y,
// si el usuario la aplica, corre SUS pruebas en su caja; sólo si pasan, la de ahora se aparta a versiones-anteriores/
// (no se borra) y la nueva queda en su lugar ya aprobada. Los dos nombres llevan «-», que un conector no puede tener.
static fs::path dir_con_pendientes() { return dir_conectores() / "actualizaciones-pendientes"; }
static fs::path dir_con_anteriores() { return dir_conectores() / "versiones-anteriores"; }
static bool es_carpeta_especial(const fs::path& d) {
    const std::wstring n = d.filename().wstring();
    return n == L"actualizaciones-pendientes" || n == L"versiones-anteriores";
}
// La huella entera (SHA-256 de cada archivo) se recalcula sólo si cambió la lista de archivos, su tamaño o su fecha; la
// caja (cx::correr) la vuelve a calcular entera antes de cada llamada, así que esta caché no decide nada de seguridad.
struct ConCache {
    std::string metadatos;
    bool valido = false;
    cx::Conector C;
    std::string error;
};
static std::map<std::string, ConCache> con_cache;
static std::string metadatos_carpeta(const fs::path& d) {
    std::vector<std::string> v;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(d, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        const auto t = it->last_write_time(ec).time_since_epoch().count();
        v.push_back(cx::u8(it->path()) + "|" + (it->is_regular_file(ec) ? std::to_string(it->file_size(ec)) : "d") + "|" + std::to_string(t));
    }
    std::sort(v.begin(), v.end());
    std::string s;
    for (const auto& x : v) s += x + "\n";
    return s;
}
static void escanear_conectores() {  // con m_con tomado
    con_leidos.clear(), con_malos.clear();
    std::error_code ec;
    fs::create_directories(dir_conectores(), ec);
    std::vector<fs::path> ds;
    for (const auto& d : fs::directory_iterator(dir_conectores(), ec))
        if (d.is_directory(ec) && !es_carpeta_especial(d.path())) ds.push_back(d.path());
    std::sort(ds.begin(), ds.end());
    for (const auto& d : ds) {
        ConCache& K = con_cache[cx::u8(d)];
        if (const std::string md = metadatos_carpeta(d); md != K.metadatos || md.empty()) {
            K.metadatos = md, K.error.clear();
            K.valido = cx::leer_manifiesto(d, K.C, K.error);
        }
        if (K.valido) con_leidos.push_back(K.C);
        else con_malos.emplace_back(cx::u8(d.filename()), K.error);
    }
    con_aprobadas = cx::leer_aprobadas(dir_conectores() / "huellas.json");
}
static std::vector<cx::Conector> conectores_listos() {  // aprobados y con la misma huella que al aprobarlos
    std::lock_guard<std::mutex> g(m_con);
    escanear_conectores();  // lo de la carpeta, al día (con la caché, sólo lee fechas y tamaños)
    std::vector<cx::Conector> v;
    for (const auto& C : con_leidos)
        if (const auto it = con_aprobadas.find(C.nombre); it != con_aprobadas.end() && it->second == C.huella) v.push_back(C);
    return v;
}
static std::vector<std::string> herramientas_de_conectores() {  // docs/104 §8.5 (3)
    std::vector<std::string> v;
    for (const auto& C : conectores_listos())
        for (const auto& H : C.herramientas) v.push_back(H.firma.nombre);
    return v;
}
static std::string nombres_de(const std::vector<cx::Conector>& cs) {
    std::string s;
    for (const auto& C : cs) s += (s.empty() ? "" : ", ") + C.nombre;
    return s.empty() ? "ninguno" : s;
}
static std::string unir(const std::vector<std::string>& v, const char* sep) {
    std::string s;
    for (const auto& x : v) s += (s.empty() ? "" : sep) + x;
    return s;
}
static constexpr size_t BYTES_CATALOGO = 600;  // C2: lo que el catálogo puede añadir a un mensaje
static std::string catalogo_para(const std::string& pregunta) {
    const auto cs = conectores_listos();
    if (cs.empty()) return "";
    const auto L = cx::lineas_catalogo(cs);
    const auto S = cx::elegir_catalogo(cs, L, pregunta, BYTES_CATALOGO);
    if (S.lineas.empty()) return "";
    std::string r = "Conectores que pueden servir para este mensaje (se usan con la herramienta «conectores»: «usar» = el nombre completo y cada parámetro con su nombre):";
    // docs/104 §8: con el modelo real iba primero a la terminal (con tarjeta) aunque un conector sin efectos lo hacía exacto.
    // La frase sólo va si entre las líneas elegidas hay alguna sin efectos (es verdad que ésas no piden permiso).
    bool hay_pura = false;
    for (int i : S.lineas) {
        const auto& l = L[static_cast<size_t>(i)];
        if (cs[static_cast<size_t>(l.conector)].herramientas[static_cast<size_t>(l.herramienta)].efecto == 0) hay_pura = true;
    }
    if (O.preferir_conectores && hay_pura)
        r += " Para cuentas exactas, números grandes o teoría de números usa estos conectores antes que la terminal: no piden permiso y no calculas bien de memoria.";
    for (int i : S.lineas) r += "\n- " + L[static_cast<size_t>(i)].texto;
    return r;
}
// docs/96 (tras la prueba con el modelo real): cómo se escribe la llamada, tal cual. Qwen sólo llama a lo declarado en
// el sistema, y ahí sólo está «conectores»: por eso los conectores se usan a través de ella («usar»).
static std::string ejemplo_uso(const cx::Herramienta& H) {
    std::string r = "<tool_call>\n<function=conectores>\n<parameter=usar>\n" + H.firma.nombre + "\n</parameter>\n";
    for (const auto& p : H.firma.params)
        if (p.requerido) r += "<parameter=" + p.nombre + ">\n…\n</parameter>\n";
    return r + "</function>\n</tool_call>";
}
// la herramienta fija «conectores»: buscar o describir (sólo lee el catálogo; no pide permiso)
static std::string herramienta_conectores(const Llamada& L, bool& error) {
    const auto cs = conectores_listos();
    if (cs.empty()) { error = true; return "No hay conectores aprobados (el usuario los aprueba en el panel «Conectores» de la página)."; }
    if (const std::string d = recortar(L.arg("describir")); !d.empty()) {
        for (const auto& C : cs)
            if (C.nombre == d || d.rfind(C.nombre + ".", 0) == 0) {
                std::string r = cx::describir(C);
                for (const auto& H : C.herramientas) r += "\nPara usar " + H.firma.nombre + ":\n" + ejemplo_uso(H);
                return r;
            }
        error = true;
        return "No hay un conector aprobado que se llame «" + d + "». Hay: " + nombres_de(cs) + ".";
    }
    const auto Ls = cx::lineas_catalogo(cs);
    const std::string q = recortar(L.arg("buscar"));
    std::vector<int> elegidas;
    if (!q.empty()) elegidas = cx::elegir_catalogo(cs, Ls, q, 1500).lineas;
    if (q.empty())
        for (size_t i = 0; i < Ls.size(); ++i) elegidas.push_back(static_cast<int>(i));
    if (elegidas.empty()) return "Ningún conector parece servir para «" + q + "». Hay: " + nombres_de(cs) + ".";
    std::string r;
    for (int i : elegidas) {
        if (r.size() > 2000) { r += "\n…"; break; }
        r += (r.empty() ? "" : "\n") + Ls[static_cast<size_t>(i)].texto;
    }
    return r + "\nPara usar uno: conectores con «usar» = su nombre completo y cada parámetro con su nombre. Para ver sus parámetros: conectores con «describir».";
}
// la plática raíz (la madre si es una subtarea): permisos y orden de pasos se comparten con sus subtareas
static std::string platica_raiz(const std::string& pid) {
    std::lock_guard<std::mutex> g(m_datos);
    const Platica* P = buscar_platica(pid);
    return P && !P->madre.empty() ? P->madre : pid;
}
static mac::Contexto contexto_conector(const std::string& raiz, const cx::Conector& C, const cx::Herramienta& H, const Llamada& L, int prof) {
    mac::Contexto X;
    X.valores["platica"] = raiz, X.valores["conector"] = C.nombre, X.valores["herramienta"] = H.nombre, X.valores["prof"] = std::to_string(prof);
    if (H.firma.params.end() != std::find_if(H.firma.params.begin(), H.firma.params.end(), [](const auto& p) { return p.nombre == "dominio"; }))
        X.valores["dominio"] = L.arg("dominio");
    X.efectos = cx::nombres_efecto(H.efecto);
    X.ahora = static_cast<long long>(std::time(nullptr));
    return X;
}
static bool permiso_conector(const mac::Contexto& X, std::string& hasta) {
    std::lock_guard<std::mutex> g(m_con);
    const auto it = con_permisos.find(X.valores.at("platica"));
    if (it == con_permisos.end()) return false;
    for (const auto& m : it->second)
        if (mac::verificar(m, con_clave, X)) {
            for (const auto& c : m.condiciones)
                if (c.rfind("antes=", 0) == 0) {
                    const std::time_t t = static_cast<std::time_t>(std::atoll(c.c_str() + 6));
                    char b[16];
                    std::tm tmv{};
                    localtime_s(&tmv, &t);
                    std::strftime(b, sizeof b, "%H:%M", &tmv);
                    hasta = b;
                }
            return true;
        }
    return false;
}
static void conceder_conector(const mac::Contexto& X, int prof) {
    std::lock_guard<std::mutex> g(m_con);
    mac::Macarron m = mac::acunar(con_clave, "conector-" + std::to_string(++con_acunados));
    m = mac::atenuar(m, "platica=" + X.valores.at("platica"));
    m = mac::atenuar(m, "conector=" + X.valores.at("conector"));
    m = mac::atenuar(m, "antes=" + std::to_string(X.ahora + 1800));
    m = mac::atenuar(m, "efectos<=" + unir(X.efectos, "|"));
    if (const auto d = X.valores.find("dominio"); d != X.valores.end()) m = mac::atenuar(m, "dominio=" + d->second);
    if (prof > 0) m = mac::atenuar(m, "prof=" + std::to_string(prof));  // lo concedido dentro de una subtarea no vale en la madre
    con_permisos[X.valores.at("platica")].push_back(std::move(m));
}
static std::string ejecutar_conector(const cx::Conector& C, const cx::Herramienta& H, const Llamada& L, bool& error) {
    std::string aprobada;
    {
        std::lock_guard<std::mutex> g(m_con);
        aprobada = con_aprobadas[C.nombre];
    }
    const cx::Corrida R = cx::correr(C, aprobada, cx::peticion_llamada(H, L.args));
    std::printf("[conector] %s.%s: %s en %.0f ms\n", C.nombre.c_str(), H.nombre.c_str(), R.bien ? (R.es_error ? "error del conector" : "bien") : R.error.c_str(), R.ms);
    if (!R.bien) { error = true; return "No se pudo: " + R.error; }
    error = R.es_error;
    return R.texto.size() > 8000 ? cortar_utf8(R.texto, 8000) + "\n[…recortado]" : R.texto;
}
// docs/96 (C3): las firmas de los conectores aprobados, para que el motor sólo escriba llamadas a ellos bien formadas
static std::string firmas_conectores_json() {
    const auto cs = conectores_listos();
    std::string r;
    for (const auto& C : cs)
        for (const auto& H : C.herramientas) {
            std::string ps;
            for (const auto& P : H.firma.params) {
                static const char* const T[] = {"cadena", "entero", "numero", "booleano"};
                std::string vs;
                for (const auto& x : P.valores) vs += (vs.empty() ? "" : ",") + jstr(x);
                ps += (ps.empty() ? "" : ",") + std::string("{\"nombre\":") + jstr(P.nombre) + ",\"tipo\":\"" + T[static_cast<int>(P.tipo)] + "\",\"requerido\":" +
                      (P.requerido ? "1" : "0") + ",\"max_bytes\":" + std::to_string(P.max_bytes) + ",\"valores\":[" + vs + "]" +
                      (P.gramatica.empty() ? std::string() : ",\"gramatica\":" + jstr(P.gramatica)) + "}";  // docs/104 §8.5 (1)
            }
            r += (r.empty() ? "" : ",") + std::string("{\"nombre\":") + jstr(H.firma.nombre) + ",\"params\":[" + ps + "]}";
        }
    return r.empty() ? r : ",\"llamadas\":[" + r + "]";
}
static std::string conectores_json() {
    std::lock_guard<std::mutex> g(m_con);
    escanear_conectores();
    std::string r = "{\"activo\":true,\"carpeta\":" + jstr(ruta_u8(fs::absolute(dir_conectores()))) + ",\"conectores\":[";
    for (size_t i = 0; i < con_leidos.size(); ++i) {
        const auto& C = con_leidos[i];
        const auto it = con_aprobadas.find(C.nombre);
        std::string hs, efs, ds;
        for (const auto& H : C.herramientas) hs += (hs.empty() ? "" : ",") + jstr(cx::firma_corta(H) + " — " + H.descripcion);
        for (const auto& e : cx::nombres_efecto(C.efectos())) efs += (efs.empty() ? "" : ",") + jstr(e);
        for (const auto& d : C.dominios) ds += (ds.empty() ? "" : ",") + jstr(d);
        r += std::string(i ? "," : "") + "{\"nombre\":" + jstr(C.nombre) + ",\"version\":" + jstr(C.version) + ",\"descripcion\":" + jstr(C.descripcion) +
             ",\"huella\":" + jstr(C.huella.substr(0, 16)) + ",\"aprobado\":" + (it != con_aprobadas.end() && it->second == C.huella ? "true" : "false") +
             ",\"cambiado\":" + (it != con_aprobadas.end() && it->second != C.huella ? "true" : "false") + ",\"efectos\":[" + efs + "],\"dominios\":[" + ds +
             "],\"herramientas\":[" + hs + "],\"orden\":" + (C.transiciones.empty() ? "false" : "true") + "}";
    }
    r += "],\"malos\":[";
    for (size_t i = 0; i < con_malos.size(); ++i) r += std::string(i ? "," : "") + "{\"carpeta\":" + jstr(con_malos[i].first) + ",\"error\":" + jstr(con_malos[i].second) + "}";
    // docs/102: lo que espera en actualizaciones-pendientes, frente a lo que está en uso
    r += "],\"pendientes_carpeta\":" + jstr(ruta_u8(fs::absolute(dir_con_pendientes()))) + ",\"actualizaciones\":[";
    std::error_code ec;
    fs::create_directories(dir_con_pendientes(), ec);
    std::vector<fs::path> ps;
    for (const auto& d : fs::directory_iterator(dir_con_pendientes(), ec))
        if (d.is_directory(ec)) ps.push_back(d.path());
    std::sort(ps.begin(), ps.end());
    auto lista = [](const std::vector<std::string>& v) {
        std::string s;
        for (const auto& x : v) s += (s.empty() ? "" : ",") + jstr(x);
        return "[" + s + "]";
    };
    for (size_t i = 0; i < ps.size(); ++i) {
        cx::Conector N;
        std::string error;
        const bool ok = cx::leer_manifiesto(ps[i], N, error);
        r += std::string(i ? "," : "") + "{\"carpeta\":" + jstr(cx::u8(ps[i].filename())) + ",\"valido\":" + (ok ? "true" : "false");
        if (!ok) { r += ",\"error\":" + jstr(error) + "}"; continue; }
        const cx::Conector* A = nullptr;
        for (const auto& C : con_leidos)
            if (C.nombre == N.nombre) A = &C;
        const auto ef_n = cx::nombres_efecto(N.efectos());
        const auto ef_a = A ? cx::nombres_efecto(A->efectos()) : decltype(ef_n){};
        std::vector<std::string> mas;  // permisos que la nueva pide y la de ahora no
        for (const auto& e : ef_n)
            if (std::find(ef_a.begin(), ef_a.end(), e) == ef_a.end()) mas.push_back(e);
        for (const auto& d : N.dominios)
            if (!A || std::find(A->dominios.begin(), A->dominios.end(), d) == A->dominios.end()) mas.push_back("internet: " + d);
        r += ",\"nombre\":" + jstr(N.nombre) + ",\"version\":" + jstr(N.version) + ",\"descripcion\":" + jstr(N.descripcion) + ",\"huella\":" + jstr(N.huella.substr(0, 16)) +
             ",\"efectos\":" + lista(ef_n) + ",\"dominios\":" + lista(N.dominios) + ",\"actual\":" + (A ? jstr(A->version) : std::string("null")) +
             ",\"igual\":" + (A && A->huella == N.huella ? "true" : "false") + ",\"mas_permisos\":" + lista(mas) + "}";
    }
    return r + "]}";
}

// ¿hace falta que el usuario lo apruebe? (y una línea que lo explique en la página)
static bool necesita_permiso(const Llamada& L, std::string& explica) {
    if (L.nombre == "ejecutar_comando") { explica = "Ejecutar en " NG_SHELL " (carpeta de trabajo: " + ruta_u8(fs::absolute(dir_espacio())) + ")"; return true; }
    if (L.nombre == "escribir_archivo") {
        const fs::path p = resolver(L.arg("ruta"));
        std::error_code ec;
        explica = std::string(fs::exists(p, ec) ? "REEMPLAZAR el archivo " : "Crear el archivo ") + ruta_u8(fs::absolute(p, ec));
        return true;
    }
    if (L.nombre == "leer_archivo" || L.nombre == "listar_carpeta" || (O.transacciones && L.nombre == "buscar_en_archivo")) {
        const std::string r = L.arg("ruta");
        const fs::path p = r.empty() ? dir_espacio() : resolver(r);
        std::error_code ec;
        explica = (L.nombre == "leer_archivo" ? "Leer " : L.nombre == "listar_carpeta" ? "Listar " : "Buscar en ") + ruta_u8(fs::absolute(p, ec));
        return !dentro_de(p, O.datos);
    }
    if (L.nombre == "leer_terminal" || L.nombre == "detener_terminal") { explica = (L.nombre == "leer_terminal" ? "Leer la terminal " : "Detener la terminal ") + L.arg("terminal"); return false; }
    if (L.nombre == "ejecutar_script") { explica = "Ejecutar el guion " + L.arg("ruta"); return true; }
    if (L.nombre == "subtarea") { explica = "Subtarea en un contexto aparte: " + L.arg("encargo"); return false; }  // docs/88: sus llamadas piden lo suyo
    if (L.nombre == "conectores") { explica = "Consultar los conectores"; return false; }  // docs/96 (los «conector.herramienta», en el bucle)
    explica = "Buscar en los documentos";
    return false;
}
static std::string ejecutar_herramienta(const Llamada& L, const std::string& pid, std::vector<std::string>& fuentes, bool& error) {
    error = false;
    std::error_code ec;
    if (O.conectores && L.nombre == "conectores") return herramienta_conectores(L, error);  // docs/96
    if (L.nombre == "buscar_documentos") {
        const auto C = coleccion(pid, true);
        if (C.n == 0) return "No hay documentos: el usuario no adjuntó archivos de texto a esta plática y la biblioteca (" + ruta_u8(fs::absolute(dir_biblioteca())) + ") está vacía.";
        if (O.rag_lineas)  // docs/75: el agente lo pidió, así que no hay puerta; las líneas con más probabilidad hasta el presupuesto
            if (const auto I = indice_lineas(pid); I && !I->lineas.empty()) {
                rec::Opciones Ro;
                Ro.activa = true, Ro.presupuesto = BYTES_CONSULTA, Ro.valor_s = 0, Ro.min_cobertura = -1;
                const rec::Hallazgo H = rec::buscar(*I, L.arg("consulta"), rec::pesos_por_defecto(), Ro);
                if (H.contexto.empty()) return "No se encontró nada parecido a «" + L.arg("consulta") + "» en " + std::to_string(I->candidatas) + " líneas.";
                fuentes = H.fuentes;
                return H.contexto.substr(std::min(H.contexto.size(), std::strlen(rec::PREAMBULO) + 1));
            }
        const auto h = buscar(C, L.arg("consulta"), 4);
        if (h.empty()) return "No se encontró nada parecido a «" + L.arg("consulta") + "» en " + std::to_string(C.n) + " fragmentos.";
        std::string r;
        size_t total = 0;
        for (const auto& x : h) {
            if (total > BYTES_CONSULTA) break;
            const std::string t = cortar_utf8(x.t->texto, 1000);
            r += "### " + cita(*x.t) + "\n" + t + "\n";
            total += t.size(), fuentes.push_back(cita(*x.t));
        }
        return r;
    }
    if (L.nombre == "leer_archivo") {
        const std::string r = L.arg("ruta");
        const int desde = std::max(1, std::atoi(L.arg("desde").c_str())), hasta_dado = std::atoi(L.arg("hasta").c_str());
        const int hasta = hasta_dado >= desde ? hasta_dado : desde + 199;
        std::string t;
        if (texto_adjunto(pid, r, t)) {
            fuentes.push_back(r);
            return "Archivo adjunto «" + r + "» (" + std::to_string(contar_lineas(t)) + " líneas):\n" + numerar(t, desde, hasta, 3000);
        }
        const fs::path p = resolver(r);
        bool ok;
        const std::string b = fs::is_regular_file(p, ec) ? leer_archivo(p, &ok) : (ok = false, "");
        if (!ok) {
            const fs::path q = dir_biblioteca() / fs::path(ancho(r));  // también por nombre dentro de la biblioteca
            if (std::string e; fs::is_regular_file(q, ec) && texto_de(leer_archivo(q), ruta_u8(q.filename()), t, e)) {
                fuentes.push_back(r);
                return "Biblioteca «" + r + "» (" + std::to_string(contar_lineas(t)) + " líneas):\n" + numerar(t, desde, hasta, 3000);
            }
            error = true;
            return "No existe o no se puede leer: " + ruta_u8(fs::absolute(p, ec));
        }
        if (std::string e; !texto_de(b, ruta_u8(p.filename()), t, e)) { error = true; return "No se puede leer como texto (" + std::to_string(b.size()) + " bytes): " + e; }
        fuentes.push_back(ruta_u8(p));
        std::string edad;  // docs/78: lo sabe la interfaz, no el modelo
        if (O.reloj)
            if (const auto ft = fs::last_write_time(p, ec); !ec) {
                const double s = std::chrono::duration<double>(std::chrono::system_clock::now() - std::chrono::file_clock::to_sys(ft)).count();
                edad = ", modificado hace " + ng::piezas::reloj::duracion(s);
            }
        return ruta_u8(fs::absolute(p, ec)) + " (" + std::to_string(contar_lineas(t)) + " líneas" + edad + "):\n" + numerar(t, desde, hasta, 3000);
    }
    if (O.transacciones && L.nombre == "buscar_en_archivo") {  // docs/77: localizar antes de leer o editar, con tope (SWE-agent: la búsqueda resumida)
        const std::string r = L.arg("ruta");
        std::string q = L.arg("texto"), t;
        if (r.empty() || q.empty()) { error = true; return "Faltan la ruta o el texto."; }
        if (!texto_adjunto(pid, r, t)) {
            fs::path p = resolver(r);
            if (!fs::is_regular_file(p, ec)) p = dir_biblioteca() / fs::path(ancho(r));
            bool ok = false;
            const std::string b = fs::is_regular_file(p, ec) ? leer_archivo(p, &ok) : std::string();
            if (std::string e; !ok || !texto_de(b, ruta_u8(p.filename()), t, e)) { error = true; return "No existe o no se puede leer como texto: " + r; }
        }
        for (auto& ch : q) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        std::string sal;
        int linea = 1, hay = 0;
        for (size_t i = 0; i < t.size(); ++linea) {
            size_t e = t.find('\n', i);
            if (e == std::string::npos) e = t.size();
            std::string l = t.substr(i, e - i), m = l;
            if (!l.empty() && l.back() == '\r') l.pop_back();
            for (auto& ch : m) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (m.find(q) != std::string::npos && ++hay <= 50) sal += std::to_string(linea) + "| " + cortar_utf8(l, 300) + "\n";
            i = e + 1;
        }
        fuentes.push_back(r);
        if (!hay) return "«" + L.arg("texto") + "» no aparece en " + r + " (" + std::to_string(linea - 1) + " líneas).";
        return r + ": " + std::to_string(hay) + (hay == 1 ? " línea contiene «" : " líneas contienen «") + L.arg("texto") + "»:\n" + sal +
               (hay > 50 ? "[… y " + std::to_string(hay - 50) + " más: afina la búsqueda]\n" : "");
    }
    if (L.nombre == "listar_carpeta") {
        const fs::path p = L.arg("ruta").empty() ? dir_espacio() : resolver(L.arg("ruta"));
        fs::create_directories(dir_espacio(), ec);
        if (!fs::is_directory(p, ec)) { error = true; return "No es una carpeta: " + ruta_u8(fs::absolute(p, ec)); }
        std::vector<std::string> v;
        size_t n = 0;
        for (auto it = fs::directory_iterator(p, ec); !ec && it != fs::directory_iterator(); it.increment(ec), ++n)
            if (v.size() < 200) v.push_back(it->is_directory(ec) ? ruta_u8(it->path().filename()) + NG_BARRA : ruta_u8(it->path().filename()) + "  (" + std::to_string(it->file_size(ec)) + " bytes)");
        std::sort(v.begin(), v.end());
        std::string r = ruta_u8(fs::absolute(p, ec)) + " (" + std::to_string(n) + " entradas):\n";
        for (const auto& l : v) r += l + "\n";
        if (n > v.size()) r += "[… y " + std::to_string(n - v.size()) + " más]\n";
        return r;
    }
    if (L.nombre == "escribir_archivo") {
        const fs::path p = resolver(L.arg("ruta"));
        if (L.arg("ruta").empty()) { error = true; return "Falta la ruta."; }
        if (fuera_del_espacio(L.arg("ruta"))) { error = true; return "No se escribió: fuera de la carpeta de trabajo sólo con la huella (docs/117)."; }  // no debería llegar aquí
        if (!escribir_archivo(p, L.arg("contenido"))) { error = true; return "No se pudo escribir " + ruta_u8(fs::absolute(p, ec)); }
        return "Escrito " + ruta_u8(fs::absolute(p, ec)) + " (" + std::to_string(L.arg("contenido").size()) + " bytes).";
    }
    if (O.confinar && O.herramientas2 && (L.nombre == "leer_terminal" || L.nombre == "detener_terminal"))  // docs/80
        return leer_terminal(std::atoi(L.arg("terminal").c_str()), L.nombre == "detener_terminal", error);
    if (L.nombre == "ejecutar_comando") {
        if (recortar(L.arg("comando")).empty()) { error = true; return "Falta el comando."; }
        if (O.confinar && O.herramientas2 && es_verdad(L.arg("en_fondo"))) return abrir_terminal(L.arg("comando"), error);  // docs/80
        int codigo;
        bool agotado;
        std::string s, cerrados;
        if (O.confinar) {
            // docs/76: integridad baja + Job. Lee lo que lee el usuario, pero sólo escribe en la carpeta de trabajo; todo su
            // árbol muere con el plazo o al volver. Si no se puede confinar, NO se ejecuta.
            if (!confin_listo) { error = true; return "No se ejecutó: la carpeta de trabajo no se pudo preparar para confinar los comandos (" + confin_error + ")."; }
            confin::Confinamiento cf;
            cf.activa = true, cf.temporales = fs::absolute(dir_espacio()).wstring() + NG_TMP, cf.carpeta = raiz_comandos(), cf.plazo = std::chrono::minutes(2);
            cf.contenedor = sid_agente;  // docs/80: sin leer lo del usuario y sin red (nullptr: sólo integridad baja)
            cf.job_padre = job_agente;   // docs/83
            cf.red = orden_con_red, cf.entorno_minimo = O.libertad;
#ifndef _WIN32
            if (huella_orden) cf.fuera = huella_orden->vistas();
#endif
            const confin::Resultado cr = confin::lanzar(confin::orden_powershell(L.arg("comando")), cf);
#ifndef _WIN32
            orden_cortada = !cr.arranco || cr.agotado || !cr.avisos.empty() || cr.codigo == 137;
#endif
            if (!cr.arranco) { error = true; return "No se ejecutó: no se pudo confinar el proceso (" + cr.donde + ")."; }
            codigo = cr.codigo, agotado = cr.agotado, s = utf8_sano(cr.salida);
            for (const auto& q : cr.quedaban) cerrados += (cerrados.empty() ? "" : ", ") + q;
#ifndef _WIN32
            for (const auto& a : cr.avisos) s += (s.empty() || s.back() == '\n' ? "[" : "\n[") + a + "]\n";  // docs/117: los topes de la caja
#endif
        } else s = ejecutar_ps(L.arg("comando"), codigo, agotado);
        error = codigo != 0 || agotado;
        const std::string cab = std::string(agotado ? "[cortado a los 2 minutos]\n" : "") + (cerrados.empty() ? "" : "[al terminar se cerraron: " + cerrados + "]\n") + "código de salida: " +
                                std::to_string(codigo) + "\n" NG_AVISO_FUERA(L.arg("comando"), s);
        if (O.salida_resumida) {
            // docs/76: se enseña lo que más información lleva (con su número de línea y los huecos dichos) y la salida entera
            // queda en la carpeta de trabajo, para que el modelo pida el tramo que quiera con leer_archivo
            ng::piezas::salida::Opciones So;
            So.activa = true, So.presupuesto = 2500;
            const std::string limpia = recortar(s);
            // docs/82: con el modelo real, a «muéstrame la primera línea» contestó «código de salida: 0»; la salida va
            // entre marcas, aparte del código
            if (limpia.empty()) return cab + "(el comando no escribió nada)";
            const auto R = ng::piezas::salida::resumir(limpia, L.arg("comando"), So);
            std::string cuerpo = R.texto;
            while (!cuerpo.empty() && (cuerpo.back() == '\n' || cuerpo.back() == '\r')) cuerpo.pop_back();
            cuerpo = "lo que escribió el comando, entre las marcas ```:\n```\n" + cuerpo + "\n```\n";
            if (R.entera) return cab + cuerpo;
            static std::atomic<int> cuenta{0};
            const std::string nombre = ".salidas" NG_BARRA "salida_" + fecha("%Y%m%d_%H%M%S") + "_" + std::to_string(++cuenta) + ".txt";
#ifdef _WIN32
            const bool guardada = escribir_archivo(dir_espacio() / fs::path(ancho(nombre)), limpia);
#else
            const bool guardada = ng::piezas::trans::ruta_dentro(espacio_abs(), nombre).dentro && escribir_archivo(dir_espacio() / nombre, limpia);  // docs/117: un comando pudo cambiar .salidas por un enlace a fuera
#endif
            char pie[320];
            std::snprintf(pie, sizeof pie, "[Salida de %d líneas; se enseñan %d, con el %.0f %% de su información. %s]", R.lineas, R.mostradas, R.bits > 0 ? 100.0 * R.explicados / R.bits : 0.0,
                          guardada ? ("Entera en «" + nombre + "»: pide un tramo con leer_archivo (desde, hasta).").c_str() : "No se pudo guardar entera.");
            return cab + cuerpo + pie;
        }
        return cab + cabeza_y_cola(recortar(s), 2500);
    }
    error = true;
    return "No existe la herramienta «" + L.nombre + "». Las que hay: buscar_documentos, leer_archivo, listar_carpeta, escribir_archivo, ejecutar_comando.";
}
// el permiso que la página da (o no) a la llamada que espera
static struct {
    std::mutex m;
    std::condition_variable cv;
    std::string pid;
    int n = -1, decision = -1;
    bool ofrece_platica = false, en_platica = false;  // docs/83: la tarjeta ofrece «sí, en esta plática» y el usuario lo eligió
} permiso;

// ----------------------------------------------------------------------------- docs/83: libertad con capacidades
static std::mutex m_puntos;          // el almacén de puntos (bucle del agente y /api/volver)
static puntos::Almacen almacen;
static bool puntos_listos = false;
static std::string nota_volver;      // la próxima vez que hable el agente sabrá que el usuario volvió a un punto
static const char* const AVISO_INTERFAZ = "[Aviso de la interfaz: ";
static std::mutex m_capac;
static std::map<std::string, capac::Estado> estados_capac;  // por plática: lo que el modelo ha visto y lo concedido
// docs/86 H1: la etiqueta de la carpeta de trabajo (λ_C), en disco: sobrevive a la plática y a la interfaz
static capac::Carpeta carpeta_capac;
static fs::path archivo_carpeta() { return fs::path(O.datos) / "etiqueta_carpeta.txt"; }
static void guardar_carpeta() {  // con m_capac tomado
    std::string t = std::to_string(carpeta_capac.etiqueta) + "\n";
    for (std::string f : carpeta_capac.fuentes) {
        for (auto& ch : f) ch = ch == '\n' || ch == '\r' ? ' ' : ch;
        t += f + "\n";
    }
    escribir_archivo(archivo_carpeta(), t);
}
static void cargar_carpeta() {
    bool ok = false;
    const std::string t = leer_archivo(archivo_carpeta(), &ok);
    if (!ok) return;
    std::istringstream in(t);
    std::string l;
    if (std::getline(in, l)) carpeta_capac.etiqueta = std::clamp(std::atoi(l.c_str()), static_cast<int>(capac::PUBLICO), static_cast<int>(capac::PROTEGIDO));
    while (std::getline(in, l))
        if (!recortar(l).empty() && carpeta_capac.fuentes.size() < 12) carpeta_capac.fuentes.push_back(recortar(l));
}
// vacía de verdad: nada dentro salvo la carpeta de temporales, también vacía (un nombre de archivo ya es información)
static bool carpeta_vacia() {
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir_espacio(), ec)) {
        if (e.path().filename() == ".tmp" && fs::is_directory(e.path(), ec) && fs::is_empty(e.path(), ec)) continue;
        return false;
    }
    return !ec;
}
static std::wstring dir_concesiones() {
    std::error_code ec;
    return fs::absolute(fs::path(O.datos) / "concesiones", ec).wstring();
}
static std::vector<std::string> lineas_de(const std::string& t) {
    std::vector<std::string> v;
    std::istringstream in(t);
    for (std::string l; std::getline(in, l);)
        if (!recortar(l).empty()) v.push_back(recortar(l));
    return v;
}
// nivel de lo que la interfaz leería por el modelo (leer_archivo, listar_carpeta, buscar_en_archivo); -1: la carpeta de trabajo
static int nivel_lectura(const std::string& pid, const std::string& ruta, std::string& donde) {
    std::string t;
    if (!ruta.empty() && texto_adjunto(pid, ruta, t)) { donde = "el adjunto «" + ruta + "»"; return capac::USUARIO; }
    std::error_code ec;
    const fs::path p = ruta.empty() ? dir_espacio() : resolver(ruta);
    const fs::path a = fs::absolute(p, ec);
    donde = ruta_u8(a);
    if (dentro_de(p, dir_espacio())) return fs::exists(p, ec) ? -1 : capac::USUARIO;  // si no existe, leer_archivo lo busca en la biblioteca
    if (dentro_de(p, O.datos)) return capac::USUARIO;  // pláticas, biblioteca… (la carpeta de trabajo cuelga de aquí: va antes)
    const auto Z = huella::zonas_por_defecto(fs::absolute(dir_espacio(), ec).wstring(), fs::absolute(".", ec).wstring(), fs::absolute(O.datos, ec).wstring());
    return huella::clasificar(Z, ruta_u8(a)).zona == huella::Zona::usuario ? capac::USUARIO : capac::PROTEGIDO;
}
// La etiqueta de la plática al empezar un mensaje: lo que el modelo tiene delante. Si la interfaz se reinició, se rehace
// desde la plática guardada (lo concedido no: caduca con la interfaz, que es lo seguro). Se llama con m_capac tomado.
// docs/88: `hijas` son los mensajes de sus subtareas (lo que vieron volvió a la madre en su resultado)
static capac::Estado& estado_capac(const std::string& pid, const std::vector<Mensaje>& ms0, const std::vector<std::vector<Mensaje>>& hijas = {}) {
    const bool nueva = !estados_capac.count(pid);
    capac::Estado& E = estados_capac[pid];
    if (!memoria.empty()) E.ver(capac::USUARIO, "la memoria de pláticas anteriores");  // va en el sistema del modo agente
    std::vector<Mensaje> ms = ms0;
    if (nueva)
        for (const auto& h : hijas) ms.insert(ms.end(), h.begin(), h.end());
    for (const auto& m : ms) {
        if (m.rol == "user" && (!m.adj.empty() || !m.imgs.empty())) E.ver(capac::USUARIO, "los archivos adjuntos");
        if (m.rol == "user" && !m.contexto.empty()) {  // sin contar el aviso de la interfaz (una línea al principio)
            const bool aviso = m.contexto.rfind(AVISO_INTERFAZ, 0) == 0;
            const size_t k = aviso ? m.contexto.find('\n') : 0;
            if (!aviso || (k != std::string::npos && !recortar(m.contexto.substr(k)).empty())) E.ver(capac::USUARIO, "los documentos añadidos al mensaje");
        }
        if (!nueva || m.rol != "tool" || m.estado == "rechazado") continue;
        Llamada L;
        L.nombre = m.herramienta, L.args = m.args;
        if (L.nombre == "buscar_documentos") E.ver(capac::USUARIO, "los documentos");
        else if (L.nombre == "leer_archivo" || L.nombre == "listar_carpeta" || L.nombre == "buscar_en_archivo") {
            std::string donde;
            const int nv = nivel_lectura(pid, L.arg("ruta"), donde);
            if (nv >= 0) E.ver(nv, donde);
        } else if (!recortar(L.arg("lee")).empty()) E.ver(capac::USUARIO, "lo leído con «lee»");
    }
    return E;
}
static std::string limpio_linea(std::string s, size_t max) {
    for (auto& ch : s)
        if (ch == '\r' || ch == '\n' || ch == '\t') ch = ' ';
    return cortar_utf8(recortar(s), max);
}

// ----------------------------------------------------------------------------- docs/77: transacciones, monitor y verificar
static ng::piezas::trans::Transacciones T_agente;  // se abre al arrancar si --transacciones si
static std::mutex m_huellas;  // docs/79: las huellas aplicadas en esta sesión de la interfaz (para deshacerlas)
static std::map<std::string, std::shared_ptr<huella::Huella>> huellas;
static std::string espacio_abs() {
    std::error_code ec;
    return ruta_u8(fs::absolute(dir_espacio(), ec));
}
// Una edición, o una escritura dentro de la carpeta de trabajo, se prepara como transacción ANTES de pedir permiso: lo que
// el usuario aprueba es la terna ruta + preimagen + postimagen (p.id), y al aplicar se comprueba que el archivo sigue igual.
// Devuelve 0 (no aplica: el camino de siempre), 1 (preparada: `explica` lleva el cambio) o 2 (no se puede: `error` va al modelo).
static int preparar_transaccion(const Llamada& L, ng::piezas::trans::Propuesta& p, std::string& explica, std::string& error) {
    namespace tr = ng::piezas::trans;
    if (!O.transacciones || !T_agente.activa) return 0;
    const bool editar = L.nombre == "editar_archivo";
    if (!editar && L.nombre != "escribir_archivo") return 0;
    if (L.arg("ruta").empty()) { error = "Falta la ruta."; return 2; }
    const tr::RutaDentro rd = tr::ruta_dentro(espacio_abs(), L.arg("ruta"));
    if (!rd.dentro) {
        if (editar) { error = "editar_archivo sólo trabaja dentro de la carpeta de trabajo (" + rd.motivo + ")."; return 2; }
        return 0;  // escribir fuera: por la huella (docs/117 §6.2, docs/118)
    }
    const std::string todas = L.arg("todas");
    p = editar ? T_agente.proponer_edicion(L.arg("ruta"), L.arg("buscar"), L.arg("reemplazar"), todas == "true" || todas == "1")
               : T_agente.proponer_escritura(L.arg("ruta"), L.arg("contenido"));
    if (!p.ok) { error = p.error; return 2; }
    explica = std::string(!p.pre.existe ? "CREAR " : editar ? "EDITAR " : "REEMPLAZAR ") + p.relativa + "  (+" + std::to_string(p.puestas) + " −" + std::to_string(p.quitadas) +
              " líneas; se puede deshacer; id " + p.id.substr(0, 12) + ")" + (p.aviso.empty() ? "" : "\nAviso: " + p.aviso) + "\n" + cortar_utf8(p.diff, 6000);
    return 1;
}
// verificar(condicion): los predicados los evalúa la interfaz, sólo leyendo y sólo dentro de la carpeta de trabajo
static std::string verificar_condicion(const std::string& condicion, bool hay_codigo, long long codigo, const std::string& salida) {
    namespace tr = ng::piezas::trans;
    ng::monitor::Lector Le;
    Le.existe = [](const std::string& ruta, bool& existe, std::string& motivo) {
        const tr::RutaDentro rd = tr::ruta_dentro(espacio_abs(), ruta);
        if (!rd.dentro) { motivo = "fuera de la carpeta de trabajo: " + rd.motivo; return false; }
        existe = rd.existe;
        return true;
    };
    Le.leer = [](const std::string& ruta, std::string& contenido, std::string& motivo) {
        const tr::RutaDentro rd = tr::ruta_dentro(espacio_abs(), ruta);
        if (!rd.dentro) { motivo = "fuera de la carpeta de trabajo: " + rd.motivo; return false; }
        std::error_code ec;
        const fs::path p(ancho(rd.canonica));
        if (fs::file_size(p, ec) > MAX_ARCHIVO || ec) { motivo = ec ? "no se puede leer" : "pasa de 4 MB"; return false; }
        bool ok;
        contenido = leer_archivo(p, &ok);
        if (!ok) motivo = "no se puede leer";
        return ok;
    };
    Le.huella = [](const std::string& ruta, std::string& hex, std::string& motivo) {
        const tr::RutaDentro rd = tr::ruta_dentro(espacio_abs(), ruta);
        if (!rd.dentro) { motivo = "fuera de la carpeta de trabajo: " + rd.motivo; return false; }
        bool ok;
        const std::string b = leer_archivo(fs::path(ancho(rd.canonica)), &ok);
        if (!ok) { motivo = "no se puede leer"; return false; }
        ng::piezas::Sha256 s;
        s.poner(b.data(), b.size());
        hex = ng::piezas::hex(s.final());
        return true;
    };
    Le.hay_codigo = hay_codigo, Le.ultimo_codigo = codigo, Le.hay_salida = hay_codigo, Le.ultima_salida = salida;
    return ng::monitor::texto_verificacion(ng::monitor::verificar(condicion, Le));
}
// docs/76: el efecto previsto de un comando. Un PowerShell aparte que SÓLO analiza (herramientas/efectos/analizar_ast.ps1);
// se abre al arrancar y, si falla o tarda de más, ese comando queda en «no se sabe» y se abre otro para el siguiente
// (docs/130); con tres fallos seguidos ya no se insiste.
#ifdef _WIN32
static efectos::ayudante::Proceso g_ast;
static std::wstring ast_ps1;
static int ast_fallos = 0;
#endif
static std::mutex m_ast;
static bool ast_listo = false;  // docs/116: en Linux nunca (no hay PowerShell que analice): todo comando es «no se sabe»
static bool dictamen_comando(const std::string& comando, efectos::Dictamen& d) {
    std::lock_guard<std::mutex> g(m_ast);
    if (!ast_listo) return false;
#ifndef _WIN32
    (void)comando, (void)d;
    return false;
#else
    std::string resumen;
    if (!g_ast.resumir(comando, resumen, 5000)) {
        g_ast.cerrar();
        ast_listo = ++ast_fallos < 3 && g_ast.abrir(ast_ps1, true);
        std::printf("[efectos: el ayudante de análisis no contestó; %s]\n", ast_listo ? "se abrió otro" : "apagado"), std::fflush(stdout);
        return false;
    }
    ast_fallos = 0;
    d = efectos::dictaminar(resumen, espacio_abs(), efectos::politica_actual());
    return true;
#endif
}
static ng::monitor::Efecto mascara_de(efectos::Efecto e) {  // del retículo de docs/76 a la máscara del monitor
    namespace ef = ng::monitor::ef;
    if (e & efectos::BIT_CIMA) return ef::EJECUTA | ef::DESCONOCIDO;
    static const ng::monitor::Efecto por_accion[6] = {ef::LEE, ef::ESCRIBE, ef::BORRA, ef::EJECUTA, ef::RED, ef::SISTEMA};
    ng::monitor::Efecto m = 0;
    for (int a = 0; a < 6; ++a) {
        if (e & (1u << (2 * a))) m |= por_accion[a];
        if (e & (1u << (2 * a + 1))) m |= por_accion[a] | ef::FUERA;
    }
    return m;
}
// la máscara de efectos de una llamada para el monitor (sin el análisis de docs/76, un comando es «no se sabe»)
static ng::monitor::Efecto efecto_de(const Llamada& L) {
    namespace ef = ng::monitor::ef;
    if (L.nombre == "ejecutar_comando") return ef::EJECUTA | ef::DESCONOCIDO;
    if (L.nombre == "escribir_archivo" || L.nombre == "editar_archivo")
        return ef::ESCRIBE | (ng::piezas::trans::ruta_dentro(espacio_abs(), L.arg("ruta")).dentro ? 0u : ef::FUERA);
    if (L.nombre == "leer_archivo" || L.nombre == "listar_carpeta" || L.nombre == "buscar_en_archivo") {
        const std::string r = L.arg("ruta");
        return ef::LEE | (dentro_de(r.empty() ? dir_espacio() : resolver(r), O.datos) ? 0u : ef::FUERA);
    }
    if (L.nombre == "ejecutar_script") return ef::EJECUTA | ef::DESCONOCIDO;
    return ef::LEE;  // buscar_documentos, verificar, leer_terminal, detener_terminal
}

// ----------------------------------------------------------------------------- rutas
static const char* const PEDIR_RESUMEN =
    "Resume esta plática para tu memoria en una o dos frases, en tercera persona («El usuario…»). Incluye sólo lo que convenga recordar en "
    "pláticas futuras sobre el usuario: sus datos (nombre, gustos, planes), lo que pidió y lo que quedó pendiente. No incluyas lo que tú dijiste de ti "
    "mismo (lo que eres, si sientes o no, tus opiniones): eso no es un acuerdo. Escribe sólo el resumen.";  // docs/92 (antes: «…y lo que acordaron»; docs/90)

// los adjuntos del mensaje: imágenes y archivos de texto (docs/68)
static void adjuntar(Platica& P, Mensaje& m, const Valor* vi, const Valor* va, std::vector<std::string>& avisos) {
    if (vi && vi->es_lista())
        for (size_t k = 0; k < vi->lista.size() && k < 8; ++k) {
            const Valor& i = vi->lista[k];
            const std::string tipo = cad(i["tipo"]);
            const std::string ext = tipo == "image/png" ? ".png" : tipo == "image/jpeg" ? ".jpg" : tipo == "image/gif" ? ".gif" : tipo == "image/webp" ? ".webp" : "";
            std::string bytes;
            if (ext.empty() || !base64(cad(i["datos"]), bytes) || bytes.empty() || bytes.size() > (12u << 20)) { avisos.push_back("imagen no admitida: " + cad(i["nombre"])); continue; }
            Imagen g2;
            g2.nombre = primeros(cad(i["nombre"]), 80), g2.tipo = tipo;
            g2.ancho = i["ancho"] ? static_cast<int>(i["ancho"]->entero(0)) : 0, g2.alto = i["alto"] ? static_cast<int>(i["alto"]->entero(0)) : 0;
            const size_t punto = g2.nombre.rfind('.');
            g2.archivo = std::to_string(P.ms.size()) + "_" + std::to_string(k) + "_" + sanear(punto == std::string::npos ? g2.nombre : g2.nombre.substr(0, punto)) + ext;
            // docs/69: el RGB que verá el modelo (lados múltiplos de 32, hasta 1024 × 1024)
            std::string px;
            const int rw = i["rgb_ancho"] ? static_cast<int>(i["rgb_ancho"]->entero(0)) : 0, rh = i["rgb_alto"] ? static_cast<int>(i["rgb_alto"]->entero(0)) : 0;
            const bool con_rgb = rw > 0 && rh > 0 && rw % 32 == 0 && rh % 32 == 0 && static_cast<long long>(rw) * rh <= (1 << 20) && base64(cad(i["rgb"]), px) &&
                                 px.size() == static_cast<size_t>(rw) * rh * 3;
            if (P.fantasma) {
                g2.bytes = std::make_shared<std::string>(std::move(bytes));
                if (con_rgb) g2.rw = rw, g2.rh = rh, g2.rgb = std::make_shared<std::string>(std::move(px));
            } else {
                if (!escribir_archivo(dir_imagenes(P.id) / g2.archivo, bytes)) continue;
                if (con_rgb && escribir_archivo(dir_imagenes(P.id) / (g2.archivo + ".rgb"), px))
                    g2.rw = rw, g2.rh = rh, g2.rgb_ruta = ruta_u8(dir_imagenes(P.id) / (g2.archivo + ".rgb"));
            }
            m.imgs.push_back(std::move(g2));
        }
    if (va && va->es_lista())
        for (size_t k = 0; k < va->lista.size() && k < 10; ++k) {
            const Valor& i = va->lista[k];
            const std::string nombre = primeros(cad(i["nombre"]), 100);
            std::string bytes, t, err;
            const std::string ext = minusculas(ruta_u8(fs::path(ancho(nombre)).extension()));
            const bool doc = documentos::es_documento(ext);
            if (!base64(cad(i["datos"]), bytes) || bytes.size() > (doc ? MAX_DOCUMENTO : MAX_ARCHIVO)) { avisos.push_back(nombre + (doc ? ": más de 30 MB" : ": más de 4 MB")); continue; }
            if (ext == ".zip" || !texto_de(bytes, nombre, t, err)) {
                avisos.push_back(nombre + ": " + (doc ? err : "no es texto (Quetzal lee archivos de texto y documentos PDF, Word, Excel, PowerPoint, OpenDocument y EPUB)"));
                continue;
            }
            if (t.size() > (8u << 20)) t = cortar_utf8(t, 8u << 20) + "\n[… el resto del documento no se guardó: más de 8 MB de texto]\n";
            Adjunto a;
            a.nombre = nombre, a.bytes = t.size(), a.lineas = contar_lineas(t);
            const size_t punto = nombre.rfind('.');
            std::string e2 = punto == std::string::npos ? "" : sanear(nombre.substr(punto + 1), "txt");
            // los documentos se guardan ya convertidos a texto: «informe_pdf.txt»
            a.archivo = std::to_string(P.ms.size()) + "_" + std::to_string(k) + "_" + sanear(punto == std::string::npos ? nombre : nombre.substr(0, punto), "archivo") +
                        (doc ? "_" + e2.substr(0, 8) + ".txt" : e2.empty() ? ".txt" : "." + e2.substr(0, 8));
            if (P.fantasma) a.texto = std::make_shared<std::string>(std::move(t));
            else if (!escribir_archivo(dir_archivos(P.id) / a.archivo, t)) { avisos.push_back(nombre + ": no se pudo guardar"); continue; }
            m.adj.push_back(std::move(a));
        }
}
// lo que se añade al mensaje: los archivos enteros si caben; si no (o sin adjuntos), los fragmentos más parecidos
static void poner_contexto(const std::string& pid, Mensaje& m, bool agente) {
    size_t total = 0;
    std::vector<std::pair<const Adjunto*, std::string>> textos;
    for (const auto& a : m.adj) {
        std::string t;
        if (texto_adjunto(pid, a.archivo, t)) total += t.size(), textos.emplace_back(&a, std::move(t));
    }
    if (!textos.empty() && total <= CABEN_ENTEROS) {
        for (const auto& [a, t] : textos) {
            m.contexto += std::string(m.contexto.empty() ? "" : "\n\n") + "### Archivo «" + a->nombre + "» (" + std::to_string(a->lineas) + " líneas)\n```\n" + t +
                          (t.empty() || t.back() == '\n' ? "" : "\n") + "```";
            m.fuentes.push_back(a->nombre + " (entero)");
        }
        return;
    }
    if (agente) return;  // el agente busca o lee por su cuenta (buscar_documentos, leer_archivo): F91, la biblioteca colada costó 866 tokens
    const auto C = coleccion(pid, true);
    if (C.n == 0) return;
    const auto h = buscar(C, m.texto + (textos.empty() ? "" : " " + textos[0].first->nombre), 6);
    // lo que ya está en el contexto de la plática no se repite (F91: el archivo entero volvía como fragmento)
    std::vector<std::string> previos;
    {
        std::lock_guard<std::mutex> g(m_datos);
        if (const Platica* P = buscar_platica(pid))
            for (const auto& x : P->ms)
                if (!x.contexto.empty() && &x != &P->ms.back()) previos.push_back(x.contexto);
    }
    auto ya_esta = [&](const Trozo* t) {
        for (const auto& p : previos)
            if (p.find(recortar(t->texto)) != std::string::npos) return true;
        return false;
    };
    if (O.rag_lineas) {
        // docs/75: híbrido. SI se añade algo lo deciden dos puertas (la de siempre, por trozo, o la cobertura, por sección);
        // QUÉ líneas y cuántas lo decide la pieza, hasta O.rag_bytes. Lo mejor queda al final, pegado a la pregunta.
        const std::string consulta = m.texto + (textos.empty() ? "" : " " + textos[0].first->nombre);
        bool claro_actual = false;
        for (const auto& x : h) claro_actual = claro_actual || (x.puntos >= 2.0 && x.cubre >= std::max(2, (x.terminos * 2 + 4) / 5));
        if (const auto I = indice_lineas(pid); I && !I->lineas.empty()) {
            rec::Opciones Ro;
            Ro.activa = true, Ro.presupuesto = O.rag_bytes, Ro.valor_s = 0, Ro.mejor_al_final = true;
            if (!textos.empty() || claro_actual || rec::cobertura(*I, consulta).palabras > Ro.min_cobertura) {
                std::vector<char> estado(I->lineas.size(), 0);  // lo que ya está en el contexto de la plática no se repite
                if (!previos.empty())
                    for (size_t i = 0; i < estado.size(); ++i) {
                        if (!I->candidata(static_cast<int>(i)) || I->lineas[i].bytes < 24) continue;
                        const std::string l(I->texto(static_cast<int>(i)));
                        for (const auto& p : previos)
                            if (p.find(l) != std::string::npos) { estado[i] = 1; break; }
                    }
                std::vector<float> F;
                std::vector<double> p;
                if (rec::rasgos(*I, consulta, F)) {
                    const double pn = rec::posterior(*I, F, rec::pesos_por_defecto(), &estado, p);
                    const rec::Hallazgo H = rec::elegir(*I, p, pn, Ro);
                    if (!H.contexto.empty()) {
                        m.contexto = H.contexto, m.fuentes = H.fuentes;
                        return;
                    }
                }
            }
            if (textos.empty()) return;
        }
        // con adjuntos nuevos y sin hallazgo: sigue lo de siempre (el principio del primer archivo)
    }
    size_t usado = 0;
    std::vector<const Trozo*> v;
    for (const auto& x : h) {
        // sin adjuntos nuevos, sólo si el parecido es claro: BM25 ≥ 2 y al menos el 40 % de las palabras de la pregunta
        const bool claro = x.puntos >= 2.0 && x.cubre >= std::max(2, (x.terminos * 2 + 4) / 5);
        if ((textos.empty() && !claro) || ya_esta(x.t)) continue;
        if (usado + x.t->texto.size() <= BYTES_CONSULTA) v.push_back(x.t), usado += x.t->texto.size();
    }
    if (v.empty() && !textos.empty()) {  // nada parecido: el principio del primer archivo
        const auto p = trozos_de("adj:" + pid + "/" + textos[0].first->archivo + "|" + std::to_string(textos[0].first->bytes), textos[0].first->nombre,
                                 [&](std::string& t) { t = textos[0].second; return true; });
        for (const auto& t : *p)
            if (usado + t.texto.size() <= BYTES_CONSULTA) v.push_back(&t), usado += t.texto.size();
    }
    if (v.empty()) return;
    m.contexto = "Fragmentos de los documentos que pueden venir al caso (cita el archivo y las líneas si los usas):";
    for (const Trozo* t : v) m.contexto += "\n\n### " + cita(*t) + "\n```\n" + t->texto + "```", m.fuentes.push_back(cita(*t));
}

// ----------------------------------------------------------------------------- docs/103: guía de la interfaz
// La guía (--guia, p. ej. web\quetzal_guia.md) se vuelve a leer en cada mensaje. Va con el mensaje SÓLO si la pregunta trae
// una «pista» (cómo, dónde, botón, apartado…) y alguna «clave» de un apartado; como mucho los 2 apartados con más claves, y
// nunca uno que ya se dio en esta plática (el motor ya lo tiene delante). Así no cuesta nada en las demás preguntas.
static std::string plegar(const std::string& s) {  // minúsculas, sin acentos, lo demás a espacios; un espacio entre palabras
    std::string r = " ";
    auto pon = [&](char ch) { if (ch != ' ' || r.back() != ' ') r += ch; };
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) { pon(std::isalnum(c) ? static_cast<char>(std::tolower(c)) : ' '); continue; }
        if (c == 0xC3 && i + 1 < s.size()) {
            const unsigned char d = static_cast<unsigned char>(s[++i]);
            const char* m = "aaaaaaaceeeeiiiidnooooo ouuuuy  aaaaaaaceeeeiiiidnooooo ouuuuy y";  // 0x80..0xBF (Latin-1 0xC0..0xFF)
            const char x = d >= 0x80 && d <= 0xBF ? m[d - 0x80] : ' ';
            pon(x == 'd' ? ' ' : x);
            continue;
        }
        pon(' ');
        while (i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) ++i;  // el resto de esa letra
    }
    if (r.back() != ' ') r += ' ';
    return r;
}
struct ApartadoGuia {
    std::string titulo, texto;
    std::vector<std::string> claves;  // ya plegadas, con un espacio a cada lado
};
static std::vector<ApartadoGuia> leer_guia(std::vector<std::string>& pistas) {
    std::vector<ApartadoGuia> v;
    std::stringstream ss(leer_archivo(fs::path(ancho(O.guia))));
    auto lista = [](const std::string& l) {
        std::vector<std::string> r;
        std::stringstream s(l);
        for (std::string x; std::getline(s, x, ',');)
            if (const std::string p = plegar(x); p != " ") r.push_back(p);
        return r;
    };
    for (std::string l; std::getline(ss, l);) {
        if (!l.empty() && l.back() == '\r') l.pop_back();
        if (l.size() >= 3 && static_cast<unsigned char>(l[0]) == 0xEF) l.erase(0, 3);  // BOM
        if (l.rfind("## ", 0) == 0) { v.push_back({recortar(l.substr(3)), "", {}}); continue; }
        if (l.rfind("# ", 0) == 0 || l == "#") continue;
        if (l.rfind("pistas:", 0) == 0 && v.empty()) { pistas = lista(l.substr(7)); continue; }
        if (v.empty()) continue;
        if (l.rfind("claves:", 0) == 0 && v.back().claves.empty()) { v.back().claves = lista(l.substr(7)); continue; }
        v.back().texto += l + "\n";
    }
    for (auto& a : v) a.texto = recortar(a.texto);
    return v;
}
static std::string guia_para(const std::string& pid, const std::string& pregunta) {
    if (O.guia.empty() || pregunta.empty()) return "";
    std::vector<std::string> pistas;
    const auto apartados = leer_guia(pistas);
    const std::string q = plegar(pregunta);
    bool pista = false;
    for (const auto& p : pistas) pista = pista || q.find(p) != std::string::npos;
    if (!pista) return "";
    std::string dadas;  // lo que ya se dio en esta plática
    {
        std::lock_guard<std::mutex> g(m_datos);
        if (const Platica* P = buscar_platica(pid))
            for (const auto& x : P->ms) dadas += x.guia;
    }
    std::vector<std::pair<int, const ApartadoGuia*>> v;
    for (const auto& a : apartados) {
        int puntos = 0;
        for (const auto& k : a.claves)
            if (q.find(k) != std::string::npos) puntos += static_cast<int>(std::count(k.begin(), k.end(), ' ')) - 1;  // nº de palabras de la clave
        if (puntos > 0 && !a.texto.empty() && dadas.find("### " + a.titulo + "\n") == std::string::npos) v.emplace_back(puntos, &a);
    }
    if (v.empty()) return "";
    std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::string r = "[Guía de la interfaz de Quetzal, para explicar cómo se usa (no inventes botones ni pasos que no estén aquí):]";
    for (size_t i = 0; i < v.size() && i < 2 && v[i].first >= v[0].first; ++i) r += "\n\n### " + v[i].second->titulo + "\n" + v[i].second->texto;  // el 2.º sólo si empata
    return r;
}

static bool evento(SOCKET c, const std::string& json) { return trozo(c, json + "\n"); }

// docs/88 (definidas tras chat)
static void bucle_agente(SOCKET c, const std::string& pid, bool agente, const Mensaje& m, int prof, int base_n, bool& vivo, int& paso, size_t& bytes_total, std::string* final);
static std::string correr_subtarea(SOCKET c, const std::string& pid_madre, const std::string& encargo, int k, bool& vivo, size_t& bytes_total, bool& error);
static constexpr int MAX_SUBTAREAS = 3;        // por mensaje del usuario
static constexpr size_t MAX_RESULTADO_SUB = 1500;  // bytes: lo que la plática madre crece por subtarea es |encargo| + esto

static void chat(SOCKET c, const Peticion& pt) {
    Valor v;
    if (!ng::json::leer(pt.cuerpo, v) || !v.es_objeto()) { responder(c, 400, "text/plain; charset=utf-8", "JSON malo\n"); return; }
    const std::string id = cad(v["id"]), texto = recortar(cad(v["texto"]));
    const bool es_fantasma = v["fantasma"] && v["fantasma"]->entero(0) != 0;
    const bool agente = v["agente"] && v["agente"]->entero(0) != 0;
#ifndef _WIN32
    // docs/117: en Linux el modo agente existe sólo con la caja (--confinar si); sin ella no hay límite que valga
    if (agente && !confin_listo) {
        responder(c, 400, "text/plain; charset=utf-8", O.confinar ? "El modo agente no está disponible: la caja de los comandos no se pudo preparar (" + confin_error + ").\n"
                                                                  : std::string("El modo agente está apagado: arranca la interfaz con --confinar si (docs/117). El chat sí funciona.\n"));
        return;
    }
#endif
    const double temp_pedida = v["temperatura"] && v["temperatura"]->es_numero() && std::isfinite(v["temperatura"]->num) ? std::clamp(v["temperatura"]->num, 0.0, 2.0) : 0.0;  // docs/97
    const Valor* vi = v["imagenes"];
    const Valor* va = v["archivos"];
    const bool hay_adj = (vi && vi->es_lista() && !vi->lista.empty()) || (va && va->es_lista() && !va->lista.empty());
    if (texto.empty() && !hay_adj) { responder(c, 400, "text/plain; charset=utf-8", "falta el texto\n"); return; }
    std::unique_lock<std::timed_mutex> motor(m_motor, std::chrono::minutes(15));
    if (!motor.owns_lock()) { responder(c, 409, "text/plain; charset=utf-8", "Quetzal lleva 15 minutos ocupado con otra respuesta\n"); return; }
    // docs/128: si el motor aún carga (o se cayó), se dice antes de guardar nada; la página deja el mensaje en espera
    if (!motor_exe.empty() && estado_motor() == "null") {
        const std::string a = leer_aviso();
        responder(c, 503, "text/plain; charset=utf-8", a.empty() ? "Quetzal todavía está cargando el modelo\n" : a + "\n");
        return;
    }
    // docs/97: con el motor tomado (una respuesta a la vez); vuelven a 0 al salir, así los resúmenes siguen siendo voraces
    struct Restaura { ~Restaura() { temperatura_mensaje = 0; } } restaura;
    temperatura_mensaje = temp_pedida, tokens_mensaje = 0;
    // la plática y el mensaje del usuario (con sus adjuntos)
    std::string pid;
    std::vector<std::string> avisos;
    Mensaje m;
    {
        std::lock_guard<std::mutex> g(m_datos);
        Platica* P;
        if (es_fantasma) {
            if (id != "fantasma") {  // un fantasma nuevo (y fuera las subtareas del anterior, docs/88)
                fantasma.ms.clear(), fantasma.creada = fecha();
                std::erase_if(platicas, [](const auto& kv) { return kv.second.madre == "fantasma"; });
            }
            P = &fantasma;
        } else if (!id.empty() && platicas.count(id)) P = &platicas[id];
        else {
            Platica n;
            n.id = id_nuevo(), n.creada = fecha();
            P = &(platicas[n.id] = n);
        }
        P->agente = agente;
        m.rol = "user", m.texto = texto, m.fecha = fecha(), m.t = static_cast<long long>(std::time(nullptr));
        if (O.reloj) m.reloj = turno_reloj(*P, m.t);  // docs/78: antes de añadirlo (la pausa es hasta el mensaje anterior)
        adjuntar(*P, m, vi, va, avisos);
        if (P->titulo.empty() || (P->fantasma && P->ms.empty()))
            P->titulo = P->fantasma ? "Plática fantasma" : primeros(!texto.empty() ? texto : !m.adj.empty() ? m.adj[0].nombre : "Imagen", 60);
        pid = P->id;
        P->ms.push_back(m);  // ya con sus adjuntos (para que el contexto los encuentre); se completa abajo
    }
    {
        poner_contexto(pid, m, agente);
        if (!O.guia.empty()) m.guia = guia_para(pid, texto);  // docs/103
        if (O.conectores && agente && !texto.empty()) m.catalogo = catalogo_para(texto);  // docs/96 (C2)
        if (O.libertad && agente) {  // docs/83: si el usuario devolvió la carpeta a un punto, el modelo lo sabe (una línea, al principio)
            std::lock_guard<std::mutex> g(m_puntos);
            if (!nota_volver.empty()) m.contexto = AVISO_INTERFAZ + nota_volver + "]" + (m.contexto.empty() ? "" : "\n\n" + m.contexto), nota_volver.clear();
        }
        std::lock_guard<std::mutex> g(m_datos);
        if (Platica* P = buscar_platica(pid)) P->ms.back() = m, P->actualizada = fecha(), guardar(*P);
    }
    if (O.libertad && agente) {  // docs/83: la etiqueta de la plática (lo que el modelo tiene delante)
        std::vector<Mensaje> ms;
        std::vector<std::vector<Mensaje>> hijas;  // docs/88
        {
            std::lock_guard<std::mutex> g(m_datos);
            if (const Platica* P = buscar_platica(pid)) ms = P->ms;
            for (const auto& [hid, H] : platicas)
                if (H.madre == pid) hijas.push_back(H.ms);
        }
        std::lock_guard<std::mutex> g(m_capac);
        estado_capac(pid, ms, hijas);
    }
    // docs/106 §16: --creativa T: un pedido creativo (un poema, un cuento, ideas…) con la temperatura de la página en 0
    if (O.creativa > 0 && temp_pedida == 0 && !agente && ng::piezas::creativo::pide_texto_creativo(texto)) {
        temperatura_mensaje = O.creativa;
        char b[96];
        const int d = static_cast<int>(std::lround(O.creativa * 10));
        std::snprintf(b, sizeof b, "Texto creativo: se responde con temperatura %d,%d.", d / 10, d % 10);
        avisos.push_back(b);
    }
    std::string cab = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\nTransfer-Encoding: chunked\r\nX-Quetzal-Platica: " + pid + "\r\n";
    cab += COMUNES;
    cab += "\r\n";
    bool vivo = enviar_todo(c, cab);
    vivo = vivo && evento(c, "{\"e\":\"platica\",\"id\":" + jstr(pid) + "}");
    for (const auto& a : avisos) vivo = vivo && evento(c, "{\"e\":\"nota\",\"t\":" + jstr(a) + "}");
    if (!m.fuentes.empty()) {
        std::string f = "{\"e\":\"fuentes\",\"f\":[";
        for (size_t k = 0; k < m.fuentes.size(); ++k) f += (k ? "," : "") + jstr(m.fuentes[k]);
        vivo = vivo && evento(c, f + "]}");
    }
    int paso = 0;
    size_t bytes_total = 0;
    bucle_agente(c, pid, agente, m, 0, 0, vivo, paso, bytes_total, nullptr);  // docs/88: el bucle, aparte (la subtarea lo reutiliza)
    if (vivo && agente && paso == MAX_PASOS) vivo = evento(c, "{\"e\":\"nota\",\"t\":" + jstr("Quetzal llegó al límite de " + std::to_string(MAX_PASOS) + " pasos en este mensaje.") + "}");
    if (vivo) evento(c, "{\"e\":\"fin\"}"), enviar_todo(c, "0\r\n\r\n", 5);
    std::printf("[%s] %zu bytes de respuesta en %d paso(s)%s\n", pid.c_str(), bytes_total, paso + (paso < MAX_PASOS ? 1 : 0), vivo ? "" : " (cortada)");
}

// docs/88: el bucle del agente de un mensaje. prof 0: la plática; prof 1: una subtarea (no abre otras, no escribe texto en la
// página: sólo sus llamadas, con n = base_n + paso para que la página no las confunda). *final recibe su último texto.
static void bucle_agente(SOCKET c, const std::string& pid, bool agente, const Mensaje& m, int prof, int base_n, bool& vivo, int& paso, size_t& bytes_total, std::string* final) {
    bool avisado = false;
    int n_subtareas = 0;
    // docs/77: el monitor de este mensaje (apagado deja pasar todo y no guarda nada) y lo que `verificar` sabe del último comando
    ng::monitor::Opciones mop;
    mop.activa = O.monitor && agente, mop.pasos_max = MAX_PASOS;
    // docs/83 (build 83): con --libertad si, cuándo hay tarjeta por lo que la llamada HACE lo decide capac::decidir (la caja,
    // los puntos y lo declarado); la política P4 del monitor (tarjeta para todo lo que escribe, borra o ejecuta) la anulaba
    // siempre (medido con el modelo real). El monitor conserva la procedencia, los presupuestos, los ciclos y las insistencias.
    if (O.libertad) mop.aprobacion = ng::monitor::Politica::nada();
    // docs/86 H4: dentro de la caja todo se deshace con el punto; la procedencia (argumentos copiados de lo no confiable)
    // sólo protege algo en lo que sale de ella: la red y lo de fuera (declarado o no)
    if (O.libertad) mop.procedencia_en = ng::monitor::Politica{{ng::monitor::ef::RED, ng::monitor::ef::FUERA}};
    ng::monitor::Monitor mon(mop);
    const bool mon_activo = mop.activa;
    bool cortado = false, hay_codigo = false;
    long long ultimo_codigo = 0;
    std::string ultima_salida;
    std::set<std::string> puras_hechas;  // docs/104 §8: llamadas a conectores sin efectos ya hechas en este mensaje
    // docs/104 §8.5 (3), --veto si: lo que el motor ya no deja escribir en este mensaje (formas normales y nombres)
    std::set<std::string> vetadas, nombres_vetados;
    std::map<std::string, int> rechazos;
    std::set<std::string> rechazadas_fn;  // docs/104 §8.16: de las vetadas, las que el usuario rechazó
    bool contestar_ya = false;            // docs/104 §8.16: hubo una repetida; el paso siguiente sólo puede contestar
    if (mon_activo) {
        mon.nuevo_mensaje(m.texto);
        if (!m.contexto.empty()) mon.no_confiable("los documentos añadidos al mensaje", m.contexto);
    }
    for (; paso < (agente ? MAX_PASOS : 1) && vivo; ++paso) {
        std::vector<Mensaje> ms;
        {
            std::lock_guard<std::mutex> g(m_datos);
            const Platica* P = buscar_platica(pid);
            if (!P) break;
            ms = P->ms;
        }
        // lo generado va a la página según llega; en modo agente se retiene desde «<tool_call>»
        std::string acum, dicho, error;
        size_t mostrado = 0;
        static const std::string ABRE = "<tool_call>";
        auto al_trozo = [&](const std::string& t) {
            acum += t;
            vivo = vivo && evento(c, "{\"e\":\"tok\",\"n\":" + std::to_string(++tokens_mensaje) + "}");  // docs/97: el contador de la página
            size_t hasta = acum.size();
            if (agente) {
                const size_t a = acum.find(ABRE);
                if (a != std::string::npos) hasta = a;
                else
                    for (size_t k = std::min(ABRE.size() - 1, acum.size()); k > 0; --k)
                        if (acum.compare(acum.size() - k, k, ABRE, 0, k) == 0) { hasta = acum.size() - k; break; }
            }
            if (prof > 0) mostrado = hasta;  // docs/88: lo que piensa la subtarea no va a la página (sólo su resultado, a la plática)
            if (hasta > mostrado) vivo = vivo && evento(c, "{\"e\":\"texto\",\"t\":" + jstr(acum.substr(mostrado, hasta - mostrado)) + "}"), mostrado = hasta;
            return vivo;
        };
        size_t desde = 0;
        if (O.veto && agente) {  // docs/104 §8.5 (3): el veto de este paso (el último no puede llamar: el mensaje acaba con texto)
            veto_paso = VetoPaso{};
            veto_paso.activo = true;
            veto_paso.nombres.assign(nombres_vetados.begin(), nombres_vetados.end());
            veto_paso.llamadas.assign(vetadas.begin(), vetadas.end());
            veto_paso.rechazadas.assign(rechazadas_fn.begin(), rechazadas_fn.end());  // docs/106 §11
            veto_paso.sin_llamadas = paso + 1 >= MAX_PASOS || contestar_ya;
        }
        bool ok = completar(ms, "", O.max_respuesta, agente, al_trozo, dicho, error, &desde);
        // docs/106 (A5): cortada por el tope de tokens y sin una llamada a medias: el motor sigue ESA respuesta (mismo veto)
        for (int s = 0; ok && vivo && s < O.continuar && dicho.find("<tool_call>") == std::string::npos && fin_motor() == "tope"; ++s) {
            std::vector<Mensaje> ms2 = ms;
            Mensaje a;
            a.rol = "assistant", a.texto = dicho;
            ms2.push_back(std::move(a));
            std::string mas;
            continuar_siguiente = true;
            ok = completar(ms2, "", O.max_respuesta, agente, al_trozo, mas, error, &desde);
            continuar_siguiente = false;
            if (ok) dicho += mas;
            std::printf("[%s] paso %d: la respuesta llegó al tope de %d tokens; continuación %d: +%zu bytes%s\n", pid.c_str(), paso, O.max_respuesta, s + 1, mas.size(), ok ? "" : " (falló)");
            std::fflush(stdout);
        }
        veto_paso.activo = false;
        Llamada L;
        const bool llama = agente && ok && analizar_llamada(dicho, L);
        // docs/96: conectores con «usar» = la llamada directa «conector.herramienta» con el resto de parámetros (mismos
        // permisos, macarrones y orden de pasos: todo lo de abajo ve el nombre con punto)
        if (llama && O.conectores && L.nombre == "conectores") {
            if (const std::string u = recortar(L.arg("usar")); !u.empty() && u.find('.') != std::string::npos) {
                Llamada D;
                D.nombre = u;
                for (const auto& [k, v] : L.args)
                    if (k != "usar" && k != "buscar" && k != "describir") D.args.emplace_back(k, v);
                L = std::move(D);
            }
        }
        if (!llama && final) *final = ok ? dicho : "";  // docs/88: la conclusión de la subtarea
        if (!llama && prof > 0) mostrado = dicho.size();
        if (!llama && mostrado < dicho.size() && vivo) vivo = evento(c, "{\"e\":\"texto\",\"t\":" + jstr(dicho.substr(mostrado)) + "}");
        if (!ok && vivo) evento(c, "{\"e\":\"nota\",\"t\":" + jstr(error) + "}");
        if (vivo && desde > 0 && !avisado)
            vivo = evento(c, "{\"e\":\"nota\",\"t\":" + jstr("La plática ya no cabe entera en la memoria de trabajo de Quetzal: no ve los " + std::to_string(desde) + " mensajes más antiguos.") + "}"),
            avisado = true;
        // docs/106 (A6): la respuesta final de un mensaje que usó herramientas: sus cifras que no salen ni de lo que escribió
        // el usuario ni de lo que devolvieron las herramientas (piezas/cifras.hpp). Se avisa y queda con el mensaje.
        std::string cifras_txt;
        if (O.cifras && agente && ok && !llama && !dicho.empty()) {
            size_t u = ms.size();
            while (u > 0 && ms[u - 1].rol != "user") --u;
            std::vector<std::string> fuentes;
            bool hubo = false;
            for (size_t i = 0; i < ms.size(); ++i)
                if (ms[i].rol == "user") fuentes.push_back(ms[i].reloj + "\n" + ms[i].contexto + "\n" + ms[i].texto);
                else if (ms[i].rol == "tool") fuentes.push_back(ms[i].texto), hubo = hubo || i >= u;
            if (hubo) {
                const auto v = ng::piezas::cifras::sin_respaldo(dicho, fuentes);
                for (const auto& x : v) cifras_txt += (cifras_txt.empty() ? "" : "; ") + x;
                if (!cifras_txt.empty()) {
                    std::printf("[%s] paso %d · cifras sin respaldo: %s\n", pid.c_str(), paso, cifras_txt.c_str());
                    if (vivo) vivo = evento(c, "{\"e\":\"nota\",\"t\":" + jstr("Cifras de la respuesta que no salen de ninguna herramienta ni de tu mensaje: " + cifras_txt) + "}");
                }
            }
        }
        const std::string medida = O.reloj_respuesta && ok && !dicho.empty() ? medida_motor() : std::string();  // docs/93: antes de tomar m_datos
        const std::string constancia = O.veto && agente && ok ? constancia_veto(pid, paso) : std::string();  // docs/104 §8.7
        if (!dicho.empty()) {
            std::lock_guard<std::mutex> g(m_datos);
            if (Platica* P = buscar_platica(pid)) {
                Mensaje a;
                a.rol = "assistant", a.texto = dicho, a.fecha = fecha(), a.t = static_cast<long long>(std::time(nullptr)), a.motor = medida;  // tal cual (con la llamada): el motor reutiliza sus tokens
                a.veto = constancia;
                a.cifras = cifras_txt;  // docs/106 (A6)
                P->ms.push_back(a), P->actualizada = fecha(), guardar(*P);
            }
        }
        bytes_total += dicho.size();
        if (!llama || !vivo) break;
        // la herramienta: aprobación (si hace falta), ejecución y respuesta
        if (cortado) {  // docs/77: el monitor ya cortó y el modelo vuelve a llamar: el bucle acaba aquí
            vivo = evento(c, "{\"e\":\"nota\",\"t\":" + jstr("El monitor del agente detuvo las llamadas de este mensaje.") + "}");
            break;
        }
        std::string explica;
        bool pedir = necesita_permiso(L, explica);
        // docs/77 (con los interruptores apagados nada de esto cambia el camino de siempre):
        //  · una edición o escritura dentro de la carpeta de trabajo se prepara como transacción y la tarjeta enseña el cambio;
        //  · verificar no ejecuta nada y no pide permiso;
        //  · el monitor puede pedir aprobación (con sus motivos), negar la llamada o cortar el bucle.
        ng::piezas::trans::Propuesta prop;
        std::string directa;  // si no queda vacía, es la respuesta al modelo y no se ejecuta nada
        const int tr = preparar_transaccion(L, prop, explica, directa);
        if (tr == 1) pedir = true;
        else if (tr == 2) pedir = false, explica = "No se puede preparar el cambio";
        const bool es_verificar = O.monitor && L.nombre == "verificar";
        if (es_verificar) pedir = false, explica = "Comprobar una condición (sólo lee)";
        // docs/88: la subtarea no pide tarjeta (cada llamada suya pide la suya); profundidad 1 y como mucho MAX_SUBTAREAS
        const bool es_sub = O.subtareas && agente && L.nombre == "subtarea";
        if (es_sub && directa.empty()) {
            pedir = false;
            if (prof > 0) directa = "No se ejecutó: una subtarea no puede abrir otra. Haz el trabajo tú, aquí.";
            else if (n_subtareas >= MAX_SUBTAREAS) directa = "No se ejecutó: ya van " + std::to_string(MAX_SUBTAREAS) + " subtareas en este mensaje. Sigue tú con lo que tienes.";
            else if (recortar(L.arg("encargo")).empty()) directa = "No se ejecutó: falta «encargo» (qué hacer y qué devolver).";
        }
        // docs/79: escribir fuera de la carpeta de trabajo, sólo en lo declarado (lo impone Windows) y con deshacer
        std::shared_ptr<huella::Huella> hu;
        Guion guion;  // docs/80: ejecutar_script, con la huella de sus bytes en la tarjeta
        if (O.confinar && O.herramientas2 && L.nombre == "ejecutar_script" && directa.empty()) {
            guion = leer_guion(L.arg("ruta"));
            if (!guion.ok) directa = "No se ejecutó: " + guion.error, pedir = false;
            else {
                pedir = true;
                explica = "Ejecutar el guion " + L.arg("ruta") + " (" + std::to_string(guion.bytes.size()) + " bytes, SHA-256 " + guion.hex.substr(0, 16) + "…)" +
                          (L.arg("argumentos").empty() ? "" : " con: " + L.arg("argumentos")) + "\n" + cortar_utf8(guion.bytes, 1500);
            }
        }
        // docs/87: el cierre de la declaración. Lo que el texto de la orden usa fuera (rutas literales) o la red (cmdlets de red)
        // y el modelo no declaró, se añade a lo declarado ANTES de decidir: pasa por la misma tarjeta o concesión que si lo
        // hubiera declarado él, y la orden no falla dentro de la caja por un olvido (un turno del modelo menos).
        std::optional<efectos::Dictamen> dict_pre;
        if (O.libertad && O.efectos && L.nombre == "ejecutar_comando" && directa.empty()) {
            efectos::Dictamen d;
            if (dictamen_comando(L.arg("comando"), d)) {
                namespace ed = efectos::detalle;
                std::vector<std::string> li, ei;
                for (const auto& [acc, t] : d.literales) {
                    std::string r = recortar(t);
                    for (auto& ch : r) ch = ch == '/' ? '\\' : ch;
                    if (r.size() < 4 || !std::isalpha(static_cast<unsigned char>(r[0])) || r[1] != ':' || r[2] != '\\') continue;  // sólo absolutas con unidad
                    if (const size_t w = r.find_first_of("*?"); w != std::string::npos) {  // un comodín: el menor ideal que lo contiene
                        const size_t b = r.rfind('\\');                                    // es su carpeta madre, si sólo está en el
                        if (b == std::string::npos || w < b || b < 3) continue;            // último componente; si no, no se sabe
                        r = r.substr(0, b);
                    }
                    if (!unidad_espacio.empty() && std::tolower(static_cast<unsigned char>(r[0])) == std::tolower(static_cast<unsigned char>(unidad_espacio[0]))) continue;  // la letra de la caja
                    if (dentro_de(resolver(r), dir_espacio())) continue;
                    if (acc & (ed::A_E | ed::A_B)) ei.push_back(r);
                    if (acc & ed::A_L) li.push_back(r);
                }
                const capac::Cierre C = capac::cerrar(lineas_de(L.arg("lee")), lineas_de(L.arg("escribe")), es_verdad(L.arg("red")), li, ei, d.red_cierta);
                if (!C.vacio()) {
                    auto poner = [&](const std::string& k, const std::vector<std::string>& add) {
                        if (add.empty()) return;
                        std::string v;
                        for (const auto& a : add) v += (v.empty() ? "" : "\n") + a;
                        for (auto& [a, val] : L.args)
                            if (a == k) { val = recortar(val).empty() ? v : val + "\n" + v; return; }
                        L.args.emplace_back(k, v);
                    };
                    poner("lee", C.lee), poner("escribe", C.escribe);
                    if (C.red) {
                        bool hay = false;
                        for (auto& [a, val] : L.args)
                            if (a == "red") val = "true", hay = true;
                        if (!hay) L.args.emplace_back("red", "true");
                    }
                    std::string q;
                    for (const auto& a : C.lee) q += "\n  lee      " + a;
                    for (const auto& a : C.escribe) q += "\n  escribe  " + a;
                    if (C.red) q += "\n  red";
                    explica += "\nQuetzal lo añadió a lo declarado (lo usa el texto de la orden):" + q;
                }
                dict_pre = d;
            }
        }
        if (O.fuera && L.nombre == "ejecutar_comando" && !recortar(L.arg("escribe")).empty() && es_verdad(L.arg("en_fondo")) && directa.empty())
            directa = "No se ejecutó: lo que escribe fuera de la carpeta de trabajo no se puede dejar corriendo en segundo plano (la huella se cierra al acabar la orden).", pedir = false;
        bool hu_archivo = false;
#ifndef _WIN32
        // docs/117 §6.2: con «lee», por la misma pieza (mismas zonas)
        bool hu_escribe = !recortar(L.arg("escribe")).empty();
        if (O.fuera && L.nombre == "ejecutar_comando" && !recortar(L.arg("lee")).empty() && !hu_escribe && directa.empty() && confin_listo) {
            huella::Opciones ho;
            ho.activa = true, hu = std::make_shared<huella::Huella>();
            std::string err;
            std::error_code ec;
            const auto Z = huella::zonas_por_defecto(fs::absolute(dir_espacio(), ec).wstring(), fs::absolute(".", ec).wstring(), fs::absolute(O.datos, ec).wstring());
            if (!hu->preparar(ho, Z, {}, (fs::absolute(O.datos, ec) / L"deshacer_fuera").wstring(), err, lineas_de(L.arg("lee")))) directa = "No se ejecutó: " + err, pedir = false, hu.reset();
            else if (hu->lecturas.empty()) hu.reset();  // todo lo que pide leer ya se ve
            else pedir = true, explica += "\nPuede LEER fuera de la carpeta de trabajo, sólo:\n" + hu->resumen_lee() + "\n  El resto del equipo no lo ve.";
        }
#endif
        // docs/117 §6.2 (Linux) y docs/118 (Windows): escribir_archivo fuera de la carpeta de trabajo pasa por la huella, con o sin --fuera
        if (L.nombre == "escribir_archivo" && directa.empty() && !recortar(L.arg("ruta")).empty() && fuera_del_espacio(L.arg("ruta"))) {
            huella::Opciones ho;
            ho.activa = true, hu = std::make_shared<huella::Huella>();
            std::string err;
            std::error_code ec;
            const std::string r = ruta_u8(resolver(L.arg("ruta")));
            const auto Z = huella::zonas_por_defecto(fs::absolute(dir_espacio(), ec).wstring(), fs::absolute(".", ec).wstring(), fs::absolute(O.datos, ec).wstring());
            const auto K = huella::clasificar(Z, r);
            if (K.carpeta) err = "«" + r + "» es una carpeta.";
#ifdef _WIN32
            else if (K.zona == huella::Zona::usuario && huella::es_oculto(Z, K.final) && huella::corre_solo(K.final).empty()) err = "«" + r + "»: es algo oculto (configuración, claves, arranque de programas…).";
            else if (K.zona == huella::Zona::trabajo) err = "«" + r + "» no es una ruta válida (" + ng::piezas::trans::ruta_dentro(espacio_abs(), L.arg("ruta")).motivo + ").";
#endif
            if (!err.empty() || !hu->preparar(ho, Z, {r}, (fs::absolute(O.datos, ec) / L"deshacer_fuera").wstring(), err)) directa = "No se escribió: " + err, pedir = false, hu.reset();
            else {
                const auto& A = hu->archivos.front();
                const std::string pre = A.copia.empty() ? std::string() : leer_archivo(fs::path(A.copia));
                const auto D = ng::piezas::trans::diferenciar(pre, L.arg("contenido"));
                hu_archivo = true, pedir = true;
                explica = std::string(A.pre == "-" ? "CREAR " : "REEMPLAZAR ") + ruta_u8(fs::path(A.ruta)) + "  (FUERA de la carpeta de trabajo; se puede deshacer)\n" +
                          cortar_utf8(ng::piezas::trans::texto_diff(D, ruta_u8(fs::path(A.ruta).filename()), A.pre != "-", true), 6000);
            }
        }
        if (O.fuera && L.nombre == "ejecutar_comando" && !recortar(L.arg("escribe")).empty() && directa.empty()) {
            if (!O.confinar || !confin_listo) directa = "No se ejecutó: escribir fuera de la carpeta de trabajo exige que los comandos estén confinados (--confinar si).", pedir = false;
            else {
                std::vector<std::string> rutas;
                std::istringstream in(L.arg("escribe"));
                for (std::string l; std::getline(in, l);)
                    if (!recortar(l).empty()) rutas.push_back(recortar(l));
                huella::Opciones ho;
                ho.activa = true;
                hu = std::make_shared<huella::Huella>();
                std::string err;
                std::error_code ec;
                const auto Z = huella::zonas_por_defecto(fs::absolute(dir_espacio(), ec).wstring(), fs::absolute(".", ec).wstring(), fs::absolute(O.datos, ec).wstring());
#ifdef _WIN32
                if (!hu->preparar(ho, Z, rutas, (fs::absolute(O.datos, ec) / L"deshacer_fuera").wstring(), err)) directa = "No se ejecutó: " + err, pedir = false, hu.reset();
                else pedir = true, explica += "\nPuede escribir FUERA de la carpeta de trabajo, sólo en:\n" + hu->resumen();
#else
                if (!hu->preparar(ho, Z, rutas, (fs::absolute(O.datos, ec) / L"deshacer_fuera").wstring(), err, lineas_de(L.arg("lee")))) directa = "No se ejecutó: " + err, pedir = false, hu.reset();
                else pedir = true, explica += "\nPuede escribir FUERA de la carpeta de trabajo, sólo en:\n" + hu->resumen() +
                                              (hu->lecturas.empty() ? "" : "\nY puede LEER fuera, sin cambiarlo:\n" + hu->resumen_lee());
#endif
            }
        }
        // docs/129: lo que se ejecuta solo (perfil de PowerShell, órdenes de npm, VS Code…): se avisa al principio y se pide CADA vez
        const std::string solos = hu && directa.empty() ? hu->avisos_solos() : "";
        if (!solos.empty()) {
            const size_t k = std::min(explica.find('\n'), explica.size());
            explica.insert(k, "\nATENCIÓN: esto se ejecuta sin que tú abras el archivo. Revisa el cambio antes de aprobarlo:\n" + solos.substr(0, solos.size() - 1));
        }
        ng::monitor::Efecto mascara = efecto_de(L);
        if (O.efectos && L.nombre == "ejecutar_comando") {  // docs/76: se dice qué puede hacer; se pide aprobación igual
            efectos::Dictamen d;
            if (dict_pre ? (d = *dict_pre, true) : dictamen_comando(L.arg("comando"), d)) {  // docs/87: ya analizado arriba
                explica += "\nEfecto previsto: " + d.frase;
                for (size_t k = 0; k < d.motivos.size() && k < 3; ++k) explica += "\n· " + d.motivos[k];
                mascara = mascara_de(d.efecto);
            } else explica += "\nEfecto previsto: no se pudo analizar; trátalo como si pudiera hacer cualquier cosa.";
        }
#ifdef _WIN32
        if (hu) mascara |= ng::monitor::ef::ESCRIBE | ng::monitor::ef::FUERA;
#else
        if (hu) mascara |= (hu_escribe || hu_archivo ? ng::monitor::ef::ESCRIBE : ng::monitor::ef::LEE) | ng::monitor::ef::FUERA;
#endif
        if (O.libertad && L.nombre == "ejecutar_comando") {  // docs/86 H4: lo declarado cuenta aunque el análisis de efectos esté apagado
            if (es_verdad(L.arg("red"))) mascara |= ng::monitor::ef::RED;
            if (!recortar(L.arg("lee")).empty()) mascara |= ng::monitor::ef::LEE | ng::monitor::ef::FUERA;
        }
        // docs/83 (--libertad si): lo que Windows encierra y se puede deshacer corre sin tarjeta; lo que amplía la caja
        // (lee, escribe, red) la pide, y la red según lo que el modelo ya vio (capac::decidir). El monitor puede pedirla igual,
        // pero sólo por la procedencia de los argumentos (su política por efectos está apagada con --libertad, build 83).
        capac::Pedido cp;
        std::shared_ptr<lectura::Concesion> lc;
        std::vector<std::string> claves;
        bool ofrece_platica = false;
        uint64_t punto_n = 0;
        // docs/96: «conector.herramienta» (C1, C5, C4). No pasa por la caja de comandos ni por sus puntos: tiene la suya.
        const bool es_con = O.conectores && agente && L.nombre.find('.') != std::string::npos;
        std::vector<cx::Conector> con_listos;
        const cx::Conector* CC = nullptr;
        const cx::Herramienta* CH = nullptr;
        std::string con_raiz, con_siguiente;
        mac::Contexto con_x;
        if (es_con && directa.empty()) {
            pedir = false;
            con_listos = conectores_listos();
            const size_t pto = L.nombre.find('.');
            const std::string cn = L.nombre.substr(0, pto), hn = L.nombre.substr(pto + 1);
            for (const auto& C : con_listos)
                if (C.nombre == cn) CC = &C;
            // docs/104 §8: con el modelo real llegó completo="True" (como en Python) y se rechazó. Un booleano escrito de
            // otra forma inequívoca se normaliza; lo que ya era válido no cambia.
            if (CC)
                if (const cx::Herramienta* H0 = CC->buscar(hn))
                    for (auto& [k, v] : L.args)
                        for (const auto& p : H0->firma.params)
                            if (p.nombre == k && p.tipo == ng::piezas::llamadas::Tipo::booleano) {
                                std::string w = recortar(v);
                                for (auto& ch : w) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                                if (w == "true" || w == "si" || w == "s\xc3\xad" || w == "s\xc3\x8d" || w == "1" || w == "yes") v = "true";
                                else if (w == "false" || w == "no" || w == "0") v = "false";
                            }
            if (!CC) directa = "No se ejecutó: no hay un conector aprobado que se llame «" + cn + "». Hay: " + nombres_de(con_listos) + ".";
            else if (!(CH = CC->buscar(hn))) {
                std::string t;
                for (const auto& H : CC->herramientas) t += (t.empty() ? "" : ", ") + cx::firma_corta(H);
                directa = "No se ejecutó: el conector «" + cn + "» no tiene «" + hn + "». Tiene: " + t + ".";
            } else if (std::string e; !cx::validar_args(*CH, L.args, e))
                directa = "No se ejecutó: " + e + ". Se llama así: " + cx::firma_corta(*CH) + " (la herramienta conectores con «describir» da los detalles).";
            else {
                con_raiz = platica_raiz(pid);
                std::string est, e2;
                {
                    std::lock_guard<std::mutex> g(m_con);
                    est = con_estados[con_raiz][cn];
                }
                if (!cx::transitar(*CC, est, hn, con_siguiente, e2)) directa = "No se ejecutó: " + e2 + ".";
            }
            if (directa.empty()) {
                explica = "Conector " + CC->nombre + " (versión " + CC->version + "): " + CH->descripcion;
                const auto efs = cx::nombres_efecto(CH->efecto);
                explica += efs.empty() ? "\nEfectos: ninguno (en su caja no ve tus archivos ni tiene red)." : "\nEfectos declarados: " + unir(efs, ", ") + " (lo demás lo impide su caja).";
                if (CH->efecto & cx::RED) explica += "\nCon acceso a INTERNET" + (L.arg("dominio").empty() ? " (sólo " + unir(CC->dominios, ", ") + ")" : " (" + L.arg("dominio") + ")") + ".";
                if ((CH->efecto & ~static_cast<uint32_t>(cx::LEE)) != 0) {
                    con_x = contexto_conector(con_raiz, *CC, *CH, L, prof);
                    std::string hasta;
                    if (permiso_conector(con_x, hasta)) explica += "\n· Ya lo permitiste en esta plática (hasta las " + hasta + ").";
                    else pedir = true, ofrece_platica = true;
                }
                mascara = static_cast<ng::monitor::Efecto>(CH->efecto);  // los mismos bits que ng::monitor::ef
            }
            if (!directa.empty()) pedir = false;
        }
        // docs/104 §8 (--repeticiones si): un conector sin efectos corre en su caja sin nada de fuera (ni archivos ni red):
        // con los mismos argumentos da lo mismo. Repetirla no puede aportar nada; con el modelo real la repetía hasta el
        // límite de pasos sin contestar. Con efectos (red…) el resultado puede cambiar y no se toca.
        std::string clave_pura;
        bool repetida = false;
        if (O.repeticiones && es_con && CH && CH->efecto == 0 && directa.empty()) {
            auto as = L.args;
            std::sort(as.begin(), as.end());
            clave_pura = L.nombre;
            for (const auto& [k, v] : as) clave_pura += "\x1f" + k + "\x1e" + v;
            if (puras_hechas.count(clave_pura))
                directa = "Es la misma llamada que la anterior y daría lo mismo. Con lo que ya tienes, contesta al usuario.", pedir = false, repetida = true;
        }
        // docs/104 §8.16 «repetir = contestar»: la misma forma normal que una pura ya hecha o una rechazada en este mensaje.
        // No se ejecuta ni se vuelve a pedir; los textos son los que ya se usaban (aprobados), y el paso siguiente va con
        // sin_llamadas: el motor sólo deja contestar.
        if (O.veto && O.repetidas_contestar && directa.empty() && vetadas.count(ng::piezas::llamadas::forma_normal(L.nombre, L.args))) {
            const std::string fnr = ng::piezas::llamadas::forma_normal(L.nombre, L.args);
            const bool rech = rechazadas_fn.count(fnr) != 0;
            directa = rech ? "El usuario NO aprobó esta llamada; no se ejecutó." : "Es la misma llamada que la anterior y daría lo mismo. Con lo que ya tienes, contesta al usuario.";
            pedir = false, repetida = true, contestar_ya = true;
            if (rech && O.repetidas_otra) {  // docs/106 §11: la rechazada repetida veta su herramienta; el paso siguiente puede usar otra
                const std::string nom = fnr.substr(0, fnr.find('\n'));  // el nombre efectivo (la vía «conectores» ya va como c.h)
                nombres_vetados.insert(nom);
                directa = "El usuario NO aprobó esta llamada; no se ejecutó. En este mensaje ya no puedes usar «" + nom +
                          "»: usa otra herramienta (por ejemplo un conector) o contesta.";
                contestar_ya = false;
            }
        }
        if (O.libertad && directa.empty() && tr != 2 && !es_con) {
            std::error_code ec;
            const bool es_cmd = L.nombre == "ejecutar_comando";
            cp.herramienta = L.nombre;
            cp.ejecuta = es_cmd || guion.ok;
            if (es_cmd) {
                cp.escribe = lineas_de(L.arg("escribe"));
                cp.red = es_verdad(L.arg("red"));
                for (const auto& r : lineas_de(L.arg("lee")))
                    if (!dentro_de(resolver(r), dir_espacio())) cp.lee.push_back(r);  // lo de la carpeta de trabajo ya se lee
            }
            bool escribe_directo = false;  // docs/118: con huella (se deshace), pero la tarjeta no ofrece «en esta plática»
            if (L.nombre == "escribir_archivo" || L.nombre == "editar_archivo") {
                if (tr == 1 || (!hu_archivo && dentro_de(resolver(L.arg("ruta")), dir_espacio()))) cp.cambia_espacio = true;
                else cp.escribe = {ruta_u8(fs::absolute(resolver(L.arg("ruta")), ec))}, escribe_directo = true;  // la interfaz escribe
            }
            if (L.nombre == "leer_archivo" || L.nombre == "listar_carpeta" || L.nombre == "buscar_en_archivo") {
                std::string donde;
                if (const int nv = nivel_lectura(pid, L.arg("ruta"), donde); nv >= 0) cp.lectura_interfaz = nv;
            }
            if (!cp.lee.empty()) {
                if (es_verdad(L.arg("en_fondo"))) directa = "No se ejecutó: lo que se lee fuera con «lee» sólo se abre mientras dura una orden; no vale en segundo plano.";
                else {
                    lectura::Opciones lo;
                    lo.activa = true;
                    lc = std::make_shared<lectura::Concesion>();
                    std::string err;
                    const auto Z = huella::zonas_por_defecto(fs::absolute(dir_espacio(), ec).wstring(), fs::absolute(".", ec).wstring(), fs::absolute(O.datos, ec).wstring());
                    if (!lc->preparar(lo, Z, cp.lee, err)) directa = "No se ejecutó: " + err, lc.reset();
                }
            }
            bool punto_ok = true;
            std::string punto_err;
            if (directa.empty() && (cp.ejecuta || (cp.cambia_espacio && tr != 1))) {  // una transacción ya se deshace sola
                std::lock_guard<std::mutex> g(m_puntos);
                const std::string motivo = L.nombre + ": " + limpio_linea(L.nombre == "ejecutar_comando" ? L.arg("comando") : L.arg("ruta"), 160);
                punto_ok = puntos_listos && almacen.tomar(motivo, punto_n, punto_err, nullptr, true, true);
                if (!puntos_listos) punto_err = "el almacén de puntos no está disponible";
            }
            if (directa.empty()) {
                capac::Dictamen D;
                {
                    std::lock_guard<std::mutex> g(m_capac);
                    D = capac::decidir(cp, capac::efectiva(estados_capac[pid], carpeta_capac, cp), punto_ok);  // docs/86 H1
                }
                if (D.v == capac::V::negar) {
                    directa = "No se ejecutó:";
                    for (const auto& mt : D.motivos) directa += " " + mt;
                    pedir = false;
                } else if (D.v == capac::V::libre) pedir = false;
                else {
                    pedir = true, claves = D.claves, ofrece_platica = D.ofrecer_platica && !escribe_directo;
                    for (const auto& mt : D.motivos) explica += "\n· " + mt;
                    if (!punto_ok) explica += "\n· (" + punto_err + ")";
                }
                if (lc) explica += "\nPuede LEER fuera de la carpeta de trabajo:\n" + lc->resumen();
                if (cp.red && D.v != capac::V::negar) explica += "\nCon acceso a INTERNET (127.0.0.1 sigue cerrado).";
                if (punto_n) explica += "\nAntes se guardó el punto de restauración " + std::to_string(punto_n) + ": se puede volver a él.";
            }
            if (!directa.empty()) pedir = false;  // lo negado no llega a tarjeta (no se ejecutaría aunque se aprobara)
        }
        if (!solos.empty() && directa.empty()) pedir = true, ofrece_platica = false, claves.clear();  // docs/129: ni concedido antes ni «en esta plática»
        ng::monitor::Decision dec;
        if (mon_activo && tr != 2 && directa.empty()) {  // lo que ya se negó (huella prohibida…) no llega a tarjeta
            const bool corta = tr == 1 || es_verificar || L.nombre == "escribir_archivo";
            dec = mon.proponer(ng::monitor::Llamada{L.nombre, L.args}, mascara, 0.084 * (corta ? 300.0 : 2500.0));
            if (dec.v == ng::monitor::Veredicto::negar || dec.v == ng::monitor::Veredicto::cortar) {
                directa = dec.aviso.empty() ? std::string("El monitor no permite esta llamada.") : dec.aviso;
                pedir = false, cortado = dec.v == ng::monitor::Veredicto::cortar;
            } else if (dec.v == ng::monitor::Veredicto::aprobar) {
                pedir = true;
                for (const auto& mt : dec.motivos) explica += "\n· " + mt;
            }
        }
        {
            std::lock_guard<std::mutex> g(permiso.m);
            permiso.pid = pid, permiso.n = base_n + paso, permiso.decision = pedir ? -1 : 1;
            permiso.ofrece_platica = pedir && ofrece_platica, permiso.en_platica = false;
        }
        if (prof > 0) explica = "(dentro de la subtarea, en contexto aparte)\n" + explica;  // docs/88
        vivo = evento(c, "{\"e\":\"llamada\",\"n\":" + std::to_string(base_n + paso) + ",\"herramienta\":" + jstr(L.nombre) + ",\"args\":" + args_json(L.args) +
                             ",\"permiso\":" + (pedir ? "true" : "false") + (pedir && ofrece_platica ? ",\"platica\":true" : "") + (prof > 0 ? ",\"sub\":true" : "") +
                             ",\"explica\":" + jstr(explica) + "}");
        int decision = 1;
        if (pedir) {
            const auto t0 = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> g(permiso.m);
            while (vivo && permiso.decision < 0 && std::chrono::steady_clock::now() - t0 < std::chrono::minutes(15)) {
                permiso.cv.wait_for(g, std::chrono::seconds(10));
                if (permiso.decision < 0) {
                    g.unlock();
                    vivo = evento(c, "{\"e\":\"espera\"}");  // y así se sabe si la página sigue ahí
                    g.lock();
                }
            }
            decision = permiso.decision < 0 ? 0 : permiso.decision;
            permiso.n = -1;
            if (decision == 1 && permiso.en_platica && !claves.empty()) {  // docs/83: «sí, en esta plática» (30 min)
                std::lock_guard<std::mutex> g2(m_capac);
                capac::conceder(estados_capac[pid], claves);
            }
            if (decision == 1 && permiso.en_platica && es_con && CH) conceder_conector(con_x, prof);  // docs/96: el macarrón (C4)
        }
        if (O.libertad && pedir && decision == 1 && punto_n && directa.empty()) {  // la tarjeta pudo tardar: el punto, al día (si nada cambió, el mismo)
            std::lock_guard<std::mutex> g(m_puntos);
            std::string err;
            uint64_t n2 = 0;
            if (almacen.tomar("tras aprobar: " + L.nombre, n2, err, nullptr, true, true)) punto_n = n2;
        }
        Mensaje r;
        r.rol = "tool", r.herramienta = L.nombre, r.args = L.args, r.fecha = fecha(), r.t = static_cast<long long>(std::time(nullptr));
        std::vector<std::string> fuentes;
        if (!directa.empty()) {  // docs/77: no se ejecuta (la edición no se puede preparar, o el monitor la niega o corta)
            r.texto = directa, r.estado = repetida ? "repetida" : "error";
        } else if (decision == 1) {
            bool error_h = false;
            const auto t_ej = std::chrono::steady_clock::now();
            if (mon_activo && dec.v == ng::monitor::Veredicto::aprobar) mon.aprobada();
            // docs/83: la lectura declarada se abre justo antes y se cierra justo después; la red sólo para esta orden
            std::string err_lc;
            // docs/86 H2: lo que esta llamada puede dejar en la carpeta; las terminales con red autorizadas por debajo se
            // paran ANTES de que pueda llegar. Y la etiqueta del canal de esta orden, si lleva red.
            std::string nota_term;
            if (O.libertad) {
                int nv;
                {
                    std::lock_guard<std::mutex> g(m_capac);
                    nv = capac::vierte(cp, estados_capac[pid], carpeta_capac);
                }
                if (nv >= 0) nota_term = parar_terminales_con_red(nv);
                etiqueta_orden = std::max(nv, 0);
            }
            const bool lc_ok = !lc || lc->abrir(sid_agente, dir_concesiones(), err_lc);
            orden_con_red = O.libertad && cp.red;
            if (!lc_ok) r.texto = "No se ejecutó: " + err_lc, error_h = true;
            else if (tr == 1) {  // la transacción que se enseñó en la tarjeta, y sólo ésa
                std::string err;
                uint64_t num = 0;
                if (T_agente.aplicar(prop, prop.id, &err, &num))
                    r.texto = "Hecho (transacción " + std::to_string(num) + "): +" + std::to_string(prop.puestas) + " −" + std::to_string(prop.quitadas) + " líneas en " + prop.relativa + ". Se puede deshacer.";
                else r.texto = "No se aplicó: " + err, error_h = true;
            } else if (es_verificar) r.texto = verificar_condicion(L.arg("condicion"), hay_codigo, ultimo_codigo, ultima_salida);
            else if (hu && hu_archivo) {  // docs/117 §6.2 y docs/118: lo que se enseñó en la tarjeta, y sólo eso
                std::string err;
                if (!hu->escribir(L.arg("contenido"), err)) r.texto = "No se escribió: " + err, error_h = true;
                else r.texto = "Hecho.\n[Fuera de la carpeta de trabajo:\n" + hu->cambios() + (hu->cambio() ? "  se puede deshacer (huella " + hu->id + ")]" : std::string("]"));
                if (hu->cambio()) {
                    std::lock_guard<std::mutex> g(m_huellas);
                    huellas[hu->id] = hu;
                }
            }
            else if (hu) {  // docs/79: abrir la huella, la orden, cerrarla (las etiquetas vuelven aunque la orden falle)
                std::string err;
                if (!hu->abrir(err, sid_agente)) r.texto = "No se ejecutó: " + err, error_h = true;
                else {
#ifdef _WIN32
                    r.texto = ejecutar_herramienta(L, pid, fuentes, error_h);
                    std::string e2;
                    const bool cerrada = hu->cerrar(e2);
#else
                    huella_orden = hu.get(), orden_cortada = true;
                    r.texto = ejecutar_herramienta(L, pid, fuentes, error_h);
                    huella_orden = nullptr;
                    std::string e2;
                    const bool cerrada = hu->cerrar(e2, orden_cortada);
#endif
#ifdef _WIN32
                    r.texto += "\n[Fuera de la carpeta de trabajo:\n" + hu->cambios() + (cerrada ? std::string() : "  aviso: " + e2 + "\n") + "  se puede deshacer (huella " + hu->id + ")]";
#else
                    if (hu_escribe || !cerrada)  // si sólo podía leer, no hay nada que contar
                    r.texto += "\n[Fuera de la carpeta de trabajo:\n" + hu->cambios() + (cerrada ? std::string() : "  aviso: " + e2 + "\n") + (hu->cambio() ? "  se puede deshacer (huella " + hu->id + ")]" : std::string("]"));
#endif
                    // docs/82: cómo quedó lo declarado, para que el modelo no tenga que volver a leerlo (con --aislar, el comando no puede)
                    std::string diffs;
                    for (const auto& A : hu->archivos) {
                        if (!A.declarado || A.pre == A.post || diffs.size() > 1500) continue;
                        bool ok1 = true, ok2 = true;
                        const std::string pre = A.copia.empty() ? std::string() : leer_archivo(fs::path(A.copia), &ok1);
                        const std::string post = A.post == "-" ? std::string() : leer_archivo(fs::path(A.ruta), &ok2);
                        if (!ok1 || !ok2) continue;
                        const auto D = ng::piezas::trans::diferenciar(pre, post);
                        diffs += ng::piezas::trans::texto_diff(D, ruta_u8(fs::path(A.ruta).filename()), A.pre != "-", A.post != "-");
                    }
                    if (!diffs.empty()) r.texto += "\nCómo quedó (ya comprobado por la interfaz; no hace falta volver a leerlo):\n" + cortar_utf8(diffs, 1800);
                    std::lock_guard<std::mutex> g(m_huellas);
#ifndef _WIN32
                    if (hu->cambio())  // si no cambió nada, no hay nada que deshacer
#endif
                    huellas[hu->id] = hu;
                }
            } else if (guion.ok) {  // docs/80: los mismos bytes que se aprobaron, o nada
                const Guion ahora = leer_guion(L.arg("ruta"));
                if (!ahora.ok || ahora.hex != guion.hex) r.texto = "No se ejecutó: el guion cambió desde que se aprobó (" + (ahora.ok ? "SHA-256 " + ahora.hex.substr(0, 16) + "…" : ahora.error) + ").", error_h = true;
                else {
                    Llamada L2;
                    L2.nombre = "ejecutar_comando";
                    L2.args = {{"comando", "$g = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String(\x27" + a_base64(ahora.bytes) + "\x27)); & ([ScriptBlock]::Create($g)) " + L.arg("argumentos")}};
                    r.texto = ejecutar_herramienta(L2, pid, fuentes, error_h);
                }
            } else if (es_sub) r.texto = correr_subtarea(c, pid, L.arg("encargo"), ++n_subtareas, vivo, bytes_total, error_h);  // docs/88
            else if (es_con && CH) {  // docs/96: en su caja; el orden de pasos sólo avanza si salió bien (C5)
                r.texto = ejecutar_conector(*CC, *CH, L, error_h);
                if (!clave_pura.empty()) puras_hechas.insert(clave_pura);
                if (!error_h && !CC->transiciones.empty()) {
                    std::lock_guard<std::mutex> g(m_con);
                    con_estados[con_raiz][CC->nombre] = con_siguiente;
                }
            } else r.texto = ejecutar_herramienta(L, pid, fuentes, error_h);
            orden_con_red = false;
            if (lc && lc_ok)
                if (std::string e; !lc->cerrar(e)) r.texto += "\n[aviso: " + e + "]";
            if (O.libertad && lc_ok) {  // lo que el modelo acaba de ver sube la etiqueta de la plática (y la de la carpeta, docs/86)
                std::lock_guard<std::mutex> g(m_capac);
                capac::Estado& E = estados_capac[pid];
                if (L.nombre == "buscar_documentos") E.ver(capac::USUARIO, "los documentos");
                const int c0 = carpeta_capac.etiqueta;
                const size_t f0 = carpeta_capac.fuentes.size();
                capac::registrar(E, cp, L.nombre, &carpeta_capac);
                if (carpeta_capac.etiqueta > capac::PUBLICO && (cp.ejecuta || cp.cambia_espacio) && carpeta_vacia()) carpeta_capac.vaciar();
                if (carpeta_capac.etiqueta != c0 || carpeta_capac.fuentes.size() != f0) guardar_carpeta();
            }
            etiqueta_orden = 0;
            if (!nota_term.empty()) r.texto += "\n[" + nota_term + "]";
            r.estado = error_h ? "error" : "hecho";
            if (L.nombre == "ejecutar_comando") {
                static const std::string CS = "código de salida: ";
                const size_t k = r.texto.find(CS);
                hay_codigo = k != std::string::npos;
                if (hay_codigo) ultimo_codigo = std::atoll(r.texto.c_str() + k + CS.size()), ultima_salida = r.texto;
            }
            if (mon_activo) {
                mon.ejecutada(r.texto, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ej).count() + 0.084 * static_cast<double>(r.texto.size()));
                if (tr != 1 && !es_verificar) mon.no_confiable("la salida de " + L.nombre, r.texto);  // lo que no escribió el usuario
            }
        } else {
            if (mon_activo) mon.rechazada();
            r.texto = vivo ? "El usuario NO aprobó esta llamada; no se ejecutó." : "La página se cerró antes de aprobar la llamada; no se ejecutó.";
            r.estado = "rechazado";
            if (O.veto && vivo) {  // docs/104 §8.5 (3): lo rechazado no se vuelve a escribir; dos rechazos de una herramienta, la herramienta
                vetadas.insert(ng::piezas::llamadas::forma_normal(L.nombre, L.args));
                rechazadas_fn.insert(ng::piezas::llamadas::forma_normal(L.nombre, L.args));  // docs/104 §8.16
                if (++rechazos[L.nombre] >= 2) nombres_vetados.insert(L.nombre);
            }
        }
        if (O.veto && es_con && CH && CH->efecto == 0 && r.estado != "rechazado")  // docs/104 §8.5 (3): una pura ya hecha (o ya contestada) daría lo mismo
            vetadas.insert(ng::piezas::llamadas::forma_normal(L.nombre, L.args));
        r.fuentes = fuentes;
        std::printf("[%s] paso %d: %s → %s (%zu bytes)\n", pid.c_str(), paso, L.nombre.c_str(), r.estado.c_str(), r.texto.size());
        {
            std::lock_guard<std::mutex> g(m_datos);
            if (Platica* P = buscar_platica(pid)) P->ms.push_back(r), guardar(*P);
        }
        if (vivo) vivo = evento(c, "{\"e\":\"resultado\",\"n\":" + std::to_string(base_n + paso) + ",\"estado\":" + jstr(r.estado) + ",\"t\":" + jstr(r.texto) + "}");
        if (!vivo) break;
    }
}

// docs/88: una subtarea en contexto aparte. Es una plática hija (madre = pid_madre, no se lista) con el MISMO sistema que la
// madre, así el motor parte de la misma foto; no ve la plática madre, sólo el encargo. Lo que la madre recibe es su
// conclusión cortada a MAX_RESULTADO_SUB bytes: la madre crece |encargo| + MAX_RESULTADO_SUB como mucho, lea lo que lea la hija.
// Las etiquetas (docs/83, 86): la hija empieza con la de la madre (el encargo lo escribió un modelo que ha visto lo de la
// madre) y al acabar la madre ⊔= hija (lo que vuelve puede contener lo que la hija vio); las concesiones también vuelven.
static std::string correr_subtarea(SOCKET c, const std::string& pid_madre, const std::string& encargo, int k, bool& vivo, size_t& bytes_total, bool& error) {
    Mensaje mh;
    mh.rol = "user", mh.fecha = fecha(), mh.t = static_cast<long long>(std::time(nullptr));
    mh.texto = "[Subtarea de Quetzal, en un contexto aparte: no ves la plática de la que viene, sólo este encargo.]\n" + recortar(encargo) +
               "\n\nCuando termines, responde SÓLO con el resultado, en no más de 150 palabras.";
    std::string hid;
    {
        std::lock_guard<std::mutex> g(m_datos);
        const Platica* M = buscar_platica(pid_madre);
        if (!M) return error = true, "No se ejecutó: la plática ya no existe.";
        Platica h;
        h.id = id_nuevo(), h.creada = h.actualizada = fecha(), h.agente = true, h.madre = pid_madre, h.fantasma = M->fantasma;  // la de un fantasma no se guarda
        h.titulo = "Subtarea: " + primeros(recortar(encargo), 60);
        h.ms.push_back(mh);
        hid = h.id;
        guardar(platicas[hid] = std::move(h));
    }
    if (O.libertad) {
        std::lock_guard<std::mutex> g(m_capac);
        estados_capac[hid] = estados_capac[pid_madre];
    }
    if (vivo) vivo = evento(c, "{\"e\":\"nota\",\"t\":" + jstr("Subtarea " + std::to_string(k) + " en un contexto aparte: " + primeros(recortar(encargo), 160)) + "}");
    int paso_h = 0;
    std::string final;
    const auto t0 = std::chrono::steady_clock::now();
    aparcar_siguiente = O.aparcar;  // docs/89: la madre se guarda en el SSD y vuelve con sus bits
    bucle_agente(c, hid, true, mh, 1, 1000 * k, vivo, paso_h, bytes_total, &final);
    aparcar_siguiente = false;
    const double seg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (O.libertad) {  // madre ⊔= hija
        std::lock_guard<std::mutex> g(m_capac);
        const capac::Estado H = estados_capac[hid];
        capac::Estado& E = estados_capac[pid_madre];
        for (const auto& f : H.fuentes) E.ver(H.etiqueta, "la subtarea " + std::to_string(k) + " (" + f + ")");
        E.etiqueta = std::max(E.etiqueta, H.etiqueta);
        for (const auto& [clave, vence] : H.concedido) {
            auto [it, nueva] = E.concedido.emplace(clave, vence);
            if (!nueva && vence > it->second) it->second = vence;
        }
        estados_capac.erase(hid);
    }
    const int pasos = paso_h + (paso_h < MAX_PASOS ? 1 : 0);
    std::printf("[%s] subtarea %d (%s): %d paso(s) en %.1f s, %zu bytes de conclusión\n", pid_madre.c_str(), k, hid.c_str(), pasos, seg, final.size());
    if (recortar(final).empty()) return error = true, "La subtarea no llegó a una conclusión (" + std::to_string(pasos) + " pasos" + (vivo ? "" : "; la página se cerró") + ").";
    std::string r = recortar(final);
    if (r.size() > MAX_RESULTADO_SUB) r = cortar_utf8(r, MAX_RESULTADO_SUB) + " […]";
    return "Resultado de la subtarea (contexto aparte, " + std::to_string(pasos) + " pasos):\n" + r;
}

// resume una plática y la añade a la memoria; después prepara el sistema nuevo en el motor
static std::string recordar(const std::string& id, bool& agente) {
    std::vector<Mensaje> ms;
    {
        std::lock_guard<std::mutex> g(m_datos);
        if (!platicas.count(id)) return "";
        const Platica& P = platicas[id];
        agente = P.agente;
        bool hay_respuesta = false;
        for (size_t i = P.recordada_hasta; i < P.ms.size(); ++i) hay_respuesta = hay_respuesta || P.ms[i].rol == "assistant";
        if (!hay_respuesta) return "";
        ms = P.ms;
    }
    std::string texto, error;
    if (!completar(ms, PEDIR_RESUMEN, 160, agente, [](const std::string&) { return true; }, texto, error) || recortar(texto).empty()) {
        std::printf("[memoria] no se pudo resumir %s: %s\n", id.c_str(), error.c_str());
        return "";
    }
    std::string r = recortar(texto);
    for (auto& ch : r)
        if (ch == '\n' || ch == '\r') ch = ' ';
    const std::string linea = fecha("%Y-%m-%d") + " — " + r;
    {
        std::lock_guard<std::mutex> g(m_datos);
        memoria.push_back(linea);
        std::string todo = "# Memoria de Quetzal: una línea por plática recordada (se puede editar; las líneas con # no cuentan)\n";
        for (const auto& l : memoria) todo += l + "\n";
        escribir_dato(archivo_memoria(), todo);
        if (platicas.count(id)) platicas[id].recordada_hasta = ms.size(), guardar(platicas[id]);
    }
    std::printf("[memoria] %s\n", linea.c_str());
    return r;
}

#include "api_estandar.inc"
static void atender(SOCKET c) {
    ng::espera_socket(c, SO_RCVTIMEO, 30000), ng::espera_socket(c, SO_SNDTIMEO, 60000);  // docs/130: quien deja de leer no retiene a Quetzal
    BOOL nd = TRUE;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nd), sizeof nd);
    const Peticion pt = leer(c, 96u << 20);
    const std::string p = std::to_string(O.puerto);
    const std::string JSON = "application/json; charset=utf-8", TXT = "text/plain; charset=utf-8";
    if (pt.error) responder(c, pt.error, TXT, "petición mala\n");
    else if ((pt.host != "127.0.0.1:" + p && pt.host != "localhost:" + p) || (!pt.origen.empty() && pt.origen != "http://127.0.0.1:" + p && pt.origen != "http://localhost:" + p))
        responder(c, 403, TXT, "sólo desde este equipo\n");
    else if (job_agente && guardia::quien_llama(c, job_agente) != guardia::Quien::usuario)  // docs/83: ni los procesos del agente ni quien no se sabe
        responder(c, 403, TXT, "no desde los procesos del agente\n");
    else if (pt.metodo == "GET" && (pt.ruta == "/" || pt.ruta == "/index.html")) {
        bool ok;
#ifdef _WIN32
        const std::string h = leer_archivo(O.web, &ok);
#else
        std::string h = leer_archivo(O.web, &ok);  // docs/117: la página es la misma; aquí los comandos son de bash
        for (size_t k = 0; (k = h.find("PowerShell", k)) != std::string::npos; k += 4) h.replace(k, 10, "bash");
#endif
        if (ok) responder(c, 200, "text/html; charset=utf-8", h);
        else responder(c, 404, TXT, "no está " + O.web + "\n");
    } else if (pt.metodo == "GET" && pt.ruta == "/api/estado") {
        const bool ocupado = !m_motor.try_lock();
        if (!ocupado) m_motor.unlock();
        const std::string mot = ocupado ? "null" : estado_motor();
        const std::string ah = aviso_huella(mot);
        std::unique_lock<std::mutex> g(m_datos);  // docs/130: se suelta antes de enviar
        const std::string r = "{\"motor\":" + mot + ",\"aviso_motor\":" + jstr(leer_aviso()) + ",\"motor_caido\":" + (motor_caido ? "true" : "false") + ",\"aviso_huella\":" + jstr(ah) + ",\"ocupado\":" + (ocupado ? "true" : "false") + ",\"memoria\":" + std::to_string(memoria.size()) +
                                    ",\"platicas\":" + std::to_string(platicas.size()) + ",\"espacio\":" + jstr(ruta_u8(fs::absolute(dir_espacio()))) +
                                    ",\"biblioteca\":" + jstr(ruta_u8(fs::absolute(dir_biblioteca()))) + ",\"modelo\":" + jstr(nombre_activo()) +
                                    ",\"sello\":" + jstr(sello_estado) + ",\"aviso_sello\":" + jstr(sello_aviso) + ",\"sin_guardar\":" + (datos_sin_guardar ? "true" : "false") + ",\"respaldo\":" + (motor_respaldo ? "true" : "false") + "}";
        g.unlock();
        responder(c, 200, JSON, r);
    } else if (pt.metodo == "GET" && pt.ruta == "/api/motor/arranque") {  // docs/125: lo que dijo el motor al cargar (DIAGNOSTICO.cmd)
        responder(c, 200, TXT, leer_lineas());
    } else if (pt.metodo == "GET" && pt.ruta == "/api/platicas") {
        std::unique_lock<std::mutex> g(m_datos);
        std::vector<const Platica*> v;
        for (const auto& [k, P] : platicas)
            if (P.madre.empty()) v.push_back(&P);  // docs/88: las subtareas no se listan (se abren con /api/platica?id=)
        std::sort(v.begin(), v.end(), [](const Platica* a, const Platica* b) { return a->actualizada > b->actualizada || (a->actualizada == b->actualizada && a->id > b->id); });
        std::string r = "{\"fantasma\":" + (fantasma.ms.empty() ? std::string("null") : a_json(fantasma, false)) + ",\"platicas\":[";
        for (size_t i = 0; i < v.size(); ++i) r += (i ? "," : "") + a_json(*v[i], false);
        g.unlock();
        responder(c, 200, JSON, r + "]}");
    } else if (pt.metodo == "GET" && pt.ruta == "/api/platica") {
        const std::string id = parametro(pt.consulta, "id");
        std::unique_lock<std::mutex> g(m_datos);
        const Platica* P = buscar_platica(id);
        const std::string r = P ? a_json(*P, true) : "";
        g.unlock();
        if (P) responder(c, 200, JSON, r);
        else responder(c, 404, TXT, "no existe esa plática\n");
    } else if (pt.metodo == "GET" && pt.ruta == "/api/memoria") {
        std::unique_lock<std::mutex> g(m_datos);
        std::string r = "{\"archivo\":" + jstr(ruta_u8(fs::absolute(archivo_memoria()))) + ",\"cifrada\":" + (sello_activo ? "true" : "false") + ",\"entradas\":[";  // docs/114
        for (size_t i = 0; i < memoria.size(); ++i) r += (i ? "," : "") + jstr(memoria[i]);
        g.unlock();
        responder(c, 200, JSON, r + "]}");
    } else if (pt.metodo == "GET" && pt.ruta == "/api/exportar") {
        // docs/102: las pláticas (sin subtareas ni el chat que no se guarda) y la memoria, en un solo JSON que la página
        // descarga. Sin imágenes ni archivos adjuntos (sólo sus nombres) y sin aprobaciones de conectores ni ajustes.
        std::unique_lock<std::mutex> g(m_datos);
        std::string r = "{\"formato\":\"quetzal-exportado\",\"version\":1,\"fecha\":" + jstr(fecha("%Y-%m-%d %H:%M:%S")) + ",\"memoria\":[";
        for (size_t i = 0; i < memoria.size(); ++i) r += (i ? "," : "") + jstr(memoria[i]);
        r += "],\"platicas\":[";
        bool primero = true;
        for (const auto& [k, P] : platicas)
            if (P.madre.empty()) r += (primero ? "" : ",") + a_json(P, true), primero = false;
        g.unlock();
        responder(c, 200, JSON, r + "]}");
    } else if (pt.metodo == "POST" && pt.ruta == "/api/importar") {
        // docs/102: nunca reemplaza nada. Una plática con un id que ya existe: si es idéntica se salta; si no, entra con un id
        // nuevo. Entra sin imágenes ni adjuntos (no vienen en el archivo) y sin modo agente (una plática ajena no gana
        // herramientas por importarla). De la memoria sólo se añaden las líneas que no estaban.
        Valor v;
        if (!ng::json::leer(pt.cuerpo, v) || !v.es_objeto() || cad(v["formato"]) != "quetzal-exportado")
            responder(c, 200, JSON, "{\"ok\":false,\"error\":" + jstr("No es un archivo exportado de Quetzal.") + "}");
        else {
            size_t nuevas = 0, renombradas = 0, iguales = 0, malas = 0, lineas = 0, sin_adjuntos = 0;
            std::lock_guard<std::mutex> g(m_datos);
            if (const Valor* ps = v["platicas"]; ps && ps->es_lista())
                for (const Valor& x : ps->lista) {
                    Platica P;
                    if (!de_json(x, P) || !P.madre.empty()) { ++malas; continue; }
                    P.fantasma = false, P.agente = false;
                    for (Mensaje& m : P.ms) {
                        if (!m.imgs.empty() || !m.adj.empty()) ++sin_adjuntos;
                        m.imgs.clear(), m.adj.clear();
                        m.catalogo.clear(), m.guia.clear();  // docs/103: el modelo los lee como texto de la interfaz; de un archivo ajeno no
                    }
                    if (P.id == "fantasma") {  // ese id es el del chat que no se guarda
                        do P.id = id_nuevo();
                        while (platicas.count(P.id));
                        ++renombradas;
                    } else if (const auto it = platicas.find(P.id); it != platicas.end()) {
                        Platica Q = it->second;  // la de aquí, vista como llegaría en un archivo
                        Q.agente = false;
                        for (Mensaje& m : Q.ms) m.imgs.clear(), m.adj.clear(), m.catalogo.clear(), m.guia.clear();
                        if (a_json(Q, true) == a_json(P, true)) { ++iguales; continue; }
                        std::string id;
                        do id = id_nuevo();
                        while (platicas.count(id));
                        P.id = id, ++renombradas;
                    } else ++nuevas;
                    guardar(P);
                    platicas[P.id] = std::move(P);
                }
            if (const Valor* me = v["memoria"]; me && me->es_lista()) {
                bool cambio = false;
                for (const Valor& x : me->lista) {
                    std::string l = recortar(cad(&x));
                    for (auto& ch : l)
                        if (ch == '\n' || ch == '\r') ch = ' ';
                    if (l.size() > 4000) l.resize(4000);
                    if (l.empty() || l[0] == '#' || std::find(memoria.begin(), memoria.end(), l) != memoria.end()) continue;
                    memoria.push_back(l), ++lineas, cambio = true;
                }
                if (cambio) {
                    std::string todo = "# Memoria de Quetzal: una línea por plática recordada (se puede editar; las líneas con # no cuentan)\n";
                    for (const auto& l : memoria) todo += l + "\n";
                    escribir_dato(archivo_memoria(), todo);
                }
            }
            std::printf("[importar: %zu nuevas, %zu con id nuevo, %zu ya estaban, %zu malas, %zu líneas de memoria]\n", nuevas, renombradas, iguales, malas, lineas);
            responder(c, 200, JSON, "{\"ok\":true,\"nuevas\":" + std::to_string(nuevas) + ",\"renombradas\":" + std::to_string(renombradas) + ",\"iguales\":" + std::to_string(iguales) +
                                        ",\"malas\":" + std::to_string(malas) + ",\"memoria\":" + std::to_string(lineas) + ",\"sin_adjuntos\":" + std::to_string(sin_adjuntos) + "}");
        }
    } else if (pt.metodo == "GET" && pt.ruta == "/api/biblioteca") {
        std::string r = "{\"carpeta\":" + jstr(ruta_u8(fs::absolute(dir_biblioteca()))) + ",\"archivos\":[";
        std::error_code ec;
        size_t i = 0;
        for (const auto& [ruta, clave] : archivos_biblioteca())
            r += std::string(i++ ? "," : "") + "{\"nombre\":" + jstr(ruta_u8(fs::relative(ruta, dir_biblioteca(), ec))) + ",\"bytes\":" + std::to_string(fs::file_size(ruta, ec)) + "}";
        responder(c, 200, JSON, r + "]}");
    } else if (pt.metodo == "POST" && pt.ruta == "/api/biblioteca") {  // añade archivos de texto (nunca reemplaza: «_2», «_3»…)
        Valor v;
        const Valor* va = ng::json::leer(pt.cuerpo, v) ? v["archivos"] : nullptr;
        std::string r = "{\"guardados\":[", av;
        size_t g = 0;
        if (va && va->es_lista())
            for (const Valor& i : va->lista) {
                const std::string nombre = cad(i["nombre"]);
                std::string bytes, t, err;
                if (!base64(cad(i["datos"]), bytes) || bytes.size() > MAX_DOCUMENTO) { av += (av.empty() ? "" : "; ") + nombre + ": más de 30 MB"; continue; }
                if (!texto_de(bytes, nombre, t, err)) { av += (av.empty() ? "" : "; ") + nombre + ": " + err; continue; }
                // docs/69: los documentos se guardan tal cual (se convierten al consultarlos); el texto, ya en UTF-8
                if (documentos::es_documento(minusculas(ruta_u8(fs::path(ancho(nombre)).extension())))) t = std::move(bytes);
                const fs::path n(ancho(nombre));
                const std::string base = sanear(ruta_u8(n.stem()), "archivo"), ext = n.has_extension() ? "." + sanear(ruta_u8(n.extension()).substr(1), "txt") : ".txt";
                fs::path dest = dir_biblioteca() / (base + ext);
                std::error_code ec;
                for (int k = 2; fs::exists(dest, ec); ++k) dest = dir_biblioteca() / (base + "_" + std::to_string(k) + ext);
                if (escribir_archivo(dest, t)) r += std::string(g++ ? "," : "") + jstr(ruta_u8(dest.filename()));
            }
        responder(c, 200, JSON, r + "],\"avisos\":" + jstr(av) + "}");
    } else if (pt.metodo == "POST" && pt.ruta == "/api/permiso") {
        Valor v;
        const bool leido = ng::json::leer(pt.cuerpo, v) && v.es_objeto();
        const int n = leido && v["n"] ? static_cast<int>(v["n"]->entero(-2)) : -2;
        const bool si = leido && v["si"] && v["si"]->entero(0) != 0;
        const bool platica = leido && cad(v["alcance"]) == "platica";  // docs/83: «sí, en esta plática» (sólo si la tarjeta lo ofrecía)
        bool hecho = false;
        {
            std::lock_guard<std::mutex> g(permiso.m);
            if (n >= 0 && n == permiso.n && permiso.decision < 0 && (!platica || (si && permiso.ofrece_platica)))
                permiso.decision = si ? 1 : 0, permiso.en_platica = platica, hecho = true;
        }
        permiso.cv.notify_all();
        responder(c, hecho ? 200 : 409, JSON, std::string("{\"ok\":") + (hecho ? "true" : "false") + "}");
    } else if (pt.metodo == "GET" && pt.ruta == "/api/puntos") {  // docs/83: los puntos de restauración, del más nuevo al más viejo
        std::string r = std::string("{\"activa\":") + (puntos_listos ? "true" : "false") + ",\"puntos\":[";
        if (puntos_listos) {
            std::lock_guard<std::mutex> g(m_puntos);
            const auto v = almacen.lista();
            puntos::Punto sig;  // el siguiente (lo que cambió después de cada punto)
            bool hay_sig = false;
            for (size_t i = v.size(), k = 0; i-- > 0 && k < 60; ++k) {
                puntos::Punto P;
                std::string err;
                if (!almacen.leer(v[i], P, err)) continue;
                const std::string despues = hay_sig ? almacen.diferencias(P, sig, 6) : std::string();
                r += std::string(k ? "," : "") + "{\"n\":" + std::to_string(P.n) + ",\"fecha\":" + jstr(P.fecha) + ",\"motivo\":" + jstr(P.motivo) + ",\"archivos\":" +
                     std::to_string(P.archivos) + ",\"bytes\":" + std::to_string(P.bytes) + ",\"despues\":" + jstr(despues) + "}";
                sig = std::move(P), hay_sig = true;
            }
        }
        responder(c, 200, JSON, r + "]}");
    } else if (pt.metodo == "POST" && pt.ruta == "/api/volver") {  // docs/83: {"n": punto}; la carpeta de trabajo vuelve a como estaba
        Valor v;
        const bool leido = ng::json::leer(pt.cuerpo, v) && v.es_objeto();
        const long long n = leido && v["n"] ? static_cast<long long>(v["n"]->entero(-1)) : -1;
        int vivas = 0;
        {
            std::lock_guard<std::mutex> g(m_term);
            for (const auto& [i, T] : terminales) {
                std::lock_guard<std::mutex> g2(T->m);
                vivas += T->viva;
            }
        }
        std::unique_lock<std::timed_mutex> motor(m_motor, std::try_to_lock);
        if (!puntos_listos) responder(c, 409, JSON, "{\"ok\":false,\"error\":\"los puntos de restauración están apagados (--libertad si)\"}");
        else if (n <= 0) responder(c, 400, JSON, "{\"ok\":false,\"error\":\"falta el número del punto\"}");
        else if (!motor.owns_lock()) responder(c, 409, JSON, "{\"ok\":false,\"error\":\"Quetzal está trabajando; vuelve cuando termine\"}");
        else if (vivas) responder(c, 409, JSON, "{\"ok\":false,\"error\":\"hay terminales del agente en marcha; espera a que acaben o pídele que las detenga\"}");
        else {
            std::string informe, err;
            uint64_t antes = 0;
            bool ok;
            {
                std::lock_guard<std::mutex> g(m_puntos);
                ok = almacen.restaurar(static_cast<uint64_t>(n), informe, antes, err);
                if (!informe.empty()) nota_volver = informe;
            }
            std::printf("[puntos] %s\n", (ok ? informe : informe.empty() ? err : informe).c_str());
            {  // docs/86 H1: volver no baja la etiqueta de la carpeta (lo de después pudo quedar en .salidas/.tmp), salvo si queda vacía
                std::lock_guard<std::mutex> g(m_capac);
                if (carpeta_capac.etiqueta > capac::PUBLICO && carpeta_vacia()) carpeta_capac.vaciar(), guardar_carpeta();
            }
            responder(c, ok ? 200 : 409, JSON, std::string("{\"ok\":") + (ok ? "true" : "false") + ",\"informe\":" + jstr(informe) + ",\"antes\":" + std::to_string(antes) +
                                                   ",\"error\":" + jstr(err) + "}");
        }
    } else if (pt.metodo == "GET" && pt.ruta == "/api/carpeta") {  // docs/86 H1: la etiqueta de la carpeta de trabajo y de dónde viene
        std::lock_guard<std::mutex> g(m_capac);
        std::string f;
        for (size_t k = 0; k < carpeta_capac.fuentes.size(); ++k) f += (k ? "," : "") + jstr(carpeta_capac.fuentes[k]);
        responder(c, 200, JSON, "{\"etiqueta\":" + std::to_string(carpeta_capac.etiqueta) + ",\"nombre\":" + jstr(capac::nombre(carpeta_capac.etiqueta)) + ",\"fuentes\":[" + f + "]}");
    } else if (pt.metodo == "POST" && pt.ruta == "/api/carpeta/desclasificar") {  // docs/86 H1: sólo el usuario (la página) baja la etiqueta
        std::unique_lock<std::timed_mutex> motor(m_motor, std::try_to_lock);
        if (!O.libertad) responder(c, 409, JSON, "{\"ok\":false,\"error\":\"sólo con --libertad si\"}");
        else if (!motor.owns_lock()) responder(c, 409, JSON, "{\"ok\":false,\"error\":\"Quetzal está trabajando; desclasifica cuando termine\"}");
        else {
            std::lock_guard<std::mutex> g(m_capac);
            carpeta_capac.vaciar();
            guardar_carpeta();
            std::printf("[carpeta de trabajo: el usuario la desclasificó]\n");
            responder(c, 200, JSON, "{\"ok\":true}");
        }
    } else if (pt.metodo == "GET" && pt.ruta == "/api/conectores") {  // docs/96: lo que hay en <datos>/conectores (se vuelve a leer cada vez)
        responder(c, 200, JSON, O.conectores ? conectores_json() : std::string("{\"activo\":false}"));
    } else if (O.conectores && pt.metodo == "POST" && pt.ruta == "/api/conectores/actualizar") {
        // docs/102: aplicar una actualización pendiente (sólo la página: el usuario). Sus pruebas en su caja; si pasan, la de
        // ahora se aparta a versiones-anteriores/<nombre>_<fecha> y la nueva entra ya aprobada. Si algo falla, todo queda igual.
        Valor v;
        const std::string nombre = ng::json::leer(pt.cuerpo, v) && v.es_objeto() ? cad(v["nombre"]) : "";
        std::string informe;
        bool hecho = false;
        cx::Conector N;
        std::string error;
        const fs::path src = dir_con_pendientes() / fs::path(ancho(nombre));
        if (!nombre_seguro(nombre) || !cx::leer_manifiesto(src, N, error)) informe = "No hay una actualización válida que se llame «" + nombre + "». " + error + "\n";
        else if (cx::probar(N, informe)) {
            std::lock_guard<std::mutex> g(m_con);
            std::string h, e;
            std::error_code ec;
            const fs::path dst = dir_conectores() / fs::path(ancho(N.nombre));
            const fs::path vieja = dir_con_anteriores() / fs::path(ancho(N.nombre + "_" + fecha("%Y%m%d-%H%M%S")));
            if (!cx::huella_carpeta(src, h, e) || h != N.huella) informe += "  MAL   la carpeta de la actualización cambió mientras se probaba\n";
            else {
                const bool habia = fs::exists(dst, ec);
                if (habia) fs::create_directories(dir_con_anteriores(), ec), fs::rename(dst, vieja, ec);
                if (ec) informe += "  MAL   no se pudo apartar la versión en uso: " + ec.message() + "\n";
                else {
                    fs::rename(src, dst, ec);
                    if (ec) {
                        informe += "  MAL   no se pudo poner la nueva en su lugar: " + ec.message() + "\n";
                        std::error_code ec2;
                        if (habia) fs::rename(vieja, dst, ec2);  // la de antes vuelve a su sitio
                    } else if (cx::huella_carpeta(dst, h, e) && h == N.huella) {
                        con_aprobadas[N.nombre] = N.huella;
                        hecho = cx::guardar_aprobadas(dir_conectores() / "huellas.json", con_aprobadas);
                        for (auto& [k, ms] : con_permisos)  // los permisos dados a la versión anterior no pasan a la nueva
                            std::erase_if(ms, [&](const mac::Macarron& m) { return std::find(m.condiciones.begin(), m.condiciones.end(), "conector=" + N.nombre) != m.condiciones.end(); });
                        informe += habia ? "  bien  la versión anterior quedó en " + ruta_u8(fs::absolute(vieja)) + "\n" : "  bien  conector nuevo\n";
                    } else informe += "  MAL   la huella cambió al moverla; no se aprobó\n";
                }
            }
        }
        std::printf("[conectores: actualización de %s %s]\n%s", nombre.c_str(), hecho ? "aplicada" : "NO aplicada", informe.c_str());
        responder(c, 200, JSON, std::string("{\"ok\":") + (hecho ? "true" : "false") + ",\"informe\":" + jstr(informe) + "}");
    } else if (O.conectores && pt.metodo == "POST" && (pt.ruta == "/api/conectores/aprobar" || pt.ruta == "/api/conectores/retirar")) {
        // docs/96: sólo la página (el usuario). Aprobar = sus pruebas pasan en su caja → se guarda la huella de AHORA.
        Valor v;
        const std::string nombre = ng::json::leer(pt.cuerpo, v) && v.es_objeto() ? cad(v["nombre"]) : "";
        std::optional<cx::Conector> C;
        {
            std::lock_guard<std::mutex> g(m_con);
            escanear_conectores();
            for (const auto& x : con_leidos)
                if (x.nombre == nombre) C = x;
        }
        if (pt.ruta == "/api/conectores/retirar") {
            std::lock_guard<std::mutex> g(m_con);
            const bool habia = con_aprobadas.erase(nombre) > 0;
            const bool ok = !habia || cx::guardar_aprobadas(dir_conectores() / "huellas.json", con_aprobadas);
            for (auto& [k, ms] : con_permisos) std::erase_if(ms, [&](const mac::Macarron& m) { return std::find(m.condiciones.begin(), m.condiciones.end(), "conector=" + nombre) != m.condiciones.end(); });
            std::printf("[conectores: %s retirado]\n", nombre.c_str());
            responder(c, 200, JSON, std::string("{\"ok\":") + (ok ? "true" : "false") + "}");
        } else if (!C) responder(c, 200, JSON, "{\"ok\":false,\"informe\":" + jstr("No hay un conector válido que se llame «" + nombre + "».") + "}");
        else {
            std::string informe;
            const bool ok = cx::probar(*C, informe);
            bool guardado = false;
            if (ok) {
                std::lock_guard<std::mutex> g(m_con);
                std::string h, e;  // la carpeta no cambió mientras corrían las pruebas
                if (cx::huella_carpeta(C->carpeta, h, e) && h == C->huella) {
                    con_aprobadas[C->nombre] = C->huella;
                    guardado = cx::guardar_aprobadas(dir_conectores() / "huellas.json", con_aprobadas);
                } else informe += "  MAL   la carpeta cambió mientras se probaba\n";
            }
            std::printf("[conectores: %s %s]\n%s", C->nombre.c_str(), guardado ? "aprobado" : "NO aprobado", informe.c_str());
            responder(c, 200, JSON, std::string("{\"ok\":") + (guardado ? "true" : "false") + ",\"informe\":" + jstr(informe) + "}");
        }
    } else if (pt.metodo == "GET" && pt.ruta == "/api/huellas") {  // docs/79: lo que el agente escribió fuera de la carpeta de trabajo
        std::string r = "{\"huellas\":[";
        std::lock_guard<std::mutex> g(m_huellas);
        bool primero = true;
        for (const auto& [id, h] : huellas) r += std::string(primero ? "" : ",") + "{\"id\":" + jstr(id) + ",\"estado\":" + jstr(h->estado) + ",\"cambios\":" + jstr(h->cambios()) + "}", primero = false;
        responder(c, 200, JSON, r + "]}");
    } else if (pt.metodo == "POST" && pt.ruta == "/api/deshacer_huella") {  // docs/79: {"id": …}; sólo si todo sigue como lo dejó la orden
        Valor v;
        const std::string id = ng::json::leer(pt.cuerpo, v) && v.es_objeto() ? cad(v["id"]) : "";
        std::shared_ptr<huella::Huella> h;
        {
            std::lock_guard<std::mutex> g(m_huellas);
            if (auto it = huellas.find(id); it != huellas.end()) h = it->second;
        }
        std::string err;
        const bool ok = h && h->deshacer(err);
        responder(c, ok ? 200 : 409, JSON, std::string("{\"ok\":") + (ok ? "true" : "false") + ",\"error\":" + jstr(h ? err : "no existe esa huella") + "}");
    } else if (pt.metodo == "GET" && pt.ruta == "/api/transacciones") {  // docs/77: lo que el agente ha escrito y se puede deshacer
        std::string r = std::string("{\"activa\":") + (T_agente.activa ? "true" : "false") + ",\"cabeza\":" + jstr(T_agente.activa ? T_agente.cabeza() : std::string()) + ",\"hechos\":[";
        if (T_agente.activa) {
            bool primero = true;
            for (const auto& h : T_agente.historial()) {
                r += std::string(primero ? "" : ",") + "{\"n\":" + std::to_string(h.n) + ",\"clase\":" + std::to_string(h.clase) + ",\"estado\":" + std::to_string(h.estado) + ",\"deshecha\":" +
                     (h.deshecha ? "true" : "false") + ",\"objetivo\":" + std::to_string(h.objetivo) + ",\"ruta\":" + jstr(h.ruta) + "}";
                primero = false;
            }
        }
        responder(c, 200, JSON, r + "]}");
    } else if (pt.metodo == "POST" && pt.ruta == "/api/deshacer") {  // docs/77: {"n": número de transacción}; sólo si el archivo sigue como ella lo dejó
        Valor v;
        const bool leido = ng::json::leer(pt.cuerpo, v) && v.es_objeto();
        const long long n = leido && v["n"] ? static_cast<long long>(v["n"]->entero(-1)) : -1;
        if (!T_agente.activa) responder(c, 409, JSON, "{\"ok\":false,\"error\":\"las transacciones están apagadas\"}");
        else {
            std::string err;
            uint64_t num = 0;
            const bool ok = T_agente.deshacer(n, &err, &num);
            responder(c, ok ? 200 : 409, JSON, std::string("{\"ok\":") + (ok ? "true" : "false") + ",\"n\":" + std::to_string(num) + ",\"error\":" + jstr(err) + "}");
        }
    } else if (pt.metodo == "GET" && (pt.ruta == "/imagen" || pt.ruta == "/archivo")) {
        const std::string id = parametro(pt.consulta, "p"), a = parametro(pt.consulta, "a");
        if (!nombre_seguro(id) || !nombre_seguro(a)) { responder(c, 400, TXT, "nombre malo\n"); }
        else if (pt.ruta == "/archivo") {
            std::string t;
            if (texto_adjunto(id, a, t)) responder(c, 200, TXT, t);
            else responder(c, 404, TXT, "no está\n");
        } else {
            std::string tipo = a.size() > 4 && a.substr(a.size() - 4) == ".png" ? "image/png" : a.size() > 4 && a.substr(a.size() - 4) == ".gif" ? "image/gif"
                             : a.size() > 5 && a.substr(a.size() - 5) == ".webp" ? "image/webp" : "image/jpeg";
            std::string bytes;
            bool ok = false;
            if (id == "fantasma") {
                std::lock_guard<std::mutex> g(m_datos);
                for (const auto& m : fantasma.ms)
                    for (const auto& im : m.imgs)
                        if (im.archivo == a && im.bytes) bytes = *im.bytes, ok = true;
            } else bytes = leer_archivo(dir_imagenes(id) / a, &ok);
            if (ok) responder(c, 200, tipo, bytes);
            else responder(c, 404, TXT, "no está\n");
        }
    } else if (O.api && pt.metodo == "POST" && pt.ruta == "/v1/chat/completions") api_completar(c, pt);
    else if (O.api && pt.metodo == "GET" && pt.ruta == "/v1/models") api_modelos(c);
    else if (pt.metodo == "POST" && pt.ruta == "/api/chat") chat(c, pt);
    else if (pt.metodo == "POST" && pt.ruta == "/api/nueva") {
        Valor v;
        const std::string id = ng::json::leer(pt.cuerpo, v) ? cad(v["id"]) : "";
        std::unique_lock<std::timed_mutex> motor(m_motor, std::chrono::minutes(15));
        if (!motor.owns_lock()) responder(c, 409, TXT, "Quetzal lleva 15 minutos ocupado con otra respuesta\n");
        else {
            std::string r;
            if (id == "fantasma") {
                std::lock_guard<std::mutex> g(m_datos);
                fantasma.ms.clear();
            } else if (!id.empty()) {
                bool agente = false;
                r = recordar(id, agente);
                if (!r.empty()) preparar(agente);
            }
            responder(c, 200, JSON, "{\"recordado\":" + jstr(r) + "}");
        }
    } else if (pt.metodo == "GET" && pt.ruta == "/api/modelos") responder(c, 200, JSON, modelos_json());
    else if (pt.metodo == "POST" && pt.ruta == "/api/modelos/descargar") {  // docs/69
        Valor v;
        const std::string id = ng::json::leer(pt.cuerpo, v) ? cad(v["id"]) : "";
        std::lock_guard<std::mutex> g(m_modelos);
        const ModeloCat* M = buscar_modelo(id);
        if (!M) responder(c, 404, TXT, "no existe ese modelo\n");
        else if (M->liga.empty()) responder(c, 409, TXT, "este modelo todavía no tiene liga de descarga\n");
        else if (descarga.activa) responder(c, 409, TXT, "ya hay una descarga en marcha\n");
        else {
            descarga = {};
            descarga.id = id, descarga.activa = true, descarga.estado = "bajando";
            std::thread(descargar_modelo, id).detach();
            responder(c, 200, JSON, "{\"ok\":true}");
        }
    } else if (pt.metodo == "POST" && pt.ruta == "/api/modelos/cancelar") {
        std::lock_guard<std::mutex> g(m_modelos);
        if (descarga.activa) descarga.cancelar = true;
        responder(c, 200, JSON, "{\"ok\":true}");
    } else if (pt.metodo == "GET" && pt.ruta == "/api/gpu") {  // docs/97: lo que pidió la página y lo que dice el motor de su GPU
        const bool ocupado = !m_motor.try_lock();  // docs/128: respondiendo, el motor no atiende otra cosa: no se le espera
        if (!ocupado) m_motor.unlock();
        const std::string em = ocupado ? "null" : estado_motor();
        std::string g = "null";
        Valor ve;
        if (em != "null" && ng::json::leer(em, ve) && ve.es_objeto())
            if (const Valor* x = ve["gpu"]; x && x->es_objeto()) {
                const size_t a = em.find("\"gpu\":");
                if (a != std::string::npos) {  // el objeto tal cual (sin anidar objetos dentro)
                    const size_t f = em.find('}', a);
                    if (f != std::string::npos) g = em.substr(a + 6, f - a - 5);
                }
            }
        responder(c, 200, JSON, std::string("{\"gestiona\":") + (motor_exe.empty() ? "false" : "true") + ",\"pedida\":" + (gpu_pedida ? "true" : "false") + ",\"ocupado\":" + (ocupado ? "true" : "false") + ",\"motor\":" + g + "}");
    } else if (pt.metodo == "POST" && pt.ruta == "/api/gpu") {  // docs/97: {"activa": true|false} → se guarda y se reinicia el motor
        Valor v;
        const bool quiere = ng::json::leer(pt.cuerpo, v) && v.es_objeto() && v["activa"] && v["activa"]->entero(0) != 0;
        ModeloCat M;
        bool hay = false;
        {
            std::lock_guard<std::mutex> g(m_modelos);
            if (const ModeloCat* p = buscar_modelo(modelo_activo)) M = *p, hay = true;
        }
        if (motor_exe.empty() || !hay) responder(c, 409, TXT, "esta interfaz no gestiona el motor (falta --motor-exe)\n");
        else {
            std::unique_lock<std::timed_mutex> motor(m_motor, std::chrono::minutes(15));
            if (!motor.owns_lock()) responder(c, 409, TXT, "Quetzal está ocupado\n");
            else {
                std::lock_guard<std::mutex> arranque(m_arranque);
                gpu_pedida = quiere;
                motor_respaldo = false;  // docs/128
                escribir_archivo(fs::path(O.datos) / "gpu.txt", quiere ? "si" : "no");
                parar_motor();
                std::string err;
                std::printf("[GPU %s por la página: se reinicia el motor]\n", quiere ? "pedida" : "apagada");
                if (arrancar_motor(M, err)) responder(c, 200, JSON, "{\"ok\":true}");
                else responder(c, 500, TXT, err + "\n");
            }
        }
    } else if (pt.metodo == "POST" && pt.ruta == "/api/modelos/elegir") {  // {"id": …, "calidad": …}; sin calidad, la de antes
        Valor v;
        const std::string id = ng::json::leer(pt.cuerpo, v) ? cad(v["id"]) : "";
        std::string cal = v.es_objeto() ? cad(v["calidad"]) : "";
        ModeloCat M;
        bool hay = false;
        {
            std::lock_guard<std::mutex> g(m_modelos);
            if (const ModeloCat* p = buscar_modelo(id)) M = *p, hay = true;
        }
        const bool cal_ok = cal.empty() || cal == "auto" || cal == "normal" || std::any_of(M.calidades.begin(), M.calidades.end(), [&](const auto& q) { return q.nombre == cal; });
        if (!hay) responder(c, 404, TXT, "no existe ese modelo\n");
        else if (!cal_ok) responder(c, 400, TXT, "ese modelo no tiene esa calidad\n");
        else if (faltan(M) > 0) responder(c, 409, TXT, "faltan archivos de ese modelo: descárgalo primero\n");
        else if (motor_exe.empty()) responder(c, 409, TXT, "esta interfaz no gestiona el motor (falta --motor-exe)\n");
        else {
            std::unique_lock<std::timed_mutex> motor(m_motor, std::chrono::minutes(15));
            if (!motor.owns_lock()) responder(c, 409, TXT, "Quetzal está ocupado\n");
            else {
                std::lock_guard<std::mutex> arranque(m_arranque);  // docs/70: ni el reintento ni otro cambio a la vez
                parar_motor();
                {
                    std::lock_guard<std::mutex> g(m_modelos);
                    modelo_activo = id;
                    if (!cal.empty()) calidad_pedida = cal;
                }
                motor_respaldo = false;  // docs/128: configuración nueva, intento nuevo
                escribir_archivo(fs::path(O.datos) / "modelo.txt", id);
                if (!cal.empty()) escribir_archivo(fs::path(O.datos) / "calidad.txt", cal);
                {
                    std::lock_guard<std::mutex> g(m_datos);
                    if (!M.sistema.empty()) O.sistema = M.sistema;
                }
                std::string err;
                if (arrancar_motor(M, err)) responder(c, 200, JSON, "{\"ok\":true}");
                else responder(c, 500, TXT, err + "\n");
            }
        }
    } else if (pt.metodo == "POST" && pt.ruta == "/api/borrar") {  // docs/69: borrar una plática = moverla a la papelera (nada se pierde)
        Valor v;
        const std::string id = ng::json::leer(pt.cuerpo, v) ? cad(v["id"]) : "";
        std::unique_lock<std::timed_mutex> motor(m_motor, std::chrono::seconds(3));
        if (!motor.owns_lock()) responder(c, 409, TXT, "Quetzal está respondiendo; bórrala cuando termine\n");
        else if (id == "fantasma") {
            std::lock_guard<std::mutex> g(m_datos);
            fantasma.ms.clear();
            std::erase_if(platicas, [](const auto& kv) { return kv.second.madre == "fantasma"; });  // docs/88: sus subtareas (sólo en memoria)
            responder(c, 200, JSON, "{\"ok\":true}");
        } else if (!nombre_seguro(id)) responder(c, 400, TXT, "nombre malo\n");
        else {
            std::lock_guard<std::mutex> g(m_datos);
            if (!platicas.count(id)) responder(c, 404, TXT, "no existe esa plática\n");
            else {
                std::error_code ec;
                const fs::path pap = fs::path(O.datos) / "papelera" / (fecha("%Y%m%d-%H%M%S_") + id);
                fs::create_directories(pap, ec);
                bool ok = !ec;
                auto mover = [&](const fs::path& de, const fs::path& a) {
                    std::error_code e2;
                    if (!fs::exists(de, e2)) return;
                    fs::rename(de, a, e2);
                    if (e2) ok = false;
                };
                std::vector<std::string> hijas;  // docs/88: sus subtareas van con ella a la papelera
                for (const auto& [k, P] : platicas)
                    if (P.madre == id) hijas.push_back(k);
                if (ok) {
                    mover(dir_platicas() / (id + ".json"), pap / "platica.json");
                    mover(dir_imagenes(id), pap / "imagenes");
                    mover(dir_archivos(id), pap / "archivos");
                    if (!hijas.empty()) fs::create_directories(pap / "subtareas", ec);
                    for (const auto& h : hijas) mover(dir_platicas() / (h + ".json"), pap / "subtareas" / (h + ".json"));
                }
                if (ok)
                    for (const auto& h : hijas) platicas.erase(h);
                if (ok) platicas.erase(id), responder(c, 200, JSON, "{\"ok\":true,\"papelera\":" + jstr(ruta_u8(fs::absolute(pap))) + "}");
                else responder(c, 500, TXT, "no se pudo mover a la papelera\n");
            }
        }
    } else if (pt.metodo == "POST" && pt.ruta == "/api/preparar") {  // docs/68: al activar el modo agente, su sistema se pasa mientras se escribe
        Valor v;
        const bool agente = ng::json::leer(pt.cuerpo, v) && v["agente"] && v["agente"]->entero(0) != 0;
        std::unique_lock<std::timed_mutex> motor(m_motor, std::chrono::minutes(15));
        if (!motor.owns_lock()) responder(c, 409, TXT, "ocupado\n");
        else preparar(agente), responder(c, 200, JSON, "{\"ok\":true}");
    } else responder(c, 404, TXT, "no existe\n");
    shutdown(c, SD_BOTH);
    closesocket(c);
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    if (argc >= 3 && std::string(argv[1]) == "--crc") {  // docs/69: tamaño y CRC32C de archivos (para el catálogo)
        for (int i = 2; i < argc; ++i) {
            uint32_t crc = 0;
            std::error_code ec;
            const fs::path p(ancho(argv[i]));
            if (!crc_archivo(p, crc)) { std::printf("{\"nombre\":%s,\"error\":\"no se puede leer\"}\n", jstr(argv[i]).c_str()); continue; }
            std::printf("{\"nombre\":%s,\"bytes\":%llu,\"crc32c\":\"%08x\"}\n", jstr(ruta_u8(p.filename())).c_str(), static_cast<unsigned long long>(fs::file_size(p, ec)), crc);
            std::fflush(stdout);
        }
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--equipo") {  // docs/124: ¿puede este equipo? (antes de descargar los pesos). 0 sí, 1 no
        auto Pe = ng::perfil::leer(argc >= 3 ? argv[2] : ".");
        if (const char* s = std::getenv("NG_ENSAYO_RAM_MB")) Pe.ram_total = static_cast<uint64_t>(std::max(0.0, std::atof(s))) << 20;
        const auto L = ng::plan::planificar(Pe, {}, true);
        std::printf("%s, %s de RAM\n", Pe.cpu.c_str(), ng::perfil::gb(Pe.ram_total).c_str());
        for (const auto& m : L.motivos) std::printf("NO PUEDE: %s\n", m.c_str());
        for (const auto& a : L.avisos) std::printf("aviso: %s\n", a.c_str());
        return L.corre ? 0 : 1;
    }
    if (argc >= 3 && std::string(argv[1]) == "--desconfinar") {  // docs/76: quita la etiqueta de integridad baja de una carpeta de trabajo
        std::string err;
        size_t n = 0;
        const bool ok = confin::quitar_etiqueta(fs::absolute(fs::path(ancho(argv[2]))).wstring(), err, &n);
        std::printf("%s (%zu objetos)%s%s\n", ok ? "etiqueta quitada" : "no se pudo quitar la etiqueta", n, ok ? "" : ": ", err.c_str());
#ifdef _WIN32
        PSID s = nullptr;  // docs/80: y el permiso del contenedor, si lo había
        if (SUCCEEDED(DeriveAppContainerSidFromAppContainerName(L"NexGen.Quetzal", &s))) {
            std::string e2;
            std::printf("permiso del contenedor %s\n", confin::conceder_contenedor(fs::absolute(fs::path(ancho(argv[2]))).wstring(), s, false, e2) ? "retirado" : ("sin retirar: " + e2).c_str());
            FreeSid(s);
        }
#endif
        return ok ? 0 : 1;
    }
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--puerto") O.puerto = std::atoi(argv[i + 1]);
        else if (a == "--motor") O.motor = std::atoi(argv[i + 1]);
        else if (a == "--datos") O.datos = argv[i + 1];
        else if (a == "--web") O.web = argv[i + 1];
        else if (a == "--sistema") O.sistema = argv[i + 1];
        else if (a == "--max-respuesta") O.max_respuesta = std::max(1, std::atoi(argv[i + 1]));
        else if (a == "--catalogo") O.catalogo = argv[i + 1];
        else if (a == "--motor-exe") motor_exe = argv[i + 1];
        else if (a == "--rag") O.rag_lineas = std::string(argv[i + 1]) == "lineas";
        else if (a == "--rag-bytes") O.rag_bytes = static_cast<size_t>(std::max(300, std::atoi(argv[i + 1])));
        else if (a == "--salida") O.salida_resumida = std::string(argv[i + 1]) == "resumida";
        else if (a == "--transacciones") O.transacciones = std::string(argv[i + 1]) == "si";
        else if (a == "--monitor") O.monitor = std::string(argv[i + 1]) == "si";
        else if (a == "--efectos") O.efectos = std::string(argv[i + 1]) == "si";
        else if (a == "--confinar") O.confinar = std::string(argv[i + 1]) == "si";
        else if (a == "--fuera") O.fuera = std::string(argv[i + 1]) == "si";
        else if (a == "--aislar") O.aislar = std::string(argv[i + 1]) == "si";
        else if (a == "--herramientas") O.herramientas2 = std::string(argv[i + 1]) == "2";
        else if (a == "--reloj") O.reloj = std::string(argv[i + 1]) == "si";
        else if (a == "--libertad") O.libertad = std::string(argv[i + 1]) == "si";
        else if (a == "--subtareas") O.subtareas = std::string(argv[i + 1]) == "si";  // docs/88
        else if (a == "--aparcar") O.aparcar = std::string(argv[i + 1]) == "si";      // docs/89
        else if (a == "--reloj-respuesta") O.reloj_respuesta = std::string(argv[i + 1]) == "si";  // docs/92
        else if (a == "--dudas") O.dudas = std::string(argv[i + 1]) == "si";  // docs/108 §5
        else if (a == "--parches") O.sin_parches = std::string(argv[i + 1]) == "no";  // docs/89 §6
        else if (a == "--conectores") O.conectores = std::string(argv[i + 1]) == "si";  // docs/96
        else if (a == "--guia") O.guia = argv[i + 1];  // docs/103
        else if (a == "--repeticiones") O.repeticiones = std::string(argv[i + 1]) == "si";  // docs/104 §8
        else if (a == "--preferir-conectores") O.preferir_conectores = std::string(argv[i + 1]) == "si";  // docs/104 §8
        else if (a == "--veto") O.veto = std::string(argv[i + 1]) == "si";  // docs/104 §8.5 (3)
        else if (a == "--repetidas")  // docs/104 §8.16; «otra»: docs/106 §11
            O.repetidas_otra = std::string(argv[i + 1]) == "otra", O.repetidas_contestar = O.repetidas_otra || std::string(argv[i + 1]) == "contestar";
        else if (a == "--continuar") O.continuar = std::clamp(std::atoi(argv[i + 1]), 0, 8);  // docs/106 (A5)
        else if (a == "--cifras") O.cifras = std::string(argv[i + 1]) == "si";               // docs/106 (A6)
        else if (a == "--creativa") O.creativa = std::clamp(std::atof(argv[i + 1]), 0.0, 1.5);  // docs/106 §16
        else if (a == "--api") O.api = std::string(argv[i + 1]) == "si";  // docs/128
        else if (a == "--sello") O.sello = std::string(argv[i + 1]) == "si";                    // docs/114
        else if (a == "--video") O.video = std::string(argv[i + 1]) == "si";                    // docs/120
        else if (a == "--calidad") O.calidad = std::string(argv[i + 1]) == "auto";              // docs/123
        else if (a == "--ram-elastica") O.elastica = std::string(argv[i + 1]) == "si";          // docs/123
        else { std::printf("opción desconocida: %s\n", a.c_str()); return 2; }
    }
    if (O.libertad) {  // docs/83: sin la caja (contenedor) no hay libertad: falla cerrado al arrancar
        if (!O.confinar || !O.aislar) { std::printf("--libertad si exige --confinar si --aislar si\n"); return 2; }
        O.fuera = true;  // «escribe» forma parte de las capacidades
    }
#ifndef _WIN32
    if (O.confinar || O.aislar) O.confinar = O.aislar = true;  // docs/117: aquí la caja siempre aísla (ni lee lo del usuario ni tiene red)
    {  // docs/116–117: lo que todavía no existe en Linux se dice al arrancar en vez de fallar a medias después
        std::string no;
        for (const auto& [puesta, nombre] : std::initializer_list<std::pair<bool, const char*>>{
                 {O.libertad, "--libertad"}, {O.herramientas2, "--herramientas 2"},
                 {O.efectos, "--efectos"}, {O.conectores, "--conectores"}, {O.subtareas, "--subtareas"}})
            if (puesta) no += std::string(no.empty() ? "" : ", ") + nombre;
        if (!no.empty()) {
            std::printf("en Linux no están disponibles todavía (docs/117): %s\n", no.c_str());
            return 2;
        }
        // las rutas por defecto (y las de un .ps1 de Windows) usan «\»
        for (std::string* r : {&O.datos, &O.web, &O.sistema, &O.catalogo, &O.guia}) std::replace(r->begin(), r->end(), '\\', '/');
        std::error_code e0;  // docs/117: la carpeta de datos, por su ruta de verdad (la caja no admite enlaces ni «..» en la de trabajo)
        if (const fs::path q = fs::weakly_canonical(fs::absolute(O.datos, e0), e0); !e0) O.datos = q.string();
    }
#endif
    WSADATA w;
    if (WSAStartup(MAKEWORD(2, 2), &w)) return 1;
    // docs/130: el puerto se toma ANTES de tocar nada: abrir Quetzal dos veces quitaba la letra W: y cerraba las concesiones de
    // la copia que ya estaba en marcha. Se empieza a escuchar al final, con todo listo.
    SOCKET L = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
#ifdef _WIN32
    SetHandleInformation(reinterpret_cast<HANDLE>(L), HANDLE_FLAG_INHERIT, 0);  // los comandos del agente no heredan el puerto
#else
    if (L != INVALID_SOCKET) fcntl(L, F_SETFD, FD_CLOEXEC);  // docs/116: ni el motor ni otro hijo heredan el puerto
#endif
    BOOL excl = TRUE;
    setsockopt(L, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&excl), sizeof excl);
    sockaddr_in d{};
    d.sin_family = AF_INET, d.sin_port = htons(static_cast<u_short>(O.puerto)), d.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (L == INVALID_SOCKET || bind(L, reinterpret_cast<sockaddr*>(&d), sizeof d)) {
        std::printf("no se pudo abrir 127.0.0.1:%d (¿ya está en marcha?)\n", O.puerto);
        return 1;
    }
    std::error_code ec;
#ifdef _WIN32
    job_agente = guardia::crear_job_agente();  // docs/83
    std::printf("[guardia: %s]\n", job_agente ? "lo que lanza el agente no puede llamar a la interfaz" : "NO disponible (no se pudo crear el Job del agente)");
#endif
    fs::create_directories(dir_platicas(), ec);
    fs::create_directories(dir_biblioteca(), ec);
    fs::create_directories(dir_espacio(), ec);
    if (O.sello) {  // docs/114: antes de leer pláticas, memoria y aprobaciones
        const std::string dat = ruta_u8(fs::absolute(O.datos, ec));
        const auto Pe = ng::perfil::leer(dat);
#ifdef _WIN32
        const auto eq = sl::huella_equipo(Pe.cpu_firma, Pe.id_placa, Pe.id_sistema);
        sl::Estado e = sello_inst.abrir(dat, eq);
#else  // docs/128: el identificador de la placa sólo lo lee root: con él, abrir una vez con sudo hacía «otro equipo». Se admite la clave de antes
        const auto eq = sl::huella_equipo(Pe.cpu_firma, Pe.id_sistema.empty() ? Pe.id_placa : std::string(), Pe.id_sistema);
        sl::Estado e = sello_inst.abrir(dat, eq);
        if (e == sl::Estado::otro_equipo) e = sello_inst.abrir(dat, sl::huella_equipo(Pe.cpu_firma, Pe.id_placa, Pe.id_sistema));
#endif
        if (e == sl::Estado::otro_equipo) {  // copiada de otro equipo: lo de allá se aparta (cifrado, sin borrar) y se empieza de nuevo
            const fs::path ap = fs::path(O.datos) / ("de_otro_equipo_" + fecha("%Y%m%d-%H%M%S"));
            fs::create_directories(ap / "conectores", ec);
            bool bien = !ec;
            auto apartar = [&](const fs::path& de, const fs::path& a) {
                std::error_code e2;
                if (fs::exists(de, e2)) fs::rename(de, a, e2);
                if (e2) bien = false;
            };
            apartar(dir_platicas(), ap / "platicas");
            apartar(archivo_memoria(), ap / "memoria.txt");
            apartar(fs::path(O.datos) / "conectores" / "huellas.json", ap / "conectores" / "huellas.json");
            apartar(fs::path(O.datos) / "imagenes", ap / "imagenes");
            apartar(fs::path(O.datos) / "archivos", ap / "archivos");
            if (bien) apartar(fs::path(O.datos) / "sello.bin", ap / "sello.bin");  // docs/128: el último; si algo falla, al abrir otra vez se vuelve a intentar
            fs::create_directories(dir_platicas(), ec);
            if (bien) {
                e = sello_inst.abrir(dat, eq);
                sello_aviso = "Esta instalación se copió de otro equipo. Lo de allá (pláticas, memoria, aprobaciones, imágenes y archivos) quedó, cifrado, en " +
                              ruta_u8(fs::absolute(ap, ec)) + "; aquí empieza como nueva y los conectores se aprueban otra vez.";
            } else
                sello_aviso = "Esta instalación se copió de otro equipo y no se pudo apartar lo de allá: no se guarda nada cifrado hasta resolverlo.";
            std::printf("[sello: %s]\n", sello_aviso.c_str());
        }
        sello_activo = sello_inst.abierta();
        sello_estado = sello_activo ? sl::nombre(e) : "no disponible";
        if (!sello_activo && sello_aviso.empty()) sello_aviso = "No se pudo abrir la clave de esta instalación: lo del usuario se guarda SIN cifrar.";
        if (sello_activo) {
            cx::leer_aprobadas_con = [](const fs::path& r) { return leer_dato(r); };
            cx::guardar_aprobadas_con = [](const fs::path& r, const std::string& s) { return escribir_dato(r, s); };
        }
        std::printf("[sello: %s%s]\n", sello_estado.c_str(), sello_activo ? "; pláticas, memoria y aprobaciones de conectores se guardan cifradas" : "");
    }
    if (O.transacciones) {  // docs/77: el almacén de preimágenes y el registro van junto a la carpeta de trabajo, no dentro
        std::string err;
        T_agente.activa = true;
        if (!T_agente.abrir(espacio_abs(), ruta_u8(fs::absolute(fs::path(O.datos) / "deshacer", ec)), &err)) {
            std::printf("[transacciones apagadas: %s]\n", err.c_str());
            T_agente.activa = false, O.transacciones = false;
        }
    }
    if (O.confinar) {  // docs/76: la carpeta de trabajo (y sus temporales) con etiqueta de integridad baja; si no se puede, no se ejecuta nada
        const std::wstring esp = fs::absolute(dir_espacio(), ec).wstring();
        fs::create_directories(fs::path(esp) / L".tmp", ec);
        confin_listo = confin::nivel_de(esp) == confin::Nivel::bajo || confin::etiquetar_baja(esp, confin_error);
        std::printf("[confinamiento: %s]\n", confin_listo ? NG_CAJA_LISTA : ("NO disponible: " + confin_error).c_str());
    }
#ifndef _WIN32
    if (O.confinar && confin_listo && ::geteuid() == 0) std::printf("[aviso: la interfaz corre como root; la caja funciona, pero es mejor un usuario corriente (docs/117)]\n");
#else
    if (O.confinar && confin_listo && O.aislar) {  // docs/80: el AppContainer de los comandos, con permiso sobre la carpeta de trabajo
        std::string err;
        sid_agente = confin::perfil_contenedor(L"NexGen.Quetzal", err);
        if (sid_agente && !confin::conceder_contenedor(fs::absolute(dir_espacio(), ec).wstring(), sid_agente, true, err)) FreeSid(sid_agente), sid_agente = nullptr;
        if (!sid_agente) confin_listo = false, confin_error = "no se pudo preparar el contenedor: " + err;  // falla cerrado
        std::printf("[contenedor: %s]\n", sid_agente ? "los comandos no leen lo del usuario ni tienen red" : ("NO disponible: " + err).c_str());
        if (sid_agente) {  // docs/83: los comandos arrancan en la raíz de una letra que apunta a la carpeta de trabajo
            if (poner_unidad()) {
                std::atexit(quitar_unidad);
                SetConsoleCtrlHandler([](DWORD) -> BOOL { quitar_unidad(); return FALSE; }, TRUE);
            }
            std::printf("[unidad: %s]\n", unidad_espacio.empty() ? "no hay letra libre; los comandos arrancan en la ruta completa (Remove-Item y del pueden fallar)"
                                                                  : (ruta_u8(fs::path(unidad_espacio)) + " es la carpeta de trabajo para los comandos").c_str());
        }
    }
#endif
    if (O.libertad) {  // docs/83: concesiones de lectura que quedaron abiertas (la interfaz murió) y el almacén de puntos
        std::string av;
        const size_t n = lectura::Concesion::recuperar(dir_concesiones(), av);
        if (n || !av.empty()) std::printf("[lectura: %zu concesiones habían quedado abiertas y se cerraron%s%s]\n", n, av.empty() ? "" : "; ", av.c_str());
        puntos::Opciones po;
        po.activa = true, po.excluir = {L".tmp", L".salidas"};
        std::string err;
        puntos_listos = almacen.abrir(po, fs::absolute(dir_espacio(), ec).wstring(), fs::absolute(fs::path(O.datos) / "puntos", ec).wstring(), err);
        std::printf("[libertad: %s]\n", !confin_listo || !sid_agente ? "SIN caja: los comandos no se ejecutarán"
                                         : puntos_listos ? "lo de dentro de la carpeta de trabajo corre sin tarjeta, con punto de restauración; lee/escribe/red con tarjeta"
                                                         : ("sin puntos de restauración (" + err + "): cada comando pedirá tarjeta").c_str());
        cargar_carpeta();  // docs/86 H1
        if (carpeta_capac.etiqueta > capac::PUBLICO && carpeta_vacia()) carpeta_capac.vaciar(), guardar_carpeta();
        std::printf("[carpeta de trabajo: etiqueta «%s»]\n", carpeta_capac.etiqueta <= capac::PUBLICO ? "vacía" : capac::nombre(carpeta_capac.etiqueta));
    }
    {  // docs/80: las huellas de antes (para deshacerlas) y las que quedaron abiertas si la interfaz murió (se cierran)
        const fs::path dh = fs::path(O.datos) / "deshacer_fuera";
        size_t n = 0, cerradas = 0;
        for (auto it = fs::directory_iterator(dh, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
            auto h = std::make_shared<huella::Huella>();
            std::string err;
            if (!it->is_directory() || !h->cargar(fs::absolute(it->path()).wstring(), err)) continue;
            const bool abierta = h->estado == "abierta";
            if (!h->recuperar(err)) std::printf("[huella %s: no se pudo cerrar: %s]\n", h->id.c_str(), err.c_str());
            cerradas += abierta;
            if (h->estado == "aplicada") huellas[h->id] = h, ++n;
        }
        if (n || cerradas) std::printf("[huellas: %zu se pueden deshacer; %zu habían quedado abiertas y se cerraron]\n", n, cerradas);
    }
    if (O.efectos) {  // docs/76: el ayudante que analiza los comandos (sin él, el efecto de todo comando es «no se sabe»)
        const fs::path ps1 = fs::absolute("herramientas/efectos/analizar_ast.ps1", ec);
#ifdef _WIN32
        ast_ps1 = ps1.wstring();
        ast_listo = fs::exists(ps1, ec) && g_ast.abrir(ast_ps1, true);
#endif
        std::printf("[efectos: ayudante de análisis %s]\n", ast_listo ? "abierto" : "no disponible");
    }
    {  // docs/97: lo último que eligió la página para la GPU
        bool ok = false;
        const std::string g = leer_archivo(fs::path(O.datos) / "gpu.txt", &ok);
        gpu_pedida = ok && g.rfind("si", 0) == 0;
        if (gpu_pedida) std::printf("[GPU: pedida desde la página (el motor arranca con --gpu si)]\n");
    }
    if (O.conectores) {  // docs/96: la clave raíz de los permisos de esta sesión (rand_s por debajo) y lo que hay en la carpeta
        std::random_device rd;
        for (size_t k = 0; k < con_clave.size(); k += 4) {
            const uint32_t x = rd();
            for (size_t j = 0; j < 4; ++j) con_clave[k + j] = static_cast<uint8_t>(x >> (8 * j));
        }
        std::lock_guard<std::mutex> g(m_con);
        escanear_conectores();
        size_t listos = 0;
        for (const auto& C : con_leidos)
            if (const auto it = con_aprobadas.find(C.nombre); it != con_aprobadas.end() && it->second == C.huella) ++listos;
        std::printf("[conectores: %zu en %s, %zu aprobados%s]\n", con_leidos.size(), ruta_u8(fs::absolute(dir_conectores(), ec)).c_str(), listos,
                    con_malos.empty() ? "" : (", " + std::to_string(con_malos.size()) + " no válidos").c_str());
    }
    cargar();
    if (sello_activo) {  // docs/114: lo que estaba sin cifrar (de antes del sello) se cifra ya, con sus mismos bytes
        size_t n = 0;
        auto cifrar_si_claro = [&](const fs::path& r) {
            bool ok = false;
            const std::string b = leer_archivo(r, &ok);
            if (ok && !sl::Sello::es_cifrado(sl::Bytes(b.begin(), b.end())) && escribir_dato(r, b)) ++n;
        };
        for (const auto& e : fs::directory_iterator(dir_platicas(), ec))
            if (e.path().extension() == ".json") cifrar_si_claro(e.path());
        cifrar_si_claro(archivo_memoria());
        cifrar_si_claro(fs::path(O.datos) / "conectores" / "huellas.json");
        if (n) std::printf("[sello: %zu archivos que estaban sin cifrar se cifraron]\n", n);
    }
    cargar_catalogo(O.catalogo);
    bool sistema_dado = false;
    for (int i = 1; i + 1 < argc; i += 2) sistema_dado = sistema_dado || std::string(argv[i]) == "--sistema";
    if (const ModeloCat* M = buscar_modelo(modelo_activo); M && !M->sistema.empty() && !sistema_dado) O.sistema = M->sistema;
    std::printf("Quetzal (interfaz): %zu pláticas y %zu recuerdos en %s\n", platicas.size(), memoria.size(), ruta_u8(fs::absolute(O.datos)).c_str());
    if (listen(L, 32)) {
        std::printf("no se pudo escuchar en 127.0.0.1:%d\n", O.puerto);
        return 1;
    }
    std::printf("Quetzal en http://127.0.0.1:%d/  (sólo este equipo; motor en 127.0.0.1:%d)\n", O.puerto, O.motor);
    std::fflush(stdout);
    // docs/69: con --motor-exe, si no hay motor en marcha se arranca el del modelo elegido
    bool arrancado = false;
    if (!motor_exe.empty() && !buscar_modelo(modelo_activo)) poner_aviso("no se pudo leer el catálogo de modelos (" + O.catalogo + "): vuelve a instalar Quetzal");  // docs/128
    if (!motor_exe.empty() && estado_motor() == "null")
        if (const ModeloCat* M = buscar_modelo(modelo_activo)) {
            std::string err;
            std::lock_guard<std::mutex> arranque(m_arranque);
            arrancado = arrancar_motor(*M, err);
            if (!arrancado) std::printf("no se arrancó el motor: %s\n", err.c_str());
        }
    // docs/70: si el agente dijo «aquí no» (poca RAM libre, por ejemplo), se le vuelve a preguntar cada 15 s y, en cuanto
    // diga que sí, el motor arranca solo. Sólo reintenta lo que el agente rechazó (el aviso queda puesto hasta que arranque).
    if (!motor_exe.empty()) std::thread([] {
        std::string ultimo;
        for (;;) {
            Sleep(15000);
            if (leer_aviso().empty() || motor_caido) { ultimo.clear(); continue; }
            {
                std::lock_guard<std::mutex> g(m_modelos);
                if (descarga.activa) continue;  // docs/128: que acabe de bajar y de comprobarse
            }
            std::lock_guard<std::mutex> arranque(m_arranque);
            if (leer_aviso().empty() || estado_motor() != "null") continue;
            ModeloCat M;
            {
                std::lock_guard<std::mutex> g(m_modelos);
                const ModeloCat* p = buscar_modelo(modelo_activo);
                if (!p) continue;
                M = *p;
            }
            std::string err;
            if (arrancar_motor(M, err)) std::printf("[reintento: el motor arrancó]\n");
            else if (err != ultimo) std::printf("[reintento: %s]\n", err.c_str()), ultimo = err;
        }
    }).detach();
    // en cuanto el motor responda, se le prepara el sistema con la memoria
    if (!arrancado) std::thread([] {
        for (int i = 0; i < 600; ++i) {
            if (estado_motor() != "null") {
                std::lock_guard<std::timed_mutex> g(m_motor);
                preparar();
                return;
            }
            Sleep(1000);
        }
    }).detach();
    for (;;) {
        SOCKET c = accept(L, nullptr, nullptr);
        if (c == INVALID_SOCKET) continue;
#ifdef _WIN32
        SetHandleInformation(reinterpret_cast<HANDLE>(c), HANDLE_FLAG_INHERIT, 0);
#else
        fcntl(c, F_SETFD, FD_CLOEXEC);
#endif
        std::thread([c] {
            try {
                atender(c);
            } catch (const std::exception& e) {  // docs/128: un archivo raro o la falta de memoria no cierran Quetzal entero
                std::printf("[una petición falló: %s]\n", e.what()), std::fflush(stdout);
                responder(c, 500, "text/plain; charset=utf-8", "no se pudo atender: " + std::string(e.what()) + "\n");
                closesocket(c);
            }
        }).detach();
    }
}
