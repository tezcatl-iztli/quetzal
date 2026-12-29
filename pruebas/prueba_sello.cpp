// Nex Gen (Claude) — pruebas/prueba_sello.cpp  (docs/114 §4)
// 1) ChaCha20, Poly1305, AEAD y HKDF contra los vectores de RFC 8439 (§2.3.2, 2.4.2, 2.5.2, 2.8.2) y RFC 5869 (caso 1).
// 2) El sello: instalación nueva → mismo equipo → OTRO equipo (otra huella: lo cifrado no se abre y sello.bin no se toca);
//    un byte cambiado o un archivo cambiado de nombre no se abren; la huella real de este equipo es estable.
// Compilar (64 y 32 bits): g++ -std=c++20 -O2 -Wall -Wextra -static pruebas/prueba_sello.cpp -o build/prueba_sello.exe -lcrypt32 -lbcrypt
// Uso: prueba_sello.exe <carpeta temporal vacía o inexistente>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

#include "../nucleo/perfil_equipo.hpp"
#include "../piezas/sello.hpp"

namespace S = ng::piezas::sello;
using S::Bytes;
static int bien = 0, mal = 0;
static void comprobar(bool c, const std::string& que) {
    if (c) ++bien;
    else ++mal;
    std::printf("%s  %s\n", c ? "BIEN " : "FALLA", que.c_str());
}
static Bytes hex(const char* h) {
    Bytes b;
    auto v = [](char c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; };
    for (; h[0] && h[1]; h += 2) {
        while (*h == ' ') ++h;
        if (!h[0] || !h[1]) break;
        b.push_back(static_cast<uint8_t>(v(h[0]) << 4 | v(h[1])));
    }
    return b;
}
static Bytes texto(const char* s) { return Bytes(s, s + std::strlen(s)); }
static Bytes serie(int a, int n) {
    Bytes b;
    for (int i = 0; i < n; ++i) b.push_back(static_cast<uint8_t>(a + i));
    return b;
}

int main(int argc, char** argv) {
    const char* sol = "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
    // RFC 8439 §2.3.2: un bloque
    {
        const Bytes k = serie(0, 32), n = hex("000000090000004a00000000");
        uint8_t b[64];
        S::chacha20_bloque(k.data(), 1, n.data(), b);
        comprobar(Bytes(b, b + 64) == hex("10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4ed2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e"), "RFC 8439 §2.3.2 bloque de ChaCha20");
    }
    // §2.4.2: cifrar
    {
        const Bytes k = serie(0, 32), n = hex("000000000000004a00000000"), p = texto(sol);
        Bytes c(p.size());
        S::chacha20_xor(k.data(), 1, n.data(), p.data(), c.data(), p.size());
        comprobar(c == hex("6e2e359a2568f98041ba0728dd0d6981e97e7aec1d4360c20a27afccfd9fae0bf91b65c5524733ab8f593dabcd62b3571639d624e65152ab8f530c359f0861d807ca0dbf500d6a6156a38e088a22b65e52bc514d16ccf806818ce91ab77937365af90bbf74a35be6b40b8eedf2785e42874d"), "RFC 8439 §2.4.2 cifrado ChaCha20");
    }
    // §2.5.2: Poly1305, de una vez y a trozos
    {
        const Bytes k = hex("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b"), m = texto("Cryptographic Forum Research Group");
        S::Poly1305 p(k.data());
        p.poner(m.data(), m.size());
        const auto t = p.final();
        comprobar(Bytes(t.begin(), t.end()) == hex("a8061dc1305136c6c22b8baf0c0127a9"), "RFC 8439 §2.5.2 Poly1305");
        S::Poly1305 q(k.data());
        for (size_t i = 0; i < m.size(); i += 5) q.poner(m.data() + i, std::min<size_t>(5, m.size() - i));
        const auto t2 = q.final();
        comprobar(t2 == t, "Poly1305 a trozos de 5 bytes = de una vez");
    }
    // §2.8.2: AEAD
    {
        const Bytes k = serie(0x80, 32), n = hex("070000004041424344454647"), aad = hex("50515253c0c1c2c3c4c5c6c7"), p = texto(sol);
        const Bytes c = S::aead_cifrar(k.data(), n.data(), aad, p);
        const Bytes esperado = hex("d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b6116" "1ae10b594f09e26a7e902ecbd0600691");
        comprobar(c == esperado, "RFC 8439 §2.8.2 AEAD (texto y etiqueta)");
        Bytes d;
        comprobar(S::aead_descifrar(k.data(), n.data(), aad, c, d) && d == p, "AEAD: descifrar devuelve el texto");
        Bytes c2 = c;
        c2[10] ^= 1;
        comprobar(!S::aead_descifrar(k.data(), n.data(), aad, c2, d), "AEAD: un bit cambiado no se abre");
    }
    // RFC 5869 caso 1
    {
        const Bytes okm = S::hkdf(Bytes(22, 0x0b), serie(0, 13), serie(0xf0, 10), 42);
        comprobar(okm == hex("3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"), "RFC 5869 caso 1 HKDF-SHA256");
    }
    // el sello
    namespace fs = std::filesystem;
    const fs::path dir = argc > 1 ? fs::path(argv[1]) : fs::temp_directory_path() / "quetzal_pruebas" / "sello";
    std::error_code ec;
    fs::remove_all(dir / "a", ec), fs::remove_all(dir / "b", ec);
    fs::create_directories(dir / "a"), fs::create_directories(dir / "b");
    const std::string a = (dir / "a").string(), b = (dir / "b").string();
    const auto P = ng::perfil::leer(".");
    const auto este = S::huella_equipo(P.cpu_firma, P.id_placa, P.id_sistema);
    const auto P2 = ng::perfil::leer(".");
    comprobar(S::huella_equipo(P2.cpu_firma, P2.id_placa, P2.id_sistema) == este, "la huella de este equipo es estable");
    comprobar(!P.id_placa.empty() || !P.id_sistema.empty(), "la huella lleva placa o sistema, no sólo el procesador");
    const auto otro = S::huella_equipo(P.cpu_firma, "00112233445566778899aabbccddeeff", "otro-sistema");  // mismo procesador, otra placa
    Bytes cifrado;
    const Bytes platica = texto("{\"mensajes\":[\"hola, Quetzal\"]}");
    {
        S::Sello s;
        comprobar(s.abrir(a, este) == S::Estado::nueva, "primera vez: instalación nueva");
        comprobar(s.cifrar("platicas/1.json", platica, cifrado) && S::Sello::es_cifrado(cifrado), "cifra una plática");
        comprobar(cifrado.size() == platica.size() + 32 && Bytes(cifrado.begin() + 16, cifrado.end() - 16) != platica, "el archivo cifrado no lleva el texto");
    }
#ifndef _WIN32
    {  // Linux y macOS: sello.bin sólo legible por el usuario y con la clave cifrada por HKDF de la huella («QZS1» + 'P')
        const auto pm = fs::status(fs::path(a) / "sello.bin").permissions();
        comprobar((pm & fs::perms::all) == (fs::perms::owner_read | fs::perms::owner_write), "sello.bin con permisos 0600");
        std::ifstream f(fs::path(a) / "sello.bin", std::ios::binary);
        char c[5] = {};
        f.read(c, 5);
        comprobar(std::string(c, 5) == "QZS1P", "sello.bin en el formato POSIX («QZS1P»)");
    }
#endif
    const auto antes = fs::last_write_time(fs::path(a) / "sello.bin");
    const auto tam = fs::file_size(fs::path(a) / "sello.bin");
    {
        S::Sello s;
        Bytes d;
        comprobar(s.abrir(a, este) == S::Estado::este_equipo, "segunda vez, mismo equipo: abre");
        comprobar(s.descifrar("platicas/1.json", cifrado, d) && d == platica, "mismo equipo: la plática se lee");
        comprobar(!s.descifrar("platicas/2.json", cifrado, d), "cambiada de nombre: no se lee");
        Bytes t = cifrado;
        t[20] ^= 0x80;
        comprobar(!s.descifrar("platicas/1.json", t, d), "un byte cambiado: no se lee");
    }
    {
        S::Sello s;
        Bytes d;
        comprobar(s.abrir(a, otro) == S::Estado::otro_equipo, "la carpeta copiada a otro equipo: «copiada de otro equipo»");
        comprobar(!s.abierta() && !s.descifrar("platicas/1.json", cifrado, d), "otro equipo: la plática no se lee");
        Bytes c;
        comprobar(!s.cifrar("x", platica, c), "otro equipo: no cifra con la clave de nadie");
        comprobar(fs::last_write_time(fs::path(a) / "sello.bin") == antes && fs::file_size(fs::path(a) / "sello.bin") == tam, "otro equipo: sello.bin no se toca");
    }
    {
        S::Sello s;
        Bytes d;
        comprobar(s.abrir(b, este) == S::Estado::nueva && !s.descifrar("platicas/1.json", cifrado, d), "otra instalación en el mismo equipo tiene otra clave");
    }
    {
        S::Sello s;
        comprobar(s.abrir(a, este) == S::Estado::este_equipo, "de vuelta en el equipo original: abre otra vez");
    }
    std::printf("sello (%s de %d bits): %d bien, %d mal\n", P.so.c_str(), P.bits_proceso, bien, mal);
    fs::remove_all(dir, ec);
    return mal ? 1 : 0;
}
