#pragma once
// docs/106 §16 (bloque B): ¿el mensaje pide un texto creativo? (un poema, un cuento, un chiste, ideas…). Con
// `--creativa 0.7` la interfaz responde ese mensaje con temperatura 0,7 en vez de 0 (lo que recomienda Qwen para
// conversar), sólo si la página dejó la temperatura en 0 y no es el modo agente. Las cuentas, el código y las preguntas
// siguen voraces (mismos bits).
//
// Regla: un verbo de pedir/crear («escribe», «inventa», «hazme», «cuéntame», «quiero», «dame»…) y una cosa creativa con
// artículo indefinido («un poema», «una historia», «unos versos»…), en cualquier orden; o una petición de ideas («lluvia
// de ideas», «ideas para», «se te ocurre»). «¿Qué es un haiku?» no pide escribir; «escribe la historia de México»
// tampoco (artículo definido). Sin acentos ni mayúsculas: «escribeme» y «Escríbeme» son lo mismo.
#include <string>
#include <vector>

namespace ng::piezas::creativo {

// minúsculas y sin acentos (sólo lo del español; el resto de bytes se deja)
inline std::string normal(const std::string& s) {
    static const char* de[] = {"Á", "É", "Í", "Ó", "Ú", "Ü", "Ñ", "á", "é", "í", "ó", "ú", "ü", "ñ"};
    static const char* a[] = {"a", "e", "i", "o", "u", "u", "n", "a", "e", "i", "o", "u", "u", "n"};
    std::string r;
    r.reserve(s.size() + 2);
    r += ' ';
    for (size_t i = 0; i < s.size();) {
        bool hecho = false;
        for (size_t k = 0; k < 14; ++k) {
            const std::string d = de[k];
            if (s.compare(i, d.size(), d) == 0) { r += a[k], i += d.size(), hecho = true; break; }
        }
        if (hecho) continue;
        const unsigned char c = static_cast<unsigned char>(s[i++]);
        if (c < 0x80 && !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'))) r += ' ';  // signos → espacio
        else r += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    }
    r += ' ';
    return r;
}

// ¿está la palabra o frase (ya normal, sin espacios de borde) como palabras enteras?
inline bool tiene(const std::string& n, const std::string& frase) { return n.find(' ' + frase + ' ') != std::string::npos; }

inline bool pide_texto_creativo(const std::string& texto) {
    const std::string n = normal(texto);
    static const std::vector<std::string> ideas = {"lluvia de ideas", "ideas para", "ideas de", "se te ocurre", "se te ocurren", "dame ideas", "algunas ideas"};
    for (const auto& f : ideas)
        if (tiene(n, f)) return true;
    static const std::vector<std::string> verbos = {
        "escribe", "escribeme", "escribenos", "escribir", "escribirme", "inventa", "inventame", "inventar", "crea", "creame", "crear", "compon",
        "componme", "componer", "redacta", "redactame", "hazme", "haz", "hacer", "cuentame", "cuenta", "contar", "contarme", "dime", "decirme", "imagina", "imaginate", "propon",
        "proponme", "sugiere", "sugiereme", "dame", "quiero", "queria", "gustaria", "podrias", "puedes", "necesito", "regalame", "dedicame", "recitame"};
    static const std::vector<std::string> cosas = {
        "poema", "poemas", "poesia", "verso", "versos", "soneto", "sonetos", "haiku", "haikus", "cuento", "cuentos", "relato", "relatos",
        "microrrelato", "historia", "historias", "cancion", "canciones", "chiste", "chistes", "fabula", "fabulas", "leyenda", "rima", "rimas",
        "adivinanza", "adivinanzas", "trabalenguas", "eslogan", "slogan", "lema", "guion", "dialogo", "novela", "personaje", "personajes",
        "acrostico", "metafora", "metaforas", "brindis", "calavera", "calaverita", "copla", "coplas", "decima", "decimas", "romance", "oda",
        "nombre", "nombres", "titulo", "titulos", "carta de amor", "dedicatoria", "felicitacion", "mensaje de cumpleanos"};
    static const std::vector<std::string> articulos = {"un", "una", "unos", "unas", "otro", "otra", "otros", "otras", "algun", "alguna", "algunos", "algunas",
                                                       "dos", "tres", "cuatro", "cinco", "diez", "mi", "corto", "corta", "breve", "pequeno", "pequena"};
    bool verbo = false;
    for (const auto& v : verbos)
        if (tiene(n, v)) { verbo = true; break; }
    if (!verbo) return false;
    for (const auto& c : cosas)
        for (const auto& a : articulos)
            if (tiene(n, a + ' ' + c)) return true;
    return false;
}

}  // namespace ng::piezas::creativo
