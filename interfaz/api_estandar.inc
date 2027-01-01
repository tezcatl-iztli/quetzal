// Quetzal — interfaz/api_estandar.inc  (docs/128): GET /v1/models y POST /v1/chat/completions en 127.0.0.1, para que otros programas de
// este equipo usen el modelo con el formato que ya conocen. Apagada de serie; se enciende con --api si.
//   · No toca las pláticas, la memoria ni las herramientas de Quetzal: sólo pasa los mensajes al motor.
//   · Admite messages (texto, o partes de tipo «text»), max_tokens o max_completion_tokens, temperature, seed y stream.
//   · Lo que no admite (tools, stop, top_p, response_format, n > 1, imágenes…) se rechaza con 400: callarlo daría respuestas que no son lo pedido.
//   · La misma comprobación de Host y Origin que el resto (atender) y una sola respuesta del motor a la vez (m_motor).
// Se incluye en quetzal_web.cpp justo antes de atender(). Idea (Q7 de docs/121): el servidor de AetherSymplecta; código propio.

static const std::string API_JSON = "application/json; charset=utf-8";

// lo que va hasta el último carácter UTF-8 completo (un trozo del motor puede cortar uno a la mitad)
static size_t api_utf8_entero(const std::string& s) {
    size_t k = s.size();
    for (size_t a = 1; a <= 4 && a <= k; ++a) {
        const unsigned char c = static_cast<unsigned char>(s[k - a]);
        if (c < 0x80) return k;
        if (c >= 0xC0) return a >= (c >= 0xF0 ? 4u : c >= 0xE0 ? 3u : 2u) ? k : k - a;
    }
    return k;
}
static std::string api_error(const std::string& m, const char* tipo = "invalid_request_error") {
    return "{\"error\":{\"message\":" + jstr(m) + ",\"type\":\"" + tipo + "\"}}";
}
// el cuerpo para /api/completar; vacío con el motivo en err
static std::string api_traducir(const Valor& v, bool& flujo, std::string& err) {
    if (!v.es_objeto() || !v["messages"] || !v["messages"]->es_lista() || v["messages"]->lista.empty()) return err = "falta «messages»", "";
    if (const Valor* t = v["tools"]; t && t->es_lista() && !t->lista.empty()) return err = "esta API no admite «tools»", "";
    if (const Valor* n = v["n"]; n && n->es_numero() && n->entero(1) != 1) return err = "sólo una respuesta por petición (n = 1)", "";
    // lo que cambiaría la respuesta y aquí no se aplica: se dice, salvo que venga con su valor neutro
    const auto vacio = [](const Valor* x) { return !x || (x->es_cadena() ? x->texto.empty() : x->es_lista() ? x->lista.empty() : !x->es_objeto() && !x->es_numero()); };
    if (!vacio(v["stop"])) return err = "esta API no admite «stop»", "";
    if (const Valor* f = v["response_format"]; f && f->es_objeto() && cad((*f)["type"]) != "text") return err = "esta API no admite «response_format»: sólo texto", "";
    if (const Valor* p = v["top_p"]; p && p->es_numero() && p->num != 1) return err = "esta API no admite «top_p»: quítalo o usa 1", "";
    for (const char* k : {"presence_penalty", "frequency_penalty"})
        if (const Valor* p = v[k]; p && p->es_numero() && p->num != 0) return err = std::string("esta API no admite «") + k + "»: quítalo o usa 0", "";
    if (const Valor* p = v["logprobs"]; p && p->entero(0) != 0) return err = "esta API no admite «logprobs»", "";
    flujo = v["stream"] && v["stream"]->entero(0) != 0;
    std::string sis, ms;
    for (const Valor& m : v["messages"]->lista) {
        const std::string rol = m.es_objeto() ? cad(m["role"]) : "";
        std::string t;
        if (const Valor* c = m.es_objeto() ? m["content"] : nullptr; c && c->es_cadena()) t = c->texto;
        else if (c && c->es_lista()) {
            for (const Valor& p : c->lista) {
                if (!p.es_objeto() || cad(p["type"]) != "text") return err = "sólo partes de tipo «text»", "";
                t += cad(p["text"]);
            }
        } else return err = "un mensaje no tiene «content»", "";
        if (rol == "system" || rol == "developer") {
            if (!ms.empty()) return err = "los mensajes de sistema van al principio", "";
            sis += (sis.empty() ? "" : "\n\n") + t;
        } else if (rol == "user" || rol == "assistant") ms += (ms.empty() ? "" : ",") + std::string("{\"rol\":\"") + rol + "\",\"texto\":" + jstr(t) + "}";
        else return err = "rol desconocido: «" + rol + "»", "";
    }
    if (ms.empty()) return err = "falta un mensaje de usuario", "";
    std::string r = "{\"mensajes\":[" + (sis.empty() ? "" : "{\"rol\":\"system\",\"texto\":" + jstr(sis) + "},") + ms + "]";
    const Valor* mx = v["max_completion_tokens"] ? v["max_completion_tokens"] : v["max_tokens"];
    if (mx && mx->es_numero()) {
        if (mx->entero(0) < 1) return err = "«max_tokens» tiene que ser 1 o más", "";
        r += ",\"max\":" + std::to_string(std::min<int64_t>(mx->entero(0), 1 << 20));  // el motor pone su propio tope
    }
    if (const Valor* t = v["temperature"]; t && t->es_numero()) {
        if (!(t->num >= 0 && t->num <= 2)) return err = "«temperature» va de 0 a 2", "";
        r += ",\"temperatura\":" + std::to_string(t->num);
    }
    if (const Valor* s = v["seed"]; s && s->es_numero()) r += ",\"semilla\":" + std::to_string(s->entero(0));
    return r + "}";
}
static void api_completar(SOCKET c, const Peticion& pt) {
    Valor v;
    bool flujo = false;
    std::string err = "el cuerpo no es JSON", cuerpo;
    if (ng::json::leer(pt.cuerpo, v)) cuerpo = api_traducir(v, flujo, err);
    if (cuerpo.empty()) { responder(c, 400, API_JSON, api_error(err)); return; }
    std::unique_lock<std::timed_mutex> motor(m_motor, std::chrono::minutes(15));
    if (!motor.owns_lock()) { responder(c, 503, API_JSON, api_error("Quetzal está ocupado con otra respuesta", "server_busy")); return; }
    static std::atomic<unsigned> cuenta{0};
    const std::string id = "chatcmpl-" + std::to_string(std::time(nullptr)) + "-" + std::to_string(++cuenta);
    std::string modelo;
    {
        std::lock_guard<std::mutex> g(m_modelos);
        modelo = modelo_activo.empty() ? "quetzal" : modelo_activo;
    }
    const std::string base = "{\"id\":\"" + id + "\",\"created\":" + std::to_string(std::time(nullptr)) + ",\"model\":" + jstr(modelo) + ",\"object\":\"chat.completion";
    bool cabecera = false;
    std::string pend;
    const auto manda = [&](const std::string& d) {
        if (!cabecera) {
            cabecera = true;
            if (!enviar_todo(c, std::string("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"))) return false;
        }
        return enviar_todo(c, "data: " + d + "\n\n");
    };
    const auto delta = [&](const std::string& t, const char* fin) {
        return base + ".chunk\",\"choices\":[{\"index\":0,\"delta\":{" + (fin ? "" : "\"role\":\"assistant\",\"content\":" + jstr(t)) + "},\"finish_reason\":" + (fin ? "\"" + std::string(fin) + "\"" : "null") + "}]}";
    };
    int e = 0;
    std::string todo;
    const bool ok = pedir_motor("POST", "/api/completar", cuerpo, e, [&](const std::string& t) {
        if (!flujo || e != 200) return true;
        pend += t;
        const size_t k = api_utf8_entero(pend);
        if (!k) return true;
        const std::string d = pend.substr(0, k);
        pend.erase(0, k);
        return manda(delta(d, nullptr));
    }, &todo);
    if (e != 200) {
        responder(c, e == 413 || e == 400 ? 400 : 503, API_JSON, e == 413 ? api_error("la conversación no cabe en el contexto del modelo") : api_error(e ? "el motor respondió " + std::to_string(e) + ": " + recortar(todo) : "el motor no responde (¿se está cargando?)", "server_error"));
        return;
    }
    const auto falla = [&](const std::string& m) {  // sin [DONE], para que lo escrito no parezca completo
        std::printf("[API: %s]\n", m.c_str()), std::fflush(stdout);
        if (cabecera) enviar_todo(c, "data: " + api_error(m, "server_error") + "\n\n");
        else responder(c, 500, API_JSON, api_error(m, "server_error"));
    };
    if (!ok) { falla("el motor cortó la respuesta (o se cerró el programa que la pidió)"); return; }
    // por qué paró y cuántos tokens fueron, de lo que dice el propio motor
    long tokens = 0, leidos = 0;
    std::string fin = "stop";
    if (Valor w; ng::json::leer(estado_motor(), w) && w.es_objeto()) {
        if (const Valor* u = w["ultima"]; u && u->es_objeto()) tokens = (*u)["tokens"] ? (*u)["tokens"]->entero(0) : 0, leidos = (*u)["tokens_indicacion"] ? (*u)["tokens_indicacion"]->entero(0) : 0;
        const std::string f = cad(w["fin"]);
        if (f == "fallo") {  // el motor falló a la mitad: no se da por buena
            falla("el motor falló durante la respuesta");
            return;
        }
        if (f.find("tope") != std::string::npos || f.find("max") != std::string::npos || f.find("contexto") != std::string::npos) fin = "length";
    }
    if (flujo) {
        if (manda(delta("", fin.c_str()))) enviar_todo(c, std::string("data: [DONE]\n\n"));
        return;
    }
    responder(c, 200, API_JSON, base + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" + jstr(todo) + "},\"finish_reason\":\"" + fin + "\"}],\"usage\":{\"prompt_tokens\":" +
                                std::to_string(leidos) + ",\"completion_tokens\":" + std::to_string(tokens) + ",\"total_tokens\":" + std::to_string(leidos + tokens) + "}}");
}
static void api_modelos(SOCKET c) {
    std::string r;
    {
        std::lock_guard<std::mutex> g(m_modelos);
        r = modelo_activo.empty() ? "quetzal" : modelo_activo;
    }
    responder(c, 200, API_JSON, "{\"object\":\"list\",\"data\":[{\"id\":" + jstr(r) + ",\"object\":\"model\",\"owned_by\":\"quetzal\"}]}");
}
