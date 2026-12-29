// Nex Gen (Claude) — piezas/borrador_mtp.hpp (docs/122)
// Varios tokens por pasada. La cabeza MTP del propio Qwen4 propone el token que sigue al siguiente; el modelo pasa los dos
// juntos y se queda el segundo SÓLO si es el que él mismo elige. Si no, vuelve al punto de retorno de la misma pasada
// (qwen4::Modelo::volver_corte). El texto es siempre el del modelo: la cabeza sólo decide cuánto se tarda.
//   BorradorMtp: el archivo (mediciones/mtp_extraer.cpp), su memoria K/V y las posiciones que aún no ha visto.
//   RitmoMtp:    cuándo sale a cuenta. Mide en marcha lo que tarda una pasada de 1, una de 2 y la propuesta, y aprende con
//                qué margen acierta la cabeza; sólo propone si con eso se gana tiempo en ESTE equipo y en ESTE texto.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../nucleo/qwen4.hpp"

namespace ng::piezas {

class BorradorMtp {
public:
    // posiciones que la cabeza lee como mucho al empezar una respuesta (las últimas del texto anterior)
    int ventana = 256;
    bool abrir(const std::string& ruta, std::string* error = nullptr) {
        auto mal = [&](const std::string& m) { if (error) *error = m; return false; };
        std::string e;
        if (!A_.abrir(ruta, &e)) return mal(e);
        const auto* x = A_.buscar("mtp.expertos_q4e");
        R_ = q4e::Forma{}.registro();
        if (!x || x->dim[0] != static_cast<uint64_t>(qwen4::EXPERTOS) || x->dim[1] != R_ || x->bytes != x->elementos) return mal("sin los expertos de la cabeza MTP: " + ruta);
        pos_ = x->pos;
        f_ = CreateFileA(ruta.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
        if (f_ == INVALID_HANDLE_VALUE) return mal("no se puede abrir " + ruta);
        std::vector<uint8_t> cab(4096);
        if (!leer(0, cab.data(), cab.size()) || !q4e::leer_niveles(cab.data(), niveles_)) return mal("cabecera sin los niveles de los expertos: " + ruta);
        buf_.resize(8 * R_);
        for (auto& v : ev_) v = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        Q_ = std::make_unique<qwen4::Modelo>(A_);
        Q_->denso = &A_, Q_->residente_bytes = 160u << 20, Q_->residente_fijar = false, Q_->pequenos_en_ram = true;
        Q_->girados = true, Q_->bits_expertos = 4, Q_->niveles4 = niveles_, Q_->expertos_directo = true;
        Q_->fuente_empaquetada = [this](int, int e0, int n, std::vector<const uint8_t*>& regs) {
            regs.clear();
            if (!pedidos_.empty()) {  // pedidos al anunciarlos: sólo esperar
                for (int k = 0; k < n; ++k) {
                    const auto it = std::find(pedidos_.begin(), pedidos_.end(), e0 + k);
                    if (it == pedidos_.end() || !esperar(static_cast<size_t>(it - pedidos_.begin()))) return false;
                    regs.push_back(buf_.data() + static_cast<size_t>(it - pedidos_.begin()) * R_);
                }
                return true;
            }
            if (n < 1 || n > 8 || !leer(pos_ + static_cast<uint64_t>(e0) * R_, buf_.data(), static_cast<size_t>(n) * R_)) return false;
            for (int k = 0; k < n; ++k) regs.push_back(buf_.data() + static_cast<size_t>(k) * R_);
            return true;
        };
        Q_->anunciar_expertos = [this](int, const std::vector<int>& u) {  // los 8 a la vez: llegan mientras se calcula el compartido
            for (size_t k = 0; k < pedidos_.size(); ++k) esperar(k);
            pedidos_.clear();
            if (u.size() > 8) return;  // (muchas posiciones, sólo al medir: de tramo en tramo)
            for (size_t k = 0; k < u.size(); ++k) pedir(k, pos_ + static_cast<uint64_t>(u[k]) * R_, buf_.data() + k * R_, R_);
            pedidos_ = u;
        };
        Q_->fuente_expertos = [](int, int, int, float*, float*) { return false; };  // (con expertos_directo no se usa)
        reiniciar();
        return true;
    }
    ~BorradorMtp() {
        for (size_t k = 0; k < pedidos_.size(); ++k) esperar(k);
        for (auto v : ev_) if (v) CloseHandle(v);
        if (f_ != INVALID_HANDLE_VALUE) CloseHandle(f_);
    }
    BorradorMtp() = default;
    BorradorMtp(const BorradorMtp&) = delete;
    BorradorMtp& operator=(const BorradorMtp&) = delete;
    qwen4::Modelo& modelo() { return *Q_; }

    void reiniciar() { E_.iniciar(), ids_.clear(), H_.clear(), vistos_.clear(); }
    // lo que acaba de pasar el modelo: T tokens y sus 4 corrientes finales (el gancho al_final)
    void anotar(const std::vector<int>& ids, const std::vector<float>& H) {
        for (int v : ids) {  // los tokens poco frecuentes que ya han salido también pueden proponerse
            const auto it = std::lower_bound(vistos_.begin(), vistos_.end(), v);
            if (it == vistos_.end() || *it != v) vistos_.insert(it, v);
        }
        const size_t T = ids.size(), DH = qwen4::DH;
        if (T >= static_cast<size_t>(ventana)) {  // un texto largo: sólo cuenta su final
            E_.iniciar();
            ids_.assign(ids.end() - ventana, ids.end()), H_.assign(H.end() - static_cast<std::ptrdiff_t>(ventana * DH), H.end());
            return;
        }
        ids_.insert(ids_.end(), ids.begin(), ids.end()), H_.insert(H_.end(), H.begin(), H.end());
        if (ids_.size() > 2 * static_cast<size_t>(ventana)) {  // mucho tiempo sin proponer: se empieza de nuevo con lo último
            const size_t sobra = ids_.size() - static_cast<size_t>(ventana);
            ids_.erase(ids_.begin(), ids_.begin() + static_cast<std::ptrdiff_t>(sobra)), H_.erase(H_.begin(), H_.begin() + static_cast<std::ptrdiff_t>(sobra * DH));
            E_.iniciar();
        }
    }
    // el modelo volvió al punto de retorno: las n últimas posiciones no existieron
    void descartar(int n) { ids_.resize(ids_.size() - static_cast<size_t>(n)), H_.resize(H_.size() - static_cast<size_t>(n) * qwen4::DH); }
    size_t pendientes() const { return ids_.size(); }

    // `siguiente` es el token que el modelo ya ha elegido (aún sin pasar): propone el que iría detrás. margen: distancia en
    // logits entre su primera y su segunda opción (NaN si no se sabe)
    bool proponer(qwen4::Modelo& Q, int siguiente, int& borrador, double& margen) {
        const int T = static_cast<int>(ids_.size());
        if (T == 0) return false;
        std::vector<int> sig(ids_.begin() + 1, ids_.end());
        sig.push_back(siguiente);
        std::vector<float> e, s;
        if (!Q.incrustar(sig, e) || !Q_->mtp(E_, H_, e, T, s, nullptr, true)) return false;
        ids_.clear(), H_.clear();
        const std::vector<float> u(s.end() - qwen4::D, s.end());
        if (Q.cabeza_propuesta(u.data(), vistos_, borrador, margen)) return true;
        std::vector<double> lp;
        std::vector<int> mj;
        if (!Q.cabeza(u, 1, {}, lp, mj)) return false;
        borrador = mj[0], margen = Q.ultimo_margen;
        return true;
    }

private:
    bool leer(uint64_t p, void* d, size_t n) {
        if (!ev_[0]) ev_[0] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        pedir(0, p, d, n);
        return esperar(0);
    }
    // lectura k en vuelo (0…7), con la caché del sistema: si ya está en RAM es una copia; si no, el disco las hace a la vez
    void pedir(size_t k, uint64_t p, void* d, size_t n) {
        o_[k] = OVERLAPPED{};
        o_[k].Offset = static_cast<DWORD>(p), o_[k].OffsetHigh = static_cast<DWORD>(p >> 32), o_[k].hEvent = ev_[k];
        n_[k] = n;
        const BOOL ya = ReadFile(f_, d, static_cast<DWORD>(n), nullptr, &o_[k]);
        est_[k] = ya || GetLastError() == ERROR_IO_PENDING ? 1 : -1;
    }
    bool esperar(size_t k) {
        if (est_[k] == 1) {
            DWORD r = 0;
            est_[k] = GetOverlappedResult(f_, &o_[k], &r, TRUE) && r == n_[k] ? 2 : -1;
        }
        return est_[k] == 2;
    }
    OVERLAPPED o_[8]{};
    HANDLE ev_[8]{};
    size_t n_[8]{};
    int est_[8]{};              // 0 nada, 1 en vuelo, 2 leída, −1 fallo
    std::vector<int> pedidos_;  // los expertos de esas lecturas
    nxlm2::Modelo A_;
    HANDLE f_ = INVALID_HANDLE_VALUE;
    uint64_t pos_ = 0;
    size_t R_ = 0;
    int8_t niveles_[16] = {};
    std::vector<uint8_t> buf_;
    std::unique_ptr<qwen4::Modelo> Q_;  // (después de A_: se destruye antes)
    qwen4::Estado E_;
    std::vector<int> ids_, vistos_;
    std::vector<float> H_;
};

// Con t1, t2 y tb = lo que tardan una pasada de 1 token, una de 2 y la propuesta, y p = probabilidad de que acierte:
//   hecha ya la propuesta, pasar los dos gana si (1 + p)/t2 > 1/t1, o sea p > t2/t1 − 1;
//   proponer sale a cuenta si, con lo aprendido, tokens/segundo con propuesta > 1/t1.
// Los tiempos son medianas de las últimas 15 medidas, sin contar las 3 primeras de cada clase (todo frío).
struct RitmoMtp {
    static constexpr int TRAMOS = 6;  // por margen: < 0,5; 1; 2; 4; 8; ∞ (y NaN en el primero)
    static constexpr int PRUEBA = 8;  // pasadas dobles antes de decidir
    bool siempre = false;             // --mtp-siempre: proponer y pasar los dos cada vez (para medir)
    struct Reloj {
        std::vector<double> v;
        size_t k = 0, frias = 3;
        void anotar(double s) { if (frias) { --frias; return; } if (v.size() < 15) v.push_back(s); else v[k++ % 15] = s; }
        double tipico() const {
            if (v.empty()) return 0;
            auto w = v;
            std::nth_element(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(w.size() / 2), w.end());
            return w[w.size() / 2];
        }
    } t1, t2, tb;
    double si[TRAMOS] = {0.3, 0.5, 0.6, 0.7, 0.8, 0.9}, de[TRAMOS] = {1, 1, 1, 1, 1, 1};  // aciertos y pruebas (con una de partida)
    uint64_t pasos = 0, propuestos = 0, pasados = 0, acertados = 0;
    static int tramo(double m) { return !(m >= 0.5) ? 0 : m < 1 ? 1 : m < 2 ? 2 : m < 4 ? 3 : m < 8 ? 4 : 5; }
    double p(double margen) const { const int k = tramo(margen); return si[k] / de[k]; }
    // tokens por segundo proponiendo entre los que se consiguen sin proponer (con lo medido hasta ahora); 0 si aún no se sabe
    double ganancia() const {
        const double a = t1.tipico(), b = t2.tipico(), c = tb.tipico();
        if (a <= 0 || b <= 0) return 0;
        double tok = 0, seg = 0;
        for (int k = 0; k < TRAMOS; ++k) {
            const double q = si[k] / de[k], v = veces[k] + 1e-9;
            const bool dos = q > b / a - 1;
            tok += v * (dos ? 1 + q : 1), seg += v * (c + (dos ? b : a));
        }
        return tok / seg * a;
    }
    // ¿se pide propuesta en este paso? Al empezar se prueba (con 1 de cada 4 pasos de 1 token, para medir t1); si no sale a
    // cuenta, una vez cada 32 pasos, para volver a medir
    bool proponer() {
        ++pasos;
        if (siempre) return true;
        if (t1.v.size() < 3 || t2.v.size() < static_cast<size_t>(PRUEBA)) return pasos % 3 != 0;
        return ganancia() > 1.0 ? pasos % 32 != 0 : pasos % 32 == 0;
    }
    bool pasar_dos(double margen) {
        ++propuestos, ++veces[tramo(margen)];
        const bool dos = siempre || t1.v.size() < 3 || t2.v.size() < static_cast<size_t>(PRUEBA) || p(margen) > t2.tipico() / t1.tipico() - 1;
        pasados += dos;
        return dos;
    }
    void resultado(double margen, bool acierto) {
        const int k = tramo(margen);
        si[k] = 0.98 * si[k] + acierto, de[k] = 0.98 * de[k] + 1, acertados += acierto;
    }

private:
    double veces[TRAMOS] = {0, 0, 0, 0, 0, 0};
};

}  // namespace ng::piezas
