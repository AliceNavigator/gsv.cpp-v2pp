#include "gsv_encp.h"
#include "gsv_device.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "gsv_gguf_slice.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static const int HID = 192, FLT = 768, NHEAD = 2, DK = 96;
static const int WIN = 4, K_FFN = 3;
static const int N_SSL = 3, N_TXT = 6, N_E2 = 3;

struct gsv_encp::impl {
    ggml_backend_t backend = nullptr;
    ggml_backend_t s_back = nullptr;
    gguf_context * gf = nullptr;
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;

    ggml_context * gctx = nullptr;
    ggml_cgraph  * g = nullptr;
    ggml_gallocr_t galloc = nullptr;
    int T = 0, NT = 0;
    ggml_tensor * t_y = nullptr;
    ggml_tensor * t_text = nullptr;
    ggml_tensor * t_ge = nullptr;
    ggml_tensor * t_m = nullptr;
    ggml_tensor * t_logs = nullptr;
    ggml_tensor * t_ym = nullptr;

    int n_threads = 0;
    bool verbose = false;

    ggml_tensor * need(const char * n) const {
        ggml_tensor * t = ggml_get_tensor(wctx, n);
        if (!t) { fprintf(stderr, "[gsv_encp] missing %s\n", n); abort(); }
        return t;
    }

    ggml_tensor * lnc(ggml_context * c, ggml_tensor * x, const char * base) {
        char wn[192], bn[192];
        snprintf(wn, sizeof(wn), "%s.gamma", base);
        snprintf(bn, sizeof(bn), "%s.beta", base);
        return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), need(wn)), need(bn));
    }

    std::string zname(const char * what, const char * seg, int li) {
        static char buf[96];
        snprintf(buf, sizeof(buf), "zero_%s_%s_%d", seg, what, li);
        for (char * q = buf; *q; q++) if (*q == '.') *q = '_';
        return std::string(buf);
    }

    ggml_tensor * rel_mha(ggml_context * c, ggml_tensor * x, int T, const char * seg, int li) {
        char nm[192];
        auto W1 = [&](const char * what) {
            snprintf(nm, sizeof(nm), "%s.attn_layers.%d.%s", seg, li, what);
            return need(nm);
        };
        ggml_tensor * q = ggml_add(c, ggml_mul_mat(c, ggml_reshape_2d(c, W1("conv_q.weight"), HID, HID), x), W1("conv_q.bias"));
        ggml_tensor * k = ggml_add(c, ggml_mul_mat(c, ggml_reshape_2d(c, W1("conv_k.weight"), HID, HID), x), W1("conv_k.bias"));
        ggml_tensor * v = ggml_add(c, ggml_mul_mat(c, ggml_reshape_2d(c, W1("conv_v.weight"), HID, HID), x), W1("conv_v.bias"));
        const float scale = 1.0f / std::sqrt((float) DK);

        ggml_tensor * attn_cat = nullptr;
        const bool dbg = getenv("GSV_ENCP_DEBUG") && strcmp(seg, "enc_p.encoder_ssl") == 0 && li == 0;
        for (int h = 0; h < NHEAD; h++) {
            const size_t off = (size_t) h * DK * 4;
            ggml_tensor * qh = ggml_cont(c, ggml_view_2d(c, q, DK, T, (size_t) HID * 4, off));
            ggml_tensor * kh = ggml_cont(c, ggml_view_2d(c, k, DK, T, (size_t) HID * 4, off));
            ggml_tensor * vh = ggml_cont(c, ggml_view_2d(c, v, DK, T, (size_t) HID * 4, off));

            ggml_tensor * sc = ggml_scale(c, ggml_mul_mat(c, kh, qh), scale);

            ggml_tensor * ek = W1("emb_rel_k");

            const bool short_seq = (T < WIN + 1);
            const int rel_off = short_seq ? (WIN + 1 - T) : 0;
            ggml_tensor * ek_use = ek;
            if (short_seq) {
                ek_use = ggml_cont(c, ggml_view_2d(c, ek, DK, 2 * T - 1, ek->nb[1],
                                                   (size_t) rel_off * ek->nb[1]));
            }

            ggml_tensor * R = ggml_scale(c, ggml_mul_mat(c, ek_use, qh), scale);

            ggml_tensor * xg;
            if (short_seq) {
                xg = R;
            } else {
                ggml_tensor * zl = ggml_new_tensor_2d(c, GGML_TYPE_F32, T - WIN - 1, T);
                ggml_set_name(zl, zname("zl", seg, li).c_str()); ggml_set_input(zl);
                xg = ggml_concat(c, zl, ggml_concat(c, R, zl, 0), 0);
            }

            ggml_tensor * z1 = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, T);
            ggml_set_name(z1, zname("z1", seg, li).c_str()); ggml_set_input(z1);
            ggml_tensor * flat = ggml_reshape_1d(c, ggml_concat(c, xg, z1, 0), (int64_t) T * 2 * T);
            ggml_tensor * z2 = ggml_new_tensor_1d(c, GGML_TYPE_F32, T - 1);
            ggml_set_name(z2, zname("z2", seg, li).c_str()); ggml_set_input(z2);
            ggml_tensor * flat2 = ggml_concat(c, flat, z2, 0);
            ggml_tensor * rs = ggml_reshape_2d(c, flat2, 2 * T - 1, T + 1);
            ggml_tensor * A = ggml_view_2d(c, rs, T, T, (size_t)(2 * T - 1) * 4, (size_t)(T - 1) * 4);

            A = ggml_cont(c, A);
            sc = ggml_add(c, sc, A);
            ggml_tensor * p = ggml_soft_max(c, sc);
            if (dbg) {
                ggml_set_output(qh); ggml_set_name(qh, "dbg_qh0");
                ggml_set_output(kh); ggml_set_name(kh, "dbg_kh0");
                ggml_set_output(vh); ggml_set_name(vh, "dbg_vh0");
                ggml_set_output(sc); ggml_set_name(sc, "dbg_sc_h0");
                ggml_set_output(A);  ggml_set_name(A, "dbg_A");
            }

            ggml_tensor * ev = ggml_cast(c, W1("emb_rel_v"), GGML_TYPE_F32);

            ggml_tensor * evT = ggml_cont(c, ggml_transpose(c, ev));
            ggml_tensor * evp;
            if (short_seq) {

                evp = ggml_cont(c, ggml_view_2d(c, evT, 2 * T - 1, DK, evT->nb[1],
                                                (size_t) rel_off * evT->nb[1]));
            } else {
                ggml_tensor * zp2 = ggml_new_tensor_2d(c, GGML_TYPE_F32, T - WIN - 1, DK);
                ggml_set_name(zp2, zname("zp2", seg, li).c_str()); ggml_set_input(zp2);
                evp = ggml_concat(c, zp2, ggml_concat(c, evT, zp2, 0), 0);
            }

            ggml_tensor * zp = ggml_new_tensor_2d(c, GGML_TYPE_F32, T - 1, T);
            ggml_set_name(zp, zname("zp", seg, li).c_str()); ggml_set_input(zp);
            ggml_tensor * flatp = ggml_reshape_1d(c, ggml_concat(c, p, zp, 0), (int64_t) T * (2 * T - 1));
            ggml_tensor * z3 = ggml_new_tensor_1d(c, GGML_TYPE_F32, T);
            ggml_set_name(z3, zname("z3", seg, li).c_str()); ggml_set_input(z3);
            ggml_tensor * flatp2 = ggml_concat(c, z3, flatp, 0);
            ggml_tensor * rsp = ggml_reshape_2d(c, flatp2, 2 * T, T);
            ggml_tensor * rw = ggml_view_2d(c, rsp, 2 * T - 1, T, (size_t)(2 * T) * 4, 4);
            rw = ggml_cont(c, rw);
            ggml_tensor * vhT = ggml_cont(c, ggml_permute(c, vh, 1, 0, 2, 3));
            ggml_tensor * ov = ggml_mul_mat(c, evp, rw);
            ggml_tensor * oh = ggml_add(c, ggml_mul_mat(c, vhT, p), ov);
            if (dbg) { ggml_set_output(oh); ggml_set_name(oh, "dbg_oh_h0"); }
            attn_cat = attn_cat ? ggml_concat(c, attn_cat, oh, 0) : oh;
        }

        return ggml_add(c, ggml_mul_mat(c, ggml_reshape_2d(c, W1("conv_o.weight"), HID, HID), attn_cat), W1("conv_o.bias"));
    }

    ggml_tensor * conv_ffn(ggml_context * c, ggml_tensor * x, const char * seg, int li) {

        char n1w[192], n1b[192], n2w[192], n2b[192];
        snprintf(n1w, sizeof(n1w), "%s.ffn_layers.%d.conv_1.weight", seg, li);
        snprintf(n1b, sizeof(n1b), "%s.ffn_layers.%d.conv_1.bias", seg, li);
        snprintf(n2w, sizeof(n2w), "%s.ffn_layers.%d.conv_2.weight", seg, li);
        snprintf(n2b, sizeof(n2b), "%s.ffn_layers.%d.conv_2.bias", seg, li);
        ggml_tensor * xt = ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3));
        ggml_tensor * w1 = need(n1w);
        ggml_tensor * im = ggml_im2col_fast_1d(c, w1, xt, 1, K_FFN / 2, 1, GGML_TYPE_F32, 1);
        ggml_tensor * mm = ggml_mul_mat(c,
                ggml_reshape_2d(c, im, im->ne[0], im->ne[1] * im->ne[2]),
                ggml_reshape_2d(c, w1, w1->ne[0] * w1->ne[1], w1->ne[2]));

        ggml_tensor * y = ggml_reshape_3d(c, mm, im->ne[1], w1->ne[2], im->ne[2]);
        y = ggml_add(c, y, ggml_reshape_3d(c, need(n1b), 1, w1->ne[2], 1));
        y = ggml_relu(c, y);
        ggml_tensor * w2 = need(n2w);
        ggml_tensor * im2 = ggml_im2col_fast_1d(c, w2, y, 1, K_FFN / 2, 1, GGML_TYPE_F32, 1);
        ggml_tensor * mm2 = ggml_mul_mat(c,
                ggml_reshape_2d(c, im2, im2->ne[0], im2->ne[1] * im2->ne[2]),
                ggml_reshape_2d(c, w2, w2->ne[0] * w2->ne[1], w2->ne[2]));
        ggml_tensor * o = ggml_reshape_3d(c, mm2, im2->ne[1], HID, im2->ne[2]);
        o = ggml_add(c, o, ggml_reshape_3d(c, need(n2b), 1, HID, 1));

        o = ggml_cont(c, ggml_permute(c, o, 1, 0, 2, 3));
        return o;
    }

    ggml_tensor * encoder(ggml_context * c, ggml_tensor * x, int T, const char * seg, int n_layers) {
        for (int li = 0; li < n_layers; li++) {
            char base[160];
            ggml_tensor * y = rel_mha(c, x, T, seg, li);
            if (getenv("GSV_ENCP_DEBUG") && strcmp(seg, "enc_p.encoder_ssl") == 0) {
                ggml_set_output(y); ggml_set_name(y, (std::string("dbg_ssl_attn") + std::to_string(li)).c_str());
            }
            snprintf(base, sizeof(base), "%s.norm_layers_1.%d", seg, li);
            x = lnc(c, ggml_add(c, x, y), base);
            y = conv_ffn(c, x, seg, li);
            snprintf(base, sizeof(base), "%s.norm_layers_2.%d", seg, li);
            x = lnc(c, ggml_add(c, x, y), base);
        }
        return x;
    }

    ggml_tensor * mrte(ggml_context * c, ggml_tensor * y, ggml_tensor * text_enc, ggml_tensor * ge, int T, int NT) {
        ggml_tensor * cpre = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.c_pre.weight"), 192, 512), y),
                need("enc_p.mrte.c_pre.bias"));
        ggml_tensor * tpre = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.text_pre.weight"), 192, 512), text_enc),
                need("enc_p.mrte.text_pre.bias"));
        ggml_tensor * attn = nullptr;

        ggml_tensor * qall = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.cross_attention.conv_q.weight"), 512, 512), cpre),
                need("enc_p.mrte.cross_attention.conv_q.bias"));
        ggml_tensor * kall = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.cross_attention.conv_k.weight"), 512, 512), tpre),
                need("enc_p.mrte.cross_attention.conv_k.bias"));
        ggml_tensor * vall = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.cross_attention.conv_v.weight"), 512, 512), tpre),
                need("enc_p.mrte.cross_attention.conv_v.bias"));
        for (int h = 0; h < 4; h++) {
            const size_t off = (size_t) h * 128 * 4;
            ggml_tensor * qh = ggml_cont(c, ggml_view_2d(c, qall, 128, T, (size_t) 512 * 4, off));
            ggml_tensor * kh = ggml_cont(c, ggml_view_2d(c, kall, 128, NT, (size_t) 512 * 4, off));
            ggml_tensor * vh = ggml_cont(c, ggml_view_2d(c, vall, 128, NT, (size_t) 512 * 4, off));
            ggml_tensor * sc = ggml_scale(c, ggml_mul_mat(c, kh, qh), 1.0f / std::sqrt((float) 128));
            ggml_tensor * p = ggml_soft_max(c, sc);
            ggml_tensor * vhT = ggml_cont(c, ggml_permute(c, vh, 1, 0, 2, 3));
            ggml_tensor * oh = ggml_mul_mat(c, vhT, p);
            attn = attn ? ggml_concat(c, attn, oh, 0) : oh;
        }
        ggml_tensor * o = ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.cross_attention.conv_o.weight"), 512, 512), attn),
                need("enc_p.mrte.cross_attention.conv_o.bias"));
        o = ggml_add(c, ggml_add(c, o, cpre), ge);
        return ggml_add(c,
                ggml_mul_mat(c, ggml_reshape_2d(c, need("enc_p.mrte.c_post.weight"), 512, 192), o),
                need("enc_p.mrte.c_post.bias"));
    }

    void build_graph(int Ty, int NText) {
        ggml_init_params ip = { ggml_tensor_overhead() * 4096, NULL, true };
        gctx = ggml_init(ip);
        ggml_context * c = gctx;
        T = Ty; NT = NText;

        t_y = ggml_new_tensor_2d(c, GGML_TYPE_F32, 768, T);
        ggml_set_input(t_y);
        t_text = ggml_new_tensor_1d(c, GGML_TYPE_I32, NT);
        ggml_set_input(t_text);
        t_ge = ggml_new_tensor_1d(c, GGML_TYPE_F32, 512);
        ggml_set_input(t_ge);

        ggml_tensor * sslw = need("enc_p.ssl_proj.weight");
        ggml_tensor * sslw2 = ggml_reshape_2d(c, sslw, 768, 192);
        ggml_tensor * y = ggml_add(c, ggml_mul_mat(c, sslw2, t_y), need("enc_p.ssl_proj.bias"));
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(y); ggml_set_name(y, "dbg_y0"); }

        y = encoder(c, y, T, "enc_p.encoder_ssl", N_SSL);
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(y); ggml_set_name(y, "dbg_stage_ssl"); }

        ggml_tensor * temb = ggml_get_rows(c, need("enc_p.text_embedding.weight"), t_text);
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(temb); ggml_set_name(temb, "dbg_stage_temb"); }
        ggml_tensor * text_enc = encoder(c, temb, NT, "enc_p.encoder_text", N_TXT);
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(text_enc); ggml_set_name(text_enc, "dbg_stage_text"); }

        ggml_tensor * ym = mrte(c, y, text_enc, t_ge, T, NT);
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(ym); ggml_set_name(ym, "dbg_stage_mrte"); }

        ym = encoder(c, ym, T, "enc_p.encoder2", N_E2);
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(ym); ggml_set_name(ym, "dbg_stage_enc2"); }

        ggml_tensor * projw = need("enc_p.proj.weight");
        ggml_tensor * projw2 = ggml_reshape_2d(c, projw, 192, 384);
        ggml_tensor * stats = ggml_add(c, ggml_mul_mat(c, projw2, ym), need("enc_p.proj.bias"));
        if (getenv("GSV_ENCP_DEBUG")) { ggml_set_output(stats); ggml_set_name(stats, "dbg_stage_stats"); }

        t_ym = ym;
        ggml_set_output(t_ym);
        ggml_set_name(t_ym, "encp_y");

        t_m = ggml_cont(c, ggml_view_2d(c, stats, 192, T, stats->nb[1], 0));
        t_logs = ggml_cont(c, ggml_view_2d(c, stats, 192, T, stats->nb[1], (size_t) 192 * 4));
        ggml_set_output(t_m);
        ggml_set_output(t_logs);

        g = ggml_new_graph_custom(c, 8192, false);
        ggml_build_forward_expand(g, t_m);
        ggml_build_forward_expand(g, t_logs);
        if (!galloc) galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(s_back));
        if (!ggml_gallocr_alloc_graph(galloc, g)) {
            fprintf(stderr, "[gsv_encp] galloc alloc_graph failed (T=%d NT=%d)\n", T, NT);
            ggml_free(gctx); gctx = nullptr; g = nullptr;
            t_m = t_logs = nullptr;
        }
    }
};

gsv_encp::gsv_encp() : p(new impl) {}
gsv_encp::~gsv_encp() {
    impl & s = *p;
    if (s.galloc) ggml_gallocr_free(s.galloc);
    if (s.gctx) ggml_free(s.gctx);
    if (s.backend) ggml_backend_free(s.backend);
    if (s.wbuf) ggml_backend_buffer_free(s.wbuf);
    if (s.gf) gguf_free(s.gf);
    if (s.wctx) ggml_free(s.wctx);
    delete p;
}

gsv_encp * gsv_encp::load(const std::string & gguf_path, const gsv_encp_cfg & cfg) {
    gsv_encp * m = new gsv_encp();
    impl & s = *m->p;
    s.n_threads = cfg.n_threads;
    s.verbose = cfg.verbose;

    ggml_backend_dev_t dev = nullptr;
    {
        int gpu_idx = 0; bool gpu_explicit = false;
        const bool want_gpu = gsv_device_parse(cfg.device, &gpu_idx, &gpu_explicit);
        const int n_dev = (int) ggml_backend_dev_count();
        int gpu_seen = 0;
        for (int i = 0; i < n_dev && !dev; i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const auto ty = ggml_backend_dev_type(d);
            if (want_gpu) {
                if ((ty == GGML_BACKEND_DEVICE_TYPE_GPU || ty == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                    gpu_seen++ == gpu_idx) dev = d;
            } else if (ty == GGML_BACKEND_DEVICE_TYPE_CPU) dev = d;
        }
        if (!dev)
            for (int i = 0; i < n_dev && !dev; i++) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) dev = d;
            }
                if (want_gpu && gpu_explicit && (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU)) {
            fprintf(stderr, "[device] GPU %d not found (run --list-devices)\n", gpu_idx);
            delete m; return nullptr;
        }
if (!dev) { fprintf(stderr, "[gsv_encp] no usable backend device\n"); delete m; return nullptr; }
        if (cfg.verbose) printf("[gsv_encp] device: %s\n", ggml_backend_dev_name(dev));
    }
    s.backend = ggml_backend_dev_init(dev, nullptr);
    if (!s.backend) { fprintf(stderr, "[gsv_encp] backend init failed\n"); delete m; return nullptr; }
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && cfg.n_threads > 0)
        ggml_backend_cpu_set_n_threads(s.backend, cfg.n_threads);
    s.s_back = s.backend;

    gguf_init_params gip = {  true, &s.wctx };
    s.gf = gguf_init_from_file(gguf_path.c_str(), gip);
    if (!s.gf) { fprintf(stderr, "[gsv_encp] failed to open %s\n", gguf_path.c_str()); delete m; return nullptr; }

    ggml_context * slice = nullptr;
    s.wbuf = gsv_alloc_prefix_tensors(s.wctx, s.backend, { "enc_p." }, &slice);
    if (s.wbuf) { ggml_free(s.wctx); s.wctx = slice; }
    if (!s.wbuf) { fprintf(stderr, "[gsv_encp] weight buffer alloc failed\n"); delete m; return nullptr; }
    {
        FILE * fp = fopen(gguf_path.c_str(), "rb");
        if (!fp) { fprintf(stderr, "[gsv_encp] reopen failed\n"); delete m; return nullptr; }
        const size_t data_off = gguf_get_data_offset(s.gf);
        const int64_t n_tensors = gguf_get_n_tensors(s.gf);
        for (int64_t ti = 0; ti < n_tensors; ti++) {
            const char * tname = gguf_get_tensor_name(s.gf, ti);
            if (strncmp(tname, "enc_p.", 6) != 0) continue;
            ggml_tensor * tt = ggml_get_tensor(s.wctx, tname);
            if (!tt) continue;
            const size_t nbytes = ggml_nbytes(tt);
            std::vector<char> buf(nbytes);
            if (fseek(fp, (long)(data_off + gguf_get_tensor_offset(s.gf, ti)), SEEK_SET) != 0 ||
                fread(buf.data(), 1, nbytes, fp) != nbytes) {
                fprintf(stderr, "[gsv_encp] read tensor %s failed\n", tname);
                fclose(fp); delete m; return nullptr;
            }
            ggml_backend_tensor_set(tt, buf.data(), 0, nbytes);
        }
        fclose(fp);
    }
    if (cfg.verbose) printf("[gsv_encp] loaded %s\n", gguf_path.c_str());
    return m;
}

bool gsv_encp::encode(const float * y, int T, const int32_t * text, int n_text,
                      const float * ge, std::vector<float> & out_m, std::vector<float> & out_logs,
                      std::vector<float> * out_y, float speed) {
    impl & s = *p;
    if (T <= 0 || n_text <= 0) { fprintf(stderr, "[gsv_encp] bad T/NT\n"); return false; }
    if (T != s.T || n_text != s.NT) {
        if (s.galloc) { ggml_gallocr_free(s.galloc); s.galloc = nullptr; }
        if (s.gctx) { ggml_free(s.gctx); s.gctx = nullptr; }
        s.g = nullptr; s.t_y = s.t_text = s.t_ge = s.t_m = s.t_logs = s.t_ym = nullptr;
        s.build_graph(T, n_text);
        if (!s.g) { fprintf(stderr, "[gsv_encp] build_graph failed\n"); return false; }
        if (s.verbose) printf("[gsv_encp] graph rebuilt for T=%d NT=%d\n", T, n_text);
    }

    {
        std::vector<float> yt((size_t) 768 * T);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 768; c++)
                yt[(size_t) t * 768 + c] = y[(size_t) c * T + t];
        ggml_backend_tensor_set(s.t_y, yt.data(), 0, (size_t) 768 * T * 4);
    }
    ggml_backend_tensor_set(s.t_text, text, 0, (size_t) n_text * 4);
    ggml_backend_tensor_set(s.t_ge, ge, 0, (size_t) 512 * 4);

    {
        std::vector<float> zbuf;
        for (ggml_tensor * z = ggml_get_first_tensor(s.gctx); z; z = ggml_get_next_tensor(s.gctx, z)) {
            if (strncmp(z->name, "zero_", 5) != 0 || !z->buffer) continue;
            zbuf.assign(ggml_nelements(z), 0.0f);
            ggml_backend_tensor_set(z, zbuf.data(), 0, zbuf.size() * 4);
        }
    }
    ggml_backend_graph_compute(s.backend, s.g);
    if (getenv("GSV_ENCP_DEBUG")) {

        const char * dbg_names[] = { "dbg_y0", "dbg_stage_ssl", "dbg_stage_temb", "dbg_stage_text",
                                     "dbg_stage_mrte", "dbg_stage_enc2", "dbg_stage_stats",
                                     "dbg_ssl_attn0", "dbg_ssl_attn1", "dbg_ssl_attn2" };
        for (const char * nm : dbg_names) {
            ggml_tensor * t = ggml_get_tensor(s.gctx, nm);
            if (!t) continue;
            std::vector<float> buf(ggml_nelements(t));
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * 4);
            std::string fn = std::string("tests/golden/_mine_") + nm + ".bin";
            FILE * fp = fopen(fn.c_str(), "wb");
            if (fp) { fwrite(buf.data(), 4, buf.size(), fp); fclose(fp); }
        }
    }
    out_m.assign((size_t) 192 * T, 0.0f);
    out_logs.assign((size_t) 192 * T, 0.0f);

    {
        std::vector<float> tmp((size_t) 192 * T);
        ggml_backend_tensor_get(s.t_m, tmp.data(), 0, tmp.size() * 4);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 192; c++)
                out_m[(size_t) c * T + t] = tmp[(size_t) t * 192 + c];
        ggml_backend_tensor_get(s.t_logs, tmp.data(), 0, tmp.size() * 4);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 192; c++)
                out_logs[(size_t) c * T + t] = tmp[(size_t) t * 192 + c];
        if (out_y) {
            out_y->assign((size_t) 192 * T, 0.0f);
            ggml_backend_tensor_get(s.t_ym, tmp.data(), 0, tmp.size() * 4);
            for (int t = 0; t < T; t++)
                for (int c = 0; c < 192; c++)
                    (*out_y)[(size_t) c * T + t] = tmp[(size_t) t * 192 + c];
        }
    }

    if (speed > 0.0f && std::fabs(speed - 1.0f) > 1e-6f) {
        const int Tn = (int) ((float) T / speed) + 1;
        if (Tn > 0 && Tn != T) {
            auto interp = [&](std::vector<float> & v) {
                std::vector<float> outv((size_t) 192 * Tn);
                const double scale = (double) T / (double) Tn;
                for (int t = 0; t < Tn; t++) {
                    double src = (t + 0.5) * scale - 0.5;
                    if (src < 0) src = 0;
                    if (src > T - 1) src = T - 1;
                    const int i0 = (int) std::floor(src);
                    const int i1 = std::min(i0 + 1, T - 1);
                    const float w = (float) (src - i0);
                    for (int c = 0; c < 192; c++)
                        outv[(size_t) c * Tn + t] =
                            (1.0f - w) * v[(size_t) c * T + i0] + w * v[(size_t) c * T + i1];
                }
                v.swap(outv);
            };
            interp(out_m);
            interp(out_logs);
            if (out_y) interp(*out_y);
        }
    }
    return true;
}
