#include "gsv_dit.h"
#include "gsv_device.h"
#include "gsv_sampler.h"
#include "gsv_progress.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const int   DIM   = 1024;
static const int   DEPTH = 22;
static const int   HEADS = 16;
static const int   DH    = 64;
static const int   MEL   = 100;
static const int   TEXTD = 512;
static const int   FF    = 2048;
static const int   ADLN  = 6144;
static const int   K_CP  = 31;
static const int   G_CP  = 16;
static const int   ICG   = 64;
static const int   OCG   = 64;
static const float NORM_EPS = 1e-6f;
static const float ATTN_SCALE = 0.125f;

struct gsv_dit::impl {
    ggml_context * wctx = nullptr;
    gguf_context  * gf   = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_backend_t backend = nullptr, s_back = nullptr;
    int n_threads = 0;
    bool verbose = false;
    std::vector<float> inv_freq;

    ggml_context * kctx = nullptr;
    ggml_backend_buffer_t kbuf = nullptr;
    ggml_tensor * c_ones = nullptr;
    ggml_tensor * c_eps  = nullptr;

    ggml_context * pctx = nullptr;
    ggml_backend_buffer_t pbuf = nullptr;
    ggml_tensor * p_static = nullptr, * p_neg = nullptr, * p_maskrow = nullptr,
                * p_amask = nullptr, * p_cos = nullptr, * p_sin = nullptr,
                * p_pos = nullptr, * p_ff = nullptr;

    ggml_context * gctx = nullptr;

    ggml_gallocr_t galloc = nullptr;
    ggml_cgraph * cg = nullptr;
    ggml_tensor * c_in_prompt = nullptr, * c_in_mu = nullptr, * c_out = nullptr, * c_out_neg = nullptr;
    struct step_graph {
        ggml_cgraph * g = nullptr;
        ggml_gallocr_t galloc = nullptr;
        ggml_tensor * in_x = nullptr, * in_t = nullptr, * out = nullptr;
    };
    step_graph sp, sn;

    struct db_config {
        int   fn = 0;
        float thr = 0.08f;
        int   warmup = 8;
        int   warmup_interval = 1;
        int   max_cached = -1;
        int   max_cont = -1;
        float max_accum = 0.0f;
        int   ds = 4;
    } dbc;
    struct db_graph {
        ggml_cgraph * g = nullptr;
        ggml_gallocr_t galloc = nullptr;
        ggml_tensor * in_x = nullptr, * in_t = nullptr, * out = nullptr;
    };
    struct db_branch {
        db_graph front, mid, head, head_hit;
        ggml_tensor * fd_t = nullptr;
        int   cached_steps = 0, cont = 0, hits = 0, misses = 0;
        bool  valid = false;
        float acc = 0.0f, last_fd = 0.0f;
    };
    db_branch dbb[2];
    ggml_context * dbctx = nullptr;
    ggml_backend_buffer_t dbbuf = nullptr;
    ggml_tensor * db_x_front[2] = {};
    ggml_tensor * db_x_mid[2] = {};
    ggml_tensor * db_r_prev[2] = {};
    ggml_tensor * db_r_cur[2] = {};
    ggml_tensor * db_mr_prev[2] = {};
    int db_T = 0;
    int db_ds = 1;
    int db_step = 0;
    int db_total_steps = 0;
    bool db_prof = false;
    bool force_rebuild = false;

    int T = 0, x_lens = 0, prompt_T = 0;
    bool debug = false;
    bool mark_on = false;
    std::vector<float> cos_host, sin_host;

    std::string attn_dir;
    std::vector<int>   attn_layers, attn_heads;
    std::vector<float> attn_ts;
    bool attn_env_done = false;
    bool attn_summary = false;
    bool attn_sum_hdr = false, attn_prof_hdr = false;
    int  attn_block = 32;
    bool cur_neg = false;
    struct attn_probe { std::string name; ggml_tensor * t; };
    std::vector<attn_probe> attn_pr[2];
    void attn_parse_env();
    bool attn_want(const std::vector<int> & v, int x) const { return v.empty() || std::find(v.begin(), v.end(), x) != v.end(); }
    void attn_flush(int branch, float t);
    void attn_write_summary(int branch, float t, const std::string & name,
                            const std::vector<float> & a, int Tk, int Tq);

    gsv_dit_alg alg;

    void mark(ggml_tensor * t, const char * n) {
        if (!debug || !mark_on) return;
        ggml_set_output(t);
        ggml_set_name(t, n);
    }

    static ggml_tensor * mm(ggml_context * c, ggml_tensor * a, ggml_tensor * b, const char * tag) {
        if (!(a->ne[0] == b->ne[0] && b->ne[2] % a->ne[2] == 0 && b->ne[3] % a->ne[3] == 0)) {
            printf("[dit mm FAIL] %s: a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld]\n", tag,
                   (long long) a->ne[0], (long long) a->ne[1], (long long) a->ne[2], (long long) a->ne[3],
                   (long long) b->ne[0], (long long) b->ne[1], (long long) b->ne[2], (long long) b->ne[3]);
            fflush(stdout);
        }
        return ggml_mul_mat(c, a, b);
    }

    ggml_tensor * need(const char * n) const {
        ggml_tensor * t = ggml_get_tensor(wctx, n);
        if (!t) { fprintf(stderr, "[gsv_dit] missing %s\n", n); abort(); }
        return t;
    }

    static ggml_tensor * lin(ggml_context * c, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
        ggml_tensor * y = mm(c, w, x, "L98");
        return b ? ggml_add(c, y, b) : y;
    }

    static ggml_tensor * to_a(ggml_context * c, ggml_tensor * t) { return ggml_cont(c, ggml_permute(c, t, 1, 0, 2, 3)); }
    static ggml_tensor * to_b(ggml_context * c, ggml_tensor * t) { return ggml_cont(c, ggml_permute(c, t, 1, 0, 2, 3)); }
    static ggml_tensor * mish(ggml_context * c, ggml_tensor * x) {
        return ggml_mul(c, x, ggml_tanh(c, ggml_softplus(c, x)));
    }

    static ggml_tensor * modulate(ggml_context * c, ggml_tensor * x, ggml_tensor * scale,
                                  ggml_tensor * shift, ggml_tensor * ones) {
        return ggml_add(c, ggml_mul(c, x, ggml_add(c, scale, ones)), shift);
    }

    static ggml_tensor * modulate_ln(ggml_context * c, ggml_tensor * x, ggml_tensor * scale,
                                     ggml_tensor * shift, ggml_tensor * ones) {
        ggml_tensor * w  = ggml_add(c, scale, ones);
        ggml_tensor * wb = ggml_concat(c, w, shift, 0);
        return ggml_layernorm_affine(c, x, nullptr, nullptr, wb, NORM_EPS);
    }

    static ggml_tensor * rope64(ggml_context * c, ggml_tensor * q, ggml_tensor * pos,
                                ggml_tensor * ff, int Tt) {

        ggml_tensor * v = ggml_view_3d(c, q, 64, 1, Tt, q->nb[1], q->nb[1], 0);
        ggml_tensor * r = ggml_rope_ext(c, v, pos, ff, 64, GGML_ROPE_TYPE_NORMAL, 0,
                                        10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_reshape_2d(c, r, 64, Tt);
    }

    ggml_tensor * conv_pos(ggml_context * c, ggml_tensor * x, const char * wname,
                           const char * bname, int Tt, int act = 0) {
        ggml_tensor * w = need(wname);
        ggml_tensor * xt = to_a(c, x);
        ggml_tensor * y = nullptr;
        for (int g = 0; g < G_CP; g++) {
            const size_t g_off = (size_t) g * w->nb[2];
            ggml_tensor * geom_g = ggml_view_3d(c, w, K_CP, ICG, 1, w->nb[1], w->nb[2], g_off);
            ggml_tensor * x_g = ggml_view_2d(c, xt, Tt, ICG, xt->nb[1], (size_t) g * ICG * xt->nb[1]);
            ggml_tensor * im = ggml_im2col_fast_1d(c, geom_g, x_g, 1, K_CP / 2, 1, GGML_TYPE_F32, 1);
            ggml_tensor * wg = ggml_reshape_2d(c,
                    ggml_view_3d(c, w, ICG * K_CP, OCG, 1, w->nb[1], w->nb[2], g_off),
                    ICG * K_CP, OCG);
            ggml_tensor * hg = mm(c, wg, im, "conv_pos_g");
            y = y ? ggml_concat(c, y, hg, 0) : hg;
        }
        return act ? ggml_add_act(c, y, need(bname), act)
                   : ggml_add(c, y, need(bname));
    }

    ggml_tensor * grn(ggml_context * c, ggml_tensor * x, int bi) {
        char nm[160];
        ggml_tensor * t_ = to_a(c, ggml_sqr(c, x));
        ggml_tensor * gx = ggml_sqrt(c, ggml_sum_rows(c, t_));

        ggml_tensor * mean = ggml_scale(c, ggml_sum(c, gx), 1.0f / (float) DIM);
        ggml_tensor * nx = ggml_div(c, gx, ggml_add(c, mean, c_eps));
        ggml_tensor * g = ggml_mul(c, x, ggml_reshape_2d(c, nx, DIM, 1));
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.grn.gamma", bi);
        ggml_tensor * gamma = need(nm);
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.grn.beta", bi);
        ggml_tensor * beta = need(nm);
        return ggml_add(c, ggml_add(c, ggml_mul(c, g, gamma), beta), x);
    }

    ggml_tensor * convnext_block(ggml_context * c, ggml_tensor * x, int bi, int Tt) {
        char nm[160];
        ggml_tensor * res = x;
        ggml_tensor * xt = to_a(c, x);
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.dwconv.weight", bi);
        ggml_tensor * w = need(nm);
        ggml_tensor * z = ggml_scale(c, ggml_cont(c, ggml_view_2d(c, xt, 3, TEXTD, xt->nb[1], 0)), 0.0f);
        ggml_tensor * xp = ggml_concat(c, ggml_concat(c, z, xt, 0), z, 0);
        ggml_tensor * y = nullptr;
        for (int kw = 0; kw < 7; kw++) {
            ggml_tensor * xw = ggml_view_2d(c, xp, Tt, TEXTD, xp->nb[1], (size_t) kw * 4);
            ggml_tensor * wc = ggml_reshape_2d(c, ggml_view_1d(c, w, TEXTD, (size_t) kw * TEXTD * 4), 1, TEXTD);
            ggml_tensor * term = ggml_mul(c, xw, wc);
            y = y ? ggml_add(c, y, term) : term;
        }
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.dwconv.bias", bi);
        y = ggml_add(c, y, ggml_reshape_2d(c, need(nm), 1, TEXTD));
        x = to_b(c, y);
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.norm.weight", bi);
        ggml_tensor * nw = need(nm);
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.norm.bias", bi);
        x = ggml_add(c, ggml_mul(c, ggml_norm(c, x, NORM_EPS), nw), need(nm));
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.pwconv1.weight", bi);
        ggml_tensor * pw1 = need(nm);
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.pwconv1.bias", bi);
        ggml_tensor * h = lin(c, pw1, need(nm), x);
        h = ggml_gelu_erf(c, h);
        h = grn(c, h, bi);
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.pwconv2.weight", bi);
        ggml_tensor * pw2 = need(nm);
        snprintf(nm, sizeof(nm), "dit.text_embed.text_blocks.%d.pwconv2.bias", bi);
        h = lin(c, pw2, need(nm), h);
        return ggml_add(c, res, h);
    }

    ggml_tensor * time_embed(ggml_context * c, ggml_tensor * t_sin) {
        ggml_tensor * h = lin(c, need("dit.time_embed.time_mlp.0.weight"),
                                 need("dit.time_embed.time_mlp.0.bias"), t_sin);
        h = ggml_silu(c, h);
        return lin(c, need("dit.time_embed.time_mlp.2.weight"),
                      need("dit.time_embed.time_mlp.2.bias"), h);
    }

    ggml_tensor * attention(ggml_context * c, ggml_tensor * x, int li,
                            ggml_tensor * amask, ggml_tensor * pos, ggml_tensor * ff, int Tt) {
        char nm[160];
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn.to_q.weight", li);
        ggml_tensor * wq = need(nm);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn.to_q.bias", li);
        ggml_tensor * bq = need(nm);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn.to_k.weight", li);
        ggml_tensor * wk = need(nm);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn.to_k.bias", li);
        ggml_tensor * bk = need(nm);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn.to_v.weight", li);
        ggml_tensor * wv = need(nm);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn.to_v.bias", li);
        ggml_tensor * bv = need(nm);
        ggml_tensor * cat = nullptr;
        static const bool attn_legacy = getenv("GSV_DIT_ATTN_LEGACY") != nullptr;
        if (attn_legacy) {

            for (int h = 0; h < HEADS; h++) {
                const size_t wo = (size_t) h * DH * wq->nb[1];
                ggml_tensor * qh = lin(c, ggml_view_2d(c, wq, DIM, DH, wq->nb[1], wo),
                                          ggml_view_1d(c, bq, DH, (size_t) h * DH * 4), x);
                ggml_tensor * kh = lin(c, ggml_view_2d(c, wk, DIM, DH, wk->nb[1], wo),
                                          ggml_view_1d(c, bk, DH, (size_t) h * DH * 4), x);
                ggml_tensor * vh = lin(c, ggml_view_2d(c, wv, DIM, DH, wv->nb[1], wo),
                                          ggml_view_1d(c, bv, DH, (size_t) h * DH * 4), x);
                if (h == 0) {
                    if (li == 0 && mark_on) { mark(qh, "dbg_q0_raw"); }
                    qh = rope64(c, qh, pos, ff, Tt);
                    kh = rope64(c, kh, pos, ff, Tt);
                    if (li == 0 && mark_on) { mark(qh, "dbg_q0_roped"); mark(kh, "dbg_k0_roped"); }
                }
                ggml_tensor * vT = ggml_cont(c, ggml_permute(c, vh, 1, 0, 2, 3));
                ggml_tensor * sc = mm(c, kh, qh, "L234");
                ggml_tensor * pm = ggml_soft_max_ext(c, sc, amask, ATTN_SCALE, 0.0f);
                if (!attn_dir.empty() && attn_want(attn_layers, li) && attn_want(attn_heads, h)) {
                    char an[48];
                    snprintf(an, sizeof(an), "l%02d_h%02d", li, h);
                    ggml_set_output(pm);
                    attn_pr[cur_neg ? 1 : 0].push_back({ an, pm });
                }
                ggml_tensor * oh = mm(c, vT, pm, "L236");
                cat = cat ? ggml_concat(c, cat, oh, 0) : oh;
            }
        } else {

            ggml_tensor * q = lin(c, wq, bq, x);
            ggml_tensor * k = lin(c, wk, bk, x);
            ggml_tensor * v = lin(c, wv, bv, x);
            ggml_tensor * q0 = ggml_cont(c, ggml_view_2d(c, q, DH, Tt, q->nb[1], 0));
            ggml_tensor * k0 = ggml_cont(c, ggml_view_2d(c, k, DH, Tt, k->nb[1], 0));
            if (li == 0 && mark_on) { mark(q0, "dbg_q0_raw"); }
            ggml_tensor * q0r = rope64(c, q0, pos, ff, Tt);
            ggml_tensor * k0r = rope64(c, k0, pos, ff, Tt);
            if (li == 0 && mark_on) { mark(q0r, "dbg_q0_roped"); mark(k0r, "dbg_k0_roped"); }
            ggml_tensor * qf = ggml_concat(c, q0r,
                    ggml_cont(c, ggml_view_2d(c, q, DIM - DH, Tt, q->nb[1], (size_t) DH * 4)), 0);
            ggml_tensor * kf = ggml_concat(c, k0r,
                    ggml_cont(c, ggml_view_2d(c, k, DIM - DH, Tt, k->nb[1], (size_t) DH * 4)), 0);
            auto fa_view = [&](ggml_tensor * t) {
                return ggml_view_4d(c, t, DH, Tt, HEADS, 1, (size_t) DIM * 4, (size_t) DH * 4, 0, 0);
            };
            ggml_tensor * o = ggml_flash_attn_ext(c, fa_view(qf), fa_view(kf), fa_view(v),
                                                  ggml_reshape_4d(c, amask, Tt, Tt, 1, 1),
                                                  ATTN_SCALE, 0.0f, 0.0f);
            cat = ggml_reshape_2d(c, ggml_reshape_4d(c, o, DIM, Tt, 1, 1), DIM, Tt);
        }
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn.to_out.0.weight", li);
        ggml_tensor * wo2 = need(nm);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn.to_out.0.bias", li);

        return ggml_mul(c, lin(c, wo2, need(nm), cat), p_maskrow);
    }

    ggml_tensor * ffn(ggml_context * c, ggml_tensor * x, int li) {
        char nm[160];
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.ff.ff.0.0.weight", li);
        ggml_tensor * w0 = need(nm);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.ff.ff.0.0.bias", li);
        ggml_tensor * h = lin(c, w0, need(nm), x);
        h = ggml_gelu(c, h);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.ff.ff.2.weight", li);
        ggml_tensor * w2 = need(nm);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.ff.ff.2.bias", li);
        return lin(c, w2, need(nm), h);
    }

    ggml_tensor * dit_block(ggml_context * c, ggml_tensor * x, ggml_tensor * t_emb, int li,
                            ggml_tensor * amask, ggml_tensor * pos, ggml_tensor * ff, int Tt) {
        char nm[160];
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn_norm.linear.weight", li);
        ggml_tensor * wa = need(nm);
        snprintf(nm, sizeof(nm), "dit.transformer_blocks.%d.attn_norm.linear.bias", li);
        ggml_tensor * emb = lin(c, wa, need(nm), ggml_silu(c, t_emb));

        ggml_tensor * m[6];
        for (int i = 0; i < 6; i++)
            m[i] = ggml_view_2d(c, emb, DIM, 1, emb->nb[1], (size_t) i * DIM * 4);
        ggml_tensor * xn = modulate_ln(c, x, m[1], m[0], c_ones);
        if (li == 0 && mark_on) { mark(xn, "dbg_b0_norm"); mark(m[1], "dbg_b0_scale_msa"); mark(m[0], "dbg_b0_shift_msa");
                       mark(m[2], "dbg_b0_gate_msa"); mark(m[3], "dbg_b0_shift_mlp");
                       mark(m[4], "dbg_b0_scale_mlp"); mark(m[5], "dbg_b0_gate_mlp"); }
        ggml_tensor * a = attention(c, xn, li, amask, pos, ff, Tt);
        if (li == 0 && mark_on) { mark(a, "dbg_b0_attn"); }
        x = ggml_add(c, x, ggml_mul(c, a, m[2]));
        ggml_tensor * xn2 = modulate_ln(c, x, m[4], m[3], c_ones);
        ggml_tensor * f = ffn(c, xn2, li);
        if (li == 0 && mark_on) { mark(f, "dbg_b0_ff"); }
        ggml_tensor * bo = ggml_add(c, x, ggml_mul(c, f, m[5]));
        if (li == 0)  { mark(bo, "dbg_b0_out"); }
        if (li == 21) { mark(bo, "dbg_b21_out"); }
        return bo;
    }

    bool make_persistents();
    void free_graphs();
    bool build_prepare();
    ggml_tensor * build_trunk(ggml_context * c, ggml_tensor * x_in, bool negative, int Tt);
    ggml_tensor * build_blocks(ggml_context * c, ggml_tensor * x, ggml_tensor * t_emb, int l0, int l1, int Tt);
    ggml_tensor * build_head(ggml_context * c, ggml_tensor * x, ggml_tensor * t_emb, bool negative);
    void build_step(step_graph & sg, bool negative);
    bool run_step(step_graph & sg, const float * x_mel, float t, float * vel);

    bool db_ensure();
    void db_release();
    void db_reset_state();
    bool run_step_cached(int bi, const float * x_mel, float t, float * vel);
    bool db_in_warmup() const;
};

void gsv_dit::impl::free_graphs() {
    db_release();
    if (galloc) { ggml_gallocr_free(galloc); galloc = nullptr; }
    for (step_graph * sg : { &sp, &sn }) {
        if (sg->galloc) { ggml_gallocr_free(sg->galloc); sg->galloc = nullptr; }
    }
    if (gctx)   { ggml_free(gctx); gctx = nullptr; }
    cg = nullptr; c_in_prompt = c_in_mu = c_out = c_out_neg = nullptr;
    sp = step_graph(); sn = step_graph();
}

bool gsv_dit::impl::make_persistents() {
    impl * s = this;
    const int T = s->T, x_lens = s->x_lens;
    if (s->pctx) {
        ggml_backend_buffer_free(s->pbuf); s->pbuf = nullptr;
        ggml_free(s->pctx); s->pctx = nullptr;
    }
    ggml_init_params pip = { ggml_tensor_overhead() * 32, NULL, true };
    s->pctx = ggml_init(pip);
    ggml_context * p = s->pctx;
    s->p_static  = ggml_new_tensor_2d(p, GGML_TYPE_F32, DIM, T);
    s->p_neg     = ggml_new_tensor_2d(p, GGML_TYPE_F32, DIM, T);
    s->p_maskrow = ggml_new_tensor_2d(p, GGML_TYPE_F32, 1, T);
    s->p_amask   = ggml_new_tensor_2d(p, GGML_TYPE_F16, T, T);
    s->p_cos     = ggml_new_tensor_2d(p, GGML_TYPE_F32, 32, T);
    s->p_sin     = ggml_new_tensor_2d(p, GGML_TYPE_F32, 32, T);
    s->p_pos     = ggml_new_tensor_1d(p, GGML_TYPE_I32, T);
    s->p_ff      = ggml_new_tensor_1d(p, GGML_TYPE_F32, 32);
    s->pbuf = ggml_backend_alloc_ctx_tensors(s->pctx, s->backend);
    if (!s->pbuf) { fprintf(stderr, "[gsv_dit] persistent buffer alloc failed\n"); return false; }

    std::vector<float> maskrow((size_t) T);
    for (int t = 0; t < T; t++) maskrow[t] = (t < x_lens) ? 1.0f : 0.0f;
    ggml_backend_tensor_set(s->p_maskrow, maskrow.data(), 0, maskrow.size() * 4);

    std::vector<ggml_fp16_t> am((size_t) T * T);
    const ggml_fp16_t f_keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t f_mask = ggml_fp32_to_fp16(-1e30f);
    for (int q = 0; q < T; q++)
        for (int k = 0; k < T; k++)
            am[(size_t) k + (size_t) T * q] = (k < x_lens) ? f_keep : f_mask;
    ggml_backend_tensor_set(s->p_amask, am.data(), 0, am.size() * 2);

    ggml_backend_tensor_set(s->p_cos, s->cos_host.data(), 0, s->cos_host.size() * 4);
    ggml_backend_tensor_set(s->p_sin, s->sin_host.data(), 0, s->sin_host.size() * 4);

    std::vector<int32_t> pos((size_t) T);
    for (int t = 0; t < T; t++) pos[(size_t) t] = t;
    ggml_backend_tensor_set(s->p_pos, pos.data(), 0, pos.size() * 4);
    std::vector<float> ff((size_t) s->inv_freq.size());
    for (size_t i = 0; i < ff.size(); i++)
        ff[i] = powf(10000.0f, -2.0f * (float) i / 64.0f) / s->inv_freq[i];
    ggml_backend_tensor_set(s->p_ff, ff.data(), 0, ff.size() * 4);
    return true;
}

bool gsv_dit::impl::build_prepare() {
    if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] build_prepare\n"); fflush(stdout); }
    free_graphs();

    ggml_init_params ip = { ggml_tensor_overhead() * 65536, NULL, true };
    gctx = ggml_init(ip);
    ggml_context * c = gctx;

    c_in_prompt = ggml_new_tensor_2d(c, GGML_TYPE_F32, T, MEL);
    ggml_set_input(c_in_prompt); ggml_set_name(c_in_prompt, "c_prompt_x");
    c_in_mu = ggml_new_tensor_2d(c, GGML_TYPE_F32, T, TEXTD);
    ggml_set_input(c_in_mu); ggml_set_name(c_in_mu, "c_mu");

    ggml_tensor * tx = to_b(c, c_in_mu);
    ggml_tensor * cis = need("dit.text_embed.freqs_cis");
    tx = ggml_add(c, tx, ggml_view_2d(c, cis, TEXTD, T, (size_t) TEXTD * 4, 0));
    if (debug) { ggml_set_output(tx); ggml_set_name(tx, "dbg_te_pos"); }
    for (int i = 0; i < 4; i++) {
        if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] convnext %d\n", i); fflush(stdout); }
        tx = convnext_block(c, tx, i, T);
        if (debug && i < 3) { char tn[32]; snprintf(tn, sizeof(tn), "dbg_te_cn%d", i); ggml_set_output(tx); ggml_set_name(tx, tn); }
    }
    if (debug) { ggml_set_output(tx); ggml_set_name(tx, "dbg_text_embed"); }

    ggml_tensor * cond = to_b(c, c_in_prompt);
    ggml_tensor * zcat = ggml_concat(c, ggml_scale(c, cond, 0.0f), tx, 0);
    ggml_tensor * cat  = ggml_concat(c, cond, tx, 0);
    ggml_tensor * wp = need("dit.input_embed.proj.weight_ctx");
    ggml_tensor * pb = need("dit.input_embed.proj.bias");
    c_out     = ggml_add(c, mm(c, wp, cat, "cache_cond"),  pb);
    c_out_neg = ggml_add(c, mm(c, wp, zcat, "cache_neg"), pb);
    ggml_set_output(c_out);     ggml_set_name(c_out, "condition");
    ggml_set_output(c_out_neg); ggml_set_name(c_out_neg, "negative_condition");

    cg = ggml_new_graph_custom(c, 4096, false);
    ggml_build_forward_expand(cg, c_out);
    ggml_build_forward_expand(cg, c_out_neg);
    if (!galloc) galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(s_back));
    if (!ggml_gallocr_alloc_graph(galloc, cg)) {
        fprintf(stderr, "[gsv_dit] cache graph alloc failed (T=%d)\n", T);
        return false;
    }
    if (verbose) printf("[gsv_dit] cache graph built: T=%d x_lens=%d\n", T, x_lens);
    return true;
}

ggml_tensor * gsv_dit::impl::build_trunk(ggml_context * c, ggml_tensor * x_in, bool negative, int Tt) {
    ggml_tensor * xb = to_b(c, x_in);
    ggml_tensor * x = ggml_add(c, mm(c, need("dit.input_embed.proj.weight_mel"), xb, "L392"),
                                  negative ? p_neg : p_static);
    mark(x, "dbg_x_lin");
    ggml_tensor * xm = ggml_mul(c, x, p_maskrow);
    ggml_tensor * cp = conv_pos(c, xm, "dit.input_embed.conv_pos_embed.conv1d.0.weight",
                                "dit.input_embed.conv_pos_embed.conv1d.0.bias", Tt, GGML_ACT_MISH);
    cp = conv_pos(c, cp, "dit.input_embed.conv_pos_embed.conv1d.2.weight",
                  "dit.input_embed.conv_pos_embed.conv1d.2.bias", Tt, GGML_ACT_MISH);
    cp = ggml_mul(c, cp, p_maskrow);
    mark(cp, "dbg_convpos");
    x = ggml_add(c, x, cp);
    mark(x, "dbg_trunk_in");
    return x;
}

ggml_tensor * gsv_dit::impl::build_blocks(ggml_context * c, ggml_tensor * x, ggml_tensor * t_emb,
                                          int l0, int l1, int Tt) {
    for (int li = l0; li < l1; li++) {
        if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] block %d\n", li); fflush(stdout); }
        x = dit_block(c, x, t_emb, li, p_amask, p_pos, p_ff, Tt);
    }
    return x;
}

ggml_tensor * gsv_dit::impl::build_head(ggml_context * c, ggml_tensor * x, ggml_tensor * t_emb, bool negative) {
    ggml_tensor * emb2 = lin(c, need("dit.norm_out.linear.weight"), need("dit.norm_out.linear.bias"),
                                ggml_silu(c, t_emb));
    ggml_tensor * scale = ggml_view_2d(c, emb2, DIM, 1, emb2->nb[1], 0);
    ggml_tensor * shift = ggml_view_2d(c, emb2, DIM, 1, emb2->nb[1], (size_t) DIM * 4);
    x = modulate_ln(c, x, scale, shift, c_ones);
    mark(x, "dbg_norm_out");
    ggml_tensor * out = lin(c, need("dit.proj_out.weight"), need("dit.proj_out.bias"), x);
    ggml_tensor * out_t = to_a(c, out);
    ggml_set_output(out_t); ggml_set_name(out_t, negative ? "vel_neg" : "vel");
    return out_t;
}

void gsv_dit::impl::build_step(step_graph & sg, bool negative) {
    if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] build_step neg=%d\n", (int) negative); fflush(stdout); }
    attn_parse_env();
    cur_neg = negative;
    attn_pr[negative ? 1 : 0].clear();
    ggml_context * c = gctx;
    ggml_tensor * x_in = ggml_new_tensor_2d(c, GGML_TYPE_F32, T, MEL);
    ggml_set_input(x_in); ggml_set_name(x_in, negative ? "in_x_neg" : "in_x");
    ggml_tensor * t_in = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
    ggml_set_input(t_in); ggml_set_name(t_in, "in_t");

    ggml_tensor * x = build_trunk(c, x_in, negative, T);
    ggml_tensor * t_emb = time_embed(c, t_in);
    x = build_blocks(c, x, t_emb, 0, DEPTH, T);
    ggml_tensor * out_t = build_head(c, x, t_emb, negative);

    sg.g = ggml_new_graph_custom(c, 65536, false);
    if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] graph created\n"); fflush(stdout); }
    ggml_build_forward_expand(sg.g, out_t);
    if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] expand ok, nodes=%d\n", (int) ggml_graph_n_nodes(sg.g)); fflush(stdout); }
    sg.in_x = x_in; sg.in_t = t_in; sg.out = out_t;
    if (!sg.galloc) sg.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(s_back));
    if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] galloc begin\n"); fflush(stdout); }
    if (!ggml_gallocr_alloc_graph(sg.galloc, sg.g)) {
        fprintf(stderr, "[gsv_dit] step graph alloc failed (T=%d)\n", T);
        sg.g = nullptr;
        return;
    }
    if (verbose) printf("[gsv_dit] step graph built (%s): T=%d, nodes=%d\n",
                        negative ? "neg" : "pos", T, (int) ggml_graph_n_nodes(sg.g));
}

gsv_dit::gsv_dit() : p(new impl) {}
gsv_dit::~gsv_dit() {
    impl & s = *p;
    s.free_graphs();
    if (s.pctx) { ggml_backend_buffer_free(s.pbuf); ggml_free(s.pctx); }
    if (s.kbuf) ggml_backend_buffer_free(s.kbuf);
    if (s.kctx) ggml_free(s.kctx);
    if (s.backend) ggml_backend_free(s.backend);
    if (s.wbuf) ggml_backend_buffer_free(s.wbuf);
    if (s.gf) gguf_free(s.gf);
    if (s.wctx) ggml_free(s.wctx);
    delete p;
}

int gsv_dit::mel_dim() const { return MEL; }
int gsv_dit::dim()     const { return DIM; }
int gsv_dit::depth()   const { return DEPTH; }
int gsv_dit::cur_T() const { return p->T; }
int gsv_dit::cur_prompt_T() const { return p->prompt_T; }

gsv_dit * gsv_dit::load(const std::string & gguf_path, const gsv_dit_cfg & cfg) {
    gsv_dit * m = new gsv_dit();
    impl & s = *m->p;
    s.n_threads = cfg.n_threads;
    s.verbose = cfg.verbose;
    s.debug = getenv("GSV_DIT_DEBUG") != nullptr;
    s.dbc.fn              = cfg.dbcache_fn;
    s.dbc.thr             = cfg.dbcache_threshold;
    s.dbc.warmup          = cfg.dbcache_warmup;
    s.dbc.warmup_interval = cfg.dbcache_warmup_interval;
    s.dbc.max_cached      = cfg.dbcache_max_cached;
    s.dbc.max_cont        = cfg.dbcache_max_cont;
    s.dbc.max_accum       = cfg.dbcache_max_accum;
    s.dbc.ds              = cfg.dbcache_downsample >= 1 ? cfg.dbcache_downsample : 1;
    s.alg.uncond_reuse    = (cfg.alg_uncond_reuse < 0 || cfg.alg_uncond_reuse > 2) ? 0 : cfg.alg_uncond_reuse;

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
if (!dev) { fprintf(stderr, "[gsv_dit] no usable backend device\n"); delete m; return nullptr; }
        if (cfg.verbose) printf("[gsv_dit] device: %s\n", ggml_backend_dev_name(dev));
    }
    s.backend = ggml_backend_dev_init(dev, nullptr);
    if (!s.backend) { fprintf(stderr, "[gsv_dit] backend init failed\n"); delete m; return nullptr; }
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU && cfg.n_threads > 0)
        ggml_backend_cpu_set_n_threads(s.backend, cfg.n_threads);
    s.s_back = s.backend;

    gguf_init_params gip = {  true, &s.wctx };
    s.gf = gguf_init_from_file(gguf_path.c_str(), gip);
    if (!s.gf) { fprintf(stderr, "[gsv_dit] failed to open %s\n", gguf_path.c_str()); delete m; return nullptr; }

    {
        ggml_init_params kip = { ggml_tensor_overhead() * 8, NULL, true };
        s.kctx = ggml_init(kip);
        s.c_ones = ggml_new_tensor_2d(s.kctx, GGML_TYPE_F32, DIM, 1);
        s.c_eps  = ggml_new_tensor_1d(s.kctx, GGML_TYPE_F32, 1);
        s.kbuf = ggml_backend_alloc_ctx_tensors(s.kctx, s.backend);
        if (!s.kbuf) { fprintf(stderr, "[gsv_dit] const buffer alloc failed\n"); delete m; return nullptr; }
    }

    s.wbuf = ggml_backend_alloc_ctx_tensors(s.wctx, s.backend);
    if (!s.wbuf) { fprintf(stderr, "[gsv_dit] weight buffer alloc failed\n"); delete m; return nullptr; }
    {
        FILE * fp = fopen(gguf_path.c_str(), "rb");
        if (!fp) { fprintf(stderr, "[gsv_dit] reopen failed\n"); delete m; return nullptr; }
        const size_t data_off = gguf_get_data_offset(s.gf);
        const int64_t n_tensors = gguf_get_n_tensors(s.gf);
        for (int64_t ti = 0; ti < n_tensors; ti++) {
            const char * tname = gguf_get_tensor_name(s.gf, ti);
            ggml_tensor * tt = ggml_get_tensor(s.wctx, tname);
            if (!tt) continue;
            const size_t nbytes = ggml_nbytes(tt);
            std::vector<char> buf(nbytes);
            if (fseek(fp, (long)(data_off + gguf_get_tensor_offset(s.gf, ti)), SEEK_SET) != 0 ||
                fread(buf.data(), 1, nbytes, fp) != nbytes) {
                fprintf(stderr, "[gsv_dit] read tensor %s failed\n", tname);
                fclose(fp); delete m; return nullptr;
            }
            ggml_backend_tensor_set(tt, buf.data(), 0, nbytes);
        }
        fclose(fp);
    }
    {
        std::vector<float> ones(DIM, 1.0f), eps{ 1e-6f };
        ggml_backend_tensor_set(s.c_ones, ones.data(), 0, DIM * 4);
        ggml_backend_tensor_set(s.c_eps, eps.data(), 0, 4);
        ggml_tensor * inv = ggml_get_tensor(s.wctx, "dit.rotary_embed.inv_freq");
        if (!inv) { fprintf(stderr, "[gsv_dit] missing dit.rotary_embed.inv_freq\n"); delete m; return nullptr; }
        s.inv_freq.resize(inv->ne[0]);
        ggml_backend_tensor_get(inv, s.inv_freq.data(), 0, s.inv_freq.size() * 4);
    }
    {
        struct { const char * n; int64_t n0, n1; } chk[] = {
            { "dit.transformer_blocks.0.attn.to_q.weight", DIM, DIM },
            { "dit.transformer_blocks.0.ff.ff.0.0.weight", DIM, FF },
            { "dit.transformer_blocks.0.attn_norm.linear.weight", DIM, ADLN },
            { "dit.input_embed.proj.weight_mel", MEL, DIM },
            { "dit.input_embed.proj.weight_ctx", MEL + TEXTD, DIM },
            { "dit.input_embed.conv_pos_embed.conv1d.0.weight", (int64_t) ICG * K_CP, OCG },
            { "dit.text_embed.text_blocks.0.dwconv.weight", TEXTD, 7 },
            { "dit.text_embed.freqs_cis", TEXTD, 4096 },
            { "dit.proj_out.weight", DIM, MEL },
        };
        for (auto & e : chk) {
            ggml_tensor * t = ggml_get_tensor(s.wctx, e.n);
            if (!t || t->ne[0] != e.n0 || t->ne[1] != e.n1) {
                fprintf(stderr, "[gsv_dit] shape check failed: %s (ne=[%d,%d,%d,%d], want [%d,%d])\n", e.n,
                        t ? (int) t->ne[0] : -1, t ? (int) t->ne[1] : -1, t ? (int) t->ne[2] : -1,
                        t ? (int) t->ne[3] : -1, (int) e.n0, (int) e.n1);
                delete m; return nullptr;
            }
        }
    }
    if (cfg.verbose) printf("[gsv_dit] loaded %s (dim=%d depth=%d heads=%d, inv_freq %d)\n",
                            gguf_path.c_str(), DIM, DEPTH, HEADS, (int) s.inv_freq.size());
    return m;
}

void gsv_dit::time_sin(float t, float * out256) {
    const int F = 128;
    static float freq[F];
    static bool init = false;
    if (!init) {
        const float e = (float) (log(10000.0) / (double) (F - 1));
        for (int i = 0; i < F; i++) freq[i] = expf(-e * (float) i);
        init = true;
    }
    for (int i = 0; i < F; i++) {
        const float a = 1000.0f * t * freq[i];
        out256[i]     = sinf(a);
        out256[F + i] = cosf(a);
    }
}

bool gsv_dit::prepare(const float * prompt_mel, const float * mu, int T, int x_lens, int P) {
    impl & s = *p;
    if (T <= 0) { fprintf(stderr, "[gsv_dit] bad T=%d\n", T); return false; }
    if (x_lens <= 0 || x_lens > T) x_lens = T;
    if (P <= 0 || P >= T) P = 0;

    if (const char * dd = getenv("GSV_DIT_DUMP")) {
        FILE * f = fopen((std::string(dd) + "/dit_prompt_x.f32").c_str(), "wb");
        if (f) { fwrite(prompt_mel, 4, (size_t) MEL * T, f); fclose(f); }
        f = fopen((std::string(dd) + "/dit_mu.f32").c_str(), "wb");
        if (f) { fwrite(mu, 4, (size_t) TEXTD * T, f); fclose(f); }
        printf("[gsv_dit] dumped prompt_x/mu [%d,%d] to %s\n", T, TEXTD, dd);
    }

    s.cos_host.resize((size_t) 32 * T);
    s.sin_host.resize((size_t) 32 * T);
    for (int n = 0; n < T; n++)
        for (int i = 0; i < 32; i++) {
            const float a = (float) n * s.inv_freq[i];
            s.cos_host[(size_t) i + 32 * (size_t) n] = cosf(a);
            s.sin_host[(size_t) i + 32 * (size_t) n] = sinf(a);
        }

    const bool first = (s.T != T || s.x_lens != x_lens || s.force_rebuild);
    if (first) {
        s.force_rebuild = false;
        s.T = T; s.x_lens = x_lens; s.prompt_T = P;
        if (!s.make_persistents()) return false;
        if (!s.build_prepare()) return false;
    }

    {
        if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] cache compute (early)\n"); }
        ggml_backend_tensor_set(s.c_in_prompt, prompt_mel, 0, (size_t) MEL * T * 4);
        ggml_backend_tensor_set(s.c_in_mu, mu, 0, (size_t) TEXTD * T * 4);
        if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] cache compute (early) go\n"); }
        if (ggml_backend_graph_compute(s.s_back, s.cg) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[gsv_dit] cache graph compute failed\n"); return false;
        }
        ggml_backend_tensor_copy(s.c_out, s.p_static);
        ggml_backend_tensor_copy(s.c_out_neg, s.p_neg);
        if (getenv("GSV_DIT_BUILD_TRACE")) { printf("[bt] cache compute (early) done\n"); }
    }
    if (first) {
        if (s.dbc.fn > 0) {

            if (!s.db_ensure()) return false;
        } else {
            s.mark_on = true;
            s.build_step(s.sp, false);
            s.mark_on = false;
            if (!s.sp.g) return false;
            s.build_step(s.sn, true);
            if (!s.sn.g) return false;
        }
    }

    if (!first) {

        ggml_backend_tensor_set(s.c_in_prompt, prompt_mel, 0, (size_t) MEL * T * 4);
        ggml_backend_tensor_set(s.c_in_mu, mu, 0, (size_t) TEXTD * T * 4);
        const auto t0 = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(s.s_back, s.cg) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[gsv_dit] cache graph compute failed\n"); return false;
        }
        ggml_backend_tensor_copy(s.c_out, s.p_static);
        ggml_backend_tensor_copy(s.c_out_neg, s.p_neg);
    }
    if (s.verbose) {
        printf("[gsv_dit] prepare: T=%d x_lens=%d\n", T, x_lens);
    }
    return true;
}

bool gsv_dit::impl::run_step(step_graph & sg, const float * x_mel, float t, float * vel) {

    std::vector<float> ts(256);
    gsv_dit::time_sin(t, ts.data());
    ggml_backend_tensor_set(sg.in_x, x_mel, 0, (size_t) MEL * T * 4);
    ggml_backend_tensor_set(sg.in_t, ts.data(), 0, 256 * 4);
    if (ggml_backend_graph_compute(s_back, sg.g) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[gsv_dit] step graph compute failed\n");
        return false;
    }
    attn_flush(&sg == &sn ? 1 : 0, t);
    ggml_backend_tensor_get(sg.out, vel, 0, (size_t) MEL * T * 4);
    return true;
}

static std::vector<int> attn_parse_ints(const char * s) {
    std::vector<int> v;
    if (!s) return v;
    const char * p = s;
    while (*p) {
        char * e = nullptr;
        const long x = strtol(p, &e, 10);
        if (e == p) break;
        v.push_back((int) x);
        p = e;
        while (*p == ',' || *p == ' ') p++;
    }
    return v;
}

static std::vector<float> attn_parse_floats(const char * s) {
    std::vector<float> v;
    if (!s) return v;
    const char * p = s;
    while (*p) {
        char * e = nullptr;
        const float x = strtof(p, &e);
        if (e == p) break;
        v.push_back(x);
        p = e;
        while (*p == ',' || *p == ' ') p++;
    }
    return v;
}

void gsv_dit::impl::attn_parse_env() {
    if (attn_env_done) return;
    attn_env_done = true;
    const char * d = getenv("GSV_ATTN_DUMP");
    if (!d || !*d) return;
    attn_dir    = d;
    attn_layers = attn_parse_ints(getenv("GSV_ATTN_LAYERS"));
    attn_heads  = attn_parse_ints(getenv("GSV_ATTN_HEADS"));
    attn_ts     = attn_parse_floats(getenv("GSV_ATTN_TS"));
    if (attn_ts.empty()) attn_ts.push_back(0.0f);
    const char * md = getenv("GSV_ATTN_MODE");
    attn_summary = md && std::string(md) == "summary";
    if (const char * bb = getenv("GSV_ATTN_BLOCK")) { const int v = atoi(bb); if (v >= 8 && v <= 512) attn_block = v; }
    if (getenv("GSV_DIT_ATTN_LEGACY") == nullptr)
        fprintf(stderr, "[attn-dump] 注意: 只支持逐头路径, 需要同时设 GSV_DIT_ATTN_LEGACY=1\n");
    fprintf(stderr, "[attn-dump] dir=%s layers=%zu heads=%zu ts=%zu mode=%s\n",
            attn_dir.c_str(), attn_layers.size(), attn_heads.size(), attn_ts.size(),
            attn_summary ? "summary" : "raw");
}

void gsv_dit::impl::attn_write_summary(int branch, float t, const std::string & name,
                                       const std::vector<float> & a, int Tk, int Tq) {
    const int P = prompt_T > 0 ? prompt_T : Tq / 2;
    const int G = Tq - P;
    const int B = attn_block;
    const int nb = (Tk + B - 1) / B;
    const char * bn = branch ? "neg" : "pos";

    double gen_ref = 0, gen_gen = 0, ref_ref = 0, ref_gen = 0;
    int ngen = 0, nref = 0;
    for (int q = 0; q < Tq; q++) {
        const float * col = a.data() + (size_t) Tk * q;
        double ar = 0, ag = 0;
        for (int k = 0; k < P; k++)        ar += col[k];
        for (int k = P; k < Tk; k++)       ag += col[k];
        if (q >= P) { gen_ref += ar; gen_gen += ag; ngen++; }
        else        { ref_ref += ar; ref_gen += ag; nref++; }
    }
    if (ngen) { gen_ref /= ngen; gen_gen /= ngen; }
    if (nref) { ref_ref /= nref; ref_gen /= nref; }

    static const int W[5] = { 16, 32, 64, 128, 256 };
    double band[5] = { 0, 0, 0, 0, 0 }, tot_gg = 0;
    for (int q = P; q < Tq; q++) {
        const float * col = a.data() + (size_t) Tk * q;
        for (int k = P; k < Tk; k++) {
            const double v = col[k];
            const int d = k > q ? k - q : q - k;
            for (int i = 0; i < 5; i++) if (d <= W[i]) band[i] += v;
            tot_gg += v;
        }
    }
    for (int i = 0; i < 5; i++) band[i] = tot_gg > 0 ? band[i] / tot_gg : 0.0;

    std::vector<double> blk((size_t) nb);
    double max_blk = 0, need90 = 0, need95 = 0, need99 = 0;
    int rowcnt = 0;
    for (int q = 0; q < Tq; q++) {
        const float * col = a.data() + (size_t) Tk * q;
        std::fill(blk.begin(), blk.end(), 0.0);
        double tot = 0;
        for (int k = 0; k < Tk; k++) { blk[k / B] += col[k]; tot += col[k]; }
        if (tot <= 0) continue;
        double mx = 0;
        std::vector<double> s(blk);
        for (double v : s) mx = std::max(mx, v);
        max_blk += mx / tot;
        std::sort(s.begin(), s.end(), std::greater<double>());
        double c = 0;
        int n90 = nb, n95 = nb, n99 = nb;
        for (int i = 0; i < nb; i++) {
            c += s[i];
            const double f = c / tot;
            if (n90 == nb && f >= 0.90) n90 = i + 1;
            if (n95 == nb && f >= 0.95) n95 = i + 1;
            if (n99 == nb && f >= 0.99) n99 = i + 1;
        }
        need90 += n90; need95 += n95; need99 += n99;
        rowcnt++;
    }
    if (rowcnt) { max_blk /= rowcnt; need90 /= rowcnt; need95 /= rowcnt; need99 /= rowcnt; }

    double ent_all = 0, ent_ref = 0;
    int ne = 0;
    for (int q = P; q < Tq; q++) {
        const float * col = a.data() + (size_t) Tk * q;
        double H = 0, rmass = 0, Hr = 0;
        for (int k = 0; k < Tk; k++) if (col[k] > 0) H -= col[k] * log((double) col[k]);
        for (int k = 0; k < P; k++) rmass += col[k];
        if (rmass > 1e-30)
            for (int k = 0; k < P; k++) if (col[k] > 0) { const double p = col[k] / rmass; Hr -= p * log(p); }
        ent_all += H / log((double) Tk);
        ent_ref += (rmass > 1e-30) ? Hr / log((double) std::max(P, 2)) : 0.0;
        ne++;
    }
    if (ne) { ent_all /= ne; ent_ref /= ne; }

    std::vector<double> cm((size_t) Tk, 0.0);
    for (int q = 0; q < Tq; q++) {
        const float * col = a.data() + (size_t) Tk * q;
        for (int k = 0; k < Tk; k++) cm[k] += col[k];
    }
    double ctot = 0, cmax = 0;
    int carg = 0;
    for (int k = 0; k < Tk; k++) { ctot += cm[k]; if (cm[k] > cmax) { cmax = cm[k]; carg = k; } }

    char fn[512];
    snprintf(fn, sizeof(fn), "%s/attn_summary.csv", attn_dir.c_str());
    const bool newf = !attn_sum_hdr;
    FILE * f = fopen(fn, "ab");
    if (f) attn_sum_hdr = true;
    if (f) {
        if (newf)
            fprintf(f, "branch,t,layer,head,T,P,gen_ref,gen_gen,ref_ref,ref_gen,"
                       "band16,band32,band64,band128,band256,maxblk32,b90,b95,b99,"
                       "ent_all,ent_ref,colmax_k,colmax_share\n");
        int li = -1, h = -1;
        if (sscanf(name.c_str(), "l%d_h%d", &li, &h) != 2) { li = h = -1; }
        fprintf(f, "%s,%.3f,%d,%d,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,"
                   "%.4f,%.2f,%.2f,%.2f,%.4f,%.4f,%d,%.5f\n",
                bn, t, li, h, Tk, P, gen_ref, gen_gen, ref_ref, ref_gen,
                band[0], band[1], band[2], band[3], band[4], max_blk,
                need90, need95, need99, ent_all, ent_ref, carg, ctot > 0 ? cmax / ctot : 0.0);
        fclose(f);
    }

    snprintf(fn, sizeof(fn), "%s/attn_refprof.csv", attn_dir.c_str());
    const bool newf2 = !attn_prof_hdr;
    f = fopen(fn, "ab");
    if (f) attn_prof_hdr = true;
    if (f) {
        if (newf2) {
            fprintf(f, "branch,t,layer,head");
            for (int i = 0; i < 16; i++) fprintf(f, ",r%d", i);
            fprintf(f, "\n");
        }
        std::vector<double> prof(16, 0.0);
        double sum = 0;
        for (int k = 0; k < P; k++) {
            double s = 0;
            for (int q = P; q < Tq; q++) s += a[(size_t) Tk * q + k];
            const int bi = std::min(15, k * 16 / std::max(P, 1));
            prof[bi] += s; sum += s;
        }
        int li = -1, h = -1;
        if (sscanf(name.c_str(), "l%d_h%d", &li, &h) != 2) { li = h = -1; }
        fprintf(f, "%s,%.3f,%d,%d", bn, t, li, h);
        for (int i = 0; i < 16; i++) fprintf(f, ",%.4f", sum > 0 ? prof[i] / sum : 0.0);
        fprintf(f, "\n");
        fclose(f);
    }
}

void gsv_dit::impl::attn_flush(int branch, float t) {
    if (attn_dir.empty() || attn_pr[branch].empty()) return;
    const char * tag_t = nullptr;
    char tagbuf[32];
    for (float tv : attn_ts) {
        if (fabsf(tv - t) <= 1e-4f) { snprintf(tagbuf, sizeof(tagbuf), "t%04d", (int) lroundf(tv * 1000.0f)); tag_t = tagbuf; break; }
    }
    if (!tag_t) return;
    const char * bn = branch ? "neg" : "pos";

    {
        char mp[512];
        snprintf(mp, sizeof(mp), "%s/attn_meta.txt", attn_dir.c_str());
        FILE * m = fopen(mp, branch ? "ab" : "wb");
        if (m) { fprintf(m, "T=%d x_lens=%d prompt_T=%d branch=%s t=%.4f\n", T, x_lens, prompt_T, bn, t); fclose(m); }
    }
    for (const attn_probe & a : attn_pr[branch]) {
        const size_t n = (size_t) a.t->ne[0] * (size_t) a.t->ne[1];
        std::vector<float> buf(n);
        ggml_backend_tensor_get(a.t, buf.data(), 0, n * 4);
        if (attn_summary) {
            attn_write_summary(branch, t, a.name, buf, (int) a.t->ne[0], (int) a.t->ne[1]);
            continue;
        }
        char fn[512];
        snprintf(fn, sizeof(fn), "%s/attn_%s_%s_%s.f32", attn_dir.c_str(), bn, tag_t, a.name.c_str());
        FILE * f = fopen(fn, "wb");
        if (f) { fwrite(buf.data(), 4, n, f); fclose(f); }
    }
    fprintf(stderr, "[attn-dump] %s t=%.4f -> %zu matrices (T=%d P=%d)\n", bn, t, attn_pr[branch].size(), T, prompt_T);
}

void gsv_dit::impl::db_release() {
    for (int b = 0; b < 2; b++) {
        db_branch & d = dbb[b];
        if (d.front.galloc) { ggml_gallocr_free(d.front.galloc); d.front.galloc = nullptr; }
        if (d.mid.galloc)   { ggml_gallocr_free(d.mid.galloc);   d.mid.galloc   = nullptr; }
        if (d.head.galloc)  { ggml_gallocr_free(d.head.galloc);  d.head.galloc  = nullptr; }
        if (d.head_hit.galloc) { ggml_gallocr_free(d.head_hit.galloc); d.head_hit.galloc = nullptr; }
        d.front = db_graph(); d.mid = db_graph(); d.head = db_graph(); d.head_hit = db_graph();
        d.fd_t = nullptr;
    }
    if (dbbuf) { ggml_backend_buffer_free(dbbuf); dbbuf = nullptr; }
    if (dbctx) { ggml_free(dbctx); dbctx = nullptr; }
    for (int b = 0; b < 2; b++)
        db_x_front[b] = db_x_mid[b] = db_r_prev[b] = db_r_cur[b] = db_mr_prev[b] = nullptr;
    db_T = 0;
    db_reset_state();
}

void gsv_dit::impl::db_reset_state() {
    for (int b = 0; b < 2; b++) {
        db_branch & d = dbb[b];
        d.cached_steps = d.cont = d.hits = d.misses = 0;
        d.valid = false; d.acc = 0.0f; d.last_fd = 0.0f;
    }
    db_step = 0;
}

bool gsv_dit::impl::db_ensure() {
    if (dbc.fn <= 0 || dbc.fn >= DEPTH) return false;
    const int Tt = T;
    if (db_T == Tt && dbb[0].front.g) return true;
    db_release();

    db_ds = (dbc.ds >= 1 && (Tt % dbc.ds) == 0) ? dbc.ds : 1;
    const int Tds = Tt / db_ds;
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 24, NULL, true };
        dbctx = ggml_init(ip);
        for (int b = 0; b < 2; b++) {
            db_x_front[b] = ggml_new_tensor_2d(dbctx, GGML_TYPE_F32, DIM, Tt);
            db_x_mid[b]   = ggml_new_tensor_2d(dbctx, GGML_TYPE_F32, DIM, Tt);
            db_r_prev[b]  = ggml_new_tensor_2d(dbctx, GGML_TYPE_F32, DIM, Tds);
            db_r_cur[b]   = ggml_new_tensor_2d(dbctx, GGML_TYPE_F32, DIM, Tds);
            db_mr_prev[b] = ggml_new_tensor_2d(dbctx, GGML_TYPE_F32, DIM, Tt);
            ggml_set_name(db_x_front[b], b ? "db_x_front_neg" : "db_x_front");
            ggml_set_name(db_r_prev[b],  b ? "db_r_prev_neg"  : "db_r_prev");
            ggml_set_name(db_mr_prev[b], b ? "db_mr_prev_neg" : "db_mr_prev");
        }
        dbbuf = ggml_backend_alloc_ctx_tensors(dbctx, s_back);
        if (!dbbuf) { fprintf(stderr, "[gsv_dit] dbcache buffer alloc failed\n"); return false; }
        std::vector<float> zeros((size_t) DIM * Tds, 0.0f);
        for (int b = 0; b < 2; b++)
            ggml_backend_tensor_set(db_r_prev[b], zeros.data(), 0, zeros.size() * 4);
    }

    db_prof = getenv("GSV_DIT_DBCACHE_TRACE") != nullptr;
    for (int b = 0; b < 2; b++) {
        db_branch & d = dbb[b];
        const bool negative = (b == 1);
        ggml_context * c = gctx;
        {
            ggml_tensor * x_in = ggml_new_tensor_2d(c, GGML_TYPE_F32, Tt, MEL);
            ggml_set_input(x_in); ggml_set_name(x_in, negative ? "db_in_x_neg" : "db_in_x");
            ggml_tensor * t_in = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
            ggml_set_input(t_in); ggml_set_name(t_in, "db_in_t");
            ggml_tensor * trunk = build_trunk(c, x_in, negative, Tt);
            ggml_tensor * t_emb = time_embed(c, t_in);
            ggml_tensor * xf = build_blocks(c, trunk, t_emb, 0, dbc.fn, Tt);
            ggml_tensor * c_xf = ggml_cpy(c, xf, db_x_front[b]);
            ggml_set_output(c_xf);
            ggml_tensor * r_cur = ggml_sub(c, xf, trunk);
            if (db_ds > 1)
                r_cur = ggml_cont(c, ggml_view_2d(c, r_cur, DIM, Tds, (size_t) db_ds * 4, 0));
            ggml_tensor * c_rc  = ggml_cpy(c, r_cur, db_r_cur[b]);
            ggml_set_output(c_rc);
            ggml_tensor * diff = ggml_abs(c, ggml_sub(c, r_cur, db_r_prev[b]));
            ggml_tensor * fd = ggml_div(c, ggml_sum(c, diff),
                                             ggml_add(c, ggml_sum(c, ggml_abs(c, db_r_prev[b])), c_eps));
            d.front.g = ggml_new_graph_custom(c, 65536, false);
            ggml_build_forward_expand(d.front.g, c_xf);
            ggml_build_forward_expand(d.front.g, c_rc);
            ggml_build_forward_expand(d.front.g, fd);
            d.front.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(s_back));
            if (!ggml_gallocr_alloc_graph(d.front.galloc, d.front.g)) {
                fprintf(stderr, "[gsv_dit] db front graph alloc failed\n"); return false;
            }
            d.front.in_x = x_in; d.front.in_t = t_in;
            d.fd_t = fd;
        }
        {
            ggml_tensor * t_in = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
            ggml_set_input(t_in); ggml_set_name(t_in, "db_in_t_mid");
            ggml_tensor * t_emb = time_embed(c, t_in);
            ggml_tensor * xm = build_blocks(c, db_x_front[b], t_emb, dbc.fn, DEPTH, Tt);
            ggml_tensor * c_xm = ggml_cpy(c, xm, db_x_mid[b]);
            ggml_set_output(c_xm);
            ggml_tensor * mr = ggml_sub(c, xm, db_x_front[b]);
            ggml_tensor * c_mr = ggml_cpy(c, mr, db_mr_prev[b]);
            ggml_set_output(c_mr);
            ggml_tensor * c_rp = ggml_cpy(c, db_r_cur[b], db_r_prev[b]);
            ggml_set_output(c_rp);
            d.mid.g = ggml_new_graph_custom(c, 65536, false);
            ggml_build_forward_expand(d.mid.g, c_xm);
            ggml_build_forward_expand(d.mid.g, c_mr);
            ggml_build_forward_expand(d.mid.g, c_rp);
            d.mid.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(s_back));
            if (!ggml_gallocr_alloc_graph(d.mid.galloc, d.mid.g)) {
                fprintf(stderr, "[gsv_dit] db mid graph alloc failed\n"); return false;
            }
            d.mid.in_t = t_in;
        }
        {
            ggml_tensor * t_in = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
            ggml_set_input(t_in); ggml_set_name(t_in, "db_in_t_head");
            ggml_tensor * t_emb = time_embed(c, t_in);
            ggml_tensor * out_t = build_head(c, db_x_mid[b], t_emb, negative);
            d.head.g = ggml_new_graph_custom(c, 4096, false);
            ggml_build_forward_expand(d.head.g, out_t);
            d.head.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(s_back));
            if (!ggml_gallocr_alloc_graph(d.head.galloc, d.head.g)) {
                fprintf(stderr, "[gsv_dit] db head graph alloc failed\n"); return false;
            }
            d.head.in_t = t_in;
            d.head.out = out_t;
        }
        {
            ggml_tensor * t_in = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
            ggml_set_input(t_in); ggml_set_name(t_in, "db_in_t_head_hit");
            ggml_tensor * t_emb = time_embed(c, t_in);
            ggml_tensor * xm = ggml_add(c, db_x_front[b], db_mr_prev[b]);
            ggml_tensor * out_t = build_head(c, xm, t_emb, negative);
            d.head_hit.g = ggml_new_graph_custom(c, 4096, false);
            ggml_build_forward_expand(d.head_hit.g, out_t);
            d.head_hit.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(s_back));
            if (!ggml_gallocr_alloc_graph(d.head_hit.galloc, d.head_hit.g)) {
                fprintf(stderr, "[gsv_dit] db head_hit graph alloc failed\n"); return false;
            }
            d.head_hit.in_t = t_in;
            d.head_hit.out = out_t;
        }
    }
    db_T = Tt;
    if (verbose) printf("[gsv_dit] dbcache graphs built: T=%d Fn=%d thr=%.3f warmup=%d\n",
                        Tt, dbc.fn, dbc.thr, dbc.warmup);
    return true;
}

bool gsv_dit::impl::db_in_warmup() const {
    if (db_step >= dbc.warmup) return false;
    const int iv = dbc.warmup_interval < 1 ? 1 : dbc.warmup_interval;
    return (db_step % iv) == 0;
}

bool gsv_dit::impl::run_step_cached(int bi, const float * x_mel, float t, float * vel) {
    db_branch & d = dbb[bi];
    std::vector<float> ts(256);
    gsv_dit::time_sin(t, ts.data());
    auto now = []{ return std::chrono::steady_clock::now(); };
    const auto t_all0 = now();
    double ms_front = 0, ms_mid = 0, ms_add = 0, ms_head = 0, ms_fd = 0;

    ggml_backend_tensor_set(d.front.in_x, x_mel, 0, (size_t) MEL * T * 4);
    ggml_backend_tensor_set(d.front.in_t, ts.data(), 0, 256 * 4);
    auto t0 = now();
    if (ggml_backend_graph_compute(s_back, d.front.g) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[gsv_dit] db front compute failed\n"); return false;
    }
    ms_front = std::chrono::duration<double, std::milli>(now() - t0).count();
    float fd = 0.0f;
    t0 = now();
    ggml_backend_tensor_get(d.fd_t, &fd, 0, sizeof(float));
    ms_fd = std::chrono::duration<double, std::milli>(now() - t0).count();
    d.last_fd = fd;

    bool hit = false;
    if (d.valid && dbc.thr > 0.0f && !db_in_warmup()) {
        bool ok = fd < dbc.thr;
        if (ok && dbc.max_cached >= 0 && d.cached_steps >= dbc.max_cached) ok = false;
        if (ok && dbc.max_cont >= 0 && d.cont >= dbc.max_cont) { ok = false; d.cont = 0; }
        if (ok && dbc.max_accum > 0.0f && d.acc >= dbc.max_accum) ok = false;
        hit = ok;
    }
    if (fd > 0.0f) d.acc += fd;

    if (hit) {

        ggml_backend_tensor_set(d.head_hit.in_t, ts.data(), 0, 256 * 4);
        t0 = now();
        if (ggml_backend_graph_compute(s_back, d.head_hit.g) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[gsv_dit] db head_hit compute failed\n"); return false;
        }
        ms_add = std::chrono::duration<double, std::milli>(now() - t0).count();
        t0 = now();
        ggml_backend_tensor_get(d.head_hit.out, vel, 0, (size_t) MEL * T * 4);
        d.hits++; d.cached_steps++; d.cont++;
    } else {

        ggml_backend_tensor_set(d.mid.in_t, ts.data(), 0, 256 * 4);
        t0 = now();
        if (ggml_backend_graph_compute(s_back, d.mid.g) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[gsv_dit] db mid compute failed\n"); return false;
        }
        ms_mid = std::chrono::duration<double, std::milli>(now() - t0).count();
        d.misses++; d.valid = true; d.cont = 0;

        ggml_backend_tensor_set(d.head.in_t, ts.data(), 0, 256 * 4);
        t0 = now();
        if (ggml_backend_graph_compute(s_back, d.head.g) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[gsv_dit] db head compute failed\n"); return false;
        }
        ms_head = std::chrono::duration<double, std::milli>(now() - t0).count();
        t0 = now();
        ggml_backend_tensor_get(d.head.out, vel, 0, (size_t) MEL * T * 4);
    }
    const double ms_vel = std::chrono::duration<double, std::milli>(now() - t0).count();
    const double ms_all = std::chrono::duration<double, std::milli>(now() - t_all0).count();

    if (db_prof) {
        fprintf(stderr, "[dbcache] step=%d %s fd=%.5f (hits=%d misses=%d) | front=%.1f fdread=%.1f %s=%.1f head=%.1f velread=%.1f total=%.1f ms\n",
                db_step, hit ? "HIT " : "MISS", fd, d.hits, d.misses, ms_front, ms_fd,
                hit ? "add" : "mid", hit ? ms_add : ms_mid, ms_head, ms_vel, ms_all);
    }
    return true;
}

bool gsv_dit::velocity(const float * x_mel, float t, bool negative, float * vel) {
    impl & s = *p;
    if (s.dbc.fn > 0) {
        if (s.T <= 0 || (!s.db_T && !s.db_ensure())) {
            fprintf(stderr, "[gsv_dit] velocity() before prepare()\n"); return false;
        }
        if (s.db_T != s.T && !s.db_ensure()) return false;
        return s.run_step_cached(negative ? 1 : 0, x_mel, t, vel);
    }
    if (s.T <= 0 || !s.sp.g) { fprintf(stderr, "[gsv_dit] velocity() before prepare()\n"); return false; }
    impl::step_graph & sg = negative ? s.sn : s.sp;
    if (!sg.g) { fprintf(stderr, "[gsv_dit] negative step graph missing\n"); return false; }
    return s.run_step(sg, x_mel, t, vel);
}

void gsv_dit::db_set_step(int j) {
    p->db_step = j;
}

void gsv_dit::set_dbcache(int fn, float threshold, int warmup, int downsample) {
    impl & s = *p;
    if (fn < 0) fn = 0;
    const int ds = downsample >= 1 ? downsample : 1;
    if (s.dbc.fn == fn && s.dbc.thr == threshold && s.dbc.warmup == warmup && s.dbc.ds == ds)
        return;

    const bool structural = (fn != s.dbc.fn) || (ds != s.dbc.ds);
    s.dbc.fn = fn;
    s.dbc.thr = threshold;
    s.dbc.warmup = warmup;
    s.dbc.ds = ds;
    if (!structural) return;
    s.force_rebuild = true;
    s.db_release();
}

int gsv_dit::dbcache_fn() const { return p->dbc.fn; }

void gsv_dit::set_alg(const gsv_dit_alg & a) {
    impl & s = *p;
    gsv_dit_alg n = a;
    if (n.uncond_reuse < 0 || n.uncond_reuse > 2) n.uncond_reuse = 0;
    s.alg = n;
}

gsv_dit_alg gsv_dit::alg() const { return p->alg; }

void gsv_dit::db_get_stats(db_stats & st) const {
    const impl & s = *p;
    st.steps = s.db_step;
    for (int b = 0; b < 2; b++) {
        st.hits[b]    = s.dbb[b].hits;
        st.misses[b]  = s.dbb[b].misses;
        st.last_fd[b] = s.dbb[b].last_fd;
        st.acc[b]     = s.dbb[b].acc;
    }
}

void gsv_dit::debug_tables(std::vector<float> & cos_tab, std::vector<float> & sin_tab) const {
    cos_tab = p->cos_host;
    sin_tab = p->sin_host;
}

bool gsv_dit::debug_read(const char * name, std::vector<float> & out) {
    impl & s = *p;
    if (!s.gctx) return false;
    ggml_tensor * t = ggml_get_tensor(s.gctx, name);
    if (!t) return false;
    out.resize((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size() * 4);
    return true;
}

static float randn01(gsv_rng & r) {
    float u1 = r.uniform01();
    const float u2 = r.uniform01();
    if (u1 < 1e-30f) u1 = 1e-30f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}

bool gsv_dit::sample(const float * mu, const float * prompt, int P, int T, int steps, float cfg,
                     uint64_t seed, const float * x0, std::vector<float> & mel_out, int skip_steps) {
    impl & s = *p;
    if (T <= 0 || steps <= 0) return false;
    if (P <= 0 || P >= T) { fprintf(stderr, "[gsv_dit] sample(): bad prompt_len=%d (T=%d)\n", P, T); return false; }

    std::vector<float> prompt_x((size_t) MEL * T, 0.0f);
    for (int c = 0; c < MEL; c++)
        memcpy(prompt_x.data() + (size_t) c * T, prompt + (size_t) c * P, (size_t) P * 4);
    s.prompt_T = P;
    if (!prepare(prompt_x.data(), mu, T, T, P)) return false;
    s.db_reset_state();
    s.db_total_steps = steps;

    std::vector<float> x((size_t) MEL * T);
    if (x0) {
        memcpy(x.data(), x0, x.size() * 4);
    } else {
        gsv_rng rng(seed ? seed : 1);
        for (size_t i = 0; i < x.size(); i++) x[i] = randn01(rng) * 0.875f;
    }
    for (int c = 0; c < MEL; c++)
        memset(x.data() + (size_t) c * T, 0, (size_t) P * 4);

    const float step = 1.0f / (float) steps;
    std::vector<float> vel((size_t) MEL * T), neg((size_t) MEL * T);

    const int   ur      = s.alg.uncond_reuse;
    std::vector<float> neg_p1((size_t) MEL * T), neg_p2((size_t) MEL * T);
    int neg_count = 0;
    gsvprog::begin(3, steps);
    for (int j = 0; j < steps; j++) {
        gsvprog::tick();
        const float t = (float) j * step;
        s.db_step = j;
        if (j < skip_steps) {
            for (int c = 0; c < MEL; c++)
                memset(x.data() + (size_t) c * T, 0, (size_t) P * 4);
            continue;
        }
        if (!velocity(x.data(), t, false, vel.data())) return false;
        const bool cfg_on = cfg > 1e-5f;
        if (cfg_on) {
            const bool odd = (j & 1) != 0;
            if (odd && neg_count >= 1 && ur == 1) {

            } else if (odd && neg_count >= 2 && ur == 2) {

                for (size_t i = 0; i < neg.size(); i++) neg[i] = 2.0f * neg[i] - neg_p2[i];
            } else {
                if (!velocity(x.data(), t, true, neg.data())) return false;
                neg_count++;
                neg_p2.swap(neg_p1);
                neg_p1 = neg;
            }
            for (size_t i = 0; i < vel.size(); i++) vel[i] = vel[i] + (vel[i] - neg[i]) * cfg;
        }
        for (size_t i = 0; i < vel.size(); i++) x[i] += step * vel[i];
        for (int c = 0; c < MEL; c++)
            memset(x.data() + (size_t) c * T, 0, (size_t) P * 4);
    }
    mel_out.resize((size_t) MEL * (T - P));
    for (int c = 0; c < MEL; c++)
        memcpy(mel_out.data() + (size_t) c * (T - P), x.data() + (size_t) c * T + P, (size_t) (T - P) * 4);
    return true;
}

bool gsv_dit::synthesize(const float * fea_ref, int R, const float * fea_todo, int N,
                         const float * mel_ref, int mel_ref_T, int steps, float cfg, uint64_t seed,
                         int block_override, const std::vector<const float *> * x0_chunks,
                         std::vector<float> & mel_out, int skip_steps) {
    impl & s = *p;
    static const int REF = 500, TAIL = 32, TOTAL = 1000, MAXCHUNK = 640;
    if (R <= 0 || N <= 0) { fprintf(stderr, "[gsv_dit] synthesize(): bad R=%d N=%d\n", R, N); return false; }

    if (mel_ref_T <= 0) { fprintf(stderr, "[gsv_dit] synthesize(): bad mel_ref_T=%d\n", mel_ref_T); return false; }
    const int ref_common = std::min(mel_ref_T, R);
    const int ref_off    = (ref_common > REF) ? (ref_common - REF) : 0;
    const int ref_frames = ref_common - ref_off;
    const int chunk_frames = std::min(TOTAL - ref_frames, block_override > 0 ? block_override : MAXCHUNK);
    if (chunk_frames <= 0) { fprintf(stderr, "[gsv_dit] synthesize(): ref too long\n"); return false; }

    auto slice_cols = [&](const float * src, int C, int cols, std::vector<float> & dst) {
        if (ref_off + ref_frames > cols) {
            fprintf(stderr, "[gsv_dit] synthesize(): slice [%d,%d) 越界 (cols=%d)\n",
                    ref_off, ref_off + ref_frames, cols);
        }
        dst.resize((size_t) C * ref_frames);
        for (int c = 0; c < C; c++)
            memcpy(dst.data() + (size_t) c * ref_frames, src + (size_t) c * cols + ref_off,
                   (size_t) ref_frames * 4);
    };
    std::vector<float> mel_ref_s, fea_ref_s;
    slice_cols(mel_ref, MEL, mel_ref_T, mel_ref_s);
    slice_cols(fea_ref, TEXTD, R, fea_ref_s);

    std::vector<float> rolling_mel = mel_ref_s;
    std::vector<float> rolling_feat = fea_ref_s;
    std::vector<float> prompt((size_t) MEL * ref_frames), feat((size_t) TEXTD * ref_frames);
    std::vector<float> out;
    uint64_t chunk_seed = seed;
    int chunk_idx = 0;
    for (int start = 0; start < N; start += chunk_frames) {
        const int tlen = std::min(chunk_frames, N - start);
        if (start == 0) {
            prompt = mel_ref_s;
            feat = fea_ref_s;
        } else {
            const int rm = (int) (rolling_mel.size() / MEL);
            const int rf = (int) (rolling_feat.size() / TEXTD);
            const int tail = std::min({ TAIL, ref_frames, rm, rf });
            const int prefix = ref_frames - tail;
            for (int c = 0; c < MEL; c++) {
                memcpy(prompt.data() + (size_t) c * ref_frames, mel_ref_s.data() + (size_t) c * ref_frames,
                       (size_t) prefix * 4);
                memcpy(prompt.data() + (size_t) c * ref_frames + prefix,
                       rolling_mel.data() + (size_t) c * rm + (rm - tail), (size_t) tail * 4);
            }
            for (int c = 0; c < TEXTD; c++) {
                memcpy(feat.data() + (size_t) c * ref_frames, fea_ref_s.data() + (size_t) c * ref_frames,
                       (size_t) prefix * 4);
                memcpy(feat.data() + (size_t) c * ref_frames + prefix,
                       rolling_feat.data() + (size_t) c * rf + (rf - tail), (size_t) tail * 4);
            }
        }

        const int T = ref_frames + tlen;
        std::vector<float> mu((size_t) TEXTD * T);
        for (int c = 0; c < TEXTD; c++) {
            memcpy(mu.data() + (size_t) c * T, feat.data() + (size_t) c * ref_frames, (size_t) ref_frames * 4);
            memcpy(mu.data() + (size_t) c * T + ref_frames, fea_todo + (size_t) c * N + start, (size_t) tlen * 4);
        }
        s.prompt_T = ref_frames;
        std::vector<float> gen;
        const float * x0 = (x0_chunks && chunk_idx < (int) x0_chunks->size()) ? (*x0_chunks)[chunk_idx] : nullptr;
        if (!sample(mu.data(), prompt.data(), ref_frames, T, steps, cfg, chunk_seed, x0, gen,
                    chunk_idx == 0 ? skip_steps : 0)) return false;
        chunk_idx++;
        chunk_seed = chunk_seed * 6364136223846793005ull + 1442695040888963407ull;
        if (out.empty()) out.assign((size_t) MEL * N, 0.0f);
        for (int c = 0; c < MEL; c++)
            memcpy(out.data() + (size_t) c * N + start, gen.data() + (size_t) c * tlen, (size_t) tlen * 4);

        const int keep = std::min(ref_frames, tlen);
        rolling_mel.resize((size_t) MEL * keep);
        for (int c = 0; c < MEL; c++)
            memcpy(rolling_mel.data() + (size_t) c * keep,
                   gen.data() + (size_t) c * tlen + (tlen - keep), (size_t) keep * 4);
        rolling_feat.resize((size_t) TEXTD * keep);
        for (int c = 0; c < TEXTD; c++)
            memcpy(rolling_feat.data() + (size_t) c * keep,
                   fea_todo + (size_t) c * N + start + (tlen - keep), (size_t) keep * 4);
    }
    mel_out = std::move(out);
    return true;
}
