#include "gsv_engine.h"

#include "gsv_device.h"
#include "gsv_path.h"

#include "ggml.h"
#include "gguf.h"

#include "gsv_ar.h"
#include "gsv_bert.h"
#include "gsv_cond.h"
#include "gsv_dhubert.h"
#include "gsv_dit.h"
#include "gsv_encp.h"
#include "gsv_hubert.h"
#include "gsv_mel.h"
#include "gsv_refcode.h"
#include "gsv_refenc.h"
#include "gsv_sampler.h"
#include "gsv_v2sovits.h"
#include "gsv_vocoder_ggml.h"
#include "gsv_progress.h"
#include "gsv_wns1.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

static const int MEL_DIM = 100;
static const int TXT_DIM = 512;

struct gsv_engine::impl {
    gsv_engine_cfg cfg;

    gsv_hubert  * hub  = nullptr;
    gsv_dhubert * dhub = nullptr;
    std::string hub_fe = "hubert";
    gsv_refcode * rc   = nullptr;
    gsv_refenc  * re   = nullptr;
    gsv_bert    * bert = nullptr;
    gsv_ar      * ar   = nullptr;
    gsv_cond    * cond = nullptr;
    gsv_encp    * encp = nullptr;
    gsv_wns1    * wns1 = nullptr;
    gsv_dit     * dit  = nullptr;
    gsv_vocoder_ggml * vgm = nullptr;
    gsv_v2sovits * s2 = nullptr;
    std::mutex   voc_mu;

    std::string md;
    int  ar_vocab = 1025;
    bool ready = false;
    bool is_v2 = false;
    std::string ver = "v5";
    float v2_noise = 0.5f;
    double last_cond_ms = 0, last_dit_ms = 0;

    struct fea_entry { uint64_t key; std::vector<float> fea; };
    std::deque<fea_entry> fea_cache;
    static const size_t kFeaCacheCap = 4;
    int fea_hits = 0, fea_misses = 0;
    int fea_hit_last = 0;

    static uint64_t fnv1a(uint64_t h, const void * p, size_t n) {
        const unsigned char * b = (const unsigned char *) p;
        for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
        return h;
    }
    static uint64_t fea_key(const std::vector<int32_t> & codes, const std::vector<int32_t> & phones,
                            const std::vector<float> & ge) {
        uint64_t h = 1469598103934665603ull;
        for (int32_t v : codes)  h = fnv1a(h, &v, sizeof(v));
        h = fnv1a(h, "|", 1);
        for (int32_t v : phones) h = fnv1a(h, &v, sizeof(v));
        h = fnv1a(h, "|", 1);
        h = fnv1a(h, ge.data(), ge.size() * sizeof(float));
        return h;
    }

    ~impl() {
        delete s2; delete vgm; delete dit; delete wns1; delete encp; delete cond;
        delete ar; delete bert; delete re; delete rc; delete dhub; delete hub;
    }

    std::string path(const char * leaf) const {
        const std::string f(leaf);

        if (f.size() >= 2 && f[1] == ':') return f;
        if (!f.empty() && (f[0] == '/' || f[0] == '\\')) return f;
        return md + f;
    }

    std::string pick(const std::string & f, const char * def) const {
        return path(f.empty() ? def : f.c_str());
    }

    bool decode_encp_run(const std::vector<int32_t> & codes,
                         const std::vector<int32_t> & phones,
                         const std::vector<float> & ge,
                         std::vector<float> & fea,
                         const std::string * diag_dir = nullptr,
                         double speed = 1.0) {
        const int Tc = (int) codes.size();
        if (Tc <= 0) return false;
        std::vector<float> q;
        cond->rvq_decode(codes.data(), Tc, true, q);
        const int T = 2 * Tc;
        std::vector<float> y_tc((size_t) 768 * T);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < 768; c++) y_tc[(size_t) c * T + t] = q[(size_t) c + (size_t) t * 768];
        std::vector<float> m, logs, yenc;
        if (!encp->encode(y_tc.data(), T, phones.data(), (int) phones.size(), ge.data(),
                          m, logs, &yenc, (float) speed))
            return false;
        const int Tn = (int) (yenc.size() / 192);
        if (diag_dir) {
            auto wr2 = [&](const char * n, const std::vector<float> & v) {
                FILE * f = fopen((*diag_dir + "/" + n).c_str(), "wb");
                if (f) { fwrite(v.data(), 4, v.size(), f); fclose(f); }
            };
            wr2("ours_encp_y.f32", yenc);
            wr2("ours_quant.f32", q);
        }
        std::vector<float> xb((size_t) 192 * Tn), br;
        for (int t = 0; t < Tn; t++)
            for (int c = 0; c < 192; c++) xb[(size_t) c + (size_t) t * 192] = yenc[(size_t) c * Tn + t];
        cond->bridge_run(xb.data(), Tn, true, br);
        const int T2 = 2 * Tn;

        const int sizee = (speed == 1.0) ? T2 : (int) ((double) Tc * 4.0 / speed) + 1;
        fea.clear();
        if (!wns1->encode(br.data(), ge.data(), T2, sizee > 0 ? sizee : T2, fea)) return false;
        for (int t = (sizee > 0 ? sizee : 0); t < T2; t++)
            for (int c = 0; c < 512; c++) fea[(size_t) c * T2 + t] = 0.0f;
        return true;
    }
};

gsv_engine::gsv_engine() : p(new impl) {}
gsv_engine::~gsv_engine() { delete p; }

int gsv_engine::mel_dim()  const { return MEL_DIM; }

void gsv_engine::set_dbcache(int fn, float threshold, int warmup, int downsample) {
    if (p->dit) p->dit->set_dbcache(fn, threshold, warmup, downsample);
}

void gsv_engine::set_dit_alg(const gsv_dit_alg & a) {
    if (p->dit) p->dit->set_alg(a);
}

gsv_dit_alg gsv_engine::dit_alg() const {
    return p->dit ? p->dit->alg() : gsv_dit_alg();
}
int gsv_engine::dbcache_fn() const { return p->dit ? p->dit->dbcache_fn() : 0; }

void gsv_engine::last_stage_ms(double & cond_ms, double & dit_ms) const {
    cond_ms = p->last_cond_ms;
    dit_ms  = p->last_dit_ms;
}

void gsv_engine::dbcache_stats(int & hits, int & misses) const {
    hits = misses = 0;
    if (!p->dit) return;
    gsv_dit::db_stats st{};
    p->dit->db_get_stats(st);
    for (int b = 0; b < 2; b++) {
        hits += st.hits[b];
        misses += st.misses[b];
    }
}
void gsv_engine::fea_cache_stats(int & hits, int & misses) const {

    hits = p->fea_hit_last;
    misses = 1 - p->fea_hit_last;
}
int gsv_engine::text_dim() const { return TXT_DIM; }
int gsv_engine::ar_vocab() const { return p->ar_vocab; }
const std::string & gsv_engine::version() const { return p->ver; }
const std::string & gsv_engine::hubert_frontend() const { return p->hub_fe; }
int gsv_engine::sample_rate() const { return p->is_v2 ? (p->s2 ? p->s2->sample_rate() : 32000) : 48000; }

static bool fe_exists(const std::string & p) {
    FILE * f = gsvpath::open_read(p);
    if (f) fclose(f);
    return f != nullptr;
}

static std::string peek_gguf_arch(const std::string & path) {
    ggml_context * ctx = nullptr;
    gguf_init_params p = {  true, &ctx };
    gguf_context * g = gguf_init_from_file(path.c_str(), p);
    std::string arch;
    if (g) {
        const int64_t id = gguf_find_key(g, "general.architecture");
        if (id >= 0) arch = gguf_get_val_str(g, id);
        gguf_free(g);
    }
    if (ctx) ggml_free(ctx);
    return arch;
}

static std::string normalize_version(std::string v) {
    for (char & ch : v) ch = (char) std::tolower((unsigned char) ch);
    if (v == "v2" || v == "v2pro" || v == "v2proplus" || v == "v2pro+") return v;
    if (v.rfind("v2", 0) == 0) return v;
    return "v5";
}

gsv_engine * gsv_engine::load(const gsv_engine_cfg & cfg) {
    gsv_engine * m = new gsv_engine();
    impl & s = *m->p;
    s.cfg = cfg;
    s.md = cfg.model_dir.empty() ? std::string("models/") : cfg.model_dir;
    if (s.md.back() != '/' && s.md.back() != '\\') s.md.push_back('/');
    const std::string & dev = cfg.device;
    const bool vb = cfg.verbose;
    {
        std::string v = cfg.version;
        if (v.empty()) { const char * e = getenv("GSV_VERSION"); if (e) v = e; }
        s.ver = normalize_version(v);
        s.is_v2 = s.ver != "v5";
        s.v2_noise = cfg.v2_noise_scale;
    }
    const bool v2 = s.is_v2;

    {
        bool off = false;
        if (const char * e = getenv("GSV_CPU_OFFLOAD"))
            off = !(e[0] == '0' || !strcmp(e, "off") || !strcmp(e, "false") || !strcmp(e, "no"));
        if (v2 && !off) {
            if (!getenv("GGML_VK_DISABLE_MMVQ") && !getenv("GGML_VK_FORCE_MMVQ")) _putenv_s("GGML_VK_DISABLE_MMVQ", "1");
            if (vb) printf("[gsv_engine] all-iGPU tuning: MMVQ=%s AR_FIXED_GRAPH=%s\n",
                           getenv("GGML_VK_DISABLE_MMVQ") ? getenv("GGML_VK_DISABLE_MMVQ") : "?",
                           getenv("GSV_AR_NO_GRAPHCACHE") ? "off" : "on");
        }
    }

    {

        {
            std::string fe = cfg.hubert_frontend;
            if (fe.empty()) { const char * e = getenv("GSV_HUBERT_FRONTEND"); if (e) fe = e; }
            for (char & ch : fe) ch = (char) std::tolower((unsigned char) ch);
            const bool is_dh = fe == "distilled" || fe == "dhubert" || fe == "distill";
            const bool is_h = fe == "hubert" || fe == "teacher" || fe == "cnhubert";
            std::string path;
            if (!cfg.hubert_file.empty()) {
                path = s.pick(cfg.hubert_file, "");
            } else {

                const std::string def_h = s.pick("", "gsv-hubert-f16.gguf");
                const std::string def_d = s.pick("", "gsv-dhubert.gguf");

                if (is_h && fe_exists(def_h))      path = def_h;
                else if (fe_exists(def_d))         path = def_d;
                else                               path = def_h;
            }
            const std::string arch = peek_gguf_arch(path);
            const bool arch_dh = arch == "gsv-dhubert";
            const bool use_dh = is_dh || (!is_h && arch_dh);
            if (use_dh) {
                gsv_dhubert_cfg c; c.device = dev; c.n_threads = cfg.n_threads; c.verbose = vb;
                s.dhub = gsv_dhubert::load(path, c);
                s.hub_fe = "distilled";
            } else {
                gsv_hubert_cfg c; c.device = dev; c.n_threads = cfg.n_threads; c.verbose = vb;
                s.hub = gsv_hubert::load(path, c);
                s.hub_fe = "hubert";
            }
            if (vb) printf("[gsv_engine] hubert frontend: %s (arch=%s, %s)\n",
                           s.hub_fe.c_str(), arch.empty() ? "?" : arch.c_str(), path.c_str());
            if (!s.hub && !s.dhub) {
                fprintf(stderr, "[gsv_engine] HuBERT 前端加载失败 (%s)\n", path.c_str());
                delete m; return nullptr;
            }
        }
        gsv_refcode_cfg r; r.device = dev; r.n_threads = cfg.n_threads; r.verbose = vb;

        if (!v2) s.rc = gsv_refcode::load(s.pick(cfg.refcode_file, "gsv-refcode.gguf"), r);
        gsv_refenc_cfg g; g.device = dev; g.n_threads = cfg.n_threads; g.verbose = vb;
        s.re = gsv_refenc::load(v2 ? s.pick(cfg.s2_file, "gsv-v2sovits.gguf")
                                   : s.pick(cfg.cond_file, "gsv-cond-f16.gguf"), g);
        if ((!s.hub && !s.dhub) || !s.re || (!v2 && !s.rc)) {
            fprintf(stderr, "[gsv_engine] 参考音频链加载失败 (hubert/refcode/refenc)\n");
            delete m; return nullptr;
        }

        if (!gsv_refcode::load_filter_table(s.pick(cfg.filter_file, "resampy_kaiser_best.bin"))) {
            fprintf(stderr, "[gsv_engine] %s 缺失 (先跑 tools/export_resampy_filter.py)\n",
                    s.pick(cfg.filter_file, "resampy_kaiser_best.bin").c_str());
            delete m; return nullptr;
        }
    }

    bool cpu_offload = false;
    if (const char * e = getenv("GSV_CPU_OFFLOAD")) {
        cpu_offload = !(e[0] == '0' || !strcmp(e, "off") || !strcmp(e, "false") || !strcmp(e, "no"));
    }

    {
        gsv_bert_cfg b; b.device = dev; b.n_threads = cfg.n_threads; b.verbose = vb;

        if (v2 && cpu_offload) b.device = "cpu";
        if (cpu_offload) {
            if (const char * bd = getenv("GSV_BERT_DEVICE")) b.device = bd;
        }
        b.feat_cache = 8;
        s.bert = gsv_bert::load(s.pick(cfg.bert_file, "gsv-bert-f16.gguf"), b);

        if (!s.bert && !v2) { fprintf(stderr, "[gsv_engine] BERT 加载失败\n"); delete m; return nullptr; }
        if (!s.bert) fprintf(stderr, "[gsv_engine] 注意: BERT 未加载，v2 路径要求调用方直接提供 bert 向量\n");
    }

    {
        gsv_ar_cfg a; a.device = dev; a.n_threads = cfg.n_threads; a.verbose = vb;

        if (v2 && cpu_offload) a.device = "cpu";
        if (cpu_offload) {
            if (const char * ad = getenv("GSV_AR_DEVICE")) a.device = ad;
        }
        const bool ar_on_gpu = gsv_device_parse(a.device);

        const char * ar_env = getenv("GSV_V2_AR_FILE");
        const char * ar_def = (ar_env && *ar_env) ? ar_env
                              : v2 ? (ar_on_gpu ? "gsv-ar-v2-f16.gguf" : "gsv-ar-v2-q8.gguf")
                                   : "gsv-ar-q8.gguf";
        s.ar = gsv_ar::load(s.pick(cfg.ar_file, ar_def), a);
        if (!s.ar) { fprintf(stderr, "[gsv_engine] AR 加载失败\n"); delete m; return nullptr; }
        s.ar_vocab = s.ar->vocab_size();
    }
    if (v2) {

        gsv_v2sovits_cfg c;
        c.device = dev; c.n_threads = cfg.n_threads; c.verbose = vb;
        const std::string f = s.pick(cfg.s2_file, "gsv-v2sovits.gguf");
        s.s2 = gsv_v2sovits::load(f, c);
        if (!s.s2) { fprintf(stderr, "[gsv_engine] v2 SoVITS 加载失败 (%s)\n", f.c_str()); delete m; return nullptr; }
        if (s.s2->version() != s.ver && vb)
            printf("[gsv_engine] 注意: --version %s 与 GGUF 里的 %s 不一致 (以导出时的 KV 为准)\n",
                   s.ver.c_str(), s.s2->version().c_str());
        s.ver = s.s2->version();
        s.ready = true;
        if (vb)
            printf("[gsv_engine] ready: version=%s sr=%d upsample=%d ggml=%s\n",
                   s.ver.c_str(), s.s2->sample_rate(), s.s2->upsample(), dev.empty() ? "cpu" : dev.c_str());
        return m;
    }

    {
        gsv_cond_cfg c; c.device = dev; c.n_threads = cfg.n_threads; c.verbose = vb;
        gsv_encp_cfg e; e.device = dev; e.n_threads = cfg.n_threads; e.verbose = vb;
        gsv_wns1_cfg w; w.device = dev; w.n_threads = cfg.n_threads; w.verbose = vb;

        s.cond = gsv_cond::load(s.pick(cfg.cond_file, "gsv-cond-f16.gguf"), c);
        s.encp = gsv_encp::load(s.pick(cfg.cond_file, "gsv-cond-f16.gguf"), e);
        s.wns1 = gsv_wns1::load(s.pick(cfg.cond_file, "gsv-cond-f16.gguf"), w);
        if (!s.cond || !s.encp || !s.wns1) {
            fprintf(stderr, "[gsv_engine] 条件段加载失败 (cond/encp/wns1)\n");
            delete m; return nullptr;
        }
    }

    {
        gsv_dit_cfg d; d.device = dev; d.verbose = vb;
        s.dit = gsv_dit::load(s.pick(cfg.dit_file, "gsv-dit-f16all.gguf"), d);
        if (!s.dit) { fprintf(stderr, "[gsv_engine] DiT 加载失败\n"); delete m; return nullptr; }
    }

    {
        const std::string vpath = s.pick(cfg.vocoder_file, "gsv-vocoder-f32.gguf");
        gsv_vocoder_ggml_cfg g; g.device = dev; g.n_threads = cfg.n_threads; g.verbose = vb;
        s.vgm = gsv_vocoder_ggml::load(vpath, g);
        if (!s.vgm) {
            fprintf(stderr, "[gsv_engine] vocoder load failed (%s)\n", vpath.c_str());
            delete m; return nullptr;
        }
    }
    s.ready = true;
    if (vb)
        printf("[gsv_engine] ready: ggml=%s vocoder=ggml(%s)\n",
               dev.empty() ? "cpu" : dev.c_str(), s.vgm->device_name());
    return m;
}

static bool gsv_read_svge_file(const std::string & path, std::vector<float> & out) {
    FILE * fp = gsvpath::open_read(path);
    if (!fp) return false;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
    const long n = ftell(fp);
    if (n <= 0 || (n % 4) != 0) { fclose(fp); return false; }
    rewind(fp);
    out.resize((size_t) (n / 4));
    const size_t got = fread(out.data(), sizeof(float), out.size(), fp);
    fclose(fp);
    if (got != out.size()) { out.clear(); return false; }
    return true;
}

bool gsv_engine::prep_reference(const std::string & wav_path,
                                std::vector<int32_t> & prompt_codes,
                                std::vector<float> & ge,
                                std::vector<float> & mel2, int & mel2_T,
                                const std::string & svge_path) {
    impl & s = *p;
    prompt_codes.clear(); ge.clear(); mel2.clear(); mel2_T = 0;
    if (!s.ready) return false;

    std::vector<float> raw;
    int sr = 0;
    if (!gsv_wav_load(wav_path, raw, sr)) {
        fprintf(stderr, "[gsv_engine] 读不到 %s\n", wav_path.c_str());
        return false;
    }

    std::vector<float> w16;
    gsv_refcode::resample_librosa(raw.data(), (int64_t) raw.size(), sr, 16000, w16);
    const int zero_tail = (int) (32000 * 0.3);
    std::vector<float> fed(w16.size() + (size_t) zero_tail, 0.0f);
    if (!w16.empty()) std::memcpy(fed.data(), w16.data(), w16.size() * sizeof(float));
    std::vector<float> hout;
    const bool hok = s.hub ? s.hub->encode(fed.data(), (int) fed.size(), hout)
                           : s.dhub->encode(fed.data(), (int) fed.size(), hout);
    if (!hok) {
        fprintf(stderr, "[gsv_engine] HuBERT(%s) 编码失败\n", s.hub_fe.c_str());
        return false;
    }
    const int Th = (int) (hout.size() / 768);
    std::vector<float> ssl((size_t) 768 * Th);
    for (int d = 0; d < 768; d++)
        for (int t = 0; t < Th; t++) ssl[(size_t) d * Th + t] = hout[(size_t) d + (size_t) 768 * t];
    if (!s.is_v2) {
        if (!s.rc->codes_from_ssl(ssl.data(), Th, prompt_codes)) {
            fprintf(stderr, "[gsv_engine] refcode (ssl_proj + RVQ) 失败\n");
            return false;
        }
    } else if (!s.s2->codes_from_ssl(ssl.data(), Th, prompt_codes)) {
        fprintf(stderr, "[gsv_engine] v2 ssl_proj + VQ 失败\n");
        return false;
    }

    bool have_svge = false;
    if (s.is_v2) {
        std::vector<float> pre;
        const std::string svge = svge_path.empty() ? (wav_path + ".svge") : svge_path;
        if (gsv_read_svge_file(svge, pre) && pre.size() == 1536) {
            ge = std::move(pre);
            have_svge = true;
            if (s.cfg.verbose)
                printf("[gsv_engine] prep_reference: loaded %s (1536 floats = ge_style[1024]+ge_enc[512])\n",
                       svge.c_str());
        } else {
            fprintf(stderr, "[gsv_engine] 注意: 未找到有效的 %s；v2ProPlus 需要该文件（运行 precompute_v2pp_ge.py）。"
                            "尝试旧 ref_enc 路径（仅 v2/v2Pro 兼容，v2ProPlus 不可用）。\n", svge.c_str());
        }
    }
    if (!have_svge) {

        std::vector<float> spec704;
        int Ts = 0;
        if (!gsv_refspec_wav(raw.data(), (int64_t) raw.size(), sr, spec704, Ts, true)) {
            fprintf(stderr, "[gsv_engine] refer_audio_spec 失败\n");
            return false;
        }
        std::vector<float> spec_gg((size_t) 704 * Ts), fm((size_t) Ts, 1.0f);
        for (int c = 0; c < 704; c++)
            for (int t = 0; t < Ts; t++) spec_gg[(size_t) c + (size_t) t * 704] = spec704[(size_t) c * Ts + t];
        if (!s.re->encode(spec_gg.data(), fm.data(), Ts, ge)) {
            fprintf(stderr, "[gsv_engine] ref_enc 失败\n");
            return false;
        }
    }

    if (!s.is_v2) {
        std::vector<float> w32;
        gsv_resample(raw.data(), (int64_t) raw.size(), sr, 32000, w32);
        gsv_mel_cfg mc; mc.n_threads = s.cfg.n_threads > 0 ? s.cfg.n_threads : 8;
        gsv_mel mel(mc);
        if (!mel.forward_norm(w32.data(), (int64_t) w32.size(), mel2, mel2_T)) {
            fprintf(stderr, "[gsv_engine] mel_fn_v4 失败\n");
            return false;
        }
    } else {
        mel2.clear();
        mel2_T = 0;
    }
    if (s.cfg.verbose)
        printf("[gsv_engine] prep_reference: codes=%zu ge[%zu] mel2[100,%d]\n",
               prompt_codes.size(), ge.size(), mel2_T);
    return true;
}

bool gsv_engine::bert_feature(const std::vector<int32_t> & ids,
                              const std::vector<int32_t> & word2ph,
                              std::vector<float> & feat1024) {
    impl & s = *p;
    feat1024.clear();
    if (!s.ready || ids.empty() || word2ph.empty()) return false;

    std::vector<float> feat;
    s.bert->encode_feat(ids.data(), (int) ids.size(), feat);
    const int N = (int) word2ph.size();
    if ((int) feat.size() != s.bert->hidden() * N) {
        fprintf(stderr, "[gsv_engine] bert 特征长度 %zu != 1024*%d (ids=%zu)\n",
                feat.size(), N, ids.size());
        return false;
    }

    int64_t P = 0;
    for (int v : word2ph) P += v;
    feat1024.assign((size_t) 1024 * (size_t) P, 0.0f);
    size_t at = 0;
    for (int i = 0; i < N; i++) {
        for (int r = 0; r < word2ph[(size_t) i]; r++) {
            for (int k = 0; k < 1024; k++)
                feat1024[(size_t) k * (size_t) P + at] = feat[(size_t) k * N + (size_t) i];
            at++;
        }
    }
    return true;
}

bool gsv_engine::bert_feature_batch(const std::vector<std::vector<int32_t>> & ids,
                                    const std::vector<std::vector<int32_t>> & word2ph,
                                    std::vector<std::vector<float>> & feat1024s) {
    impl & s = *p;
    const int B = (int) ids.size();
    feat1024s.assign((size_t) B, {});
    if (!s.ready || B == 0 || word2ph.size() != ids.size()) return B == 0 && s.ready;
    int Tmax = 0;
    for (int b = 0; b < B; b++) {
        if (ids[b].empty() || ids[b].size() != word2ph[b].size() + 2) {
            fprintf(stderr, "[gsv_engine] bert_feature_batch: bad input lengths at %d\n", b);
            return false;
        }
        Tmax = std::max(Tmax, (int) ids[b].size());
    }
    std::vector<int32_t> flat((size_t) B * (size_t) Tmax, 0);
    std::vector<int> lens((size_t) B, 0);
    for (int b = 0; b < B; b++) {
        std::memcpy(flat.data() + (size_t) b * Tmax, ids[b].data(), ids[b].size() * sizeof(int32_t));
        lens[b] = (int) ids[b].size();
    }
    std::vector<std::vector<float>> token_feats;
    if (!s.bert->encode_feat_batch(B, flat.data(), lens.data(), Tmax, token_feats)) return false;
    for (int b = 0; b < B; b++) {
        const int N = (int) word2ph[b].size();
        if ((int) token_feats[b].size() != s.bert->hidden() * N) {
            fprintf(stderr, "[gsv_engine] bert_feature_batch: bad feature length at %d\n", b);
            return false;
        }
        int64_t P = 0;
        for (int v : word2ph[b]) P += v;
        std::vector<float> & dst = feat1024s[b];
        dst.assign((size_t) 1024 * (size_t) P, 0.0f);
        size_t at = 0;
        for (int i = 0; i < N; i++) {
            for (int r = 0; r < word2ph[b][i]; r++) {
                for (int k = 0; k < 1024; k++)
                    dst[(size_t) k * (size_t) P + at] = token_feats[b][(size_t) k * N + (size_t) i];
                at++;
            }
        }
    }
    return true;
}

bool gsv_engine::ar_generate(const std::vector<int32_t> & phones,
                             const std::vector<float> & bert,
                             const std::vector<int32_t> & prompt_phones,
                             const std::vector<float> & prompt_bert,
                             const std::vector<int32_t> & prompt_codes,
                             int max_steps, int early_stop, uint64_t seed,
                             std::vector<int32_t> & sem,
                             const gsv_sampler_cfg * sampler) {
    impl & s = *p;
    sem.clear();
    if (!s.ready || phones.empty()) return false;
    if (!bert.empty() && bert.size() != (size_t) 1024 * phones.size()) {
        fprintf(stderr, "[gsv_engine] bert 尺寸 %zu != 1024*%zu\n", bert.size(), phones.size());
        return false;
    }
    if (prompt_phones.empty()) {
        fprintf(stderr, "[gsv_engine] prompt_phones 为空: repo 的 AR 输入是 "
                        "参考文本音素 ++ 目标文本音素 (TTS.py:1017)\n");
        return false;
    }
    if (!prompt_bert.empty() && prompt_bert.size() != (size_t) 1024 * prompt_phones.size()) {
        fprintf(stderr, "[gsv_engine] prompt_bert 尺寸 %zu != 1024*%zu\n",
                prompt_bert.size(), prompt_phones.size());
        return false;
    }

    gsv_ar_request req;
    req.phones.reserve(prompt_phones.size() + phones.size());
    req.phones.insert(req.phones.end(), prompt_phones.begin(), prompt_phones.end());
    req.phones.insert(req.phones.end(), phones.begin(), phones.end());

    {
        const int Pp = (int) prompt_phones.size();
        const int Pt = (int) phones.size();
        const int P = Pp + Pt;
        req.bert.assign((size_t) 1024 * (size_t) P, 0.0f);
        for (int k = 0; k < 1024; k++) {
            if (!prompt_bert.empty())
                std::memcpy(req.bert.data() + (size_t) k * P, prompt_bert.data() + (size_t) k * Pp,
                            (size_t) Pp * sizeof(float));
            if (!bert.empty())
                std::memcpy(req.bert.data() + (size_t) k * P + Pp, bert.data() + (size_t) k * Pt,
                            (size_t) Pt * sizeof(float));
        }
    }
    req.prompt = prompt_codes;

    gsv_sampler_cfg sc = sampler ? *sampler : gsv_sampler_cfg();
    auto res = s.ar->generate({ req }, sc, seed, early_stop, max_steps);
    if (res.tokens.empty()) { fprintf(stderr, "[gsv_engine] AR 生成返回空\n"); return false; }
    const std::vector<int32_t> & all = res.tokens[0];
    const size_t skip = std::min(prompt_codes.size(), all.size());
    sem.assign(all.begin() + skip, all.end());
    if (s.cfg.verbose)
        printf("[gsv_engine] ar_generate: x=%zu(=prompt %zu + target %zu) prompt_codes=%zu -> sem=%zu\n",
               req.phones.size(), prompt_phones.size(), phones.size(), prompt_codes.size(), sem.size());
    return true;
}

bool gsv_engine::ar_generate_batch(const std::vector<ar_batch_item> & items,
                                   const std::vector<int32_t> & prompt_phones,
                                   const std::vector<float> & prompt_bert,
                                   const std::vector<int32_t> & prompt_codes,
                                   int max_steps, int early_stop, uint64_t seed,
                                   std::vector<std::vector<int32_t>> & sems,
                                   const std::vector<uint64_t> * seeds,
                                   const gsv_sampler_cfg * sampler) {
    impl & s = *p;
    sems.assign(items.size(), {});
    if (!s.ready || items.empty()) return false;
    if (prompt_phones.empty()) {
        fprintf(stderr, "[gsv_engine] ar_generate_batch: prompt_phones is empty\n");
        return false;
    }
    if (!prompt_bert.empty() && prompt_bert.size() != (size_t) 1024 * prompt_phones.size()) {
        fprintf(stderr, "[gsv_engine] ar_generate_batch: prompt_bert size mismatch\n");
        return false;
    }

    std::vector<gsv_ar_request> reqs;
    reqs.reserve(items.size());
    for (const auto & it : items) {
        if (it.phones.empty()) return false;
        if (!it.bert.empty() && it.bert.size() != (size_t) 1024 * it.phones.size()) {
            fprintf(stderr, "[gsv_engine] ar_generate_batch: item bert size mismatch\n");
            return false;
        }
        const int Pp = (int) prompt_phones.size();
        const int Pt = (int) it.phones.size();
        const int P = Pp + Pt;
        gsv_ar_request req;
        req.phones.reserve((size_t) P);
        req.phones.insert(req.phones.end(), prompt_phones.begin(), prompt_phones.end());
        req.phones.insert(req.phones.end(), it.phones.begin(), it.phones.end());
        req.bert.assign((size_t) 1024 * (size_t) P, 0.0f);
        for (int k = 0; k < 1024; k++) {
            if (!prompt_bert.empty())
                std::memcpy(req.bert.data() + (size_t) k * P, prompt_bert.data() + (size_t) k * Pp,
                            (size_t) Pp * sizeof(float));
            if (!it.bert.empty())
                std::memcpy(req.bert.data() + (size_t) k * P + Pp, it.bert.data() + (size_t) k * Pt,
                            (size_t) Pt * sizeof(float));
        }
        req.prompt = prompt_codes;
        reqs.push_back(std::move(req));
    }

    gsv_sampler_cfg sc = sampler ? *sampler : gsv_sampler_cfg();
    auto res = s.ar->generate(reqs, sc, seed, early_stop, max_steps, nullptr, seeds);
    if (res.tokens.size() != reqs.size()) {
        fprintf(stderr, "[gsv_engine] ar_generate_batch: got %zu/%zu sequences\n",
                res.tokens.size(), reqs.size());
        return false;
    }
    for (size_t i = 0; i < reqs.size(); i++) {
        const std::vector<int32_t> & all = res.tokens[i];
        const size_t skip = std::min(prompt_codes.size(), all.size());
        sems[i].assign(all.begin() + skip, all.end());
    }

    s.ar->release_cache();
    if (s.cfg.verbose)
        printf("[gsv_engine] ar_generate_batch: %zu seqs, prompt %zu + target (first %zu) -> sem %zu\n",
               reqs.size(), prompt_phones.size(), items[0].phones.size(), sems[0].size());
    return true;
}

bool gsv_engine::synthesize_mel(const std::vector<int32_t> & sem,
                                const std::vector<int32_t> & phones,
                                const std::vector<int32_t> & prompt_codes,
                                const std::vector<int32_t> & prompt_phones,
                                const std::vector<float> & ge,
                                const std::vector<float> & mel2, int mel2_T,
                                int steps, float cfg, uint64_t seed,
                                std::vector<float> & mel, int & mel_T, double speed, int skip_steps) {
    impl & s = *p;
    mel.clear();
    mel_T = 0;
    if (!s.ready || sem.empty() || prompt_codes.empty() || mel2_T <= 0) return false;
    if (ge.size() != (size_t) TXT_DIM) {
        fprintf(stderr, "[gsv_engine] ge 尺寸 %zu != %d\n", ge.size(), TXT_DIM);
        return false;
    }
    if (mel2.size() != (size_t) MEL_DIM * (size_t) mel2_T) {
        fprintf(stderr, "[gsv_engine] mel2 尺寸 %zu != %d*%d\n", mel2.size(), MEL_DIM, mel2_T);
        return false;
    }
    if (prompt_phones.empty()) {
        fprintf(stderr, "[gsv_engine] prompt_phones 为空: 参考侧 fea_ref 必须用**参考文本**的音素\n"
                        "(repo TTS.py::using_vocoder_synthesis 的 decode_encp(prompt_sem, prompt_phones, ...));\n"
                        "传目标文本的音素会让 DiT 的参考条件全错\n");
        return false;
    }

    std::vector<float> fea_ref, fea_todo;
    const std::string diag_dir = getenv("GSV_ENGINE_DUMP") ? getenv("GSV_ENGINE_DUMP") : "";
    const auto t_cond0 = std::chrono::steady_clock::now();

    const float * fea_ref_ptr = nullptr;
    int fea_ref_len = 0;
    s.fea_hit_last = 0;
    if (diag_dir.empty()) {
        const uint64_t fk = impl::fea_key(prompt_codes, prompt_phones, ge);
        for (auto & e : s.fea_cache) {
            if (e.key == fk) { fea_ref_ptr = e.fea.data(); fea_ref_len = (int) e.fea.size(); break; }
        }
        if (fea_ref_ptr) {
            s.fea_hits++;
            s.fea_hit_last = 1;
        } else {
            s.fea_misses++;
            if (!s.decode_encp_run(prompt_codes, prompt_phones, ge, fea_ref, nullptr)) {
                fprintf(stderr, "[gsv_engine] decode_encp(参考侧) 失败\n");
                return false;
            }
            fea_ref_ptr = fea_ref.data();
            fea_ref_len = (int) fea_ref.size();
            s.fea_cache.push_front(impl::fea_entry{fk, fea_ref});
            while (s.fea_cache.size() > impl::kFeaCacheCap) s.fea_cache.pop_back();
        }
    } else {
        if (!s.decode_encp_run(prompt_codes, prompt_phones, ge, fea_ref, &diag_dir)) {
            fprintf(stderr, "[gsv_engine] decode_encp(参考侧) 失败\n");
            return false;
        }
        fea_ref_ptr = fea_ref.data();
        fea_ref_len = (int) fea_ref.size();
    }

    if (!s.decode_encp_run(sem, phones, ge, fea_todo, nullptr, speed)) {
        fprintf(stderr, "[gsv_engine] decode_encp(目标侧) 失败\n");
        return false;
    }
    s.last_cond_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cond0).count();
    const auto t_dit0 = std::chrono::steady_clock::now();

    const int R = fea_ref_len / TXT_DIM;
    const int N = (int) (fea_todo.size() / TXT_DIM);

    if (const char * dd = getenv("GSV_ENGINE_DUMP")) {
        auto wr = [&](const char * n, const void * p, size_t bytes) {
            FILE * f = fopen((std::string(dd) + "/" + n).c_str(), "wb");
            if (f) { fwrite(p, 1, bytes, f); fclose(f); }
        };
        wr("fea_ref.f32", fea_ref.data(), fea_ref.size() * 4);
        wr("fea_todo.f32", fea_todo.data(), fea_todo.size() * 4);
        wr("mel2.f32", mel2.data(), mel2.size() * 4);
        wr("sem.i32", sem.data(), sem.size() * 4);
        wr("prompt_codes.i32", prompt_codes.data(), prompt_codes.size() * 4);
        wr("prompt_phones.i32", prompt_phones.data(), prompt_phones.size() * 4);
        wr("phones.i32", phones.data(), phones.size() * 4);
        wr("ge.f32", ge.data(), ge.size() * 4);
        printf("[gsv_engine] dumped DiT inputs to %s (R=%d N=%d melT=%d)\n", dd, R, N, mel2_T);
    }

    std::vector<float> mel_out;
    bool dit_ok = false;
    try {
        dit_ok = s.dit->synthesize(fea_ref_ptr, R, fea_todo.data(), N, mel2.data(), mel2_T,
                                   steps, cfg, seed, 0, nullptr, mel_out, skip_steps);
    } catch (const std::exception & e) {
        fprintf(stderr, "[gsv_engine] DiT threw: %s (R=%d N=%d mel2T=%d steps=%d)\n", e.what(), R, N,
                mel2_T, steps);
        return false;
    }
    if (!dit_ok) {
        fprintf(stderr, "[gsv_engine] DiT synthesize 失败\n");
        return false;
    }
    s.last_dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit0).count();
    const int Nmel = (int) (mel_out.size() / MEL_DIM);
    if (Nmel <= 0) { fprintf(stderr, "[gsv_engine] DiT 输出为空\n"); return false; }
    if (const char * dd = getenv("GSV_ENGINE_DUMP")) {
        const std::string dir(dd);
        FILE * f = fopen((dir + "/mel_out.f32").c_str(), "wb");
        if (f) { fwrite(mel_out.data(), 4, mel_out.size(), f); fclose(f); }

        const int Tdump = s.dit->cur_T();
        gsv_rng rng(seed ? seed : 1);
        std::vector<float> noise((size_t) MEL_DIM * (size_t) Tdump);
        for (size_t i = 0; i < noise.size(); i++) {
            float u1 = rng.uniform01();
            const float u2 = rng.uniform01();
            if (u1 < 1e-30f) u1 = 1e-30f;
            noise[i] = sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2) * 0.875f;
        }
        f = fopen((dir + "/noise.f32").c_str(), "wb");
        if (f) { fwrite(noise.data(), 4, noise.size(), f); fclose(f); }

        std::vector<float> vel((size_t) MEL_DIM * (size_t) Tdump);
        f = fopen((dir + "/vels.f32").c_str(), "wb");
        if (f) {
            const float st = 1.0f / (float) steps;
            const int P = s.dit->cur_prompt_T();
            for (int j = 0; j < steps; j++) {
                const float t = (float) j * st;
                if (!s.dit->velocity(noise.data(), t, false, vel.data())) break;

                for (int c = 0; c < MEL_DIM; c++)
                    fwrite(vel.data() + (size_t) c * Tdump + P, 4, (size_t) (Tdump - P), f);

                if (j == 0) {
                    for (const char * nm : { "dbg_x_lin", "dbg_convpos", "dbg_b0_norm",
                                             "dbg_b0_scale_msa", "dbg_b0_shift_msa",
                                             "dbg_b0_attn", "dbg_b0_ff", "dbg_b0_out",
                                             "dbg_b21_out", "dbg_norm_out" }) {
                        std::vector<float> v;
                        if (s.dit->debug_read(nm, v) && !v.empty()) {
                            FILE * g = fopen((dir + "/" + nm + ".f32").c_str(), "wb");
                            if (g) { fwrite(v.data(), 4, v.size(), g); fclose(g); }
                        }
                    }
                }
            }
            fclose(f);
            printf("[gsv_engine] dumped %d 步 vel + step0 逐层探针 (prompt_T=%d)\n", steps, P);
        }
    }

    mel = std::move(mel_out);
    mel_T = Nmel;
    if (s.cfg.verbose)
        printf("[gsv_engine] synthesize_mel: fea_ref[512,%d] fea_todo[512,%d] -> mel[100,%d]\n", R, N, Nmel);
    return true;
}

bool gsv_engine::vocode_mel(const std::vector<float> & mel, int mel_T, std::vector<float> & wav) {
    impl & s = *p;
    wav.clear();

    gsvprog::begin(4, 1);
    std::lock_guard<std::mutex> vl(s.voc_mu);
    if (!s.ready || mel_T <= 0 || mel.size() != (size_t) MEL_DIM * (size_t) mel_T) return false;
    std::vector<float> mel_dn((size_t) MEL_DIM * (size_t) mel_T);
    for (int i = 0; i < MEL_DIM * mel_T; i++) mel_dn[(size_t) i] = gsv_denorm_spec(mel[(size_t) i]);
    if (!s.vgm->forward(mel_dn.data(), mel_T, wav)) {
        fprintf(stderr, "[gsv_engine] vocoder failed\n");
        return false;
    }
    return true;
}

bool gsv_engine::synthesize(const std::vector<int32_t> & sem,
                            const std::vector<int32_t> & phones,
                            const std::vector<int32_t> & prompt_codes,
                            const std::vector<int32_t> & prompt_phones,
                            const std::vector<float> & ge,
                            const std::vector<float> & mel2, int mel2_T,
                            int steps, float cfg, uint64_t seed,
                            std::vector<float> & wav, double speed, int skip_steps) {
    impl & s = *p;

    if (s.is_v2) {
        wav.clear();
        if (!s.ready || !s.s2) return false;
        if (sem.empty()) return false;

        const float * ge_style = ge.data();
        const float * ge_enc = nullptr;
        if (ge.size() == 1536) {
            ge_style = ge.data();
            ge_enc = ge.data() + 1024;
        } else if (ge.size() == 512) {
            ge_style = ge.data();
            ge_enc = ge.data();
        } else {
            fprintf(stderr, "[gsv_engine] v2 ge 尺寸 %zu 不受支持（需要 512 或 1536；v2ProPlus 见 <ref>.svge）\n",
                    ge.size());
            return false;
        }
        if (phones.empty()) {
            fprintf(stderr, "[gsv_engine] phones 为空: v2 的 enc_p 需要目标文本音素\n");
            return false;
        }
        if (!mel2_T) {  }
        const auto t0 = std::chrono::steady_clock::now();
        if (!s.s2->synthesize(sem.data(), (int) sem.size(), phones.data(), (int) phones.size(),
                              ge_style, wav, speed, seed, s.v2_noise, nullptr, 0, ge_enc)) {
            fprintf(stderr, "[gsv_engine] v2 synthesize 失败\n");
            return false;
        }
        double e_ms = 0, f_ms = 0, d_ms = 0;
        s.s2->last_stage_ms(e_ms, f_ms, d_ms);
        s.last_cond_ms = e_ms;
        s.last_dit_ms = f_ms + d_ms;
        const double tot = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        const double dur = wav.size() / (double) (s.s2->sample_rate() > 0 ? s.s2->sample_rate() : 32000);
        if (s.cfg.verbose)
            printf("[gsv_engine] v2 synthesize: sem=%zu phones=%zu -> wav[%zu] %.2fs "
                   "(enc_p %.1f + flow %.1f + dec %.1f ms, total %.1f ms, RTF %.3f)\n",
                   sem.size(), phones.size(), wav.size(), dur, e_ms, f_ms, d_ms, tot,
                   dur > 0 ? tot / 1000.0 / dur : 0.0);
        (void) steps; (void) cfg; (void) skip_steps;
        return true;
    }
    std::vector<float> mel;
    int mel_T = 0;
    if (!synthesize_mel(sem, phones, prompt_codes, prompt_phones, ge, mel2, mel2_T, steps, cfg, seed,
                        mel, mel_T, speed, skip_steps))
        return false;
    return vocode_mel(mel, mel_T, wav);
}
