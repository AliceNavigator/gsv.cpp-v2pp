#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gsv_dit_cfg {
    int  n_threads = 0;
    bool verbose   = false;
    std::string device;

    int   dbcache_fn              = 0;
    float dbcache_threshold       = 0.08f;
    int   dbcache_warmup          = 8;
    int   dbcache_warmup_interval = 1;
    int   dbcache_max_cached      = -1;
    int   dbcache_max_cont        = -1;
    float dbcache_max_accum       = 0.0f;
    int   dbcache_downsample      = 4;

    int   alg_uncond_reuse = 0;
};

struct gsv_dit_alg {
    int   uncond_reuse  = 0;
};

class gsv_dit {
public:
    static gsv_dit * load(const std::string & gguf_path, const gsv_dit_cfg & cfg);
    ~gsv_dit();

    int mel_dim() const;
    int dim()     const;
    int depth()   const;

    bool prepare(const float * prompt_mel, const float * mu, int T, int x_lens, int P);
    int  cur_T() const;
    int  cur_prompt_T() const;

    bool velocity(const float * x_mel, float t, bool negative, float * vel);

    bool sample(const float * mu, const float * prompt, int P, int T, int steps, float cfg,
                uint64_t seed, const float * x0, std::vector<float> & mel_out, int skip_steps = 0);

    bool synthesize(const float * fea_ref, int R, const float * fea_todo, int N,
                    const float * mel_ref, int mel_ref_T, int steps, float cfg, uint64_t seed,
                    int block_override, const std::vector<const float *> * x0_chunks,
                    std::vector<float> & mel_out, int skip_steps = 0);

    static void time_sin(float t, float * out256);

    struct db_stats {
        int   steps;
        int   hits[2];
        int   misses[2];
        float last_fd[2];
        float acc[2];
    };
    void db_set_step(int j);
    void db_get_stats(db_stats & st) const;

    void set_dbcache(int fn, float threshold, int warmup, int downsample);
    int  dbcache_fn() const;

    void set_alg(const gsv_dit_alg & a);
    gsv_dit_alg alg() const;

    void debug_tables(std::vector<float> & cos_tab, std::vector<float> & sin_tab) const;

    bool debug_read(const char * name, std::vector<float> & out);

private:
    gsv_dit();
    struct impl;
    impl * p;
    int cur_T_ = 0;
    int cur_prompt_T_ = 0;
};
