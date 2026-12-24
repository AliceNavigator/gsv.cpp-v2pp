#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gsv_sampler.h"
#include "gsv_dit.h"

struct gsv_engine_cfg {
    std::string device;
    std::string model_dir;

    std::string ar_file, cond_file, dit_file, bert_file, hubert_file, refcode_file, vocoder_file;
    std::string filter_file;

    std::string hubert_frontend;
    int  n_threads = 0;
    bool verbose    = false;

    std::string version;

    std::string s2_file;
    float v2_noise_scale = 0.5f;
};

class gsv_engine {
public:
    static gsv_engine * load(const gsv_engine_cfg & cfg);
    ~gsv_engine();

    bool prep_reference(const std::string & wav_path,
                        std::vector<int32_t> & prompt_codes,
                        std::vector<float> & ge,
                        std::vector<float> & mel2, int & mel2_T,
                        const std::string & svge_path = std::string());

    bool bert_feature(const std::vector<int32_t> & ids,
                      const std::vector<int32_t> & word2ph,
                      std::vector<float> & feat1024);

    bool bert_feature_batch(const std::vector<std::vector<int32_t>> & ids,
                            const std::vector<std::vector<int32_t>> & word2ph,
                            std::vector<std::vector<float>> & feat1024s);

    bool ar_generate(const std::vector<int32_t> & phones,
                     const std::vector<float> & bert,
                     const std::vector<int32_t> & prompt_phones,
                     const std::vector<float> & prompt_bert,
                     const std::vector<int32_t> & prompt_codes,
                     int max_steps, int early_stop, uint64_t seed,
                     std::vector<int32_t> & sem,
                     const gsv_sampler_cfg * sampler = nullptr);

    struct ar_batch_item {
        std::vector<int32_t> phones;
        std::vector<float>   bert;
    };
    bool ar_generate_batch(const std::vector<ar_batch_item> & items,
                           const std::vector<int32_t> & prompt_phones,
                           const std::vector<float> & prompt_bert,
                           const std::vector<int32_t> & prompt_codes,
                           int max_steps, int early_stop, uint64_t seed,
                           std::vector<std::vector<int32_t>> & sems,
                           const std::vector<uint64_t> * seeds = nullptr,
                           const gsv_sampler_cfg * sampler = nullptr);

    bool synthesize(const std::vector<int32_t> & sem,
                    const std::vector<int32_t> & phones,
                    const std::vector<int32_t> & prompt_codes,
                    const std::vector<int32_t> & prompt_phones,
                    const std::vector<float> & ge,
                    const std::vector<float> & mel2, int mel2_T,
                    int steps, float cfg, uint64_t seed,
                    std::vector<float> & wav,
                    double speed = 1.0, int skip_steps = 0);

    bool synthesize_mel(const std::vector<int32_t> & sem,
                        const std::vector<int32_t> & phones,
                        const std::vector<int32_t> & prompt_codes,
                        const std::vector<int32_t> & prompt_phones,
                        const std::vector<float> & ge,
                        const std::vector<float> & mel2, int mel2_T,
                        int steps, float cfg, uint64_t seed,
                        std::vector<float> & mel, int & mel_T,
                        double speed = 1.0, int skip_steps = 0);
    bool vocode_mel(const std::vector<float> & mel, int mel_T, std::vector<float> & wav);

    void set_dbcache(int fn, float threshold, int warmup, int downsample);
    int  dbcache_fn() const;

    void set_dit_alg(const gsv_dit_alg & a);
    gsv_dit_alg dit_alg() const;

    void dbcache_stats(int & hits, int & misses) const;

    void fea_cache_stats(int & hits, int & misses) const;

    void last_stage_ms(double & cond_ms, double & dit_ms) const;

    int  mel_dim()  const;
    int  text_dim() const;
    int  ar_vocab() const;

    const std::string & version() const;

    const std::string & hubert_frontend() const;

    int  sample_rate() const;

private:
    gsv_engine();
    struct impl;
    impl * p;
};
