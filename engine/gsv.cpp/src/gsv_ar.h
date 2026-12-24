#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gsv_sampler.h"

struct gsv_ar_request {
    std::vector<int32_t> phones;
    std::vector<float>   bert;
    std::vector<int32_t> prompt;
};

struct gsv_ar_cfg {
    int  n_threads  = 0;
    int  max_batch  = 8;
    bool verbose    = false;
    std::string device;
    bool disable_coopmat2 = true;

};

struct gsv_ar_result {
    std::vector<std::vector<int32_t>> tokens;
    std::vector<int> lens;
};

class gsv_ar {
public:
    static gsv_ar * load(const std::string & gguf_path, const gsv_ar_cfg & cfg);
    ~gsv_ar();

    int hidden_dim()          const;
    int vocab_size()          const;
    int eos()                 const;
    int bert_dim()            const;
    int prompt_len_expected() const;

    gsv_ar_result generate(const std::vector<gsv_ar_request> & reqs,
                           const gsv_sampler_cfg & sampler,
                           uint64_t seed_base,
                           int early_stop_num = -1,
                           int max_steps = 1500,
                           const std::vector<int32_t> * oracle_tokens = nullptr,
                           const std::vector<uint64_t> * seeds = nullptr);

    void first_logits(const std::vector<gsv_ar_request> & reqs, std::vector<float> & logits_out);

    void release_cache();

private:
    gsv_ar();
    struct impl;
    impl * p;
};
