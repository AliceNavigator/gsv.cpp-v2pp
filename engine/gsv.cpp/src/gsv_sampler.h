#pragma once

#include <cmath>

#include <cstdint>
#include <vector>

struct gsv_sampler_cfg {
    int   top_k = 15;
    float top_p = 1.0f;
    float temperature = 1.0f;
    float repetition_penalty = 1.35f;
};

void gsv_logits_to_probs(const gsv_sampler_cfg & cfg,
                         float * logits, int V,
                         const int32_t * prev, int n_prev,
                         float * probs);

struct gsv_rng {
    uint64_t s;
    explicit gsv_rng(uint64_t seed = 0x9E3779B97F4A7C15ull) : s(seed ? seed : 1) {}
    uint64_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    float uniform01() { return (float)((next() >> 40) * (1.0 / 16777216.0)); }
    float exponential() { return -logf(1.0f - uniform01()); }
};

int gsv_argmax_probs_over_q(const float * probs, const float * q, int V);
int gsv_sample(const float * probs, int V, gsv_rng & rng, float * q_scratch );
