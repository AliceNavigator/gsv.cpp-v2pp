#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gsv_bert_cfg {
    int  n_threads = 0;
    bool verbose   = false;
    std::string device;
    int  feat_cache = 0;
};

class gsv_bert {
public:
    static gsv_bert * load(const std::string & gguf_path, const gsv_bert_cfg & cfg);
    ~gsv_bert();

    int hidden()      const;
    int layers_used() const;
    int max_pos()     const;

    void encode(const int32_t * ids, int T, std::vector<float> & features);

    void encode_feat(const int32_t * ids, int T, std::vector<float> & feat);

    void encode_feat_cached(const int32_t * ids, int T, std::vector<float> & feat);
    void feat_cache_stats(int & hits, int & misses) const;

    bool encode_feat_batch(int B, const int32_t * ids_flat, const int * lens, int Tmax,
                           std::vector<std::vector<float>> & feats);

    void encode_layers(const int32_t * ids, int T, std::vector<float> & features,
                       std::vector<std::vector<float>> & per_layer);

private:
    gsv_bert();
    struct impl;
    impl * p;
};
