#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gsv_cond_cfg {
    int  n_threads = 0;
    bool verbose   = false;
    std::string device;
};

class gsv_cond {
public:
    static gsv_cond * load(const std::string & gguf_path, const gsv_cond_cfg & cfg);
    ~gsv_cond();

    int rvq_dim()  const;
    int rvq_bins() const;

    void rvq_decode(const int32_t * codes, int T, bool upsample_x2, std::vector<float> & out);

    int bridge_in_dim()  const;
    int bridge_out_dim() const;

    void bridge_run(const float * x, int T, bool upsample_x2, std::vector<float> & out);

private:
    gsv_cond();
    struct impl;
    impl * p;
};
