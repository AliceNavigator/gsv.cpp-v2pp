#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gsv_refenc_cfg {
    int  n_threads = 0;
    bool verbose   = false;
    std::string device;
};

class gsv_refenc {
public:
    static gsv_refenc * load(const std::string & gguf_path, const gsv_refenc_cfg & cfg);
    ~gsv_refenc();

    int in_dim()  const;
    int out_dim() const;

    bool encode(const float * spec, const float * frame_mask, int T, std::vector<float> & ge);

private:
    gsv_refenc();
    struct impl;
    impl * p;
};
