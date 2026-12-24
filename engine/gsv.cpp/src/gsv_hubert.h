#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gsv_hubert_cfg {
    int  n_threads = 0;
    bool verbose   = false;
    std::string device;
};

class gsv_hubert {
public:
    static gsv_hubert * load(const std::string & gguf_path, const gsv_hubert_cfg & cfg);
    ~gsv_hubert();

    bool encode(const float * audio_norm, int n_samples, std::vector<float> & out);

    int  hidden() const;
    int  n_frames() const;

private:
    gsv_hubert();
    struct impl;
    impl * p;
};
