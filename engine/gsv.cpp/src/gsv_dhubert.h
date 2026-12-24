#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gsv_dhubert_cfg {
    int  n_threads = 0;
    bool verbose   = false;
    std::string device;

    std::string ffn_act = "relu";
};

class gsv_dhubert {
public:
    static gsv_dhubert * load(const std::string & gguf_path, const gsv_dhubert_cfg & cfg);
    ~gsv_dhubert();

    bool encode(const float * audio, int n_samples, std::vector<float> & out);

    int  hidden()   const;
    int  n_frames() const;
    int  frame_rate() const { return 50; }

private:
    gsv_dhubert();
    struct impl;
    impl * p;
};
