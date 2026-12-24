#pragma once

#include <string>
#include <vector>

struct gsv_vocoder_ggml_cfg {
    std::string device;
    int  n_threads = 0;
    bool verbose = false;
};

class gsv_vocoder_ggml {
public:
    static gsv_vocoder_ggml * load(const std::string & gguf_path, const gsv_vocoder_ggml_cfg & cfg);
    ~gsv_vocoder_ggml();
    gsv_vocoder_ggml(const gsv_vocoder_ggml &) = delete;
    gsv_vocoder_ggml & operator=(const gsv_vocoder_ggml &) = delete;

    int mel_dim() const;
    int upsample() const;
    int sample_rate() const;
    const char * device_name() const;

    bool forward(const float * mel, int T, std::vector<float> & wav);

private:
    gsv_vocoder_ggml();
    struct impl;
    impl * p;
};
