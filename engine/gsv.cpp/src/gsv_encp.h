#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct gsv_encp_cfg {
    int  n_threads = 0;
    bool verbose   = false;
    std::string device;
};

class gsv_encp {
public:
    static gsv_encp * load(const std::string & gguf_path, const gsv_encp_cfg & cfg);
    ~gsv_encp();

    bool encode(const float * y, int T, const int32_t * text, int n_text,
                const float * ge, std::vector<float> & out_m, std::vector<float> & out_logs,
                std::vector<float> * out_y = nullptr, float speed = 1.0f);
    int hidden() const { return 192; }

private:
    gsv_encp();
    struct impl;
    impl * p;
};
