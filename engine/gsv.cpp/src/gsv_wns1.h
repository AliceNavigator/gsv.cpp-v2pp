#pragma once
#include <cstdint>
#include <string>
#include <vector>
struct gsv_wns1_cfg {
    int  n_threads = 0;
    bool verbose   = false;
    std::string device;
};
class gsv_wns1 {
public:
    static gsv_wns1 * load(const std::string & gguf_path, const gsv_wns1_cfg & cfg);
    ~gsv_wns1();

    bool encode(const float * fea, const float * ge, int T, int len, std::vector<float> & out);
    int hidden() const { return 512; }
private:
    gsv_wns1();
    struct impl;
    impl * p;
    friend void wns1_build_graph(impl & s);
};

