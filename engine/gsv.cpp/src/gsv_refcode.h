#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gsv_refcode_cfg {
    int  n_threads = 0;
    bool verbose   = false;
    std::string device;
};

class gsv_refcode {
public:
    static gsv_refcode * load(const std::string & gguf_path, const gsv_refcode_cfg & cfg);
    ~gsv_refcode();

    int ssl_dim() const;
    int bins()    const;

    bool codes_from_ssl(const float * ssl, int T, std::vector<int32_t> & codes,
                        std::vector<float> * z_out = nullptr);

    static bool load_filter_table(const std::string & bin_path);
    static void resample_librosa(const float * x, int64_t n, int sr_in, int sr_out,
                                 std::vector<float> & out);

private:
    gsv_refcode();
    struct impl;
    impl * p;
};
