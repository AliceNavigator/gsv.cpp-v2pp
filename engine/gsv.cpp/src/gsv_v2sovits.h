#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gsv_v2sovits_cfg {
    int n_threads = 0;
    bool verbose = false;
    std::string device;

    std::string encp_file;
};

class gsv_v2sovits {
public:
    static gsv_v2sovits * load(const std::string & gguf_path, const gsv_v2sovits_cfg & cfg);
    ~gsv_v2sovits();

    const std::string & version() const;
    int sample_rate() const;
    int upsample() const;
    int codebook_size() const;
    int hidden() const;
    int gin_channels() const;
    int frame_rate() const;

    bool codes_from_ssl(const float * ssl, int T, std::vector<int32_t> & codes);

    void decode_codes(const int32_t * codes, int Tc, std::vector<float> & q768) const;

    bool encode_p(const int32_t * codes, int Tc, const int32_t * phones, int n_phones,
                  const float * ge, std::vector<float> & m, std::vector<float> & logs, int & T,
                  double speed = 1.0);

    bool flow_reverse(const float * zp, int T, const float * ge, std::vector<float> & z);

    bool decode_wav(const float * z, int T, const float * ge, std::vector<float> & wav);

    bool synthesize(const int32_t * codes, int Tc, const int32_t * phones, int n_phones,
                    const float * ge, std::vector<float> & wav,
                    double speed = 1.0, uint64_t seed = 0, float noise_scale = 0.5f,
                    const float * zp_override = nullptr, int T_override = 0,
                    const float * ge_enc = nullptr);

    void last_stage_ms(double & encp_ms, double & flow_ms, double & dec_ms) const;

private:
    gsv_v2sovits();
    struct impl;
    impl * p;
};
