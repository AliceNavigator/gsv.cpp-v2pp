#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct gsv_mel_cfg {
    int   n_fft = 1280, win = 1280, hop = 320, n_mels = 100, sr = 32000;
    float fmin  = 0.0f;
    float fmax  = -1.0f;
    int   n_threads = 0;
};

bool gsv_wav_load(const std::string & path, std::vector<float> & out, int & sr);

void gsv_resample(const float * x, int64_t n, int sr_in, int sr_out, std::vector<float> & out);

inline float gsv_norm_spec(float x)   { return (x + 12.0f) / 14.0f * 2.0f - 1.0f; }
inline float gsv_denorm_spec(float x) { return (x + 1.0f) / 2.0f * 14.0f - 12.0f; }

static const int gsv_refenc_in_dim = 704;

struct gsv_spec_cfg {
    int   n_fft = 2048, win = 2048, hop = 640, sr = 32000;
    int   n_threads = 0;
};

class gsv_spec {
public:
    explicit gsv_spec(const gsv_spec_cfg & cfg);
    ~gsv_spec();

    const gsv_spec_cfg & cfg() const;
    static int n_bins(int n_fft) { return n_fft / 2 + 1; }
    int n_bins() const;
    int frames(int64_t n_samples) const;

    bool forward(const float * wav, int64_t n, std::vector<float> & spec, int & T) const;

private:
    struct impl;
    impl * p;
};

bool gsv_refspec_wav(const float * wav, int64_t n, int sr_in,
                     std::vector<float> & spec704, int & T, bool apply_maxx_norm = true);
bool gsv_refspec(const std::string & wav_path, std::vector<float> & spec704, int & T,
                 bool apply_maxx_norm = true, bool verbose = false);

class gsv_mel {
public:
    explicit gsv_mel(const gsv_mel_cfg & cfg);
    ~gsv_mel();

    const gsv_mel_cfg & cfg() const;
    int frames(int64_t n_samples) const;

    bool forward(const float * wav, int64_t n, std::vector<float> & mel, int & T) const;

    bool forward_norm(const float * wav, int64_t n, std::vector<float> & mel, int & T) const;

private:
    struct impl;
    impl * p;
};
