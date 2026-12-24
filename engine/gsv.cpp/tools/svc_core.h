#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "httplib.h"
#include "json.hpp"

#define XXH_INLINE_ALL
#include "xxhash.h"

#include "gsv_engine.h"
#include "gsv_path.h"

namespace svc {

using json = nlohmann::json;
namespace fs = std::filesystem;

constexpr int kSampleRate = 48000;

struct SidecarCfg {
    std::string host = "127.0.0.1";
    int port = 9882;
};

struct BertSeg {
    std::vector<int32_t> ids;
    std::vector<int32_t> w2p;
    int start = 0;
};

struct G2POut {
    std::vector<int32_t> phones;
    std::vector<int32_t> word2ph;
    std::vector<int32_t> bert_ids;
    std::vector<BertSeg> bert_segs;
};

inline bool parse_host_port(const std::string & url, SidecarCfg & out) {
    std::string s = url;
    if (s.rfind("http://", 0) == 0) s = s.substr(7);
    if (s.rfind("https://", 0) == 0) s = s.substr(8);
    const size_t slash = s.find('/');
    if (slash != std::string::npos) s = s.substr(0, slash);
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos) { out.host = s; return !s.empty(); }
    out.host = s.substr(0, colon);
    out.port = std::atoi(s.substr(colon + 1).c_str());
    return !out.host.empty() && out.port > 0;
}

inline bool g_mock_sidecar = false;

inline bool sidecar_g2p(const SidecarCfg & sc, const std::string & text, const std::string & lang,
                        G2POut & out, std::string & err) {
    if (g_mock_sidecar) {
        out.phones = {1, 2, 3};
        out.word2ph = {1, 1, 1};
        out.bert_ids.clear();
        out.bert_segs.clear();
        return true;
    }
    httplib::Client cli(sc.host, sc.port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(180, 0);
    json req{{"text", text}, {"lang", lang}};
    auto res = cli.Post("/g2p", req.dump(), "application/json");
    if (!res) {
        err = "text sidecar 不可达 (" + sc.host + ":" + std::to_string(sc.port) + "): " +
              httplib::to_string(res.error());
        return false;
    }
    if (res->status != 200) {
        err = "text sidecar 返回 " + std::to_string(res->status) + ": " + res->body;
        return false;
    }
    try {
        const json j = json::parse(res->body);
        out.phones = j.at("phones").get<std::vector<int32_t>>();
        out.word2ph = j.at("word2ph").get<std::vector<int32_t>>();
        out.bert_ids = j.value("bert_ids", std::vector<int32_t>{});
        if (j.contains("bert_segs") && j["bert_segs"].is_array()) {
            for (const auto & s : j["bert_segs"]) {
                BertSeg seg;
                seg.ids = s.value("ids", std::vector<int32_t>{});
                seg.w2p = s.value("w2p", std::vector<int32_t>{});
                seg.start = s.value("start", 0);
                if (!seg.ids.empty() && !seg.w2p.empty()) out.bert_segs.push_back(seg);
            }
        }
    } catch (const std::exception & e) {
        err = std::string("text sidecar 响应解析失败: ") + e.what();
        return false;
    }

    bool any_phone = false;
    for (const int32_t id : out.phones) {
        if (id > 3) { any_phone = true; break; }
    }
    if (!any_phone) {
        err = "text produced no phonemes (lang='" + lang +
              "'); check that the language matches the text, or use auto";
        return false;
    }
    return true;
}

inline bool sidecar_svge(const SidecarCfg & sc, const std::string & wav_path,
                         std::string & svge_path, bool & cached, std::string & err) {
    cached = false;
    const std::string dst = wav_path + ".svge";
    {
        FILE * f = gsvpath::open_read(dst);
        if (f) {
            if (fseek(f, 0, SEEK_END) == 0) {
                const long n = ftell(f);
                fclose(f);
                if (n == 6144) {
                    svge_path = dst;
                    cached = true;
                    return true;
                }
            } else {
                fclose(f);
            }
        }
    }
    httplib::Client cli(sc.host, sc.port);
    cli.set_connection_timeout(3, 0);
    cli.set_read_timeout(180, 0);
    json req{{"ref", wav_path}};
    auto res = cli.Post("/svge", req.dump(), "application/json");
    if (!res) {
        err = "svge sidecar 不可达 (" + sc.host + ":" + std::to_string(sc.port) + "): " +
              httplib::to_string(res.error());
        return false;
    }
    if (res->status != 200) {
        err = "svge sidecar 返回 " + std::to_string(res->status) + ": " + res->body;
        return false;
    }
    if (res->body.size() != 6144) {
        err = "svge sidecar 响应尺寸异常: " + std::to_string(res->body.size()) + " (期望 6144)";
        return false;
    }
    cached = (res->get_header_value("X-SVGE-Cache") == "hit");
    const fs::path tp = gsvpath::from_utf8(dst + ".tmp");
    {
        std::ofstream f(tp, std::ios::binary | std::ios::trunc);
        if (!f) {
            err = "写临时文件失败: " + dst + ".tmp";
            return false;
        }
        f.write(res->body.data(), (std::streamsize) res->body.size());
        if (!f) {
            err = "写临时文件失败: " + dst + ".tmp";
            return false;
        }
    }
    const fs::path dp = gsvpath::from_utf8(dst);
    std::error_code ec;
    fs::rename(tp, dp, ec);
    if (ec) {
        std::error_code ec2;
        fs::remove(dp, ec2);
        fs::rename(tp, dp, ec);
    }
    if (ec) {
        std::error_code ec3;
        fs::remove(tp, ec3);
        err = "写 " + dst + " 失败 (可从 sidecar 缓存目录取同名文件)";
        return false;
    }
    svge_path = dst;
    return true;
}

inline bool sidecar_alive(const SidecarCfg & sc) {
    httplib::Client cli(sc.host, sc.port);
    cli.set_connection_timeout(1, 0);
    cli.set_read_timeout(2, 0);
    auto res = cli.Get("/health");
    return res && res->status == 200;
}

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline std::string file_content_key(const std::string & path) {
    FILE * f = gsvpath::open_read(path);
    if (!f) return "path:" + path;
    XXH3_state_t * stt = XXH3_createState();
    if (!stt) { fclose(f); return "path:" + path; }
    XXH3_64bits_reset(stt);
    std::vector<char> buf(1 << 16);
    size_t rd = 0, total = 0;
    while ((rd = fread(buf.data(), 1, buf.size(), f)) > 0) {
        XXH3_64bits_update(stt, buf.data(), rd);
        total += rd;
    }
    fclose(f);
    const XXH64_hash_t h = XXH3_64bits_digest(stt);
    XXH3_freeState(stt);
    char out[48];
    std::snprintf(out, sizeof(out), "%016llx:%zu", (unsigned long long) h, total);
    return std::string(out);
}

inline void put_u32(std::string & b, uint32_t v) {
    for (int i = 0; i < 4; i++) b.push_back((char) ((v >> (8 * i)) & 0xFF));
}
inline void put_u16(std::string & b, uint16_t v) {
    b.push_back((char) (v & 0xFF));
    b.push_back((char) ((v >> 8) & 0xFF));
}

inline void normalize(std::vector<float> & x) {
    if (x.empty()) return;
    double mean = 0.0;
    for (float v : x) mean += v;
    mean /= (double) x.size();
    double peak = 0.0;
    for (float & v : x) { v = (float) (v - mean); peak = std::max(peak, (double) std::fabs(v)); }
    if (peak > 1e-9) {
        const double k = 0.708 / peak;
        for (float & v : x) v = (float) (v * k);
    }
}

inline double wav_duration_seconds(const std::string & path) {
    FILE * f = gsvpath::open_read(path);
    if (!f) return -1.0;
    char hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) {
        fclose(f);
        return -1.0;
    }
    uint32_t byte_rate = 0, data_bytes = 0;
    bool have_data = false;
    while (true) {
        char cid[4];
        uint32_t csz;
        if (fread(cid, 1, 4, f) != 4 || fread(&csz, 4, 1, f) != 1) break;
        if (memcmp(cid, "fmt ", 4) == 0) {
            uint8_t b[16] = {0};
            if (fread(b, 1, 16, f) != 16) break;
            std::memcpy(&byte_rate, b + 8, 4);
            if (csz > 16) fseek(f, (long) (csz - 16), SEEK_CUR);
        } else if (memcmp(cid, "data", 4) == 0) {
            data_bytes = csz;
            have_data = true;
            break;
        } else {
            fseek(f, (long) csz + (csz & 1), SEEK_CUR);
        }
    }
    fclose(f);
    if (!have_data || byte_rate == 0) return -1.0;
    return (double) data_bytes / (double) byte_rate;
}

inline std::string wav_bytes(const std::vector<float> & x, int sample_rate = kSampleRate) {
    std::string out;
    const uint32_t n = (uint32_t) x.size();
    const uint32_t data_bytes = n * 2;
    const uint32_t sr = (uint32_t) (sample_rate > 0 ? sample_rate : kSampleRate);
    out.reserve(44 + data_bytes);
    out += "RIFF";
    put_u32(out, 36 + data_bytes);
    out += "WAVEfmt ";
    put_u32(out, 16);
    put_u16(out, 1);
    put_u16(out, 1);
    put_u32(out, sr);
    put_u32(out, sr * 2);
    put_u16(out, 2);
    put_u16(out, 16);
    out += "data";
    put_u32(out, data_bytes);
    for (float v : x) {
        const float c = std::max(-1.0f, std::min(1.0f, v));
        const int16_t s = (int16_t) (c * 32767.0f);
        put_u16(out, (uint16_t) s);
    }
    return out;
}

inline bool is_punct(const std::string & ch) {
    static const char * p[] = {"。", "！", "？", "；", "：", "，", "、", "…", "—",
                               ".", "!", "?", ";", ":", ",", "~", "\n"};
    for (const char * s : p) if (ch == s) return true;
    return false;
}

inline int utf8_len(const std::string & s) {
    int n = 0;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i];
        i += (c < 0x80) ? 1 : ((c >> 5) == 6) ? 2 : ((c >> 4) == 14) ? 3 : 4;
        n++;
    }
    return n;
}

inline std::vector<std::string> split_text(const std::string & text, const std::string & method,
                                           size_t target_chars = 8) {
    std::vector<std::string> out;
    if (target_chars < 1) target_chars = 1;
    if (method.empty() || method == "cut0" || text.empty()) { out.push_back(text); return out; }

    std::vector<std::string> raw;
    std::string cur;
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = (unsigned char) text[i];
        const size_t len = (c < 0x80) ? 1 : ((c >> 5) == 6) ? 2 : ((c >> 4) == 14) ? 3 : 4;
        std::string ch = text.substr(i, len);
        i += len;
        cur += ch;
        if (is_punct(ch)) { raw.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) raw.push_back(cur);

    std::string acc;
    for (const auto & s : raw) {
        acc += s;
        if (utf8_len(acc) >= target_chars) { out.push_back(acc); acc.clear(); }
    }
    if (!acc.empty()) {
        if (!out.empty()) out.back() += acc;
        else out.push_back(acc);
    }
    std::vector<std::string> bounded;
    for (const auto & s : out) {
        if (utf8_len(s) <= 300) { bounded.push_back(s); continue; }
        std::string piece;
        for (size_t i = 0; i < s.size();) {
            const unsigned char c = (unsigned char) s[i];
            const size_t len = (c < 0x80) ? 1 : ((c >> 5) == 6) ? 2 : ((c >> 4) == 14) ? 3 : 4;
            piece += s.substr(i, len);
            i += len;
            if (utf8_len(piece) >= 200) { bounded.push_back(piece); piece.clear(); }
        }
        if (!piece.empty()) bounded.push_back(piece);
    }
    return bounded;
}

inline std::vector<std::string> split_text_stream(const std::string & text,
                                                  const std::string & method,
                                                  size_t min_chars = 4, size_t max_chars = 60) {
    std::vector<std::string> out;
    if (text.empty() || method == "cut0") { out.push_back(text); return out; }

    std::vector<std::string> raw;
    std::string cur;
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = (unsigned char) text[i];
        const size_t len = (c < 0x80) ? 1 : ((c >> 5) == 6) ? 2 : ((c >> 4) == 14) ? 3 : 4;
        cur += text.substr(i, len);
        i += len;
        if (is_punct(cur.substr(cur.size() - len))) { raw.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) raw.push_back(cur);

    std::string acc;
    auto flush = [&]() {
        if (!acc.empty()) { out.push_back(acc); acc.clear(); }
    };
    for (const auto & s : raw) {

        if (utf8_len(s) > max_chars) {
            flush();
            std::string piece;
            for (size_t i = 0; i < s.size();) {
                const unsigned char c = (unsigned char) s[i];
                const size_t len = (c < 0x80) ? 1 : ((c >> 5) == 6) ? 2 : ((c >> 4) == 14) ? 3 : 4;
                piece += s.substr(i, len);
                i += len;
                if (utf8_len(piece) >= max_chars) { out.push_back(piece); piece.clear(); }
            }
            if (!piece.empty()) out.push_back(piece);
            continue;
        }
        acc += s;
        if (utf8_len(acc) >= min_chars) flush();
    }
    flush();
    if (out.empty()) out.push_back(text);
    return out;
}

inline std::string g_token;
inline std::vector<std::string> g_allow;

inline bool is_loopback(const std::string & h) {
    return h == "127.0.0.1" || h == "localhost" || h == "::1" || h == "[::1]";
}

inline std::string canon_path(const std::string & p) {
    std::error_code ec;

    const fs::path in = gsvpath::from_utf8(p);
    fs::path fp = fs::weakly_canonical(in, ec);
    if (ec) fp = in;
    std::string s = fp.string();
    for (char & c : s) {
        if (c == '\\') c = '/';
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

inline bool path_allowed(const std::string & p) {
    if (p.empty()) return true;
    const std::string c = canon_path(p);
    for (const auto & a : g_allow) {
        if (a == "*" || a == "all") return true;
        const std::string ca = canon_path(a);
        if (c == ca) return true;
        if (c.size() > ca.size() && c.compare(0, ca.size(), ca) == 0 &&
            (ca.back() == '/' || c[ca.size()] == '/'))
            return true;
    }

    {
        std::error_code ec;
        const std::string refs = canon_path((fs::temp_directory_path(ec) / "gsv_refs").string());
        if (!ec && c.size() > refs.size() && c.compare(0, refs.size(), refs) == 0 && c[refs.size()] == '/')
            return true;
    }
    return false;
}

inline bool authorized(const httplib::Request & req) {
    if (g_token.empty()) return true;
    if (req.get_header_value("Authorization") == "Bearer " + g_token) return true;
    if (req.has_param("token") && req.get_param_value("token") == g_token) return true;
    return false;
}

struct SynthParams {
    std::string text, text_lang = "zh";
    std::string ref_path, prompt_text, prompt_lang = "zh";
    std::string voice;
    int steps = 4;
    float cfg = 0.0f;
    int seed = -1;
    int max_steps = 1500, early_stop = 400;

    int seg_chars = 0;
    double speed = 1.0;
    int skip_steps = 0;

    int dbcache_fn = -1;
    float dbcache_thr = 0.02f;
    int dbcache_warmup = 8;
    int dbcache_ds = 4;

    int dit_uncond_reuse = 0;

    int timeout_ms = 0;
    gsv_sampler_cfg sampler;
    bool sampler_explicit = false;
    std::string split_method = "cut5";
    float fragment_interval = 0.3f;
};

inline gsv_dit_alg dit_alg_of(const SynthParams & p) {
    gsv_dit_alg a;
    a.uncond_reuse  = p.dit_uncond_reuse;
    return a;
}

struct SynthTiming {
    double g2p_ms = 0, prep_ms = 0, bert_ms = 0, ar_ms = 0, synth_ms = 0, svge_ms = 0;
    int segments = 0;
    int phones = 0;
    int cache_hits = 0, cache_misses = 0;
    double cond_ms = 0, dit_ms = 0, voc_ms = 0;

    int ref_hits = 0;
    int text_hits = 0;
    int fea_hits = 0, fea_misses = 0;
};

struct Voice {
    std::string name;
    std::string dir;
    std::string version;
    gsv_engine_cfg cfg;
};

class VoiceRegistry {
public:

    void init(const std::string & models_dir) {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        const std::string base = abs_path(models_dir);
        Voice def;
        def.name = "default";
        def.dir = base;
        def.cfg.model_dir = base;
        map_["default"] = def;

        const fs::path root = fs::path(gsvpath::from_utf8(base)) / "voices";
        std::error_code ec;
        if (!fs::is_directory(root, ec)) return;
        for (const auto & e : fs::directory_iterator(root, ec)) {
            if (!e.is_directory()) continue;
            const fs::path mf = e.path() / "manifest.json";
            if (!fs::exists(mf)) continue;
            try {
                std::ifstream f(mf);
                json j;
                f >> j;
                Voice v;
                v.name = j.value("name", e.path().filename().string());
                v.dir = e.path().string();
                v.cfg.model_dir = v.dir;
                auto p = [&](const char * key, std::string & dst) {
                    if (!j.contains(key) || !j[key].is_string()) return;
                    const std::string val = j[key].get<std::string>();
                    const fs::path fp(val);
                    dst = fp.is_absolute() ? val : (e.path() / val).string();
                    dst = abs_path(dst);
                };
                p("ar", v.cfg.ar_file);
                p("cond", v.cfg.cond_file);
                p("dit", v.cfg.dit_file);
                p("bert", v.cfg.bert_file);
                p("hubert", v.cfg.hubert_file);
                p("refcode", v.cfg.refcode_file);
                p("vocoder", v.cfg.vocoder_file);
                p("filter", v.cfg.filter_file);
                if (j.contains("version") && j["version"].is_string())
                    v.version = j["version"].get<std::string>();
                if (v.version.empty()) {
                    const std::string & d = v.cfg.dit_file;
                    v.version = d.find("v5dev") != std::string::npos ? "v5dev" : "v5turbo";
                }
                map_[v.name] = v;
            } catch (const std::exception & ex) {
                std::fprintf(stderr, "[voices] bad manifest %s: %s\n", mf.string().c_str(), ex.what());
            }
        }
    }

    static std::string abs_path(const std::string & p) {
        if (p.empty()) return p;
        std::error_code ec;
        const fs::path abs = fs::absolute(gsvpath::from_utf8(p), ec);
        if (ec) return p;
        return abs.u8string();
    }

    std::vector<Voice> list() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Voice> out;
        for (const auto & kv : map_) out.push_back(kv.second);
        return out;
    }

    bool get(const std::string & name, Voice & out) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(name);
        if (it == map_.end()) return false;
        out = it->second;
        return true;
    }

private:
    mutable std::mutex mu_;
    std::map<std::string, Voice> map_;
};

template <typename V>
class Lru {
public:
    explicit Lru(size_t cap) : cap_(cap) {}

    bool get(const std::string & k, V & out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(k);
        if (it == map_.end()) return false;
        order_.splice(order_.begin(), order_, it->second.it);
        out = it->second.value;
        return true;
    }

    void put(const std::string & k, const V & v) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(k);
        if (it != map_.end()) {
            it->second.value = v;
            order_.splice(order_.begin(), order_, it->second.it);
            return;
        }
        order_.push_front(k);
        map_[k] = {v, order_.begin()};
        while (map_.size() > cap_) {
            const std::string & last = order_.back();
            map_.erase(last);
            order_.pop_back();
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        order_.clear();
    }

private:
    size_t cap_;
    std::mutex mu_;
    std::list<std::string> order_;
    struct Entry { V value; std::list<std::string>::iterator it; };
    std::unordered_map<std::string, Entry> map_;
};

struct RefPrep {
    std::vector<int32_t> codes;
    std::vector<float> ge, mel2;
    int mel2_T = 0;
};

struct PromptPrep {
    std::vector<int32_t> phones;
    std::vector<float> bert;
};

struct TextPrep {
    G2POut g2p;
    std::vector<float> bert;
};

struct ArBatcher;
struct SynthScheduler;

struct State {
    gsv_engine_cfg base;
    std::shared_ptr<gsv_engine> eng;
    std::mutex eng_mu;
    std::timed_mutex compute_mu;
    std::mutex reload_mu;
    std::string voice = "default";
    std::atomic<bool> reloading{false};
    VoiceRegistry voices;
    Lru<std::shared_ptr<const RefPrep>> ref_cache{8};
    Lru<std::shared_ptr<const PromptPrep>> prompt_cache{16};
    Lru<std::shared_ptr<const TextPrep>> text_cache{12};
    std::atomic<uint64_t> n_tts{0}, n_errors{0}, n_jobs{0}, n_timeouts{0}, n_busy{0}, n_reloads{0};
    std::atomic<int> waiters{0};
    std::atomic<double> last_total_ms{0};
    std::string version = "v5turbo";
    ArBatcher * ar_batcher = nullptr;
    SynthScheduler * sched = nullptr;
    bool mock_engine = false;
    int  lock_timeout_ms = 300000;

    int req_timeout_ms(const SynthParams & p) const {
        return p.timeout_ms > 0 ? p.timeout_ms : lock_timeout_ms;
    }

    std::mutex ref_mu;
    std::string default_ref_path, default_prompt_text, default_prompt_lang = "zh";
};

inline std::shared_ptr<gsv_engine> snapshot(State & st) {
    std::lock_guard<std::mutex> lk(st.eng_mu);
    return st.eng;
}

inline int engine_sample_rate(State & st, int def = 48000) {
    auto e = snapshot(st);
    const int sr = e ? e->sample_rate() : 0;
    return sr > 0 ? sr : def;
}

inline std::string first_missing_model_file(const gsv_engine_cfg & c) {
    const std::pair<const char *, const std::string *> files[] = {
        {"ar", &c.ar_file},         {"cond", &c.cond_file},     {"dit", &c.dit_file},
        {"bert", &c.bert_file},     {"hubert", &c.hubert_file}, {"refcode", &c.refcode_file},
        {"vocoder", &c.vocoder_file}, {"filter", &c.filter_file},
    };
    for (const auto & f : files) {
        if (f.second->empty()) continue;
        FILE * fp = gsvpath::open_read(*f.second);
        if (fp) { std::fclose(fp); continue; }
        return std::string(f.first) + ": " + *f.second;
    }
    return std::string();
}

inline bool switch_voice(State & st, const std::string & name, std::string & err, double & load_ms) {
    if (name.empty()) return true;
    {
        std::lock_guard<std::mutex> lk(st.eng_mu);
        if (st.voice == name && st.eng) return true;
    }
    Voice v;
    if (!st.voices.get(name, v)) { err = "unknown voice: " + name; return false; }

    std::lock_guard<std::mutex> rl(st.reload_mu);
    {
        std::lock_guard<std::mutex> lk(st.eng_mu);
        if (st.voice == name && st.eng) return true;
    }
    st.reloading = true;
    gsv_engine_cfg cfg = v.cfg;
    cfg.device = st.base.device;
    cfg.n_threads = st.base.n_threads;
    cfg.verbose = st.base.verbose;
    if (cfg.model_dir.empty()) cfg.model_dir = st.base.model_dir;
    if (cfg.filter_file.empty() && !st.base.model_dir.empty()) {

        cfg.filter_file = VoiceRegistry::abs_path(
            (fs::path(gsvpath::from_utf8(st.base.model_dir)) / "resampy_kaiser_best.bin").u8string());
    }

    {
        const std::string miss = first_missing_model_file(cfg);
        if (!miss.empty()) {
            st.reloading = false;
            err = "voice '" + name + "' 缺少模型文件 -> " + miss;
            return false;
        }
    }

    const double t0 = now_s();
    gsv_engine * e = gsv_engine::load(cfg);
    load_ms = (now_s() - t0) * 1000;
    st.reloading = false;
    if (!e) {
        err = "engine load failed for voice: " + name +
              " (模型文件都在, 见服务端日志: 可能是显存不足)";
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(st.eng_mu);
        st.eng.reset(e);
        st.voice = name;
        st.version = v.version;
    }
    st.ref_cache.clear();
    st.prompt_cache.clear();
    st.text_cache.clear();
    st.n_reloads++;
    std::printf("[voices] switched to '%s' (%.0f ms)\n", name.c_str(), load_ms);
    return true;
}

inline void resolve_auto_params(const State & st, SynthParams & p) {
    const bool dev = st.version.find("v5dev") != std::string::npos;
    if (p.steps <= 0) p.steps = dev ? 32 : 4;
    if (p.cfg < 0)    p.cfg = dev ? 1.30f : 0.0f;
}

inline void resolve_v2_sampler_defaults(State & st, SynthParams & p) {
    if (p.sampler_explicit) return;
    auto e = snapshot(st);
    if (!e || e->version().rfind("v2", 0) != 0) return;
    p.sampler.top_k = 5;
    p.sampler.temperature = 1.0f;
    p.sampler.repetition_penalty = 1.10f;
}

inline bool apply_fixed_reference(State & st, SynthParams & p) {
    auto e = snapshot(st);
    if (!e || e->version().rfind("v2", 0) != 0) return false;
    const char * fr = getenv("GSV_V2_FIXED_REF");
    if (!fr || !*fr) return false;
    p.ref_path = fr;

    const char * fp = getenv("GSV_V2_FIXED_PROMPT");
    if (fp && *fp) {
        p.prompt_text = fp;
    } else {
        const std::string pf = p.ref_path + ".prompt.txt";
        if (FILE * f = gsvpath::open_read(pf)) {
            std::string txt;
            char buf[1024];
            size_t n;
            while ((n = fread(buf, 1, sizeof(buf), f)) > 0) txt.append(buf, n);
            fclose(f);
            if (txt.size() >= 3 && (unsigned char) txt[0] == 0xEF && (unsigned char) txt[1] == 0xBB && (unsigned char) txt[2] == 0xBF)
                txt.erase(0, 3);
            const size_t a = txt.find_first_not_of(" \t\r\n");
            const size_t b = txt.find_last_not_of(" \t\r\n");
            if (a != std::string::npos) p.prompt_text = txt.substr(a, b - a + 1);
        }
    }
    const char * fl = getenv("GSV_V2_FIXED_PROMPT_LANG");
    p.prompt_lang = (fl && *fl) ? fl : "auto";
    return true;
}

inline bool compute_bert(gsv_engine & eng, const G2POut & g, std::vector<float> & out) {
    out.clear();
    const int P = (int) g.phones.size();
    if (!g.bert_segs.empty()) {
        out.assign((size_t) 1024 * (size_t) P, 0.0f);
        for (const auto & s : g.bert_segs) {
            std::vector<float> block;
            if (!eng.bert_feature(s.ids, s.w2p, block)) return false;
            const int n = (int) (block.size() / 1024);
            for (int c = 0; c < 1024; c++) {
                for (int t = 0; t < n; t++) {
                    const int dst = s.start + t;
                    if (dst >= 0 && dst < P && (size_t) (c * n + t) < block.size())
                        out[(size_t) c * P + dst] = block[(size_t) c * n + t];
                }
            }
        }
        return true;
    }
    if (g.bert_ids.empty()) return true;
    return eng.bert_feature(g.bert_ids, g.word2ph, out);
}

inline bool text_prep_lookup(State & st, const std::string & text, const std::string & lang,
                             std::shared_ptr<const TextPrep> & out) {
    return st.text_cache.get(lang + "|" + text, out);
}

inline bool text_prep_from_g2p(State & st, gsv_engine & eng,
                               const std::string & text, const std::string & lang,
                               G2POut && g2p_out,
                               std::shared_ptr<const TextPrep> & out, SynthTiming & tm,
                               std::string & err) {
    if (g2p_out.phones.empty()) {
        err = "no phonemes produced for this text (unsupported characters or empty input)";
        return false;
    }
    auto tp = std::make_shared<TextPrep>();
    tp->g2p = std::move(g2p_out);
    if (!tp->g2p.bert_segs.empty() || !tp->g2p.bert_ids.empty()) {
        const double tb = now_s();
        if (!compute_bert(eng, tp->g2p, tp->bert)) { err = "bert_feature(target) failed"; return false; }
        tm.bert_ms += (now_s() - tb) * 1000;
    }
    out = tp;
    st.text_cache.put(lang + "|" + text, out);
    return true;
}

inline bool text_prep_cached(State & st, gsv_engine & eng, const SidecarCfg & side,
                             const std::string & text, const std::string & lang,
                             std::shared_ptr<const TextPrep> & out, SynthTiming & tm,
                             std::string & err) {
    if (text_prep_lookup(st, text, lang, out)) { tm.text_hits++; return true; }

    const double t0 = now_s();
    G2POut g2p_out;
    if (!sidecar_g2p(side, text, lang, g2p_out, err)) return false;
    tm.g2p_ms += (now_s() - t0) * 1000;
    return text_prep_from_g2p(st, eng, text, lang, std::move(g2p_out), out, tm, err);
}

struct G2PJobResult {
    G2POut g2p;
    std::string err;
    bool ok = false;
};

class SegmentG2PPrefetch {
public:
    SegmentG2PPrefetch(const SidecarCfg & side, const std::vector<std::string> & segs,
                       const std::string & lang, bool enabled)
        : side_(side), segs_(segs), lang_(lang), enabled_(enabled) {
        const char * e = std::getenv("GSV_G2P_PREFETCH");
        if (e) window_ = std::atoi(e);
        if (window_ < 0) window_ = 0;
        if (window_ > 16) window_ = 16;
        if (!enabled_) window_ = 0;
    }
    void start_from(State & st, size_t first) {
        if (started_ || window_ == 0 || first >= segs_.size()) return;
        started_ = true;
        next_ = first;
        fill(st);
    }
    bool has_job(size_t i) const { return jobs_.find(i) != jobs_.end(); }
    bool wait_job(size_t i, G2PJobResult & out, double & wait_ms) {
        auto it = jobs_.find(i);
        if (it == jobs_.end()) return false;
        const double t0 = now_s();
        out = it->second.get();
        wait_ms = (now_s() - t0) * 1000;
        jobs_.erase(it);
        return true;
    }
    void top_up(State & st) {
        if (started_) fill(st);
    }

private:
    void fill(State & st) {
        while (window_ > 0 && next_ < segs_.size() && jobs_.size() < (size_t) window_) {
            const size_t idx = next_++;
            std::shared_ptr<const TextPrep> dummy;
            if (text_prep_lookup(st, segs_[idx], lang_, dummy)) continue;
            const SidecarCfg side = side_;
            const std::string text = segs_[idx];
            const std::string lang = lang_;
            jobs_.emplace(idx, std::async(std::launch::async, [side, text, lang]() {
                G2PJobResult r;
                r.ok = sidecar_g2p(side, text, lang, r.g2p, r.err);
                return r;
            }));
        }
    }
    SidecarCfg side_;
    const std::vector<std::string> & segs_;
    std::string lang_;
    bool enabled_ = true;
    bool started_ = false;
    int window_ = 4;
    size_t next_ = 0;
    std::map<size_t, std::future<G2PJobResult>> jobs_;
};

inline bool ensure_ref(State & st, const std::string & voice, gsv_engine & eng, const SidecarCfg & side,
                       const SynthParams & p, std::shared_ptr<const RefPrep> & ref,
                       std::shared_ptr<const PromptPrep> & prm, SynthTiming & tm, std::string & err) {

    const std::string ref_key = voice + "|" + file_content_key(p.ref_path);
    if (!st.ref_cache.get(ref_key, ref)) {
        auto rp = std::make_shared<RefPrep>();
        const double t0 = now_s();
        std::string svge_path;
        if (eng.version().rfind("v2", 0) == 0) {
            const double ts0 = now_s();
            bool svge_cached = false;
            if (!sidecar_svge(side, p.ref_path, svge_path, svge_cached, err)) {
                if (err.empty()) err = "svge sidecar failed";
                return false;
            }
            const double dt = (now_s() - ts0) * 1000;
            tm.svge_ms += dt;
            if (!svge_cached)
                printf("[svge] computed %s (%.0f ms)\n", svge_path.c_str(), dt);
        }
        if (!eng.prep_reference(p.ref_path, rp->codes, rp->ge, rp->mel2, rp->mel2_T, svge_path)) {
            err = "prep_reference failed: " + p.ref_path;
            return false;
        }
        tm.prep_ms += (now_s() - t0) * 1000;
        ref = rp;
        st.ref_cache.put(ref_key, ref);
    } else {
        tm.ref_hits++;
    }

    const std::string pkey = voice + "|" + p.prompt_text + "|" + p.prompt_lang;
    if (!st.prompt_cache.get(pkey, prm)) {
        auto pp = std::make_shared<PromptPrep>();

        std::shared_ptr<const TextPrep> tp;
        if (!text_prep_cached(st, eng, side, p.prompt_text, p.prompt_lang, tp, tm, err)) {
            if (err.empty()) err = "prompt text frontend failed";
            return false;
        }
        pp->phones = tp->g2p.phones;
        pp->bert = tp->bert;
        prm = pp;
        st.prompt_cache.put(pkey, prm);
    }
    return true;
}

inline bool synth_segment(State & st, gsv_engine & eng, const SidecarCfg & side, const SynthParams & p,
                          const std::shared_ptr<const RefPrep> & ref,
                          const std::shared_ptr<const PromptPrep> & prm,
                          std::vector<float> & wav, SynthTiming & tm, std::string & err) {
    int stage = 0;
    try {
    stage = 1;
    std::shared_ptr<const TextPrep> tp;
    if (!text_prep_cached(st, eng, side, p.text, p.text_lang, tp, tm, err)) return false;
    tm.phones += (int) tp->g2p.phones.size();
    const std::vector<int32_t> & tgt_phones = tp->g2p.phones;
    const std::vector<float>   & bert = tp->bert;

    int seed = p.seed;
    if (seed < 0) {
        std::random_device rd;
        seed = (int) (rd() & 0x7fffffff);
    }

    stage = 3;
    const double t_ar = now_s();
    std::vector<int32_t> sem;
    if (!eng.ar_generate(tgt_phones, bert, prm->phones, prm->bert, ref->codes, p.max_steps,
                         p.early_stop, (uint64_t) seed, sem, &p.sampler)) {
        err = "ar_generate failed";
        return false;
    }
    tm.ar_ms += (now_s() - t_ar) * 1000;

    stage = 4;
    const double t_sy = now_s();
    if (!eng.synthesize(sem, tgt_phones, ref->codes, prm->phones, ref->ge, ref->mel2, ref->mel2_T,
                        p.steps, p.cfg, (uint64_t) seed, wav, p.speed, p.skip_steps)) {
        err = "synthesize failed";
        return false;
    }
    tm.synth_ms += (now_s() - t_sy) * 1000;
    return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[synth_segment] stage=%d text='%s': %s\n", stage, p.text.c_str(), e.what());
        throw;
    }
}

inline bool synth_text(State & st, gsv_engine & eng, const SidecarCfg & side, const SynthParams & p,
                       std::vector<float> & out, SynthTiming & tm, std::string & err) {
    int stage = 0;
    try {
    stage = 1;
    const auto segs = split_text(p.text, p.split_method, p.seg_chars > 0 ? (size_t) p.seg_chars : 8);
    tm.segments = (int) segs.size();
    out.clear();

    stage = 2;
    std::shared_ptr<const RefPrep> ref;
    std::shared_ptr<const PromptPrep> prm;
    if (!ensure_ref(st, st.voice, eng, side, p, ref, prm, tm, err)) return false;

    stage = 3;
    for (size_t i = 0; i < segs.size(); i++) {
        SynthParams sp = p;
        sp.text = segs[i];
        std::vector<float> wav;
        if (const char * dbg = std::getenv("GSV_DEBUG_SYNTH")) {
            std::fprintf(stderr, "[synth_text] seg %zu call (text='%.24s' steps=%d max=%d)\n", i,
                         sp.text.c_str(), sp.steps, sp.max_steps);
        }

        if (!synth_segment(st, eng, side, sp, ref, prm, wav, tm, err)) return false;
        if (const char * dbg = std::getenv("GSV_DEBUG_SYNTH")) {
            std::fprintf(stderr, "[synth_text] seg %zu wav=%zu out=%zu gap=%.3f\n", i, wav.size(),
                         out.size(), (double) p.fragment_interval);
        }
        out.insert(out.end(), wav.begin(), wav.end());
        if (i + 1 < segs.size() && p.fragment_interval > 0.0f) {
            out.insert(out.end(), (size_t) (p.fragment_interval * kSampleRate), 0.0f);
        }
    }
    return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[synth_text] stage=%d len=%zu text='%.40s' voice=%s: %s\n", stage,
                     p.text.size(), p.text.c_str(), st.voice.c_str(), e.what());
        throw;
    }
}

inline bool synth_batch_segments(State & st, const SidecarCfg & side, const SynthParams & base,
                                 const std::vector<std::string> & texts,
                                 std::vector<std::vector<float>> & wavs,
                                 std::vector<SynthTiming> & tms,
                                 std::vector<std::string> & errs,
                                 std::string & err, std::string & ec) {
    const size_t n = texts.size();
    wavs.assign(n, {});
    tms.assign(n, SynthTiming{});
    errs.assign(n, std::string{});

    if (!base.voice.empty() && base.voice != st.voice) {
        double ms = 0;
        if (!switch_voice(st, base.voice, err, ms)) { ec = "engine"; return false; }
    }
    auto eng = snapshot(st);
    if (!eng) { err = "engine not ready"; ec = "engine"; return false; }

    if (st.waiters.fetch_add(1) >= 32) {
        st.waiters.fetch_sub(1);
        st.n_busy++;
        err = "server busy (too many waiting requests)";
        ec = "busy";
        return false;
    }
    std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
    const bool got = lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(base)));
    st.waiters.fetch_sub(1);
    if (!got) { st.n_timeouts++; err = "queue timeout"; ec = "timeout"; return false; }

    SynthParams p = base;
    std::shared_ptr<const RefPrep> ref;
    std::shared_ptr<const PromptPrep> prm;
    SynthTiming pre;
    if (!ensure_ref(st, st.voice, *eng, side, p, ref, prm, pre, err)) { ec = "sidecar"; return false; }

    std::vector<std::shared_ptr<const TextPrep>> tps(n);
    std::vector<size_t> valid;
    for (size_t i = 0; i < n; i++) {
        if (!text_prep_cached(st, *eng, side, texts[i], p.text_lang, tps[i], tms[i], errs[i])) {
            ec = "sidecar";
            continue;
        }
        tms[i].g2p_ms = pre.g2p_ms + tms[i].g2p_ms;
        tms[i].prep_ms = pre.prep_ms;
        tms[i].ref_hits = pre.ref_hits;
        valid.push_back(i);
    }

    const size_t kChunk = 8;
    for (size_t off = 0; off < valid.size(); off += kChunk) {
        const size_t end = std::min(valid.size(), off + kChunk);
        std::vector<gsv_engine::ar_batch_item> items;
        items.reserve(end - off);
        for (size_t k = off; k < end; k++) {
            gsv_engine::ar_batch_item it;
            it.phones = tps[valid[k]]->g2p.phones;
            it.bert = tps[valid[k]]->bert;
            items.push_back(std::move(it));
        }
        int seed = p.seed;
        if (seed < 0) {
            std::random_device rd;
            seed = (int) (rd() & 0x7fffffff);
        }
        std::vector<std::vector<int32_t>> sems;
        const double t_ar = now_s();
        if (!eng->ar_generate_batch(items, prm->phones, prm->bert, ref->codes, p.max_steps,
                                    p.early_stop, (uint64_t) seed, sems, nullptr, &p.sampler)) {
            const double ms = (now_s() - t_ar) * 1000;
            for (size_t k = off; k < end; k++) {
                errs[valid[k]] = "ar_generate_batch failed";
                tms[valid[k]].ar_ms = ms / (double) (end - off);
            }
            ec = "engine";
            continue;
        }
        const double ms = (now_s() - t_ar) * 1000 / (double) (end - off);
        for (size_t k = off; k < end; k++) {
            const size_t i = valid[k];
            tms[i].ar_ms += ms;
            std::vector<float> wav;
            if (!eng->synthesize(sems[k - off], tps[i]->g2p.phones, ref->codes, prm->phones, ref->ge,
                                 ref->mel2, ref->mel2_T, p.steps, p.cfg, (uint64_t) seed, wav,
                                 p.speed, p.skip_steps)) {
                errs[i] = "synthesize failed";
                continue;
            }
            wavs[i] = std::move(wav);
        }
    }
    for (size_t i = 0; i < n; i++) {
        if (wavs[i].empty() && errs[i].empty()) errs[i] = "empty output";
    }
    return true;
}

struct BatchUnit {
    size_t item = 0;
    std::string text;
    G2POut g2p;
    std::vector<float> bert;
    std::vector<int32_t> sem;
    std::vector<float> wav;
    std::string err;
    uint64_t seed = 0;
    double ar_ms = 0, synth_ms = 0;
};

inline bool synth_batch_texts(State & st, const SidecarCfg & side, const SynthParams & base,
                              const std::vector<std::string> & texts,
                              std::vector<std::vector<float>> & wavs,
                              std::vector<SynthTiming> & tms,
                              std::vector<std::string> & errs,
                              std::string & err, std::string & ec) {
    const size_t n = texts.size();
    wavs.assign(n, {});
    tms.assign(n, SynthTiming{});
    errs.assign(n, std::string{});

    if (!base.voice.empty() && base.voice != st.voice) {
        double ms = 0;
        if (!switch_voice(st, base.voice, err, ms)) { ec = "engine"; return false; }
    }
    auto eng = snapshot(st);
    if (!eng) { err = "engine not ready"; ec = "engine"; return false; }
    if (st.waiters.fetch_add(1) >= 32) {
        st.waiters.fetch_sub(1);
        st.n_busy++;
        err = "server busy (too many waiting requests)";
        ec = "busy";
        return false;
    }
    std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
    const bool got = lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(base)));
    st.waiters.fetch_sub(1);
    if (!got) { st.n_timeouts++; err = "queue timeout"; ec = "timeout"; return false; }

    SynthParams p = base;
    std::shared_ptr<const RefPrep> ref;
    std::shared_ptr<const PromptPrep> prm;
    SynthTiming pre;
    if (!ensure_ref(st, st.voice, *eng, side, p, ref, prm, pre, err)) { ec = "sidecar"; return false; }

    std::vector<BatchUnit> units;
    std::vector<std::vector<size_t>> item_units(n);
    for (size_t i = 0; i < n; i++) {
        const auto segs = split_text(texts[i], p.split_method, p.seg_chars > 0 ? (size_t) p.seg_chars : 8);
        tms[i].segments = (int) segs.size();
        for (const auto & seg : segs) {
            BatchUnit u;
            u.item = i;
            u.text = seg;
            std::shared_ptr<const TextPrep> tp;
            if (!text_prep_cached(st, *eng, side, seg, p.text_lang, tp, tms[i], u.err)) {
                errs[i] = u.err;
                continue;
            }
            u.g2p = tp->g2p;
            u.bert = tp->bert;
            item_units[i].push_back(units.size());
            units.push_back(std::move(u));
        }
        tms[i].g2p_ms += pre.g2p_ms;
        tms[i].prep_ms = pre.prep_ms;
        tms[i].ref_hits = pre.ref_hits;
    }

    static std::atomic<uint64_t> seed_seq{1};

    std::vector<size_t> order;
    order.reserve(units.size());
    for (size_t k = 0; k < units.size(); k++) order.push_back(k);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return units[a].g2p.phones.size() < units[b].g2p.phones.size();
    });
    for (size_t bi = 0; bi < order.size();) {
        const double base_len = (double) units[order[bi]].g2p.phones.size();
        size_t bj = bi + 1;
        while (bj < order.size() && bj - bi < 8 &&
               (double) units[order[bj]].g2p.phones.size() <= base_len * 1.6 + 2.0)
            bj++;
        std::vector<gsv_engine::ar_batch_item> items;
        std::vector<uint64_t> seeds;
        std::vector<size_t> idx;
        items.reserve(bj - bi);
        seeds.reserve(bj - bi);
        idx.reserve(bj - bi);
        for (size_t k = bi; k < bj; k++) {
            const size_t u = order[k];
            gsv_engine::ar_batch_item it;
            it.phones = units[u].g2p.phones;
            it.bert = units[u].bert;
            items.push_back(std::move(it));
            int sd = p.seed;
            if (sd < 0) sd = (int) ((now_s() * 1000.0) + (double) seed_seq.fetch_add(1));
            seeds.push_back((uint64_t) (uint32_t) sd);
            idx.push_back(u);
        }
        std::vector<std::vector<int32_t>> sems;
        const double t_ar = now_s();
        if (!eng->ar_generate_batch(items, prm->phones, prm->bert, ref->codes, p.max_steps,
                                    p.early_stop, 0, sems, &seeds, &p.sampler)) {
            for (size_t u : idx) units[u].err = "ar_generate_batch failed";
            ec = "engine";
        } else {
            const double per = (now_s() - t_ar) * 1000.0 / (double) idx.size();
            for (size_t k = 0; k < idx.size(); k++) {
                units[idx[k]].sem = std::move(sems[k]);
                units[idx[k]].seed = seeds[k];
                units[idx[k]].ar_ms += per;
            }
        }
        bi = bj;
    }

    for (auto & u : units) {
        if (!u.err.empty() || u.sem.empty()) continue;
        std::vector<float> wav;
        const double ts = now_s();
        if (!eng->synthesize(u.sem, u.g2p.phones, ref->codes, prm->phones, ref->ge, ref->mel2,
                             ref->mel2_T, p.steps, p.cfg, u.seed, wav, p.speed, p.skip_steps)) {
            u.err = "synthesize failed";
            continue;
        }
        u.synth_ms += (now_s() - ts) * 1000.0;
        u.wav = std::move(wav);
    }

    for (size_t i = 0; i < n; i++) {
        if (!errs[i].empty()) continue;
        bool bad = false;
        for (size_t k : item_units[i]) {
            if (!units[k].err.empty()) { errs[i] = units[k].err; bad = true; break; }
        }
        if (bad) continue;
        std::vector<float> merged;
        for (size_t j = 0; j < item_units[i].size(); j++) {
            const auto & u = units[item_units[i][j]];
            merged.insert(merged.end(), u.wav.begin(), u.wav.end());
            if (j + 1 < item_units[i].size() && p.fragment_interval > 0.0f)
                merged.insert(merged.end(), (size_t) (p.fragment_interval * kSampleRate), 0.0f);
            tms[i].ar_ms += u.ar_ms;
            tms[i].synth_ms += u.synth_ms;
            tms[i].phones += (int) u.g2p.phones.size();
        }
        if (merged.empty()) errs[i] = "empty output";
        else wavs[i] = std::move(merged);
    }
    if (const char * dbg = std::getenv("GSV_DEBUG_BATCH")) {
        double ar = 0, sy = 0;
        for (const auto & t : tms) { ar += t.ar_ms; sy += t.synth_ms; }
        std::fprintf(stderr, "[batch] units=%zu ar=%.0fms synth=%.0fms\n", units.size(), ar, sy);
    }
    return true;
}

class ReqLog {
public:
    void init(const std::string & dir) {
        std::lock_guard<std::mutex> lk(mu_);
        dir_ = dir;
        std::error_code ec;
        fs::create_directories(dir_, ec);
    }

    void write(const json & j) {
        std::lock_guard<std::mutex> lk(mu_);
        if (dir_.empty()) return;
        const auto now = std::chrono::system_clock::now();
        const std::time_t t = std::chrono::system_clock::to_time_t(now);
        std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &t);
#else
        localtime_r(&t, &tm);
#endif
        char day[16];
        std::snprintf(day, sizeof(day), "%04d%02d%02d", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday);
        std::ofstream f(fs::path(dir_) / (std::string("requests-") + day + ".jsonl"), std::ios::app);
        if (f) f << j.dump() << "\n";
    }

    std::string new_id() {
        static std::atomic<uint64_t> c{0};
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%llx-%llu",
                      (unsigned long long) (now_s() * 1000), (unsigned long long) c++);
        return buf;
    }

private:
    std::mutex mu_;
    std::string dir_;
};

struct ArTask {
    std::string key;
    std::vector<int32_t> phones;
    std::vector<float> bert;
    std::vector<int32_t> prompt_phones;
    std::vector<int32_t> prompt_codes;
    std::vector<float> prompt_bert;
    int max_steps = 1500, early_stop = 400;
    gsv_sampler_cfg sampler;
    uint64_t seed = 0;
    std::promise<std::vector<int32_t>> prom;
};

struct ArBatcher {
    State * st = nullptr;
    std::deque<std::shared_ptr<ArTask>> q;
    std::mutex m;
    std::condition_variable cv;
    bool stop = false;
    std::thread th;
    std::atomic<uint64_t> n_batches{0}, n_tasks{0};
    static constexpr size_t kMaxBatch = 8;
    static constexpr int kGraceMs = 20;

    void start(State * s) { st = s; th = std::thread([this] { run(); }); }
    void shutdown() {
        { std::lock_guard<std::mutex> lk(m); stop = true; }
        cv.notify_all();
        if (th.joinable()) th.join();
        std::deque<std::shared_ptr<ArTask>> left;
        { std::lock_guard<std::mutex> lk(m); left.swap(q); }
        for (auto & t : left) t->prom.set_value({});
    }

    std::future<std::vector<int32_t>> enqueue(const std::shared_ptr<ArTask> & t) {
        auto fut = t->prom.get_future();
        {
            std::lock_guard<std::mutex> lk(m);
            q.push_back(t);
        }
        cv.notify_all();
        return fut;
    }

    void run() {
        for (;;) {
            std::vector<std::shared_ptr<ArTask>> group;
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop) return;
                group.push_back(q.front());
                q.pop_front();
                const std::string key = group[0]->key;
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(kGraceMs);
                while (group.size() < kMaxBatch) {
                    if (!cv.wait_until(lk, deadline, [&] { return stop || !q.empty(); })) break;
                    if (stop) break;
                    auto it = std::find_if(q.begin(), q.end(), [&](const std::shared_ptr<ArTask> & x) {
                        return x->key == key;
                    });
                    if (it == q.end()) break;
                    group.push_back(*it);
                    q.erase(it);
                }
                if (stop) {
                    for (auto & t : group) t->prom.set_value({});
                    return;
                }
            }
            execute(group);
        }
    }

    void execute(std::vector<std::shared_ptr<ArTask>> & group) {
        auto eng = snapshot(*st);
        if (!eng) {
            for (auto & t : group) t->prom.set_value({});
            return;
        }
        std::unique_lock<std::timed_mutex> lk(st->compute_mu, std::defer_lock);
        if (!lk.try_lock_for(std::chrono::milliseconds(st->lock_timeout_ms))) {
            for (auto & t : group) t->prom.set_value({});
            return;
        }
        std::vector<gsv_engine::ar_batch_item> items;
        std::vector<uint64_t> seeds;
        items.reserve(group.size());
        seeds.reserve(group.size());
        for (auto & t : group) {
            gsv_engine::ar_batch_item it;
            it.phones = t->phones;
            it.bert = t->bert;
            items.push_back(std::move(it));
            seeds.push_back(t->seed);
        }
        std::vector<std::vector<int32_t>> sems;
        const bool ok = eng->ar_generate_batch(items, group[0]->prompt_phones,
                                               group[0]->prompt_bert, group[0]->prompt_codes,
                                               group[0]->max_steps, group[0]->early_stop, 0, sems,
                                               &seeds, &group[0]->sampler);
        n_batches++;
        n_tasks += group.size();
        for (size_t i = 0; i < group.size(); i++) {
            if (ok && i < sems.size()) group[i]->prom.set_value(std::move(sems[i]));
            else group[i]->prom.set_value({});
        }
    }
};

inline std::string ar_key(const std::string & voice, const SynthParams & p) {
    char b[640];
    std::snprintf(b, sizeof(b), "%s|%s|%s|%s|%d|%d|%d|%.4f|%.4f|%.4f|%s|%d|%.4f|%.4f|%.3f",
                  voice.c_str(), p.ref_path.c_str(), p.prompt_text.c_str(),
                  p.prompt_lang.c_str(), p.max_steps, p.early_stop, p.sampler.top_k,
                  (double) p.sampler.top_p, (double) p.sampler.temperature,
                  (double) p.sampler.repetition_penalty, p.split_method.c_str(), p.steps,
                  (double) p.cfg, p.speed, p.fragment_interval);
    return b;
}

inline std::shared_ptr<ArTask> ar_make_task(const std::string & key,
                                            const std::vector<int32_t> & phones,
                                            const std::vector<float> & bert,
                                            const std::vector<int32_t> & prompt_phones,
                                            const std::vector<int32_t> & prompt_codes,
                                            const std::vector<float> & prompt_bert, int max_steps,
                                            int early_stop, const gsv_sampler_cfg & sampler,
                                            uint64_t seed) {
    auto t = std::make_shared<ArTask>();
    t->key = key;
    t->phones = phones;
    t->bert = bert;
    t->prompt_phones = prompt_phones;
    t->prompt_codes = prompt_codes;
    t->prompt_bert = prompt_bert;
    t->max_steps = max_steps;
    t->early_stop = early_stop;
    t->sampler = sampler;
    t->seed = seed;
    return t;
}

inline bool ar_take(std::future<std::vector<int32_t>> & fut, std::vector<int32_t> & sem,
                    std::string & err, int timeout_ms = 0) {
    const int to = timeout_ms > 0 ? timeout_ms : 300000;
    if (fut.wait_for(std::chrono::milliseconds(to)) != std::future_status::ready) {
        err = "ar batch timeout";
        return false;
    }
    sem = fut.get();
    if (sem.empty()) {
        err = "ar_generate failed";
        return false;
    }
    return true;
}

inline bool lock_engine(State & st, std::unique_lock<std::timed_mutex> & lk, std::string & err,
                        int timeout_ms = 0) {
    lk = std::unique_lock<std::timed_mutex>(st.compute_mu, std::defer_lock);
    if (!lk.try_lock_for(std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : st.lock_timeout_ms))) {
        st.n_timeouts++;
        err = "engine lock timeout";
        return false;
    }
    return true;
}

inline bool ensure_ref_locked(State & st, const SidecarCfg & side, const SynthParams & p,
                              std::shared_ptr<const RefPrep> & ref,
                              std::shared_ptr<const PromptPrep> & prm, SynthTiming & pre,
                              std::string & err) {
    auto eng = snapshot(st);
    if (!eng) { err = "engine not ready"; return false; }
    std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
    if (!lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(p)))) { st.n_timeouts++; err = "engine lock timeout"; return false; }
    return ensure_ref(st, st.voice, *eng, side, p, ref, prm, pre, err);
}

inline bool synth_segment_q(State & st, const SidecarCfg & side, const SynthParams & p,
                            const std::shared_ptr<const RefPrep> & ref,
                            const std::shared_ptr<const PromptPrep> & prm,
                            std::vector<float> & wav, SynthTiming & tm, std::string & err,
                            const std::shared_ptr<const TextPrep> * prefetched = nullptr) {
    const double t0 = now_s();
    (void) t0;
    std::shared_ptr<const TextPrep> tp;
    if (prefetched && *prefetched) {
        tp = *prefetched;
    } else if (!text_prep_lookup(st, p.text, p.text_lang, tp)) {
        auto eng = snapshot(st);
        if (!eng) { err = "engine not ready"; return false; }
        std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
        if (!lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(p)))) { st.n_timeouts++; err = "engine lock timeout"; return false; }
        if (!text_prep_cached(st, *eng, side, p.text, p.text_lang, tp, tm, err)) return false;
    } else {
        tm.text_hits++;
    }
    tm.phones += (int) tp->g2p.phones.size();
    const std::vector<int32_t> & tgt_phones = tp->g2p.phones;
    const std::vector<float>   & bert = tp->bert;

    int seed = p.seed;
    if (seed < 0) {
        std::random_device rd;
        seed = (int) (rd() & 0x7fffffff);
    }
    const double t_ar = now_s();
    std::vector<int32_t> sem;
    if (st.ar_batcher) {
        auto task = ar_make_task(ar_key(st.voice, p), tgt_phones, bert, prm->phones, ref->codes,
                                 prm->bert, p.max_steps, p.early_stop, p.sampler, (uint64_t) seed);
        auto fut = st.ar_batcher->enqueue(task);
        if (!ar_take(fut, sem, err, st.req_timeout_ms(p))) return false;
    } else {
        auto eng2 = snapshot(st);
        std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
        if (!lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(p)))) { st.n_timeouts++; err = "engine lock timeout"; return false; }
        if (!eng2->ar_generate(tgt_phones, bert, prm->phones, prm->bert, ref->codes, p.max_steps,
                               p.early_stop, (uint64_t) seed, sem, &p.sampler)) {
            err = "ar_generate failed";
            return false;
        }
    }
    tm.ar_ms += (now_s() - t_ar) * 1000;

    auto eng3 = snapshot(st);
    if (!eng3) { err = "engine not ready"; return false; }
    std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
    if (!lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(p)))) { st.n_timeouts++; err = "engine lock timeout"; return false; }
    const int dbn = p.dbcache_fn >= 0 ? p.dbcache_fn : (p.steps >= 16 ? 8 : 0);
    eng3->set_dbcache(dbn, p.dbcache_thr, p.dbcache_warmup, p.dbcache_ds);
    eng3->set_dit_alg(svc::dit_alg_of(p));
    const double t_sy = now_s();
    if (!eng3->synthesize(sem, tgt_phones, ref->codes, prm->phones, ref->ge, ref->mel2, ref->mel2_T,
                          p.steps, p.cfg, (uint64_t) seed, wav, p.speed, p.skip_steps)) {
        err = "synthesize failed";
        return false;
    }
    tm.synth_ms += (now_s() - t_sy) * 1000;
    {
        int ch = 0, cm = 0;
        eng3->dbcache_stats(ch, cm);
        tm.cache_hits += ch;
        tm.cache_misses += cm;
        eng3->fea_cache_stats(ch, cm);
        tm.fea_hits += ch;
    }
    return true;
}

inline bool prepare_segment_text_prefetched(State & st, const SidecarCfg & side,
                                            const SynthParams & p, const std::string & text,
                                            size_t idx, SegmentG2PPrefetch & prefetch,
                                            std::shared_ptr<const TextPrep> & tp,
                                            SynthTiming & tm, std::string & err) {
    const bool has_job = idx > 0 && prefetch.has_job(idx);
    if (!has_job && text_prep_lookup(st, text, p.text_lang, tp)) {
        tm.text_hits++;
        return true;
    }
    G2POut g2p_out;
    if (has_job) {
        G2PJobResult jr;
        double wait_ms = 0;
        prefetch.wait_job(idx, jr, wait_ms);
        tm.g2p_ms += wait_ms;
        if (!jr.ok) { err = jr.err; return false; }
        g2p_out = std::move(jr.g2p);
        prefetch.top_up(st);
    } else {
        const double t0 = now_s();
        if (!sidecar_g2p(side, text, p.text_lang, g2p_out, err)) return false;
        tm.g2p_ms += (now_s() - t0) * 1000;
    }
    auto eng = snapshot(st);
    if (!eng) { err = "engine not ready"; return false; }
    std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
    if (!lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(p)))) {
        st.n_timeouts++;
        err = "engine lock timeout";
        return false;
    }
    return text_prep_from_g2p(st, *eng, text, p.text_lang, std::move(g2p_out), tp, tm, err);
}

inline bool prepare_all_segment_texts_batched(State & st, const SidecarCfg & side,
                                              const SynthParams & p,
                                              const std::vector<std::string> & segs,
                                              std::vector<std::shared_ptr<const TextPrep>> & prepared,
                                              SynthTiming & tm, std::string & err) {
    const size_t n = segs.size();
    prepared.assign(n, nullptr);
    SegmentG2PPrefetch prefetch(side, segs, p.text_lang, true);
    prefetch.start_from(st, 0);
    std::vector<char> need(n, 0);
    std::vector<G2POut> g2ps(n);
    for (size_t i = 0; i < n; i++) {
        if (text_prep_lookup(st, segs[i], p.text_lang, prepared[i])) {
            tm.text_hits++;
            continue;
        }
        if (prefetch.has_job(i)) {
            G2PJobResult jr;
            double wait_ms = 0;
            prefetch.wait_job(i, jr, wait_ms);
            tm.g2p_ms += wait_ms;
            if (!jr.ok) { err = jr.err; return false; }
            g2ps[i] = std::move(jr.g2p);
        } else {
            const double t0 = now_s();
            if (!sidecar_g2p(side, segs[i], p.text_lang, g2ps[i], err)) return false;
            tm.g2p_ms += (now_s() - t0) * 1000;
        }
        prefetch.top_up(st);
        if (g2ps[i].phones.empty()) {
            err = "no phonemes produced for this text (unsupported characters or empty input)";
            return false;
        }
        need[i] = 1;
    }

    auto eng = snapshot(st);
    if (!eng) { err = "engine not ready"; return false; }
    std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
    if (!lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(p)))) {
        st.n_timeouts++;
        err = "engine lock timeout";
        return false;
    }

    bool can_batch = true;
    for (size_t i = 0; i < n; i++)
        if (need[i] && !g2ps[i].bert_segs.empty()) can_batch = false;
    std::vector<size_t> bidx;
    if (can_batch) {
        for (size_t i = 0; i < n; i++)
            if (need[i] && !g2ps[i].bert_ids.empty()) bidx.push_back(i);
    }
    if (can_batch && bidx.size() >= 2) {
        int group_size = 4;
        if (const char * ge = std::getenv("GSV_BERT_BATCH_GROUP")) {
            group_size = std::atoi(ge);
            if (group_size <= 0) group_size = (int) bidx.size();
        }
        bool all_ok = true;
        for (size_t first = 0; first < bidx.size() && all_ok; first += (size_t) group_size) {
            const size_t last = std::min(bidx.size(), first + (size_t) group_size);
            std::vector<std::vector<int32_t>> ids, w2p;
            for (size_t k = first; k < last; k++) {
                const size_t i = bidx[k];
                ids.push_back(g2ps[i].bert_ids);
                w2p.push_back(g2ps[i].word2ph);
            }
            std::vector<std::vector<float>> feats;
            const double tb = now_s();
            const bool ok = eng->bert_feature_batch(ids, w2p, feats);
            tm.bert_ms += (now_s() - tb) * 1000;
            if (!ok || feats.size() != ids.size()) { all_ok = false; break; }
            for (size_t k = 0; k < ids.size(); k++) {
                const size_t i = bidx[first + k];
                auto tp = std::make_shared<TextPrep>();
                tp->g2p = std::move(g2ps[i]);
                tp->bert = std::move(feats[k]);
                prepared[i] = tp;
                need[i] = 0;
                st.text_cache.put(p.text_lang + "|" + segs[i], tp);
            }
        }
        if (!all_ok) {
            fprintf(stderr, "[g2p_batch] batched BERT failed, falling back to per-segment BERT\n");
            for (size_t k = 0; k < bidx.size(); k++) {
                const size_t i = bidx[k];
                if (need[i]) prepared[i].reset();
            }
        }
    }
    for (size_t i = 0; i < n; i++) {
        if (!need[i]) continue;
        if (!text_prep_from_g2p(st, *eng, segs[i], p.text_lang, std::move(g2ps[i]),
                                prepared[i], tm, err)) return false;
    }
    return true;
}

inline bool synth_text_q(State & st, const SidecarCfg & side, const SynthParams & p,
                         std::vector<float> & out, SynthTiming & tm, std::string & err) {
    const auto segs = split_text(p.text, p.split_method, p.seg_chars > 0 ? (size_t) p.seg_chars : 8);
    tm.segments = (int) segs.size();
    out.clear();
    std::shared_ptr<const RefPrep> ref;
    std::shared_ptr<const PromptPrep> prm;
    if (!ensure_ref_locked(st, side, p, ref, prm, tm, err)) return false;
    const char * pf_env = std::getenv("GSV_G2P_PREFETCH");
    const bool pf_enabled = !(pf_env && std::atoi(pf_env) == 0);
    SegmentG2PPrefetch prefetch(side, segs, p.text_lang, pf_enabled);
    const char * bb_env = std::getenv("GSV_BERT_BATCH");

    const bool batch_mode = segs.size() > 1 && bb_env && std::atoi(bb_env) != 0;
    std::vector<std::shared_ptr<const TextPrep>> prepared_batch;
    if (batch_mode && !prepare_all_segment_texts_batched(st, side, p, segs, prepared_batch, tm, err))
        return false;
    for (size_t i = 0; i < segs.size(); i++) {
        SynthParams sp = p;
        sp.text = segs[i];
        std::shared_ptr<const TextPrep> tp;
        if (batch_mode) {
            tp = prepared_batch[i];
        } else {
            if (!prepare_segment_text_prefetched(st, side, sp, segs[i], i, prefetch, tp, tm, err))
                return false;
            if (i == 0) prefetch.start_from(st, 1);
        }
        std::vector<float> wav;
        if (!synth_segment_q(st, side, sp, ref, prm, wav, tm, err, &tp)) return false;
        out.insert(out.end(), wav.begin(), wav.end());
        if (i + 1 < segs.size() && p.fragment_interval > 0.0f)
            out.insert(out.end(), (size_t) (p.fragment_interval * engine_sample_rate(st)), 0.0f);
    }
    return true;
}

using stream_pcm_fn = std::function<bool(const int16_t * pcm, size_t n)>;

inline bool synth_text_stream_q(State & st, const SidecarCfg & side, const SynthParams & p,
                                const stream_pcm_fn & sink, SynthTiming & tm, std::string & err) {
    const auto segs = split_text_stream(p.text, p.split_method, 4,
                                       p.seg_chars > 0 ? (size_t) p.seg_chars : 60);
    tm.segments = (int) segs.size();
    std::shared_ptr<const RefPrep> ref;
    std::shared_ptr<const PromptPrep> prm;
    if (!ensure_ref_locked(st, side, p, ref, prm, tm, err)) return false;
    const char * pf_env = std::getenv("GSV_G2P_PREFETCH");
    const bool pf_enabled = !(pf_env && std::atoi(pf_env) == 0);
    SegmentG2PPrefetch prefetch(side, segs, p.text_lang, pf_enabled);

    std::vector<int16_t> pcm;
    auto emit = [&](const std::vector<float> & wav) -> bool {
        pcm.resize(wav.size());
        for (size_t i = 0; i < wav.size(); i++) {
            const float c = std::max(-1.0f, std::min(1.0f, wav[i]));
            pcm[i] = (int16_t) std::lrintf(c * 32767.0f);
        }
        return sink(pcm.data(), pcm.size());
    };

    for (size_t i = 0; i < segs.size(); i++) {
        SynthParams sp = p;
        sp.text = segs[i];
        std::shared_ptr<const TextPrep> tp;
        if (!prepare_segment_text_prefetched(st, side, sp, segs[i], i, prefetch, tp, tm, err))
            return false;
        if (i == 0) prefetch.start_from(st, 1);
        std::vector<float> wav;
        if (!synth_segment_q(st, side, sp, ref, prm, wav, tm, err, &tp)) return false;
        if (!emit(wav)) { err = "client disconnected"; return false; }
        if (i + 1 < segs.size() && p.fragment_interval > 0.0f) {
            const size_t gap = (size_t) (p.fragment_interval * engine_sample_rate(st));
            pcm.assign(gap, 0);
            if (!sink(pcm.data(), pcm.size())) { err = "client disconnected"; return false; }
        }
    }
    return true;
}

inline bool synth_batch_texts_q(State & st, const SidecarCfg & side, const SynthParams & base,
                                const std::vector<std::string> & texts,
                                std::vector<std::vector<float>> & wavs,
                                std::vector<SynthTiming> & tms, std::vector<std::string> & errs,
                                std::string & err, std::string & ec) {
    const size_t n = texts.size();
    wavs.assign(n, {});
    tms.assign(n, SynthTiming{});
    errs.assign(n, std::string{});
    if (st.mock_engine) {
        for (size_t i = 0; i < n; i++) {
            wavs[i].assign(12000, 0.1f);
            tms[i].segments = 1;
            tms[i].phones = 3;
        }
        return true;
    }
    if (!base.voice.empty() && base.voice != st.voice) {
        double ms = 0;
        if (!switch_voice(st, base.voice, err, ms)) { ec = "engine"; return false; }
    }
    SynthParams p = base;
    resolve_auto_params(st, p);
    resolve_v2_sampler_defaults(st, p);

    if (auto e0 = snapshot(st)) {
        if (e0->version().rfind("v2", 0) == 0) {
            for (size_t i = 0; i < n; i++) {
                SynthParams sp = p;
                sp.text = texts[i];
                std::vector<float> w;
                SynthTiming t;
                std::string e;
                if (!synth_text_q(st, side, sp, w, t, e)) {
                    errs[i] = e.empty() ? std::string("synthesize failed") : e;
                } else {
                    wavs[i] = std::move(w);
                    tms[i] = t;
                }
            }
            return true;
        }
    }
    std::shared_ptr<const RefPrep> ref;
    std::shared_ptr<const PromptPrep> prm;
    SynthTiming pre;
    if (!ensure_ref_locked(st, side, p, ref, prm, pre, err)) { ec = "sidecar"; return false; }

    std::vector<BatchUnit> units;
    std::vector<std::vector<size_t>> item_units(n);
    std::vector<double> t_g2p(n, 0), t_bert(n, 0), t_ar(n, 0), t_syn(n, 0), t_cond(n, 0), t_voc2(n, 0);
    for (size_t i = 0; i < n; i++) {
        const auto segs = split_text(texts[i], p.split_method, p.seg_chars > 0 ? (size_t) p.seg_chars : 8);
        tms[i].segments = (int) segs.size();
        for (const auto & seg : segs) {
            BatchUnit u;
            u.item = i;
            u.text = seg;
            std::shared_ptr<const TextPrep> tp;
            const double tg = now_s();
            if (!text_prep_lookup(st, seg, p.text_lang, tp)) {

                auto eng0 = snapshot(st);
                if (!eng0) { errs[i] = "engine not ready"; continue; }
                std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
                if (!lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(p)))) {
                    errs[i] = "engine lock timeout";
                    continue;
                }
                SynthTiming ttmp;
                if (!text_prep_cached(st, *eng0, side, seg, p.text_lang, tp, ttmp, u.err)) {
                    errs[i] = u.err;
                    continue;
                }
                t_bert[i] += ttmp.bert_ms;
                tms[i].text_hits += ttmp.text_hits;
            } else {
                tms[i].text_hits++;
            }
            t_g2p[i] += (now_s() - tg) * 1000.0;
            u.g2p = tp->g2p;
            u.bert = tp->bert;
            if (const char * dbg = std::getenv("GSV_DEBUG_BATCH")) {
                std::fprintf(stderr, "[batch_q] unit i=%zu lang='%s' phones=%zu text='%.20s'\n", i,
                             p.text_lang.c_str(), u.g2p.phones.size(), seg.c_str());
            }
            item_units[i].push_back(units.size());
            units.push_back(std::move(u));
        }
        tms[i].prep_ms = pre.prep_ms;
        tms[i].ref_hits = pre.ref_hits;
    }

    static std::atomic<uint64_t> seed_seq{1};
    std::vector<std::future<std::vector<int32_t>>> futs(units.size());

    for (size_t k = 0; k < units.size(); k++) {
        if (!units[k].err.empty()) continue;
        int sd = p.seed;
        if (sd < 0) sd = (int) ((now_s() * 1000.0) + (double) seed_seq.fetch_add(1));
        units[k].seed = (uint64_t) (uint32_t) sd;
        if (st.ar_batcher) {
            auto task = ar_make_task(ar_key(st.voice, p), units[k].g2p.phones, units[k].bert,
                                     prm->phones, ref->codes, prm->bert, p.max_steps, p.early_stop,
                                     p.sampler, units[k].seed);
            futs[k] = st.ar_batcher->enqueue(task);
        }
    }
    for (size_t k = 0; k < units.size(); k++) {
        if (units[k].err.empty() && futs[k].valid()) {
            std::string e;
            const double ta = now_s();
            if (!ar_take(futs[k], units[k].sem, e)) units[k].err = e;
            t_ar[units[k].item] += (now_s() - ta) * 1000.0;
        }
    }

    const bool pipeline = units.size() >= 2 && std::getenv("GSV_NO_PIPELINE") == nullptr;
    std::vector<double> t_voc(n, 0);
    {
        std::mutex qm;
        std::condition_variable qcv;
        std::deque<std::pair<size_t, std::pair<std::vector<float>, int>>> melq;
        bool feed_done = false;
        auto eng = snapshot(st);
        std::thread voc_th;
        if (pipeline && eng) {
            voc_th = std::thread([&] {
                for (;;) {
                    std::pair<size_t, std::pair<std::vector<float>, int>> item;
                    {
                        std::unique_lock<std::mutex> lk(qm);
                        qcv.wait(lk, [&] { return feed_done || !melq.empty(); });
                        if (melq.empty() && feed_done) return;
                        item = std::move(melq.front());
                        melq.pop_front();
                    }
                    BatchUnit & u = units[item.first];
                    std::vector<float> wav;
                    const double tv = now_s();
                    if (eng->vocode_mel(item.second.first, item.second.second, wav))
                        u.wav = std::move(wav);
                    else
                        u.err = "vocoder failed";
                    t_voc[u.item] += (now_s() - tv) * 1000.0;
                }
            });
        }
        for (size_t k = 0; k < units.size(); k++) {
            BatchUnit & u = units[k];
            if (!u.err.empty() || u.sem.empty()) continue;
            auto eng2 = eng ? eng : snapshot(st);
            if (!eng2) { u.err = "engine not ready"; continue; }
            std::vector<float> mel;
            int melT = 0;
            {
                std::unique_lock<std::timed_mutex> lk(st.compute_mu, std::defer_lock);
                if (!lk.try_lock_for(std::chrono::milliseconds(st.req_timeout_ms(p)))) { u.err = "engine lock timeout"; continue; }
                const int dbn = p.dbcache_fn >= 0 ? p.dbcache_fn : (p.steps >= 16 ? 8 : 0);
                eng2->set_dbcache(dbn, p.dbcache_thr, p.dbcache_warmup, p.dbcache_ds);
                eng2->set_dit_alg(svc::dit_alg_of(p));
                const double ts = now_s();
                try {
                    if (!eng2->synthesize_mel(u.sem, u.g2p.phones, ref->codes, prm->phones, ref->ge,
                                              ref->mel2, ref->mel2_T, p.steps, p.cfg, u.seed, mel, melT,
                                              p.speed, p.skip_steps)) {
                        u.err = "synthesize failed";
                        continue;
                    }
                } catch (const std::exception & e) {
                    std::fprintf(stderr,
                                 "[batch_q] synthesize_mel threw: phones=%zu mel2T=%d steps=%d: %s\n",
                                 u.g2p.phones.size(), ref->mel2_T, p.steps, e.what());
                    u.err = std::string("synthesize exception: ") + e.what();
                    continue;
                }
                t_syn[u.item] += (now_s() - ts) * 1000.0;
                {
                    double cm = 0, dm = 0;
                    eng2->last_stage_ms(cm, dm);
                    t_cond[u.item] += cm;
                    t_voc2[u.item] += dm;
                }
                int ch = 0, cm = 0;
                eng2->dbcache_stats(ch, cm);
                tms[u.item].cache_hits += ch;
                tms[u.item].cache_misses += cm;
                eng2->fea_cache_stats(ch, cm);
                tms[u.item].fea_hits += ch;
            }
            if (voc_th.joinable()) {
                {
                    std::lock_guard<std::mutex> lk(qm);
                    melq.emplace_back(k, std::make_pair(std::move(mel), melT));
                }
                qcv.notify_one();
            } else {
                std::vector<float> wav;
                const double tv = now_s();
                if (eng2->vocode_mel(mel, melT, wav)) u.wav = std::move(wav);
                else u.err = "vocoder failed";
                t_voc[u.item] += (now_s() - tv) * 1000.0;
            }
        }
        if (voc_th.joinable()) {
            {
                std::lock_guard<std::mutex> lk(qm);
                feed_done = true;
            }
            qcv.notify_all();
            voc_th.join();
        }
    }
    for (size_t i = 0; i < n; i++) {
        tms[i].g2p_ms = t_g2p[i];
        tms[i].bert_ms = t_bert[i];
        tms[i].ar_ms = t_ar[i];
        tms[i].cond_ms = t_cond[i];
        tms[i].dit_ms = t_voc2[i];
        tms[i].voc_ms = t_voc[i];
        tms[i].synth_ms = t_syn[i] + t_voc[i];
    }
    for (size_t i = 0; i < n; i++) {
        if (!errs[i].empty()) continue;
        bool bad = false;
        for (size_t k : item_units[i])
            if (!units[k].err.empty()) { errs[i] = units[k].err; bad = true; break; }
        if (bad) continue;
        std::vector<float> merged;
        for (size_t j = 0; j < item_units[i].size(); j++) {
            const auto & u = units[item_units[i][j]];
            merged.insert(merged.end(), u.wav.begin(), u.wav.end());
            if (j + 1 < item_units[i].size() && p.fragment_interval > 0.0f)
                merged.insert(merged.end(), (size_t) (p.fragment_interval * kSampleRate), 0.0f);
            tms[i].phones += (int) u.g2p.phones.size();
        }
        if (merged.empty()) errs[i] = "empty output";
        else wavs[i] = std::move(merged);
    }
    return true;
}

struct SynthResult {
    std::vector<float> wav;
    std::string err;
    SynthTiming tm;
};

struct SynthReq {
    SynthParams p;
    std::string text;
    std::promise<SynthResult> prom;
};

struct SynthScheduler {
    State * st = nullptr;
    SidecarCfg side;
    std::deque<std::shared_ptr<SynthReq>> q;
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::shared_ptr<SynthReq>>> gq;
    std::mutex gm;
    std::condition_variable gcv;
    bool stop = false;
    std::thread form;
    std::vector<std::thread> pool;
    int n_workers = 2;
    std::atomic<uint64_t> n_batches{0}, n_texts{0};
    static constexpr size_t kMaxTexts = 8;
    static constexpr int kGraceMs = 25;

    void start(State * s, const SidecarCfg & sc) {
        st = s;
        side = sc;
        if (const char * w = std::getenv("GSV_SCHED_WORKERS")) {
            const int n = std::atoi(w);
            if (n >= 1 && n <= 4) n_workers = n;
        }
        form = std::thread([this] { run(); });
        for (int i = 0; i < n_workers; i++) pool.emplace_back([this] { worker(); });
    }
    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv.notify_all();
        gcv.notify_all();
        if (form.joinable()) form.join();
        for (auto & t : pool) if (t.joinable()) t.join();
        std::deque<std::shared_ptr<SynthReq>> left;
        {
            std::lock_guard<std::mutex> lk(m);
            left.swap(q);
        }
        for (auto & r : left) r->prom.set_value(SynthResult{{}, "server shutting down"});
        std::deque<std::vector<std::shared_ptr<SynthReq>>> gleft;
        {
            std::lock_guard<std::mutex> lk(gm);
            gleft.swap(gq);
        }
        for (auto & g : gleft)
            for (auto & r : g) r->prom.set_value(SynthResult{{}, "server shutting down"});
    }
    std::future<SynthResult> submit(const SynthParams & p, const std::string & text) {
        auto r = std::make_shared<SynthReq>();
        r->p = p;
        r->text = text;
        auto fut = r->prom.get_future();
        {
            std::lock_guard<std::mutex> lk(m);
            q.push_back(r);
        }
        cv.notify_all();
        return fut;
    }

    void run() {
        for (;;) {
            std::vector<std::shared_ptr<SynthReq>> group;
            {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop) return;
                group.push_back(q.front());
                q.pop_front();
                const std::string key = ar_key(st->voice, group[0]->p);
                const auto deadline = std::chrono::steady_clock::now() +
                                      std::chrono::milliseconds(kGraceMs);
                while (group.size() < kMaxTexts) {
                    if (!cv.wait_until(lk, deadline, [&] { return stop || !q.empty(); })) break;
                    if (stop) break;
                    auto it = std::find_if(q.begin(), q.end(), [&](const std::shared_ptr<SynthReq> & x) {
                        return ar_key(st->voice, x->p) == key;
                    });
                    if (it == q.end()) break;
                    group.push_back(*it);
                    q.erase(it);
                }
                if (stop) {
                    for (auto & r : group) r->prom.set_value(SynthResult{{}, "server shutting down"});
                    return;
                }
            }
            {
                std::lock_guard<std::mutex> lk(gm);
                gq.push_back(std::move(group));
            }
            gcv.notify_one();
        }
    }

    void worker() {
        for (;;) {
            std::vector<std::shared_ptr<SynthReq>> group;
            {
                std::unique_lock<std::mutex> lk(gm);
                gcv.wait(lk, [&] { return stop || !gq.empty(); });
                if (gq.empty()) return;
                group = std::move(gq.front());
                gq.pop_front();
            }
            execute(group);
        }
    }

    void execute(std::vector<std::shared_ptr<SynthReq>> & group) {
        std::vector<std::string> texts;
        texts.reserve(group.size());
        for (auto & r : group) texts.push_back(r->text);
        std::vector<std::vector<float>> wavs;
        std::vector<SynthTiming> tms;
        std::vector<std::string> errs;
        std::string err, ec;
        bool ok = false;
        try {
            ok = synth_batch_texts_q(*st, side, group[0]->p, texts, wavs, tms, errs, err, ec);
        } catch (const std::exception & e) {
            err = std::string("exception: ") + e.what();
        }
        n_batches++;
        n_texts += group.size();
        for (size_t i = 0; i < group.size(); i++) {
            if (ok && i < wavs.size() && !wavs[i].empty()) {
                group[i]->prom.set_value(SynthResult{std::move(wavs[i]), "",
                                                     (i < tms.size() ? tms[i] : SynthTiming{})});
            } else {
                const std::string e = (i < errs.size() && !errs[i].empty()) ? errs[i] : err;
                group[i]->prom.set_value(SynthResult{{}, e.empty() ? "synthesis failed" : e});
            }
        }
    }
};

}
