#pragma once

#include <cstdio>
#include <filesystem>
#include <string>

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace gsvpath {

inline std::wstring utf8_to_wide(const std::string & s) {
    if (s.empty()) return std::wstring();
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                      s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return std::wstring(s.begin(), s.end());
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), &w[0], n);
    return w;
}

inline std::filesystem::path from_utf8(const std::string & s) {
    return std::filesystem::path(utf8_to_wide(s));
}

inline FILE * open_read(const std::string & s) {
    return _wfopen(utf8_to_wide(s).c_str(), L"rb");
}

}
#else

namespace gsvpath {

inline std::filesystem::path from_utf8(const std::string & s) { return std::filesystem::path(s); }
inline FILE * open_read(const std::string & s) { return std::fopen(s.c_str(), "rb"); }

}
#endif
