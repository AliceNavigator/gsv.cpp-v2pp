#pragma once

#include <cstddef>
#include <cstring>
#include <initializer_list>

#include "ggml.h"
#include "ggml-backend.h"

static inline bool gsv_gguf_prefix_match(const char * name, std::initializer_list<const char *> prefixes) {
    for (const char * p : prefixes) {
        const size_t n = std::strlen(p);
        if (std::strncmp(name, p, n) == 0) return true;
    }
    return false;
}

static inline ggml_backend_buffer_t gsv_alloc_prefix_tensors(
        ggml_context * src, ggml_backend_t backend,
        std::initializer_list<const char *> prefixes, ggml_context ** out_ctx) {
    if (src == nullptr || backend == nullptr || out_ctx == nullptr) return nullptr;

    int n = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(src); t != nullptr; t = ggml_get_next_tensor(src, t))
        if (gsv_gguf_prefix_match(t->name, prefixes)) n++;
    if (n == 0) return nullptr;

    ggml_init_params ip = { (size_t) n * ggml_tensor_overhead() + 16 * 1024, nullptr,  true };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) return nullptr;

    for (ggml_tensor * t = ggml_get_first_tensor(src); t != nullptr; t = ggml_get_next_tensor(src, t)) {
        if (!gsv_gguf_prefix_match(t->name, prefixes)) continue;
        ggml_tensor * nt = ggml_dup_tensor(ctx, t);
        if (nt == nullptr) { ggml_free(ctx); return nullptr; }
        ggml_set_name(nt, t->name);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) { ggml_free(ctx); return nullptr; }
    *out_ctx = ctx;
    return buf;
}
