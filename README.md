# gsv.cpp v2ProPlus

 From [gsv.cpp](https://github.com/KakaruHayate/gsv.cpp).

C++/ggml inference for GPT-SoVITS v2ProPlus (32 kHz) on Vulkan, with a Python
text sidecar, a TLM-compatible OGG proxy and GGUF/ONNX export tools.

To meet my need for speech synthesis on an idle iGPU while playing Minecraft with the TLM mod.

## Quick start

Windows (integration package): download [here](https://huggingface.co/AliceN/gsv.cpp-v2pp/resolve/main/gsvcpp_v2pp_win64_igpu_full.7z), extract it anywhere and run `start.bat`.

## Layout

| Path | Contents |
|---|---|
| `engine/gsv.cpp/` | Patched gsv.cpp source: engine, HTTP server, export tools |
| `engine/llama-overlay/` | Modified llama.cpp files (overlay on pinned commit) |
| `runtime/frontend/` | Text sidecar, reference conditioning and vendored G2P frontend |
| `runtime/scripts/` | Launch scripts, OGG proxy, helper/benchmark scripts |
| `build/build_all.ps1` | Windows build script |

## Build

Requires Windows x64, Visual Studio 2022 (C++), CMake, a Vulkan SDK with
`glslc` and `vulkan-1.lib`, and Python 3.11 with `torch`, `gguf`, `numpy`,
`onnx`, `onnxruntime`, `soundfile` (conversion tools only).

```powershell
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
git -C third_party/llama.cpp checkout f0c41e0168dfd4b5ef72b21d1a311b24cc7a894a
Copy-Item -Recurse -Force engine\llama-overlay\* third_party\llama.cpp\
powershell -ExecutionPolicy Bypass -File build\build_all.ps1
```

## Run

The runtime directory is assembled separately; it is not part of this repository:

```text
<runtime>/
  bin/                 gsv_server.exe, ggml*.dll
  models_nikki/        AR, SoVITS, BERT, HuBERT GGUFs, ref conditioning
  ref/                 reference wav + .svge + .prompt.txt
  frontend/            runtime/frontend from this repo
  frontend_models/     G2PW, BERT tokenizer, NLTK, language detect, SV ONNX
  py/                  portable Python 3.10 with runtime dependencies
  scripts/             runtime/scripts from this repo
```

Start all services with `scripts\start_server.bat` (fixed reference),
`scripts\start_server_anyref.bat` (per-request reference), `scripts\start_sidecar.bat`,
`scripts\start_proxy.bat`, or `scripts\start_all.bat`. Direct TTS is served on
`http://127.0.0.1:9880/tts`; the TLM-compatible OGG endpoint is on `http://127.0.0.1:9883/tts`.

Common environment variables: `GSV_CPU_OFFLOAD` (`0` all on GPU, `1` AR/BERT on CPU),
`GSV_V2_FIXED_REF` (fixed reference wav), `GSV_V2_F16`, `GSV_V2_WARMUP_TEXT`,
`GSV_SVGE_SV_MODEL`, `GSV_SVGE_COND_MODEL`.

## Models

Model weights and frontend data are not included. Export them from GPT-SoVITS
v2ProPlus checkpoints with `engine/gsv.cpp/tools/export_gguf/`; the reference
conditioning `.svge` is computed by `runtime/scripts/precompute_v2pp_ge.py` or on
demand by `runtime/frontend/svge_ort.py`.
