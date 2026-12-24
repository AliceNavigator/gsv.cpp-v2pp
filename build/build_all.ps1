param([int]$Jobs = 6, [switch]$SkipLlama, [string]$VulkanSdk = $env:VULKAN_SDK)
$ErrorActionPreference = 'Stop'
$Repo  = Split-Path -Parent $PSScriptRoot
$Gsv   = Join-Path $Repo 'engine\gsv.cpp'
$Llama = Join-Path $Repo 'third_party\llama.cpp'
if (-not $VulkanSdk) { throw 'Set VULKAN_SDK or pass -VulkanSdk' }
$Vk = (Resolve-Path $VulkanSdk).Path
$VkLib = @((Join-Path $Vk 'lib\vulkan-1.lib'), (Join-Path $Vk 'Lib\vulkan-1.lib')) | Where-Object { Test-Path $_ } | Select-Object -First 1
$Glslc = @((Join-Path $Vk 'bin\glslc.exe'), (Join-Path $Vk 'Bin\glslc.exe')) | Where-Object { Test-Path $_ } | Select-Object -First 1
$Spirv = Join-Path $Vk 'share\cmake\SPIRV-Headers'
if (-not (Test-Path $Spirv)) { $Spirv = Join-Path $Vk 'Lib\cmake\SPIRV-Headers' }
if (-not (Test-Path (Join-Path $Llama 'ggml\include\ggml.h'))) { throw 'Missing third_party\llama.cpp (see README)' }
if (-not $VkLib) { throw 'vulkan-1.lib not found under VULKAN_SDK' }
if (-not $Glslc) { throw 'glslc.exe not found under VULKAN_SDK' }
Remove-Item Env:https_proxy, Env:http_proxy -ErrorAction SilentlyContinue
$env:VULKAN_SDK = $Vk
$env:VK_ICD_FILENAMES = $null

if (-not $SkipLlama) {
    cmake -S $Llama -B "$Llama\build-vk-rel" -G 'Visual Studio 17 2022' -A x64 `
        -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON `
        -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF `
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF `
        -DCMAKE_BUILD_TYPE=Release `
        "-DVulkan_LIBRARY=$VkLib" "-DVulkan_GLSLC_EXECUTABLE=$Glslc" "-DSPIRV-Headers_DIR=$Spirv"
    if ($LASTEXITCODE -ne 0) { throw 'llama.cpp configure failed' }
    cmake --build "$Llama\build-vk-rel" --config Release --target ggml ggml-base ggml-cpu ggml-vulkan -j $Jobs
    if ($LASTEXITCODE -ne 0) { throw 'llama.cpp build failed' }
}

cmake -S $Gsv -B "$Gsv\build" -G 'Visual Studio 17 2022' -A x64 `
    "-DGSV_LLAMA_DIR=$Llama" "-DGSV_GGML_LIB_DIR=$Llama\build-vk-rel" `
    -DGSV_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { throw 'gsv configure failed' }
cmake --build "$Gsv\build" --config Release --target gsv_server -j $Jobs
if ($LASTEXITCODE -ne 0) { throw 'gsv build failed' }
Write-Host "Built: $Gsv\build\Release\gsv_server.exe"
