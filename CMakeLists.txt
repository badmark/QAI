cmake_minimum_required(VERSION 3.18)
project(QPixelAI LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(QPIXEL_LIB_SOURCES
    src/qpixel_config.c
    src/qpixel_quant.c
    src/qpixel_expert_cache.c
    src/qpixel_backend_cpu.c
    src/qpixel_backend_npu_litert.c
    src/qpixel_loader.c
    src/qpixel_model.c
    src/qpixel_tokenizer.c
    src/qpixel_sampler.c
)

add_library(qpixel STATIC ${QPIXEL_LIB_SOURCES})
target_include_directories(qpixel PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(qpixel PRIVATE -Wall -Wextra -Werror -O3)

if(ANDROID)
    # Pixel 11 Pro: ARMv9-A + NEON + DotProd + FP16 + Google LiteRT NPU runtime
    target_compile_options(qpixel PRIVATE -march=armv8.2-a+dotprod+fp16)
    target_link_libraries(qpixel PUBLIC m dl log)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(qpixel PRIVATE -mavx2 -mfma -mf16c)
    target_link_libraries(qpixel PUBLIC m pthread dl)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(qpixel PRIVATE -march=armv8.2-a+dotprod+fp16)
    target_link_libraries(qpixel PUBLIC m pthread dl)
else()
    target_link_libraries(qpixel PUBLIC m pthread dl)
endif()

add_executable(qpixel_cli src/main.c)
target_link_libraries(qpixel_cli PRIVATE qpixel)

add_executable(test_qpixel tests/test_qpixel.c)
target_link_libraries(test_qpixel PRIVATE qpixel)
