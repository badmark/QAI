cmake_minimum_required(VERSION 3.22.1)
project(qpixel_jni LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

set(QPIXEL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../..")

set(QPIXEL_CORE_SRCS
    ${QPIXEL_ROOT}/src/qpixel_config.c
    ${QPIXEL_ROOT}/src/qpixel_quant.c
    ${QPIXEL_ROOT}/src/qpixel_expert_cache.c
    ${QPIXEL_ROOT}/src/qpixel_backend_cpu.c
    ${QPIXEL_ROOT}/src/qpixel_backend_npu_litert.c
    ${QPIXEL_ROOT}/src/qpixel_loader.c
    ${QPIXEL_ROOT}/src/qpixel_model.c
    ${QPIXEL_ROOT}/src/qpixel_tokenizer.c
    ${QPIXEL_ROOT}/src/qpixel_sampler.c
)

add_library(qpixel_jni SHARED
    qpixel_jni.c
    ${QPIXEL_CORE_SRCS}
)

target_include_directories(qpixel_jni PRIVATE ${QPIXEL_ROOT}/include)
target_compile_options(qpixel_jni PRIVATE -O3 -Wall -Wextra -Werror)

if(ANDROID_ABI STREQUAL "arm64-v8a")
    # Pixel 11 Pro (Tensor G6 ARMv9 cores: NEON + DotProd + FP16)
    target_compile_options(qpixel_jni PRIVATE -march=armv8.2-a+dotprod+fp16)
endif()

find_library(log-lib log)
target_link_libraries(qpixel_jni PRIVATE ${log-lib} m dl)
