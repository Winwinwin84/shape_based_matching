cmake_minimum_required(VERSION 3.20)
project(shm LANGUAGES CXX)

# C++20: required by the vendored zxing-cpp 3.2.2 interface headers
# (ZXAlgorithms.h uses std::ranges + requires unconditionally). All shm sources
# compile under the same standard - one ABI, no mixed-standard ODR risk.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    # /MT static CRT so shm.dll does not depend on a VC redist of its own;
    # /arch:AVX2 enables the MIPP AVX2 paths (Ryzen 7940H).
    add_compile_options(/O2 /arch:AVX2 /utf-8 /wd4068 /wd4244 /wd4267 /wd4101 /wd4996 /wd4305)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
else()
    # Original unix flags (GCC/Clang): real OpenMP reduction support there.
    add_compile_options(-O3 -march=native -fopenmp -Wall -Wno-sign-compare)
endif()

find_package(OpenCV 4 REQUIRED)

# Module layout (CODE_OCR_ROADMAP.md):
#   core      — existing shape matching (untouched behaviour)
#   ai/       — shared AI runtime layer (CORE, C4-C10)
#   code2d/   — Track A: QR/DataMatrix decode + AI enhance + grading (A1-A22)
#   ocr/      — Track B: IC-chip OCR + OCV (B1-B15)
# Tracks add their sources to their own list; shared files stay append-only.
set(SHM_CORE_SOURCES
    line2Dup.cpp
    shm_api.cpp
    nms.cpp
    icp_refine.cpp
    scratch_pool.h)
set(SHM_AI_SOURCES
    ai/runtime_info.cpp
    ai/device.cpp
    ai/ort_runtime.cpp
    ai/sha256.cpp
    ai/json.cpp
    ai/module_dir.cpp
    ai/model_loader.cpp
    ai/cuda_pack.cpp
    ai/gpu_guard.cpp)
set(SHM_CODE2D_SOURCES
    code2d/code_decode.cpp
    code2d/code_api.cpp
    code2d/code_verify.cpp
    code2d/code_pipeline.cpp
    code2d/code_grade.cpp
    code2d/code_grade_api.cpp)
set(SHM_OCR_SOURCES
    ocr/ocr_read.cpp
    ocr/pattern.cpp
    ocr/ocr_verify.cpp
    ocr/ocr_api.cpp)

add_library(shm SHARED
    ${SHM_CORE_SOURCES}
    ${SHM_AI_SOURCES}
    ${SHM_CODE2D_SOURCES}
    ${SHM_OCR_SOURCES})
target_include_directories(shm PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/MIPP
    ${CMAKE_CURRENT_SOURCE_DIR}/ai
    ${CMAKE_CURRENT_SOURCE_DIR}/code2d
    ${CMAKE_CURRENT_SOURCE_DIR}/ocr
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(shm PUBLIC ${OpenCV_LIBS})

# --- Track A: vendored zxing-cpp (A1) ---------------------------------------
# Pinned source under third_party/zxing/ (v2.3.0, Apache-2.0, readers only).
# ZXING_EXPERIMENTAL_API is enabled so Barcode exposes symbol(), the decoded
# module matrix the A16-A18 grading engine compares sampled modules against.
# It is a PUBLIC flag in the vendored build, so the library and every consumer
# in this tree compile with the identical Result layout.
set(ZXING_EXPERIMENTAL_API ON)
add_subdirectory(third_party/zxing EXCLUDE_FROM_ALL)
# Built as a static library with the project's shared MSVC flags
# (/MT /O2 /arch:AVX2 /utf-8); its include dirs propagate to shm for code2d/.
target_link_libraries(shm PRIVATE ZXing)

# --- ONNX Runtime (CORE C6) -------------------------------------------------
# Optional: when not found, the AI runtime compiles as stubs (reports
# unavailable via shm_runtime_info and returns SHM_ERR_UNSUPPORTED).
# Point ONNXRUNTIME_DIR at an extracted onnxruntime-win-x64-<ver> package
# (contains include/ and lib/). Binaries stay outside the git repo.
set(ONNXRUNTIME_DIR "" CACHE PATH "ONNX Runtime package root (include/ + lib/)")
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_c_api.h
          HINTS "${ONNXRUNTIME_DIR}" "$ENV{ONNXRUNTIME_DIR}"
          PATH_SUFFIXES include)
find_library(ONNXRUNTIME_LIB onnxruntime
             HINTS "${ONNXRUNTIME_DIR}" "$ENV{ONNXRUNTIME_DIR}"
             PATH_SUFFIXES lib lib64)
if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
    message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIB}")
    target_compile_definitions(shm PRIVATE SHM_HAVE_ONNXRUNTIME=1)
    target_include_directories(shm PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
    # NOTE: intentionally NOT linked against onnxruntime.lib. ort_runtime.cpp
    # loads the bundled onnxruntime.dll explicitly from shm.dll's directory so
    # the inbox C:\Windows\System32\onnxruntime.dll (v1.17.x on Win11) can
    # never shadow the pinned runtime. DLLs are copied next to shm.dll below.
    if(MSVC)
        get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)
        file(GLOB ORT_RUNTIME_DLLS "${ONNXRUNTIME_LIB_DIR}/onnxruntime*.dll")
        if(NOT ORT_RUNTIME_DLLS)
            find_file(ORT_RUNTIME_DLL_ONLY NAMES onnxruntime.dll
                      HINTS "${ONNXRUNTIME_DIR}" "$ENV{ONNXRUNTIME_DIR}"
                      PATH_SUFFIXES lib lib64 bin)
            if(ORT_RUNTIME_DLL_ONLY)
                set(ORT_RUNTIME_DLLS "${ORT_RUNTIME_DLL_ONLY}")
            endif()
        endif()
        foreach(_dll IN LISTS ORT_RUNTIME_DLLS)
            add_custom_command(TARGET shm POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" $<TARGET_FILE_DIR:shm>)
        endforeach()
    endif()
else()
    message(STATUS "ONNX Runtime not found (set ONNXRUNTIME_DIR): building AI runtime stub")
endif()

# Console harness that mimics the LabVIEW usage (train -> save -> load ->
# concurrent find from N threads).
add_executable(shm_test shm_test.cpp)
target_link_libraries(shm_test PRIVATE shm)

# Validation / stress / robustness harness (determinism, sub-pixel accuracy,
# edge cases, memory stability, fuzz).
add_executable(shm_stress shm_stress.cpp)
target_link_libraries(shm_stress PRIVATE shm)

# Vision pipeline benchmark / stress harness (CORE C10 skeleton). Runs the
# shared runtime/device/match stages and emits a baseline log; Track A/B
# stages plug in here as their APIs land.
add_executable(shm_vision_stress shm_vision_stress.cpp)
target_link_libraries(shm_vision_stress PRIVATE shm)

# Track A internal decode probe (A2): exercises code_decode.cpp directly
# before the public shm_code_decode C API exists (A3).
add_executable(shm_code_probe code2d/code_decode_test.cpp code2d/code_decode.cpp)
target_include_directories(shm_code_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/code2d)
target_link_libraries(shm_code_probe PRIVATE ZXing ${OpenCV_LIBS})

# Track A public C API test (A3): links shm.dll and uses only shm_api.h.
add_executable(shm_code_api_test code2d/code_api_test.cpp)
target_link_libraries(shm_code_api_test PRIVATE shm ${OpenCV_LIBS})

# Track A synthetic stress matrix (A5): QR/DM variants x degradation conditions.
add_executable(shm_code_matrix code2d/code_matrix.cpp code2d/code_synth.cpp)
target_link_libraries(shm_code_matrix PRIVATE shm ${OpenCV_LIBS})

# Track A classical baseline runner (A6): user sample manifest or synthetic freeze.
add_executable(shm_code_baseline code2d/code_baseline.cpp code2d/code_synth.cpp)
target_link_libraries(shm_code_baseline PRIVATE shm ${OpenCV_LIBS})

# Track A dataset + quad annotation tooling (A10).
add_executable(shm_code_data code2d/code_data.cpp code2d/code_synth.cpp)
target_link_libraries(shm_code_data PRIVATE shm ${OpenCV_LIBS})

# Track A AI pipeline test (A12): compiles the pipeline translation units
# directly (like shm_code_probe does for the decode wrapper) so the internal
# detector / rectification / post-processing API can be exercised, including a
# real ONNX detector when ONNX Runtime is available.
add_executable(shm_code_pipeline_test
    code2d/code_pipeline_test.cpp
    code2d/code_pipeline.cpp
    code2d/code_decode.cpp
    code2d/code_synth.cpp
    ai/json.cpp
    ai/ort_runtime.cpp
    ai/cuda_pack.cpp
    ai/sha256.cpp
    ai/module_dir.cpp)
target_include_directories(shm_code_pipeline_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/code2d
    ${CMAKE_CURRENT_SOURCE_DIR}/ai
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(shm_code_pipeline_test PRIVATE ZXing ${OpenCV_LIBS})
if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIB)
    target_compile_definitions(shm_code_pipeline_test PRIVATE SHM_HAVE_ONNXRUNTIME=1)
    target_include_directories(shm_code_pipeline_test PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
endif()

# Track A AI A/B benchmark + tolerance tests (A14/A15), public API only.
add_executable(shm_code_ab code2d/code_ab.cpp code2d/code_synth.cpp)
target_link_libraries(shm_code_ab PRIVATE shm ${OpenCV_LIBS})

# Track A grading engine tests (A16-A22): compiles the grading + decode
# translation units directly (internal engine checks) and links shm for the
# public shm_code_grade entry point.
add_executable(shm_code_grade_test
    code2d/code_grade_test.cpp
    code2d/code_grade.cpp
    code2d/code_decode.cpp
    code2d/code_synth.cpp)
target_include_directories(shm_code_grade_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/code2d
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(shm_code_grade_test PRIVATE shm ZXing ${OpenCV_LIBS})

# Track B OCR functional/robustness harness (B8/B9). pattern.cpp is compiled
# in directly (internal symbol, not exported from shm.dll).
add_executable(shm_ocr_test ocr/ocr_test.cpp ocr/pattern.cpp)
target_link_libraries(shm_ocr_test PRIVATE shm)

# Keep the OpenCV runtime next to the binaries so both run without PATH edits.
if(MSVC)
    find_file(OPENCV_WORLD_DLL NAMES opencv_world4140.dll opencv_world4xx.dll
              HINTS "${OpenCV_DIR}"
              PATH_SUFFIXES x64/vc16/bin x64/vc17/bin ../x64/vc16/bin ../x64/vc17/bin)
    if(OPENCV_WORLD_DLL)
        foreach(_tgt shm_test shm_vision_stress shm_code_probe shm_code_api_test shm_code_matrix shm_code_baseline shm_code_data shm_code_pipeline_test shm_code_ab shm_code_grade_test shm_ocr_test)
            add_custom_command(TARGET ${_tgt} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${OPENCV_WORLD_DLL}" $<TARGET_FILE_DIR:${_tgt}>)
        endforeach()
    else()
        message(WARNING "opencv_world*.dll not found next to OpenCV_DIR; copy it next to shm.dll manually")
    endif()
endif()
