cmake_minimum_required(VERSION 3.20)
project(shm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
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
    nms.cpp)
set(SHM_AI_SOURCES
    ai/runtime_info.cpp
    ai/device.cpp)
set(SHM_CODE2D_SOURCES)
set(SHM_OCR_SOURCES)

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

# Console harness that mimics the LabVIEW usage (train -> save -> load ->
# concurrent find from N threads).
add_executable(shm_test shm_test.cpp)
target_link_libraries(shm_test PRIVATE shm)

# Validation / stress / robustness harness (determinism, sub-pixel accuracy,
# edge cases, memory stability, fuzz).
add_executable(shm_stress shm_stress.cpp)
target_link_libraries(shm_stress PRIVATE shm)

# Keep the OpenCV runtime next to the binaries so both run without PATH edits.
if(MSVC)
    find_file(OPENCV_WORLD_DLL NAMES opencv_world4140.dll opencv_world4xx.dll
              HINTS "${OpenCV_DIR}"
              PATH_SUFFIXES x64/vc16/bin x64/vc17/bin ../x64/vc16/bin ../x64/vc17/bin)
    if(OPENCV_WORLD_DLL)
        add_custom_command(TARGET shm_test POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${OPENCV_WORLD_DLL}" $<TARGET_FILE_DIR:shm_test>)
    else()
        message(WARNING "opencv_world*.dll not found next to OpenCV_DIR; copy it next to shm.dll manually")
    endif()
endif()
