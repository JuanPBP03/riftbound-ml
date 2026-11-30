cmake_minimum_required(VERSION 3.20)
project(riftbound_py LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# alpharune's libraries are static, but they get linked into a shared
# Python module, so they must be compiled as position-independent code.
# This has to be set BEFORE add_subdirectory(alpharune).
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Default: the pinned submodule in external/alpharune. Override with
# -DALPHARUNE_DIR=/path/to/alpharune to build against another checkout.
if(NOT ALPHARUNE_DIR)
    set(ALPHARUNE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../external/alpharune)
endif()
get_filename_component(ALPHARUNE_DIR ${ALPHARUNE_DIR} ABSOLUTE)
if(NOT EXISTS ${ALPHARUNE_DIR}/CMakeLists.txt)
    message(FATAL_ERROR "alpharune not found in ${ALPHARUNE_DIR}. "
                        "Run: git submodule update --init")
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
# pybind11: use an installed copy if CMake can find one (pip's, passed in by
# setup.sh as pybind11_DIR); otherwise download it, so the build doesn't depend
# on which Python pip installed into.
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
    message(STATUS "pybind11 not found – downloading it")
    include(FetchContent)
    FetchContent_Declare(pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v3.1.0
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(pybind11)
endif()

# Pull in the engine's build (which also downloads OpenSpiel + abseil).
# EXCLUDE_FROM_ALL: only what we link is built.
add_subdirectory(${ALPHARUNE_DIR} alpharune EXCLUDE_FROM_ALL)

# alpharune fetched OpenSpiel inside its own directory scope; look its
# source folder up here too (the OpenSpiel-layer sources include
# "open_spiel/spiel.h").
include(FetchContent)
FetchContent_GetProperties(open_spiel)

# The OpenSpiel-layer files (riftbound_game.cpp / riftbound_state.cpp) and the
# search agents (mcts_agent.cpp) are compiled straight into the module, the
# same way alpharune's own `riftbound` binary does it. riftbound_game.cpp
# registers the game with OpenSpiel at load time, and that registration would
# be dropped by the linker if it came from a static library.
pybind11_add_module(riftbound_py
    env.cpp
    ${ALPHARUNE_DIR}/src/agents/mcts_agent.cpp
    ${ALPHARUNE_DIR}/src/openspiel/riftbound_game.cpp
    ${ALPHARUNE_DIR}/src/openspiel/riftbound_state.cpp
    $<TARGET_OBJECTS:algorithms>
    $<TARGET_OBJECTS:game_transforms>
    $<TARGET_OBJECTS:utils>
)
target_include_directories(riftbound_py PRIVATE ${open_spiel_SOURCE_DIR})
target_link_libraries(riftbound_py PRIVATE
    riftbound_core
    open_spiel_core
    # abseil: OpenSpiel's link list doesn't propagate to consumers, so it is
    # repeated here (the same list as alpharune's `riftbound` target).
    absl::algorithm absl::flags absl::flags_parse absl::flat_hash_map
    absl::optional absl::random_random absl::str_format absl::strings absl::time
)