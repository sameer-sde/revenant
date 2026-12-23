cmake_minimum_required(VERSION 3.25)
project(revenant LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# MLX's C++ library ships inside the Python package, so the engine and the
# experiments run exactly the same version.
find_package(Python 3.10 COMPONENTS Interpreter REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import mlx.core as m, os; print(os.path.dirname(m.__file__))"
  OUTPUT_VARIABLE MLX_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(MLX CONFIG REQUIRED PATHS "${MLX_DIR}" NO_DEFAULT_PATH)

include(FetchContent)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
  URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d)
FetchContent_Declare(httplib
  URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.72.0.tar.gz
  URL_HASH SHA256=9de44ef21c61ed0ab09d2f3d3ee31fb3d51b7c2926c6da4623f409df8ba2f510)
FetchContent_MakeAvailable(json)
FetchContent_GetProperties(httplib)
if(NOT httplib_POPULATED)
  FetchContent_Populate(httplib)  # one header, so there is nothing to build
endif()
find_package(Threads REQUIRED)

add_library(engine STATIC src/model.cpp src/engine.cpp)
target_include_directories(engine PUBLIC src)
target_compile_options(engine PUBLIC -Wall -Wextra)
target_link_libraries(engine PUBLIC mlx nlohmann_json::nlohmann_json)

add_executable(revenant src/main.cpp)
target_link_libraries(revenant PRIVATE engine)

add_executable(revenant_server src/server.cpp)
target_include_directories(revenant_server SYSTEM PRIVATE ${httplib_SOURCE_DIR})
target_link_libraries(revenant_server PRIVATE engine Threads::Threads)

add_executable(slot_cache_test tests/slot_cache_test.cpp)
target_link_libraries(slot_cache_test PRIVATE engine)

add_executable(engine_test tests/engine_test.cpp)
target_link_libraries(engine_test PRIVATE engine)

add_executable(crash_test tests/crash_test.cpp)
target_link_libraries(crash_test PRIVATE engine)
