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
FetchContent_MakeAvailable(json)

add_library(engine STATIC src/model.cpp src/engine.cpp)
target_include_directories(engine PUBLIC src)
target_compile_options(engine PUBLIC -Wall -Wextra)
target_link_libraries(engine PUBLIC mlx nlohmann_json::nlohmann_json)

add_executable(revenant src/main.cpp)
target_link_libraries(revenant PRIVATE engine)

add_executable(slot_cache_test tests/slot_cache_test.cpp)
target_link_libraries(slot_cache_test PRIVATE engine)

add_executable(engine_test tests/engine_test.cpp)
target_link_libraries(engine_test PRIVATE engine)

add_executable(crash_test tests/crash_test.cpp)
target_link_libraries(crash_test PRIVATE engine)
