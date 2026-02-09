cmake_minimum_required(VERSION 3.16)
project(EvolvingAIsSimulation VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags (use generator expressions for cross-platform compatibility)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
    set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra")
    # Only use -march=native on non-Apple platforms (causes issues on Apple Silicon)
    if(NOT APPLE)
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -march=native")
    endif()
elseif(MSVC)
    set(CMAKE_CXX_FLAGS_RELEASE "/O2 /DNDEBUG")
    set(CMAKE_CXX_FLAGS_DEBUG "/Od /Zi /W4")
endif()

# =============================================================================
# SDL2 and SDL2_ttf Configuration
# =============================================================================

# Try to find SDL2 using CMake's find_package
find_package(SDL2 QUIET)

# Platform-specific SDL2 and SDL2_ttf configuration
if(APPLE)
    # macOS with Homebrew
    # Check common Homebrew prefixes
    if(EXISTS "/opt/homebrew")
        set(HOMEBREW_PREFIX "/opt/homebrew")
    elseif(EXISTS "/usr/local")
        set(HOMEBREW_PREFIX "/usr/local")
    else()
        message(FATAL_ERROR "Could not find Homebrew installation")
    endif()
    
    message(STATUS "Using Homebrew prefix: ${HOMEBREW_PREFIX}")
    
    # Set SDL2 paths for Homebrew
    set(SDL2_INCLUDE_DIR "${HOMEBREW_PREFIX}/include/SDL2")
    set(SDL2_LIBRARY "${HOMEBREW_PREFIX}/lib/libSDL2.dylib")
    set(SDL2_TTF_INCLUDE_DIR "${HOMEBREW_PREFIX}/include/SDL2")
    set(SDL2_TTF_LIBRARY "${HOMEBREW_PREFIX}/lib/libSDL2_ttf.dylib")
    
    # Verify files exist
    if(NOT EXISTS "${SDL2_LIBRARY}")
        message(FATAL_ERROR "SDL2 library not found at ${SDL2_LIBRARY}. Install with: brew install sdl2")
    endif()
    if(NOT EXISTS "${SDL2_TTF_LIBRARY}")
        message(FATAL_ERROR "SDL2_ttf library not found at ${SDL2_TTF_LIBRARY}. Install with: brew install sdl2_ttf")
    endif()
    
    message(STATUS "Found SDL2: ${SDL2_LIBRARY}")
    message(STATUS "Found SDL2_ttf: ${SDL2_TTF_LIBRARY}")

elseif(WIN32)
    # Windows - try vcpkg or manual configuration
    find_package(SDL2 CONFIG QUIET)
    find_package(SDL2_ttf CONFIG QUIET)
    
    if(NOT SDL2_FOUND)
        # Fallback: check common Windows paths
        if(DEFINED ENV{SDL2_DIR})
            set(SDL2_INCLUDE_DIR "$ENV{SDL2_DIR}/include")
            set(SDL2_LIBRARY "$ENV{SDL2_DIR}/lib/x64/SDL2.lib")
        endif()
        if(DEFINED ENV{SDL2_TTF_DIR})
            set(SDL2_TTF_INCLUDE_DIR "$ENV{SDL2_TTF_DIR}/include")
            set(SDL2_TTF_LIBRARY "$ENV{SDL2_TTF_DIR}/lib/x64/SDL2_ttf.lib")
        endif()
    endif()

else()
    # Linux - use find_package or pkg-config
    if(NOT SDL2_FOUND)
        find_package(PkgConfig REQUIRED)
        pkg_check_modules(SDL2 REQUIRED sdl2)
        pkg_check_modules(SDL2_TTF REQUIRED SDL2_ttf)
        
        set(SDL2_INCLUDE_DIR ${SDL2_INCLUDE_DIRS})
        set(SDL2_LIBRARY ${SDL2_LIBRARIES})
        set(SDL2_TTF_INCLUDE_DIR ${SDL2_TTF_INCLUDE_DIRS})
        set(SDL2_TTF_LIBRARY ${SDL2_TTF_LIBRARIES})
    endif()
endif()

# =============================================================================
# OpenMP Configuration
# =============================================================================

find_package(OpenMP QUIET)

if(NOT OpenMP_CXX_FOUND)
    if(APPLE)
        # macOS with Homebrew libomp
        if(EXISTS "${HOMEBREW_PREFIX}/opt/libomp")
            set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp")
            set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp")
            set(OpenMP_C_LIB_NAMES "omp")
            set(OpenMP_CXX_LIB_NAMES "omp")
            set(OpenMP_omp_LIBRARY "${HOMEBREW_PREFIX}/opt/libomp/lib/libomp.dylib")
            
            include_directories("${HOMEBREW_PREFIX}/opt/libomp/include")
            link_directories("${HOMEBREW_PREFIX}/opt/libomp/lib")
            
            set(OPENMP_FOUND TRUE)
            message(STATUS "Found OpenMP via Homebrew libomp")
        else()
            message(WARNING "OpenMP not found. Install with: brew install libomp")
            message(WARNING "Building without OpenMP support (single-threaded)")
            set(OPENMP_FOUND FALSE)
        endif()
    else()
        message(WARNING "OpenMP not found. Building without OpenMP support (single-threaded)")
        set(OPENMP_FOUND FALSE)
    endif()
else()
    set(OPENMP_FOUND TRUE)
endif()

# =============================================================================
# Build Target
# =============================================================================

add_executable(evolving_sim src/simulation.cpp)

# Include directories
target_include_directories(evolving_sim PRIVATE
    ${SDL2_INCLUDE_DIR}
    ${SDL2_TTF_INCLUDE_DIR}
)

# Additional include for parent directory (allows #include <SDL2/SDL.h> style)
if(APPLE)
    target_include_directories(evolving_sim PRIVATE
        ${HOMEBREW_PREFIX}/include
        ${HOMEBREW_PREFIX}/include/SDL2
    )
elseif(WIN32)
    # Windows might need different include paths
    if(DEFINED ENV{SDL2_DIR})
        target_include_directories(evolving_sim PRIVATE "$ENV{SDL2_DIR}/include")
    endif()
endif()

# Link libraries
target_link_libraries(evolving_sim PRIVATE
    ${SDL2_LIBRARY}
    ${SDL2_TTF_LIBRARY}
)

# OpenMP linking
if(OPENMP_FOUND)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(evolving_sim PRIVATE OpenMP::OpenMP_CXX)
        target_compile_options(evolving_sim PRIVATE ${OpenMP_CXX_FLAGS})
    elseif(APPLE)
        target_compile_options(evolving_sim PRIVATE -Xpreprocessor -fopenmp)
        target_link_libraries(evolving_sim PRIVATE "${HOMEBREW_PREFIX}/opt/libomp/lib/libomp.dylib")
    endif()
else()
    # Define a macro to disable OpenMP in source if not available
    target_compile_definitions(evolving_sim PRIVATE NO_OPENMP)
endif()

# Platform-specific link libraries
if(UNIX AND NOT APPLE)
    target_link_libraries(evolving_sim PRIVATE pthread)
elseif(WIN32)
    # Windows doesn't need pthread
endif()

# =============================================================================
# Install and Package
# =============================================================================

install(TARGETS evolving_sim RUNTIME DESTINATION bin)

# CPack for creating installers
include(CPack)
set(CPACK_PACKAGE_NAME "EvolvingAIsSimulation")
set(CPACK_PACKAGE_VERSION_MAJOR "1")
set(CPACK_PACKAGE_VERSION_MINOR "0")
set(CPACK_PACKAGE_VERSION_PATCH "0")
