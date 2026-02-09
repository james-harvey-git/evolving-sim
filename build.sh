#!/bin/bash

# Evolving AIs Simulation - Build Script
# Usage: ./build.sh [debug|release]

set -e

BUILD_TYPE=${1:-release}
BUILD_DIR="build"

echo "=== Evolving AIs Simulation Build Script ==="
echo "Build type: $BUILD_TYPE"

# Check for required tools
check_dependency() {
    if ! command -v $1 &> /dev/null; then
        echo "Error: $1 is not installed. Please install it first."
        exit 1
    fi
}

check_dependency cmake
check_dependency g++

# Check for SDL2
if ! pkg-config --exists sdl2; then
    echo "Error: SDL2 not found. Install with:"
    echo "  Ubuntu/Debian: sudo apt-get install libsdl2-dev libsdl2-ttf-dev"
    echo "  Fedora: sudo dnf install SDL2-devel SDL2_ttf-devel"
    echo "  Arch: sudo pacman -S sdl2 sdl2_ttf"
    exit 1
fi

# Create build directory
mkdir -p $BUILD_DIR
cd $BUILD_DIR

# Configure
if [ "$BUILD_TYPE" = "debug" ]; then
    cmake .. -DCMAKE_BUILD_TYPE=Debug
else
    cmake .. -DCMAKE_BUILD_TYPE=Release
fi

# Build
cmake --build . --config $BUILD_TYPE -j$(nproc)

echo ""
echo "=== Build Complete ==="
echo "Executable: $BUILD_DIR/evolving_sim"
echo ""
echo "Run with: ./$BUILD_DIR/evolving_sim"
echo "Or with options: ./$BUILD_DIR/evolving_sim --predators 200 --prey 1000 --plants 2000"
