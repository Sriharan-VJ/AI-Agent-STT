#!/bin/bash
# Build script for SpeexDSP native wrapper

set -e

echo "=========================================="
echo "SpeexDSP Native Wrapper Build Script"
echo "=========================================="
echo ""

# Check for libspeexdsp-dev
if ! dpkg -l | grep -q libspeexdsp-dev; then
    echo "ERROR: libspeexdsp-dev not installed!"
    echo ""
    echo "Install with:"
    echo "  sudo apt-get install libspeexdsp-dev"
    exit 1
fi

echo "✓ libspeexdsp-dev found"
echo ""

# Compile the wrapper
echo "Compiling speexdsp_wrapper.c..."
gcc -shared -fPIC -o libspeexdsp_wrapper.so speexdsp_wrapper.c -lspeexdsp

if [ $? -eq 0 ]; then
    echo "✓ Successfully built libspeexdsp_wrapper.so"
    echo ""
    echo "To test:"
    echo "  python speexdsp_native.py"
else
    echo "✗ Build failed"
    exit 1
fi
