#!/bin/bash

# ARC-AGI Environment Setup Script
# This script creates a portable Python environment that works on any machine
#
# Usage:
#   ./setup.sh              # Interactive setup
#   ./setup.sh --non-interactive  # Non-interactive (for CI/CD)

set -e  # Exit on error

# Check for non-interactive flag
NON_INTERACTIVE=false
if [[ "$1" == "--non-interactive" ]] || [[ "$1" == "-y" ]]; then
    NON_INTERACTIVE=true
fi

echo "=========================================="
echo "ARC-AGI Environment Setup"
echo "=========================================="

# Detect platform
OS_TYPE=$(uname -s)
ARCH=$(uname -m)

echo "Detected: $OS_TYPE on $ARCH"

# Determine the best Python command
# Prefer Python 3.12, then 3.11, 3.10, 3.9, or any python3
if command -v python3.12 &> /dev/null; then
    PYTHON_CMD="python3.12"
    echo "Found Python 3.12 (recommended)"
elif command -v python3.11 &> /dev/null; then
    PYTHON_CMD="python3.11"
elif command -v python3.10 &> /dev/null; then
    PYTHON_CMD="python3.10"
elif command -v python3.9 &> /dev/null; then
    PYTHON_CMD="python3.9"
elif command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
else
    echo "Error: Python 3 not found. Please install Python 3.9 or higher (3.12 recommended)."
    echo ""
    echo "Installation options:"
    echo "  - macOS: brew install python3.12 (or download from python.org)"
    echo "  - Linux: sudo apt-get install python3.12 python3.12-venv python3.12-pip"
    echo "  - Windows: Download Python 3.12 from https://www.python.org/downloads/"
    exit 1
fi

echo "Using Python: $PYTHON_CMD"
PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | awk '{print $2}')
echo "   Version: $PYTHON_VERSION"

# Check Python version
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 9 ]); then
    echo "Error: Python 3.9 or higher is required (3.12 recommended). Found Python $PYTHON_VERSION"
    exit 1
fi

# Warn if not using Python 3.12
if [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 12 ]; then
    echo "Note: Python 3.12 is recommended for best compatibility and performance"
    echo "   You're using Python $PYTHON_VERSION"
fi

# Check if we're on Apple Silicon with x86_64 Python (Anaconda issue)
if [[ "$OS_TYPE" == "Darwin" ]] && [[ "$ARCH" == "arm64" ]]; then
    if command -v file &> /dev/null; then
        PYTHON_PATH=$(which $PYTHON_CMD)
        PYTHON_ARCH=$(file "$PYTHON_PATH" 2>/dev/null | grep -o "arm64\|x86_64" | head -1 || echo "unknown")
        if [[ "$PYTHON_ARCH" == "x86_64" ]]; then
            echo "WARNING: You're using x86_64 Python on Apple Silicon"
            echo "    This may cause AVX instruction errors with TensorFlow"
            echo "    Recommendation: Install native ARM64 Python from python.org"
            if [ "$NON_INTERACTIVE" = false ]; then
                echo ""
                read -p "Continue anyway? (y/N) " -n 1 -r
                echo
                if [[ ! $REPLY =~ ^[Yy]$ ]]; then
                    exit 1
                fi
            else
                echo "    Continuing in non-interactive mode..."
            fi
        elif [[ "$PYTHON_ARCH" == "arm64" ]]; then
            echo "Using native ARM64 Python (optimal for Apple Silicon)"
        fi
    fi
fi

# Create virtual environment
VENV_DIR="venv"

if [ -d "$VENV_DIR" ]; then
    if [ "$NON_INTERACTIVE" = false ]; then
        echo "Virtual environment already exists"
        read -p "Do you want to recreate it? (y/N) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            echo "Removing old environment..."
            rm -rf "$VENV_DIR"
        else
            echo "Using existing environment"
            echo ""
            echo "To activate: source venv/bin/activate"
            echo "To upgrade dependencies: pip install --upgrade -r requirements.txt"
            exit 0
        fi
    else
        echo "Removing existing virtual environment (non-interactive mode)..."
        rm -rf "$VENV_DIR"
    fi
fi

echo "Creating virtual environment..."
$PYTHON_CMD -m venv "$VENV_DIR"

# Determine activation script based on OS
if [[ "$OS_TYPE" == "MINGW"* ]] || [[ "$OS_TYPE" == "MSYS"* ]] || [[ "$OS_TYPE" == "CYGWIN"* ]]; then
    ACTIVATE_SCRIPT="$VENV_DIR/Scripts/activate"
elif [[ "$OS_TYPE" == "Darwin" ]] || [[ "$OS_TYPE" == "Linux" ]]; then
    ACTIVATE_SCRIPT="$VENV_DIR/bin/activate"
else
    ACTIVATE_SCRIPT="$VENV_DIR/bin/activate"
fi

# Activate virtual environment
echo "Activating virtual environment..."
source "$ACTIVATE_SCRIPT"

# Upgrade pip, setuptools, wheel
echo "Upgrading pip, setuptools, and wheel..."
pip install --upgrade pip setuptools wheel --quiet

# Verify pip upgrade
echo "   pip version: $(pip --version)"

# Install requirements
echo "Installing dependencies from requirements.txt..."
if pip install -r requirements.txt; then
    echo "All dependencies installed successfully"
else
    echo "Error installing dependencies"
    echo ""
    echo "Common issues:"
    echo "  1. Check your internet connection"
    echo "  2. Try: pip install --upgrade pip"
    echo "  3. For TensorFlow on Apple Silicon, ensure you have native ARM64 Python"
    exit 1
fi

# Verify installation
echo ""
echo "Verifying installation..."
python3 -c "import tensorflow as tf; import numpy; import matplotlib; import seaborn; print('All core libraries imported successfully')" 2>/dev/null || {
    echo "Warning: Some imports failed. Run 'python quick_test.py' to diagnose."
}

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo "   (On Windows: venv\\Scripts\\activate)"
echo ""
echo "2. Run a quick test:"
echo "   python quick_test.py"
echo ""
echo "3. Run training scripts:"
echo "   python train_script.py"
echo "   python train_12x12.py"
echo ""
echo "   Or use the helper script:"
echo "   ./run.sh train_script.py"
echo ""
echo "To deactivate the environment later:"
echo "   deactivate"
echo ""

