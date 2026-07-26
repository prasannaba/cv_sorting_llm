#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

# --- 1. Check/Install 'uv' (Platform Independent) --- #
if ! command -v uv &> /dev/null
then
    echo "'uv' is not installed. Installing 'uv'..."

    OS_TYPE="$(uname -s)"
    case "$OS_TYPE" in
        Linux*|Darwin*)
            # For Linux, WSL2, and macOS
            curl -LsSf https://astral.sh/uv/install.sh | sh

            # Source path depending on where it installed
            if [ -f "$HOME/.cargo/env" ]; then
                source "$HOME/.cargo/env"
            elif [ -d "$HOME/.local/bin" ]; then
                export PATH="$HOME/.local/bin:$PATH"
            fi
            ;;
        CYGWIN*|MINGW*|MSYS*)
            # For Windows (Git Bash, MSYS2)
            echo "Detected Windows environment. Using PowerShell to install uv..."
            powershell.exe -ExecutionPolicy ByPass -Command "Invoke-RestMethod -Uri https://astral.sh/uv/install.ps1 | Invoke-Expression"

            # Add Windows cargo bin to path for this session
            if [ -d "$USERPROFILE/.cargo/bin" ]; then
                export PATH="$USERPROFILE/.cargo/bin:$PATH"
            elif [ -d "$HOME/.cargo/bin" ]; then
                export PATH="$HOME/.cargo/bin:$PATH"
            fi
            ;;
        *)
            echo "Unsupported OS: $OS_TYPE. Please install uv manually: https://docs.astral.sh/uv/"
            exit 1
            ;;
    esac

    # Verify installation
    if ! command -v uv &> /dev/null
    then
        echo "Error: Failed to install 'uv' or it is not in your PATH."
        echo "Please install it manually from https://github.com/astral-sh/uv"
        exit 1
    fi
fi

echo "Using uv version: $(uv --version)"

# --- 2. Create Virtual Environment with uv --- #
echo "Setting up virtual environment with uv (.venv)..."
uv venv .venv --prompt ai-cv-sort

# --- 3. Platform-Independent Activation --- #
echo "Activating virtual environment..."
if [ -f .venv/bin/activate ]; then
    # Linux / WSL2 / macOS
    VENV_ACTIVATE=".venv/bin/activate"
    source $VENV_ACTIVATE
elif [ -f .venv/Scripts/activate ]; then
    # Windows (Git Bash)
    VENV_ACTIVATE=".venv/Scripts/activate"
    source $VENV_ACTIVATE
else
    echo "Could not find activate script in .venv/bin or .venv/Scripts"
    exit 1
fi

# --- 4. PyTorch Installation Selection --- #
echo ""
read -p "Do you want to install the CUDA-enabled version of PyTorch for GPU acceleration? (y/N) " -n 1 -r
echo

# --- 5. Install Dependencies using uv --- #
echo "Installing dependencies using uv..."

if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Installing CUDA-enabled version of PyTorch..."
    uv pip install torch==2.13.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
else
    echo "Installing CPU-only version of PyTorch..."
    uv pip install torch==2.13.0 torchvision torchaudio
fi

# Install remaining dependencies from requirements.txt if it exists
if [ -f "requirements.txt" ]; then
    echo "Installing requirements.txt dependencies..."
    uv pip install -r requirements.txt
fi

# --- 6. Post-installation & Model Downloads --- #
echo ""
echo "Downloading spaCy model..."
python -m spacy download en_core_web_sm

echo ""
echo "The application will also download a sentence transformer model on first run."
echo ""

# --- 7. Check for Ollama using Curl --- #
echo "Checking connectivity to Ollama server..."
if curl -s --connect-timeout 3 http://127.0.0.1:11434 > /dev/null; then
    echo "Ollama server is accessible and running at http://127.0.0.1:11434."
else
    echo "Warning: Could not connect to Ollama server at http://127.0.0.1:11434."
    echo "Please ensure Ollama is installed and the server is running (If using WSL2, check host networking)."
fi
echo ""

echo "Setup complete. To run the application, use:"
echo source $VENV_ACTIVATE
echo "python main.py"
