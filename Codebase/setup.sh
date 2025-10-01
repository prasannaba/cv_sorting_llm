#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

# Check if Python is installed
if command -v python3 &> /dev/null
then
    PYTHON_CMD=python3
elif command -v python &> /dev/null
then
    PYTHON_CMD=python
else
    echo "Python could not be found. Please install Python 3.8 or higher."
    exit 1
fi

echo "Using $($PYTHON_CMD --version)"

echo "Setting up virtual environment..."
$PYTHON_CMD -m venv .venv --prompt HAAI++Capstone


echo "Activating virtual environment..."
if [ -f .venv/bin/activate ]; then
    VENV_ACTIVATE=".venv/bin/activate"
    source $VENV_ACTIVATE
elif [ -f .venv/Scripts/activate ]; then
    VENV_ACTIVATE=".venv/Scripts/activate"
    source $VENV_ACTIVATE
else
    echo "Could not find activate script in .venv/bin or .venv/Scripts"
    exit 1
fi

echo "Updating pip"
$PYTHON_CMD -m pip install -U pip

# --- PyTorch Installation --- #
echo ""
read -p "Do you want to install the CUDA-enabled version of PyTorch for GPU acceleration? (y/N) " -n 1 -r
echo

if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Installing CUDA-enabled version of PyTorch..."
    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
else
    echo "Installing CPU-only version of PyTorch..."
    pip install torch==2.8.0
fi

echo "Installing other dependencies from requirements.txt..."
pip install -U -r requirements.txt

echo ""
echo "Downloading spaCy model..."
$PYTHON_CMD -m spacy download en_core_web_sm
echo ""
echo "The application will also download a sentence transformer model on first run."
echo ""
echo "Checking for Ollama..."
if ! command -v ollama &> /dev/null
then
    echo "Ollama is not installed. Please install it from https://ollama.ai/"
    echo "After installation, please ensure the Ollama server is running."
else
    if ! ollama list &> /dev/null
    then
        echo "Ollama is installed but the server is not running."
        echo "Please start the Ollama server to use the Ollama backend."
    else
        echo "Ollama is installed and running."
        echo "Verifying network connectivity to Ollama server..."
        $PYTHON_CMD -c "import urllib.request, sys; \
try: \
    with urllib.request.urlopen('http://127.0.0.1:11434', timeout=3) as response: \
        if response.status == 200: \
            print('Ollama server is accessible at http://127.0.0.1:11434.'); \
            sys.exit(0); \
except Exception: \
    print('Warning: Could not connect to Ollama server at http://127.0.0.1:11434.'); \
    print('If you are running Ollama in WSL2, ensure it is running and that networking is configured for the host to access it.'); \
    sys.exit(0)" 
    fi
fi
echo ""

echo "Setup complete. To run the application, use:"
echo "source $VENV_ACTIVATE"
echo "python main.py"