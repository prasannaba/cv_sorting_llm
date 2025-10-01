@echo off

REM Determine which python command to use
python --version >nul 2>&1
if %errorlevel% equ 0 (
    set PYTHON_CMD=python
) else (
    python3 --version >nul 2>&1
    if %errorlevel% equ 0 (
        set PYTHON_CMD=python3
    ) else (
        echo Python could not be found. Please install Python 3.8 or higher.
        goto :eof
    )
)

echo Using %PYTHON_CMD%
%PYTHON_CMD% --version

echo Setting up virtual environment...
%PYTHON_CMD% -m venv .venv --prompt HAAI++Capstone

echo Activating virtual environment...
call .venv\Scripts\activate.bat

echo Updating pip
%PYTHON_CMD% -m pip install -U pip

REM --- PyTorch Installation ---
echo.
set /p CUDAPROMPT="Do you want to install the CUDA-enabled version of PyTorch for GPU acceleration? (y/N) "

if /i "%CUDAPROMPT%"=="y" (
    echo Installing CUDA-enabled version of PyTorch...
    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
) else (
    echo Installing CPU-only version of PyTorch...
    pip install torch==2.8.0
)

echo Installing other dependencies from requirements.txt...
pip install -U -r requirements.txt

echo.
echo Downloading spaCy model...
%PYTHON_CMD% -m spacy download en_core_web_sm
echo.
echo The application will also download a sentence transformer model on first run.
echo.
echo Checking for Ollama...
ollama --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Ollama is not installed. Please install it from https://ollama.com/
    echo After installation, please ensure the Ollama server is running.
) else (
    ollama list >nul 2>&1
    if %errorlevel% neq 0 (
        echo Ollama is installed but the server is not running.
        echo Please start the Ollama server to use the Ollama backend.
    ) else (
        echo Ollama is installed and running.
		echo Verifying network connectivity to Ollama server...
		%PYTHON_CMD% -c "import urllib.request, sys; \
try: \
    with urllib.request.urlopen('http://127.0.0.1:11434', timeout=3) as response: \
        if response.status == 200: \
            print('Ollama server is accessible at http://127.0.0.1:11434.'); \
            sys.exit(0); \
except Exception: \
    print('Warning: Could not connect to Ollama server at http://127.0.0.1:11434.'); \
    print('If you are running Ollama in WSL2, ensure it is running and that networking is configured for the host to access it.'); \
    sys.exit(0)"
    )
)
echo.

echo Setup complete. To run the application, use:
echo call .venv\Scripts\activate.bat
echo python main.py