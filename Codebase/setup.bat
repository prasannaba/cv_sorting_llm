@echo off
setlocal

REM --- 1. Check/Install 'uv' ---
where uv >nul 2>&1
if %errorlevel% neq 0 (
    echo 'uv' is not installed. Installing 'uv'...
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

    REM Refresh PATH for the current session if installed in default user directory
    set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"

    where uv >nul 2>&1
    if %errorlevel% neq 0 (
        echo Error: Failed to install 'uv'. Please install it manually from https://github.com/astral-sh/uv
        goto :eof
    )
)

for /f "tokens=*" %%i in ('uv --version') do echo Using %%i

REM --- 2. Create Virtual Environment with uv ---
echo Setting up virtual environment with uv (.venv)...
uv venv .venv --prompt ai-cv-sort

REM --- 3. PyTorch Installation Selection ---
echo.
set /p CUDAPROMPT="Do you want to install the CUDA-enabled version of PyTorch for GPU acceleration? (y/N) "

REM --- 4. Install Dependencies using uv ---
echo Installing dependencies using uv...

if /i "%CUDAPROMPT%"=="y" (
    echo Installing CUDA-enabled version of PyTorch and requirements...
    uv pip install --python .venv\Scripts\python.exe torch==2.13.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
) else (
    echo Installing CPU-only version of PyTorch and requirements...
    uv pip install --python .venv\Scripts\python.exe torch==2.13.0 torchvision torchaudio
)

if exist requirements.txt (
    echo Installing requirements.txt dependencies...
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
)

REM --- 5. Post-installation & Model Downloads ---
echo.
echo Downloading spaCy model...
.venv\Scripts\python.exe -m spacy download en_core_web_sm

echo.
echo The application will also download a sentence transformer model on first run.
echo.

REM --- 6. Check for Ollama ---
echo.
echo Checking connectivity to Ollama server...
curl -s --connect-timeout 3 http://127.0.0.1:11434 >nul 2>&1

if %errorlevel% equ 0 (
    echo Ollama server is accessible and running at http://127.0.0.1:11434.
) else (
    echo Warning: Could not connect to Ollama server at http://127.0.0.1:11434.
    echo Please ensure Ollama is installed and the server is running (If using WSL2, check host networking^).
)
echo.

echo Setup complete. To run the application, use:
echo call .venv\Scripts\activate.bat
echo python main.py

endlocal
