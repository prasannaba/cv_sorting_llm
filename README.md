# CV Sorting and Ranking App

This project is a Streamlit web application designed to help recruiters and hiring managers automate the initial screening of CVs. It ranks a batch of uploaded CVs against a given job description, providing a scored and sorted list to identify the most promising candidates.

The application leverages a combination of natural language processing (NLP) techniques, including sentence-transformer embeddings for semantic similarity and Large Language Models (LLMs) for more nuanced analysis.

## Key Features
*   **Ollama Server Check:** Automatically verifies if the Ollama server is running on startup, ensuring the backend is ready.
*   **Flexible Model Selection:** Choose between different LLMs for ranking, including `llama3:8b` and `mistral:7b`.
*   **Dual CV Parser:** Option to select between a rule-based parser and an LLM-based parser (`gemma2:2b-it`) for processing CVs.
*   **Job Description Input:** Easily input the job description by pasting it, editing it in the app, or uploading a text file.
*   **Bulk CV Upload:** Upload multiple CVs at once in PDF, DOCX, and TXT formats.
*   **Comprehensive Scoring System:**
    *   **Similarity Score:** Semantic matching using sentence-transformer embeddings.
    *   **Qualitative Score:** In-depth analysis by a Large Language Model (LLM).
    *   **Hybrid Score:** A weighted average for a balanced ranking.
*   **Interactive & Detailed Results:** View a ranked list of candidates with scores, strengths, weaknesses, and a summary of their CV.
*   **Performance Evaluation:** Assess the ranking accuracy with ground truth labels.

## Badges

![Python](https://img.shields.io/badge/python-3.13-blue.svg)
![Torch](https://img.shields.io/badge/torch-2.13.0-orange.svg)
![huggingface-hub](https://img.shields.io/badge/huggingface-1.24.0-yellow.svg)
![Sentence-Transformers](https://img.shields.io/badge/sentence--transformers-5.6.1-yellow.svg)
![LlamaIndex](https://img.shields.io/badge/llama--index-0.14.23-green.svg)
![Ollama](https://img.shields.io/badge/Ollama-0.6.2-green.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.59.2-orange.svg)
![pandas](https://img.shields.io/badge/pandas-2.3.3-green.svg)
![Ruff](https://img.shields.io/badge/ruff-0.15.22-purple.svg)


## Setup

### For Windows

#### Using the Setup Script (Recommended)

The easiest way to get started is to use the provided setup script. This script will automatically create a virtual environment, install the required dependencies, and download the necessary models.

```bash
setup.bat
```

The script will prompt you to choose between a CPU-only or a CUDA-enabled version of PyTorch.

#### Manual Setup

If you prefer to set up the project manually, follow these steps:

1.  **Create a virtual environment:**
    ```bash
    python -m venv .venv --prompt ai-cv-sort
    ```
2.  **Activate the virtual environment:**
    ```bash
    .venv\Scripts\activate
    ```
3.  **Install PyTorch:**
    *   For CPU-only:
        ```bash
        pip install torch==2.13.0 torchvision torchaudio
        ```
    *   For CUDA-enabled (if you have an NVIDIA GPU):
        ```bash
        pip install torch==2.13.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
        ```
4.  **Install the other dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
5.  **Download the spaCy model:**
    ```bash
    python -m spacy download en_core_web_sm
    ```

### For macOS/Linux

#### Using the Setup Script (Recommended)

The easiest way to get started is to use the provided setup script. This script will automatically create a virtual environment, install the required dependencies, and download the necessary models.

```bash
bash setup.sh
```

The script will prompt you to choose between a CPU-only or a CUDA-enabled version of PyTorch.

#### Manual Setup

If you prefer to set up the project manually, follow these steps:

1.  **Create a virtual environment:**
    ```bash
    python3 -m venv .venv --prompt ai-cv-sort
    ```
2.  **Activate the virtual environment:**
    ```bash
    source .venv/bin/activate
    ```
3.  **Install PyTorch:**
    *   For CPU-only:
        ```bash
        pip install torch==2.13.0 torchvision torchaudio
        ```
    *   For CUDA-enabled (if you have an NVIDIA GPU):
        ```bash
        pip install torch==2.13.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
        ```
4.  **Install the other dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
5.  **Download the spaCy model:**
    ```bash
    python -m spacy download en_core_web_sm
    ```

## Prerequisites

This application uses [Ollama](https://ollama.ai/) to run the Large Language Models locally. Before running the application, please ensure that you have Ollama installed and that the server is running.

## Usage

Once the setup is complete, you can run the Streamlit application using the following command:

```bash
python main.py
```
