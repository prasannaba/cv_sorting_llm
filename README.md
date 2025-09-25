# CV Sorting and Ranking App

This project is a Streamlit web application designed to help recruiters and hiring managers automate the initial screening of resumes (CVs). It ranks a batch of uploaded resumes against a given job description, providing a scored and sorted list to identify the most promising candidates.

The application leverages a combination of natural language processing (NLP) techniques, including sentence-transformer embeddings for semantic similarity and Large Language Models (LLMs) for more nuanced analysis.

## Key Features

*   **File Upload:** Supports uploading multiple resumes in PDF, DOCX, and TXT formats.
*   **Job Description Input:** Allows users to paste or upload a job description.
*   **Multiple Scoring Models:**
    *   **Embedding:** Uses sentence-transformer models to calculate the semantic similarity between the resume and the job description.
    *   **LLM Direct:** Uses a Large Language Model (LLM) to directly score the resume based on the job description.
    *   **Hybrid:** A combination of the Embedding and LLM Direct scores.
*   **Interactive Results:** Displays a ranked list of resumes with their scores and a detailed explanation of why each resume is a good or bad fit.
*   **Evaluation Metrics:** Provides a way to evaluate the ranking performance by inputting ground truth labels.
*   **Model Selection:** Allows users to choose from a variety of Ollama models.

## Badges

![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Torch](https://img.shields.io/badge/torch-2.8.0-orange.svg)
![LlamaIndex](https://img.shields.io/badge/llama--index-0.14.2-green.svg)
![LangChain](https://img.shields.io/badge/langchain-0.3.27-red.svg)
![Sentence-Transformers](https://img.shields.io/badge/sentence--transformers-5.1.1-yellow.svg)
![Ruff](https://img.shields.io/badge/ruff-0.13.1-purple.svg)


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
    python -m venv .venv
    ```
2.  **Activate the virtual environment:**
    ```bash
    .venv\Scripts\activate
    ```
3.  **Install PyTorch:**
    *   For CPU-only:
        ```bash
        pip install torch==2.8.0
        ```
    *   For CUDA-enabled (if you have an NVIDIA GPU):
        ```bash
        pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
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
    python3 -m venv .venv
    ```
2.  **Activate the virtual environment:**
    ```bash
    source .venv/bin/activate
    ```
3.  **Install PyTorch:**
    *   For CPU-only:
        ```bash
        pip install torch==2.8.0
        ```
    *   For CUDA-enabled (if you have an NVIDIA GPU):
        ```bash
        pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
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
streamlit run app3.py
```
