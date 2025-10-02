"""
This file contains a function to load CVs from different file formats (PDF, DOCX, TXT).

Author: Prasanna Badami
Date: 25/09/2024

MIT License

Copyright (c) 2025 Prasanna Badami

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import io
import os

from docx import Document as DocxDocument
from llama_index.core.schema import Document
from pdfminer.high_level import extract_text


def load_cv(file_content: bytes, file_name: str):
    """Loads a CV from in-memory file content.

    Args:
        file_content (bytes): The content of the CV file.
        file_name (str): The name of the CV file.

    Returns:
        list: A list containing a single LlamaIndex Document object.
    """
    file_ext = os.path.splitext(file_name)[1].lower()
    text = ""

    if file_ext == ".pdf":
        text = extract_text(io.BytesIO(file_content))
    elif file_ext == ".docx":
        doc = DocxDocument(io.BytesIO(file_content))
        text = "\n".join([para.text for para in doc.paragraphs])
    elif file_ext == ".txt":
        text = file_content.decode("utf-8")

    return [Document(text=text)]
