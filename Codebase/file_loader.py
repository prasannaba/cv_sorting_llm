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

from llama_index.core import SimpleDirectoryReader
from llama_index.readers.file import DocxReader, FlatReader, PDFReader

# ------------------------------
# FILE LOADER
# ------------------------------


def load_cv(file_path: str):
    """Loads a CV from a file using SimpleDirectoryReader.

    Args:
        file_path (str): The path to the CV file.

    Returns:
        list: A list of LlamaIndex Document objects.
    """
    # Define file extractors for different file types
    file_extractor = {
        ".pdf": PDFReader(),
        ".docx": DocxReader(),
        ".txt": FlatReader(),
    }
    # Create a SimpleDirectoryReader to read the CV file
    reader = SimpleDirectoryReader(
        input_files=[file_path],
        required_exts=list(file_extractor.keys()),
        file_extractor=file_extractor,
    )
    # Load the data from the file and return it
    return reader.load_data()
