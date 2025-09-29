"""
This file contains classes for parsing resumes and job descriptions, using both rule-based and LLM-based methods to extract structured information.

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

import json
import re
from typing import Any, Dict, Optional

import spacy
from llama_index.core.llms import LLM

# ------------------------------
# LOAD NLP MODEL
# ------------------------------
# Load the spaCy NLP model, downloading it if necessary
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import spacy.cli

    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

class ResumeParser:
    """Parses resume text to extract structured information."""

    def __init__(self, parser_guery_engine = None):
        """Initializes the ResumeParser.

        Args:
            parser_guery_engine: query engine
        """
        self.parser_guery_engine = parser_guery_engine
        self.nlp = nlp

    def _redact_string(self, text: str) -> str:
        """Helper to redact PII from a single string."""
        # Return an empty string if the input is not a string
        if not isinstance(text, str):
            return "" 

        # Use spaCy for NER-based redaction (Names)
        doc = self.nlp(text)
        redacted_text = text
        # Iterate backwards to avoid index shifting when replacing substrings
        for ent in reversed(doc.ents):
            if ent.label_ in ["PERSON"]:
                redacted_text = (
                    redacted_text[: ent.start_char]
                    + f"[{ent.label_}_REDACTED]"
                    + redacted_text[ent.end_char :]
                )

        # Regex patterns for things spaCy might miss
        email_pattern = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
        phone_pattern = re.compile(r"\(?\b\d{3}\)?[\-.\s]?\d{3}[\-.\s]?\d{4}\b")
        year_pattern = re.compile(r"\b(19|20)\d{2}\b")  # years like 1990, 2021
        gender_words = {"he", "she", "his", "her", "mr.", "mrs.", "ms.", "male", "female"}

        # Apply regex redactions
        redacted_text = email_pattern.sub("[EMAIL_REDACTED]", redacted_text)
        redacted_text = phone_pattern.sub("[PHONE_REDACTED]", redacted_text)
        redacted_text = year_pattern.sub("[YEAR_REDACTED]", redacted_text)

        # Remove gendered words
        words = redacted_text.split()
        filtered_words = [
            w for w in words if w.lower().strip(".,") not in gender_words
        ]
        redacted_text = " ".join(filtered_words)

        return redacted_text.strip()

    def _apply_fairness(self, sections: dict) -> dict:
        """Redacts Personally Identifiable Information (PII) from resume sections
        to improve fairness.

        Args:
            sections (dict): A dictionary of resume sections.

        Returns:
            dict: A dictionary of resume sections with PII redacted.
        """
        fair_sections = {}

        # Iterate through each section and redact PII
        for section, content in sections.items():
            if isinstance(content, str):
                fair_sections[section] = self._redact_string(content)
            elif isinstance(content, list):
                # Filter out empty strings after redaction
                fair_sections[section] = [
                    redacted for item in content if (redacted := self._redact_string(item))
                ]
            elif isinstance(content, dict):
                fair_sections[section] = self._apply_fairness(content)
            else:
                fair_sections[section] = content  # fallback

        return fair_sections

    def parse_with_rules(self, text: str) -> Dict[str, Any]:
        """Extract structured sections from text using rules.

        Args:
            text (str): The text of the resume.

        Returns:
            Dict[str, Any]: A dictionary of parsed resume sections.
        """
        # Initialize a dictionary to store the parsed sections
        sections = {
            "summary": "",
            "highlights": [],
            "experience": [],
            "education": "",
            "certifications": [],
            "skills": [],
            "project details": [],
            "project experience": [],
        }

        lines = text.split("\n")
        current_section = None
        buffer = []

        # Helper function to save the buffer to the appropriate section
        def save_buffer(sec):
            if sec in {"highlights", "certifications", "skills"}:
                return [b.strip("•- ") for b in buffer if b.strip()]
            elif sec == "experience":
                return buffer[:] if buffer else []
            else:
                return " ".join(buffer).strip()

        # Define keywords for each section
        section_keywords = {
            "summary": "summary",
            "highlights": "highlights",
            "experience": "experience",
            "education": "education",
            "certifications": "certifications",
            "skills": "skills",
            "project details": "project details",
            "project experience": "project experience",
        }

        # Iterate through each line of the text
        for line in lines:
            low = line.lower().strip()
            matched = None
            # Check if the line starts with a section keyword
            for keyword, sec_name in section_keywords.items():
                if low.startswith(keyword):
                    if current_section:
                        sections[current_section] = save_buffer(current_section)
                    current_section, buffer = sec_name, []
                    remainder = line[len(keyword) :].strip(" :-–\t")
                    if remainder:
                        buffer.append(remainder)
                    matched = True
                    break

            # If the line does not start with a keyword, append it to the buffer
            if not matched and current_section:
                buffer.append(line.strip())

        # Save the last section to the dictionary
        if current_section:
            sections[current_section] = save_buffer(current_section)

        # Apply fairness filter to redact PII
        return self._apply_fairness(sections)

    @staticmethod
    def convert_json_dict(response_str):
        """Converts a JSON string to a dictionary."""
        # Use regex to find the JSON block, potentially within a markdown code block
        match = re.search(r"```(?:json)?\s*(\{.*?})\s*```|(\{.*?})", response_str, re.DOTALL)
        if match:
            json_str = (
                    match.group(1) or match.group(2)
            )  # Try group 1 (markdown) then group 2 (standalone)
            if json_str:  # Ensure json_str is not None
                try:
                    # Attempt to parse the JSON string
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    # If parsing fails, fall through to the error case
                    pass  # Fall through to the error case

        # Return a placeholder dictionary if parsing fails
        return {
            "placeholder": ""
        }

    def parse_with_llm(self) -> Dict[str, Any]:
        """Uses an LLM to parse a resume.

        Args:
            self: The ResumeParser object.

        Returns:
            Dict[str, Any]: A dictionary of parsed resume sections.
        """
        # Raise an error if the parser query engine is not provided
        if not self.parser_guery_engine:
            raise ValueError("Chat model must be provided for LLM parsing.")

        # Define the tag to be used in the LLM queries
        m_tag = 'return in JSON format'
        # Query the LLM for different sections of the resume
        summary = self.parser_guery_engine.query(f"What is the Summary of the candidate's resume? Do not include personally identifiable information. {m_tag}")
        education = self.parser_guery_engine.query(f"What is the candidate's educational background?. {m_tag}")
        skills = self.parser_guery_engine.query(f"What skills does the candidate have? {m_tag}")
        projects = self.parser_guery_engine.query(f"Provide details of the project work, {m_tag}")
        job_responsibilities = self.parser_guery_engine.query(f"What job responsibilities the candidate had or have, {m_tag}")
        certifications = self.parser_guery_engine.query(f"What certifications does the candidate have? {m_tag}")

        # Consolidate the LLM outputs into a single dictionary
        list_outputs = [summary, education, skills, projects, job_responsibilities, certifications]

        output_dictionary = {}
        for output in list_outputs:
            output_dictionary.update(self.convert_json_dict(output.response))

        return output_dictionary


class JobDescriptionParser:
    """Parses job description text to extract structured information."""

    def __init__(self, parser_guery_engine=None):
        """Initializes the JobDescriptionParser.
        Args:
            parser_guery_engine: query engine
        """
        self.parser_guery_engine = parser_guery_engine

    @staticmethod
    def convert_json_dict(response_str):
        """Converts a JSON string to a dictionary."""
        # Use regex to find the JSON block, potentially within a markdown code block
        match = re.search(r"```(?:json)?\s*(\{.*?})\s*```|(\{.*?})", response_str, re.DOTALL)
        if match:
            json_str = (
                    match.group(1) or match.group(2)
            )  # Try group 1 (markdown) then group 2 (standalone)
            if json_str:  # Ensure json_str is not None
                try:
                    # Attempt to parse the JSON string
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    # If parsing fails, fall through to the error case
                    pass  # Fall through to the error case

        # Return a placeholder dictionary if parsing fails
        return {
            "placeholder": "",
        }

    @staticmethod
    def parse_with_rules(jd_text: str) -> str:
        """Rule-based parser for job description text.
        Extracts sections: Job Description, Job Requirements, Skills,
        Education, Experience, Responsibilities.

        Args:
            jd_text (str): The text of the job description.

        Returns:
            str: A JSON string of the parsed job description sections.
        """
        # Normalize text
        text = jd_text.strip()

        # Define regex patterns for sections
        patterns = {
            "JOB TITLE": r"(?:JOB TITLE|Job Title|Job Description|About the Role|Position Overview)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "JOB SUMMARY": r"(?:JOB SUMMARY|Job Requirements|Requirements|Qualifications)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "MINIMUM EXPERIENCE": r"(?:MINIMUM EXPERIENCE)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "EDUCATION": r"(?:EDUCATION|Education|Educational Qualifications|Qualification)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "TECHNOLOGIES": r"(?:TECHNOLOGIES|Skills|Technical Skills|Key Skills)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "PROGRAMMING LANGUAGES": r"(?:PROGRAMMING LANGUAGES|Programming Languages|Programming|Languages)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "FRAMEWORKS & LIBRARIES": r"(?:FRAMEWORKS & LIBRARIES|FRAMEWORKS|LIBRARIES)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "ML/AI CONCEPTS": r"(?:ML/AI CONCEPTS|CONCEPTS)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "OPERATING ENVIRONMENTS": r"(?:OPERATING ENVIRONMENTS|OPERATING SYSTEMS|ENVIRONMENTS)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "PROFESSIONAL SKILLS": r"(?:PROFESSIONAL SKILLS|)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "EXPERIENCE": r"(?:EXPERIENCE|WORK EXPERIENCE|Work Experience)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "RESPONSIBILITIES": r"(?:RESPONSIBILITIES|Duties|Key Responsibilities|Role and Responsibilities|CORE RESPONSIBILITIES)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",  # noqa: E501
        }

        # Extract sections using regex patterns
        extracted = {}
        for section, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                # Clean up text (remove extra newlines & bullets)
                section_text = match.group(1).strip()
                section_text = re.sub(r"[\n•\-]+", "\n- ", section_text)  # format as bullet points
                extracted[section] = section_text
            else:
                extracted[section] = ""

        # Return the extracted sections as a JSON string
        return json.dumps(extracted, indent=2)

    def parse_with_llm(self) -> dict[Any, Any]:
        """Uses an LLM to parse a job description into structured sections.

        Args:
            self: The JobDescriptionParser object.

        Returns:
            Dict[str, Any]: A dictionary of parsed job description sections.
        """
        # Raise an error if the parser query engine is not provided
        if not self.parser_guery_engine:
            raise ValueError("Chat model must be provided for LLM parsing.")

        # Define the tag to be used in the LLM queries
        m_tag = 'return in JSON format'
        # Query the LLM for different sections of the job description
        job_description = self.parser_guery_engine.query(f"What is the job description? {m_tag}")
        job_requirements = self.parser_guery_engine.query(f"What are the job requirements? {m_tag}")
        skills = self.parser_guery_engine.query(f"What are the required skills? {m_tag}")
        education = self.parser_guery_engine.query(f"What is the required education? {m_tag}")
        experience = self.parser_guery_engine.query(f"What is the required experience? {m_tag}")
        responsibilities = self.parser_guery_engine.query(f"What are the responsibilities? {m_tag}")

        # Query for more specific details of the job description
        query_job_title = self.parser_guery_engine.query(f"What is the job title? {m_tag}")
        query_job_summary = self.parser_guery_engine.query(f"What is the job summary? {m_tag}")
        query_minimum_experience = self.parser_guery_engine.query(f"What is the minimum experience required, including years and specific areas? {m_tag}")
        query_education = self.parser_guery_engine.query(f"What is the required education (degree and field)? {m_tag}")
        query_required_technologies = self.parser_guery_engine.query(f"What are the required technologies? {m_tag}")
        query_programming_languages = self.parser_guery_engine.query(f"What are the required programming languages? {m_tag}")
        query_frameworks_and_libraries = self.parser_guery_engine.query("What are the required frameworks and libraries? {m_tag}")
        query_ml_ai_concepts = self.parser_guery_engine.query(f"What are the required ML and AI concepts? {m_tag}")
        query_operating_environments = self.parser_guery_engine.query(f"What are the required operating environments and related tools (Docker, Kubernetes, Git)? {m_tag}")
        query_core_responsibilities = self.parser_guery_engine.query(f"What are the core responsibilities? {m_tag}")

        # Consolidate the LLM outputs into a single dictionary
        list_outputs = [job_description, job_requirements, skills, education, experience, responsibilities,
                        query_job_title, query_job_summary, query_minimum_experience, query_education, query_required_technologies,
                        query_programming_languages, query_frameworks_and_libraries, query_ml_ai_concepts, query_operating_environments,
                        query_core_responsibilities
                        ]

        output_dictionary = {}
        for output in list_outputs:
            output_dictionary.update(self.convert_json_dict(output.response))

        return output_dictionary

# This block of code is executed when the script is run directly
if __name__ == "__main__":
    # Import necessary libraries for parsing
    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Document, QueryBundle
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.llms.ollama import Ollama
    from llama_index.core import Settings
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.readers.file import DocxReader, FlatReader, PDFReader
    from sentence_transformers import SentenceTransformer, util
    from llama_index.core.retrievers import VectorIndexRetriever

    # Configure the LLM, embedding model, and node parser
    Settings.llm = Ollama(model="gemma3:1b-it-qat",  request_timeout=300.0, temperature=0, seed=42)
    Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-mpnet-base-v2")
    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=20)

    # Define file extractors for different file types
    file_extractor = {
        ".pdf": PDFReader(),
        ".docx": DocxReader(),
        ".txt": FlatReader(),
    }
    file_path = "./jd_new.txt"
    # Create a SimpleDirectoryReader to read the job description file
    reader = SimpleDirectoryReader(
        input_dir=".",
        input_files=[file_path],
        required_exts=list(file_extractor.keys()),
        file_extractor=file_extractor,
    )

    # Load the documents
    documents = reader.load_data()

    # The following block is commented out as it contains an alternative implementation
    # print(documents)
    # resume_text = "\n\n".join([d.text for d in documents])
    # # print(resume_text)
    # index = VectorStoreIndex.from_documents([Document(text=resume_text)])

    # query_engine = index.as_query_engine()

    # resume_parser = ResumeParser(parser_guery_engine=query_engine)
    # parsed_resume = resume_parser.parse_with_llm()
    # print(parsed_resume)

    # Join the documents to form the job description text
    jd_text = "\n\n".join([d.text for d in documents])
    # print(jd_text)
    # Create a VectorStoreIndex from the job description text
    index = VectorStoreIndex.from_documents([Document(text=jd_text)])

    # Create a query engine from the index
    query_engine = index.as_query_engine()

    # Create a JobDescriptionParser and parse the job description
    jd_parser = JobDescriptionParser(parser_guery_engine=query_engine)
    parsed_jd = jd_parser.parse_with_rules(jd_text=jd_text)
    print(parsed_jd)

    # Create a retriever to find the top-k most similar documents
    retriever = VectorIndexRetriever(index=index, similarity_top_k=1)
    # Retrieve the most similar nodes to the parsed job description
    nodes = retriever.retrieve(parsed_jd)
    print(nodes)

    # Calculate the cosine similarity score
    cosine_score = []
    for i, node in enumerate(nodes, 1):
        # This line is commented out as it contains an alternative implementation
        # cosine_score.append(round(node.score if hasattr(
        # node, 'score') else 0.5, 3))
        cosine_score.append(round(node.score, 3))

    print(f"Cosine score: {cosine_score}")

    # The following blocks are commented out as they contain alternative implementations
    # m_tag = 'return in JSON format'

    # print(f"Summary: {query_engine.query(f"What is the Summary of the candidate's resume? Do not include personally identifiable information. {m_tag}")}")
    # print(f"Education: {query_engine.query(f"What is the candidate's educational background?. {m_tag}")}")
    # print(f"Skills: {query_engine.query(f"What skills does the candidate have? {m_tag}")}")
    # print(f"Project: {query_engine.query(f"Provide details of the project work, {m_tag}")}")
    # print(f"Job Responsibilies: {query_engine.query(f"What job responsibilities the candidate had or have, {m_tag}")}")
    # print(f"Certifications: {query_engine.query(f"What certifications does the candidate have? {m_tag}")}")

    # summary = query_engine.query(f"What is the Summary of the candidate's resume? Do not include personally identifiable information. {m_tag}")
    # education = query_engine.query(f"What is the candidate's educational background?. {m_tag}")
    # skills = query_engine.query(f"What skills does the candidate have? {m_tag}")
    # project = query_engine.query(f"Provide details of the project work, {m_tag}")
    # job_responsibilies = query_engine.query(f"What job responsibilities the candidate had or have, {m_tag}")
    # Certifications = query_engine.query(f"What certifications does the candidate have? {m_tag}")

    # list_outputs = [summary, education, skills, project, job_responsibilies]
    # 
    # output_dictionary = {}
    # for output in list_outputs:
    #     output_dictionary.update(ResumeParser.convert_json_dict(output.response))

    # print(f"Output: {json.dumps(output_dictionary, indent=2)}")
    # print(output_dictionary)
