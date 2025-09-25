# Author: Prasanna Badami
# Date: 25/09/2024
# Description: This file contains classes for parsing resumes and job descriptions. It includes methods for rule-based and LLM-based parsing, as well as PII redaction.

# MIT License
#
# Copyright (c) 2025 Prasanna Badami
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import json
import re
from typing import Any, Dict, Optional

import spacy
from llama_index.core.llms import LLM

# ------------------------------
# LOAD NLP MODEL
# ------------------------------
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import spacy.cli

    spacy.cli.download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

class ResumeParser:
    """Parses resume text to extract structured information."""

    def __init__(self, chat_model: Optional[LLM] = None):
        """Initializes the ResumeParser.

        Args:
            chat_model (Optional[LLM], optional): The language model to use for LLM-based parsing. Defaults to None.
        """
        self.chat_model = chat_model
        self.nlp = nlp

    def _apply_fairness(self, sections: dict) -> dict:
        """Redacts Personally Identifiable Information (PII) from resume sections
        to improve fairness. Removes names, locations, contact info, and gendered words.

        Args:
            sections (dict): A dictionary of resume sections.

        Returns:
            dict: A dictionary of resume sections with PII redacted.
        """
        fair_sections = {}

        # Regex patterns for things spaCy might miss
        email_pattern = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
        phone_pattern = re.compile(r"\(?\b\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
        year_pattern = re.compile(r"\b(19|20)\d{2}\b")  # years like 1990, 2021
        gender_words = {"he", "she", "his", "her", "mr.", "mrs.", "ms.", "male", "female"}

        def _redact_string(text: str) -> str:
            """Helper to redact PII from a single string."""
            if not text:
                return ""

            # Use spaCy for NER-based redaction (Names, Locations)
            doc = self.nlp(text)
            redacted_text = text
            # Iterate backwards to avoid index shifting when replacing substrings
            for ent in reversed(doc.ents):
                if ent.label_ in ["PERSON", "GPE", "LOC"]:
                    redacted_text = (
                        redacted_text[: ent.start_char]
                        + f"[{ent.label_}_REDACTED]"
                        + redacted_text[ent.end_char :]
                    )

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

        for section, content in sections.items():
            if isinstance(content, str):
                fair_sections[section] = _redact_string(content)
            elif isinstance(content, list):
                # Filter out empty strings after redaction
                fair_sections[section] = [
                    redacted for item in content if (redacted := _redact_string(item))
                ]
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

        def save_buffer(sec):
            if sec in {"highlights", "certifications", "skills"}:
                return [b.strip("•- ") for b in buffer if b.strip()]
            elif sec == "experience":
                return buffer[:] if buffer else []
            else:
                return " ".join(buffer).strip()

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

        for line in lines:
            low = line.lower().strip()
            matched = None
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

            if not matched and current_section:
                buffer.append(line.strip())

        if current_section:
            sections[current_section] = save_buffer(current_section)

        # Apply fairness filter
        return self._apply_fairness(sections)

    def parse_with_llm(self, resume_text: str) -> Dict[str, Any]:
        """Uses an LLM to parse a resume, with instructions to redact PII.

        Args:
            resume_text (str): The text of the resume.

        Returns:
            Dict[str, Any]: A dictionary of parsed resume sections.
        """
        if not self.chat_model:
            raise ValueError("Chat model must be provided for LLM parsing.")

        prompt = """
            You are an expert resume parser. Your task is to extract structured
            information from a resume while strictly removing all Personally
            Identifiable Information (PII).

            Extract the following information from the resume into a JSON dictionary format.

            **Crucially, you must remove all Personally Identifiable Information (PII).**
            This includes, but is not limited to:
            - Name
            - Email address
            - Phone number
            - Physical address or location (city, state, country)
            - Age or date of birth (including years of graduation or other dates that can infer age)
            - Gender-specific pronouns (he, she, his, her)

            Replace any found PII with a placeholder like `[REDACTED]`.

            Extract these sections, ensuring the content is redacted for fairness:
            - Summary
            - Education
            - Skills
            - Work Experience
            - Project Details
            - Responsibilities
            - Other Information (for anything that doesn't fit above)

            Resume:
            {resume_text}

            OUTPUT (as a single, valid JSON object only):
    """

        response_str = self.chat_model.complete(prompt.format(resume_text=resume_text))
        match = re.search(r"\{.*\}", str(response_str), re.DOTALL)
        if match:
            json_str = match.group(0)
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
        return {"error": f"Failed to parse LLM response: {response_str}"}


class JobDescriptionParser:
    """Parses job description text to extract structured information."""

    def __init__(self, chat_model: Optional[LLM] = None):
        """Initializes the JobDescriptionParser.

        Args:
            chat_model (Optional[LLM], optional): The language model to use for LLM-based parsing. Defaults to None.
        """
        self.chat_model = chat_model

    def parse_with_rules(self, jd_text: str) -> str:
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
            "job_description": r"(?:Job Description|About the Role|Position Overview)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "job_requirements": r"(?:Job Requirements|Requirements|Qualifications)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "skills": r"(?:Skills|Technical Skills|Key Skills)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "education": r"(?:Education|Educational Qualifications|Qualification)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "experience": r"(?:Experience)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",
            "responsibilities": r"(?:Responsibilities|Duties|Key Responsibilities|Role and Responsibilities)[:\-](.*?)(?=\n[A-Z][^\n]*:|\Z)",  # noqa: E501
        }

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

        return json.dumps(extracted, indent=2)

    def parse_with_llm(self, jd_text: str) -> Dict[str, Any]:
        """Uses an LLM to parse a job description into structured sections.

        Args:
            jd_text (str): The text of the job description.

        Returns:
            Dict[str, Any]: A dictionary of parsed job description sections.
        """
        if not self.chat_model:
            raise ValueError("Chat model must be provided for LLM parsing.")

        prompt = """
            Extract the following information from the job description into a JSON dictionary format.

            Extract these sections:
            - job_description: A general overview of the job.
            - job_requirements: Specific qualifications and requirements for the role.
            - skills: Key technical and soft skills needed.
            - education: Required educational background.
            - experience: Required years and type of work experience.
            - responsibilities: The primary duties and responsibilities of the role.

            If a section is not found, leave its value as an empty string or an empty list.

            Job Description:
            {jd_text}

            OUTPUT (as a single, valid JSON object only):
        """

        response_str = self.chat_model.complete(prompt.format(jd_text=jd_text))
        match = re.search(r"\{.*\}", str(response_str), re.DOTALL)
        if match:
            json_str = match.group(0)
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                pass
        return {"error": f"Failed to parse LLM response: {response_str}"}

if __name__ == "__main__":
    from llama_index.llms.ollama import Ollama

    models = ['gemma:2b', 'gemma:7b', 'mistral:7b', 'llama3:8b', ]
    selected_model = models[2]  # select model

    chat = Ollama(model=selected_model, request_timeout=120.0)

    # Test Resume Parser
    with open('../data/Small_Resumes_JDs/Resume_2_(Data_Analyst-IT).txt', 'r') as f:
        resume_text = f.read()
    resume_parser = ResumeParser(chat_model=chat)
    # print("LLM Resume Parse:", resume_parser.parse_with_llm(resume_text))

    # Test JD Parser
    with open('../data/Small_Resumes_JDs/Job_Description_2_(Data Scientist).txt', 'r') as f:
        jd_text = f.read()
    jd_parser = JobDescriptionParser(chat_model=chat)
    print("LLM JD Parse:", jd_parser.parse_with_llm(jd_text))
