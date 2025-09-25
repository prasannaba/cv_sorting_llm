# Author: Prasanna Badami
# Date: 25/09/2024
# Description: This file contains the `Ranker` class, which is responsible for scoring resumes against job descriptions using different methods: embedding-based, LLM-based, and a hybrid approach.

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
from typing import Dict, List

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM


class Ranker:
    """Scores resumes against job descriptions using different methods."""

    def __init__(self, llm: LLM, embed_model: BaseEmbedding):
        """Initializes the Ranker.

        Args:
            llm (LLM): The language model to use for LLM-based scoring.
            embed_model (BaseEmbedding): The embedding model to use for embedding-based scoring.
        """
        self.llm = llm
        self.embed_model = embed_model

    def embedding_score(self, documents: List, job_description: str) -> float:
        """Calculates similarity score based on LlamaIndex embeddings.

        Args:
            documents (List): A list of documents, where each document is a page of the CV.
            job_description (str): The text of the job description.

        Returns:
            float: The similarity score between the CV and the job description.
        """
        # Use the LlamaIndex global settings
        Settings.llm = self.llm
        Settings.embed_model = self.embed_model

        # Create LlamaIndex Document objects
        documents = [Document(text=t.page_content) for t in documents]

        # Create a vector store index
        index = VectorStoreIndex.from_documents(documents)

        # Create a query engine
        query_engine = index.as_query_engine(similarity_top_k=1)

        # Query the index
        response = query_engine.query(job_description)

        # The score is available in the metadata of the retrieved node
        return response.source_nodes[0].score if response.source_nodes else 0.0

    
    def llm_score(self, resume_text: str, job_description: str) -> Dict:
        """Uses an LLM to score the fit and provide comments.

        Args:
            resume_text (str): The text of the resume.
            job_description (str): The text of the job description.

        Returns:
            Dict: A dictionary containing the score and comments from the LLM.
        """
        prompt_template = """
        As an AI expert in HR analysis, your task is to rate the suitability of a resume for a given job description and provide brief, unbiased comments.

        **IMPORTANT INSTRUCTIONS:**
        1.  **Rate Suitability:** Provide a numerical score between 0.0 (no fit) and 1.0 (perfect fit).
        2.  **Provide Comments:** Write a brief, neutral summary explaining the score.
        3.  **Maintain Fairness:**
            -   Do NOT use the candidate's name, or gendered pronouns like "he" or "she". Use "the candidate" instead.
            -   Base your analysis strictly on the skills and experience present in the resume and job description. Do not infer or invent information.
            -   Ignore any Personally Identifiable Information (PII) like contact details, location, etc.

        **Job Description:**
        {job_description}

        **Resume (first 1500 characters):**
        {resume_text}

        **Output Format:**
        Return a single, valid JSON object with two keys: "score" (a float) and "comments" (a string). Do not include markdown tags.
        Example: {{"score": 0.75, "comments": "The candidate shows strong alignment with key requirements X and Y, but lacks stated experience in Z."}}
        """  # noqa: E501

        prompt = prompt_template.format(
            job_description=job_description,
            resume_text=resume_text[:1500]
        )

        response_str = str(self.llm.complete(prompt))
        
        # Use regex to find the JSON block, potentially within a markdown code block
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```|(\{.*?\})", response_str, re.DOTALL)
        if match:
            json_str = match.group(1) or match.group(2) # Try group 1 (markdown) then group 2 (standalone)
            if json_str: # Ensure json_str is not None
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass  # Fall through to the error case

        return {"score": 0.0, "comments": f"Error parsing LLM response: {response_str}"}
    @staticmethod
    def hybrid_score(embed_score: float, llm_fit_score: float, alpha: float = 0.6) -> float:
        """Combines embedding and LLM scores.

        Args:
            embed_score (float): The score from the embedding model.
            llm_fit_score (float): The score from the LLM.
            alpha (float, optional): The weight to give to the embedding score. Defaults to 0.6.

        Returns:
            float: The hybrid score.
        """
        return alpha * embed_score + (1 - alpha) * llm_fit_score


if __name__ == '__main__':
    import re  # noqa: E402
    with open('./data/Small_Resumes_JDs/resume_1_(Software_Developer-IT).txt', 'r') as f:
        read = f.readlines()
        read = [line for line in read if not ("Name:" in line or "E-mail:" in line)]
        resume_text = "".join([re.sub('â€“', ' ', read) for read in read])
        # print(resume_text)
    with open('./data/Small_Resumes_JDs/Job_Description_2_(Data Scientist).txt', 'r') as f:
        read = f.readlines()
        jd_text = "".join([re.sub('â€“', ' ', read) for read in read])
        # print(jd_text)

    if True:
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_ollama import ChatOllama

        models = ['gemma3:1b', 'gemma3:4b', 'gemma3n:latest', 'mistral:7b', 'gpt-oss:20b', ]
        selected_model = models[3]  # select model

        chat = ChatOllama(model=selected_model, base_url="http://localhost:11434/", temperature=0.5, seed=42)
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

        ranker = Ranker(chat_model=chat, embedding_model=embeddings)
        response = ranker.llm_score(resume_text, jd_text)
        print(f"Type: {type(response)}")
        print(f"## Using {selected_model}:\n{response}")

    # from parser import parse_cv_with_rules

    # from embeddings import prepare_resume_for_vector
    # from langchain_text_splitters import RecursiveCharacterTextSplitter


    # splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)

    # parsed_resume = parse_cv_with_rules(resume_text)
    # splits = prepare_resume_for_vector(parsed_resume, resume_text, splitter)

    # embed_score = ranker.embedding_score(splits, jd_text)
    # print(f"Embedding Scores Sentence Transformer: {embed_score:.2f}")
