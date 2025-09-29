"""
This file contains the `Ranker` class, which scores resumes against job descriptions using embedding similarity, LLM-based analysis, and a hybrid approach.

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
from typing import Dict, List, Optional

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.llms import LLM
from llama_index.core.retrievers import VectorIndexRetriever


class Ranker:
    """Scores resumes against job descriptions using different methods."""

    def __init__(self, chat_model: Optional[LLM] = None):
        """Initializes the Ranker.

        Args:
            chat_model (Optional[LLM], optional): The language model to use for
            LLM-based parsing. Defaults to None.
        """
        self.chat_model = chat_model

    @staticmethod
    def batch_embedding_score(
        documents: List[List[Document]], job_description: str
    ) -> List[float]:
        """Calculates similarity score for a batch of documents based on
        LlamaIndex embeddings.

        Args:
            documents (List[List[Document]]): A list of lists of LlamaIndex
            Document objects.
            job_description (str): The text of the job description.

        Returns:
            List[float]: A list of similarity scores.
        """
        # all_redacted_texts = ""
        # ".join(d.text for d in doc_list) for doc_list in documents]

        # jd_embedding = Settings.embed_model.get_text_embedding(job_description)
        # resume_embeddings = Settings.embed_model.get_text_embedding_batch(
        # all_redacted_texts)

        # scores = []
        # for res_embed in resume_embeddings:
        #     similarity = np.dot(res_embed, jd_embedding) / (
        # np.linalg.norm(res_embed) * np.linalg.norm(jd_embedding))
        #     scores.append(similarity)

        cosine_score = []
        for docs in documents:
            index = VectorStoreIndex.from_documents(documents=docs, show_progress=True)

            retriever = VectorIndexRetriever(index=index, similarity_top_k=1)
            nodes = retriever.retrieve(job_description)

            for i, node in enumerate(nodes, 1):
                # cosine_score.append(round(node.score if hasattr(
                # node, 'score') else 0.5, 3))
                cosine_score.append(round(node.score, 3))

            print(f"Cosine score: {cosine_score}")

        scores = cosine_score
        return scores

    def llm_score(self, resume_text: str, job_description: str, cosine_score: float) -> Dict:
        """Uses an LLM to score the fit and provide strengths and gaps.

        Args:
            resume_text (str): The text of the resume.
            job_description (str): The text of the job description.
            cosine_score (List[float]): The embeddedscore for a resume

        Returns:
            Dict: A dictionary containing the score, strengths, and gaps from the LLM.
        """
        if not self.chat_model:
            raise ValueError("Chat model must be provided for LLM parsing.")

        prompt_template = """
        As an AI expert in HR analysis, your task is to rate the suitability of a
        **Resume** for a given **Job Description** and identify the candidate's ### Strengths
        and ### Gaps.

        **IMPORTANT INSTRUCTIONS:**
        1.  **Rate Suitability:** Provide a numerical score between 0.0 (no fit)
        and 1.0 (perfect fit). Take into account calculated cosine smiliarity: {cosine_score}
        2. **Provide Comments:** Write a brief, neutral summary explaining the score.
        3. Compare the provided sections in **Resume** against the relevant sections in **Job Description**.
        4. List the candidate's key strengths that align with the **Job Description**.
        5. List the candidates's potential gaps where the resume does not show experience or
        skills mentioned in the **Job Description**.
        6. Do not invent information. Base your analysis strictly on the **Resume** and **Job Description** provided.
        7.  **Maintain Fairness:**
            -   Do NOT use the candidate's name, or gendered pronouns like "he" or
            "she". Use "the candidate" instead.
            -   Base your analysis strictly on the skills and experience present in
            the **Resume** and **Job Description**. Do not infer or invent information.
            -   Ignore any Personally Identifiable Information (PII) like contact
            details, location, etc.
        8. Follow this exact format — do not add or change headings:

        ### Strengths
        - Bullet point summarizing a key strength.
        - Another bullet point.

        ### Gaps
        - Bullet point summarizing a potential gap.
        - Another bullet point.
        
        ### Comments
        - Bullet point summarizing a comment.

        **Job Description:**
        {job_description}

        **Resume (first 1500 characters):**
        {resume_text}

        **Output Format:**
        Return a single, valid JSON object with three keys: "score" (a float),
        "strengths" (a list of strings), "gaps" (a list of strings) and "comments" (a string). Do not
        include markdown tags.
        Example: {{"score": 0.75, "strengths": ["Strong alignment with key
        requirements X and Y.", "Extensive experience in Z."], "gaps": ["Lacks
        stated experience in A.", "No mention of B."], "comments": "The candidate shows strong alignment 
        with key requirements X and Y, but lacks stated experience in Z."}}
        """

        prompt = prompt_template.format(
            job_description=job_description, resume_text=resume_text[:1500], cosine_score=cosine_score
        )

        response_str = str(self.chat_model.complete(prompt))

        # Use regex to find the JSON block, potentially within a markdown code block
        match = re.search(
            r"```(?:json)?\s*(\{.*?})\s*```|(\{.*?})", response_str, re.DOTALL
        )
        if match:
            json_str = (
                match.group(1) or match.group(2) # Try group 1 (markdown) then group 2 (standalone)
            )
            if json_str:  # Ensure json_str is not None
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass  # Fall through to the error case

        return {
            "score": 0.0,
            "strengths": ["Error parsing LLM response"],
            "gaps": [f"Error: {str(response_str)}"],
        }

    @staticmethod
    def hybrid_score(
        embed_score: float, llm_fit_score: float, alpha: float = 0.6
    ) -> float:
        """Combines embedding and LLM scores.

        Args:
            embed_score (float): The score from the embedding model.
            llm_fit_score (float): The score from the LLM.
            alpha (float, optional): The weight to give to the embedding score.
            Defaults to 0.6.

        Returns:
            float: The hybrid score.
        """
        return alpha * embed_score + (1 - alpha) * llm_fit_score
