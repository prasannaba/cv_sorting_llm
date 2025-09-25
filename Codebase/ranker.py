import json
import re
from typing import Dict, List
import numpy as np

from llama_index.core import Document, Settings


class Ranker:
    """Scores resumes against job descriptions using different methods."""

    def __init__(self):
        """Initializes the Ranker."""
        pass

    def batch_embedding_score(self, documents: List[List[Document]], job_description: str) -> List[float]:
        """Calculates similarity score for a batch of documents based on LlamaIndex embeddings.

        Args:
            documents (List[List[Document]]): A list of lists of LlamaIndex Document objects.
            job_description (str): The text of the job description.

        Returns:
            List[float]: A list of similarity scores.
        """
        all_redacted_texts = ["\n".join(d.text for d in doc_list) for doc_list in documents]
        
        jd_embedding = Settings.embed_model.get_text_embedding(job_description)
        resume_embeddings = Settings.embed_model.get_text_embedding_batch(all_redacted_texts)

        scores = []
        for res_embed in resume_embeddings:
            similarity = np.dot(res_embed, jd_embedding) / (np.linalg.norm(res_embed) * np.linalg.norm(jd_embedding))
            scores.append(similarity)
        return scores

    def llm_score(self, resume_text: str, job_description: str) -> Dict:
        """Uses an LLM to score the fit and provide strengths and gaps.

        Args:
            resume_text (str): The text of the resume.
            job_description (str): The text of the job description.

        Returns:
            Dict: A dictionary containing the score, strengths, and gaps from the LLM.
        """
        prompt_template = """
        As an AI expert in HR analysis, your task is to rate the suitability of a resume for a given job description and identify the candidate's strengths and gaps.

        **IMPORTANT INSTRUCTIONS:**
        1.  **Rate Suitability:** Provide a numerical score between 0.0 (no fit) and 1.0 (perfect fit).
        2.  **Identify Strengths:** List the top 3-5 key strengths of the candidate that align with the job description.
        3.  **Identify Gaps:** List the top 3-5 key gaps or areas where the candidate's experience is lacking for the role.
        4.  **Maintain Fairness:**
            -   Do NOT use the candidate's name, or gendered pronouns like "he" or "she". Use "the candidate" instead.
            -   Base your analysis strictly on the skills and experience present in the resume and job description. Do not infer or invent information.
            -   Ignore any Personally Identifiable Information (PII) like contact details, location, etc.

        **Job Description:**
        {job_description}

        **Resume (first 1500 characters):**
        {resume_text}

        **Output Format:**
        Return a single, valid JSON object with three keys: "score" (a float), "strengths" (a list of strings), and "gaps" (a list of strings). Do not include markdown tags.
        Example: {{"score": 0.75, "strengths": ["Strong alignment with key requirements X and Y.", "Extensive experience in Z."], "gaps": ["Lacks stated experience in A.", "No mention of B."]}}
        """

        prompt = prompt_template.format(
            job_description=job_description,
            resume_text=resume_text[:1500]
        )

        response_str = str(Settings.llm.complete(prompt))

        # Use regex to find the JSON block, potentially within a markdown code block
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```|(\{.*?\})", response_str, re.DOTALL)
        if match:
            json_str = match.group(1) or match.group(2)  # Try group 1 (markdown) then group 2 (standalone)
            if json_str:  # Ensure json_str is not None
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass  # Fall through to the error case

        return {"score": 0.0, "strengths": ["Error parsing LLM response"], "gaps": [f"Error: {response_str}"]}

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