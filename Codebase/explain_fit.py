# Author: Prasanna Badami
# Date: 25/09/2024
# Description: This file contains functions for generating explanations of why a CV is a good fit for a job description. It uses an LLM to create a qualitative analysis.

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

# ------------------------------
# JD Parsing & Explanations
# ------------------------------
from typing import Any, Dict, Optional

from llama_index.core.llms import LLM

def _get_strengths_gaps_explanation(resume_text: str, job_description: str, chat: LLM) -> str:
    """Uses an LLM to generate a strengths and gaps analysis.

    Args:
        resume_text (str): The text of the resume.
        job_description (str): The text of the job description.
        chat (LLM): The language model to use for generating the analysis.

    Returns:
        str: A string containing the strengths and gaps analysis.
    """
    prompt = f"""
    You are an expert HR analyst. Your task is to provide a fair and unbiased comparison of a resume against a job description.

    **IMPORTANT: You must ignore all Personally Identifiable Information (PII) from the resume.** This includes names, contact details (email, phone), locations, age, dates that can infer age, and gender-specific language. Your analysis must be based solely on skills, experience, and qualifications.

    Instructions:
    1. Compare the provided resume against the job description.
    2. List the candidate's key strengths that align with the job requirements.
    3. List any potential gaps where the resume does not show experience or skills mentioned in the job description.
    4. Do not invent information. Base your analysis strictly on the text provided.
    5. Do not use name or he or she. Use 'the candidate' instead.
    6. Follow this exact format — do not add or change headings:

    ### Strengths
    - Bullet point summarizing a key strength.
    - Another bullet point.

    ### Gaps
    - Bullet point summarizing a potential gap.
    - Another bullet point.

    Job Description:
    {job_description}

    Resume (first 1500 characters):
    {resume_text[:1500]}
    """  # noqa: E501
    response = chat.complete(prompt)
    return str(response)


def explain_fit(  # noqa: PLR0913
    scoring_mode: str,
    resume_text: str,
    job_description: str,
    chat: LLM,
    embed_score: Optional[float] = None,
    llm_result: Optional[Dict[str, Any]] = None,
):
    """Generates an explanation for the CV's fit based on the scoring mode.

    Args:
        scoring_mode (str): The scoring mode used, one of "Embedding", "LLM Direct", or "Hybrid".
        resume_text (str): The text of the resume.
        job_description (str): The text of the job description.
        chat (LLM): The language model to use for generating the analysis.
        embed_score (Optional[float], optional): The embedding score. Defaults to None.
        llm_result (Optional[Dict[str, Any]], optional): The result from the LLM scoring. Defaults to None.

    Returns:
        str: A string containing the explanation of the fit.
    """
    explanation_parts = []

    if scoring_mode == "Embedding":
        if embed_score is not None:
            explanation_parts.append(f"**Embedding Score:** {embed_score:.3f}")
        explanation_parts.append(
            _get_strengths_gaps_explanation(resume_text, job_description, chat)
        )

    elif scoring_mode == "LLM Direct":
        if llm_result:
            llm_score_val = llm_result.get("score")
            llm_comments = llm_result.get("comments")
            if llm_score_val is not None:
                explanation_parts.append(f"**LLM Score:** {llm_score_val:.3f}")
            if llm_comments:
                explanation_parts.append(f"**LLM Comments:**\n{llm_comments}")

    elif scoring_mode == "Hybrid":
        explanation_parts.append("### Hybrid Explanation")

        if embed_score is not None:
            explanation_parts.append(f"**Embedding Score:** {embed_score:.3f}")

        if llm_result:
            llm_score_val = llm_result.get("score")
            llm_comments = llm_result.get("comments")
            if llm_score_val is not None:
                explanation_parts.append(f"**LLM Score:** {llm_score_val:.3f}")
            if llm_comments:
                explanation_parts.append(f"**LLM Comments:**\n{llm_comments}")

        explanation_parts.append("\n---\n**Detailed Fit Analysis:**")
        explanation_parts.append(
            _get_strengths_gaps_explanation(resume_text, job_description, chat)
        )

    else:  # Fallback for unknown mode
        explanation_parts.append(
            _get_strengths_gaps_explanation(resume_text, job_description, chat)
        )

    return "\n\n".join(explanation_parts)

if __name__ == '__main__':
    import re  # noqa: E402
    with open('./data/Small_Resumes_JDs/Resume_2_(Data_Analyst-IT).txt', 'r') as f:
        read = f.readlines()
        read = [line for line in read if not ("Name:" in line or "E-mail:" in line)]
        resume_text = "".join([re.sub('â€“', ' ', read) for read in read])
        # print(resume_text)
    with open('./data/Small_Resumes_JDs/Job_Description_2_(Data Scientist).txt', 'r') as f:
        read = f.readlines()
        jd_text = "".join([re.sub('â€“', ' ', read) for read in read])
        # print(jd_text)
        
    from langchain_ollama import ChatOllama

    models = ['gemma3:1b', 'gemma3:4b', 'gemma3n:latest', 'mistral:7b', 'gpt-oss:20b', ]
    selected_model = models[0]  # select model

    chat = ChatOllama(model=selected_model, base_url="http://localhost:11434/", temperature=0.3, seed=42)

    # from parser import parse_cv_with_rules

    # resume_text = parse_cv_with_rules(resume_text)
    
    response = explain_fit(
        scoring_mode="Hybrid",
        resume_text=resume_text,
        job_description=jd_text,
        chat=chat,
        embed_score=0.75,
        llm_result={"score": 0.8, "comments": "This is a test comment."},
    )
    print(f"## Using {selected_model}:\n{response}")