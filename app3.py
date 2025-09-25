# Author: Prasanna Badami
# Date: 25/09/2024
# Description: This file contains the main Streamlit application for CV sorting and ranking. It handles the user interface, file uploads, model selection, and displays the results.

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

import os
import time
import tempfile
from typing import Optional

import numpy as np
import streamlit as st
from langchain import hub
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

from src.evaluation import evaluate_ranking, analyze_performance
from src.explain_fit import explain_fit
from src.file_loader import load_cv

from src.parser import ResumeParser
from src.ranker import Ranker


@st.cache_resource
def get_embeddings_model():
    """Load and cache the embeddings model."""
    return HuggingFaceEmbedding(model_name="sentence-transformers/all-mpnet-base-v2")


@st.cache_resource
def get_llm(model: str):
    """Load and cache the LlamaIndex Ollama LLM."""
    return Ollama(model=model, request_timeout=120.0, temperature=0.1, seed=42)


def main():
    """Main function to run the Streamlit application."""
    st.set_page_config(page_title="CV Sorting with LLMs", layout="wide")
    st.title("📄 CV Sorting and Ranking App")

    # ------------------------------
    # EMBEDDINGS
    # ------------------------------
    embed_model = get_embeddings_model()

    # ------------------------------
    # Ensure session keys
    # ------------------------------
    if "job_description" not in st.session_state:
        st.session_state["job_description"] = ""
    if "temp_files" not in st.session_state:
        st.session_state["temp_files"] = []
    if "ranked_cvs" not in st.session_state:
        st.session_state["ranked_cvs"] = []
    if "jd_uploader_key" not in st.session_state:
        st.session_state["jd_uploader_key"] = 0
    if "jd_file_uploaded" not in st.session_state:
        st.session_state["jd_file_uploaded"] = False

    # ------------------------------
    # LLM BACKEND SELECTION
    # ------------------------------
    models = ['gemma3:1b', 'gemma3:4b', 'gemma3n:latest', 'mistral:7b', 'llama3:8b', 'gpt-oss:20b']
    try:
        default_index = models.index('mistral:7b')
    except ValueError:
        default_index = 0
    selected_model = st.selectbox("Choose Ollama Model:", models, index=default_index)

    try:
        llm = get_llm(selected_model)
    except Exception as e:
        st.error(f"Could not initialize the Ollama backend.")
        st.error("Please ensure the Ollama server is running and correctly configured.")  # noqa: E501
        st.error(f"Details: {e}")
        st.stop()

    # ------------------------------
    # RESUME UPLOAD
    # ------------------------------
    MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB limit
    uploaded_files = st.file_uploader(
        "Upload CVs (PDF, DOCX, TXT) — Max 5 MB each",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Files larger than 5 MB will be skipped"
    )

    # ------------------------------
    # JOB DESCRIPTION UPLOAD + EDIT + SAVE/LOAD
    # ------------------------------
    

    st.subheader("📑 Job Description")

    jd_file = st.file_uploader(
        "Upload Job Description (TXT)",
        type=["txt"],
        accept_multiple_files=False,
        key=f"jd_uploader_{st.session_state['jd_uploader_key']}"
    )

    job_description = st.session_state.job_description
    # If user uploaded a JD file, load it into session state
    if jd_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(jd_file.name)[1]) as tmp:
            tmp.write(jd_file.read())
            tmp_path = tmp.name
        st.session_state["temp_files"].append(tmp_path)  # Track temp file
        raw_docs = load_cv(tmp_path)
        job_description = " ".join([d.page_content for d in raw_docs])
        st.session_state.job_description = job_description
        st.session_state.jd_file_uploaded = True
    elif st.session_state.jd_file_uploaded:
        job_description = ""
        st.session_state.job_description = ""
        st.session_state.jd_file_uploaded = False

    # --- Then create the text area bound to the session key ---
    st.session_state.job_description = st.text_area(
        "Job Description (editable)",
        height=200,
        value=job_description
    )

    # ------------------------------
    # Save JD + Clear JD in same row
    # ------------------------------
    col1, col2 = st.columns([1, 4])

    with col1:
        if st.button("💾 Save JD to Current Directory"):
            if st.session_state["job_description"].strip():
                with open("saved_job_description.txt", "w", encoding="utf-8") as f:
                    f.write(st.session_state["job_description"])
                st.success("Job Description saved to saved_job_description.txt")
            else:
                st.warning("Job Description is empty — nothing to save.")

    with col2:
        if st.button("🗑️ Clear JD"):
            st.session_state["job_description"] = ""
            st.session_state["jd_uploader_key"] += 1
            st.rerun()

    # ------------------------------
    # SCORING OPTIONS
    # ------------------------------
    scoring_mode = st.selectbox("Choose Scoring Model:", ["Embedding", "LLM Direct", "Hybrid"])
    process_btn = st.button("▶️ Process Resumes")

    resume_parser = ResumeParser()
    ranker = Ranker(llm=llm, embed_model=embed_model)

    # ------------------------------
    # PROCESSING
    # ------------------------------
    if process_btn:
        if not uploaded_files:
            st.warning("Please upload one or more CV files before processing.")
        elif not st.session_state.job_description or st.session_state.job_description.strip() == "":
            st.warning("Please provide a Job Description before processing.")
        else:
            start_time = time.monotonic()
            job_description = st.session_state.job_description
            valid_files = []
            skipped_files = []
            for f in uploaded_files:
                try:
                    size = f.size
                except Exception:
                    size = len(f.read())
                    f.seek(0)
                if size > MAX_FILE_SIZE:
                    skipped_files.append((f.name, size))
                else:
                    valid_files.append(f)

            if skipped_files:
                with st.expander("⚠️ Skipped files (too large)"):
                    for name, size in skipped_files:
                        st.write(f"{name} — {round(size/1024/1024, 2)} MB (skipped)")

            if not valid_files:
                st.error("No valid files to process after applying the 5 MB limit.")
                st.stop()

            ranked_cvs = []
            resume_debug = {}

            # Main processing loop with detailed status updates
            for uploaded_file in valid_files:
                with st.status(f"Processing {uploaded_file.name}...") as status:
                    status.update(label=f"[{uploaded_file.name}] Loading and parsing...")
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name
                    st.session_state["temp_files"].append(tmp_path)

                    raw_docs = load_cv(tmp_path)
                    resume_text = " ".join([d.page_content for d in raw_docs])

                    status.update(label=f"[{uploaded_file.name}] Parsing resume sections...")
                    parsed_resume = resume_parser.parse_with_rules(resume_text)
                    resume_debug[uploaded_file.name] = parsed_resume
                    llm_result = None

                    # Determine scores based on selected mode
                    if scoring_mode == "Embedding":
                        status.update(label=f"[{uploaded_file.name}] Calculating embedding score...")
                        embed_score = ranker.embedding_score(raw_docs, job_description)
                        final_score = embed_score
                    elif scoring_mode == "LLM Direct":
                        status.update(label=f"[{uploaded_file.name}] Calculating LLM score...")
                        llm_result = ranker.llm_score(resume_text, job_description)
                        final_score = llm_result.get("score", 0.0)
                        embed_score = 0.0  # Set a default for the explanation
                    else:  # Hybrid
                        status.update(label=f"[{uploaded_file.name}] Calculating embedding score...")
                        embed_score = ranker.embedding_score(raw_docs, job_description)
                        status.update(label=f"[{uploaded_file.name}] Calculating LLM score...")
                        llm_result = ranker.llm_score(resume_text, job_description)
                        llm_fit = llm_result.get("score", 0.0)
                        final_score = Ranker.hybrid_score(embed_score, llm_fit)

                    # Generate the explanation for the fit
                    status.update(label=f"[{uploaded_file.name}] Generating explanation...")
                    fit_explanation = explain_fit(
                        scoring_mode=scoring_mode,
                        resume_text=resume_text,
                        job_description=job_description,
                        chat=llm,
                        embed_score=embed_score,
                        llm_result=llm_result,
                    )

                    ranked_cvs.append(
                        (uploaded_file.name, resume_text, final_score, fit_explanation)
                    )
                    status.update(label=f"Finished processing {uploaded_file.name}!", state="complete")

                st.session_state["ranked_cvs"] = ranked_cvs
                st.session_state["n_uploaded"] = len(valid_files)
                st.session_state["resume_debug"] = resume_debug
                st.session_state["scoring_mode"] = scoring_mode

                ranked_cvs = sorted(st.session_state["ranked_cvs"], key=lambda x: x[2], reverse=True)
                st.session_state["ranked_cvs"] = ranked_cvs

                end_time = time.monotonic()
                duration = end_time - start_time
                st.success(f"Processed {len(ranked_cvs)} CVs in {duration:.2f} seconds.")
    # ------------------------------
    # RESULTS DISPLAY
    # ------------------------------
    if st.session_state["ranked_cvs"]:
        scoring_mode_used = st.session_state.get("scoring_mode", "previously selected")
        st.subheader(f"📊 Ranked CVs using {scoring_mode_used} Model")
        for idx, (name, resume_text, score, explanation) in enumerate(st.session_state["ranked_cvs"], start=1):
            with st.expander(f"Rank {idx} | {name} | Score: {np.round(score, 3):.3f}"):
                st.write("**Fit Explanation:**")
                st.markdown(explanation)
                st.info(
                    "**Disclaimer:** The fit score is calculated via similarity analysis using sentence-transformer embeddings, LLM Direct and Hybrid Mode. "  # noqa: E501
                    "The accompanying textual analysis is generated by the selected Large Language Model to provide a qualitative assessment. "  # noqa: E501
                    "This output is intended to be a supportive tool; we encourage recruiters to exercise their professional expertise and "  # noqa: E501
                    "conduct thorough due diligence before making any final decisions."
                )

    # ------------------------------
    # EVALUATION
    # ------------------------------
    st.subheader("📈 Evaluation Metrics")
    st.markdown("Provide ground truth labels for testing:")
    labels_input = st.text_input("Enter comma-separated labels for each resume (1=fit, 0=not fit)", help="1, 0, 1")

    if st.session_state["ranked_cvs"]:
        ranked_cvs = st.session_state["ranked_cvs"]
        n_uploaded = st.session_state.get("n_uploaded", len(ranked_cvs))

        true_labels = [int(x) for x in labels_input.split(",") if x.strip().isdigit()]

        if labels_input and len(true_labels) == 0:
            st.warning("Please enter valid labels (1 or 0).")
        elif labels_input and len(true_labels) != n_uploaded:
            st.warning(f"⚠️ Number of labels ({len(true_labels)}) must match number of uploaded CVs ({n_uploaded}).")
        elif len(true_labels) == n_uploaded:
            metrics = evaluate_ranking(ranked_cvs, true_labels)
            st.json(metrics)
            analysis = analyze_performance(metrics)
            st.markdown(analysis)
    elif labels_input:
        st.info("Upload resumes and click ▶️ Process Resumes first.")

    # ------------------------------
    # DEBUG SECTION
    # ------------------------------
    if "resume_debug" in st.session_state:
        if st.checkbox("Show parsed resume JSON for each uploaded file"):
            for fname, parsed in st.session_state["resume_debug"].items():
                with st.expander(f"Parsed JSON: {fname}"):
                    st.json(parsed)

    # ------------------------------
    # CLEANUP SECTION
    # ------------------------------
    if st.button("🧹 Cleanup Temp Files"):
        removed = []
        for f_path in st.session_state.get("temp_files", []):
            try:
                os.remove(f_path)
                removed.append(f_path)
            except FileNotFoundError:
                pass
        st.session_state["temp_files"] = []
        if removed:
            st.success(f"Removed {len(removed)} temporary files.")
        else:
            st.info("No temp files to remove.")

if __name__ == "__main__":
    main()