"""
This file contains the main Streamlit application for the CV Sorting and Ranking App.
It handles the user interface, file uploads, model configuration, and processing logic.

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

import os
import sys
import tempfile
import time

import pandas as pd
import streamlit as st
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from streamlit import runtime
from streamlit.web import cli as stcli

from evaluation import analyze_performance, evaluate_ranking
from file_loader import load_cv
from parser import ResumeParser, JobDescriptionParser
from ranker import Ranker


@st.cache_resource
def get_embeddings_model():
    """Load and cache the embeddings model."""
    return HuggingFaceEmbedding(model_name="sentence-transformers/all-mpnet-base-v2")


@st.cache_resource
def get_llm(model: str):
    """Load and cache the LlamaIndex Ollama LLM."""
    return Ollama(model=model, request_timeout=300.0, temperature=0.1, seed=42)


@st.cache_resource
def get_parser_llm():
    """Load and cache the LlamaIndex Ollama LLM for parsing."""
    return Ollama(
        model="gemma3:1b-it-qat", request_timeout=300.0, temperature=0.1, seed=42
    )


def main():
    """Main function to run the Streamlit application."""
    st.set_page_config(page_title="CV Sorting with LLMs", layout="wide")
    st.title("📄 CV Sorting and Ranking App")

    # ------------------------------
    # MODEL CONFIGURATION
    # ------------------------------
    embed_model = get_embeddings_model()

    models = [
        "gemma3:1b-it-qat",
        "gemma3:1b",
        "gemma3:4b",
        "gemma3n:latest",
        "mistral:7b",
        "llama3:8b",
        "gpt-oss:20b",
    ]
    try:
        default_index = models.index("mistral:7b")
    except ValueError:
        default_index = 0
    selected_model = st.selectbox(
        "Choose Ollama Model for Analysis:", models, index=default_index
    )

    try:
        llm = get_llm(selected_model)
    except Exception as e:
        st.error("Could not initialize the Ollama backend for ranking.")
        st.error(
            "Please ensure the Ollama server is running and correctly configured."
        )
        st.error(f"Details: {e}")
        st.stop()

    # Set the global settings for LlamaIndex
    Settings.llm = llm
    Settings.embed_model = embed_model
    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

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
    # RESUME UPLOAD
    # ------------------------------
    MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB limit
    uploaded_files = st.file_uploader(
        "Upload CVs (PDF, DOCX, TXT) — Max 5 MB each",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Files larger than 5 MB will be skipped",
    )

    # ------------------------------
    # JOB DESCRIPTION UPLOAD + EDIT + SAVE/LOAD
    # ------------------------------

    st.subheader("📑 Job Description")

    jd_file = st.file_uploader(
        "Upload Job Description (TXT)",
        type=["txt"],
        accept_multiple_files=False,
        key=f"jd_uploader_{st.session_state['jd_uploader_key']}",
    )

    job_description = st.session_state.job_description
    # If user uploaded a JD file, load it into session state
    if jd_file is not None:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=os.path.splitext(jd_file.name)[1]
        ) as tmp:
            tmp.write(jd_file.read())
            tmp_path = tmp.name
        st.session_state["temp_files"].append(tmp_path)
        # Since load_cv now returns LlamaIndex documents, we need to handle it
        # differently
        # For now, we just read the text for the text area
        with open(tmp_path, "r", encoding="utf-8") as f:
            job_description = f.read()
        st.session_state.job_description = job_description
        st.session_state.jd_file_uploaded = True
    elif st.session_state.jd_file_uploaded:
        job_description = ""
        st.session_state.job_description = ""
        st.session_state.jd_file_uploaded = False

    # --- Then create the text area bound to the session key ---
    st.session_state.job_description = st.text_area(
        "Job Description (editable)", height=200, value=job_description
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
    # PARSER SELECTION
    # ------------------------------
    resume_parser_type = st.selectbox(
        "Resume Parser Type:",
        ["Rule-based", "LLM-based (gemma3:1b-it-qat)"],
        index=0,
        help="Choose 'LLM-based' for more advanced parsing, but it might be slower.",
    )

    jd_parser_type = st.selectbox(
        "Job Description Parser Type:",
        ["Rule-based", "LLM-based (gemma3:1b-it-qat)"],
        index=0,
        help="Choose 'LLM-based' for more advanced parsing, but it might be slower.",
    )

    process_btn = st.button("▶️ Process Resumes")

    ranker = Ranker(chat_model=llm)

    # ------------------------------
    # PROCESSING
    # ------------------------------
    if process_btn:
        if not uploaded_files:
            st.warning("Please upload one or more CV files before processing.")
        elif (
            not st.session_state.job_description
            or st.session_state.job_description.strip() == ""
        ):
            st.warning("Please provide a Job Description before processing.")
        else:
            start_time = time.monotonic()
            job_description = st.session_state.job_description
            if jd_parser_type != "Rule-based":
                try:
                    jd_index = VectorStoreIndex.from_documents([Document(text=job_description)],
                                                            transformations=[Settings.node_parser])
                    jd_query_engine = jd_index.as_query_engine(llm=get_parser_llm())
                    jd_parser = JobDescriptionParser(parser_guery_engine=jd_query_engine)
                    parsed_jd = jd_parser.parse_with_llm()
                    print(f"Parsed JD LLM: {parsed_jd}")

                    if "error" in parsed_jd:
                        st.warning(
                            f"LLM-based parsing failed for the Job Description. "
                            f"Ranking will be based on original text."
                        )
                    else:
                        jd_text = ""
                        for section, content in parsed_jd.items():
                            if isinstance(content, list):
                                content_str = "\n".join(str(item) for item in content)
                                jd_text += (
                                    f"\n\n{section.upper()}\n{content_str}"
                                )
                            else:
                                jd_text += (
                                    f"\n\n{section.upper()}\n{str(content)}"
                                )
                        job_description = jd_text
                except Exception as e:
                    st.error("Could not initialize the Parser LLM backend for the Job Description.")
                    st.error(
                        "Ollama server not running or configured correctly."
                    )
                    st.error(f"Details: {e}")
                    st.stop()
            valid_files = []
            skipped_files = []
            for f in uploaded_files:
                # noinspection PyBroadException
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

            resumes_to_process = []
            resume_debug = {}

            with st.status(
                "Redacting PII for fairness and removing bias..."
            ):
                for uploaded_file in valid_files:
                    with tempfile.NamedTemporaryFile(
                        delete=False, suffix=os.path.splitext(uploaded_file.name)[1]
                    ) as tmp:
                        tmp.write(uploaded_file.read())
                        tmp_path = tmp.name
                    st.session_state["temp_files"].append(tmp_path)

                    raw_docs = load_cv(tmp_path)
                    resume_text = "\n\n".join([d.text for d in raw_docs])

                    if resume_parser_type == "Rule-based":
                        resume_parser = ResumeParser()
                        parsed_resume = resume_parser.parse_with_rules(resume_text)
                    else:  # LLM-based
                        try:
                            index = VectorStoreIndex.from_documents([Document(text=resume_text)],
                                                                    transformations=[Settings.node_parser])
                            query_engine = index.as_query_engine(llm=get_parser_llm())
                            resume_parser = ResumeParser(parser_guery_engine=query_engine)
                            parsed_resume = resume_parser.parse_with_llm()
                        except Exception as e:
                            st.error("Could not initialize the Parser LLM backend.")
                            st.error(
                                "Ollama server not running or configured correctly."
                            )
                            st.error(f"Details: {e}")
                            st.stop()

                    resume_debug[uploaded_file.name] = parsed_resume

                    if "error" in parsed_resume:
                        st.warning(
                            f"LLM-based parsing failed for {uploaded_file.name}. "
                            f"Embedding score will be calculated on original text."
                        )
                        redacted_document_for_embedding = raw_docs
                    else:
                        redacted_text = ""
                        for section, content in parsed_resume.items():
                            if isinstance(content, list):
                                content_str = "\n".join(str(item) for item in content)
                                redacted_text += (
                                    f"\n\n{section.upper()}\n{content_str}"
                                )
                            else:
                                redacted_text += (
                                    f"\n\n{section.upper()}\n{str(content)}"
                                )

                        redacted_document_for_embedding = [
                            Document(text=redacted_text)
                        ]
                        # print(f"Redacted text: {redacted_text}")
                    resumes_to_process.append(
                        {
                            "uploaded_file": uploaded_file,
                            "resume_text": resume_text,
                            "parsed_resume": parsed_resume,
                            "redacted_document_for_embedding":
                                redacted_document_for_embedding,
                        }
                    )

            with st.status("Calculating similarity scores..."):
                all_redacted_docs = [
                    r["redacted_document_for_embedding"] for r in resumes_to_process
                ]
                embed_scores = ranker.batch_embedding_score(
                    all_redacted_docs, job_description
                )
                for i, resume_data in enumerate(resumes_to_process):
                    resume_data["embed_score"] = embed_scores[i]

            results_data = []
            with st.status("Identifying Strengths and Gaps..."):
                for resume_data in resumes_to_process:
                    llm_result = ranker.llm_score(
                        resume_data["resume_text"], job_description
                    )

                    qualitative_score = llm_result.get("score", 0.0)
                    strengths = llm_result.get("strengths", [])
                    gaps = llm_result.get("gaps", [])
                    comments = llm_result.get("comments", [])
                    hybrid_score = Ranker.hybrid_score(
                        resume_data["embed_score"], qualitative_score
                    )

                    summary = resume_data["parsed_resume"].get(
                        "summary", resume_data["parsed_resume"].get("Summary", "")
                    )
                    if isinstance(summary, list):
                        summary = " ".join(summary)

                    results_data.append(
                        {
                            "Rank": 0,
                            "CV Name": resume_data["uploaded_file"].name,
                            "Similarity Score": resume_data["embed_score"],
                            "Qualitative Score": qualitative_score,
                            "Hybrid Score": hybrid_score,
                            "Strengths": "\n".join(strengths),
                            "Gaps": "\n".join(gaps),
                            "Comments": comments,
                            "Parsed Resume (Summary)": summary,
                        }
                    )

            # Sort by Hybrid Score
            results_data = sorted(
                results_data, key=lambda x: x["Hybrid Score"], reverse=True
            )

            # Update ranks
            for i, row in enumerate(results_data):
                row["Rank"] = i + 1

            st.session_state["results_data"] = results_data
            st.session_state["n_uploaded"] = len(valid_files)
            st.session_state["resume_debug"] = resume_debug

            end_time = time.monotonic()
            duration = end_time - start_time
            st.success(f"Processed {len(valid_files)} CVs in {duration:.2f} seconds.")

    # ------------------------------
    # RESULTS DISPLAY
    # ------------------------------
    if "results_data" in st.session_state and st.session_state["results_data"]:
        st.subheader("📊 Ranked CVs")

        df = pd.DataFrame(st.session_state["results_data"])

        # Set the column order
        column_order = [
            "Rank",
            "CV Name",
            "Similarity Score",
            "Qualitative Score",
            "Hybrid Score",
            "Strengths",
            "Gaps",
            "Comments",
            "Parsed Resume (Summary)",
        ]
        df = df[column_order]

        st.dataframe(df)

        @st.cache_data
        def convert_df_to_csv(df_input):
            return df_input.to_csv(index=False).encode("utf-8")

        csv = convert_df_to_csv(df)

        st.download_button(
            label="Download results as CSV",
            data=csv,
            file_name="ranked_resumes.csv",
            mime="text/csv",
        )

    # ------------------------------
    # EVALUATION
    # ------------------------------
    st.subheader("📈 Evaluation Metrics")
    st.markdown("Provide ground truth labels for testing:")
    labels_input = st.text_input(
        "Enter comma-separated labels for each resume (1=fit, 0=not fit)",
        help="1, 0, 1",
    )

    if "results_data" in st.session_state and st.session_state["results_data"]:
        # Adapt the data for the evaluation function
        ranked_cvs_for_eval = [
            (row["CV Name"], "", row["Hybrid Score"], "")
            for row in st.session_state["results_data"]
        ]
        n_uploaded = st.session_state.get("n_uploaded", len(ranked_cvs_for_eval))

        true_labels = [
            int(x) for x in labels_input.split(",") if x.strip().isdigit()
        ]

        if labels_input and len(true_labels) == 0:
            st.warning("Please enter valid labels (1 or 0).")
        elif labels_input and len(true_labels) != n_uploaded:
            st.warning(
                f"⚠️ Number of labels ({len(true_labels)}) must match number of "
                f"uploaded CVs ({n_uploaded})."
            )
        elif len(true_labels) == n_uploaded:
            metrics = evaluate_ranking(ranked_cvs_for_eval, true_labels)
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
    # Check if the Streamlit runtime is already active
    # This prevents the app from restarting if it's already running

    if runtime.exists():
        main()
    else:
        # Set up the command-line arguments to run the current script
        sys.argv = ["streamlit", "run", "main.py"]
        sys.exit(stcli.main())
