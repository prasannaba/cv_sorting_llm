"""
This file contains the main Streamlit application for the CV Sorting and Ranking App.
It handles the user interface, file uploads, model configuration, and processing logic.

Author: Prasanna Badami (updated)
Date: 28/09/2025

MIT License

Copyright (c) 2025 Prasanna Badami

Permission is hereby granted, free of charge, to any person obtaining a copy
...
(license body omitted for brevity; keep your original license text)
...
"""

import os
import sys
import tempfile
import time

import pandas as pd
import json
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


# ------------------------------
# CACHED MODELS / LLMS (kept as original)
# ------------------------------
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


def make_arrow_compatible(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a dataframe is Arrow-compatible for Streamlit new UI.
    Converts list/dict cells into JSON strings.
    """
    def safe_convert(x):
        if isinstance(x, (list, dict)):
            return json.dumps(x, ensure_ascii=False)
        return x

    return df.map(safe_convert)


# ------------------------------
# Helper
# ------------------------------
def is_streamlit_uploaded_file(obj):
    """Rudimentary check for Streamlit UploadedFile-like objects."""
    return hasattr(obj, "read") and hasattr(obj, "name")


# ------------------------------
# MAIN
# ------------------------------
def main():
    """Main function to run the Streamlit application."""
    st.set_page_config(page_title="CV Sorting with LLMs", layout="wide")
    st.title("📄 CV Sorting and Ranking App")

    # ------------------------------
    # MODEL CONFIGURATION (top-row compact)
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

    # compact single row for model + parsers
    with st.container():
        col_a, col_b, col_c, col_d = st.columns([3, 3, 3, 1])
        with col_a:
            selected_model = st.selectbox(
                "LLM for Ranking", models, index=default_index, help="Choose Ollama model"
            )
        with col_b:
            resume_parser_type = st.selectbox(
                "Resume Parser",
                ["Rule-based", "LLM-based (gemma3:1b-it-qat)"],
                index=0,
                help="Choose parser used for resume parsing",
            )
        with col_c:
            jd_parser_type = st.selectbox(
                "Job Description Parser",
                ["Rule-based", "LLM-based (gemma3:1b-it-qat)"],
                index=0,
                help="Choose parser used for JD parsing",
            )
        with col_d:
            st.write("")  # slim placeholder to keep compact look

    # initialize LLM (cached)
    try:
        llm = get_llm(selected_model)
    except Exception as e:
        st.error("Could not initialize the Ollama backend for ranking.")
        st.error("Please ensure the Ollama server is running and correctly configured.")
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

    MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB limit

    # ------------------------------
    # TABS: Job Description | Resumes | Results
    # ------------------------------
    jd_tab, resumes_tab, results_tab = st.tabs(["📑 Job Description", "📂 Resumes", "📊 Results"])

    # ------------------------------
    # JOB DESCRIPTION TAB
    # ------------------------------
    with jd_tab:
        st.subheader("Job Description")
        jd_file = st.file_uploader(
            "Upload Job Description (TXT)",
            type=["txt"],
            accept_multiple_files=False,
            key=f"jd_uploader_{st.session_state['jd_uploader_key']}",
        )

        job_description = st.session_state.get("job_description", "")
        # If user uploaded a JD file, load it into session state
        if jd_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(jd_file.name)[1]) as tmp:
                tmp.write(jd_file.read())
                tmp_path = tmp.name
            st.session_state["temp_files"].append(tmp_path)
            with open(tmp_path, "r", encoding="utf-8") as f:
                job_description = f.read()
            st.session_state.job_description = job_description
            st.session_state.jd_file_uploaded = True
        elif st.session_state.jd_file_uploaded:
            # keep existing job_description until user clears
            pass

        # editable text area bound to session key
        st.session_state.job_description = st.text_area(
            "Job Description (editable)", height=200, value=job_description
        )

        col1, col2 = st.columns([1, 1])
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
                st.session_state["jd_file_uploaded"] = False
                st.rerun()

    # ------------------------------
    # RESUMES TAB
    # ------------------------------
    with resumes_tab:
        st.subheader("Resumes Input")

        source_option = st.radio(
            "Select Resume Source",
            ["📁 Use Default Folder (./)", "📤 Upload Files"],
            horizontal=True,
        )

        # gather input files depending on chosen source
        input_files = []
        if source_option.startswith("📁"):
            cwd = os.getcwd()
            found = [f for f in os.listdir(cwd) if f.lower().endswith((".pdf", ".docx"))]
            if found:
                st.info(f"Found {len(found)} resume file(s) in: `{cwd}`")
                # show a compact list
                with st.expander("Files detected in current folder (click to view)"):
                    for f in found:
                        st.write(f"- {f}")
                input_files = [os.path.join(cwd, f) for f in found]
            else:
                st.warning(f"No .pdf or .docx resumes found in current folder: `{cwd}`")
        else:
            uploaded_files = st.file_uploader(
                "Upload CVs (PDF, DOCX, TXT) — Max 5 MB each",
                type=["pdf", "docx", "txt"],
                accept_multiple_files=True,
            )
            if uploaded_files:
                st.info(f"{len(uploaded_files)} file(s) selected for upload")
                input_files = uploaded_files

        process_btn = st.button("▶️ Process Resumes")

    # ------------------------------
    # PROCESSING (keeps original logic but supports both uploaded files and local paths)
    # ------------------------------
    if process_btn:
        # validations
        if not input_files:
            st.warning("No resumes selected. Choose a source and select resumes.")
        elif not st.session_state.get("job_description", "").strip():
            st.warning("Please provide a Job Description before processing.")
        else:
            start_time = time.monotonic()
            job_description = st.session_state["job_description"]

            # If JD parser is LLM-based, try to parse JD first (original behavior)
            if jd_parser_type != "Rule-based":
                try:
                    jd_index = VectorStoreIndex.from_documents([Document(text=job_description)],
                                                              transformations=[Settings.node_parser])
                    jd_query_engine = jd_index.as_query_engine(llm=get_parser_llm())
                    jd_parser = JobDescriptionParser(parser_guery_engine=jd_query_engine)
                    parsed_jd = jd_parser.parse_with_llm()
                    st.write("")  # keep UI spacing
                    if "error" in parsed_jd:
                        st.warning(
                            "LLM-based parsing failed for the Job Description. Ranking will be based on original text."
                        )
                    else:
                        jd_text = ""
                        for section, content in parsed_jd.items():
                            if isinstance(content, list):
                                content_str = "\n".join(str(item) for item in content)
                                jd_text += f"\n\n{section.upper()}\n{content_str}"
                            else:
                                jd_text += f"\n\n{section.upper()}\n{str(content)}"
                        job_description = jd_text
                except Exception as e:
                    st.error("Could not initialize the Parser LLM backend for the Job Description.")
                    st.error("Ollama server not running or configured correctly.")
                    st.error(f"Details: {e}")
                    st.stop()

            valid_files = []
            skipped_files = []

            # normalize and apply size checks
            for f in input_files:
                if isinstance(f, str):  # local path
                    try:
                        size = os.path.getsize(f)
                    except Exception:
                        size = 0
                    if size > MAX_FILE_SIZE:
                        skipped_files.append((os.path.basename(f), size))
                    else:
                        valid_files.append(f)
                else:  # Streamlit uploaded file object
                    try:
                        size = f.size
                    except Exception:
                        data = f.read()
                        size = len(data)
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

            # prepare Ranker
            ranker = Ranker(chat_model=llm)

            resumes_to_process = []
            resume_debug = {}

            with st.status("Redacting PII for fairness and removing bias..."):
                for input_item in valid_files:
                    # when uploaded by user: write temp file and use path
                    if is_streamlit_uploaded_file(input_item):
                        uploaded_file = input_item
                        # write to temp file
                        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
                            tmp.write(uploaded_file.read())
                            tmp_path = tmp.name
                        st.session_state["temp_files"].append(tmp_path)
                        raw_docs = load_cv(tmp_path)
                        resume_text = "\n\n".join([d.text for d in raw_docs])
                        display_name = uploaded_file.name
                    else:
                        # input_item is a path on disk
                        file_path = input_item
                        raw_docs = load_cv(file_path)
                        resume_text = "\n\n".join([d.text for d in raw_docs])
                        display_name = os.path.basename(file_path)

                    # parse resume (rule-based or LLM-based)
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
                            st.error("Ollama server not running or configured correctly.")
                            st.error(f"Details: {e}")
                            st.stop()

                    resume_debug[display_name] = parsed_resume

                    # prepare redacted document(s) for embedding
                    if "error" in parsed_resume:
                        # fallback to raw docs for embeddings
                        redacted_document_for_embedding = raw_docs
                    else:
                        redacted_text = ""
                        for section, content in parsed_resume.items():
                            if isinstance(content, list):
                                content_str = "\n".join(str(item) for item in content)
                                redacted_text += f"\n\n{section.upper()}\n{content_str}"
                            else:
                                redacted_text += f"\n\n{section.upper()}\n{str(content)}"
                        redacted_document_for_embedding = [Document(text=redacted_text)]

                    resumes_to_process.append(
                        {
                            "display_name": display_name,
                            "resume_text": resume_text,
                            "parsed_resume": parsed_resume,
                            "redacted_document_for_embedding": redacted_document_for_embedding,
                        }
                    )

            # Embedding similarity scoring
            with st.status("Calculating similarity scores..."):
                all_redacted_docs = [r["redacted_document_for_embedding"] for r in resumes_to_process]
                embed_scores = ranker.batch_embedding_score(all_redacted_docs, job_description)
                for i, resume_data in enumerate(resumes_to_process):
                    resume_data["embed_score"] = embed_scores[i]

            # LLM qualitative scoring and hybrid score
            results_data = []
            with st.status("Identifying Strengths and Gaps..."):
                for resume_data in resumes_to_process:
                    llm_result = ranker.llm_score(resume_data["resume_text"], job_description, cosine_score=resume_data["embed_score"])

                    qualitative_score = llm_result.get("score", 0.0)
                    strengths = llm_result.get("strengths", [])
                    gaps = llm_result.get("gaps", [])
                    comments = llm_result.get("comments", [])
                    hybrid_score = Ranker.hybrid_score(resume_data["embed_score"], qualitative_score)

                    summary = resume_data["parsed_resume"].get("summary", resume_data["parsed_resume"].get("Summary", ""))
                    if isinstance(summary, list):
                        summary = " ".join(summary)

                    results_data.append(
                        {
                            "Rank": 0,
                            "CV Name": resume_data["display_name"],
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
            results_data = sorted(results_data, key=lambda x: x["Hybrid Score"], reverse=True)

            # Update ranks
            for i, row in enumerate(results_data):
                row["Rank"] = i + 1

            # store results in session
            st.session_state["results_data"] = results_data
            st.session_state["n_uploaded"] = len(valid_files)
            st.session_state["resume_debug"] = resume_debug

            end_time = time.monotonic()
            duration = end_time - start_time
            st.success(f"Processed {len(valid_files)} CVs in {duration:.2f} seconds.")

    # ------------------------------
    # RESULTS TAB (display)
    # ------------------------------
    with results_tab:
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

            # Convert before display
            df_clean = make_arrow_compatible(df)

            st.dataframe(df_clean)

            @st.cache_data
            def convert_df_to_csv(df_input):
                return df_input.to_csv(index=False).encode("utf-8")

            csv = convert_df_to_csv(df)

            st.download_button(
                label="⬇️ Download results as CSV",
                data=csv,
                file_name="ranked_resumes.csv",
                mime="text/csv",
            )

        else:
            st.info("No results yet. Upload resumes and process them (see 'Resumes' tab).")

        # ------------------------------
        # EVALUATION
        # ------------------------------
        st.markdown("---")
        st.subheader("📈 Evaluation Metrics")
        st.markdown("Provide ground truth labels for testing:")
        labels_input = st.text_input(
            "Enter comma-separated labels for each resume (1=fit, 0=not fit)",
            help="Example: 1,0,1",
        )

        if "results_data" in st.session_state and st.session_state["results_data"]:
            ranked_cvs_for_eval = [
                (row["CV Name"], "", row["Hybrid Score"], "") for row in st.session_state["results_data"]
            ]
            n_uploaded = st.session_state.get("n_uploaded", len(ranked_cvs_for_eval))

            true_labels = [int(x) for x in labels_input.split(",") if x.strip().isdigit()]

            if labels_input and len(true_labels) == 0:
                st.warning("Please enter valid labels (1 or 0).")
            elif labels_input and len(true_labels) != n_uploaded:
                st.warning(
                    f"⚠️ Number of labels ({len(true_labels)}) must match number of uploaded CVs ({n_uploaded})."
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
        st.markdown("---")
        if "resume_debug" in st.session_state:
            if st.checkbox("Show parsed resume JSON for each processed file"):
                for fname, parsed in st.session_state["resume_debug"].items():
                    with st.expander(f"Parsed JSON: {fname}"):
                        st.json(parsed)

        # ------------------------------
        # CLEANUP SECTION
        # ------------------------------
        st.markdown("---")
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

    # ------------------------------
    # End main
    # ------------------------------
    return


if __name__ == "__main__":
    # Keep your original runtime guard so Streamlit doesn't restart unnecessarily
    if runtime.exists():
        main()
    else:
        sys.argv = ["streamlit", "run", "main.py"]
        sys.exit(stcli.main())
