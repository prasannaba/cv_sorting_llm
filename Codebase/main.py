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

import io
import os
import sys
import time
from datetime import datetime
from typing import List

# --- App configuration ---
APP_VERSION = "1.5.1"
MAX_COLUMN_WIDTH = 75

import pandas as pd
import json
import requests
import streamlit as st
from openpyxl.styles import Alignment
from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from streamlit import runtime
from streamlit.web import cli as stcli

from evaluation import analyze_performance, evaluate_ranking
from file_loader import load_cv
from parser import CVParser, JobDescriptionParser
from ranker import Ranker


def check_ollama_status(base_url: str = "http://localhost:11434"):
    """Check if the Ollama server is running."""
    try:
        response = requests.get(base_url)
        response.raise_for_status()
        return True
    except (requests.exceptions.RequestException, ConnectionError):
        return False


# ------------------------------
# CACHED MODELS / LLMS
# ------------------------------
@st.cache_resource
def get_embeddings_model():
    """Load and cache the embeddings model."""
    return HuggingFaceEmbedding(model_name="sentence-transformers/all-mpnet-base-v2")


@st.cache_resource
def get_llm(model: str, base_url: str):
    """Load and cache the LlamaIndex Ollama LLM."""
    llm = Ollama(
        model=model, request_timeout=300.0, temperature=0.1, seed=42, base_url=base_url, json_mode=True
    )
    llm.system_prompt = (
        "You are a helpful HR assistant designed to analyze job description and CVs (Curriculum Vitae)."
        "Compare job description with the CV. Rank the CVs. Provide Strengths and Skill Gaps."
    )
    return llm


@st.cache_resource
def get_parser_llm(base_url: str):
    """Load and cache the LlamaIndex Ollama LLM for parsing."""
    llm = Ollama(
        model="gemma3:1b-it-qat", request_timeout=300.0, temperature=0.1, seed=42, base_url=base_url, json_mode=True
    )
    llm.system_prompt = (
        "You are a structured job description and CVs parser."
        "You will create structured output from the job description and CV files"
    )
    return llm


def make_arrow_compatible(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a dataframe is Arrow-compatible for Streamlit new UI.
    Converts list/dict cells into JSON strings.
    """

    def safe_convert(x):
        if isinstance(x, (list, dict)):
            return json.dumps(x, ensure_ascii=False)
        return x

    # element-wise conversion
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
    """Main function to run the Streamlit application (single page layout)."""
    # Page config
    st.set_page_config(page_title="CV Sorting using LLMs", layout="wide")
    st.title("📄 CV Sorting using LLMs App")

    # Check if Ollama is running
    if not check_ollama_status(st.session_state.get("ollama_base_url", "http://localhost:11434")):
        st.error("The Ollama server is not running. Please start the Ollama server and refresh the page.")
        st.stop()

    # ------------------------------
    # MODEL CONFIGURATION
    # ------------------------------
    embed_model = get_embeddings_model()

    models = [
        "mistral:7b",
        "llama3:8b",
    ]
    try:
        default_index = models.index("llama3:8b")
    except ValueError:
        default_index = 0

    with st.container():
        col_a, col_b, col_c, col_d = st.columns([3, 3, 3, 1])
        with col_a:
            selected_model = st.selectbox(
                "LLM for Ranking",
                models,
                index=default_index,
                help="Choose Ollama model",
                key="ui_selected_model",
            )
        with col_b:
            cv_parser_type = st.selectbox(
                "CV Parser",
                ["Rule-based", "LLM-based (gemma3:1b-it-qat)"],
                index=0,
                help="Choose parser used for CV parsing",
                key="ui_cv_parser_type",
            )
        with col_c:
            jd_parser_type = st.selectbox(
                "Job Description Parser",
                ["Rule-based", "LLM-based (gemma3:1b-it-qat)"],
                index=0,
                help="Choose parser used for JD parsing",
                key="ui_jd_parser_type",
            )
        with col_d:
            st.write("")

    with st.expander("⚙️ Advanced Settings"):
        st.session_state["ollama_base_url"] = st.text_input(
            "Ollama Base URL",
            value=st.session_state.get("ollama_base_url", "http://localhost:11434"),
            help="The base URL of the Ollama server.",
            key="ui_ollama_base_url",
        )
        st.session_state["hybrid_alpha"] = st.slider(
            "Hybrid Score Alpha (weight for Similarity Score)",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.get("hybrid_alpha", 0.6),
            step=0.05,
            help="Determines the weight of the Similarity Score in the final Hybrid Score. `alpha * similarity + (1 - alpha) * qualitative`",
            key="ui_hybrid_alpha",
        )

    # Initialize the ranking LLM (Ollama)
    try:
        llm = get_llm(selected_model, st.session_state["ollama_base_url"])
    except Exception as e:
        st.error("Could not initialize the Ollama backend for ranking.")
        st.error("Please ensure the Ollama server is running and correctly configured.")
        st.error(f"Details: {e}")
        st.stop()

    # LlamaIndex settings
    Settings.llm = llm
    Settings.embed_model = embed_model
    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

    # ------------------------------
    # SESSION STATE INIT
    # ------------------------------
    if "job_description" not in st.session_state:
        st.session_state["job_description"] = ""

    if "results_data" not in st.session_state:
        st.session_state["results_data"] = []
    if "cv_debug" not in st.session_state:
        st.session_state["cv_debug"] = {}
    if "n_uploaded" not in st.session_state:
        st.session_state["n_uploaded"] = 0
    # upload/reset counters so clearing truly resets file_uploader
    if "jd_reset_counter" not in st.session_state:
        st.session_state["jd_reset_counter"] = 0
    if "cv_reset_counter" not in st.session_state:
        st.session_state["cv_reset_counter"] = 0
    if "selected_cvs" not in st.session_state:
        st.session_state["selected_cvs"] = None
    if "jd_file_uploaded" not in st.session_state:
        st.session_state["jd_file_uploaded"] = False
    if "ollama_base_url" not in st.session_state:
        st.session_state["ollama_base_url"] = "http://localhost:11434"
    if "hybrid_alpha" not in st.session_state:
        st.session_state["hybrid_alpha"] = 0.6

    MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB

    # ------------------------------
    # SECTION: JOB DESCRIPTION (top)
    # ------------------------------
    st.header("📑 Job Description")

    jd_col_left, jd_col_right = st.columns([3, 1])
    with jd_col_left:
        # Option to use default file or upload
        jd_source_option = st.radio(
            "Job Description Source",
            ["📁 Use Default Folder (./)", "📤 Upload File"],
            index=0,
            horizontal=True,
            key="ui_jd_source_option",
        )

        # Load from default path if chosen
        if jd_source_option.startswith("📁"):
            jd_path = os.path.join(os.getcwd(), "job_description.txt")
            if os.path.exists(jd_path):
                try:
                    with open(jd_path, "r", encoding="utf-8") as f:
                        st.session_state["job_description"] = f.read()
                    st.info("Loaded default job description.")
                except Exception as e:
                    st.warning(f"Failed to read job_description.txt: {e}")
                    st.session_state["job_description"] = ""
            else:
                st.warning(f"No job_description.txt found in current folder: `{os.getcwd()}`")
                # keep existing session value if present (user may have typed)
        else:
            # Inline uploader with a unique key (resets if jd_reset_counter increments)
            jd_file = st.file_uploader(
                "Upload Job Description (TXT)",
                type=["txt"],
                accept_multiple_files=False,
                key=f"jd_file_uploader_{st.session_state['jd_reset_counter']}",
            )
            if jd_file is not None:
                try:
                    st.session_state["job_description"] = jd_file.read().decode("utf-8")
                    st.session_state["jd_file_uploaded"] = True
                    st.success(f"Uploaded job description: {jd_file.name}")
                except Exception as e:
                    st.error(f"Failed to process uploaded JD: {e}")

        # Job description text area (bind to session state)
        st.session_state["job_description"] = st.text_area(
            "Job Description (editable)",
            height=220,
            value=st.session_state.get("job_description", ""),
            # key="ui_job_description_text",
        )

    with jd_col_right:
        # Save / Clear JD actions
        if st.button("💾 Save JD to Current Directory", key="ui_save_jd_btn"):
            if st.session_state["job_description"].strip():
                try:
                    with open("saved_job_description.txt", "w", encoding="utf-8") as f:
                        f.write(st.session_state["job_description"])
                    st.success("Job Description saved to saved_job_description.txt")
                except Exception as e:
                    st.error(f"Failed to save JD: {e}")
            else:
                st.warning("Job Description is empty — nothing to save.")

        if st.button("🗑️ Clear Uploaded JD", key="ui_clear_jd_btn",
                     help="This works only for uploaded file, to clear JD from default folder, select option Upload File"):
            st.session_state["job_description"] = ""
            st.session_state["jd_reset_counter"] += 1
            st.session_state["jd_file_uploaded"] = False
            # no full rerun; keep user in same page
            st.rerun()

    st.markdown("---")

    # ------------------------------
    # SECTION: CVs Upload & Options
    # ------------------------------
    st.header("📂 CVs — Upload & Options")

    cvs_col_left, cvs_col_right = st.columns([3, 1])
    with cvs_col_left:
        source_option = st.radio(
            "Select CV Source",
            ["📁 Use Default Folder (./)", "📤 Upload Files"],
            index=0,
            horizontal=True,
            key="ui_cv_source_option",
        )

        input_files = []
        if source_option.startswith("📁"):
            cwd = os.getcwd()
            found = [f for f in os.listdir(cwd) if f.lower().endswith((".pdf", ".docx"))]
            if found:
                st.info(f"Found {len(found)} CV file(s) in the default folder.")
                with st.expander("Files detected in current folder (click to view)"):
                    for f in found:
                        st.write(f"- {f}")
                input_files = [os.path.join(cwd, f) for f in found]
            else:
                st.warning(f"No .pdf/.docx/.txt CVs found in current folder: `{cwd}`")
        else:
            uploaded_files = st.file_uploader(
                "Upload CVs (PDF, DOCX, TXT) — Max 5 MB each",
                type=["pdf", "docx", "txt"],
                accept_multiple_files=True,
                key=f"cv_file_uploader_{st.session_state['cv_reset_counter']}",
            )
            if uploaded_files:
                st.session_state["selected_cvs"] = uploaded_files
                st.success(f"{len(uploaded_files)} file(s) selected for upload")

            # If user previously selected CVs in session, use them
            if st.session_state.get("selected_cvs"):
                input_files = st.session_state["selected_cvs"]

        st.markdown("**Processing options**")
        max_cvs_to_process = st.number_input(
            "Max CVs to process (0 = all)", min_value=0, step=1, value=0, key="ui_max_cvs"
        )
    with cvs_col_right:
        # Quick actions: reset uploader / preview
        if st.button("🔁 Reset CV Uploader", key="ui_reset_cv_uploader"):
            st.session_state["cv_reset_counter"] += 1
            st.session_state["selected_cvs"] = None
            st.rerun()

    # Process CVs button
    process_btn = st.button("▶️ Process CVs", key="ui_process_cvs_btn")

    # ------------------------------
    # PROCESSING
    # ------------------------------
    if process_btn:
        # Validate inputs
        if not input_files:
            st.warning("No CVs selected. Choose a source and select CVs.")
        elif not st.session_state.get("job_description", "").strip():
            st.warning("Please provide a Job Description before processing.")
        else:
            st.markdown("---")
            with st.container():
                st.info(f"""
                **Processing with the following configuration:**
                - **Ranking LLM:** `{selected_model}`
                - **CV Parser:** `{cv_parser_type}`
                - **Job Description Parser:** `{jd_parser_type}`
                """)
            st.markdown("---")

            start_time = time.monotonic()
            job_description = st.session_state["job_description"]

            # If the JD parser is LLM-based, parse the job description first
            if jd_parser_type != "Rule-based":
                with st.status("Parsing Job Description with LLM..."):
                    try:
                        jd_index = VectorStoreIndex.from_documents([Document(text=job_description)],
                                                                   transformations=[Settings.node_parser])
                        jd_query_engine = jd_index.as_query_engine(
                            llm=get_parser_llm(st.session_state["ollama_base_url"]))
                        jd_parser = JobDescriptionParser(parser_guery_engine=jd_query_engine)
                        parsed_jd = jd_parser.parse_with_llm()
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

            # Normalize and apply size checks to the input files
            valid_files = []
            skipped_files = []

            # If max_cvs_to_process > 0, cap the list
            if max_cvs_to_process and max_cvs_to_process > 0:
                # if input_files are streamlit UploadedFile objects, take slice after conversion
                input_slice = input_files[:max_cvs_to_process]
            else:
                input_slice = input_files

            for f in input_slice:
                if isinstance(f, str):  # local path
                    try:
                        size = os.path.getsize(f)
                    except ValueError:
                        size = 0
                    if size > MAX_FILE_SIZE:
                        skipped_files.append((os.path.basename(f), size))
                    else:
                        valid_files.append(f)
                else:  # Streamlit uploaded file object
                    try:
                        size = f.size
                    except ValueError:
                        # read to calculate size, then rewind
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
                        st.write(f"{name} — {round(size / 1024 / 1024, 2)} MB (skipped)")

            if not valid_files:
                st.error("No valid files to process after applying the 5 MB limit.")
                st.stop()

            # Initialize ranker
            ranker = Ranker(llm_model=llm)

            cvs_to_process: List[dict] = []
            cv_debug = {}

            # Redact PII and parse
            progress_bar_parsing = st.progress(0, text="Parsing CVs...")
            for i, input_item in enumerate(valid_files):
                # If uploaded file, write to tmp file first
                if is_streamlit_uploaded_file(input_item):
                    uploaded_file = input_item
                    raw_docs = load_cv(uploaded_file.read(), uploaded_file.name)
                    cv_text = "\n\n".join([d.text for d in raw_docs])
                    display_name = uploaded_file.name
                else:
                    file_path = input_item
                    with open(file_path, "rb") as f:
                        raw_docs = load_cv(f.read(), os.path.basename(file_path))
                    cv_text = "\n\n".join([d.text for d in raw_docs])
                    display_name = os.path.basename(file_path)

                progress = (i + 1) / len(valid_files)
                progress_bar_parsing.progress(progress, text=f"Parsing {display_name} ({i + 1}/{len(valid_files)})...")

                # Parse CV
                if cv_parser_type == "Rule-based":
                    cv_parser = CVParser()
                    parsed_cv = cv_parser.parse_with_rules(cv_text)
                else:
                    try:
                        index = VectorStoreIndex.from_documents([Document(text=cv_text)],
                                                                transformations=[Settings.node_parser])
                        query_engine = index.as_query_engine(llm=get_parser_llm(st.session_state["ollama_base_url"]))
                        cv_parser = CVParser(parser_guery_engine=query_engine)
                        parsed_cv = cv_parser.parse_with_llm()
                    except Exception as e:
                        st.error("Could not initialize the Parser LLM backend.")
                        st.error("Ollama server not running or configured correctly.")
                        st.error(f"Details: {e}")
                        st.stop()

                cv_debug[display_name] = parsed_cv

                # Prepare redacted docs for embedding
                if "error" in parsed_cv:
                    redacted_document_for_embedding = raw_docs
                else:
                    redacted_text = ""
                    for section, content in parsed_cv.items():
                        if isinstance(content, list):
                            content_str = "\n".join(str(item) for item in content)
                            redacted_text += f"\n\n{section.upper()}\n{content_str}"
                        else:
                            redacted_text += f"\n\n{section.upper()}\n{str(content)}"
                    redacted_document_for_embedding = [Document(text=redacted_text)]

                cvs_to_process.append(
                    {
                        "display_name": display_name,
                        "cv_text": cv_text,
                        "parsed_cv": parsed_cv,
                        "redacted_document_for_embedding": redacted_document_for_embedding,
                    }
                )

            # Embedding similarity
            with st.status("Calculating similarity scores..."):
                all_redacted_docs = [r["redacted_document_for_embedding"] for r in cvs_to_process]
                similarity_scores = ranker.batch_embedding_score(all_redacted_docs, job_description)
                for i, cv_data in enumerate(cvs_to_process):
                    cv_data["similarity_score"] = similarity_scores[i]

            # LLM qualitative scores + hybrid
            results_data = []
            progress_bar = st.progress(0, text="Identifying Strengths and Gaps for CVs...")
            for i, cv_data in enumerate(cvs_to_process):
                progress = (i + 1) / len(cvs_to_process)
                progress_bar.progress(progress,
                                      text=f"Identifying Strengths and Gaps for {cv_data['display_name']} ({i + 1}/{len(cvs_to_process)})..."
                                      )
                llm_result = ranker.llm_score(cv_data["cv_text"], job_description)

                qualitative_score = llm_result.get("score", 0.0)
                # in worst case if llm returns a non-float value, try to convert it to float and on exception set it to similarity_score
                try:
                    qualitative_score = float(qualitative_score)
                except ValueError:
                    qualitative_score = cv_data["similarity_score"]
                strengths = llm_result.get("strengths", [])
                gaps = llm_result.get("gaps", [])
                comments = llm_result.get("comments", [])
                if isinstance(comments, list):
                    comments = "\n".join(comments)
                hybrid_score = Ranker.hybrid_score(cv_data["similarity_score"], qualitative_score,
                                                   alpha=st.session_state["hybrid_alpha"])

                summary = cv_data["parsed_cv"].get("summary", cv_data["parsed_cv"].get("Summary", ""))
                if isinstance(summary, list):
                    summary = " ".join(summary)

                results_data.append(
                    {
                        "Rank": 0,
                        "CV Name": cv_data["display_name"],
                        "Similarity Score": cv_data["similarity_score"],
                        "Qualitative Score": qualitative_score,
                        "Hybrid Score": hybrid_score,
                        "Strengths": "\n".join([s.lstrip('- ') for s in strengths]),
                        "Gaps": "\n".join([g.lstrip('- ') for g in gaps]),
                        "Comments": comments,
                        "Parsed CV (Summary)": summary,
                    }
                )

            # Sort and assign ranks
            results_data = sorted(results_data, key=lambda x: x["Hybrid Score"], reverse=True)
            for i, row in enumerate(results_data):
                row["Rank"] = i + 1

            # Save to session
            st.session_state["results_data"] = results_data
            st.session_state["n_uploaded"] = len(valid_files)
            st.session_state["cv_debug"] = cv_debug

            duration = time.monotonic() - start_time
            st.success(f"Processed {len(valid_files)} CVs in {duration:.2f} seconds.")

    st.markdown("---")

    # ------------------------------
    # SECTION: RESULTS & EVALUATION
    # ------------------------------
    st.header("📊 Results & Evaluation")

    if st.session_state.get("results_data"):
        df = pd.DataFrame(st.session_state["results_data"])

        column_order = [
            "Rank",
            "CV Name",
            "Similarity Score",
            "Qualitative Score",
            "Hybrid Score",
            "Strengths",
            "Gaps",
            "Comments",
            "Parsed CV (Summary)",
        ]
        column_order = [c for c in column_order if c in df.columns]
        df = df[column_order]

        df_clean = make_arrow_compatible(df)
        st.dataframe(df_clean, row_height=100)
        st.info(
            """**How Scores Are Calculated:**

            - **Similarity Score:** This is a technical match score based on how well the CV's content aligns with the job description, calculated using sentence-transformer embeddings.
            
            - **Qualitative Score:** This score is generated by the selected LLM, which assesses the candidate's strengths, gaps, and overall fit based on the CV and job description.

            - **Hybrid Score:** This is a weighted average of the Similarity and Qualitative scores, providing a balanced final ranking. 
                                It is controlled by alpha value, by default it is set to 0.6, giving 60% weight to the Similarity Score and 40% to the Qualitative Score. 
                                Users can configure it in Advanced Settings.
            """
        )
        st.info(
            """**Disclaimer:** The scores and the accompanying textual analysis are generated by the selected Large Language Model to provide a qualitative assessment.
            They are influenced by quality of the parser outputs for CVs, job description, embeddings, choosen LLM, parameters of LLM, like temperature and prompt. Models like Llama3:8b and Mistral:7b do better analysis than smaller models with 1-2B parameters.
            This report is intended to be a supportive tool. I encourage recruiters to exercise their professional expertise and conduct thorough due diligence before making any final decisions.
            """
        )

        # --- Download handlers ---
        @st.cache_data
        def convert_df_to_csv(df_input):
            return df_input.to_csv(index=False).encode("utf-8")

        @st.cache_data
        def convert_df_to_excel(df_input):
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine="openpyxl") as writer:  # type: ignore[arg-type]
                # Preprocess 'Strengths' and 'Gaps' columns for bullet points
                df_processed = df_input.copy()
                for col in ["Strengths", "Gaps"]:
                    if col in df_processed.columns:
                        df_processed[col] = df_processed[col].apply(
                            lambda x: "\n".join(
                                [f"• {item.strip()}" for item in x.split('\n') if item.strip()]) if isinstance(x,
                                                                                                               str) and x.strip() else x
                        )

                df_processed.to_excel(writer, index=False, sheet_name="Ranked CVs")

                worksheet = writer.sheets["Ranked CVs"]

                # Autofit columns and set wrap text for specific columns
                for i, col in enumerate(df_processed.columns):
                    max_length = 0
                    for row_idx in range(1, len(df_processed) + 2):  # +1 for header, +1 for 0-indexed
                        cell_value = worksheet.cell(row=row_idx, column=i + 1).value
                        if cell_value:
                            try:
                                # Consider only the first line for max_length to avoid excessively wide columns due to wrapped text
                                first_line_length = len(str(cell_value).split('\n')[0])
                                if first_line_length > max_length:
                                    max_length = first_line_length
                            except ValueError:
                                pass

                    adjusted_width = min(max_length + 2, MAX_COLUMN_WIDTH)
                    worksheet.column_dimensions[
                        worksheet.cell(row=1, column=i + 1).column_letter].width = adjusted_width

                    # Enable wrap text for 'Strengths' and 'Gaps'
                    if col in ["Strengths", "Gaps", "Comments", "Parsed CV (Summary)"]:
                        for row_idx in range(1, len(df_processed) + 2):
                            worksheet.cell(row=row_idx, column=i + 1).alignment = Alignment(wrap_text=True)
            return output.getvalue()

        @st.cache_data
        def convert_df_to_html(df_input):
            report_title = f"<h1>CV Ranking Report - v{APP_VERSION}</h1>"
            html = df_input.to_html(index=False, escape=False)
            return f"{report_title}\n{html}".encode("utf-8")

        csv_data = convert_df_to_csv(df)
        excel_data = convert_df_to_excel(df)
        html_data = convert_df_to_html(df)

        suffix_file_name = str(selected_model).replace(":", "_")
        suffix_date_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base_filename = f"ranked_CVs_{suffix_file_name}_{suffix_date_time}"

        st.subheader("⬇️ Download Report")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.download_button(
                label="Download as CSV",
                data=csv_data,
                file_name=f"{base_filename}.csv",
                mime="text/csv",
                key="ui_download_csv",
            )
        with col2:
            st.download_button(
                label="Download as Excel",
                data=excel_data,
                file_name=f"{base_filename}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="ui_download_excel",
            )
        with col3:
            st.download_button(
                label="Download as HTML",
                data=html_data,
                file_name=f"{base_filename}.html",
                mime="text/html",
                key="ui_download_html",
            )
    else:
        st.info("No results yet. Upload CVs and click ▶️ Process CVs.")

    st.markdown("---")
    st.subheader("📈 Evaluation Metrics")
    st.markdown("Provide ground truth labels for testing:")

    labels_input = st.text_input(
        "Enter comma-separated labels for each CV (1=fit, 0=not fit)",
        help="Example: 1,0,1",
        key="ui_labels_input",
    )

    if st.session_state.get("results_data"):
        ranked_cvs_for_eval = [
            (row["CV Name"], "", row["Hybrid Score"], "") for row in st.session_state["results_data"]
        ]
        n_uploaded = st.session_state.get("n_uploaded", len(ranked_cvs_for_eval))
        true_labels = [int(x) for x in labels_input.split(",") if x.strip().isdigit()] if labels_input else []

        if labels_input and len(true_labels) == 0:
            st.warning("Please enter valid labels (1 or 0).")
        elif labels_input and len(true_labels) != n_uploaded:
            st.warning(
                f"⚠️ Number of labels ({len(true_labels)}) must match number of uploaded CVs ({n_uploaded})."
            )
        elif len(true_labels) == n_uploaded and n_uploaded > 0:
            metrics = evaluate_ranking(ranked_cvs_for_eval, true_labels)
            st.json(metrics)
            analysis = analyze_performance(metrics)
            st.markdown(analysis)
    elif labels_input:
        st.info("Upload CVs and click ▶️ Process CVs first.")

    st.markdown("---")

    # -----------------------------------------------
    # CV DETAILS (Structured CV Information)
    # -----------------------------------------------
    st.header("🔧 CV Details")

    if st.checkbox("Show parsed CV JSON for each processed file", key="ui_show_parsed_json"):
        for fname, parsed in st.session_state.get("cv_debug", {}).items():
            with st.expander(f"Parsed JSON: {fname}"):
                st.json(parsed)

    st.markdown("---")

    # ------------------------------
    # End main
    # ------------------------------
    return


if __name__ == "__main__":
    if runtime.exists():
        main()
    else:
        # Set max upload size to 5MB
        sys.argv = ["streamlit", "run", "main.py", "--server.maxUploadSize", "5"]
        sys.exit(stcli.main())
