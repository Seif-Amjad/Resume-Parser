"""ResuMind Streamlit Demo App — Team #24 (Owner: Abdelrahman).

Run from the repository root:

    streamlit run app/streamlit_app.py

Accepts a pasted job description and uploaded resumes (.pdf, .docx, .txt) — or
built-in sample data for live presentations — and calls the single public entry
point ``resumind.screen(job_description, resumes, top_k=top_k)``.

When local trained models exist, parsed fields, predicted categories, and fit
scores run automatically on CPU (or CUDA if available). Whenever a stage is
still running a stub, the UI displays a clear status notice so demo viewers
always see which components are real.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import resumind
from app.helpers import (
    SAMPLE_JOB_DESCRIPTION,
    SAMPLE_RESUMES,
    build_export_csv,
    build_export_json,
    build_shortlist_rows,
    fit_badge_color,
    make_text_upload,
    summarize_screening,
    top_category_probabilities,
)
from resumind.classification.api import active_backend, available_backends, classify
from resumind.masking import mask_resume
from resumind.parsing.api import parse, parse_text

REPORTS_DIR = REPO_ROOT / "reports" / "classification"
FIGURES_DIR = REPORTS_DIR / "figures"
NER_MODEL_DIR = REPO_ROOT / "models" / "ner"


def _configure_page() -> None:
    st.set_page_config(
        page_title="ResuMind — Resume Screening & Classification",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def _render_sidebar() -> dict:
    st.sidebar.title("ResuMind Controls")
    st.sidebar.caption("NLP Course Project #24 · Team: saif, Ahmed, Abdelrahman")

    top_k = st.sidebar.slider("Shortlist size (Top-K)", min_value=1, max_value=25, value=5)

    ready_classifiers = available_backends()
    classifier_options = ["auto", *ready_classifiers, "stub"]
    selected_backend = st.sidebar.selectbox(
        "Category classifier backend",
        options=classifier_options,
        index=0,
        help="Defaults to the strongest locally available model (DistilBERT -> BiGRU -> TF-IDF).",
    )
    resolved_backend = active_backend(selected_backend)

    ner_ready = NER_MODEL_DIR.exists()
    use_ner = st.sidebar.checkbox(
        "Use fine-tuned NER model",
        value=ner_ready,
        disabled=not ner_ready,
        help=(
            "Enables Ahmed's DistilBERT NER model to extract Name, Companies, Roles, "
            "Colleges, Degrees, and Locations."
            if ner_ready
            else "models/ner/ not found locally; using regex rules + skills dictionary."
        ),
    )

    use_samples = st.sidebar.button("Load sample JD & 3 resumes", use_container_width=True)

    st.sidebar.divider()
    st.sidebar.subheader("Active Components")
    st.sidebar.markdown(
        f"- **Classifier:** `{resolved_backend}`"
        + (" *(real)*" if resolved_backend != "stub" else " *(stub)*")
    )
    st.sidebar.markdown(
        f"- **NER parser:** `{'distilbert-ner' if use_ner else 'rules + skills dict'}`"
    )
    st.sidebar.markdown(
        "- **Bias masking:** enabled before scoring (`resumind/masking.py`)"
    )

    return {
        "top_k": top_k,
        "classifier_backend": selected_backend,
        "resolved_backend": resolved_backend,
        "use_ner": use_ner,
        "load_samples": use_samples,
    }


def _screen_with_options(
    job_description: str,
    inputs: list,
    *,
    top_k: int,
    use_ner: bool,
    classifier_backend: str,
):
    """Parse with optional NER, call ``resumind.screen()``, and apply backend override."""
    if use_ner:
        parsed_resumes = [
            parse_text(item, use_ner=True) if isinstance(item, str) else parse(item, use_ner=True)
            for item in inputs
        ]
        result = resumind.screen(job_description, parsed_resumes, top_k=top_k)
    else:
        result = resumind.screen(job_description, inputs, top_k=top_k)

    # Allow interactive comparison between DistilBERT, BiGRU, and TF-IDF without
    # modifying saif's pipeline.py signature.
    if classifier_backend != "auto":
        for candidate in result.candidates:
            if candidate.parsed is not None:
                candidate.category = classify(
                    candidate.parsed.raw_text,
                    backend=classifier_backend,
                )
    return result


def _render_candidate_detail(candidate) -> None:
    parsed = candidate.parsed
    color = fit_badge_color(candidate.fit_label)

    st.markdown(
        f"### #{candidate.rank} · `{candidate.resume_id}` "
        f"<span style='background:{color};color:white;padding:2px 10px;"
        f"border-radius:12px;font-size:0.82rem;margin-left:8px;'>"
        f"{candidate.fit_label}</span>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1.2, 1.0, 1.0])
    with col1:
        st.metric("Overall Score", f"{candidate.score:.3f}")
        if candidate.component_scores:
            st.caption("Score breakdown")
            st.bar_chart(pd.DataFrame({"Score": candidate.component_scores}))
    with col2:
        if candidate.category is not None:
            st.metric(
                "Predicted Category",
                candidate.category.label,
                f"{candidate.category.confidence:.1%} confidence",
            )
            top_probs = top_category_probabilities(candidate.category, limit=5)
            if top_probs:
                prob_df = pd.DataFrame(
                    {"Probability": [p for _, p in top_probs]},
                    index=[lbl for lbl, _ in top_probs],
                )
                st.bar_chart(prob_df)
        if candidate.fit_probabilities:
            st.caption("Fit probabilities")
            st.bar_chart(pd.DataFrame({"Probability": candidate.fit_probabilities}))

    with col3:
        st.markdown("**Skills vs Job Description**")
        if candidate.matched_skills:
            st.success("Matched: " + ", ".join(candidate.matched_skills))
        if candidate.missing_skills:
            st.warning("Missing: " + ", ".join(candidate.missing_skills))
        if not candidate.matched_skills and not candidate.missing_skills:
            st.info(
                "Detailed matched/missing skills appear once the full ranker "
                "populates `CandidateResult.matched_skills`."
            )

    if parsed is not None:
        st.markdown("**Extracted Structured Fields**")
        left, right = st.columns(2)
        with left:
            st.write(f"- **Name:** {parsed.name or '—'}")
            st.write(f"- **Email:** {parsed.email or '—'}")
            st.write(f"- **Phone:** {parsed.phone or '—'}")
            st.write(f"- **Location:** {parsed.location or '—'}")
            st.write(f"- **Years experience:** {parsed.years_experience if parsed.years_experience is not None else '—'}")
            st.write(f"- **Graduation years:** {', '.join(map(str, parsed.graduation_years)) or '—'}")
        with right:
            st.write(f"- **Skills ({len(parsed.skills)}):** {', '.join(parsed.skills[:20]) or '—'}")
            st.write(f"- **Degrees:** {', '.join(parsed.degrees) or '—'}")
            st.write(f"- **Colleges:** {', '.join(parsed.colleges) or '—'}")
            st.write(f"- **Companies:** {', '.join(parsed.companies) or '—'}")
            st.write(f"- **Designations:** {', '.join(parsed.designations) or '—'}")
            st.write(f"- **Links:** {', '.join(parsed.links) or '—'}")

        st.caption(
            "Personal details above are shown strictly for recruiter review after "
            "bias masking hid them from candidate scoring."
        )
        view_mode = st.radio(
            "Text preview",
            ["Masked text (fed to scorer)", "Cleaned raw text"],
            horizontal=True,
            key=f"preview_{candidate.resume_id}_{candidate.rank}",
        )
        preview = mask_resume(parsed) if view_mode.startswith("Masked") else parsed.raw_text
        st.text_area(
            "Resume text",
            value=preview[:4000],
            height=200,
            disabled=True,
            key=f"textarea_{candidate.resume_id}_{candidate.rank}",
            label_visibility="collapsed",
        )


def _render_benchmarks_tab() -> None:
    st.subheader("Classification Benchmarks & EDA")
    table_csv = REPORTS_DIR / "comparison_table.csv"
    if table_csv.exists():
        st.dataframe(pd.read_csv(table_csv), use_container_width=True, hide_index=True)
    else:
        st.info("Run `python scripts/eval_classification.py --include-test` to populate metrics.")

    summary_path = REPORTS_DIR / "evaluation_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        st.caption(
            f"Evaluated at {summary.get('evaluated_at', '—')} · "
            f"Models: {', '.join(summary.get('models_evaluated', []))} · "
            f"Test split evaluated: `{summary.get('test_evaluated', False)}`"
        )

    figure_groups = [
        (
            "EDA",
            [
                ("eda_category_distribution.png", "Category distribution across 80/10/10 splits"),
                ("eda_text_length_distribution.png", "Word & WordPiece token lengths vs 510-token window"),
                ("eda_split_balance.png", "Stratified split balance check"),
            ],
        ),
        (
            "Model Comparison",
            [
                ("model_comparison.png", "Accuracy / Macro-F1 / Weighted-F1 comparison"),
                ("per_class_f1_comparison.png", "Per-category F1 comparison"),
            ],
        ),
        (
            "Confusion Matrices (Held-out Test Split)",
            [
                ("cm_tfidf_logreg_test.png", "TF-IDF + LogReg"),
                ("cm_bigru_category_test.png", "BiGRU (2-layer)"),
                ("cm_distilbert_category_test.png", "DistilBERT (chunked)"),
            ],
        ),
    ]
    for title, items in figure_groups:
        existing = [(FIGURES_DIR / name, caption) for name, caption in items if (FIGURES_DIR / name).exists()]
        if not existing:
            continue
        st.markdown(f"#### {title}")
        cols = st.columns(min(2, len(existing)))
        for idx, (img_path, caption) in enumerate(existing):
            with cols[idx % len(cols)]:
                st.image(str(img_path), caption=caption, use_container_width=True)


def main() -> None:
    _configure_page()
    cfg = _render_sidebar()

    st.title("ResuMind — Unbiased Resume Screening & Classification")
    st.markdown(
        "Upload candidate resumes (`.pdf`, `.docx`, `.txt`), paste a job description, "
        "and inspect **bias-masked rankings**, **predicted job categories**, **parsed fields**, "
        "and **CSV/JSON exports**."
    )

    if cfg["load_samples"]:
        st.session_state["jd_text"] = SAMPLE_JOB_DESCRIPTION
        st.session_state["use_sample_resumes"] = True

    tab_screen, tab_bench = st.tabs(["Screen & Rank Candidates", "Model Benchmarks & EDA"])

    with tab_screen:
        jd_col, up_col = st.columns([1.3, 1.0])
        with jd_col:
            job_description = st.text_area(
                "Job Description",
                value=st.session_state.get("jd_text", ""),
                height=240,
                placeholder="Paste the vacancy description, required skills, and experience...",
                key="jd_text",
            )
        with up_col:
            uploaded_files = st.file_uploader(
                "Upload Resumes (PDF, DOCX, or TXT)",
                type=["pdf", "docx", "txt"],
                accept_multiple_files=True,
            )
            pasted_resume = st.text_area(
                "Or paste a plain-text resume (optional)",
                height=115,
                placeholder="Paste one extra resume here...",
            )
            if st.session_state.get("use_sample_resumes"):
                st.info(
                    f"Loaded {len(SAMPLE_RESUMES)} built-in sample resumes: "
                    + ", ".join(SAMPLE_RESUMES.keys())
                )
                if st.button("Clear sample resumes"):
                    st.session_state["use_sample_resumes"] = False
                    st.rerun()

        if st.button("Screen & Rank Candidates", type="primary", use_container_width=True):
            resume_inputs: list = list(uploaded_files or [])
            if pasted_resume and pasted_resume.strip():
                resume_inputs.append(make_text_upload("pasted_resume.txt", pasted_resume.strip()))
            if st.session_state.get("use_sample_resumes") and not resume_inputs:
                resume_inputs = [
                    make_text_upload(name, text) for name, text in SAMPLE_RESUMES.items()
                ]

            if not job_description.strip():
                st.error("Please paste a job description first.")
            elif not resume_inputs:
                st.error("Upload at least one resume, paste text, or click 'Load sample JD & 3 resumes'.")
            else:
                with st.spinner("Parsing, classifying, bias-masking, and ranking..."):
                    t0 = time.perf_counter()
                    result = _screen_with_options(
                        job_description,
                        resume_inputs,
                        top_k=cfg["top_k"],
                        use_ner=cfg["use_ner"],
                        classifier_backend=cfg["classifier_backend"],
                    )
                    elapsed = time.perf_counter() - t0
                st.session_state["last_result"] = result
                st.session_state["last_elapsed"] = elapsed

        result = st.session_state.get("last_result")
        if result is not None:
            summary = summarize_screening(result, st.session_state.get("last_elapsed"))
            st.divider()

            if summary["screen_is_stub"]:
                st.warning(
                    "Note: `resumind.screen()` is currently using the **lexical stub scorer** "
                    "from `resumind/pipeline.py` (saif's integration PR replaces it with "
                    "SBERT + cross-encoder + skills + experience). Classification and parsing "
                    "run live as configured in the sidebar."
                )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Candidates", summary["total_candidates"])
            k2.metric("Shortlist (Top-K)", summary["shortlist_size"])
            k3.metric("Good Fit", summary["good_fit"])
            k4.metric("Potential Fit", summary["potential_fit"])
            speed_label = (
                f"{summary['resumes_per_second']:.2f} cv/s"
                if summary["resumes_per_second"] is not None
                else "—"
            )
            k5.metric("Throughput", speed_label)

            st.subheader("Ranked Shortlist")
            shortlist_rows = build_shortlist_rows(result, shortlist_only=True)
            display_cols = [
                "rank",
                "resume_id",
                "score",
                "fit_label",
                "category",
                "category_confidence",
                "matched_skills_count",
                "missing_skills_count",
                "years_experience",
            ]
            st.dataframe(
                pd.DataFrame(shortlist_rows)[display_cols],
                use_container_width=True,
                hide_index=True,
            )

            e1, e2, e3 = st.columns(3)
            with e1:
                st.download_button(
                    "Download Shortlist CSV",
                    data=build_export_csv(result.shortlist),
                    file_name="resumind_shortlist.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with e2:
                st.download_button(
                    "Download All Candidates CSV",
                    data=build_export_csv(result.candidates),
                    file_name="resumind_all_candidates.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with e3:
                st.download_button(
                    "Download Full JSON",
                    data=build_export_json(result),
                    file_name="resumind_results.json",
                    mime="application/json",
                    use_container_width=True,
                )

            st.subheader("Candidate Details")
            for candidate in result.candidates:
                with st.expander(
                    f"#{candidate.rank} {candidate.resume_id} — "
                    f"{candidate.score:.3f} ({candidate.fit_label}) · "
                    f"{candidate.category.label if candidate.category else 'Unknown'}",
                    expanded=(candidate.rank == 1),
                ):
                    _render_candidate_detail(candidate)

    with tab_bench:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()
