import streamlit as st
from pathlib import Path
import pandas as pd
from views.session_state import initialize_dataset


def render():
    st.title("CleanIQ")
    st.subheader("Smarter Data. Better Predictions.")
    st.write("Performance-driven automated data cleaning for machine learning experiments.")
    c1, c2, c3 = st.columns(3)
    df = st.session_state.get("df")
    with c1:
        st.markdown(f'<div class="metric-card"><h3>{df.shape[0]:,}</h3><p>Dataset rows</p></div>' if df is not None else '<div class="metric-card"><h3>—</h3><p>Dataset rows</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><h3>{df.shape[1]:,}</h3><p>Dataset columns</p></div>' if df is not None else '<div class="metric-card"><h3>—</h3><p>Dataset columns</p></div>', unsafe_allow_html=True)
    with c3:
        quality = st.session_state.get("quality")
        value = f"{quality['quality_score']:.1f}" if quality else "—"
        st.markdown(f'<div class="metric-card"><h3>{value}</h3><p>Data quality score</p></div>', unsafe_allow_html=True)

    st.divider()
    st.markdown("### From raw data to evidence-based decisions")
    labels = ["Upload Dataset", "Analyse Quality", "Generate Strategies", "Train Models", "Evaluate Performance", "Recommend Pipeline"]
    cols = st.columns(len(labels))
    for col, label in zip(cols, labels):
        col.markdown(f'<div class="workflow-step">{label}</div>', unsafe_allow_html=True)

    st.divider()
    left, right = st.columns(2)
    left.markdown("#### The business problem")
    left.write("Data cleaning is repetitive and often arbitrary. CleanIQ evaluates genuine preprocessing strategies through cross-validation and recommends pipelines supported by measurable outcomes.")
    right.markdown("#### Key capabilities")
    right.write("Adaptive pipelines • Leakage-aware evaluation • Classification and regression • Interactive profiling • Auditable recommendations")

    b1, b2 = st.columns(2)
    if b1.button("Upload Dataset", use_container_width=True, type="primary"):
        st.session_state.page_override = "Upload Dataset"
        st.rerun()
    if b2.button("Try Sample Dataset", use_container_width=True):
        sample = Path(__file__).resolve().parent.parent / "data" / "sample_dataset.csv"
        if sample.exists():
            loaded = pd.read_csv(sample)
            removed = initialize_dataset(
                st.session_state,
                loaded,
                "sample_dataset.csv (synthetic)",
                "Synthetic demonstration data",
            )
            st.session_state.quality = None
            st.success(f"Synthetic demonstration dataset loaded; removed {removed:,} exact duplicate rows.")
        else:
            st.warning("Run scripts/generate_sample_data.py first to create the sample dataset.")
