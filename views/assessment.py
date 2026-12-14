import streamlit as st
import pandas as pd
import plotly.express as px
from src.quality_assessment import assess_quality
from src.data_profiler import profile_dataset, detect_direct_target_leakage
from src.visualization import missing_bar


def render():
    st.title("Data Quality Assessment")
    df = st.session_state.get("df")
    if df is None:
        st.warning("Upload or load a dataset first."); return
    quality = assess_quality(df)
    st.session_state.quality = quality
    profile = profile_dataset(df)
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{profile['rows']:,}"); b.metric("Columns", f"{profile['columns']:,}")
    c.metric("Missing", f"{quality['missing_pct']:.2f}%"); d.metric("Quality score", f"{quality['quality_score']:.1f}/100")
    e, f, g, h = st.columns(4)
    e.metric("Duplicates", quality["duplicate_count"]); f.metric("Outlier rows", quality["outlier_count"])
    g.metric("Numerical", len(profile["numerical_features"])); h.metric("Categorical", len(profile["categorical_features"]))

    st.divider()
    left, right = st.columns(2)
    fig = missing_bar(df)
    left.plotly_chart(fig, use_container_width=True)
    dtype_df = pd.DataFrame({"Type": ["Numerical"] * len(profile["numerical_features"]) + ["Categorical"] * len(profile["categorical_features"])})
    right.plotly_chart(px.pie(dtype_df, names="Type", title="Data Type Distribution", hole=.55), use_container_width=True)

    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        if numeric.shape[1] > 1:
            corr = numeric.corr(numeric_only=True)
            st.plotly_chart(px.imshow(corr, text_auto=".2f", title="Numerical Correlation Heatmap", color_continuous_scale="Tealrose"), use_container_width=True)
        col = st.selectbox("Feature distribution", numeric.columns)
        st.plotly_chart(px.histogram(df, x=col, marginal="box", title=f"Distribution of {col}"), use_container_width=True)

    target = st.session_state.get("target")
    if target is not None and target in df.columns:
        leakage_candidates = detect_direct_target_leakage(
            df, target, st.session_state.get("excluded_columns", []),
        )
        if leakage_candidates:
            st.warning(
                "Potential direct target leakage: these feature columns exactly match the target "
                f"and remain included: {', '.join(map(str, leakage_candidates))}. Review or exclude them before optimisation."
            )
        st.plotly_chart(px.histogram(df, x=target, title="Target Distribution"), use_container_width=True)

    issues = pd.DataFrame([
        ["Missing values", quality["missing_pct"], "May introduce bias or break models", "Impute or remove rows"],
        ["Duplicate records", quality["duplicate_count"], "Can inflate apparent performance", "Review and remove duplicates"],
        ["Outlier rows", quality["outlier_count"], "May distort estimates", "Cap or retain based on domain knowledge"],
        ["Constant columns", len(quality["constant_columns"]), "Provide no predictive signal", "Remove constants"],
        ["Infinite values", quality["infinite_count"], "Invalid for many estimators", "Replace or remove"],
    ], columns=["Issue", "Affected", "Potential impact", "Suggested action"])
    st.markdown("### Issue summary")
    st.dataframe(issues, use_container_width=True, hide_index=True)
