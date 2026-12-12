import streamlit as st


def render():
    st.title("About the Project")
    st.markdown("### CleanIQ")
    st.write("An intelligent, performance-driven automated data cleaning system developed for M516 Business Project in Big Data & AI at Gisma University of Applied Sciences.")
    st.markdown("### Scientific principles")
    st.markdown("- Separate training and held-out test data\n- Fit preprocessing only on training data or CV training folds\n- Reserve test performance for final evaluation\n- Reproduce experiments with random seed 42\n- Report variability and failed pipelines transparently")
    st.markdown("### Limitations")
    st.write("This application does not prove causality, establish external validity, or guarantee that an improved cleaning pipeline will generalise beyond the supplied dataset and evaluation assumptions.")
