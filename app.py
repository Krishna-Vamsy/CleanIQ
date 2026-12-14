from pathlib import Path
import streamlit as st

st.set_page_config(page_title="CleanIQ", page_icon="CI", layout="wide", initial_sidebar_state="expanded")

ROOT = Path(__file__).resolve().parent
css_path = ROOT / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

from views import home, upload, assessment, cleaning, optimization, comparison, recommendations, export, about

NAV_PAGES = ["Home", "Upload Dataset", "Data Quality Assessment", "Data Cleaning",
             "Intelligent Pipeline Optimisation", "Model Performance Comparison",
             "Recommendations", "Export and Reports", "About the Project"]

if "page_override" in st.session_state:
    st.session_state.active_page = st.session_state.pop("page_override")
if "active_page" not in st.session_state or st.session_state.active_page not in NAV_PAGES:
    st.session_state.active_page = "Home"

with st.sidebar:
    st.markdown("## CleanIQ")
    st.caption("Smarter Data. Better Predictions.")
    page = st.radio("Navigation", NAV_PAGES,
                    index=NAV_PAGES.index(st.session_state.active_page),
                    key="navigation_page", label_visibility="collapsed")
    st.session_state.active_page = page

view_map = {
    "Home": home, "Upload Dataset": upload, "Data Quality Assessment": assessment, "Data Cleaning": cleaning,
    "Intelligent Pipeline Optimisation": optimization,
    "Model Performance Comparison": comparison, "Recommendations": recommendations, "Export and Reports": export,
    "About the Project": about,
}
view_map[page].render()
