import plotly.express as px
import pandas as pd


def missing_bar(df: pd.DataFrame):
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        return px.bar(pd.DataFrame({"Column": [], "Missing rows": []}), x="Missing rows", y="Column",
                      orientation="h", title="Missing Values by Column")
    plot_data = missing.rename("Missing rows").rename_axis("Column").reset_index()
    return px.bar(plot_data, x="Missing rows", y="Column", orientation="h",
                  title="Missing Values by Column")


def histogram(df: pd.DataFrame, col: str):
    return px.histogram(df, x=col, title=f"Distribution: {col}", marginal="box")


def pipeline_ranking(ranking: pd.DataFrame):
    plot_data = ranking.dropna(subset=["mean_score"])
    return px.bar(plot_data, x="mean_score", y="pipeline", orientation="h",
                  error_x="std_score", title="Pipeline Cross-Validation Ranking")
