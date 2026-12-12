"""Download the UCI Adult Census Income dataset for real-world experiments.
Source: https://archive.ics.uci.edu/dataset/2/adult
License: UCI terms; check dataset page for current terms.
Target: income (>50K or <=50K).
"""
from pathlib import Path
import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
COLUMNS = ["age","workclass","fnlwgt","education","education-num","marital-status","occupation",
           "relationship","race","sex","capital-gain","capital-loss","hours-per-week","native-country","income"]

def main():
    df = pd.read_csv(URL, names=COLUMNS, sep=r",\s*", engine="python", na_values="?")
    out = Path(__file__).resolve().parent.parent / "data" / "adult_real_dataset.csv"
    df.to_csv(out, index=False)
    print(f"Downloaded real dataset to {out}: {df.shape}")

if __name__ == "__main__":
    main()
