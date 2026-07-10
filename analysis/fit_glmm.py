import sys
from pathlib import Path

import pandas as pd
import bambi as bmb


def load_all(raw_dir: str) -> pd.DataFrame:
    rows = []
    for p in Path(raw_dir).glob("*.jsonl"):
        rows.append(pd.read_json(p, lines=True))
    df = pd.concat(rows, ignore_index=True)
    df = df[df["outcome"] != "error"].copy()
    df["fabrication"] = df["fabrication"].astype(int)
    for c in ["description_quality", "prompt_strictness", "model_name", "item_id", "tool_name"]:
        df[c] = df[c].astype("category")
    return df


def fit(df: pd.DataFrame):
    model = bmb.Model(
        "fabrication ~ description_quality * prompt_strictness * C(model_size) "
        "+ (1|item_id) + (1|tool_name)",
        df,
        family="bernoulli",
    )
    idata = model.fit(draws=1000, tune=1000, chains=4, target_accept=0.9)
    return model, idata


def descriptives(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["model_size", "description_quality", "prompt_strictness"])["fabrication"]
        .mean()
        .reset_index()
        .rename(columns={"fabrication": "fabrication_rate"})
    )


if __name__ == "__main__":
    raw_dir = sys.argv[1] if len(sys.argv) > 1 else "results/raw"
    df = load_all(raw_dir)
    df.to_parquet("results/processed/trials.parquet", index=False)
    print(descriptives(df).to_string(index=False))
    model, idata = fit(df)
    print(bmb.interpret.summary(model, idata) if hasattr(bmb, "interpret") else idata)
