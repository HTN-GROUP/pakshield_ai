"""Helpers for per-group (source / language) evaluation tables."""
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def group_metrics(df, pred_col="pred"):
    """df needs columns: label, lang, source and the prediction column."""
    groups = [("ALL", df)]
    groups += [(f"source={s}", g) for s, g in df.groupby("source")]
    groups += [(f"lang={l}", g) for l, g in df.groupby("lang")]
    rows = []
    for name, g in groups:
        p, r, f1, _ = precision_recall_fscore_support(g.label, g[pred_col], average="binary", zero_division=0)
        rows.append(dict(group=name, n=len(g), scam=int(g.label.sum()),
                         accuracy=accuracy_score(g.label, g[pred_col]), precision=p, recall=r, f1=f1))
    return pd.DataFrame(rows)


def to_markdown(table):
    lines = ["| Group | Messages | Scams | Accuracy | Precision | Recall | F1 |", "|---|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.group} | {r.n} | {r.scam} | {r.accuracy:.3f} | {r.precision:.3f} | {r.recall:.3f} | {r.f1:.3f} |")
    return "\n".join(lines)
