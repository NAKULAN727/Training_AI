"""Dataset statistical profiling and visualization spec builder using pandas & numpy."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class DataAnalysisService:
    """Computes deterministic dataset statistics and chart payloads for the Data Agent."""

    @staticmethod
    def load_dataframe(file_path: Optional[str] = None, inline_csv: Optional[str] = None) -> pd.DataFrame:
        if file_path:
            path = Path(file_path)
            ext = path.suffix.lower()
            if ext == ".json":
                return pd.read_json(path)
            if ext == ".tsv":
                return pd.read_csv(path, sep="\t")
            return pd.read_csv(path)
        if inline_csv and inline_csv.strip():
            return pd.read_csv(io.StringIO(inline_csv.strip()))
        raise ValueError("Provide a CSV/JSON dataset file or inline CSV data for analysis.")

    def profile_dataset(
        self,
        file_path: Optional[str] = None,
        inline_csv: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute statistical profile, correlations, missingness, and chart data."""
        df = self.load_dataframe(file_path=file_path, inline_csv=inline_csv)
        rows, cols = df.shape

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = [c for c in df.columns if c not in numeric_cols]

        missing_counts = {str(k): int(v) for k, v in df.isna().sum().items() if int(v) > 0}
        numeric_summary: Dict[str, Dict[str, float]] = {}
        for col in numeric_cols[:8]:
            series = df[col].dropna()
            if series.empty:
                continue
            numeric_summary[str(col)] = {
                "count": int(series.count()),
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std(ddof=1)) if len(series) > 1 else 0.0, 4),
                "min": round(float(series.min()), 4),
                "median": round(float(series.median()), 4),
                "max": round(float(series.max()), 4),
            }

        categorical_summary: Dict[str, Dict[str, int]] = {}
        for col in cat_cols[:5]:
            top_vals = df[col].astype(str).value_counts().head(6)
            categorical_summary[str(col)] = {str(k): int(v) for k, v in top_vals.items()}

        top_correlations: List[Dict[str, Any]] = []
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols[:8]].corr(numeric_only=True)
            seen = set()
            for c1 in corr.columns:
                for c2 in corr.columns:
                    if c1 == c2 or (c2, c1) in seen:
                        continue
                    seen.add((c1, c2))
                    val = corr.loc[c1, c2]
                    if pd.notna(val):
                        top_correlations.append({"col_a": str(c1), "col_b": str(c2), "r": round(float(val), 4)})
            top_correlations.sort(key=lambda item: abs(item["r"]), reverse=True)

        # Build chart specs for frontend SVG/Canvas visualization
        charts: List[Dict[str, Any]] = []
        if categorical_summary:
            first_cat = next(iter(categorical_summary))
            counts = categorical_summary[first_cat]
            charts.append(
                {
                    "title": f"Top Categories: {first_cat}",
                    "type": "bar",
                    "labels": list(counts.keys()),
                    "values": list(counts.values()),
                }
            )
        if numeric_cols:
            num_col = numeric_cols[0]
            vals = df[num_col].dropna().to_numpy()
            if len(vals) > 0:
                hist_counts, bin_edges = np.histogram(vals, bins=min(8, max(3, len(vals) // 3 or 3)))
                labels = [f"{bin_edges[i]:.1f}-{bin_edges[i + 1]:.1f}" for i in range(len(hist_counts))]
                charts.append(
                    {
                        "title": f"Distribution: {num_col}",
                        "type": "bar",
                        "labels": labels,
                        "values": [int(v) for v in hist_counts],
                    }
                )

        sample_rows = df.head(5).fillna("").astype(str).to_dict(orient="records")

        return {
            "shape": {"rows": int(rows), "columns": int(cols)},
            "columns": [{"name": str(c), "dtype": str(df[c].dtype)} for c in df.columns],
            "missing_values": missing_counts,
            "numeric_summary": numeric_summary,
            "categorical_summary": categorical_summary,
            "top_correlations": top_correlations[:5],
            "charts": charts,
            "sample_rows": sample_rows,
        }
