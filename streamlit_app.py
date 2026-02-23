"""Streamlit app for local and Hugging Face Docker deployment."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.pipeline.artifacts import load_bundle, select_and_materialize_best_bundle
from src.pipeline.inference import score_records


DEFAULT_ARTIFACT_DIR = Path("artifacts/iforest_bundle")
SELECTED_BUNDLE_DIR = Path("artifacts/selected_bundle")
SINGLE_RECORD_TEMPLATES = {
    "Typical low-risk event": {
        "TransactionAmt": 75.0,
        "ProductCD": "W",
        "card4": "visa",
        "card6": "debit",
        "addr1": 315.0,
        "dist1": 5.0,
    },
    "Potentially high-risk event": {
        "TransactionAmt": 2450.0,
        "ProductCD": "H",
        "card4": "discover",
        "card6": "credit",
        "addr1": 999.0,
        "dist1": 175.0,
    },
    "Very sparse event": {
        "TransactionAmt": 100.0,
    },
}


def inject_styles() -> None:
    """Apply custom styling for a polished UI."""

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;500&display=swap');
        html, body, [class*="css"]  {
            font-family: 'Space Grotesk', sans-serif;
        }
        .stApp {
            background: radial-gradient(circle at 10% 10%, #d7f0e8 0%, #f7fbf9 35%, #eef4f8 100%);
        }
        .hero-wrap {
            border: 1px solid #c4d8d2;
            background: linear-gradient(120deg, #0c3f35 0%, #12564f 45%, #1f7a6d 100%);
            color: #f6fffc;
            padding: 1.4rem 1.6rem;
            border-radius: 16px;
            margin-bottom: 1rem;
        }
        .hero-title {
            font-size: 1.9rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            margin-bottom: 0.2rem;
        }
        .hero-sub {
            font-size: 1rem;
            opacity: 0.92;
            margin-bottom: 0.7rem;
        }
        .pill {
            display: inline-block;
            border: 1px solid rgba(255, 255, 255, 0.32);
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            margin-right: 0.4rem;
            font-size: 0.78rem;
            font-weight: 500;
        }
        .section-card {
            border: 1px solid #cfddd8;
            background: #ffffffd9;
            border-radius: 14px;
            padding: 0.9rem 1rem 0.8rem 1rem;
            margin-bottom: 0.7rem;
        }
        .section-title {
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .section-sub {
            color: #4f6760;
            font-size: 0.9rem;
            margin-bottom: 0.6rem;
        }
        .metric-box {
            border: 1px solid #d6e0dd;
            background: #ffffff;
            border-radius: 14px;
            padding: 0.7rem 0.8rem;
        }
        .metric-label {
            font-size: 0.78rem;
            color: #4c6660;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .metric-value {
            font-size: 1.25rem;
            font-weight: 700;
            color: #102821;
            margin-top: 0.1rem;
        }
        .code-note {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.79rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_runtime() -> dict:
    """Load best bundle from MLflow when enabled, else use local bundle."""

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:mlruns")
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "iot_anomaly_iso_optuna")
    primary_metric = os.getenv("MLFLOW_PRIMARY_METRIC", "val_pr_auc")
    use_mlflow_selector = os.getenv("SELECT_MODEL_FROM_MLFLOW", "1").lower() in {"1", "true", "yes"}

    selection_error = ""
    if use_mlflow_selector:
        try:
            selection = select_and_materialize_best_bundle(
                tracking_uri=tracking_uri,
                experiment_name=experiment_name,
                output_dir=str(SELECTED_BUNDLE_DIR),
                primary_metric=primary_metric,
                bundle_artifact_path="deployment_bundle",
            )
            runtime = load_bundle(selection["bundle_dir"])
            runtime["selected_run_id"] = selection["run_id"]
            runtime["selection_metric"] = primary_metric
            runtime["selection_error"] = ""
            return runtime
        except Exception as exc:
            selection_error = str(exc)

    if not DEFAULT_ARTIFACT_DIR.exists():
        raise FileNotFoundError(f"Artifact directory not found: {DEFAULT_ARTIFACT_DIR.resolve()}")

    runtime = load_bundle(str(DEFAULT_ARTIFACT_DIR))
    runtime["selected_run_id"] = ""
    runtime["selection_metric"] = ""
    runtime["selection_error"] = selection_error
    return runtime


def render_sidebar(runtime: dict) -> None:
    """Render runtime metadata and deployment controls."""

    threshold = runtime["metadata"]["threshold"]
    metrics = runtime["metadata"].get("model_metrics", {})
    run_id = runtime.get("selected_run_id") or "local_bundle"

    st.sidebar.markdown("## Deployment")
    st.sidebar.markdown(
        f'<div class="section-card"><div class="section-title">Active Bundle</div>'
        f'<div class="section-sub code-note">{run_id}</div></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown(
        f'<div class="section-card"><div class="section-title">Threshold Policy</div>'
        f'<div class="section-sub">Quantile: <b>{threshold["quantile"]}</b><br/>'
        f'Value: <b>{threshold["value"]:.6f}</b></div></div>',
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("## Validation Metrics")
    if "val_auc" in metrics:
        st.sidebar.metric("AUC", f"{metrics['val_auc']:.6f}")
    if "val_ap" in metrics:
        st.sidebar.metric("Average Precision", f"{metrics['val_ap']:.6f}")

    if runtime.get("selection_error"):
        st.sidebar.warning("MLflow selector failed; using local bundle.")
        with st.sidebar.expander("Selector details"):
            st.code(runtime["selection_error"])

    st.sidebar.caption("Scoring contract uses persisted preprocessing + model + threshold.")


def render_header(runtime: dict) -> None:
    """Render hero banner and top metrics."""

    threshold = runtime["metadata"]["threshold"]["value"]
    metrics = runtime["metadata"].get("model_metrics", {})
    source = "MLflow-selected run" if runtime.get("selected_run_id") else "Local deployment bundle"

    st.markdown(
        """
        <div class="hero-wrap">
          <div class="hero-title">Financial Fraud Detection & Monitoring Platform</div>
          <div class="hero-sub">
            Detect unusual financial events in real time using the production scoring bundle.
            Model portfolio includes Isolation Forest and a Linear Autoencoder baseline
            (TruncatedSVD), with Isolation Forest currently deployed.
          </div>
          <span class="pill">Isolation Forest</span>
          <span class="pill">Sparse Feature Pipeline</span>
          <span class="pill">Threshold Decisioning</span>
          <span class="pill">Monitoring Dashboard</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Threshold</div>'
            f'<div class="metric-value">{threshold:.6f}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Validation AUC</div>'
            f'<div class="metric-value">{metrics.get("val_auc", 0.0):.6f}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Validation AP</div>'
            f'<div class="metric-value">{metrics.get("val_ap", 0.0):.6f}</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="metric-box"><div class="metric-label">Bundle Source</div>'
            f'<div class="metric-value" style="font-size:0.95rem">{source}</div></div>',
            unsafe_allow_html=True,
        )


def render_model_portfolio() -> None:
    """Show explored models and deployment status."""

    st.markdown(
        '<div class="section-card"><div class="section-title">Model Portfolio</div>'
        '<div class="section-sub">This project explores multiple anomaly models, with one currently active in deployment.</div></div>',
        unsafe_allow_html=True,
    )
    portfolio = pd.DataFrame(
        [
            {
                "Model": "Isolation Forest",
                "Role": "Primary model",
                "Status": "Deployed",
                "Notes": "Optuna tuned, MLflow tracked, bundle exported for API/Streamlit.",
            },
            {
                "Model": "Linear Autoencoder (TruncatedSVD)",
                "Role": "Baseline comparison",
                "Status": "Evaluated",
                "Notes": "Low-rank reconstruction baseline documented in project notes.",
            },
        ]
    )
    st.dataframe(portfolio, use_container_width=True, hide_index=True)


def parse_guided_record() -> pd.DataFrame:
    """Build one record from a preset template and optional JSON overrides."""

    st.markdown(
        '<div class="section-card"><div class="section-title">Guided Single Event</div>'
        '<div class="section-sub">Start from a realistic template and optionally refine as JSON.</div></div>',
        unsafe_allow_html=True,
    )
    template_name = st.selectbox("Template", list(SINGLE_RECORD_TEMPLATES.keys()), key="guided_template")
    template = SINGLE_RECORD_TEMPLATES[template_name]
    payload_text = st.text_area(
        "Record payload (JSON object)",
        value=json.dumps(template, indent=2),
        height=220,
        key="guided_payload",
    )
    try:
        obj = json.loads(payload_text)
        if not isinstance(obj, dict):
            raise ValueError("Expected one JSON object.")
        return pd.DataFrame([obj])
    except Exception as exc:
        st.error(f"Invalid single record payload: {exc}")
        return pd.DataFrame()


def parse_batch_json() -> pd.DataFrame:
    """Parse batch records from JSON array."""

    st.markdown(
        '<div class="section-card"><div class="section-title">Batch JSON Scoring</div>'
        '<div class="section-sub">Paste a JSON array for API-style bulk scoring.</div></div>',
        unsafe_allow_html=True,
    )
    default_payload = [
        {"TransactionAmt": 120.0, "ProductCD": "W", "card4": "visa", "addr1": 299.0},
        {"TransactionAmt": 2020.0, "ProductCD": "H", "card4": "discover", "addr1": 1001.0},
    ]
    payload_text = st.text_area(
        "JSON array",
        value=json.dumps(default_payload, indent=2),
        height=260,
        key="batch_payload",
    )
    try:
        raw = json.loads(payload_text)
        if not isinstance(raw, list) or not raw:
            raise ValueError("Input must be a non-empty JSON array.")
        if not isinstance(raw[0], dict):
            raise ValueError("Each list item must be an object.")
        return pd.DataFrame(raw)
    except Exception as exc:
        st.error(f"Invalid batch JSON: {exc}")
        return pd.DataFrame()


def parse_csv_upload() -> pd.DataFrame:
    """Parse input records from CSV upload."""

    st.markdown(
        '<div class="section-card"><div class="section-title">CSV Pipeline</div>'
        '<div class="section-sub">Upload a CSV and score all rows in one run.</div></div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader("Upload CSV file", type=["csv"], key="csv_upload")
    if uploaded is None:
        return pd.DataFrame()
    try:
        return pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not parse CSV: {exc}")
        return pd.DataFrame()


def render_score_distribution(out: pd.DataFrame, threshold: float) -> None:
    """Render score histogram and risk bands."""

    bins = np.histogram_bin_edges(out["anomaly_score"].to_numpy(), bins=15)
    hist, edges = np.histogram(out["anomaly_score"].to_numpy(), bins=bins)
    labels = [f"{edges[i]:.3f} to {edges[i + 1]:.3f}" for i in range(len(edges) - 1)]
    hist_df = pd.DataFrame({"score_bin": labels, "count": hist}).set_index("score_bin")

    risk = pd.cut(
        out["anomaly_score"],
        bins=[-np.inf, threshold * 0.9, threshold, threshold * 1.1, np.inf],
        labels=["Low", "Watch", "Elevated", "Critical"],
    )
    risk_df = risk.value_counts().rename_axis("risk_band").reset_index(name="count")
    risk_df = risk_df.sort_values("count", ascending=False)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Score Distribution")
        st.bar_chart(hist_df, height=300)
    with c2:
        st.subheader("Risk Band Breakdown")
        st.dataframe(risk_df, use_container_width=True, hide_index=True)


def render_results(df: pd.DataFrame, runtime: dict) -> None:
    """Score input records and render analytics."""

    threshold = float(runtime["metadata"]["threshold"]["value"])
    results = score_records(df, runtime)
    out = pd.concat([df.reset_index(drop=True), results.reset_index(drop=True)], axis=1)
    flagged = int(out["is_anomaly"].sum())
    total = int(len(out))
    rate = flagged / max(total, 1)
    max_score = float(out["anomaly_score"].max())
    avg_score = float(out["anomaly_score"].mean())

    st.subheader("Scoring Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{total}")
    c2.metric("Flagged anomalies", f"{flagged}")
    c3.metric("Anomaly rate", f"{rate:.2%}")
    c4.metric("Peak score", f"{max_score:.6f}")
    st.caption(f"Average score: {avg_score:.6f} | Threshold: {threshold:.6f}")

    render_score_distribution(out, threshold)

    st.subheader("Top Risk Records")
    top_cols = ["anomaly_score", "is_anomaly"] + [c for c in ["TransactionAmt", "ProductCD", "card4", "addr1"] if c in out.columns]
    st.dataframe(out.sort_values("anomaly_score", ascending=False)[top_cols].head(25), use_container_width=True)

    with st.expander("Full scored output"):
        st.dataframe(out, use_container_width=True)
    st.download_button(
        "Download full predictions CSV",
        data=out.to_csv(index=False).encode("utf-8"),
        file_name="anomaly_predictions.csv",
        mime="text/csv",
    )

    # Persist latest scoring run for monitoring tab.
    st.session_state["latest_scored_output"] = out
    st.session_state["latest_threshold"] = threshold
    history = st.session_state.setdefault("monitoring_history", [])
    history.append(
        {
            "timestamp": pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
            "records": total,
            "flagged": flagged,
            "anomaly_rate_pct": round(rate * 100.0, 3),
            "avg_score": round(avg_score, 6),
            "max_score": round(max_score, 6),
        }
    )
    st.session_state["monitoring_history"] = history[-30:]


def render_monitoring_dashboard(runtime: dict) -> None:
    """Render monitoring views from latest scored batch."""

    st.markdown(
        '<div class="section-card"><div class="section-title">Live Monitoring</div>'
        '<div class="section-sub">Operational checks on latest scored batch: alert volume, score profile, and feature stability.</div></div>',
        unsafe_allow_html=True,
    )
    out = st.session_state.get("latest_scored_output")
    if out is None or len(out) == 0:
        st.info("No scored batch yet. Run scoring in any input tab first.")
        return

    threshold = float(st.session_state.get("latest_threshold", runtime["metadata"]["threshold"]["value"]))
    threshold_q = float(runtime["metadata"]["threshold"]["quantile"])
    expected_rate = 1.0 - threshold_q
    observed_rate = float(out["is_anomaly"].mean())
    deviation = observed_rate - expected_rate

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observed anomaly rate", f"{observed_rate:.2%}")
    c2.metric("Expected baseline rate", f"{expected_rate:.2%}")
    c3.metric("Rate deviation", f"{deviation:+.2%}")
    c4.metric("Current threshold", f"{threshold:.6f}")

    if observed_rate > expected_rate * 2.0:
        st.error("Alert volume is materially above threshold baseline.")
    elif observed_rate < expected_rate * 0.5:
        st.warning("Alert volume is materially below threshold baseline.")
    else:
        st.success("Alert volume is within expected operating range.")

    p50 = float(out["anomaly_score"].quantile(0.50))
    p90 = float(out["anomaly_score"].quantile(0.90))
    p99 = float(out["anomaly_score"].quantile(0.99))
    st.caption(f"Score quantiles: p50={p50:.6f}, p90={p90:.6f}, p99={p99:.6f}")

    monitoring_cols = st.columns([2, 1])
    with monitoring_cols[0]:
        hist, edges = np.histogram(out["anomaly_score"].to_numpy(), bins=20)
        labels = [f"{edges[i]:.3f} to {edges[i + 1]:.3f}" for i in range(len(edges) - 1)]
        score_hist = pd.DataFrame({"score_bin": labels, "count": hist}).set_index("score_bin")
        st.subheader("Latest Batch Score Histogram")
        st.bar_chart(score_hist, height=280)
    with monitoring_cols[1]:
        st.subheader("Null Rate Snapshot")
        null_rate = out.drop(columns=["anomaly_score", "is_anomaly"], errors="ignore").isna().mean()
        null_df = (
            null_rate.sort_values(ascending=False).head(10).rename_axis("feature").reset_index(name="null_rate")
        )
        null_df["null_rate"] = null_df["null_rate"].map(lambda x: f"{x:.2%}")
        st.dataframe(null_df, use_container_width=True, hide_index=True)

    st.subheader("Numeric Drift vs Training Medians")
    ref_medians = runtime["metadata"].get("num_medians", {})
    drift_rows = []
    for col, ref in ref_medians.items():
        if col in out.columns:
            series = pd.to_numeric(out[col], errors="coerce")
            batch_med = float(series.median()) if not series.dropna().empty else np.nan
            denom = abs(float(ref)) if abs(float(ref)) > 1e-9 else 1.0
            rel_shift = abs(batch_med - float(ref)) / denom if np.isfinite(batch_med) else np.nan
            drift_rows.append(
                {
                    "feature": col,
                    "training_median": float(ref),
                    "batch_median": batch_med,
                    "relative_shift": rel_shift,
                }
            )
    if drift_rows:
        drift_df = pd.DataFrame(drift_rows).sort_values("relative_shift", ascending=False).head(15)
        st.dataframe(drift_df, use_container_width=True, hide_index=True)
    else:
        st.info("No shared numeric fields between latest batch and training metadata.")

    history = st.session_state.get("monitoring_history", [])
    if history:
        st.subheader("Scoring Run History")
        history_df = pd.DataFrame(history)
        st.dataframe(history_df.iloc[::-1], use_container_width=True, hide_index=True)


def render_api_examples() -> None:
    """Show API examples for integration."""

    st.markdown(
        '<div class="section-card"><div class="section-title">Integration Snippets</div>'
        '<div class="section-sub">Use the same payload shape in FastAPI /score.</div></div>',
        unsafe_allow_html=True,
    )
    st.code(
        """curl -X POST http://127.0.0.1:7860/score \\
  -H "Content-Type: application/json" \\
  -d "{\\"records\\":[{\\"TransactionAmt\\":100.0,\\"ProductCD\\":\\"W\\"}]}" """,
        language="bash",
    )


def main() -> None:
    """Main Streamlit page."""

    st.set_page_config(page_title="Financial Fraud Detection & Monitoring Platform", page_icon=":satellite:", layout="wide")
    inject_styles()

    try:
        runtime = load_runtime()
    except Exception as exc:
        st.error(f"Failed to load model bundle: {exc}")
        return

    render_sidebar(runtime)
    render_header(runtime)

    tabs = st.tabs(["Guided Entry", "Batch JSON", "CSV Upload", "Monitoring", "API Usage"])

    with tabs[0]:
        df_single = parse_guided_record()
        if st.button("Score single event", type="primary", key="score_single"):
            if df_single.empty:
                st.warning("Provide a valid record payload before scoring.")
            else:
                render_results(df_single, runtime)

    with tabs[1]:
        df_batch = parse_batch_json()
        if st.button("Score JSON batch", type="primary", key="score_json"):
            if df_batch.empty:
                st.warning("Provide a valid JSON array before scoring.")
            else:
                render_results(df_batch, runtime)

    with tabs[2]:
        df_csv = parse_csv_upload()
        if not df_csv.empty:
            st.subheader("CSV Preview")
            st.dataframe(df_csv.head(20), use_container_width=True)
        if st.button("Score CSV batch", type="primary", key="score_csv"):
            if df_csv.empty:
                st.warning("Upload a CSV with at least one record.")
            else:
                render_results(df_csv, runtime)

    with tabs[3]:
        render_monitoring_dashboard(runtime)

    with tabs[4]:
        render_model_portfolio()
        render_api_examples()


if __name__ == "__main__":
    main()
