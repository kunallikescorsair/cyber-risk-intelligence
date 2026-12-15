import pandas as pd
import streamlit as st
from sqlalchemy import text

from src.pipelines.database import get_engine

st.set_page_config(
    page_title="CyberRisk Intelligence",
    page_icon="🛡️",
    layout="wide",
)


def query_database(
    query: str,
    params: dict | None = None,
) -> pd.DataFrame:
    engine = get_engine()

    try:
        with engine.connect() as connection:
            return pd.read_sql_query(
                text(query),
                connection,
                params=params,
            )
    finally:
        engine.dispose()


def load_runs() -> pd.DataFrame:
    return query_database("""
        SELECT
            p.run_id::TEXT AS run_id,
            f.engagement_id,
            p.model_version,
            MAX(p.predicted_at) AS predicted_at,
            COUNT(*) AS findings

        FROM model_predictions AS p

        JOIN findings AS f
            ON p.finding_id = f.finding_id

        GROUP BY
            p.run_id,
            f.engagement_id,
            p.model_version

        ORDER BY predicted_at DESC
    """)


def load_predictions(run_id: str) -> pd.DataFrame:
    return query_database(
        """
        SELECT
            p.predicted_rank,
            f.finding_id,
            f.title,
            f.description,
            a.asset_name,
            a.asset_type,
            a.asset_environment,
            a.asset_criticality,
            f.initial_severity,
            f.cvss_base_score,
            p.rule_based_score,
            p.ranking_method,
            p.review_probability,
            p.review_flag

        FROM model_predictions AS p

        JOIN findings AS f
            ON p.finding_id = f.finding_id

        JOIN assets AS a
            ON f.asset_id = a.asset_id

        WHERE p.run_id = CAST(:run_id AS UUID)

        ORDER BY p.predicted_rank
        """,
        params={"run_id": run_id},
    )


st.title("CyberRisk Intelligence")

st.caption("Security findings prioritisation and consultant decision-support platform")

st.info(
    "Independent portfolio reconstruction using synthetic data. "
    "All findings and predictions require consultant judgement."
)

runs = load_runs()

if runs.empty:
    st.warning("No predictions available. Run the batch inference pipeline first.")
    st.stop()

st.sidebar.header("Assessment selection")

engagement = st.sidebar.selectbox(
    "Engagement",
    sorted(runs["engagement_id"].unique()),
)

available_runs = runs[runs["engagement_id"] == engagement]

run_labels = {
    row.run_id: (f"{row.predicted_at:%Y-%m-%d %H:%M:%S} | {row.run_id[:8]}")
    for row in available_runs.itertuples()
}

run_id = st.sidebar.selectbox(
    "Prediction run",
    available_runs["run_id"].tolist(),
    format_func=lambda value: run_labels[value],
)

selected_run = available_runs[available_runs["run_id"] == run_id].iloc[0]

df = load_predictions(run_id)

if df.empty:
    st.warning("No findings available.")
    st.stop()

df["review_status"] = "Standard review"

df.loc[
    df["review_flag"],
    "review_status",
] = "Additional review"

df.loc[
    df["review_probability"].isna(),
    "review_status",
] = "Manual review"

st.subheader(f"Assessment: {engagement}")

st.caption(
    f"Model version: {selected_run['model_version']} "
    f"| Ranking method: {df['ranking_method'].iloc[0]}"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total findings", f"{len(df):,}")

col2.metric(
    "Review flags",
    f"{df['review_flag'].sum():,}",
)

col3.metric(
    "Flag rate",
    f"{df['review_flag'].mean():.1%}",
)

col4.metric(
    "Mean rule-based risk",
    f"{df['rule_based_score'].mean():.2f}/10",
)

st.divider()

st.sidebar.header("Filters")

selected_severities = st.sidebar.multiselect(
    "Initial severity",
    [
        "Critical",
        "High",
        "Medium",
        "Low",
        "Informational",
    ],
    default=[
        "Critical",
        "High",
        "Medium",
        "Low",
        "Informational",
    ],
)

review_only = st.sidebar.checkbox("Show flagged findings only")

search = st.sidebar.text_input("Search finding or asset")

filtered = df[df["initial_severity"].isin(selected_severities)].copy()

if review_only:
    filtered = filtered[filtered["review_flag"]]

if search:
    matches = (
        filtered["title"].str.contains(
            search,
            case=False,
            regex=False,
        )
        | filtered["finding_id"].str.contains(
            search,
            case=False,
            regex=False,
        )
        | filtered["asset_name"].str.contains(
            search,
            case=False,
            regex=False,
        )
    )

    filtered = filtered[matches]

overview_tab, findings_tab, review_tab = st.tabs(
    [
        "Overview",
        "Ranked Findings",
        "Review Queue",
    ]
)

with overview_tab:
    left, right = st.columns(2)

    with left:
        st.subheader("Initial severity distribution")

        counts = (
            df["initial_severity"]
            .value_counts()
            .reindex(
                [
                    "Critical",
                    "High",
                    "Medium",
                    "Low",
                    "Informational",
                ],
                fill_value=0,
            )
        )

        st.bar_chart(counts)

    with right:
        st.subheader("Review status distribution")

        st.bar_chart(df["review_status"].value_counts())

    st.subheader("Top 10 priority findings")

    st.dataframe(
        df[
            [
                "predicted_rank",
                "finding_id",
                "title",
                "initial_severity",
                "rule_based_score",
                "review_status",
            ]
        ].head(10),
        hide_index=True,
    )

display_columns = [
    "predicted_rank",
    "finding_id",
    "title",
    "asset_name",
    "initial_severity",
    "asset_criticality",
    "cvss_base_score",
    "rule_based_score",
    "review_probability",
    "review_status",
]

column_config = {
    "predicted_rank": st.column_config.NumberColumn(
        "Rank",
        format="%d",
    ),
    "rule_based_score": st.column_config.NumberColumn(
        "Rule Risk / 10",
        format="%.2f",
    ),
    "review_probability": st.column_config.ProgressColumn(
        "ML Review Score",
        min_value=0,
        max_value=1,
        format="%.2f",
    ),
}

with findings_tab:
    st.subheader("Ranked security findings")

    st.caption(f"Showing {len(filtered):,} of {len(df):,} findings.")

    st.dataframe(
        filtered[display_columns],
        column_config=column_config,
        hide_index=True,
        height=550,
    )

    st.download_button(
        "Export ranked findings",
        filtered.to_csv(index=False),
        file_name=f"{engagement}_ranked_findings.csv",
        mime="text/csv",
    )

with review_tab:
    st.subheader("Additional human review queue")

    queue = filtered[filtered["review_flag"]].sort_values("predicted_rank")

    st.caption(
        "Flags are advisory. Findings are never automatically removed or approved."
    )

    st.dataframe(
        queue[display_columns],
        column_config=column_config,
        hide_index=True,
        height=550,
    )

    st.download_button(
        "Export review queue",
        queue.to_csv(index=False),
        file_name=f"{engagement}_review_queue.csv",
        mime="text/csv",
    )

st.divider()

st.caption("CyberRisk Intelligence & AI Assurance | Synthetic portfolio demonstration")
