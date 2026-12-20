from __future__ import annotations

from datetime import date
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
from api_client import ApiError, RiskApiClient

st.set_page_config(page_title="Risk Dashboard: Fraud & Insurance", layout="wide")

client = RiskApiClient()

TIERS: dict[str, dict[str, str]] = {
    "high": {"label": "High", "color": "#dc3c3d", "ink": "#ffffff", "advice": "Review first"},
    "elevated": {"label": "Medium", "color": "#fbb315", "ink": "#0b0b0b", "advice": "Review if time allows"},
    "low": {"label": "Low", "color": "#0aac23", "ink": "#ffffff", "advice": "No major signals"},
}
SERIES_COLOR = "#257de0"

TX_TYPES = {
    "TRANSFER": "Transfer",
    "CASH_OUT": "Cash out",
    "PAYMENT": "Payment",
    "CASH_IN": "Cash in",
    "DEBIT": "Debit",
}

FEATURE_LABELS = {
    "claim_amount": "Claim amount",
    "deductible": "Deductible",
    "claim_duration_days": "Claim processing days",
    "age": "Customer age",
    "annual_income": "Annual income",
    "credit_score": "Credit score",
    "years_with_company": "Years as a customer",
    "previous_claims": "Previous claims",
    "policy_duration_years": "Policy age (years)",
    "premium_amount": "Annual premium",
    "coverage_amount": "Coverage amount",
    "witnesses": "Witnesses",
    "injuries": "Injuries",
    "vehicle_year": "Vehicle year",
    "vehicle_age": "Vehicle age",
    "mileage": "Mileage",
    "vehicle_value": "Vehicle value",
    "repair_cost": "Repair cost",
    "medical_cost": "Medical cost",
    "towing_cost": "Towing cost",
    "rental_vehicle_cost": "Rental vehicle cost",
    "gender": "Gender",
    "marital_status": "Marital status",
    "occupation": "Occupation",
    "education_level": "Education level",
    "policy_type": "Policy type",
    "deductible_plan": "Deductible plan",
    "payment_method": "Payment method",
    "policy_active": "Policy active",
    "incident_type": "Incident type",
    "accident_severity": "Accident severity",
    "incident_location": "Incident location",
    "weather_condition": "Weather",
    "police_report": "Police report filed",
    "hospital_visit": "Hospital visit",
    "property_damage": "Property damage",
    "vehicle_damage": "Vehicle damage",
    "vehicle_make": "Vehicle make",
    "vehicle_model": "Vehicle model",
    "ownership_type": "Vehicle ownership",
    "claim_submitted_at_night": "Submitted at night",
    "multiple_claims_last_year": "Multiple claims last year",
    "delayed_reporting": "Delayed reporting",
    "inconsistent_statements": "Inconsistent statements",
    "gps_location_match": "GPS location matches",
    "repair_shop_verified": "Repair shop verified",
    "identity_verified": "Identity verified",
    "claim_history_risk": "Claim history risk",
    "total_loss": "Total loss",
    "claim_to_premium": "Claim amount vs. premium",
    "incident_month": "Incident month",
    "incident_dayofweek": "Incident weekday",
    "orig_balance_error": "Origin balance mismatch",
    "orig_emptied": "Origin account emptied",
    "new_balance_orig": "Origin balance after",
    "old_balance_orig": "Origin balance before",
    "new_balance_dest": "Destination balance after",
    "old_balance_dest": "Destination balance before",
    "dest_balance_error": "Destination balance mismatch",
    "amount_to_orig_balance": "Amount vs. available balance",
    "dest_balances_zero": "Destination has no balance",
    "dest_is_merchant": "Destination is a merchant",
    "type": "Transaction type",
    "amount": "Amount",
    "log_amount": "Amount (log scale)",
    "hour_of_day": "Hour of day",
    "day_of_week": "Day of week",
}

SOURCE_LABELS = {
    "files": "real data loaded from files",
    "kaggle": "data downloaded from Kaggle",
    "synthetic-sample": "auto-generated sample data",
    "files+synthetic-claims": "real transactions with sample claims",
}

MODEL_LABELS = {
    "transaction_fraud": "Transaction fraud",
    "claim_risk": "Claim risk",
    "insurance_index": "Insurance index",
    "claim_only_percentile": "Claim score alone",
}


@st.cache_data(ttl=3600, show_spinner=False)
def cached(name: str, **params: Any) -> Any:
    return getattr(client, name)(**params)


def label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").capitalize())


def fmt_int(value: float) -> str:
    return f"{value:,.0f}"


def fmt_money(value: float) -> str:
    if abs(value) >= 1e9:
        return f"${value / 1e9:,.1f}B"
    if abs(value) >= 1e6:
        return f"${value / 1e6:,.1f}M"
    return f"${value:,.0f}"


def one_in(rate: float) -> str:
    if rate <= 0:
        return "none"
    if rate >= 0.1:
        return f"{round(rate * 10)} in 10"
    return f"1 in {round(1 / rate):,}"


def tier_badge(tier: str, size: str = "1rem") -> str:
    t = TIERS[tier]
    return (
        f"<span style='background:{t['color']};color:{t['ink']};padding:0.2em 0.7em;"
        f"border-radius:999px;font-weight:600;font-size:{size};white-space:nowrap'>"
        f"{t['label']} risk</span>"
    )


def render_overview() -> None:
    kpis = cached("kpis")
    metrics = cached("metrics")

    st.subheader("Insurance claims")
    st.write(
        f"**{fmt_int(kpis['claims'])} claims** were scored. Each one gets a risk level that tells "
        "investigators which claims deserve a closer look before payment."
    )
    low = kpis["claims"] - kpis["claims_high_tier"] - kpis["claims_elevated_tier"]
    counts = {"high": kpis["claims_high_tier"], "elevated": kpis["claims_elevated_tier"], "low": low}
    cols = st.columns(3)
    for col, (tier, count) in zip(cols, counts.items(), strict=True):
        t = TIERS[tier]
        share = count / kpis["claims"] if kpis["claims"] else 0
        col.metric(
            f"{t['label']} risk: {t['advice'].lower()}",
            fmt_int(count),
            f"{share:.1%} of all claims",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )

    frame = pd.DataFrame(
        {
            "Level": [TIERS[t]["label"] for t in counts],
            "Claims": list(counts.values()),
            "tier": list(counts),
        }
    )
    frame["Share"] = (frame["Claims"] / max(kpis["claims"], 1)).map("{:.1%}".format)
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4, height=28)
        .encode(
            y=alt.Y("Level:N", sort=list(frame["Level"]), title=None),
            x=alt.X("Claims:Q", title="Number of claims"),
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(domain=list(TIERS), range=[t["color"] for t in TIERS.values()]),
                legend=None,
            ),
            tooltip=["Level", alt.Tooltip("Claims:Q", format=","), "Share"],
        )
        .properties(height=150)
    )
    st.altair_chart(chart, width="stretch")

    with st.expander("How is the risk level decided?"):
        st.markdown(
            "Every claim gets a **score from 0 to 100** that blends three things:\n\n"
            "1. **How suspicious the claim looks** (55% of the score), estimated by a model trained on "
            "thousands of past claims with a confirmed or rejected fraud outcome.\n"
            "2. **How much money is at stake** (25%), comparing the claimed amount with other claims and "
            "with the premium the customer pays.\n"
            "3. **Fraud risk in payments of a similar size** (20%), i.e. how often money movements of that "
            "size turn out to be fraud. It is general context and says nothing about this customer.\n\n"
            "A score of **80 or more** is high risk, **60 to 79** is medium and anything below 60 is low."
        )

    st.divider()
    st.subheader("Financial transactions")
    st.write(
        f"**{fmt_int(kpis['transactions'])} money movements** (transfers, cash-outs, payments and deposits) "
        "were checked for fraud."
    )
    flagged_share = kpis["transactions_flagged"] / kpis["transactions"] if kpis["transactions"] else 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions analysed", fmt_int(kpis["transactions"]), border=True)
    c2.metric(
        "Flagged as suspicious",
        fmt_int(kpis["transactions_flagged"]),
        f"{flagged_share:.2%} of all transactions",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    c3.metric("Money in flagged transactions", fmt_money(kpis["flagged_amount"]), border=True)

    st.divider()
    render_reliability(metrics)

    st.divider()
    st.subheader("Strongest fraud signals in claims")
    st.write("The claim attributes that weigh the most in the model's decision.")
    importance = pd.DataFrame(cached("importance", model="claim_risk")).head(8)
    if not importance.empty:
        top = importance["importance"].max()
        importance["Signal"] = importance["feature"].map(label)
        importance["Influence"] = (importance["importance"] / top * 100).clip(lower=0).round(0)
        chart = (
            alt.Chart(importance)
            .mark_bar(color=SERIES_COLOR, cornerRadiusEnd=4, height=18)
            .encode(
                y=alt.Y("Signal:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
                x=alt.X("Influence:Q", title="Relative influence (strongest signal = 100)"),
                tooltip=["Signal", alt.Tooltip("Influence:Q", format=".0f")],
            )
            .properties(height=36 * len(importance))
        )
        st.altair_chart(chart, width="stretch")

    if kpis["source"] != "files":
        st.info(f"Data source: {SOURCE_LABELS.get(kpis['source'], kpis['source'])}.")


def render_reliability(metrics: dict[str, Any]) -> None:
    st.subheader("How reliable is it?")
    st.caption("Measured on historical cases the models never saw during training.")
    left, right = st.columns(2)
    blocks = [
        (left, "claim_risk", "Claims", "claims"),
        (right, "transaction_fraud", "Transactions", "transactions"),
    ]
    for col, model, title, noun in blocks:
        test = metrics.get(model, {}).get("test")
        if not test:
            continue
        precision, recall, base = test["precision"], test["recall"], test["base_rate"]
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.markdown(
                f"- Out of every 10 {noun} it flags, **{round(precision * 10)} turn out to be fraud**.\n"
                f"- It catches **{round(recall * 100)} out of every 100** real fraud cases.\n"
                f"- For reference, only {one_in(base)} {noun} {'is' if base < 0.1 else 'are'} fraudulent, "
                "so random checks would find far fewer."
            )
    st.caption(
        "The transaction data is simulated and fraud leaves a very clear trace in it. "
        "Results this high are hard to reach on real data."
    )


def render_cases() -> None:
    st.write("The highest-risk cases, sorted from most to least suspicious.")
    c1, c2, c3 = st.columns([2, 2, 3])
    domain = c1.radio("What do you want to review?", ["Claims", "Transactions"], horizontal=True)
    if domain == "Claims":
        level = c2.selectbox("Risk level", ["High only", "High and medium"])
    else:
        type_label = c2.selectbox("Transaction type", ["All", *TX_TYPES.values()])
    limit = c3.slider("How many cases?", 10, 500, 100, 10)
    with st.expander("Advanced options"):
        honest = st.checkbox(
            "Only show cases the models did not see during training",
            help="This way the confirmed-fraud rate reflects how the system would do on new cases.",
        )
    split = "test" if honest else None

    if domain == "Claims":
        params: dict[str, Any] = {"domain": "claims", "limit": limit, "split": split}
        if level == "High only":
            params["tier"] = "high"
        else:
            params["min_score"] = 0.6
        rows = pd.DataFrame(cached("high_risk", **params))
        table = claims_table(rows)
    else:
        tx_type = next((k for k, v in TX_TYPES.items() if v == type_label), None) if type_label != "All" else None
        params = {"domain": "transactions", "limit": limit, "split": split, "tx_type": tx_type, "min_score": 0.5}
        rows = pd.DataFrame(cached("high_risk", **params))
        table = transactions_table(rows)

    if rows.empty:
        st.info("No cases match these filters.")
        return

    labelled = rows["actual_label"].dropna()
    m1, m2 = st.columns(2)
    m1.metric("Cases in the list", fmt_int(len(rows)), border=True)
    if len(labelled):
        m2.metric(
            "Confirmed fraud",
            fmt_int(labelled.sum()),
            f"{labelled.mean():.0%} of the list",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
    table_view, config = table
    st.dataframe(table_view, hide_index=True, width="stretch", column_config=config)
    st.download_button(
        "Download this list (CSV)",
        table_view.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"high_risk_{domain.lower()}.csv",
        mime="text/csv",
    )
    st.caption("Confirmed fraud comes from each case's historical outcome. New cases will not have it yet.")


def confirmed(series: pd.Series) -> pd.Series:
    return series.map({1: "Yes", 0: "No"}).fillna("Unknown")


def claims_table(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if rows.empty:
        return rows, {}
    view = pd.DataFrame(
        {
            "Claim": rows["claim_ref"],
            "Level": rows["risk_tier"].map(lambda t: TIERS[t]["label"]),
            "Risk score": (rows["insurance_index"] * 100).round(0),
            "Claim amount": rows["claim_amount"],
            "More suspicious than": (rows["claim_percentile"] * 100).round(0),
            "Confirmed fraud": confirmed(rows["actual_label"]),
        }
    )
    config = {
        "Risk score": st.column_config.ProgressColumn(
            "Risk score", min_value=0, max_value=100, format="%d", help="From 0 to 100. High from 80."
        ),
        "Claim amount": st.column_config.NumberColumn("Claim amount", format="dollar"),
        "More suspicious than": st.column_config.NumberColumn(
            "More suspicious than", format="%d%% of claims", help="Compared with the rest of the claims."
        ),
    }
    return view, config


def transactions_table(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if rows.empty:
        return rows, {}
    view = pd.DataFrame(
        {
            "Transaction": rows["tx_id"],
            "Type": rows["type"].map(lambda t: TX_TYPES.get(t, t)),
            "Amount": rows["amount"],
            "Balance before": rows["old_balance_orig"],
            "Balance after": rows["new_balance_orig"],
            "Fraud probability": (rows["fraud_score"] * 100).round(1),
            "Confirmed fraud": confirmed(rows["actual_label"]),
        }
    )
    money = {
        c: st.column_config.NumberColumn(c, format="dollar") for c in ["Amount", "Balance before", "Balance after"]
    }
    config = {
        "Transaction": st.column_config.NumberColumn("Transaction", format="%d"),
        **money,
        "Fraud probability": st.column_config.ProgressColumn(
            "Fraud probability", min_value=0, max_value=100, format="%.0f%%"
        ),
    }
    return view, config


def claim_inputs(schema: dict[str, Any]) -> dict[str, Any]:
    defaults = schema.get("defaults", {})
    reserved = {schema.get("amount_column"), schema.get("premium_column")}
    ranked = [f for f in schema.get("importance", {}) if f in defaults and f not in reserved]
    attributes: dict[str, Any] = {}
    cols = st.columns(2)
    for i, feature in enumerate(ranked[:10]):
        target = cols[i % 2]
        if feature in schema["categorical"]:
            levels = schema["categorical"][feature]
            default = defaults.get(feature)
            idx = levels.index(default) if default in levels else 0
            attributes[feature] = target.selectbox(label(feature), levels, index=idx, key=f"cat_{feature}")
        else:
            value = float(defaults.get(feature) or 0.0)
            if value.is_integer():
                attributes[feature] = target.number_input(
                    label(feature), value=int(value), step=1, key=f"num_{feature}"
                )
            else:
                attributes[feature] = target.number_input(label(feature), value=value, key=f"num_{feature}")
    for feature, value in defaults.items():
        attributes.setdefault(feature, value)
    return attributes


def describe(feature: str, attributes: dict[str, Any], amount: float, premium: float) -> str:
    if feature == "claim_to_premium" and premium:
        return f"{label(feature)} ({amount / premium:.1f}x the premium)"
    if feature in attributes and not isinstance(attributes[feature], (int, float)):
        return f"{label(feature)}: {attributes[feature]}"
    if feature in attributes:
        return f"{label(feature)}: {attributes[feature]:,}"
    return label(feature)


def render_simulator() -> None:
    schema = cached("claim_schema")
    st.write(
        "Fill in a claim and see how risky it is and why. "
        "The fields shown are the ones with the most influence on the decision."
    )
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Claim details")
        c1, c2, c3 = st.columns(3)
        amount = c1.number_input("Claim amount ($)", min_value=0.0, value=8_000.0, step=500.0)
        premium = c2.number_input("Annual premium ($)", min_value=1.0, value=1_200.0, step=50.0)
        incident = c3.date_input("Incident date", value=date(2024, 6, 1))
        attributes = claim_inputs(schema)

        transaction = None
        same_entity = False
        with st.expander("Add a transaction from the same customer (optional)"):
            use_tx = st.toggle("Include a transaction", value=False)
            if use_tx:
                t1, t2, t3 = st.columns(3)
                tx_type = t1.selectbox("Type", list(TX_TYPES), format_func=TX_TYPES.get)
                tx_amount = t2.number_input("Amount ($)", min_value=0.0, value=180_000.0, step=1_000.0)
                hour = t3.slider("Hour of day", 0, 23, 2)
                b1, b2 = st.columns(2)
                old_orig = b1.number_input("Balance before ($)", min_value=0.0, value=180_000.0, step=1_000.0)
                new_orig = b2.number_input("Balance after ($)", min_value=0.0, value=0.0, step=1_000.0)
                same_entity = True
                transaction = {
                    "step": hour,
                    "type": tx_type,
                    "amount": tx_amount,
                    "old_balance_orig": old_orig,
                    "new_balance_orig": new_orig,
                }

    payload = {
        "claim": {
            "claim_amount": amount,
            "annual_premium": premium,
            "incident_date": incident.isoformat(),
            "attributes": attributes,
        },
        "transaction": transaction,
        "same_entity": same_entity,
    }
    result = client.predict(payload)
    index = result["insurance_index"]
    claim = result["claim_risk"]

    with right, st.container(border=True):
        st.markdown("#### Result")
        st.markdown(tier_badge(index["tier"], "1.4rem"), unsafe_allow_html=True)
        st.metric("Risk score", f"{index['index'] * 100:.0f} / 100")
        st.markdown(
            f"- Looks **more suspicious than {claim['percentile']:.0%}** of the claims analysed.\n"
            f"- The money at stake is **higher than in {index['exposure_score']:.0%}** of claims."
        )
        if result["transaction_fraud"]:
            tx = result["transaction_fraud"]
            verdict = "looks like **fraud**" if tx["flagged"] else "**does not look like fraud**"
            st.markdown(f"- The transaction {verdict} (probability {tx['score']:.0%}).")

        effects = [e for e in claim["sensitivity"] if abs(e["effect"]) >= 0.005]
        raising = sorted((e for e in effects if e["effect"] > 0), key=lambda e: -e["effect"])[:3]
        lowering = sorted((e for e in effects if e["effect"] < 0), key=lambda e: e["effect"])[:3]
        st.markdown("**Why?**")
        if raising:
            st.markdown(
                "What **raises** the risk:\n"
                + "\n".join(f"- {describe(e['feature'], attributes, amount, premium)}" for e in raising)
            )
        if lowering:
            st.markdown(
                "What **lowers** it:\n"
                + "\n".join(f"- {describe(e['feature'], attributes, amount, premium)}" for e in lowering)
            )
        if not raising and not lowering:
            st.markdown("Nothing stands out. The result is close to a typical claim.")

        parts = pd.DataFrame(
            {
                "Part": ["Claim suspicion", "Money at stake", "Risk in similar payments"],
                "Points": [index["components"][k] * 100 for k in ("claim", "exposure", "financial")],
            }
        )
        st.markdown("**Where the points come from**")
        st.altair_chart(
            alt.Chart(parts)
            .mark_bar(color=SERIES_COLOR, cornerRadiusEnd=4)
            .encode(
                x=alt.X("Points:Q", scale=alt.Scale(domain=[0, 100]), title="Points (they add up to the score)"),
                y=alt.Y("Part:N", sort=list(parts["Part"]), title=None, axis=alt.Axis(labelLimit=220)),
                tooltip=["Part", alt.Tooltip("Points:Q", format=".1f")],
            )
            .properties(height=alt.Step(34)),
            width="stretch",
        )


def metric_table(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for model, splits in metrics.items():
        for split, values in splits.items():
            if split == "training":
                continue
            rows.append({"model": MODEL_LABELS.get(model, model), "split": split, **values})
    columns = ["model", "split", "rows", "base_rate", "pr_auc", "roc_auc", "precision", "recall", "f1", "threshold"]
    frame = pd.DataFrame(rows)
    return frame[[c for c in columns if c in frame.columns]]


def render_technical() -> None:
    st.caption("For the technical team: full model metrics, curves and data-quality checks.")
    metrics = cached("metrics")
    st.markdown("#### Metrics by model and split")
    st.dataframe(metric_table(metrics).round(4), hide_index=True, width="stretch")

    model = st.selectbox("Model", ["claim_risk", "transaction_fraud"], format_func=lambda m: MODEL_LABELS[m])
    training = metrics[model]["training"]
    left, right = st.columns(2)
    with left:
        st.markdown("#### Precision vs. recall (test)")
        curve = pd.DataFrame(cached("pr_curve", model=model))
        threshold = training["threshold"]
        chosen = curve.iloc[(curve["threshold"] - threshold).abs().argsort()[:1]]
        line = (
            alt.Chart(curve)
            .mark_line(color=SERIES_COLOR, strokeWidth=2)
            .encode(
                x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1])),
                tooltip=["threshold", "precision", "recall"],
            )
        )
        point = (
            alt.Chart(chosen).mark_point(size=120, color="#dc3c3d", filled=True).encode(x="recall:Q", y="precision:Q")
        )
        st.altair_chart(line + point, width="stretch")
        st.caption(
            f"Red dot: operating threshold {threshold:.3f}, chosen on the validation split by maximum F1. "
            "Moving right catches more fraud at the cost of more false alarms."
        )
    with right:
        st.markdown("#### Permutation importance (validation)")
        importance = pd.DataFrame(cached("importance", model=model)).head(15)
        importance["Feature"] = importance["feature"].map(label)
        st.altair_chart(
            alt.Chart(importance)
            .mark_bar(color=SERIES_COLOR, cornerRadiusEnd=4)
            .encode(
                x=alt.X("importance:Q", title="Drop in PR-AUC"),
                y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                tooltip=["Feature", alt.Tooltip("importance:Q", format=".4f")],
            ),
            width="stretch",
        )
    with st.expander("Training splits"):
        st.json(training["split"])

    st.markdown("#### Financial context by amount band")
    segments = pd.DataFrame(cached("segments"))
    st.altair_chart(
        alt.Chart(segments)
        .mark_bar(color=SERIES_COLOR, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "amount_band:N", sort=list(segments["amount_band"]), title="Amount band", axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y("financial_prior:Q", title="Mean fraud percentile"),
            tooltip=["amount_band", "transactions", "financial_prior", "flag_rate", "observed_fraud_rate"],
        ),
        width="stretch",
    )
    st.caption(
        "Used as the financial signal when a claim has no linked transaction. "
        "It describes money movements of a similar size, not the customer."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Data quality")
        st.dataframe(pd.DataFrame(cached("data_quality")), hide_index=True, width="stretch")
    with c2:
        st.markdown("#### Dropped claim columns")
        dropped = cached("claim_schema").get("dropped", {})
        st.dataframe(
            pd.DataFrame({"column": list(dropped), "reason": list(dropped.values())}),
            hide_index=True,
            width="stretch",
        )


def main() -> None:
    st.title("Risk Dashboard: Fraud & Insurance")
    try:
        health = client.health()
    except ApiError as exc:
        st.error(f"Cannot reach the data service. {exc}")
        st.stop()
    if health["status"] != "ok":
        st.warning(f"The service is up but the data is not ready yet: {health.get('detail')}")
        st.stop()

    tabs = st.tabs(["Overview", "Cases to review", "Score a claim", "Technical details"])
    try:
        with tabs[0]:
            render_overview()
        with tabs[1]:
            render_cases()
        with tabs[2]:
            render_simulator()
        with tabs[3]:
            render_technical()
    except ApiError as exc:
        st.error(str(exc))


main()
