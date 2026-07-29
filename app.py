"""Analyst-facing triage queue.

Run with:  streamlit run app.py

The design goal is that an analyst never has to read a full narrative to decide
what to pick up. The queue leads with the model's summary, category and
urgency; the raw text sits one click away for when they commit to the case.
Anything the model was unsure about, or that involves fraud or a large amount,
is surfaced rather than buried.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from dispute_triage import (  # noqa: E402
    evaluate,
    fetch_cases,
    get_provider,
    triage_batch,
)
from dispute_triage.metrics import MANUAL_SECONDS_PER_CASE  # noqa: E402

st.set_page_config(page_title="Dispute Triage", page_icon="⚖", layout="wide")

URGENCY_ORDER = {"high": 0, "medium": 1, "low": 2}
URGENCY_COLOUR = {"high": "#b3261e", "medium": "#a26a00", "low": "#3a6b35"}


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("Dispute Triage")
    st.caption("LLM-assisted triage over real CFPB consumer dispute data.")

    provider_name = st.selectbox(
        "Model backend",
        ["auto", "anthropic", "gemini", "openai", "ollama", "stub"],
        help="`auto` picks whichever backend has credentials available.",
    )
    model_override = st.text_input("Model (optional)", value="")
    n_cases = st.slider("Cases to load", 5, 100, 20, step=5)
    repairs = st.slider("Repair attempts on invalid output", 0, 2, 1)

    run = st.button("Run triage", type="primary", use_container_width=True)

    st.divider()
    st.caption(
        f"Manual baseline assumed at {MANUAL_SECONDS_PER_CASE:0.0f}s per case. "
        "Change `MANUAL_SECONDS_PER_CASE` in `metrics.py` to test other assumptions."
    )


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
if run:
    with st.status("Running triage", expanded=True) as status:
        st.write(f"Fetching {n_cases} cases with narratives ...")
        cases = fetch_cases(n=n_cases)
        st.write(f"Got {len(cases)} cases.")

        provider = get_provider(provider_name, model_override or None)
        st.write(f"Backend: `{provider.name}` / `{provider.model}`")
        if provider.name == "stub":
            st.warning(
                "Running on the rule-based stub, which is a fixture and not a model. "
                "Set GEMINI_API_KEY (free tier), ANTHROPIC_API_KEY, or start "
                "Ollama for a real run.",
                icon="⚠",
            )

        t0 = time.perf_counter()
        results = triage_batch(cases, provider, max_repair_attempts=repairs, progress=False)
        st.write(f"Triaged {len(results)} cases in {time.perf_counter() - t0:0.1f}s.")
        status.update(label="Triage complete", state="complete", expanded=False)

    st.session_state["results"] = results


results = st.session_state.get("results")
if not results:
    st.info("Choose a backend in the sidebar and press **Run triage** to begin.")
    st.stop()

report = evaluate(results)


# --------------------------------------------------------------------------- #
# Headline metrics
# --------------------------------------------------------------------------- #
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Cases", report.n_cases)
c2.metric("Valid output", f"{report.success_rate:.0%}", f"{report.n_ok}/{report.n_cases}")
agreement = report.agreement_rate
c3.metric(
    "Agrees with CFPB",
    f"{agreement:.0%}" if agreement is not None else "n/a",
    f"{report.n_agreed}/{report.n_scored}" if report.n_scored else None,
)
c4.metric("Mean latency", f"{report.mean_latency:0.2f}s")
c5.metric("Hours saved / 1k cases", f"{report.hours_saved_per_1k_cases:0.0f}")

if report.repaired:
    st.caption(
        f"{report.repaired} case(s) returned invalid output first time and were "
        "recovered by feeding the validation error back to the model."
    )

st.divider()


# --------------------------------------------------------------------------- #
# Queue
# --------------------------------------------------------------------------- #
ok_results = [r for r in results if r.ok]
failed = [r for r in results if not r.ok]

rows = []
for r in ok_results:
    assert r.result is not None
    rows.append(
        {
            "case_id": r.case.case_id,
            "urgency": r.result.urgency.value,
            "category": r.result.category.value,
            "amount": r.result.monetary_amount,
            "review": r.result.requires_human_review,
            "confidence": r.result.confidence,
            "summary": r.result.summary,
            "company": r.case.company,
            "cfpb_product": r.case.true_product,
        }
    )

df = pd.DataFrame(rows)

left, right = st.columns([2, 3], gap="large")

with left:
    st.subheader("Queue")

    if not df.empty:
        f1, f2 = st.columns(2)
        sel_urgency = f1.multiselect(
            "Urgency", sorted(df["urgency"].unique(), key=lambda u: URGENCY_ORDER.get(u, 9))
        )
        sel_category = f2.multiselect("Category", sorted(df["category"].unique()))
        only_review = st.checkbox("Only cases flagged for human review")

        view = df.copy()
        if sel_urgency:
            view = view[view["urgency"].isin(sel_urgency)]
        if sel_category:
            view = view[view["category"].isin(sel_category)]
        if only_review:
            view = view[view["review"]]

        view = view.sort_values(
            by=["urgency", "confidence"],
            key=lambda s: s.map(URGENCY_ORDER) if s.name == "urgency" else s,
            ascending=[True, True],
        )

        st.caption(f"{len(view)} of {len(df)} cases")
        st.dataframe(
            view[["case_id", "urgency", "category", "amount", "review", "confidence"]],
            use_container_width=True,
            hide_index=True,
            height=420,
        )

        options = view["case_id"].tolist()
        chosen = st.selectbox("Open case", options) if options else None
    else:
        chosen = None
        st.warning("No cases produced valid output.")

with right:
    st.subheader("Case detail")
    if chosen:
        r = next(x for x in ok_results if x.case.case_id == chosen)
        assert r.result is not None
        res, case = r.result, r.case

        colour = URGENCY_COLOUR.get(res.urgency.value, "#444")
        st.markdown(
            f"<span style='background:{colour};color:white;padding:2px 10px;"
            f"border-radius:10px;font-size:0.8rem'>{res.urgency.value.upper()}</span>"
            f" &nbsp; **{res.category.value.replace('_', ' ').title()}**"
            f" &nbsp; · &nbsp; confidence {res.confidence:.0%}",
            unsafe_allow_html=True,
        )

        if res.requires_human_review:
            st.warning("Flagged for human review.", icon="⚑")

        st.markdown("**Summary**")
        st.write(res.summary)

        d1, d2, d3 = st.columns(3)
        d1.metric("Amount", f"${res.monetary_amount:,.2f}" if res.monetary_amount else "none stated")
        d2.metric("Company", case.company[:22] or "unknown")
        d3.metric("Received", case.date_received or "unknown")

        st.markdown(f"**Alleged issue** · {res.alleged_issue}")
        if res.consumer_requested_remedy:
            st.markdown(f"**Requested remedy** · {res.consumer_requested_remedy}")

        with st.expander("Original narrative", expanded=False):
            st.write(case.narrative)

        with st.expander("Ground truth and model output", expanded=False):
            st.caption("CFPB's own labels, withheld from the model:")
            st.json(
                {
                    "product": case.true_product,
                    "issue": case.true_issue,
                    "company_response": case.true_company_response,
                }
            )
            st.caption("Model output after validation:")
            st.json(res.model_dump(mode="json"))
    else:
        st.info("Select a case from the queue.")


# --------------------------------------------------------------------------- #
# Failures
# --------------------------------------------------------------------------- #
if failed:
    st.divider()
    st.subheader(f"Invalid output ({len(failed)})")
    st.caption(
        "Cases where the model never produced a record that satisfied the schema. "
        "These are counted, not hidden, because the failure rate determines whether "
        "the tool can be trusted in a live queue."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "case_id": r.case.case_id,
                    "failure_mode": r.failure_mode.value,
                    "detail": r.error_detail[:140],
                    "attempts": r.attempts,
                }
                for r in failed
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
