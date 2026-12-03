"""
USDA.gov Web Engagement Intelligence - Group 1
Interactive analytics application + Strategic AI assistant (Groq).

Run locally:   streamlit run app.py
Secrets:       .streamlit/secrets.toml  ->  GROQ_API_KEY = "gsk_..."
               (optional) GROQ_MODEL = "openai/gpt-oss-120b"
               (optional) APP_PASSWORD = "..."   # protects the app
"""
from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT = Path(__file__).parent


def find_data_dir() -> Path:
    """Locate the folder holding the app's data files, wherever it landed in
    the repo (data/, the repo root, or a nested upload folder)."""
    if (ROOT / "data" / "usda_scored.csv").exists():
        return ROOT / "data"
    hits = sorted(ROOT.rglob("usda_scored.csv"), key=lambda p: len(p.parts))
    if hits:
        return hits[0].parent
    files = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                   if p.is_file() and ".git" not in p.parts)
    st.error("Data files not found. `usda_scored.csv` must be in the repository "
             "(ideally in a folder named `data` next to app.py). Files the app "
             "can see:")
    st.code("\n".join(files[:200]) or "(none)")
    st.stop()

CORE = ["Grants and Loans", "Veterans", "Homepage", "Press Releases",
        "Product of USA", "Radio"]
BLUE, ORANGE, GREEN, YELLOW, RED = "#257de0", "#f47230", "#008a17", \
    "#f2a600", "#ec4647"
TIER_COLOR = {"Well served": GREEN, "Partially served": YELLOW,
              "Underserved": RED}
# Groq retired the Llama 3.x chat models on 16 Aug 2026; these are the
# recommended replacements. Override with GROQ_MODEL in secrets if needed.
DEFAULT_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b",
                  "qwen/qwen3.6-27b"]

st.set_page_config(page_title="USDA.gov Engagement Intelligence | Group 1",
                   page_icon="🌾", layout="wide")
DATA = find_data_dir()


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def secret(name, default=None):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:  # no secrets file
        return os.environ.get(name, default)


def gate():
    """Optional password gate (set APP_PASSWORD in secrets)."""
    pw = secret("APP_PASSWORD")
    if not pw or st.session_state.get("authed"):
        return
    st.title("USDA.gov Engagement Intelligence")
    entered = st.text_input("Access password", type="password")
    if entered == pw:
        st.session_state.authed = True
        st.rerun()
    elif entered:
        st.error("Incorrect password.")
    st.stop()


@st.cache_data
def load():
    scored = pd.read_csv(DATA / "usda_scored.csv", parse_dates=["date"])
    mf = pd.read_csv(DATA / "model_frame.csv", parse_dates=["date"])
    res = json.loads((DATA / "results.json").read_text())
    rec = json.loads((DATA / "recommendations.json").read_text())
    prof = pd.read_csv(DATA / "user_profiles.csv")
    fr = pd.read_csv(DATA / "friction_map.csv")
    coefs = pd.read_csv(DATA / "glm_coefficients.csv", index_col=0)
    return scored, mf, res, rec, prof, fr, coefs


@st.cache_resource
def glm(mf: pd.DataFrame):
    f = ("engagement_rate ~ C(content_area, Treatment('Homepage'))"
         " * C(device_grp, Treatment('desktop'))"
         " + C(region, Treatment('United States'))"
         " + C(season, Treatment('Fall')) + is_weekend + returning_level")
    return smf.glm(f, data=mf, family=sm.families.Binomial(),
                   var_weights=mf["sessions"]).fit(scale="X2")


def rate(g):
    return g["engaged_sessions"].sum() / max(g["sessions"].sum(), 1)


def kpi(col, label, value, help_=None):
    col.metric(label, value, help=help_)


def fmt_m(x):
    return f"{x/1e6:.2f}M" if x >= 1e6 else f"{x/1e3:.0f}K"


gate()
scored, mf, R, REC, PROF, FR, COEFS = load()
model = glm(mf)

# ----------------------------------------------------------------------
# sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌾 USDA.gov Engagement Intelligence")
    st.caption("Group 1 · Final project · Data: GA4 export, "
               "8 Sep 2025 – 7 Sep 2026")
    st.divider()
    st.markdown("**Filters** (Overview & Bot views)")
    areas = st.multiselect("Content areas", sorted(scored.content_area.unique()),
                           default=sorted(scored.content_area.unique()))
    d0, d1 = scored.date.min().date(), scored.date.max().date()
    dr = st.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
    traffic = st.radio("Traffic", ["Likely human", "All traffic",
                                   "Likely automated"], index=0)
    st.divider()
    st.caption("Engagement rate = engaged sessions ÷ sessions (GA4: 10+ s, "
               "2+ views, or a key event). Used as the proxy for "
               "self-service success.")

if isinstance(dr, tuple) and len(dr) == 2:
    start, end = pd.Timestamp(dr[0]), pd.Timestamp(dr[1])
else:
    start, end = scored.date.min(), scored.date.max()
view = scored[scored.content_area.isin(areas) & scored.date.between(start, end)]
if traffic != "All traffic":
    view = view[view.traffic_class == traffic]

# ----------------------------------------------------------------------
# header
# ----------------------------------------------------------------------
st.title("USDA.gov Web Engagement & Self-Service Intelligence")
bs = R["bot_summary"]
c = st.columns(5)
kpi(c[0], "Total sessions analysed", fmt_m(bs["total_sessions"]))
kpi(c[1], "Flagged as likely automated", f"{bs['flagged_share']:.0%}",
    "Rule-based screening + Isolation Forest")
kpi(c[2], "Engagement, raw data", f"{bs['engagement_all']:.0%}")
kpi(c[3], "Engagement, human traffic", f"{bs['engagement_human']:.0%}",
    "After removing likely automated traffic")
kpi(c[4], "Human traffic on mobile",
    f"{R['overview']['human_device_share']['mobile']:.0%}",
    f"vs {R['overview']['device_share']['mobile']:.0%} in raw data")

tabs = st.tabs(["📊 Overview", "🤖 Bot screening", "🔮 Predictive drivers",
                "👥 User profiles", "🧭 Friction map", "💬 AI Strategy Assistant",
                "ℹ️ Method & data"])

# ----------------------------------------------------------------------
# 1. OVERVIEW
# ----------------------------------------------------------------------
with tabs[0]:
    st.subheader("System-wide overview: seven USDA.gov content areas")
    if view.empty:
        st.warning("No data for these filters.")
    else:
        c = st.columns(4)
        kpi(c[0], "Sessions", fmt_m(view.sessions.sum()))
        kpi(c[1], "Engagement rate", f"{rate(view):.1%}")
        kpi(c[2], "US share", f"{view.loc[view.is_us==1,'sessions'].sum()/view.sessions.sum():.0%}")
        kpi(c[3], "Returning-visitor share",
            f"{view.returning_users.sum()/max(view.total_users.sum(),1):.0%}")

        mon = (scored[scored.content_area.isin(areas)
                      & scored.date.between(start, end)]
               .groupby(["year_month", "traffic_class"]).sessions.sum()
               .reset_index())
        fig = px.line(mon, x="year_month", y="sessions", color="traffic_class",
                      markers=True, color_discrete_map={
                          "Likely human": BLUE, "Likely automated": ORANGE},
                      labels={"year_month": "", "sessions": "Sessions",
                              "traffic_class": ""},
                      title="Monthly sessions: human vs likely automated")
        fig.update_layout(hovermode="x unified", height=380)
        st.plotly_chart(fig, width="stretch")
        st.caption("Automated traffic surges April–August 2026 (Radio page). "
                   "The human spike in October 2025 is concentrated on the US "
                   "homepage (1–3 Oct).")

        a, b = st.columns(2)
        ar = (view.groupby("content_area")
              .apply(lambda g: pd.Series({"sessions": g.sessions.sum(),
                                          "engagement": rate(g)}),
                     include_groups=False).reset_index()
              .sort_values("engagement"))
        fig = px.bar(ar, x="engagement", y="content_area", orientation="h",
                     text=ar.engagement.map("{:.0%}".format),
                     hover_data={"sessions": ":,"},
                     labels={"engagement": "Engagement rate",
                             "content_area": ""},
                     title="Engagement by content area",
                     color_discrete_sequence=[BLUE])
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        a.plotly_chart(fig, width="stretch")

        dv = view.groupby("device").sessions.sum().reset_index()
        fig = px.pie(dv, names="device", values="sessions", hole=.55,
                     title="Sessions by device",
                     color_discrete_sequence=[BLUE, ORANGE, "#00b894",
                                              YELLOW])
        b.plotly_chart(fig, width="stretch")

        top = (view.groupby("country")
               .apply(lambda g: pd.Series({"sessions": g.sessions.sum(),
                                           "engagement": rate(g)}),
                      include_groups=False)
               .sort_values("sessions", ascending=False).head(12)
               .reset_index())
        fig = px.bar(top, x="country", y="sessions",
                     hover_data={"engagement": ":.1%"},
                     text=top.engagement.map("{:.0%}".format),
                     title="Top countries by sessions (label = engagement rate)",
                     color_discrete_sequence=[BLUE])
        st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------
# 2. BOTS
# ----------------------------------------------------------------------
with tabs[1]:
    st.subheader("Separating genuine users from automated traffic")
    st.markdown(
        "No verified bot labels exist in GA4 exports, so each "
        "**content area × day × country × device** row is screened with six "
        "behavioural rules plus an **Isolation Forest**. A row is flagged "
        "*likely automated* when **3+ rules** fire, or **2 rules** fire and the "
        "Isolation Forest also marks it anomalous. Rules only judge rows with "
        "≥200 sessions.")
    rules = pd.DataFrame({
        "Rule": ["Volume spike (≥10× normal day)", "No returning users (<1%)",
                 "Very short sessions (<10 s)", "Very low engagement (<10%)",
                 "Single page + exit (≤1.1 views, ≥95% exit)",
                 "One new user per session (users/sessions ≥0.98)"],
        "Sessions hit": list(R["rule_hits_sessions"].values())})
    a, b = st.columns([1, 1.3])
    a.dataframe(rules.style.format({"Sessions hit": "{:,}"}),
                hide_index=True, width="stretch")
    ba = pd.Series(R["bot_by_area"]).sort_values().reset_index()
    ba.columns = ["Content area", "Share flagged"]
    fig = px.bar(ba, x="Share flagged", y="Content area", orientation="h",
                 text=ba["Share flagged"].map("{:.1%}".format),
                 color_discrete_sequence=[ORANGE],
                 title="Share of sessions flagged, by content area")
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    b.plotly_chart(fig, width="stretch")

    g = pd.DataFrame(R["bot_top_groups"])
    g["engagement_rate"] = g.engagement_rate.map("{:.1%}".format)
    st.markdown("**Largest flagged traffic groups**")
    st.dataframe(g.rename(columns={"content_area": "Content area",
                                   "country": "Country", "device": "Device",
                                   "sessions": "Sessions",
                                   "engaged": "Engaged", "days": "Days flagged",
                                   "first": "First", "last": "Last",
                                   "engagement_rate": "Engagement"}),
                 hide_index=True, width="stretch")

    st.markdown("**Explore daily rows** (bubble size = sessions)")
    area = st.selectbox("Content area", sorted(scored.content_area.unique()),
                        index=sorted(scored.content_area.unique()).index("Radio"))
    sub = scored[(scored.content_area == area) & (scored.sessions >= 50)]
    fig = px.scatter(sub, x="date", y="engagement_rate", size="sessions",
                     color="traffic_class", hover_data=["country", "device",
                                                        "sessions",
                                                        "rule_score"],
                     color_discrete_map={"Likely human": BLUE,
                                         "Likely automated": ORANGE},
                     labels={"engagement_rate": "Engagement rate", "date": "",
                             "traffic_class": ""}, size_max=40, height=420)
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    st.info("Flags mark *potentially* automated traffic, not confirmed bots. "
            "Some residual automated traffic likely remains in Radio "
            "(e.g. China desktop) and is noted as a limitation.")

# ----------------------------------------------------------------------
# 3. DRIVERS
# ----------------------------------------------------------------------
with tabs[2]:
    st.subheader("What predicts engagement and self-service?")
    st.markdown(
        "Binomial (quasi-binomial) logistic regression on **human traffic** for "
        "the six core pages, weighted by sessions; benchmarked against a "
        "random forest. Importance = share of explained deviance lost when the "
        "factor is removed.")
    fi = pd.DataFrame(R["factor_importance_glm"]).sort_values(
        "share_of_explained")
    a, b = st.columns([1.2, 1])
    fig = px.bar(fi, x="share_of_explained", y="factor", orientation="h",
                 text=fi.share_of_explained.map("{:.1%}".format),
                 color_discrete_sequence=[BLUE],
                 labels={"share_of_explained": "Share of explained deviance",
                         "factor": ""},
                 title="Ranked drivers (logistic regression)")
    fig.update_xaxes(tickformat=".0%")
    a.plotly_chart(fig, width="stretch")
    v = R["validation_temporal"]; cv = R["validation_cv5_auc"]
    val = pd.DataFrame({
        "Model": ["Baseline (average rate)", "Logistic regression",
                  "Random forest"],
        "Holdout MAE (Jun–Sep 2026)": [v["baseline"]["weighted_MAE"],
                                       v["logistic_glm"]["weighted_MAE"],
                                       v["random_forest"]["weighted_MAE"]],
        "Holdout session AUC": [0.5, v["logistic_glm"]["session_AUC"],
                                v["random_forest"]["session_AUC"]],
        "5-fold CV AUC": [0.5, cv["logistic_glm"]["mean"],
                          cv["random_forest"]["mean"]]})
    b.markdown("**Validation**")
    b.dataframe(val.style.format({"Holdout MAE (Jun–Sep 2026)": "{:.3f}",
                                  "Holdout session AUC": "{:.3f}",
                                  "5-fold CV AUC": "{:.3f}"}),
                hide_index=True, width="stretch")
    b.caption("Random forest predicts slightly better; logistic regression is "
              "kept for ranking because its effects are interpretable. Both "
              "agree on content area and returning-visitor share as top "
              "drivers.")
    rfi = pd.Series(R["factor_importance_rf"]).reset_index()
    rfi.columns = ["Factor", "RF importance"]
    b.dataframe(rfi.style.format({"RF importance": "{:.1%}"}),
                hide_index=True, width="stretch")

    o = R["observed"]["by_area_device"]
    ad = pd.DataFrame([{"Content area": k.split(" | ")[0],
                        "Device": k.split(" | ")[1], "Engagement": val_}
                       for k, val_ in o.items()])
    fig = px.bar(ad[ad.Device != "tablet"], x="Content area", y="Engagement",
                 color="Device", barmode="group",
                 color_discrete_map={"desktop": BLUE, "mobile": ORANGE},
                 text_auto=".0%", category_orders={"Content area": CORE},
                 title="Engagement by content area × device (human traffic)")
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### What-if: predicted engagement for a visitor segment")
    c = st.columns(6)
    w_area = c[0].selectbox("Content area", CORE, index=2)
    w_dev = c[1].selectbox("Device", ["desktop", "mobile", "tablet"])
    w_reg = c[2].selectbox("Region", sorted(mf.region.unique()),
                           index=sorted(mf.region.unique()).index("United States"))
    w_sea = c[3].selectbox("Season", ["Fall", "Winter", "Spring", "Summer"])
    w_wk = c[4].selectbox("Day type", ["Weekday", "Weekend"])
    w_ret = c[5].slider("Returning visitors %", 0, 80, 25)
    x = pd.DataFrame([{"content_area": w_area, "device_grp": w_dev,
                       "region": w_reg, "season": w_sea,
                       "is_weekend": int(w_wk == "Weekend"),
                       "returning_level": w_ret / 10}])
    p = float(model.predict(x).iloc[0])
    tier = ("Well served" if p >= .60 else "Partially served" if p >= .45
            else "Underserved")
    st.metric("Predicted engagement (self-service proxy)", f"{p:.0%}",
              f"{(p - R['overall_human_core_rate'])*100:+.1f} pts vs average")
    st.markdown(f"Tier: **:{'green' if tier=='Well served' else 'orange' if tier=='Partially served' else 'red'}[{tier}]**")

    with st.expander("Odds ratios (logistic regression coefficients)"):
        t = COEFS.copy()
        t.index = (t.index.str.replace(r"C\((\w+), Treatment\('[^']+'\)\)\[T\.",
                                       r"\1 = ", regex=True)
                   .str.replace("]", "", regex=False))
        st.dataframe(t[["odds_ratio", "p"]].style.format(
            {"odds_ratio": "{:.2f}", "p": "{:.3g}"}), width="stretch")
        st.caption("Reference levels: Homepage, desktop, United States, Fall, "
                   "weekday. Returning level = per +10 pts returning share.")

# ----------------------------------------------------------------------
# 4. PROFILES
# ----------------------------------------------------------------------
with tabs[3]:
    st.subheader("User profiles built from the predictive drivers")
    P = PROF.sort_values("observed_rate", ascending=False)
    fig = px.bar(P.sort_values("observed_rate"), x="observed_rate",
                 y="profile", orientation="h", color="tier",
                 color_discrete_map=TIER_COLOR,
                 text=P.sort_values("observed_rate").observed_rate.map(
                     "{:.0%}".format),
                 hover_data={"sessions": ":,"},
                 labels={"observed_rate": "Engagement rate", "profile": "",
                         "tier": ""}, height=380)
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    st.plotly_chart(fig, width="stretch")
    pick = st.selectbox("Select a profile", P.profile.tolist())
    r = P[P.profile == pick].iloc[0]
    rc = REC["profiles"][pick]
    c = st.columns(5)
    kpi(c[0], "Engagement", f"{r.observed_rate:.0%}")
    kpi(c[1], "Sessions / yr", fmt_m(r.sessions))
    kpi(c[2], "Mobile share", f"{r.mobile_share:.0%}")
    kpi(c[3], "Bounce rate", f"{r.bounce_rate:.0%}")
    kpi(c[4], "Priority", rc["priority"])
    st.markdown(f"**Who:** {rc['who']}  \n**Why (drivers):** {rc['drivers']}  \n"
                f"**Recommended AI service:** {rc['service']}  \n"
                f"**Action:** {rc['action']}")
    st.dataframe(P[["profile", "tier", "sessions", "observed_rate",
                    "mobile_share", "us_share", "returning", "bounce_rate",
                    "exit_rate"]].style.format({
                        "sessions": "{:,.0f}", "observed_rate": "{:.0%}",
                        "mobile_share": "{:.0%}", "us_share": "{:.0%}",
                        "returning": "{:.0%}", "bounce_rate": "{:.0%}",
                        "exit_rate": "{:.0%}"}),
                 hide_index=True, width="stretch")

# ----------------------------------------------------------------------
# 5. FRICTION
# ----------------------------------------------------------------------
with tabs[4]:
    st.subheader("Content friction map")
    f = FR.copy()
    f["segment"] = f.device_grp.str.title() + " · " + f.origin
    piv = f.pivot_table(index="content_area", columns="segment",
                        values="engagement_rate").reindex(CORE)
    fig = px.imshow(piv, text_auto=".0%", color_continuous_scale="Blues",
                    zmin=.15, zmax=.9, aspect="auto",
                    labels={"color": "Engagement"}, height=420)
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Where engagement is lost** (engaged sessions short of the "
                f"{R['overall_human_core_rate']:.0%} average)")
    show = f[f.lost_engaged_sessions > 0].sort_values(
        "lost_engaged_sessions", ascending=False)
    st.dataframe(show[["content_area", "device_grp", "origin", "sessions",
                       "engagement_rate", "bounce_rate", "exit_rate",
                       "avg_duration_s", "lost_engaged_sessions"]]
                 .style.format({"sessions": "{:,.0f}",
                                "engagement_rate": "{:.0%}",
                                "bounce_rate": "{:.0%}", "exit_rate": "{:.0%}",
                                "avg_duration_s": "{:.0f}",
                                "lost_engaged_sessions": "{:,.0f}"}),
                 hide_index=True, width="stretch")
    st.markdown("#### AI roadmap (prioritised by driver strength)")
    st.dataframe(pd.DataFrame(REC["roadmap"]), hide_index=True,
                 width="stretch")

# ----------------------------------------------------------------------
# 6. AI ASSISTANT
# ----------------------------------------------------------------------
def context_block() -> str:
    prof_lines = "\n".join(
        f"- {r.profile}: engagement {r.observed_rate:.0%}, {r.sessions:,.0f} "
        f"sessions, mobile {r.mobile_share:.0%}, bounce {r.bounce_rate:.0%}, "
        f"tier {r.tier}. Recommended: {REC['profiles'][r.profile]['service']} "
        f"Action: {REC['profiles'][r.profile]['action']} "
        f"Priority: {REC['profiles'][r.profile]['priority']}"
        for r in PROF.itertuples())
    drivers = "\n".join(f"{i+1}. {d['factor']}: {d['share_of_explained']:.1%}"
                        for i, d in enumerate(R["factor_importance_glm"]))
    road = "\n".join(f"{x['rank']}. [{x['driver']}] {x['initiative']}: "
                     f"{x['detail']} ({x['horizon']})" for x in REC["roadmap"])
    v = R["validation_temporal"]
    return f"""PROJECT: USDA.gov web engagement & self-service analysis (Group 1).
DATA: GA4 export, 8 Sep 2025 - 7 Sep 2026, 7 content areas (Homepage, Radio,
Press Releases, Product of USA, Grants and Loans, Veterans, Disaster Resources),
daily rows by country and device. {R['bot_summary']['total_sessions']:,} sessions.
No user-level data and no task-completion events: engagement rate (GA4 engaged
sessions / sessions) is the proxy for self-service success.

BOT SEPARATION: 6 rules (volume spike >=10x, <1% returning, <10 s sessions,
<10% engagement, single page + exit, one new user per session) + Isolation
Forest. Flag = 3+ rules, or 2 rules + Isolation Forest anomaly.
Flagged {R['bot_summary']['flagged_share']:.0%} of sessions (Radio
{R['bot_by_area']['Radio']:.0%} flagged; Singapore, China, US, Vietnam desktop).
Engagement rises from {R['bot_summary']['engagement_all']:.0%} raw to
{R['bot_summary']['engagement_human']:.0%} for human traffic. Human mobile
share {R['overview']['human_device_share']['mobile']:.0%} vs
{R['overview']['device_share']['mobile']:.0%} raw.

MODEL: quasi-binomial logistic regression (sessions-weighted), human traffic,
6 core pages; random forest benchmark. Temporal holdout (Jun-Sep 2026) AUC:
logistic {v['logistic_glm']['session_AUC']:.2f}, RF
{v['random_forest']['session_AUC']:.2f}. Returning-visitor share: odds x
{R['returning_or_per_10pts']:.2f} per +10 pts. Weekend odds x
{R['weekend_or']:.2f}.
RANKED DRIVERS (share of explained deviance):
{drivers}

ENGAGEMENT BY AREA (human): {', '.join(f'{k} {v_:.0%}' for k, v_ in R['observed']['by_area'].items())}
BY REGION: {', '.join(f'{k} {v_:.0%}' for k, v_ in R['observed']['by_region'].items())}

USER PROFILES:
{prof_lines}

AI ROADMAP:
{road}
"""


SYSTEM = """You are the Strategic AI Advisor inside Group 1's USDA.gov web
analytics app. Your audience is USDA executives. Answer ONLY from the project
context below; if something is not in it, say so and suggest how USDA could
measure it. Be concise (under 200 words unless asked for detail), lead with the
answer, use bullet points for actions, and cite numbers from the context.
When asked what to do for a profile or page, name the profile, the recommended
service or support action, the driver that justifies it and its priority.
Never claim bots are confirmed - say 'likely automated'. Engagement is a proxy
for self-service, not measured task completion.

PROJECT CONTEXT:
"""


def offline_answer(q: str) -> str:
    """Rule-based fallback when no Groq key is available."""
    ql = q.lower()
    best, best_score = None, 0
    for name in REC["profiles"]:
        words = [w for w in name.split(" ", 1)[1].lower().split() if len(w) > 4]
        score = sum(w in ql for w in words) + 5 * (name.lower()[:2] in ql.split())
        if score > best_score:
            best, best_score = name, score
    if best:
        name, rc = best, REC["profiles"][best]
        if True:
            r = PROF[PROF.profile == name].iloc[0]
            return (f"**{name}** — engagement {r.observed_rate:.0%} "
                    f"({r.tier}), {r.sessions:,.0f} sessions.\n\n"
                    f"- **Recommended service:** {rc['service']}\n"
                    f"- **Action:** {rc['action']}\n"
                    f"- **Why:** {rc['drivers']}\n- **Priority:** {rc['priority']}")
    if any(w in ql for w in ["bot", "automated", "fake", "singapore", "china"]):
        b = R["bot_summary"]
        return (f"{b['flagged_share']:.0%} of sessions were flagged as likely "
                f"automated (mostly the Radio page: Singapore, China, US and "
                f"Vietnam desktop). Removing them raises engagement from "
                f"{b['engagement_all']:.0%} to {b['engagement_human']:.0%}. "
                "Method: six behavioural rules plus an Isolation Forest.")
    if any(w in ql for w in ["driver", "factor", "predict", "model"]):
        return "Ranked drivers:\n" + "\n".join(
            f"{i+1}. {d['factor']} ({d['share_of_explained']:.1%})"
            for i, d in enumerate(R["factor_importance_glm"]))
    return "AI roadmap (priority order):\n" + "\n".join(
        f"{x['rank']}. **{x['initiative']}** — {x['detail']}"
        for x in REC["roadmap"])


with tabs[5]:
    st.subheader("💬 Strategic AI Assistant")
    key = secret("GROQ_API_KEY")
    with st.expander("Assistant settings", expanded=not key):
        if not key:
            key = st.text_input("Groq API key (not stored)", type="password",
                                help="Or set GROQ_API_KEY in Streamlit secrets")
        model_name = st.text_input("Groq model",
                                   secret("GROQ_MODEL", DEFAULT_MODELS[0]))
        st.caption("Without a key the assistant answers from a built-in "
                   "rule-based playbook (offline mode).")
    st.caption("Try: *Which profile should USDA prioritise first and why?* · "
               "*What service fits the Mobile Homepage Navigator?* · "
               "*How did you separate bots from people?*")
    ex = st.columns(3)
    preset = None
    if ex[0].button("Top 3 priorities for USDA"):
        preset = "What are the top three actions USDA should take, and why?"
    if ex[1].button("Best service for each profile"):
        preset = "Give a one-line recommended service for each user profile."
    if ex[2].button("Explain the bot filtering"):
        preset = "How did the team separate bots from genuine users, and how reliable is it?"

    if "chat" not in st.session_state:
        st.session_state.chat = []
    for m_ in st.session_state.chat:
        with st.chat_message(m_["role"]):
            st.markdown(m_["content"])

    q = st.chat_input("Ask about insights, profiles or recommended actions…") \
        or preset
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            if not key:
                ans = offline_answer(q)
                st.markdown(ans)
            else:
                from groq import Groq
                client = Groq(api_key=key)
                msgs = [{"role": "system", "content": SYSTEM + context_block()}]
                msgs += st.session_state.chat[-8:]
                ans = None
                tried = [model_name] + [m for m in DEFAULT_MODELS
                                        if m != model_name]
                for mname in tried:
                    try:
                        stream = client.chat.completions.create(
                            model=mname, messages=msgs, temperature=0.3,
                            max_tokens=1200, stream=True)
                        ans = st.write_stream(
                            ch.choices[0].delta.content or ""
                            for ch in stream)
                        break
                    except Exception as e:  # model retired, rate limit, etc.
                        err = e
                if ans is None:
                    st.warning(f"Groq unavailable ({err}). Offline answer:")
                    ans = offline_answer(q)
                    st.markdown(ans)
        st.session_state.chat.append({"role": "assistant", "content": ans})
    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()

# ----------------------------------------------------------------------
# 7. METHOD
# ----------------------------------------------------------------------
with tabs[6]:
    st.subheader("Method, data and limitations")
    g = R["glm_summary"]
    st.markdown(f"""
**Data.** One GA4 export (USDA_Dataset_Raw.xlsx), seven sheets, 8 Sep 2025 – 7 Sep 2026,
daily rows by page, country and device. Cleaned to {R['bot_summary']['rows']:,}
content area × day × country × device rows ({R['overview']['countries']} countries).
Year was inferred from month/day; 8 September is ambiguous and assigned to 2025.
Page-title variants were merged; garbled country names repaired.

**Bot screening.** Six rules + Isolation Forest (see Bot screening tab).

**Model.** Quasi-binomial logistic regression of engaged / total sessions on content area,
device, content area × device, visitor region, season, weekend and returning-visitor share,
fitted on {g['n_sessions']:,} human sessions ({g['n_rows']:,} rows); deviance pseudo-R²
{g['pseudo_r2_deviance']:.2f}. Session duration and views per session are **excluded** as
predictors because GA4 uses them to define an engaged session.

**Validation.** Temporal holdout (train Sep 2025–May 2026, test Jun–Sep 2026) and 5-fold CV,
compared with a random forest and an average-rate baseline.

**Limitations.** No user-level or task-completion data (engagement is a proxy);
counts appear rounded to multiples of ~14 (GA4 thresholding); bot flags are
probabilistic; some automated Radio traffic likely remains.
""")
    st.download_button("Download scored dataset (CSV)",
                       scored.to_csv(index=False).encode(),
                       "usda_scored.csv", "text/csv")
