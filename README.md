# USDA.gov Web Engagement & Self-Service Intelligence — Group 1

Final project: a two-layer analysis of USDA.gov web usage (8 Sep 2025 – 7 Sep 2026):

1. **System-wide descriptive analysis** of seven USDA.gov content areas (traffic trends, visitors, engagement).
2. **Predictive analysis** of the factors linked to engagement and self-service on the six core pages
   (Homepage, Press Releases, Radio, Product of USA, Grants and Loans, Veterans), after separating
   likely automated traffic from genuine users. The drivers are turned into **user profiles**, each paired
   with a recommended service or AI-enabled support action.

Deliverables: a Streamlit app with a Groq-powered strategy assistant (`app.py`), cleaned datasets,
documented code, figures, the briefing booklet (PDF) and the executive deck.

---

## Repository layout

```
app.py                      Streamlit app (7 views + AI Strategy Assistant)
requirements.txt            Python dependencies
DEPLOYED_URL.txt            Deployed app URL and access credentials
.streamlit/config.toml      App theme
.streamlit/secrets.toml.example   Template for the Groq key (real file is git-ignored)
src/clean_data.py           Step 1 – parse and clean the raw GA4 export
src/analysis.py             Step 2 – bot screening, model, validation, profiles, friction map
src/figures.py              Step 3 – static figures for the booklet and deck
data/USDA_Dataset_Raw.xlsx  Raw data (as provided)
data/usda_clean.csv         Clean long-format data (area × day × country × device)
data/usda_scored.csv        Clean data + bot-screening scores and flags
data/model_frame.csv        Human traffic, six core pages, model features
data/results.json           All headline results (read by the app)
data/recommendations.json   Profile recommendations and AI roadmap (read by the app)
data/user_profiles.csv      Profile metrics and tiers
data/friction_map.csv       Engagement and friction metrics by area × device × origin
data/glm_coefficients.csv   Logistic-regression coefficients and odds ratios
data/bot_flagged_groups.csv Largest flagged traffic groups
figures/*.png               Charts used in the booklet and deck
```

## Reproduce the analysis

```bash
pip install -r requirements.txt
python src/clean_data.py    # -> data/usda_clean.csv
python src/analysis.py      # -> scored data, model results, profiles, friction map
python src/figures.py       # -> figures/*.png
streamlit run app.py        # open http://localhost:8501
```
Runtime is under one minute on a laptop. All random steps use `random_state=42`.

## Run and deploy the app

1. Push this folder to a GitHub repository (public or private).
2. Go to <https://share.streamlit.io> → **Create app** → pick the repo, branch and `app.py`.
3. In **Advanced settings → Secrets**, paste:
   ```toml
   GROQ_API_KEY = "gsk_..."
   GROQ_MODEL = "openai/gpt-oss-120b"
   # APP_PASSWORD = "..."   # optional access password
   ```
4. Deploy, then put the URL (and the password, if set) in `DEPLOYED_URL.txt`.

The assistant uses Groq's `openai/gpt-oss-120b` by default and falls back to `openai/gpt-oss-20b`
and `qwen/qwen3.6-27b` (Groq retired its Llama 3.x chat models on 16 Aug 2026). If no key is set or
Groq is unreachable, it answers from a built-in rule-based playbook so the live demo never fails.

---

## Technical execution

### 1. Data cleaning (`src/clean_data.py`)
* The workbook has one sheet per content area. Each is a GA4 "free form" export: 5 comment lines,
  a **device header row**, a **metric header row**, a grand-total row, then one row per
  page title × month × day × country.
* Device blocks appear in **different orders** across sheets (some start with mobile), so columns
  are mapped by reading both header rows, never by position. Each row is reshaped to long format
  (one row per device).
* **Year inference:** the export has month and day only. The window is 8 Sep 2025 – 8 Sep 2026, so
  Oct–Dec → 2025, Jan–Aug → 2026, Sep 9–30 → 2025, Sep 1–7 → 2026. Sep 8 is ambiguous (128 rows) and is
  assigned to 2025 and flagged in `date_ambiguous`.
* Page-title variants (e.g. "USA | USDA" vs "Product of USA | USDA") are merged; counts are summed and
  per-session averages are session-weighted. Garbled titles and country names caused by encoding errors
  are repaired. Device rows with zero sessions are dropped.
* Countries are mapped to regions (United States, Canada & Mexico, Latin America & Caribbean,
  Europe & Central Asia, Asia-Pacific, Africa & Middle East).
* Result: **36,502 rows**, 211 countries, **15.2 million sessions**.

### 2. Separating bots from genuine users (`screen_bots` in `src/analysis.py`)
GA4 exports contain no verified bot labels, so we flag *likely* automated traffic using behaviour
(Tan & Kumar 2002; Doran & Gokhale 2011) and an unsupervised anomaly detector (Liu, Ting & Zhou 2008).
The unit is one content area × day × country × device row. Rules only judge rows with ≥200 sessions.

| Rule | Condition |
|---|---|
| Volume spike | sessions ≥ 10× the median day for that area/country/device |
| No returning users | returning users < 1% of users |
| Very short sessions | average session duration < 10 s |
| Very low engagement | engagement rate < 10% |
| Single page + exit | ≤ 1.1 views per session and exit rate ≥ 95% |
| One new user per session | users ÷ sessions ≥ 0.98 |

An **Isolation Forest** (300 trees, 3% contamination, weighted by √sessions) scores each row on
log sessions, log duration, returning share, views/session, events/session, exit rate, spike ratio and
users/session.

**Flag = 3 or more rules, or 2 rules plus an Isolation Forest anomaly.**

Outcome: 50% of sessions (7.6M) flagged, 98% of them on the Radio page (Singapore, China, US, Vietnam
desktop, April–August 2026). Engagement rises from **38% (raw) to 55% (human)**, and the human mobile
share is **38%** vs 19% in raw data. Flags mean *potentially automated*, not confirmed bots.

### 3. Predictive model
* **Target:** engaged sessions out of total sessions per row (GA4 engaged session = 10+ s, 2+ views or a
  key event). With no task-completion events in the data, engagement is the proxy for self-service.
* **Model:** quasi-binomial logistic regression (GLM, logit link, weighted by sessions, dispersion
  estimated by Pearson χ²) on human traffic for the six core pages: 34,458 rows, 7.57M sessions.
* **Candidate predictors:** content area, device, content area × device, visitor region, season, weekend,
  returning-visitor share. Session duration and views per session are **excluded** because GA4 uses them
  to define an engaged session (target leakage).
* **Driver ranking:** each factor is dropped in turn; importance = share of the explained deviance lost.
  Content area 36.6%, device 11.4%, region 10.8%, returning share 8.3%, area × device 5.2%,
  season 2.6%, weekend 1.0%. Deviance pseudo-R² = 0.26.
* **Benchmark:** random forest regressor (400 trees, min leaf 20, sessions-weighted) on the same features.

### 4. Validation

| Model | Temporal holdout MAE (train Sep–May, test Jun–Sep) | Holdout session AUC | 5-fold CV AUC |
|---|---|---|---|
| Baseline (average rate) | 0.199 | 0.500 | 0.500 |
| Logistic regression | 0.203 | 0.589 | 0.639 ± 0.016 |
| Random forest | 0.171 | 0.635 | 0.667 ± 0.016 |

Session AUC counts each engaged session as a positive and each non-engaged session as a negative,
scored by the row's prediction. Season is excluded from the temporal test (summer is not in the
training months).

The random forest predicts better and is the recommended scoring engine. The logistic regression is used
to **rank and explain** drivers; both rank content area and returning share near the top. In the summer
holdout the logistic model does not beat the baseline on MAE, which reflects the summer traffic shift and
residual automated Radio traffic. These are reported as limitations.

### 5. Profiles and friction map
Profiles follow the ranked drivers (content area → device → origin) and are tiered by engagement:
Well served ≥ 60%, Partially served 45–60%, Underserved < 45%. The friction map compares each
area × device × origin cell with the 55% average and estimates **engaged sessions lost** against it.

### Limitations
* Aggregated GA4 data: no individual users, journeys or task completion.
* Counts appear rounded to multiples of ~14 (GA4 thresholding or sampling); small cells are noisy.
* Row sums can exceed GA4's deduplicated grand totals (for example, Radio sessions); we use row sums
  consistently.
* Bot flags are probabilistic; some automated Radio traffic (China desktop) likely remains.

## References
* Doran, D., & Gokhale, S. S. (2011). Web robot detection techniques: overview and limitations. *Data Mining and Knowledge Discovery, 22*(1–2), 183–210.
* Google. (n.d.). [GA4] Engagement rate and bounce rate. *Analytics Help*.
* Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *Proc. IEEE ICDM*, 413–422.
* Nielsen, J. Success rate: the simplest usability metric. *Nielsen Norman Group*.
* Tan, P.-N., & Kumar, V. (2002). Discovery of web robot sessions based on their navigational patterns. *Data Mining and Knowledge Discovery, 6*, 9–35.
* U.S. General Services Administration. Digital Analytics Program (analytics.usa.gov).
