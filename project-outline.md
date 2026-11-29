# Project Outline: Alcohol, Habits & My Heart Data
### Ambrose Wilkinson · CSc 301 Scientific Programming & CSc 447 Intro to Machine Learning · Fall 2026

Slide outline for two presentations built on the same Oura ring dataset.
- **Part 1 (CSc 301):** organizing the data and measuring the effects (statistics).
- **Part 2 (CSc 447):** teaching a model to recognize those effects (machine learning).

Status key: ✅ done · 🔜 next / in progress · ⭐ stretch

_(Restored Nov 28 from the Nov 22 version; status marks not yet updated for the ML work done since.)_

---

# PART 1: CSc 301 Scientific Programming

## Slide 1: Title
- "What My Heart Rate Says About My Habits: Six Years of Oura Ring Data"
- Name, course, date

## Slide 2: Introduction (what and why)
- I've worn an Oura ring for 6+ years: heart rate, HRV, sleep, stress, activity
- I self-report habits with **tags**: alcohol (wine, beer, liquor), late meals, CBD, parties, hangovers
- Oura recognizes physical activity well (walking, running) but doesn't flag habits like drinking
- **Question:** how do these habits show up in my heart rate, HRV and sleep, and for how long?
- Two-for-one: the same dataset powers my 447 machine learning project

## Slide 3: The data ✅
- Oura data export: 12 semicolon-separated CSV files
  - `heartrate` (readings every 5 sec to 5 min), `sleepmodel`, `dailysleep`, `dailystress`, `daytimestress`, `tag`, `note`, `stepcount`, `workout`, `activitypredictionsegment`, `vo2max`, `dailysmoothedcardiovascularage`
- Heart rate data starts **Dec 20, 2021**; stress data only starts **Sept 12, 2023**
- **1,657 nights** of sleep in the analysis

## Slide 4: Technologies used ✅
- **Python** in **Jupyter** notebooks
- **pandas:** loading, cleaning, merging, rolling windows
- **NumPy:** least-squares regression done by hand (`np.linalg.lstsq`)
- **SciPy (`stats`):** Welch t-tests
- **Matplotlib:** box plots with jittered points
- **Git / GitHub:** version control

## Slide 5: Organizing the data ✅
- Loaded every CSV into one dictionary of DataFrames; loaded `sleepmodel` separately because some columns were too large to convert to numbers
- Tags stored as JSON lists → parsed and "exploded" to one row per tag
- Time zones: converted all timestamps to UTC so tags line up with heart rate (EDT −04:00 vs. EST −05:00)
- One row per night: kept only the main sleep (`long_sleep`), dropped naps, kept the longer record when a day had two
- Merged in sleep score and stress (stress is blank before Sept 2023)

## Slide 6: Measuring "normal" for me ✅
- Personal baseline = average of the **previous 7 nights** (the current night is excluded; at least 4 nights required)
- For each metric: **change = tonight − baseline**
- Metrics: average and lowest heart rate, HRV, sleep score, deep and REM sleep, efficiency, latency, stress, recovery
- Matching tags to nights: a tag on day D goes with the sleep night dated D+1 (Oura dates sleep by the day you wake up)

## Slide 7: Groups compared ✅
| Group | Nights |
|---|---|
| Night of drinking | 102 |
| 1 night later | 69 |
| 2 nights later | 64 |
| Late meal | 94 |
| CBD | 18 |
| Control (no exposure) | 1,384 |
- A night is counted in only one alcohol group, even when I drank on consecutive days

## Slide 8: Results so far ✅
- **Night of drinking:** heart rate about **+6.7 bpm**, HRV about **−18 ms**, sleep score about −4 points (effect sizes above 1 for heart rate and HRV)
- **1 night later:** the signal flips. Heart rate lower, HRV and sleep score higher (a "rebound"?)
- **2 nights later:** no significant difference from control nights
- Methods: Welch t-test + Cohen's d (effect size); regression to separate alcohol from late meals (50 drinking nights also had a late meal)
- Caveat: about 50 tests were run, so a few small p-values could be chance
- *Visual:* box plots, control vs. drinking nights (heart rate, HRV, sleep score)

## Slide 9: Next steps, part 1: the full timeline 🔜
- **Event-time plot:** days −3 to +3 around each drinking night, showing the average change in heart rate and HRV per day
  - Includes the **day before** as a check: if alcohol is the cause, the night before should look like a normal night
- **Fix the baseline first:** the night after drinking currently includes the drinking night in its own 7-night baseline, which may create part of the "rebound." Measure the whole window against the week before day −3
- Handle overlapping windows: either keep only "clean" drinking nights (no other drinking within ±3 days) or keep one-group-per-night. Report how many nights each choice leaves
- Fix the `alcohol_days` condition in cell 3 (the `"..." or "..." in tags` expression)

## Slide 10: Next steps, part 2: correlations 🔜
- Correlation matrix of the change columns (which metrics move together?)
- **Amount:** do days with more alcohol tags (e.g., wine *and* beer) show bigger changes? A bigger effect with more drinking is strong evidence the link is real

## Slide 11: Next steps, part 3: errors and approximations 🔜
- **Measurement error:** ring off, charging, sparse nights. How many nights were dropped, and why?
- **Label error:** drinking nights I forgot to tag are hiding in the control group, which blurs the comparison
- **Approximations in the method:** the 7-night baseline, the 4-night minimum, the D → D+1 matching rule
- **Sensitivity analysis:** rerun with 14- and 28-night baselines. Does the alcohol effect hold?
- **Uncertainty:** confidence intervals (bootstrap or standard errors) on the effect sizes

## Slide 12: Side analysis: stress 🔜
- Compare Oura's daily stress score around drinking nights (Sept 2023 onward only; report how many drinking nights that covers)
- Decide which day to match: day D (the day I drank) or D+1 (the day after)
- Caveat: Oura's stress score may be calculated from the same heart rate and HRV signals, so check Oura's documentation and state this as a limitation

## Slide 13: Limitations
- Single subject: the results describe me, not people in general
- Self-reported tags: some drinking is missing, and the timing is approximate
- Correlation, not proven cause

## Slide 14: Takeaways + bridge to 447
- Drinking leaves a clear, measurable signal on the same night that fades within about two nights
- **Bridge:** if the statistics can see it, can a model learn to see it, and find the nights I didn't tag?

---

# PART 2: CSc 447 Intro to Machine Learning

> Starts from the `nights` table built in 301. Presentation: 6–7 min + charts.

## Slide 1: Title
- "Can a Model Tell When I've Been Drinking? Classifying Nights from Oura Ring Data"

## Slide 2: Recap from 301 (one slide)
- Labeled nights from tags, changes from a personal baseline, a strong same-night effect that fades
- Show the event-time plot (days −3 to +3) as the motivating figure

## Slide 3: The ML questions
1. Can a model tell a drinking night from a normal night? (Path A)
2. Can it tell *how many days* after drinking a night is? (Path B)
3. Can it find drinking I didn't tag? (Path C)

## Slide 4: Data and features
- One row per night; features = the change columns (heart rate, HRV, sleep stages, efficiency, latency, sleep score)
- Labels from the −3 … +3 window around drinking nights, plus control
- **Other data as extra features or competing explanations:** steps and activity, workouts, VO2 max / cardiovascular age, stress (Sept 2023 onward only)
- Redundant features (average vs. lowest heart rate are likely highly correlated) → connects to PCA

## Slide 5: Design decisions
- **Split by time, not at random**
- **Fit scaling on the training set only**
- **Metrics:** macro-F1, precision/recall, confusion matrix (accuracy alone is misleading)
- **Class imbalance:** balanced class weights
- **Day-of-week feature:** run with and without it
- **Late-meal overlap:** decide using the 301 regression

## Slide 6: Path A: drinking night vs. normal night
- Logistic regression (ML 12) → random forest (ML 20), compared against an "always no" baseline
- Feature importance; PCA plot of nights colored by group

## Slide 7: Path B: how long does the effect last?
- Multiclass (ML 07): night before, night of drinking, +1, +2, (+3), control
- Deliverable: confusion matrix showing where the model loses track of the lag

## Slide 8: Path C: finding untagged drinking
- Train on Path A, then score the control nights
- Highest-scoring control nights = candidates; check against `note.csv` and party/hangover tags

## Slide 9: Stretch (pick one) ⭐
- **D: full overnight heart-rate curve** (small neural network / 1D CNN, ML 23–26)
- **E: synthetic data** (SMOTE or noise first, GAN if time allows, ML 36)

## Slide 10: Results
## Slide 11: Limitations & ethics (single subject, noisy labels, privacy, not a medical tool)
## Slide 12: Takeaways
