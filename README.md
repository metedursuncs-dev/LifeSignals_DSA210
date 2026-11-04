# Life Signals

> Can my passive digital footprint reveal the phases of my life — and tell when I'm under stress?

A personal data science project built entirely on data from my own life: bank transactions, music listening history, daily step count, physical activity and phone usage. Instead of describing *what* I do, the project asks whether these signals, combined, carry information about *how my life is going*.

## Research Questions

**1. Life phase detection (exploratory)**
Applying change-point detection to multi-year behavioural data, can an algorithm segment my life into distinct phases without being told where they are? How well do the detected breakpoints line up with real milestones (starting university, jobs, summer breaks), and which milestones left no trace in the data at all?

**2. Stress detection (predictive)**
Using only passive signals, can a model distinguish exam weeks from regular weeks? Exam periods come from the academic calendar, which gives clean, objective labels. Which signals are the strongest giveaways: late-night listening, food delivery spending, a drop in exercise or daily steps, screen time?

The two parts connect: phases found in historical data (Q1) suggest which features matter, and those features are then tested on data collected during this semester (Q2).

## Data Sources

| Source | Content | Time span | Status |
|---|---|---|---|
| Bank statements | Transactions: date, amount, merchant | Multi-year | ✅ Received |
| Spotify extended streaming history | Every play: timestamp, track, artist, duration, skips | Dec 2024 – Nov 2026 (~43.6k plays) | ✅ Received |
| Step count | Daily steps from phone / health app | Multi-year (if history is kept) | ⬜ To export |
| Activity / sports | Workouts: type, duration, time of day | TBD | ⬜ Requested |
| Screen time | Daily usage per app | This semester (logged forward) | ⬜ Logging |
| Academic calendar | Exam weeks → labels for Q2 | Full university period | ⬜ To compile |
| Life milestones | Known turning points → ground truth for Q1 | Multi-year | ⬜ To compile |

## Privacy

This repository contains **no raw personal data**.

- Everything under `data/raw/` and `data/interim/` is excluded via `.gitignore`.
- Only aggregated, daily-level features are committed (e.g. "food delivery spend: 2.1× personal median"), never individual transactions, merchant names or account details.
- Monetary values are normalised relative to my own baseline rather than shown as absolute amounts.

## Repository Structure

```
life-signals/
├── data/
│   ├── raw/            # original exports (git-ignored)
│   ├── interim/        # parsed per-source tables (git-ignored)
│   └── processed/      # anonymised daily feature table (committed)
├── notebooks/          # exploration and figures
├── src/
│   ├── loaders/        # one parser per data source → common schema
│   ├── features/       # daily feature engineering
│   └── models/         # change-point detection, classifiers
├── reports/figures/
└── README.md
```

## Roadmap

- [ ] **Phase 0 — Setup:** repo, privacy rules, request all data exports
- [ ] **Phase 1 — Ingestion:** a loader per source, unified daily table
- [ ] **Phase 2 — Exploration:** per-source EDA, data quality and gaps
- [ ] **Phase 3 — Life phases:** change-point detection, comparison with milestones
- [ ] **Phase 4 — Stress detection:** labelling, feature engineering, classification and feature importance
- [ ] **Phase 5 — Write-up:** final report and figures

## Limitations (to be expanded)

- n = 1: findings describe one person and are not meant to generalise.
- Data sources cover different time spans; some signals exist only for recent periods.
- Exam weeks are a proxy for stress, not a direct measure of it.
