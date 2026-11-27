# Project board

## Goal and scope

Build a small public movie-discovery product and a credible MLE pipeline. Keep a working vertical slice at every phase. Use AI to write code, but record the human decisions about data, metrics, model choice, failure modes, and operating limits.

## Phases and evidence gates

| Phase | Deliverable | Gate | Status |
| --- | --- | --- | --- |
| 1. Data and baseline | Official MovieLens download, audit, global time split, popularity model | Reproducible report; leakage and metric tests | Done |
| 2. Modeling | One personalized model, same evaluation contract, segment analysis | Beats or explains failure against popularity; saved configs and results | Not started |
| 3. Product | Small onboarding flow, recommendation API, feedback events | New person can choose films, see recommendations, and give feedback | Not started |
| 4. Deployment and reliability | Hosted service, health check, model-versioned release and fallback | Smoke test, measured latency, fallback when model unavailable | Not started |
| 5. Monitoring and portfolio | Request/error/latency/feedback dashboard; reproducibility guide | Evidence-based case study and truthful resume bullets | Not started |

## Decision log

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-11-26 | Start with MovieLens 1M and a standard-library popularity baseline | Fast CPU feedback and a clear first benchmark |
| 2026-11-26 | Use a global timestamp cutoff and report exclusions | Prevent future events from entering the training set; make metric scope explicit |
| 2026-11-26 | Do not claim online lift from MovieLens | Ratings lack exposure logs and randomized assignment |

## First measured result

On MovieLens 1M, the global timestamp split produced 800,164 training ratings and 200,045 test ratings. Popularity reached macro Recall@10 = 0.054436 on 1,121 evaluable warm users. The report is generated at `artifacts/baseline_report.json`; it is ignored by Git because it can be reproduced with the two commands in the README. This is a baseline, not a product-quality claim.

## Resources

- Phase 1: ordinary laptop, Python 3.11+, internet to download the ~6 MB MovieLens 1M ZIP, and modest disk/RAM. No GPU or paid cloud account.
- Phase 2: begin on CPU. Use a larger dataset or GPU only if measurements show a need.
- Phase 3 onward: a small hosting account may be needed for a public demo; choose after measuring application memory and expected traffic. A few volunteer testers can provide feedback, but their feedback is exploratory unless a proper experiment is designed.

## Resume evidence to collect

1. Exact dataset and split, baseline and candidate-model metrics.
2. Quality by user-history segment and examples where the model fails.
3. Reproduction commands, tests, service latency, error rate, and fallback behavior.
4. Any real-user feedback with sample size and collection method; no invented A/B test or business impact.
