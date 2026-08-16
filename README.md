# Social Pulse — Growth Dashboard

A Data Science & Machine Learning dashboard for analyzing social media performance,
predicting content virality and performance, and finding optimal posting windows.

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack
**Frontend**: Streamlit, custom CSS theming · **Data**: pandas, numpy · **Viz**: Plotly ·
**ML**: scikit-learn (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) + XGBoost

## Pages
- **Overview** — KPI cards, platform distribution, viral rate by platform, recent posts.
- **Dataset** — upload your own CSV (no bundled default), schema validation, an automatic
  profiling report, inline editing with save/undo, and a guided add-row form.
- **Insights** — filterable EDA: platform/topic breakdowns, a best-time-to-post heatmap,
  topic-level performance, correlations, and distributions.
- **Predict** — the ML Lab (see below).
- **About** — this project's tech stack, pipeline design, and an honest account of its
  limitations.

## How It's Built

**Data pipeline**
- Upload-only ingestion — no bundled default dataset
- Schema validation rejects files missing required columns before anything loads
- Automatic profiling report on successful upload (memory, missing values, duplicates,
  dtypes, descriptive stats)
- Inline editing with save/undo history

**ML pipeline**
- Features are strictly pre-publish (platform, content type, topic, language, region,
  sentiment, hashtag count, hour, weekday, month) — enforced by a hard runtime assertion,
  never the engagement metrics being predicted, to avoid leakage
- **Virality**: 4 classifiers trained and compared (Logistic Regression, Decision Tree,
  Random Forest, XGBoost), each with class-imbalance handling (`class_weight="balanced"` /
  `scale_pos_weight`) since ~70% of posts are labeled viral. Evaluated on Accuracy,
  Precision, Recall, F1, and ROC-AUC — not accuracy alone. Best model auto-selected by
  your choice of ROC-AUC or F1
- **Performance Score**: 4 regressors compared (Linear Regression, Random Forest,
  Gradient Boosting, XGBoost), evaluated on MAE/RMSE against a naive "always predict the
  average" baseline. Best model auto-selected by lowest MAE
- Tree-based models are leaf-regularized (`min_samples_leaf` / `min_child_weight`) to stop
  them from making overconfident 0%/100% predictions off tiny, coincidental slivers of
  training data
- A permutation significance test retrains the selected regression model on randomly shuffled targets to assess whether its error is meaningfully better than chance,not just numerically lower
- An optimal-posting-time recommender sweeps every hour×weekday combination through the
  selected classification and regression models

## Design Decisions & Limitations
- **Performance Score** is an engineered target (no ground-truth "performance" column
  exists in typical social datasets), built as a transparent weighted composite of
  views/likes/comments/shares rather than an opaque black box.
- **No data leakage**: models only ever see information known before a post goes live —
  never the engagement numbers they're predicting. This is verified by a hard assertion,
  not just documented.
- **The honest result, formally tested rather than assumed**: a permutation significance
  test shows the best regressor's error is not statistically distinguishable from a model
  trained on randomly shuffled targets (p ≈ 0.26–0.35 depending on run). The available
  pre-publish features do not provide strong predictive signal for performance score in
  this dataset, while virality prediction also shows limited discriminatory power. Richer
  data (audience size, historical performance, actual content) would likely be needed for
  substantially stronger predictions.
📄 License
This project is licensed under the MIT License.

Copyright (c) 2026 Mitansh Shastri

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, subject to the conditions of the MIT License.

See the LICENSE file for complete details.
