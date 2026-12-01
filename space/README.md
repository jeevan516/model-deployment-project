---
title: Taxi Trip Time
emoji: 🚕
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: NYC taxi trip-duration model, served live with drift checks
---

# Taxi Trip Time

Pick two New York taxi zones and a time and get a trip-duration estimate with a range,
from a HistGradientBoosting model trained on 2.67 million January 2025 NYC TLC trips.
The **Model health** tab shows input drift (PSI per feature) and February 2025 replayed
day by day against an alert line; **How it was built** explains the choices.

The page is static: the three models (estimate, 10th and 90th percentile) are exported as tree
tables (`data/models.b64`, 2.2 MB as base64 text) and evaluated in your browser, giving the same minutes as the
Python model. The same model is served by FastAPI in Docker in the repository.

Code, tests and the full project: https://github.com/jeevan516/model-deployment-project

This Space is deployed from that repository with `scripts/deploy_space.py`.
