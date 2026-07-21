# Geospatial Delivery Risk Analyzer

A Streamlit app that simulates how order batching and traffic conditions push delivery ETAs and late-delivery risk up, the same tradeoff a dispatcher is making every time a gig platform stacks a second or third order onto one driver.

Pick a route through San Diego, set how many orders are stacked on the driver and how bad traffic is, and the app recalculates an ETA, a 0-100 delay risk score, and a stop-by-stop schedule with projected arrival times. The map plots the route and drop points live using PyDeck.

![App screenshot](docs/screenshot.png)

## How the risk score works

Each route has a base duration and a base risk level. Every additional stacked order adds a flat 8.5-minute batching penalty (extra stops mean extra handoff time), and the traffic setting applies a multiplier on top of that (1.0x for Low up to 2.1x for Severe). The risk score blends the route's base risk, the traffic multiplier, and the batching penalty into a single percentage, bucketed into Low / Moderate / High. The "latency driver breakdown" chart shows how much of the final ETA came from the base route, the batching penalty, and traffic, so it's not just a black-box number.

All of it is a heuristic, not a trained model — the point is demonstrating how a few operational levers compound into delay risk, not predicting real traffic.

## Running it locally

```bash
pip install -r requirements.txt
streamlit run delivery_risk_analyzer.py
```

## Stack

Streamlit for the UI, PyDeck for the route/stop map, Plotly for the latency breakdown chart, pandas/numpy for the calculations. Route coordinates are synthetic San Diego waypoints, not real streets.
