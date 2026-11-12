# Customer Segments

**Know which customers drive your revenue, which ones are slipping away, and what to send each group.** RFM segmentation, k-means clustering and a customer lifetime value model, turned into a marketing playbook with exportable customer lists. Built with scikit-learn and an interactive Streamlit dashboard, packaged with Docker and tested in CI.

**[▶ Live demo](https://fahadasad10.github.io/customer-segments/)** (runs in your browser, first load ~40 s)

![Customer Segments overview](docs/overview.png)

## The business problem

Most online shops email every customer the same discount. That wastes margin on people who would have bought anyway and does nothing for the valuable customers who are quietly leaving. This project splits customers into groups a marketing team can act on, puts a value on each group, and produces the lists to target.

On the sample shop (5,000 customers, 21,724 orders, €1.96M revenue):

- **The top 20% of customers bring in 69% of revenue.** Champions alone are 23% of customers and 65% of revenue.
- **734 customers who used to buy well have gone quiet** ("At risk" and "Can't lose them"). Together they spent €233k, about €87k every six months, and they get their own win-back list.
- **Each segment comes with an action and a channel**: reward Champions without discounts, win back the at-risk group, and stop paying to advertise to Lost customers.

## What the dashboard does

- **Overview**: segment sizes, share of customers vs share of revenue, and the Pareto curve
- **Segment playbook**: what each segment is, its value, the recommended action and channel, and a CSV export of its customers for your email or ads tool
- **Clusters**: k-means on log-scaled RFM, silhouette scores for k = 3-7, and how the clusters line up with the rule-based segments
- **Customer value**: predicted spend in the next 180 days and the chance of buying again, a win-back shortlist, and a single-customer lookup

| Segment playbook | Clusters vs segments |
| --- | --- |
| ![Playbook tab](docs/playbook.png) | ![Clusters tab](docs/clusters.png) |

## How it works

1. **Data**: `customer_segments/data.py` generates two years of orders for 5,000 customers drawn from five behaviours seen in real shops: loyal high spenders, regulars, occasional buyers, bargain hunters, and customers whose orders get further apart until they stop. Customers have an acquisition channel and a country. Generating the data keeps the repo self-contained.
2. **RFM**: recency, frequency and monetary value as of a snapshot date, scored 1-5 by quintile and mapped to nine named segments.
3. **K-means**: on standardised log(R, F, M), k chosen by silhouette score (k = 4 here). Clusters are named by their profile ("High value, active"). The cross-tab shows they agree with the RFM segments, which is a useful sanity check.
4. **Customer lifetime value**: two gradient-boosting models (Poisson regression for spend, a classifier for "buys again") on 21 behavioural features, including how overdue a customer is relative to their own buying rhythm.
5. **Out-of-time validation**: trained on behaviour up to January 2025 and the six months after it, then tested on the six months after July 2025, against the usual shortcut of "they'll spend what they spent in the last six months".

| Out-of-time test (3,570 customers) | Model | Last-6-months rule |
| --- | --- | --- |
| Error per customer (MAE) | **€118** | €124 |
| Future revenue held by the top 20% it ranks | **65.6%** | 64.5% |
| Buy-again AUC | **0.79** | 0.78 (recency alone) |

The gains over the shortcut are modest but consistent, which is realistic. Most of the business value is in the segmentation and the targeting lists; the model adds a better ranking and a buy-again probability for every customer.

```
$ python -m customer_segments.train
5,000 customers, 21,724 orders, revenue EUR 1.96M
Top 20% of customers = 69% of revenue
Silhouette by k: 3=0.351, 4=0.359, 5=0.327, 6=0.327, 7=0.313 -> k=4
CLV out-of-time test (2025-07-04 + 180 days, 3,570 customers):
  MAE           model EUR 118.0 vs last-6-months EUR 123.7
  Top-20% catch model 65.6% vs last-6-months 64.5% of future revenue
  Buy-again AUC model 0.790 vs recency 0.781
```

## Run it

```bash
# With Docker (models are trained during the build)
docker build -t customer-segments .
docker run -p 8501:8501 customer-segments

# Or locally
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m customer_segments.train   # optional: the app trains on first launch
streamlit run app.py
```

Open http://localhost:8501. To use your own data, pass an orders table with `customer_id, date, amount, items, discounted` and a customers table with `customer_id, channel, country` to `rfm_table`.

## Tests

```bash
pytest -q        # data, RFM correctness, no look-ahead, segment sanity, k-means, out-of-time CLV, dashboard
ruff check .
```

CI runs lint, tests and training on every push, then builds the Docker image and checks the app's health endpoint.

## Tech

Python 3.13 · pandas · scikit-learn (KMeans, silhouette, HistGradientBoosting) · Streamlit · Plotly · Docker · GitHub Actions

## License

MIT
