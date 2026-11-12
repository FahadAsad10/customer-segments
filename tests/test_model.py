import pandas as pd
import pytest

from customer_segments.data import END, generate
from customer_segments.model import (
    PLAYBOOK,
    capture,
    choose_k,
    cluster_matrix,
    evaluate_clv,
    future_spend,
    kmeans_clusters,
    rfm_table,
    score_rfm,
    segment_summary,
)


@pytest.fixture(scope="module")
def data():
    return generate()


@pytest.fixture(scope="module")
def rfm(data):
    customers, orders = data
    return rfm_table(orders, customers, END)


def test_rfm_matches_orders(data, rfm):
    _, orders = data
    one = orders[orders["customer_id"] == 42]
    row = rfm.loc[42]
    assert row["frequency"] == len(one)
    assert row["monetary"] == pytest.approx(one["amount"].sum())
    assert row["recency_days"] == (END - one["date"].max()).days


def test_rfm_ignores_orders_after_snapshot(data):
    customers, orders = data
    snap = END - pd.Timedelta(days=200)
    t = rfm_table(orders, customers, snap)
    assert t["monetary"].sum() == pytest.approx(orders[orders["date"] <= snap]["amount"].sum())
    assert (t["recency_days"] >= 0).all()


def test_segments_are_sensible(rfm):
    scored = score_rfm(rfm)
    assert set(scored["segment"]) <= set(PLAYBOOK)
    med = scored.groupby("segment")[["recency_days", "monetary"]].median()
    assert med.loc["Champions", "recency_days"] < med.loc["At risk", "recency_days"]
    assert med.loc["Champions", "monetary"] > med.loc["Lost", "monetary"] * 5
    assert med.loc["Can't lose them", "monetary"] > med.loc["Hibernating", "monetary"]
    summary = segment_summary(scored)
    assert summary["share_of_customers"].sum() == pytest.approx(1)
    assert summary.set_index("segment")["share_of_revenue"].idxmax() == "Champions"


def test_kmeans_picks_reasonable_k_and_names_clusters(rfm):
    sil = choose_k(cluster_matrix(rfm))
    best = max(sil, key=sil.get)
    assert 3 <= best <= 7 and sil[best] > 0.25
    labels = kmeans_clusters(rfm, best)
    assert labels.nunique() == best
    top = labels.str.startswith("1.")
    assert rfm.loc[top, "monetary"].median() > rfm.loc[~top, "monetary"].median()


def test_capture():
    y = pd.Series([100, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert capture(y, pd.Series(range(10, 0, -1))) == 1.0
    assert capture(y, pd.Series(range(10))) == 0.0


def test_future_spend_window(data):
    customers, orders = data
    cut = END - pd.Timedelta(days=180)
    fs = future_spend(orders, pd.Index(customers["customer_id"]), cut)
    assert fs.sum() == pytest.approx(orders[orders["date"] > cut]["amount"].sum())


def test_clv_beats_last_six_months_out_of_time(data):
    customers, orders = data
    m = evaluate_clv(orders, customers, END)
    assert m["mae_model"] < m["mae_baseline"]
    assert m["top20_capture_model"] >= m["top20_capture_baseline"]
    assert m["auc_buy_again_model"] > 0.75
