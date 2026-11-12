from customer_segments.data import END, START, generate


def test_shapes_and_validity():
    customers, orders = generate()
    assert len(customers) == 5000
    assert orders["customer_id"].isin(customers["customer_id"]).all()
    assert orders["date"].between(START, END).all()
    assert (orders["amount"] > 0).all() and (orders["items"] >= 1).all()
    assert orders["order_id"].is_unique


def test_every_customer_ordered_on_or_after_joining():
    customers, orders = generate()
    first = orders.groupby("customer_id")["date"].min()
    joined = customers.set_index("customer_id")["joined"]
    assert (first == joined.loc[first.index]).all()


def test_revenue_is_concentrated_like_real_shops():
    _, orders = generate()
    spend = orders.groupby("customer_id")["amount"].sum().sort_values(ascending=False)
    top20 = spend.head(len(spend) // 5).sum() / spend.sum()
    assert 0.55 < top20 < 0.8  # roughly the 80/20 rule


def test_reproducible():
    a, b = generate(seed=3)[1], generate(seed=3)[1]
    assert a.equals(b)
