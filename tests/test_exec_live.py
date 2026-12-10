"""Live tests against the Alpaca PAPER account (fake money). Run with `-m live`.

The order round trip submits ONE 2-share AAPL plan with a $100 limit entry (far below the market, so it cannot fill),
checks the orders and their legs, checks that a resubmit creates nothing, then cancels everything it placed.
"""
import os
from datetime import date, datetime, timezone

import pytest

from quantdesk.broker.alpaca_paper import AlpacaError, AlpacaPaper, OrderRefused, build_orders
from quantdesk.config import load
from quantdesk.types import OrderPlan

pytestmark = pytest.mark.live


@pytest.fixture(scope="module")
def client():
    settings = load()
    if not (os.environ.get("ALPACA_KEY") and os.environ.get("ALPACA_SECRET")):
        pytest.skip("ALPACA_KEY / ALPACA_SECRET not set")
    c = AlpacaPaper.from_settings(settings)
    yield c
    c.close()


def test_account_clock_asset(client):
    s = client.account_state()
    assert s.equity > 0 and s.last_equity > 0
    clk = client.clock()
    assert isinstance(clk["is_open"], bool) and clk["next_open"]
    assert client.is_tradable("AAPL") is True


def _open_aapl(client):
    return client.open_orders("AAPL", nested=True)


def test_order_round_trip(client):
    if client.position("AAPL") or _open_aapl(client):
        pytest.skip("AAPL already has a position or open orders on the paper account; not touching them")
    run_id = "livetest-" + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    plan = OrderPlan(symbol="AAPL", qty=2, entry=100.00, stop=95.00, target_1=110.00, target_2=120.00,
                     risk_usd=10.0, notional=200.0, time_stop=date(2026, 12, 18), entry_expires=date(2026, 12, 2),
                     source="ai", run_id=run_id)
    cids = {f"qd-{run_id}-AAPL-1", f"qd-{run_id}-AAPL-2"}
    try:
        placed = client.submit(plan)
        assert {p["client_order_id"] for p in placed} == cids

        open_ = _open_aapl(client)
        assert {o["client_order_id"] for o in open_} == cids and len(open_) == 2
        by_cid = {o["client_order_id"]: o for o in open_}
        for n, target in ((1, 110.0), (2, 120.0)):
            o = by_cid[f"qd-{run_id}-AAPL-{n}"]
            assert (o["side"], o["type"], o["order_class"], o["time_in_force"]) == ("buy", "limit", "bracket", "gtc")
            assert float(o["qty"]) == 1 and float(o["limit_price"]) == 100.0
            legs = {l["type"]: l for l in o["legs"]}
            assert float(legs["limit"]["limit_price"]) == target and legs["limit"]["side"] == "sell"
            assert float(legs["stop"]["stop_price"]) == 95.0 and legs["stop"]["side"] == "sell"

        with pytest.raises(OrderRefused, match="open order"):
            client.submit(plan)                      # guard refuses: the symbol has open orders
        with pytest.raises(AlpacaError) as e:
            client._place(build_orders(plan)[0])     # past the guard, Alpaca refuses the reused client_order_id
        assert e.value.status == 422 and e.value.duplicate_client_order_id
        after = _open_aapl(client)
        assert sorted(o["id"] for o in after) == sorted(p["id"] for p in placed)
    finally:
        for o in _open_aapl(client):
            if o["client_order_id"].startswith(f"qd-{run_id}-"):
                client.cancel_order(o["id"])
        remaining = []
        for _ in range(10):
            remaining = [o for o in _open_aapl(client) if o["client_order_id"].startswith(f"qd-{run_id}-")]
            if not remaining:
                break
            client._sleep(0.5)
        assert remaining == []
