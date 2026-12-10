"""AlpacaPaper against an in-memory fake of the paper API (httpx.MockTransport); no network."""
import copy
import json
from datetime import date

import httpx
import pytest

from quantdesk.broker.alpaca_paper import (
    PAPER_BASE_URL, AlpacaError, AlpacaPaper, OrderRefused, OrderRejected, build_orders, check_orders,
)
from quantdesk.config import Limits
from quantdesk.types import AccountState, OrderPlan


class FakeAlpaca:
    def __init__(self):
        self.orders: list[dict] = []       # flat: parents and legs
        self.positions: dict[str, dict] = {}
        self.is_open = False
        self.equity = 10000.0
        self.posts: list[dict] = []
        self.calls: list[tuple[str, str]] = []
        self.reject_post: dict[int, tuple[int, str]] = {}   # nth POST (1-based) -> (status, body)
        self.fail_after_store: set[int] = set()            # nth POST stored, then answered 500
        self.n = 0

    def _resp(self, status, body=None):
        return httpx.Response(status, json=body) if body is not None else httpx.Response(status)

    def _nested(self, o):
        return {**o, "legs": [l for l in self.orders if l.get("parent") == o["id"]]}

    def handler(self, req: httpx.Request) -> httpx.Response:
        path, m = req.url.path, req.method
        self.calls.append((m, path))
        assert req.headers["APCA-API-KEY-ID"] == "k" and str(req.url).startswith(PAPER_BASE_URL)
        q = dict(req.url.params)
        if path == "/v2/account":
            return self._resp(200, {"equity": str(self.equity), "last_equity": str(self.equity), "status": "ACTIVE"})
        if path == "/v2/clock":
            return self._resp(200, {"is_open": self.is_open})
        if path == "/v2/positions" and m == "GET":
            return self._resp(200, list(self.positions.values()))
        if path.startswith("/v2/positions/") and m == "DELETE":
            sym = path.rsplit("/", 1)[1]
            if any(o["symbol"] == sym and o["status"] in ("new", "held") for o in self.orders):
                return self._resp(403, {"message": "insufficient qty available for order"})
            if sym not in self.positions:
                return self._resp(404, {"message": "position does not exist"})
            p = self.positions.pop(sym)
            return self._resp(200, {"id": "close-1", "symbol": sym, "qty": p["qty"], "side": "sell"})
        if path.startswith("/v2/assets/"):
            sym = path.rsplit("/", 1)[1]
            if sym != "AAPL":
                return self._resp(404, {"message": "not found"})
            return self._resp(200, {"symbol": "AAPL", "tradable": True, "status": "active"})
        if path == "/v2/orders:by_client_order_id":
            o = next((o for o in self.orders if o["client_order_id"] == q["client_order_id"]), None)
            return self._resp(200, self._nested(o)) if o else self._resp(404, {"message": "not found"})
        if path == "/v2/orders" and m == "GET":
            out = [o for o in self.orders if o["status"] in ("new", "held", "accepted")]
            if "symbols" in q:
                out = [o for o in out if o["symbol"] == q["symbols"]]
            return self._resp(200, [{k: v for k, v in o.items() if k != "parent"} for o in out])
        if path == "/v2/orders" and m == "POST":
            self.n += 1
            body = json.loads(req.content)
            self.posts.append(body)
            if self.n in self.reject_post:
                s, msg = self.reject_post[self.n]
                return self._resp(s, {"message": msg})
            if any(o["client_order_id"] == body["client_order_id"] for o in self.orders):
                return self._resp(422, {"message": "client_order_id must be unique"})
            oid = f"o{len(self.orders) + 1}"
            parent = {"id": oid, "client_order_id": body["client_order_id"], "symbol": body["symbol"],
                      "side": "buy", "type": "limit", "qty": body["qty"], "limit_price": body["limit_price"],
                      "filled_qty": "0", "status": "accepted"}
            self.orders.append(parent)
            for kind, price in (("limit", body["take_profit"]["limit_price"]),
                                ("stop", body["stop_loss"]["stop_price"])):
                self.orders.append({"id": f"{oid}-{kind}", "client_order_id": f"{oid}-{kind}", "parent": oid,
                                    "symbol": body["symbol"], "side": "sell", "type": kind, "qty": body["qty"],
                                    "limit_price" if kind == "limit" else "stop_price": price,
                                    "filled_qty": "0", "status": "held"})
            if self.n in self.fail_after_store:
                return self._resp(500, {"message": "internal error"})
            return self._resp(200, self._nested(parent))
        if path.startswith("/v2/orders/") and m == "DELETE":
            oid = path.rsplit("/", 1)[1]
            o = next((o for o in self.orders if o["id"] == oid), None)
            if o is None:
                return self._resp(404, {"message": "order not found"})
            if o["status"] not in ("new", "held", "accepted"):
                return self._resp(422, {"message": "order is not cancelable"})
            o["status"] = "canceled"
            for l in self.orders:
                if l.get("parent") == oid or (o.get("parent") and l.get("parent") == o["parent"]):
                    l["status"] = "canceled"
            return self._resp(204)
        return self._resp(500, {"message": f"unhandled {m} {path}"})


@pytest.fixture
def fake():
    return FakeAlpaca()


@pytest.fixture
def client(fake):
    c = AlpacaPaper("k", "s", limits=Limits(max_position_pct=20.0), transport=httpx.MockTransport(fake.handler),
                    sleep=lambda s: None)
    yield c
    c.close()


def plan(qty=2, **kw):
    base = dict(symbol="AAPL", qty=qty, entry=100.0, stop=95.0, target_1=110.0, target_2=120.0, risk_usd=qty * 5.0,
                notional=qty * 100.0, time_stop=date(2026, 12, 15), entry_expires=date(2026, 12, 2), source="ai",
                run_id="r1")
    base.update(kw)
    return OrderPlan(**base)


EMPTY = AccountState(equity=10000, last_equity=10000)


def test_constructor_refuses_other_urls():
    for url in ("https://api.alpaca.markets", "https://paper-api.alpaca.markets/", "http://paper-api.alpaca.markets"):
        with pytest.raises(ValueError):
            AlpacaPaper("k", "s", base_url=url)
    with pytest.raises(ValueError):
        AlpacaPaper("", "s")


def test_build_orders():
    o1, o2 = build_orders(plan(qty=3))
    assert o1 == {"symbol": "AAPL", "qty": "1", "side": "buy", "type": "limit", "time_in_force": "gtc",
                  "limit_price": "100.00", "order_class": "bracket", "take_profit": {"limit_price": "110.00"},
                  "stop_loss": {"stop_price": "95.00"}, "client_order_id": "qd-r1-AAPL-1"}
    assert o2["qty"] == "2" and o2["take_profit"] == {"limit_price": "120.00"} and o2["client_order_id"] == "qd-r1-AAPL-2"
    (only,) = build_orders(plan(qty=1))
    assert only["qty"] == "1" and only["take_profit"]["limit_price"] == "120.00"


def test_guard_accepts_the_plan():
    assert check_orders(plan(), build_orders(plan()), EMPTY, 20.0) is None


@pytest.mark.parametrize("mutate", [
    lambda o: o[0].update(limit_price="100.01"),
    lambda o: o[0].update(qty="2"),
    lambda o: o[1].update(time_in_force="day"),
    lambda o: o[1].update(side="sell"),
    lambda o: o[0]["take_profit"].update(limit_price="111.00"),
    lambda o: o[1]["stop_loss"].update(stop_price="90.00"),
    lambda o: o[0].update(extended_hours=True),
    lambda o: o[0].update(client_order_id="qd-other"),
    lambda o: o.pop(),
])
def test_guard_refuses_tampered_orders(mutate):
    orders = copy.deepcopy(build_orders(plan()))
    mutate(orders)
    assert check_orders(plan(), orders, EMPTY, 20.0).startswith("refused")


def test_guard_refuses_account_conflicts_and_bad_plans():
    p, o = plan(), build_orders(plan())
    assert "position" in check_orders(p, o, EMPTY.model_copy(update={"positions": {"AAPL": 50.0}}), 20.0)
    assert "open order" in check_orders(p, o, EMPTY.model_copy(update={"open_order_symbols": ["AAPL"]}), 20.0)
    big = plan(qty=21, notional=2100.0, risk_usd=105.0)
    assert "exposure" in check_orders(big, build_orders(big), EMPTY, 20.0)
    assert check_orders(plan(qty=20, notional=2000.0, risk_usd=100.0), build_orders(plan(qty=20)), EMPTY, 20.0) is None
    base = plan(source="baseline")
    assert "shadow" in check_orders(base, build_orders(base), EMPTY, 20.0)
    assert "PAPER" in check_orders(p, o, EMPTY, 20.0, base_url="https://api.alpaca.markets")
    bad = plan(target_1=94.0)
    assert check_orders(bad, build_orders(bad), EMPTY, 20.0).startswith("refused")


def test_account_state(client, fake):
    fake.positions["MSFT"] = {"symbol": "MSFT", "qty": "3", "market_value": "1500"}
    client.submit(plan())
    s = client.account_state()
    assert s.equity == 10000 and s.positions == {"MSFT": 1500.0}
    assert s.open_order_symbols == ["AAPL"] and s.open_order_notional == {"AAPL": 200.0}


def test_submit_sends_exact_orders(client, fake):
    placed = client.submit(plan())
    assert [p["client_order_id"] for p in placed] == ["qd-r1-AAPL-1", "qd-r1-AAPL-2"]
    assert fake.posts == build_orders(plan())
    assert all(len(p["legs"]) == 2 for p in placed)


def test_resubmit_is_refused_and_duplicate_ids_rejected(client, fake):
    client.submit(plan())
    with pytest.raises(OrderRefused, match="open order"):
        client.submit(plan())
    assert len(fake.posts) == 2
    for o in list(fake.orders):
        if "parent" not in o:
            client.cancel_order(o["id"])
    with pytest.raises(OrderRejected) as e:        # guard passes now; Alpaca refuses the reused ids
        client.submit(plan())
    assert e.value.error.status == 422 and e.value.cancelled == []
    assert len([o for o in fake.orders if "parent" not in o]) == 2


def test_second_rejection_cancels_the_first(client, fake):
    fake.reject_post[2] = (403, "insufficient buying power")
    with pytest.raises(OrderRejected) as e:
        client.submit(plan())
    assert e.value.cancelled == ["o1"] and e.value.error.status == 403
    assert all(o["status"] == "canceled" for o in fake.orders)


def test_retry_after_5xx_adopts_the_stored_order(client, fake):
    fake.fail_after_store.add(1)
    placed = client.submit(plan())
    assert [p["id"] for p in placed] == ["o1", "o4"]
    assert len([o for o in fake.orders if "parent" not in o]) == 2   # no duplicate


def test_no_retry_on_4xx(client, fake):
    fake.reject_post[1] = (400, "bad request")
    with pytest.raises(OrderRejected):
        client.submit(plan())
    assert len(fake.posts) == 1


def test_retry_on_429(client, fake):
    fake.reject_post[1] = (429, "slow down")
    client.submit(plan())
    assert len(fake.posts) == 3                    # 429, then two successful POSTs


def test_reads(client):
    assert client.is_tradable("AAPL") and not client.is_tradable("ZZZZ")
    assert client.clock()["is_open"] is False


def test_cancel_expired_entries(client, fake):
    old, fresh = plan(run_id="old", entry_expires=date(2026, 11, 25)), plan(symbol="MSFT", run_id="new")
    client.submit(old)
    client.submit(fresh)
    assert client.cancel_expired_entries(date(2026, 11, 30), [old, fresh]) == [
        {"action": "skipped", "reason": "market closed"}]
    fake.is_open = True
    done = client.cancel_expired_entries(date(2026, 11, 30), [old, fresh])
    assert [d["action"] for d in done] == ["cancelled_entry", "cancelled_entry"]
    assert {d["client_order_id"] for d in done} == {"qd-old-AAPL-1", "qd-old-AAPL-2"}
    assert {o["symbol"] for o in fake.orders if o["status"] != "canceled"} == {"MSFT"}


def test_close_time_stopped(client, fake):
    p = plan(time_stop=date(2026, 11, 27))
    client.submit(p)
    for o in fake.orders:                          # entries filled: legs live, position open
        o["status"] = "filled" if "parent" not in o else "new"
    fake.positions["AAPL"] = {"symbol": "AAPL", "qty": "2", "market_value": "210"}
    assert client.close_time_stopped(date(2026, 11, 30), [p])[0]["action"] == "skipped"
    fake.is_open = True
    assert client.close_time_stopped(date(2026, 11, 27), [p]) == []   # not past the time stop yet
    done = client.close_time_stopped(date(2026, 11, 30), [p])
    assert [d["action"] for d in done] == ["cancelled_orders", "closed_position"]
    assert "AAPL" not in fake.positions
    assert client.close_time_stopped(date(2026, 11, 30), [p]) == [
        {"symbol": "AAPL", "run_id": "r1", "action": "no_position"}]


def test_errors_never_contain_keys(fake):
    c = AlpacaPaper("SECRETKEY", "SECRETSECRET", transport=httpx.MockTransport(
        lambda r: httpx.Response(403, json={"message": "forbidden"})), sleep=lambda s: None)
    with pytest.raises(AlpacaError) as e:
        c.account()
    assert "SECRET" not in str(e.value) and "SECRET" not in e.value.body
