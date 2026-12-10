"""Alpaca PAPER broker client: bracket orders built from a validated OrderPlan, guarded, idempotent.

The base URL is the paper endpoint and nothing else; the constructor refuses any other value. Python builds every
order from the plan and `guard` re-checks every field right before sending, so nothing an AI wrote can reach the
broker. Each order carries `client_order_id = qd-{run_id}-{symbol}-{n}`; Alpaca rejects a reused id with 422, so
resubmitting a plan never creates a duplicate.

Pattern-day-trader note: the paper account is under $25k. If a bracket's stop or target fills on the same day as its
entry, Alpaca counts a day trade; four in five business days flags the account as PDT. v1 does not try to prevent it.

Bracket layout and guard ideas adapted from gemini_tradingagents/paper.py
(github.com/51bodila/Gemini-TradingAgents, MIT).
"""
from __future__ import annotations

import math
import re
import time
from datetime import date
from typing import Any, Callable, Iterable, Optional

import httpx

from quantdesk.config import Limits
from quantdesk.types import AccountState, OrderPlan

PAPER_BASE_URL = "https://paper-api.alpaca.markets"

OPEN_STATUSES = frozenset({
    "new", "accepted", "pending_new", "accepted_for_bidding", "partially_filled", "held", "pending_replace",
    "pending_cancel", "calculated", "stopped", "suspended", "done_for_day",
})
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.]{0,9}$")


class BrokerError(Exception):
    """Base class for broker failures."""


class AlpacaError(BrokerError):
    """Alpaca answered with an HTTP error. `body` is the response text (never contains keys)."""

    def __init__(self, status: int, body: str, method: str, path: str, attempts: int = 1):
        super().__init__(f"Alpaca {method} {path} -> {status}: {body[:300]}")
        self.status, self.body, self.method, self.path, self.attempts = status, body, method, path, attempts

    @property
    def duplicate_client_order_id(self) -> bool:
        return self.status == 422 and "client_order_id" in self.body.lower()


class OrderRefused(BrokerError):
    """guard() refused the plan; nothing was sent."""


class OrderRejected(BrokerError):
    """Alpaca rejected an order of the plan; orders of the plan accepted earlier in the call were cancelled."""

    def __init__(self, message: str, error: AlpacaError, cancelled: list[str], cancel_errors: list[str]):
        super().__init__(message)
        self.error, self.cancelled, self.cancel_errors = error, cancelled, cancel_errors


def client_order_id(plan: OrderPlan, n: int) -> str:
    return f"qd-{plan.run_id}-{plan.symbol}-{n}"


def _bracket(plan: OrderPlan, qty: int, target: float, n: int) -> dict:
    return {
        "symbol": plan.symbol,
        "qty": str(qty),
        "side": "buy",
        "type": "limit",
        "time_in_force": "gtc",
        "limit_price": f"{plan.entry:.2f}",
        "order_class": "bracket",
        "take_profit": {"limit_price": f"{target:.2f}"},
        "stop_loss": {"stop_price": f"{plan.stop:.2f}"},
        "client_order_id": client_order_id(plan, n),
    }


def build_orders(plan: OrderPlan) -> list[dict]:
    """Half the shares (rounded down) take profit at T1, the rest at T2. One share: a single bracket to T2."""
    qty = int(plan.qty)
    if qty < 1:
        raise ValueError(f"plan qty {plan.qty} < 1")
    if qty == 1:
        return [_bracket(plan, 1, plan.target_2, 1)]
    q1 = qty // 2
    return [_bracket(plan, q1, plan.target_1, 1), _bracket(plan, qty - q1, plan.target_2, 2)]


def _first_diff(got: Any, want: Any, prefix: str = "") -> Optional[str]:
    if isinstance(want, dict):
        if not isinstance(got, dict):
            return f"{prefix or 'order'} is not an object"
        for k in sorted(set(got) | set(want)):
            if k not in want:
                return f"unexpected field {prefix}{k}"
            if k not in got:
                return f"missing field {prefix}{k}"
            d = _first_diff(got[k], want[k], f"{prefix}{k}.")
            if d:
                return d
        return None
    return None if got == want else f"{prefix.rstrip('.')} {got!r} differs from the plan ({want!r})"


def check_orders(plan: OrderPlan, orders: list[dict], account: AccountState, max_position_pct: float,
                 base_url: str = PAPER_BASE_URL) -> Optional[str]:
    """Pure guard: None if the orders exactly match the plan and the limits allow them, else the reason."""
    if base_url != PAPER_BASE_URL:
        return f"refused: endpoint {base_url} is not Alpaca PAPER"
    if plan.source != "ai":
        return f"refused: {plan.source} plans go to the shadow book only"
    if plan.side != "buy":
        return "refused: v1 is long-only"
    if not _SYMBOL_RE.match(plan.symbol):
        return f"refused: symbol {plan.symbol!r} is not a plain upper-case ticker"
    if not plan.run_id:
        return "refused: plan has no run_id (client_order_id needs it)"
    if len(client_order_id(plan, 2)) > 128:
        return "refused: client_order_id would exceed 128 characters"
    if not isinstance(plan.qty, int) or plan.qty < 1:
        return f"refused: qty {plan.qty} is not a whole number >= 1"
    prices = (plan.stop, plan.entry, plan.target_1, plan.target_2)
    if not all(math.isfinite(p) and p > 0 for p in prices):
        return "refused: prices must be finite and positive"
    if not (plan.stop < plan.entry < plan.target_1 <= plan.target_2):
        return "refused: need stop < entry < target_1 <= target_2"
    if abs(plan.notional - plan.qty * plan.entry) > 0.05:
        return f"refused: plan notional {plan.notional:.2f} != qty * entry {plan.qty * plan.entry:.2f}"
    want = build_orders(plan)
    if len(orders) != len(want):
        return f"refused: {len(orders)} orders, the plan needs {len(want)}"
    for i, (got, exp) in enumerate(zip(orders, want), 1):
        d = _first_diff(got, exp)
        if d:
            return f"refused: order {i}: {d}"
    total = sum(int(o["qty"]) for o in orders)
    if total != plan.qty:
        return f"refused: {total} shares in orders != {plan.qty} in the plan"
    if plan.symbol in account.positions:
        return f"refused: a position in {plan.symbol} already exists"
    if plan.symbol in account.open_order_symbols:
        return f"refused: an open order for {plan.symbol} already exists"
    if account.equity <= 0:
        return f"refused: equity {account.equity:.2f} <= 0"
    cap = account.equity * max_position_pct / 100
    exposure = (abs(account.positions.get(plan.symbol, 0.0)) + account.open_order_notional.get(plan.symbol, 0.0)
                + total * plan.entry)
    if exposure > cap + 1e-6:
        return f"refused: exposure ${exposure:,.2f} > {max_position_pct:g}% of equity (${cap:,.2f})"
    return None


class AlpacaPaper:
    """Thin client for the Alpaca PAPER trading API (v2)."""

    def __init__(self, key: str, secret: str, base_url: str = PAPER_BASE_URL, limits: Optional[Limits] = None,
                 transport: Optional[httpx.BaseTransport] = None, timeout: float = 20.0,
                 sleep: Callable[[float], None] = time.sleep):
        if base_url != PAPER_BASE_URL:
            raise ValueError(f"AlpacaPaper only talks to {PAPER_BASE_URL}")
        if not key or not secret:
            raise ValueError("ALPACA_KEY / ALPACA_SECRET missing")
        self.base_url = base_url
        self.limits = limits or Limits()
        self._sleep = sleep
        self._http = httpx.Client(base_url=PAPER_BASE_URL, timeout=timeout, transport=transport,
                                  headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})

    @classmethod
    def from_settings(cls, settings, **kw) -> "AlpacaPaper":
        """Keys from the environment (.env via config.load), limits from config.toml."""
        import os
        return cls(os.environ.get("ALPACA_KEY", ""), os.environ.get("ALPACA_SECRET", ""),
                   limits=settings.limits, **kw)

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------ transport
    def _request(self, method: str, path: str, *, params: Optional[dict] = None, json: Optional[dict] = None,
                 ok_404: bool = False) -> Any:
        """Retry 429/5xx and transport errors up to 3 times with backoff; never retry other 4xx."""
        assert str(self._http.base_url).rstrip("/") == PAPER_BASE_URL
        attempts = 0
        while True:
            attempts += 1
            try:
                r = self._http.request(method, path, params=params, json=json)
            except httpx.TransportError as e:
                if attempts > 3:
                    raise BrokerError(f"Alpaca {method} {path}: {type(e).__name__}") from None
                self._sleep(0.5 * 2 ** (attempts - 1))
                continue
            if r.status_code in _RETRY_STATUSES and attempts <= 3:
                self._sleep(0.5 * 2 ** (attempts - 1))
                continue
            if r.status_code == 404 and ok_404:
                return None
            if r.status_code >= 400:
                raise AlpacaError(r.status_code, r.text, method, path, attempts)
            if r.status_code == 204 or not r.content:
                return {}
            return r.json()

    # ------------------------------------------------------------ reads
    def account(self) -> dict:
        return self._request("GET", "/v2/account")

    def clock(self) -> dict:
        """{'timestamp', 'is_open', 'next_open', 'next_close'}."""
        return self._request("GET", "/v2/clock")

    def is_tradable(self, symbol: str) -> bool:
        a = self._request("GET", f"/v2/assets/{symbol}", ok_404=True)
        return bool(a) and bool(a.get("tradable")) and a.get("status") == "active"

    def positions(self) -> list[dict]:
        return self._request("GET", "/v2/positions") or []

    def position(self, symbol: str) -> Optional[dict]:
        return self._request("GET", f"/v2/positions/{symbol}", ok_404=True)

    def open_orders(self, symbol: Optional[str] = None, nested: bool = False) -> list[dict]:
        """Open orders; with nested=False bracket legs are listed as separate orders."""
        params: dict = {"status": "open", "limit": 500, "nested": str(nested).lower()}
        if symbol:
            params["symbols"] = symbol
        return self._request("GET", "/v2/orders", params=params) or []

    def order_by_client_id(self, cid: str) -> Optional[dict]:
        return self._request("GET", "/v2/orders:by_client_order_id", params={"client_order_id": cid}, ok_404=True)

    def get_order(self, order_id: str) -> Optional[dict]:
        return self._request("GET", f"/v2/orders/{order_id}", params={"nested": "true"}, ok_404=True)

    def fills(self, since: date) -> list[dict]:
        """Orders (nested, with legs) submitted after `since` with any filled quantity, for the journal.
        Alpaca filters `after` by submission time, so pass the earliest as_of among the plans still open."""
        out = self._request("GET", "/v2/orders", params={
            "status": "all", "after": since.isoformat(), "limit": 500, "nested": "true", "direction": "asc"}) or []
        return [o for o in out if float(o.get("filled_qty") or 0) > 0
                or any(float(l.get("filled_qty") or 0) > 0 for l in o.get("legs") or [])]

    def account_state(self) -> AccountState:
        a = self.account()
        positions = {p["symbol"]: abs(float(p.get("market_value") or 0)) for p in self.positions()}
        syms: set[str] = set()
        notional: dict[str, float] = {}
        for o in self.open_orders(nested=False):
            syms.add(o["symbol"])
            if o.get("side") == "buy" and o.get("limit_price"):
                left = float(o.get("qty") or 0) - float(o.get("filled_qty") or 0)
                notional[o["symbol"]] = notional.get(o["symbol"], 0.0) + left * float(o["limit_price"])
        return AccountState(equity=float(a["equity"]), last_equity=float(a.get("last_equity") or a["equity"]),
                            positions=positions, open_order_symbols=sorted(syms), open_order_notional=notional)

    # ------------------------------------------------------------ writes
    def guard(self, plan: OrderPlan, orders: list[dict], account: AccountState) -> Optional[str]:
        return check_orders(plan, orders, account, self.limits.max_position_pct, self.base_url)

    def _place(self, order: dict) -> dict:
        try:
            return self._request("POST", "/v2/orders", json=order)
        except AlpacaError as e:
            # A retried POST whose first attempt reached Alpaca: the order exists under our id; adopt it.
            if e.duplicate_client_order_id and e.attempts > 1:
                found = self.order_by_client_id(order["client_order_id"])
                if found:
                    return found
            raise

    def cancel_order(self, order_id: str) -> bool:
        """True if cancelled now; False if Alpaca says it is no longer cancelable (422) or unknown (404)."""
        try:
            self._request("DELETE", f"/v2/orders/{order_id}")
            return True
        except AlpacaError as e:
            if e.status in (404, 422):
                return False
            raise

    def submit(self, plan: OrderPlan) -> list[dict]:
        """Guard, then send the plan's bracket orders in order. All or nothing: on the first rejection, cancel the
        orders of this plan already accepted in this call and raise OrderRejected. Raises OrderRefused if guard
        refuses (nothing sent)."""
        orders = build_orders(plan)
        why = self.guard(plan, orders, self.account_state())
        if why:
            raise OrderRefused(why)
        placed: list[dict] = []
        for i, order in enumerate(orders, 1):
            try:
                placed.append(self._place(order))
            except AlpacaError as e:
                cancelled, errors = [], []
                for p in placed:
                    try:
                        if self.cancel_order(p["id"]):
                            cancelled.append(p["id"])
                        else:
                            errors.append(f"{p['id']}: not cancelable")
                    except BrokerError as ce:
                        errors.append(f"{p['id']}: {ce}")
                raise OrderRejected(f"order {i}/{len(orders)} rejected ({e.status}); cancelled {len(cancelled)} "
                                    f"earlier order(s) of the plan", e, cancelled, errors) from None
        return placed

    # ------------------------------------------------------------ reconcile
    def _market_closed(self) -> Optional[list[dict]]:
        if not self.clock().get("is_open"):
            return [{"action": "skipped", "reason": "market closed"}]
        return None

    def cancel_expired_entries(self, today: date, plans: Iterable[OrderPlan]) -> list[dict]:
        """Cancel unfilled entry orders of plans with today > entry_expires (only while the market is open).
        Cancelling a bracket parent cancels its legs. Partially filled entries are left alone and reported."""
        closed = self._market_closed()
        if closed:
            return closed
        done: list[dict] = []
        for plan in plans:
            if today <= plan.entry_expires:
                continue
            ours = {client_order_id(plan, n) for n in (1, 2)}
            for o in self.open_orders(plan.symbol, nested=False):
                if o.get("client_order_id") not in ours:
                    continue
                base = {"symbol": plan.symbol, "run_id": plan.run_id, "order_id": o["id"],
                        "client_order_id": o["client_order_id"]}
                if float(o.get("filled_qty") or 0) > 0:
                    done.append({**base, "action": "left_partial_fill", "filled_qty": o.get("filled_qty")})
                    continue
                ok = self.cancel_order(o["id"])
                done.append({**base, "action": "cancelled_entry" if ok else "cancel_failed"})
        return done

    def _wait_no_open_orders(self, symbol: str, tries: int = 10, delay: float = 0.5) -> bool:
        for _ in range(tries):
            if not self.open_orders(symbol):
                return True
            self._sleep(delay)
        return not self.open_orders(symbol)

    def close_time_stopped(self, today: date, plans: Iterable[OrderPlan]) -> list[dict]:
        """For plans with today > time_stop (only while the market is open): cancel every open order in the symbol
        (bracket legs hold the shares), wait until none remain, then close the position at market."""
        closed = self._market_closed()
        if closed:
            return closed
        done: list[dict] = []
        for plan in plans:
            if today <= plan.time_stop:
                continue
            base = {"symbol": plan.symbol, "run_id": plan.run_id}
            cancelled = [o["id"] for o in self.open_orders(plan.symbol) if self.cancel_order(o["id"])]
            if cancelled:
                done.append({**base, "action": "cancelled_orders", "order_ids": cancelled})
            if not self._wait_no_open_orders(plan.symbol):
                done.append({**base, "action": "close_skipped", "reason": "open orders did not cancel"})
                continue
            try:
                r = self._request("DELETE", f"/v2/positions/{plan.symbol}", ok_404=True)
            except AlpacaError as e:
                done.append({**base, "action": "close_failed", "reason": f"{e.status}: {e.body[:200]}"})
                continue
            if r is None:
                done.append({**base, "action": "no_position"})
            else:
                done.append({**base, "action": "closed_position", "order_id": r.get("id"), "qty": r.get("qty")})
        return done
