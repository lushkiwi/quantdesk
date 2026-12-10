"""Settings: secrets from .env, everything else from config.toml. Limits can only come from these files."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into os.environ (existing variables win)."""
    p = path or ROOT / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if v:
            os.environ.setdefault(k.strip(), v)


@dataclass(frozen=True)
class Role:
    backend: str        # "gemini_api" | "claude_cli"
    model: str


@dataclass(frozen=True)
class Limits:
    max_risk_pct: float = 1.0            # max loss at the stop per trade, % of equity
    max_position_pct: float = 20.0       # max notional per position, % of equity
    max_open_positions: int = 5
    max_gross_exposure_pct: float = 100.0
    min_reward_risk: float = 1.5         # Target 1 must be at least this many R
    min_stop_atr: float = 1.0
    max_entry_gap_pct: float = 3.0       # limit price vs last close
    max_daily_loss_pct: float = 2.0
    max_data_age_days: int = 4
    max_adv_pct: float = 1.0             # position notional vs 20-day average dollar volume
    gap_atr: float = 2.0                 # stress: a gap this many ATR past the stop...
    max_gap_loss_pct: float = 3.0        # ...must cost no more than this % of equity
    kelly_fraction: float = 0.25
    p_margin: float = 0.05               # subtract from the judge's p_win before EV / Kelly
    cooloff_losses: int = 3
    cooloff_hours: int = 24
    earnings_buffer_days: int = 1        # earnings inside the horizon = unpaid risk
    kill_switch: str = "KILL"


@dataclass(frozen=True)
class Costs:
    fee_bps: float = 1.0                 # per side; Alpaca charges no commission, keep a small allowance
    slippage_bps: float = 5.0            # per side


@dataclass(frozen=True)
class Screen:
    history_years: int = 10
    train_bars: int = 504
    test_bars: int = 126
    min_oos_trades: int = 10
    min_deflated_sharpe: float = 0.5
    min_oos_sharpe: float = 0.3
    fresh_entry_bars: int = 5            # a candidate's position must have turned on within this many bars


@dataclass(frozen=True)
class Budget:
    max_usd_per_run: float = 1.50        # API spend (Gemini) per scan run
    max_usd_per_day: float = 3.00
    max_ai_candidates_per_run: int = 6   # tickers sent to the AI per scan


@dataclass(frozen=True)
class Settings:
    universe: tuple[str, ...]
    benchmark: str = "SPY"
    roles: dict[str, Role] = field(default_factory=dict)
    limits: Limits = Limits()
    costs: Costs = Costs()
    screen: Screen = Screen()
    budget: Budget = Budget()
    data_dir: Path = ROOT / "data"
    reports_dir: Path = ROOT / "reports"
    allow_send: bool = True              # scheduled scans may send PAPER orders


DEFAULT_ROLES = {
    "thesis": Role("gemini_api", "gemini-4-neon"),
    "critic": Role("claude_cli", "sonnet"),
    "judge": Role("claude_cli", "opus"),
}


def _section(cls, raw: dict):
    known = {f for f in cls.__dataclass_fields__}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown keys in [{cls.__name__.lower()}]: {sorted(unknown)}")
    return cls(**raw)


def load(path: Path | None = None) -> Settings:
    load_env()
    p = path or ROOT / "config.toml"
    raw = tomllib.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    roles = dict(DEFAULT_ROLES)
    for name, r in (raw.get("roles") or {}).items():
        roles[name] = Role(r["backend"], r["model"])
    return Settings(
        universe=tuple(s.upper() for s in raw.get("universe", ["SPY", "AAPL", "MSFT"])),
        benchmark=raw.get("benchmark", "SPY"),
        roles=roles,
        limits=_section(Limits, raw.get("limits", {})),
        costs=_section(Costs, raw.get("costs", {})),
        screen=_section(Screen, raw.get("screen", {})),
        budget=_section(Budget, raw.get("budget", {})),
        data_dir=ROOT / raw.get("data_dir", "data"),
        reports_dir=ROOT / raw.get("reports_dir", "reports"),
        allow_send=bool(raw.get("allow_send", True)),
    )
