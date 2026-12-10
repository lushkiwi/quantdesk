import json
import logging
from datetime import date

import httpx
import pytest

from quantdesk.data.edgar import NO_UA_WARNING, Edgar, parse_form4

TODAY = date(2026, 11, 27)
UA = "quantdesk-test test-contact-placeholder"

TICKERS = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
           "1": {"cik_str": 884394, "ticker": "SPY", "title": "SPDR S&P 500 ETF TRUST"},
           "2": {"cik_str": 1067983, "ticker": "BRK-B", "title": "BERKSHIRE HATHAWAY INC"}}


def _recent(rows):
    keys = ["accessionNumber", "filingDate", "reportDate", "form", "items", "primaryDocument", "primaryDocDescription"]
    return {k: [r.get(k, "") for r in rows] for k in keys}


AAPL_SUBS = {
    "cik": "0000320193", "entityType": "operating", "name": "Apple Inc.", "tickers": ["AAPL"],
    "filings": {"recent": _recent([
        {"accessionNumber": "0000320193-26-000101", "filingDate": "2026-11-25", "form": "4",
         "primaryDocument": "xslF345X05/wk-form4_1.xml", "primaryDocDescription": "FORM 4"},
        {"accessionNumber": "0000320193-26-000100", "filingDate": "2026-11-20", "form": "4",
         "primaryDocument": "xslF345X05/wk-form4_2.xml", "primaryDocDescription": "FORM 4"},
        {"accessionNumber": "0001140361-26-000050", "filingDate": "2026-11-14", "form": "SCHEDULE 13G/A",
         "primaryDocument": "doc.xml", "primaryDocDescription": "SCHEDULE 13G/A"},
        {"accessionNumber": "0000320193-26-000090", "filingDate": "2026-11-02", "form": "8-K", "items": "2.02,9.01",
         "primaryDocument": "aapl-20261102.htm", "primaryDocDescription": "8-K"},
        {"accessionNumber": "0000320193-26-000091", "filingDate": "2026-11-01", "form": "424B2",
         "primaryDocument": "x.htm", "primaryDocDescription": "prospectus"},
        {"accessionNumber": "0000320193-26-000080", "filingDate": "2026-10-31", "form": "10-K",
         "primaryDocument": "aapl-20260926.htm", "primaryDocDescription": "10-K"},
        {"accessionNumber": "0000320193-26-000050", "filingDate": "2026-08-01", "form": "4",
         "primaryDocument": "xslF345X05/wk-form4_old.xml", "primaryDocDescription": "FORM 4"},
    ])},
}
SPY_SUBS = {"cik": "0000884394", "entityType": "other", "filings": {"recent": _recent([
    {"accessionNumber": "0000884394-26-000001", "filingDate": "2026-11-20", "form": "8-K",
     "primaryDocument": "x.htm"}])}}


def form4(owner, title, rows, plan=False, director=False):
    tx = "".join(f"""
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>{d}</value></transactionDate>
      <transactionCoding><transactionFormType>4</transactionFormType><transactionCode>{code}</transactionCode>
        <equitySwapInvolved>0</equitySwapInvolved></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>{sh}</value></transactionShares>
        <transactionPricePerShare><value>{px}</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>{ad}</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
    </nonDerivativeTransaction>""" for d, code, sh, px, ad in rows)
    rel = f"<isDirector>{int(director)}</isDirector><isOfficer>{int(bool(title))}</isOfficer>"
    rel += f"<officerTitle>{title}</officerTitle>" if title else ""
    return f"""<?xml version="1.0"?>
<ownershipDocument>
  <schemaVersion>X0508</schemaVersion><documentType>4</documentType>
  <periodOfReport>2026-11-24</periodOfReport>
  <aff10b5One>{int(plan)}</aff10b5One>
  <issuer><issuerCik>0000320193</issuerCik><issuerName>Apple Inc.</issuerName><issuerTradingSymbol>AAPL</issuerTradingSymbol></issuer>
  <reportingOwner>
    <reportingOwnerId><rptOwnerCik>0001214156</rptOwnerCik><rptOwnerName>{owner}</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>{rel}</reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>{tx}</nonDerivativeTable>
</ownershipDocument>"""


FORM4_1 = form4("Cook Timothy D", "Chief Executive Officer",
                [("2026-11-24", "S", "50000", "230.50", "D"), ("2026-11-24", "S", "10000", "231.00", "D"),
                 ("2026-11-24", "F", "5000", "230.00", "D")], plan=True)
FORM4_2 = form4("Doe Jane", "", [("2026-11-19", "P", "2000", "225.00", "A"), ("2026-11-19", "A", "900", "0", "A")],
                director=True)


class FakeSec:
    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.routes = {
            "https://www.sec.gov/files/company_tickers.json": json.dumps(TICKERS),
            "https://data.sec.gov/submissions/CIK0000320193.json": json.dumps(AAPL_SUBS),
            "https://data.sec.gov/submissions/CIK0000884394.json": json.dumps(SPY_SUBS),
            "https://www.sec.gov/Archives/edgar/data/320193/000032019326000101/wk-form4_1.xml": FORM4_1,
            "https://www.sec.gov/Archives/edgar/data/320193/000032019326000100/wk-form4_2.xml": FORM4_2,
        }

    def handler(self, req):
        self.requests.append(req)
        body = self.routes.get(str(req.url))
        return httpx.Response(200, text=body) if body is not None else httpx.Response(404, text="not found")


class Clock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def _edgar(tmp_path, fake=None, ua=UA, clock=None):
    fake = fake or FakeSec()
    clock = clock or Clock()
    return Edgar(ua, tmp_path, client=httpx.Client(transport=httpx.MockTransport(fake.handler)),
                 sleep=clock.sleep, clock=clock.now, today=lambda: TODAY), fake


def test_empty_user_agent_degrades_without_requests(tmp_path, caplog):
    def boom(req):
        raise AssertionError("must not call sec.gov")
    with caplog.at_level(logging.WARNING):
        ed = Edgar("  ", tmp_path, client=httpx.Client(transport=httpx.MockTransport(boom)))
    assert not ed.enabled
    assert ed.recent_filings("AAPL") == []
    ins = ed.insider_summary("AAPL")
    assert (ins.buys, ins.sells, ins.net_shares, ins.window_days) == (0, 0, 0.0, 90)
    assert ins.notes == [NO_UA_WARNING]
    assert ed.warnings == [NO_UA_WARNING]
    assert NO_UA_WARNING in caplog.text


def test_recent_filings(tmp_path):
    ed, fake = _edgar(tmp_path)
    out = ed.recent_filings("aapl", days=30)
    assert [(f.form, f.filed.isoformat()) for f in out] == [
        ("4", "2026-11-25"), ("4", "2026-11-20"), ("SCHEDULE 13G/A", "2026-11-14"), ("8-K", "2026-11-02"),
        ("10-K", "2026-10-31")]
    eight_k = out[3]
    assert eight_k.title == "items 2.02 results of operations"
    assert eight_k.url == "https://www.sec.gov/Archives/edgar/data/320193/000032019326000090/aapl-20261102.htm"
    assert all(r.headers["User-Agent"] == UA for r in fake.requests)
    assert ed.warnings == []
    assert (tmp_path / "edgar" / "company_tickers.json").exists()


def test_insider_summary_counts_open_market_trades(tmp_path):
    ed, fake = _edgar(tmp_path)
    ins = ed.insider_summary("AAPL", days=90)
    assert ins.window_days == 90
    assert (ins.buys, ins.sells) == (1, 1)
    assert ins.net_shares == 2000 - 60000
    assert ins.notes[0].startswith("Cook Timothy D (Chief Executive Officer) sold 60,000 sh (~$13.8M)")
    assert "10b5-1" in ins.notes[0]
    assert ins.notes[1].startswith("Doe Jane (Director) bought 2,000 sh")
    # the August Form 4 is outside the window: only two documents fetched, from the raw (non-xsl) path
    docs = [str(r.url) for r in fake.requests if "Archives" in str(r.url)]
    assert len(docs) == 2 and all("xslF345" not in d for d in docs)
    # Form 4 XML is cached on disk: a new instance needs no Archive requests
    ed2, fake2 = _edgar(tmp_path)
    assert ed2.insider_summary("AAPL").net_shares == ins.net_shares
    assert not [r for r in fake2.requests if "Archives" in str(r.url)]
    assert not [r for r in fake2.requests if "company_tickers" in str(r.url)]   # map cached for a week


def test_etf_and_unknown_symbols_are_empty(tmp_path):
    ed, _ = _edgar(tmp_path)
    assert ed.recent_filings("SPY") == []
    assert ed.insider_summary("SPY").buys == 0
    assert ed.recent_filings("ZZZZ") == []
    assert ed.insider_summary("ZZZZ").notes == []
    assert ed.warnings == []


def test_dotted_ticker_maps_to_cik(tmp_path):
    ed, _ = _edgar(tmp_path)
    assert ed.cik("BRK.B") == 1067983 and ed.cik("brk-b") == 1067983


def test_network_failure_degrades_with_warning(tmp_path):
    fake = FakeSec()
    del fake.routes["https://data.sec.gov/submissions/CIK0000320193.json"]
    ed, _ = _edgar(tmp_path, fake)
    assert ed.recent_filings("AAPL") == []
    ins = ed.insider_summary("AAPL")
    assert ins.buys == 0 and ins.notes and "unavailable" in ins.notes[0]
    assert len(ed.warnings) == 2 and "HTTP 404" in ed.warnings[0]


def test_rate_limit_spaces_requests(tmp_path):
    clock = Clock()
    ed, fake = _edgar(tmp_path, clock=clock)
    ed.insider_summary("AAPL")
    assert len(fake.requests) == 4                     # tickers, submissions, two Form 4s
    assert len(clock.sleeps) == 3 and all(s == pytest.approx(0.125) for s in clock.sleeps)


def test_retry_on_503(tmp_path):
    fake = FakeSec()
    calls = {"n": 0}
    orig = fake.handler

    def flaky(req):
        calls["n"] += 1
        if calls["n"] <= 2:
            return httpx.Response(503)
        return orig(req)
    clock = Clock()
    ed = Edgar(UA, tmp_path, client=httpx.Client(transport=httpx.MockTransport(flaky)), sleep=clock.sleep,
               clock=clock.now, today=lambda: TODAY)
    assert ed.cik("AAPL") == 320193
    assert calls["n"] == 3


def test_parse_form4_fields():
    tx = parse_form4(FORM4_1)
    assert [t["code"] for t in tx] == ["S", "S", "F"]
    assert tx[0] == {"owner": "Cook Timothy D", "title": "Chief Executive Officer", "date": "2026-11-24",
                     "code": "S", "shares": 50000.0, "price": 230.5, "acquired": "D", "plan_10b5_1": True}
    assert parse_form4("<ownershipDocument/>") == []
