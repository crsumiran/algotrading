#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Momentum backtest on CNX/NIFTY 200 with monthly rotation.

Version 4 updates:
- Allows custom start date (--start YYYY-MM-DD) or backtest window (--years N)
- Computes total % gain relative to initial capital
- Saves CSV summary with CAGR, gain %, wins/losses, etc.
- Keeps v3 features: remapping, skip delisted tickers, trade stats.

Usage examples:
  python momentum_cnx200_backtest_v4.py --years 7
  python momentum_cnx200_backtest_v4.py --start 2018-01-01

Requirements:
  pip install pandas numpy requests python-dateutil tqdm pyarrow yfinance
"""

import os, io, gzip, time, math, typing as t, warnings, json
from dataclasses import dataclass, field
from datetime import datetime, date
from dateutil.relativedelta import relativedelta
from pathlib import Path
import pandas as pd, requests, yfinance as yf, argparse
from tqdm import tqdm

CONFIG = {
    "start_years_back": 10,
    "capital_total": 200_000.0,
    "capital_equity": 150_000.0,
    "capital_gold": 50_000.0,
    "top_n": 20,
    "use_local_membership_parquet": "output/nifty200/nifty200_monthly.parquet",
    "output_dir": "backtest_output",
    "tax_stcg": 0.20,
    "tax_ltcg": 0.125,
    "india_suffix": ".NS",
    "gold_etf_yf": "GOLDBEES.NS",
}

TICKER_REMAP = {

    "BHARATFIN.NS": "INDUSINDBK.NS",
    "AMARAJABAT.NS": "AMARAJABAT.NS",
    "DHFL.NS": "PIRAMAL.NS",
    "CENTURYTEX.NS": "CENTURYPLY.NS",
    "CADILAHC.NS": "ZYDUSLIFE.NS",
    "GMRINFRA.NS": "GMRP&UI.NS",
    "HEXAWARE.NS": "TECHM.NS",
    "HDFC.NS": "HDFCBANK.NS",
    "IBULHSGFIN.NS": "PIRAMAL.NS",
    "GSKCONS.NS": "HINDUNILVR.NS",
    "GRUH.NS": "BANDHANBNK.NS",
    "IBVENTURES.NS": "INDUSINDBK.NS",
    "IDFC.NS": "IDFCFIRSTB.NS",
    "INFRATEL.NS": "BHARTIARTL.NS",
    "L&TFH.NS": "LTFINHOLD.NS",
    "MOTHERSUMI.NS": "SUMICHEM.NS",
    "MCDOWELL-N.NS": "UNITDSPR.NS",
    "MINDTREE.NS": "LTIM.NS",
    "LTI.NS": "LTIM.NS",
    "JUBILANT.NS": "JUBLINGREA.NS",
    "STRTECH.NS": "STLTECH.NS",
    "SYNDIBANK.NS": "CANBK.NS",
    "SRTRANSFIN.NS": "SHRIRAMFIN.NS",
    "TV18BRDCST.NS": "NETWORK18.NS",
    "WELSPUNIND.NS": "WELSPUNLIV.NS",
    "TATAGLOBAL.NS": "TATACONSUM.NS",
    "TATAMTRDVR.NS": "TATAMOTORS.NS",
}

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}

def month_starts(start: date, end: date) -> t.List[date]:
    d = start.replace(day=1)
    out = []
    while d <= end:
        out.append(d)
        d = (d + relativedelta(months=1)).replace(day=1)
    return out

def parse_constituents(b: bytes) -> pd.DataFrame:
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    df = pd.read_csv(io.BytesIO(b))
    cols = {c.lower().strip(): c for c in df.columns}
    sym_col = cols.get("symbol") or cols.get("symbol name") or cols.get("ticker") or "Symbol"
    name_col = cols.get("company name") or cols.get("company") or "Company Name"
    df = df[[sym_col, name_col]].copy()
    df.columns = ["Symbol", "Company"]
    return df.dropna().drop_duplicates().reset_index(drop=True)

def build_membership_monthly(start: date, end: date) -> pd.DataFrame:
    local = CONFIG["use_local_membership_parquet"]
    if local and os.path.exists(local):
        df = pd.read_parquet(local)
        df = df[(df["AsOf"] >= start.strftime("%Y-%m-%d")) & (df["AsOf"] <= end.strftime("%Y-%m-%d"))]
        return df[["AsOf", "Symbol", "Company"]].reset_index(drop=True)
    url = "https://www.nseindia.com/content/indices/ind_nifty200list.csv"
    r = requests.get(url, headers=HEADERS, timeout=20)
    dfm = parse_constituents(r.content)
    ms = month_starts(start, end)
    out = []
    for msd in ms:
        temp = dfm.copy()
        temp["AsOf"] = msd.strftime("%Y-%m-%d")
        out.append(temp)
    return pd.concat(out, ignore_index=True)

def yf_symbol(sym: str) -> str:
    s = sym.strip().upper()
    return s if s.endswith(".NS") else s + CONFIG["india_suffix"]

def fetch_adjusted_prices(tickers: t.List[str], start: str, end: str) -> pd.DataFrame:
    """
    Fetch Adj Close for Yahoo tickers between start and end.
    Handles renamed / delisted tickers gracefully using TICKER_REMAP.
    Detects partial failures even when yfinance doesn't raise.
    """
    frames = []
    all_failed = []

    chunksize = 40
    for i in range(0, len(tickers), chunksize):
        tks = tickers[i:i+chunksize]
        df = yf.download(tks, start=start, end=end, progress=False)["Adj Close"]
        if isinstance(df, pd.Series):
            df = df.to_frame()

        # Detect which tickers are missing from this batch
        fetched = set(df.columns)
        missing = [tk for tk in tks if tk not in fetched]
        if missing:
            print(f"⚠️ Missing from yfinance batch: {missing}")
            all_failed.extend(missing)

        frames.append(df)
        time.sleep(0.1)

    df_all = pd.concat(frames, axis=1).sort_index().ffill()

    # ---- Remap missing tickers ----
    if all_failed:
        remapped = []
        for tk in all_failed:
            if tk in TICKER_REMAP:
                new_tk = TICKER_REMAP[tk]
                if new_tk not in df_all.columns:
                    try:
                        alt = yf.download(new_tk, start=start, end=end, progress=False)["Adj Close"]
                        if not alt.empty:
                            df_all[new_tk] = alt
                            remapped.append((tk, new_tk))
                    except Exception as e:
                        print(f"⚠️ Remap fetch failed for {tk}->{new_tk}: {e}")
        if remapped:
            print("🔁 Applied remapped tickers:")
            for old, new in remapped:
                print(f"   {old} → {new}")

    df_all = df_all.dropna(axis=1, how="all")
    missing_after = [t for t in tickers if t not in df_all.columns]
    if missing_after:
        print(f"⚠️ Still missing {len(missing_after)} tickers (no data found): {missing_after[:10]}")

    return df_all


#def fetch_adjusted_prices(tickers: t.List[str], start: str, end: str) -> pd.DataFrame:
#    frames, failed = [], []
#    for i in range(0, len(tickers), 40):
#        tks = tickers[i:i+40]
#        try:
#            df = yf.download(tks, start=start, end=end, progress=False)["Adj Close"]
#            
#            if isinstance(df, pd.Series):
#                df = df.to_frame()
#            frames.append(df)
#        except Exception:
#            print("ranga: mfailed to find ticker: ", tks)
#            failed.extend(tks)
#    df_all = pd.concat(frames, axis=1).sort_index().ffill()
#    # Remap
#    for tk in failed:
#        if tk in TICKER_REMAP:
#            new_tk = TICKER_REMAP[tk]
#            print("ranga: ticker remapped ", tk, new_tk)
#            alt = yf.download(new_tk, start=start, end=end, progress=False)["Adj Close"]
#            df_all[new_tk] = alt
#    df_all = df_all.dropna(axis=1, how="all")
#    return df_all

def price_on_or_next(df: pd.Series, day: pd.Timestamp):
    if day in df.index:
        return float(df.loc[day])
    later = df.index[df.index >= day]
    return float(df.loc[later[0]]) if len(later) else None

@dataclass
class Lot:
    ticker: str; qty: float; cost_per_share: float; buy_date: date
@dataclass
class Position:
    ticker: str; lots: t.List[Lot] = field(default_factory=list)
    def add_lot(self, qty, price, date): self.lots.append(Lot(self.ticker, qty, price, date))
    def total_qty(self): return sum(l.qty for l in self.lots)
    def market_value(self, price): return self.total_qty()*price
    def sell_all(self, price, date, st, lt):
        proceeds=tax=real=0.0
        for l in self.lots:
            pnl=(price-l.cost_per_share)*l.qty
            real+=pnl
            days=(date-l.buy_date).days
            rate=st if days<365 else lt
            tax+=max(pnl,0)*rate
            proceeds+=l.qty*price-tax
        self.lots=[]; return proceeds,tax,real

def backtest(start: t.Optional[str]=None):
    outdir=Path(CONFIG['output_dir']); outdir.mkdir(parents=True,exist_ok=True)
    today=date.today(); end=(today.replace(day=1)-relativedelta(days=1))
    if start: start_date=datetime.strptime(start,'%Y-%m-%d').date()
    else: start_date=(end-relativedelta(years=CONFIG['start_years_back']))+relativedelta(days=1)
    ms=month_starts(start_date,end)

    membership=build_membership_monthly(start_date,end)
    symbols=sorted(membership['Symbol'].unique()); tickers=[yf_symbol(s) for s in symbols]
    if CONFIG['gold_etf_yf'] not in tickers: tickers.append(CONFIG['gold_etf_yf'])

    start_yf=(start_date-relativedelta(days=370)).strftime('%Y-%m-%d'); end_yf=(end+relativedelta(days=2)).strftime('%Y-%m-%d')
    prices=fetch_adjusted_prices(tickers,start_yf,end_yf)

    first=ms[0]; gp=price_on_or_next(prices[CONFIG['gold_etf_yf']],pd.Timestamp(first))
    gqty=math.floor(CONFIG['capital_gold']/gp); invested=gqty*gp; cash=CONFIG['capital_total']-invested

    tx,holds,positions=[],[],{}
    tx.append(dict(Date=first.strftime('%Y-%m-%d'),Action='BUY',Ticker=CONFIG['gold_etf_yf'],Qty=gqty,Price=gp,Amount=-invested,Tax=0,Note='Initial Gold'))

    for m in ms:
        asof=m.strftime('%Y-%m-%d'); cnx=membership[membership['AsOf']==asof]['Symbol'].unique().tolist()
        if not cnx: continue
        eval_day=pd.Timestamp(m); year_back=eval_day-relativedelta(years=1)
        cands=[]
        for s in cnx:
            tk=yf_symbol(s)
            if tk not in prices.columns: continue
            ps=prices[tk].dropna(); p0=price_on_or_next(ps,eval_day); p1=price_on_or_next(ps,pd.Timestamp(year_back))
            if p0 and p1 and p1>0: cands.append((s,tk,(p0/p1)-1,p0))
        if not cands: continue
        ranked=sorted(cands,key=lambda x:x[2],reverse=True)[:CONFIG['top_n']]
        winset={tk for _,tk,_,_ in ranked}

        for tk in list(positions.keys()):
            if tk==CONFIG['gold_etf_yf']: continue
            if tk not in winset:
                p=price_on_or_next(prices[tk],eval_day);
                if not p: continue
                pr,tax,real=positions[tk].sell_all(p,m,CONFIG['tax_stcg'],CONFIG['tax_ltcg']);cash+=pr
                tx.append(dict(Date=asof,Action='SELL',Ticker=tk,Price=p,Amount=pr,Tax=tax,RealizedPNL=real))
                del positions[tk]

        if cash>0 and ranked:
            per=cash/CONFIG['top_n']
            for _,tk,_,p0 in ranked:
                qty=math.floor(per/p0); cost=qty*p0
                if qty<=0: continue
                if tk not in positions: positions[tk]=Position(tk)
                positions[tk].add_lot(qty,p0,m); cash-=cost
                tx.append(dict(Date=asof,Action='BUY',Ticker=tk,Qty=qty,Price=p0,Amount=-cost,Tax=0))

        eq=sum(positions[tk].market_value(price_on_or_next(prices[tk],pd.Timestamp(m))) for tk in positions if tk!=CONFIG['gold_etf_yf'] and tk in prices.columns)
        gv=price_on_or_next(prices[CONFIG['gold_etf_yf']],pd.Timestamp(m))*gqty
        holds.append(dict(Date=asof,Cash=cash,Equity_Value=eq,Gold_Value=gv,Total=cash+eq+gv))

    hdf=pd.DataFrame(holds); txdf=pd.DataFrame(tx)
    start_val=CONFIG['capital_total']; end_val=hdf.iloc[-1]['Total'] if not hdf.empty else start_val
    years=(datetime.strptime(hdf.iloc[-1]['Date'],'%Y-%m-%d')-datetime.strptime(hdf.iloc[0]['Date'],'%Y-%m-%d')).days/365.25
    cagr=(end_val/start_val)**(1/years)-1 if years>0 else float('nan')
    gain_pct=(end_val/start_val-1)*100

    sells=txdf[txdf['Action']=='SELL']
    wins=(sells[sells['RealizedPNL']>0]).shape[0]; losses=(sells[sells['RealizedPNL']<=0]).shape[0]; total=wins+losses
    win_pct=(wins/total*100) if total>0 else 0; loss_pct=(losses/total*100) if total>0 else 0

    summary=pd.DataFrame([dict(Final_Value=end_val,Gain_Percent=gain_pct,CAGR=cagr*100,Total_Trades=total,Wins=wins,Losses=losses,Win_Pct=win_pct,Loss_Pct=loss_pct)])
    summary.to_csv(outdir/'summary_report.csv',index=False)
    txdf.to_csv(outdir/'transactions.csv',index=False); hdf.to_csv(outdir/'monthly_holdings.csv',index=False)
    print(f"Saved outputs in {outdir.resolve()} | CAGR={cagr*100:.2f}%, Gain={gain_pct:.2f}%")

if __name__=='__main__':
    warnings.simplefilter('ignore',category=FutureWarning)
    p=argparse.ArgumentParser()
    p.add_argument('--years',type=int,default=None,help='Backtest window in years (optional)')
    p.add_argument('--start',type=str,default=None,help='Start date YYYY-MM-DD (optional)')
    a=p.parse_args()
    if a.years: CONFIG['start_years_back']=a.years
    backtest(a.start)

