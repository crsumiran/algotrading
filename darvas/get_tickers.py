import io
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"
}


def read_tables(url):
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return pd.read_html(io.StringIO(response.text))

def get_sp500_tickers():
    url = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    table = read_tables(url)
    df = table[0]
    if 'Symbol' not in df.columns or len(df) < 450:
        raise RuntimeError("Unexpected S&P 500 table format")
    return df['Symbol'].tolist()

def get_nasdaq100_tickers():
    url = 'https://api.nasdaq.com/api/quote/list-type/nasdaq100'
    headers = {
        **HEADERS,
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://www.nasdaq.com",
        "Referer": "https://www.nasdaq.com/",
    }
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    rows = response.json()["data"]["data"]["rows"]
    tickers = [row["symbol"] for row in rows]
    if len(tickers) < 90:
        raise RuntimeError("Unexpected Nasdaq-100 constituent count")
    return tickers

if __name__ == "__main__":
    sp500 = get_sp500_tickers()
    nasdaq100 = get_nasdaq100_tickers()
    sp500 = {t.replace('.', '-') for t in sp500}
    nasdaq100 = {t.replace('.', '-') for t in nasdaq100}
    all_tickers = sorted(sp500 | nasdaq100)
    # Clean tickers (replace dots with hyphens for yfinance)
    with (BASE_DIR / "tickers.txt").open("w") as f:
        f.write("\n".join(all_tickers) + "\n")
    membership = pd.DataFrame({
        "ticker": all_tickers,
        "in_current_sp500": [t in sp500 for t in all_tickers],
        "in_current_nasdaq100": [t in nasdaq100 for t in all_tickers],
    })
    membership.to_csv(BASE_DIR / "universe_current.csv", index=False)
    print(f"Wrote {len(all_tickers)} tickers to tickers.txt")
