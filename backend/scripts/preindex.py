import sys
import json
sys.path.insert(0, ".")

from app.ingestion import ingest

TICKERS = ["AAPL", "TSLA", "PLTR", "META"]

for ticker in TICKERS:
    print(f"\n{'='*50}")
    print(f"Ingesting {ticker}")
    print(f"{'='*50}")

    result = {}
    for event in ingest(ticker, result):
        data = json.loads(event["data"])
        if "message" in data:
            print(f"  {data['message']}")

    if "indexes" in result:
        print(f"  ✓ {ticker} indexed successfully")
    else:
        print(f"  ✗ {ticker} indexing failed")

print(f"\n{'='*50}")
print("Pre-indexing complete")
print(f"{'='*50}")
