"""Send SigV4-signed requests to the API's function URL.

    python scripts/call_api.py --url https://xxx.lambda-url.ap-south-1.on.aws/ \
        --title "Heat" --plot "A crew of thieves ..."
    python scripts/call_api.py --url ... --bench 50     # gold_dev plots, latency summary

Credentials come from the usual AWS profile (AWS_PROFILE), never from this file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def call(url: str, body: dict, region: str, session=None) -> tuple[dict, float]:
    """POST /tag; returns the reply and the round trip in ms.

    `aws login` credentials last ~15 minutes and are rotated near expiry, so a request
    signed just before a rotation can come back 403 "security token ... invalid". That
    case is retried once with credentials fetched again; only the successful call is timed.
    """
    import boto3
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    session = session or boto3.Session()
    data = json.dumps(body).encode()
    for attempt in (1, 2):
        creds = session.get_credentials().get_frozen_credentials()
        req = AWSRequest("POST", url.rstrip("/") + "/tag", data=data,
                         headers={"content-type": "application/json"})  # fmt: skip
        SigV4Auth(creds, "lambda", region).add_auth(req)
        r = urllib.request.Request(req.url, data=data, headers=dict(req.headers), method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                out = json.loads(resp.read())
            return out, (time.perf_counter() - t0) * 1000
        except urllib.error.HTTPError as e:
            if attempt == 2 or e.code != 403 or b"security token" not in e.read():
                raise
            session = boto3.Session()  # drop the stale credentials
    raise AssertionError("unreachable")


def bench(url: str, n: int, region: str) -> dict:
    """Tag ``n`` gold_dev films one by one and summarise latency and routing."""
    import boto3
    import numpy as np
    import pandas as pd

    from tagger.common.config import load_settings, resolve

    gold = resolve(load_settings()["paths"]["gold"]) / "gold_candidates.parquet"
    films = pd.read_parquet(gold).query("split == 'gold_dev'").head(n)
    session = boto3.Session()
    rows = []
    for f in films.itertuples():
        out, ms = call(url, {"title": f.title, "plot": f.plot}, region, session)
        rows.append({"rtt_ms": ms, "server_ms": out["latency_ms"], "cold": out["cold_start"],
                     "path": out["path"]})  # fmt: skip
    df = pd.DataFrame(rows)
    warm = df[~df["cold"]]
    return {
        "n": len(df),
        "cold_starts": int(df["cold"].sum()),
        "cold_rtt_ms": round(float(df.loc[df["cold"], "rtt_ms"].max()), 1)
        if df["cold"].any()
        else None,
        "warm_rtt_p50_ms": round(float(np.percentile(warm["rtt_ms"], 50)), 1),
        "warm_rtt_p95_ms": round(float(np.percentile(warm["rtt_ms"], 95)), 1),
        "server_p50_ms": round(float(np.percentile(warm["server_ms"], 50)), 1),
        "server_p95_ms": round(float(np.percentile(warm["server_ms"], 95)), 1),
        "share_llm": round(float((df["path"] == "llm").mean()), 3),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Call the tagging API.")
    p.add_argument("--url", required=True, help="function URL (terraform output api_url)")
    p.add_argument("--region", default="ap-south-1")
    p.add_argument("--title", default="")
    p.add_argument("--plot")
    p.add_argument("--bench", type=int, help="tag this many gold_dev films and summarise")
    args = p.parse_args()
    if args.bench:
        out = bench(args.url, args.bench, args.region)
        path = ROOT / "reports" / "metrics" / "api_latency.json"
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    elif args.plot:
        out, ms = call(args.url, {"title": args.title, "plot": args.plot}, args.region)
        out["round_trip_ms"] = round(ms, 1)
    else:
        p.error("give --plot or --bench")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
