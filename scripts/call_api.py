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

    Retries once on a 403 from a login token that rotated mid-call.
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


def call_endpoint(name: str, body: dict, region: str, client=None) -> tuple[dict, float]:
    """Same request to the SageMaker serverless endpoint."""
    import boto3

    client = client or boto3.client("sagemaker-runtime", region_name=region)
    t0 = time.perf_counter()
    r = client.invoke_endpoint(
        EndpointName=name, ContentType="application/json", Body=json.dumps(body)
    )
    out = json.loads(r["Body"].read())
    return out, (time.perf_counter() - t0) * 1000


def bench(url: str, n: int, region: str, endpoint: str | None = None) -> dict:
    """Tag ``n`` gold_dev films one by one and summarise latency and routing."""
    import boto3
    import numpy as np
    import pandas as pd

    from tagger.common.config import load_settings, resolve

    gold = resolve(load_settings()["paths"]["gold"]) / "gold_candidates.parquet"
    films = pd.read_parquet(gold).query("split == 'gold_dev'").head(n)
    session = boto3.Session()
    sm = boto3.client("sagemaker-runtime", region_name=region) if endpoint else None
    rows = []
    for f in films.itertuples():
        body = {"title": f.title, "plot": f.plot}
        if endpoint:
            out, ms = call_endpoint(endpoint, body, region, sm)
        else:
            out, ms = call(url, body, region, session)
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
    p.add_argument("--url", help="function URL (terraform output api_url)")
    p.add_argument("--endpoint", help="SageMaker endpoint name instead of the URL")
    p.add_argument("--region", default="ap-south-1")
    p.add_argument("--title", default="")
    p.add_argument("--plot")
    p.add_argument("--bench", type=int, help="tag this many gold_dev films and summarise")
    p.add_argument("--out", default="api_latency.json", help="file under reports/metrics")
    args = p.parse_args()
    if not (args.url or args.endpoint):
        p.error("give --url or --endpoint")
    if args.bench:
        out = bench(args.url, args.bench, args.region, args.endpoint)
        path = ROOT / "reports" / "metrics" / args.out
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    elif args.plot:
        body = {"title": args.title, "plot": args.plot}
        if args.endpoint:
            out, ms = call_endpoint(args.endpoint, body, args.region)
        else:
            out, ms = call(args.url, body, args.region)
        out["round_trip_ms"] = round(ms, 1)
    else:
        p.error("give --plot or --bench")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
