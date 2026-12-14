"""Label the gold set in the terminal.

    python scripts/label_gold.py --labeller abhishek

Shows one plot at a time with the tag list. Type the numbers of the tags that apply
(e.g. "1 5 12"), Enter for none, "s" to skip, "b" to redo the last film, "q" to quit.
Progress is saved after every film, so you can stop and resume any time.
"""

from __future__ import annotations

import argparse
import shutil
import textwrap

import pandas as pd

from tagger.common.config import load_settings, resolve
from tagger.common.tags import GROUPS, load_tags
from tagger.data.gold import append_label, load_labels, parse_selection


def show_tags(tags) -> list[str]:
    order = []
    for group in GROUPS:
        print(f"\n  {group.upper()}")
        for name in tags.in_group(group):
            order.append(name)
            t = next(x for x in tags.tags if x.name == name)
            print(f"  {len(order):>2}. {name:<20} {t.definition}")
    return order


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--labeller", required=True)
    p.add_argument("--split", choices=["gold_dev", "gold_test", "all"], default="all")
    args = p.parse_args()

    settings = load_settings()
    gold_dir = resolve(settings["paths"]["gold"])
    out = gold_dir / "gold_labels.jsonl"
    cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
    if args.split != "all":
        cand = cand[cand["split"] == args.split]
    tags = load_tags()
    width = min(shutil.get_terminal_size().columns, 110)

    done = load_labels(out)
    todo = cand[~cand["film_id"].isin(done)].reset_index(drop=True)
    print(f"{len(done)} labelled, {len(todo)} to go")
    i, last = 0, None
    while i < len(todo):
        film = todo.iloc[i]
        print("\n" + "=" * width)
        print(f"[{len(done) + 1}/{len(cand)}]  {film['title']} ({film['year']})")
        print("=" * width)
        print(textwrap.fill(film["plot"], width=width))
        order = show_tags(tags)
        ans = input("\ntags> ").strip().lower()
        if ans == "q":
            break
        if ans == "s":
            i += 1
            continue
        if ans == "b" and last is not None:
            i = last
            continue
        idx = parse_selection(ans, len(order))
        if idx is None:
            print("could not read that, try again")
            continue
        picked = [order[j] for j in idx]
        append_label(out, film["film_id"], picked, args.labeller)
        done[film["film_id"]] = {"tags": picked}
        print("saved:", ", ".join(picked) or "(none)")
        last, i = i, i + 1
    print(f"\n{len(load_labels(out))} films labelled in {out}")


if __name__ == "__main__":
    main()
