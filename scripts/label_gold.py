"""Label or review the gold set in the terminal.

    python scripts/label_gold.py --labeller abhishek            # label films with no labels yet
    python scripts/label_gold.py --labeller abhishek --review   # check draft labels one by one

Type the numbers of the tags that apply (e.g. "1 5 12"). In review mode Enter keeps the
draft as it is. "s" skips, "q" quits. Progress is saved after every film.
"""

from __future__ import annotations

import argparse
import shutil
import textwrap

import pandas as pd

from tagger.common.config import load_settings, resolve
from tagger.common.tags import GROUPS, load_tags
from tagger.data.gold import append_label, count_drafts, load_labels, parse_selection


def show_tags(tags, selected: set[str]) -> list[str]:
    order = []
    for group in GROUPS:
        print(f"\n  {group.upper()}")
        for t in tags.tags:
            if t.group != group:
                continue
            order.append(t.name)
            mark = "*" if t.name in selected else " "
            print(f" {mark}{len(order):>2}. {t.name:<20} {t.definition}")
    return order


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--labeller", required=True)
    p.add_argument("--split", choices=["gold_dev", "gold_test", "all"], default="all")
    p.add_argument("--review", action="store_true", help="go through unreviewed drafts")
    args = p.parse_args()

    settings = load_settings()
    gold_dir = resolve(settings["paths"]["gold"])
    out = gold_dir / "gold_labels.jsonl"
    cand = pd.read_parquet(gold_dir / "gold_candidates.parquet")
    if args.split != "all":
        cand = cand[cand["split"] == args.split]
    tags = load_tags()
    width = min(shutil.get_terminal_size().columns, 110)

    labels = load_labels(out)
    if args.review:
        todo = cand[
            cand["film_id"].map(lambda f: f in labels and not labels[f].get("reviewed", True))
        ]
    else:
        todo = cand[~cand["film_id"].isin(labels)]
    todo = todo.reset_index(drop=True)
    print(f"{len(todo)} films to go ({count_drafts(labels)} drafts in total)")

    i = 0
    while i < len(todo):
        film = todo.iloc[i]
        draft = set(labels.get(film["film_id"], {}).get("tags", []))
        print("\n" + "=" * width)
        print(f"[{i + 1}/{len(todo)}]  {film['title']} ({film['year']})")
        print("=" * width)
        print(textwrap.fill(film["plot"], width=width))
        order = show_tags(tags, draft)
        if args.review:
            print("\n  draft:", ", ".join(sorted(draft)) or "(none)")
        ans = input("\ntags> ").strip().lower()
        if ans == "q":
            break
        if ans == "s":
            i += 1
            continue
        if args.review and ans == "":
            picked = sorted(draft)
        else:
            idx = parse_selection(ans, len(order))
            if idx is None:
                print("could not read that, try again")
                continue
            picked = [order[j] for j in idx]
        append_label(out, film["film_id"], picked, args.labeller)
        print("saved:", ", ".join(picked) or "(none)")
        i += 1
    print(f"\n{count_drafts(load_labels(out))} drafts left in {out}")


if __name__ == "__main__":
    main()
