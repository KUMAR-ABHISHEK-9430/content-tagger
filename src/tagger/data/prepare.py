"""Build ``films.parquet``, the splits and the gold candidates from the raw files.

Run with ``python -m tagger.data.prepare``.
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from tagger.common.config import load_settings, load_yaml, resolve
from tagger.common.tags import load_tags
from tagger.data.clean import clean_plots, read_wiki
from tagger.data.genres import GenreMapper, check_targets
from tagger.data.gold import sample_gold, split_gold
from tagger.data.labels import add_silver_labels
from tagger.data.split import split_films
from tagger.data.tmdb import match_tmdb, read_tmdb

log = logging.getLogger(__name__)
SILVER = ["genre_tags", "theme_tags", "advisory_tags"]
KEEP = [
    "film_id", "title", "year", "origin", "genre_raw", "plot", "plot_words",
    "genre_tags", "has_genre", "theme_tags", "has_theme", "advisory_tags", "has_advisory",
    "tmdb_match",
]  # fmt: skip


def run(settings: dict) -> dict:
    """Run the whole preparation and return the summary written to reports."""
    paths, dcfg = settings["paths"], settings["data"]
    raw, processed = resolve(paths["raw"]), resolve(paths["processed"])
    gold_dir, reports = resolve(paths["gold"]), resolve(paths["reports"]) / "data"
    for d in (processed, gold_dir, reports):
        d.mkdir(parents=True, exist_ok=True)

    tags = load_tags()
    wiki, counts = clean_plots(read_wiki(raw / dcfg["wiki_file"]), dcfg["min_plot_words"])
    log.info("films after cleaning: %d", len(wiki))

    tmdb = read_tmdb(raw / dcfg["tmdb_file"])
    matches = match_tmdb(wiki, tmdb, dcfg["year_tolerance"], dcfg["fuzzy_threshold"])

    keyword_map = load_yaml("keyword_map.yaml")
    for group in ("theme", "advisory"):
        check_targets(keyword_map[group], set(tags.in_group(group)))
    mapper = GenreMapper(load_yaml("genre_map.yaml"), known_tags=tags.in_group("genre"))
    films = add_silver_labels(wiki, tmdb, matches, mapper, keyword_map)[KEEP]

    cand_path = gold_dir / "gold_candidates.parquet"
    if cand_path.exists():
        # never resample once labelling may have started
        gold = pd.read_parquet(cand_path)
        log.info("reusing %d gold candidates", len(gold))
    else:
        g = settings["gold"]
        gold = sample_gold(films, SILVER, g["size"], g["min_per_tag"], settings["seed"])
        gold["split"] = split_gold(gold, SILVER, g["dev_size"], settings["seed"])
        gold.to_parquet(cand_path, index=False)

    s = settings["splits"]
    films["split"] = split_films(
        films, set(gold["film_id"]), s["train"], s["val"], settings["seed"]
    )
    films.to_parquet(processed / "films.parquet", index=False)
    for name in ("train", "val", "catalogue_holdout"):
        films[films["split"] == name].to_parquet(processed / f"{name}.parquet", index=False)

    pd.DataFrame(mapper.unmapped.most_common(), columns=["word", "count"]).to_csv(
        reports / "unmapped_genres.csv", index=False
    )
    kw = tmdb.loc[matches["tmdb_idx"], "tmdb_keywords"].explode().dropna().value_counts()
    pd.DataFrame(
        {
            "keyword": kw.index,
            "count": kw.values,
            "mapped_to": [
                keyword_map["theme"].get(k, []) + keyword_map["advisory"].get(k, [])
                for k in kw.index
            ],
        }
    ).to_csv(reports / "tmdb_keywords.csv", index=False)
    summary = {
        "rows": counts,
        "genre_mapped_share": round(float(films["has_genre"].mean()), 4),
        "tmdb_films": len(tmdb),
        "tmdb_matched": len(matches),
        "tmdb_match_rate": round(len(matches) / max(len(tmdb), 1), 4),
        "tmdb_match_types": matches["match_type"].value_counts().to_dict(),
        "films_with_theme_labels": int(films["has_theme"].sum()),
        "splits": films["split"].value_counts().to_dict(),
        "gold_splits": gold["split"].value_counts().to_dict(),
        "tag_counts": _tag_counts(films),
        "gold_tag_counts": _tag_counts(gold),
    }
    (reports / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _tag_counts(df: pd.DataFrame) -> dict[str, int]:
    out: dict[str, int] = {}
    for col in SILVER:
        for ts in df[col]:
            for t in ts:
                out[t] = out.get(t, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    summary = run(load_settings())
    print(json.dumps({k: summary[k] for k in ("rows", "tmdb_match_rate", "splits")}, indent=2))


if __name__ == "__main__":
    main()
