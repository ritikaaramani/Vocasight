"""Word error rate of the engine over recorded clips (owner: Person B).

Usage:
    python eval/wer.py                         # all speakers under data/clips/
    python eval/wer.py --clips data/clips --corrected

Expects data/clips/<speaker>/transcripts.csv (written by eval/record.py).
Prints per-speaker and overall WER and writes results/wer.csv (one row per clip).
--corrected also runs eval.correct.correct() and reports corrected WER.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def normalize(text: str) -> str:
    text = re.sub(r"[^a-z0-9' ]+", " ", text.lower())
    return " ".join(text.split())


def load_clips(clips_dir: Path) -> list[dict]:
    rows = []
    for csv_path in sorted(clips_dir.glob("*/transcripts.csv")):
        speaker = csv_path.parent.name
        with csv_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({"speaker": speaker, "file": csv_path.parent / r["file"], "ref": r["text"]})
    return rows


def main() -> None:
    import jiwer

    from engine.transcribe import transcribe

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", default=str(REPO_ROOT / "data" / "clips"))
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "wer.csv"))
    ap.add_argument("--corrected", action="store_true", help="also apply eval.correct.correct()")
    args = ap.parse_args()

    if args.corrected:
        from eval.correct import correct

    clips = load_clips(Path(args.clips))
    if not clips:
        raise SystemExit(f"No */transcripts.csv found under {args.clips}")

    results = []
    history: dict[str, list[str]] = defaultdict(list)
    for c in clips:
        out = transcribe(c["file"])
        row = {"speaker": c["speaker"], "file": c["file"].name, "ref": normalize(c["ref"]),
               "raw": normalize(out["raw"]), "time_taken": out["time_taken"]}
        row["wer_raw"] = jiwer.wer(row["ref"], row["raw"]) if row["raw"] else 1.0
        if args.corrected:
            fixed = correct(out["nbest"], history[c["speaker"]], out["scores"])
            history[c["speaker"]].append(fixed)
            row["corrected"] = normalize(fixed)
            row["wer_corrected"] = jiwer.wer(row["ref"], row["corrected"]) if row["corrected"] else 1.0
        results.append(row)
        print(f"{c['speaker']}/{row['file']}: ref='{row['ref']}' raw='{row['raw']}'")

    def corpus_wer(rows: list[dict], key: str) -> float:
        hyps = [r[key] or "<empty>" for r in rows]
        return jiwer.wer([r["ref"] for r in rows], hyps)

    by_speaker = defaultdict(list)
    for r in results:
        by_speaker[r["speaker"]].append(r)

    print("\nspeaker      clips  WER_raw" + ("  WER_corrected" if args.corrected else ""))
    for spk, rows in sorted(by_speaker.items()) + [("OVERALL", results)]:
        line = f"{spk:<12} {len(rows):>5}  {corpus_wer(rows, 'raw'):7.3f}"
        if args.corrected:
            line += f"  {corpus_wer(rows, 'corrected'):13.3f}"
        print(line)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
