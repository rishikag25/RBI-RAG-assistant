import argparse
import time
import requests

import fetch_rbi

DEFAULT_END_PRID = 63742  # Oct 7, 2026 Monetary Policy Statement (63rd MPC)
SAVE_EVERY = 10           # Checkpoint to disk every 10 inspected IDs


def main():
    parser = argparse.ArgumentParser(
        description="Backfill older RBI press releases below the current binder."
    )
    parser.add_argument(
        "--end",
        type=int,
        default=DEFAULT_END_PRID,
        help=f"Lowest PRID to check (default: {DEFAULT_END_PRID}, Oct 7, 2026 MPC).",
    )
    args = parser.parse_args()

    fetch_rbi.DATA_DIR.mkdir(exist_ok=True)
    releases = fetch_rbi.load_json(fetch_rbi.RELEASES_FILE, [])
    seen_prids = set(fetch_rbi.load_json(fetch_rbi.SEEN_FILE, []))
    saved_prids = {item["prid"] for item in releases}

    if not seen_prids:
        raise RuntimeError("No seen PRIDs found. Run fetch_rbi.py first.")

    start_prid = max(seen_prids)
    end_prid = args.end
    candidates = [
        p for p in range(start_prid, end_prid - 1, -1) if p not in seen_prids
    ]

    if not candidates:
        print(f"Already checked all IDs down to {end_prid}.")
        return

    total = len(candidates)
    print(f"Backfilling {total} unseen ID(s) between {end_prid} and {start_prid}")
    print("Saves every 10 IDs — safe to stop with Ctrl+C and resume later.\n")

    added = 0
    checked = 0
    try:
        for i, prid in enumerate(candidates, 1):
            try:
                result = fetch_rbi.fetch_release(prid)
            except requests.RequestException as err:
                print(f"[{i}/{total}] ERR  {prid}: {err}")
                time.sleep(fetch_rbi.REQUEST_DELAY)
                continue

            seen_prids.add(prid)
            checked += 1

            if result["status"] == "keep":
                rec = result["record"]
                if prid not in saved_prids:
                    releases.append(rec)
                    saved_prids.add(prid)
                    added += 1
                print(
                    f"[{i}/{total}] KEEP {prid} | {rec['date']} "
                    f"| {rec['word_count']}w | {rec['title'][:55]}"
                )
            else:
                print(f"[{i}/{total}] SKIP {prid} ({result['reason']})")

            if checked % SAVE_EVERY == 0:
                releases.sort(key=lambda r: r["prid"], reverse=True)
                fetch_rbi.save_json(fetch_rbi.RELEASES_FILE, releases)
                fetch_rbi.save_json(fetch_rbi.SEEN_FILE, sorted(seen_prids))

            time.sleep(fetch_rbi.REQUEST_DELAY)
    finally:
        releases.sort(key=lambda r: r["prid"], reverse=True)
        fetch_rbi.save_json(fetch_rbi.RELEASES_FILE, releases)
        fetch_rbi.save_json(fetch_rbi.SEEN_FILE, sorted(seen_prids))

    print(
        f"\nDone! Checked {checked} ID(s), added {added} new release(s). "
        f"Total saved in binder: {len(releases)}"
    )
    print(f"Lowest seen PRID is now: {min(seen_prids)}")


if __name__ == "__main__":
    main()