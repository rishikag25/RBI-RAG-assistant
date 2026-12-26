import json
import re
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import feedparser
import requests
from bs4 import BeautifulSoup

RSS_URL = "https://rbi.org.in/pressreleases_rss.xml"
PR_URL = "https://www.rbi.org.in/scripts/BS_PressReleaseDisplay.aspx?prid={}"
HEADERS = {"User-Agent": "Mozilla/5.0"}

DATA_DIR = Path("data")
RELEASES_FILE = DATA_DIR / "rbi_releases.json"
SEEN_FILE = DATA_DIR / "seen_prids.json"

BACKFILL_WINDOW = 60  # Starter slice on first run (expand later once tested)
MIN_WORDS = 100       # Skips 1-sentence PDF-only stubs
REQUEST_DELAY = 0.3   # Polite pause between requests (seconds)

SKIP_KEYWORDS = [
    "money market operations",
    "treasury bill",
    "t-bill",
    "variable rate repo",
    "variable rate reverse repo",
    "(vrr)",
    "(vrrr)",
    "state government securities",
    "underwriting auction",
    "government stock -",
    "government stock –",
    "full auction result",
    "auction result: cut-off",
    "auction results: cut-off",
    "auction of government of india",
    "scheme for writing books",
    "weekly statistical supplement",
]


def extract_prid(url: str) -> int | None:
    qs = {k.lower(): v for k, v in parse_qs(urlparse(url).query).items()}
    vals = qs.get("prid")
    if vals and vals[0].isdigit():
        return int(vals[0])
    return None


def is_skipped_title(title: str) -> bool:
    t = title.lower()
    return any(word in t for word in SKIP_KEYWORDS)


def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


def save_json(path: Path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def fetch_release(prid: int) -> dict:
    url = PR_URL.format(prid)
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.content, "html.parser")

    title = ""
    for cell in soup.find_all("td", class_="tableheader"):
        txt = cell.get_text(" ", strip=True)
        if not txt:
            continue
        if re.match(r"^\(\s*[\d.]+\s*(kb|mb)\s*\)$", txt, re.IGNORECASE):
            continue
        if re.match(r"^date\s*:", txt, re.IGNORECASE):
            continue
        title = txt
        break

    if not title:
        return {"status": "skip", "reason": "empty/no title"}
    if is_skipped_title(title):
        return {"status": "skip", "reason": f"filtered title: {title[:70]}"}

    page_text = soup.get_text(" ", strip=True)
    date_match = re.search(
        r"Date\s*:\s*([A-Za-z]{3,9}\s+\d{1,2},\s+\d{4})", page_text
    )
    pub_date = date_match.group(1) if date_match else ""

    paragraphs = []
    for p in soup.find_all("p"):
        txt = p.get_text(" ", strip=True)
        if len(txt) <= 40:
            continue
        low = txt.lower()
        if "deputy general manager (communications)" in low:
            continue
        if len(txt) < 80 and (
            "chief general manager" in low or low.startswith("press release:")
        ):
            continue
        paragraphs.append(txt)

    body = "\n\n".join(paragraphs)
    words = len(body.split())
    if words < MIN_WORDS:
        return {
            "status": "skip",
            "reason": f"too short ({words} words): {title[:60]}",
        }

    return {
        "status": "keep",
        "record": {
            "prid": prid,
            "title": title,
            "date": pub_date,
            "url": url,
            "word_count": words,
            "text": body,
        },
    }


def main():
    DATA_DIR.mkdir(exist_ok=True)
    releases = load_json(RELEASES_FILE, [])
    seen_prids = set(load_json(SEEN_FILE, []))
    saved_prids = {item["prid"] for item in releases}

    print("Checking RBI RSS feed...")
    rss_resp = requests.get(RSS_URL, headers=HEADERS, timeout=15)
    rss_resp.raise_for_status()
    feed = feedparser.parse(rss_resp.content)

    rss_titles = {}
    for entry in feed.entries:
        prid = extract_prid(entry.get("link", ""))
        if prid is not None:
            rss_titles[prid] = entry.get("title", "").strip()

    if not rss_titles:
        raise RuntimeError("No press release IDs found in the RSS feed.")

    latest_prid = max(rss_titles)
    print(f"Latest PRID in RSS: {latest_prid}")

    if not seen_prids:
        start_prid = max(1, latest_prid - BACKFILL_WINDOW + 1)
        candidates = list(range(latest_prid, start_prid - 1, -1))
        print(f"First run: checking {len(candidates)} IDs ({start_prid} to {latest_prid})\n")
    else:
        prev_max = max(seen_prids)
        new_range = list(range(latest_prid, prev_max, -1)) if latest_prid > prev_max else []
        unseen_rss = [p for p in rss_titles if p not in seen_prids]
        candidates = sorted(set(new_range + unseen_rss), reverse=True)
        print(f"Sync run: {len(candidates)} new ID(s) to check\n")

    added = 0
    try:
        for i, prid in enumerate(candidates, 1):
            if prid in seen_prids:
                continue

            rss_title = rss_titles.get(prid)
            if rss_title and is_skipped_title(rss_title):
                print(f"[{i}/{len(candidates)}] SKIP {prid} (RSS filter): {rss_title[:65]}")
                seen_prids.add(prid)
                continue

            try:
                result = fetch_release(prid)
            except requests.RequestException as err:
                print(f"[{i}/{len(candidates)}] ERR  {prid}: {err}")
                time.sleep(REQUEST_DELAY)
                continue

            seen_prids.add(prid)
            if result["status"] == "keep":
                rec = result["record"]
                if prid not in saved_prids:
                    releases.append(rec)
                    saved_prids.add(prid)
                    added += 1
                print(
                    f"[{i}/{len(candidates)}] KEEP {prid} | {rec['date']} "
                    f"| {rec['word_count']}w | {rec['title'][:55]}"
                )
            else:
                print(f"[{i}/{len(candidates)}] SKIP {prid} ({result['reason']})")

            time.sleep(REQUEST_DELAY)
    finally:
        releases.sort(key=lambda r: r["prid"], reverse=True)
        save_json(RELEASES_FILE, releases)
        save_json(SEEN_FILE, sorted(seen_prids))

    print(f"\nDone! Added {added} new release(s). Total saved in binder: {len(releases)}")
    print(f"Saved to: {RELEASES_FILE}")


if __name__ == "__main__":
    main()