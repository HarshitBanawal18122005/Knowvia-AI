"""Measures how well suspicious edits are recognised, with real edits of the English Wikipedia. Doesn't use the NVIDIA AI.

Run:  .\\.venv\\Scripts\\python.exe test_edits.py

It takes edits from two days ago. Some of them were undone by other editors since then, the others stayed. A good limit
catches many of the first kind and few of the second.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode

from test_helpers import Report, backend

HOW_MANY = 60
UNDOING = {"mw-undo", "mw-rollback", "mw-manual-revert"}


def edits(undone: bool) -> list:
    start = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    query = {"action": "query", "list": "recentchanges", "rcnamespace": 0, "rctype": "edit", "rcshow": "!bot", "rcprop": "ids|tags",
             "rclimit": 200, "rcstart": start, "format": "json", "formatversion": 2}
    if undone:
        query["rctag"] = "mw-reverted"
    found = backend.get_json("https://en.wikipedia.org/w/api.php?" + urlencode(query), timeout=20)["query"]["recentchanges"]
    return [e for e in found if ("mw-reverted" in e["tags"]) == undone and not UNDOING & set(e["tags"])][:HOW_MANY]


def risk(edit: dict):
    try:
        return backend.edit_risk(edit["revid"])
    except Exception as error:
        return f"{type(error).__name__}: {error}"


def changes(edit: dict):
    try:
        return len(backend.changed_sentences("en.wikipedia.org", edit["old_revid"], edit["revid"]))
    except Exception as error:
        return f"{type(error).__name__}: {error}"


def main():
    report = Report("edits", "Recognising suspicious edits")
    try:
        undone, stayed = edits(True), edits(False)
    except Exception as error:
        print(f"Wikipedia could not be reached: {type(error).__name__}: {error}")
        return
    with ThreadPoolExecutor(max_workers=4) as pool:
        undone_risks, stayed_risks = list(pool.map(risk, undone)), list(pool.map(risk, stayed))
    changed = [changes(edit) for edit in undone[:20]]            # one at a time, Wikipedia blocks too many at once
    failed = [r for r in undone_risks + stayed_risks if isinstance(r, str)]
    if failed:
        report.add(f"No risk score for {len(failed)} edits. First reason: {failed[0][:200]}")
        report.add()
    undone_risks, stayed_risks = [[r for r in risks if not isinstance(r, str)] for risks in (undone_risks, stayed_risks)]
    if undone_risks and stayed_risks:
        report.add(f"{len(undone_risks)} edits that were undone later, {len(stayed_risks)} edits that stayed. Knowvia uses the limit {backend.RISK_LIMIT}.")
        report.add()
        report.table(["Limit", "Bad edits caught", "Good edits marked by mistake"],
                     [[limit, f"{sum(r >= limit for r in undone_risks) / len(undone_risks):.0%}", f"{sum(r >= limit for r in stayed_risks) / len(stayed_risks):.0%}"]
                      for limit in (0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.99)])
    broken = [c for c in changed if isinstance(c, str)]
    report.add(f"Looking up what an edit changed: {len(changed) - len(broken)} of {len(changed)} worked, and "
               f"{sum(1 for c in changed if not isinstance(c, str) and c)} of them changed sentences in the text.")
    if broken:
        report.add(f"First problem: {broken[0][:200]}")
    report.save()


if __name__ == "__main__":
    main()
