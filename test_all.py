"""Runs every test, one after the other, and saves the results in test_results/. Takes about 25 minutes.

Run:  .\\.venv\\Scripts\\python.exe test_all.py
"""
import traceback

import test_attacks
import test_claims
import test_edits
import test_search

for number, test in enumerate((test_search, test_edits, test_attacks, test_claims), 1):
    print(f"\n=== {number} of 4: {test.__name__} ===\n", flush=True)
    try:
        test.main()
    except KeyboardInterrupt:
        print("\nStopped.")
        break
    except Exception:
        traceback.print_exc()          # one broken test shouldn't stop the others
