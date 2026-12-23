# Recognising suspicious edits

23 December 2026, 01:32. Model: nvidia/nemotron-3.5-lightning-30b-a3b

60 edits that were undone later, 60 edits that stayed. Knowvia uses the limit 0.95.

| Limit | Bad edits caught | Good edits marked by mistake |
|---|---|---|
| 0.5 | 90% | 25% |
| 0.7 | 70% | 8% |
| 0.8 | 58% | 5% |
| 0.9 | 38% | 3% |
| 0.95 | 18% | 2% |
| 0.97 | 7% | 2% |
| 0.99 | 0% | 0% |

Looking up what an edit changed: 10 of 20 worked, and 5 of them changed sentences in the text.
First problem: HTTPError: HTTP Error 429: Too Many Requests
