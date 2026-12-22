# Knowvia

Ask a question and get an answer built from Wikipedia, with the articles it used.

Knowvia searches a local database of millions of Wikipedia articles, reads the best matches in full, and lets an
AI model (NVIDIA Nemotron) write the answer. Every claim taken from an article is marked with a link to it. When
no article fits, Knowvia says that the answer comes from the AI's own knowledge.

## How it works

1. The AI turns your question into a short search query. It fixes typos and uses the chat to understand follow-ups.
2. SQLite full-text search (FTS5) finds matching articles in the local database.
3. The results are ranked, so the main article comes before lists and side topics. If no article has the topic as its
   title, Wikipedia's own search is used too, and the AI drops results that don't fit.
4. The full text of the best three articles is read from Wikipedia, and the parts that fit the question are picked.
5. The AI writes the answer from those parts, and you see it as it is written.
6. Every source marker is compared with its article. Wrong numbers are corrected, and unsupported ones are removed.

**Deep research** is for bigger questions. It splits the question into smaller ones, searches each of them, checks what
is still missing, searches again, and writes a longer answer from up to 8 articles. Turn it on below the question box.

## Setup

You need Python 3.11 or newer and an API key from [build.nvidia.com](https://build.nvidia.com). The finished database
is about 9 GB, and building it needs extra space for the dataset and the CSV file.

**1. Install**

```powershell
git clone https://github.com/HarshitBanawal18122005/Knowvia-AI.git
cd Knowvia-AI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

**2. Build the database**

The database is too large for GitHub. Download a Wikipedia dataset as a ZIP of Parquet files with the columns `name`,
`abstract` and `url`, then run:

```powershell
.\.venv\Scripts\python.exe build_dataset.py path\to\archive.zip
.\.venv\Scripts\python.exe build_index.py
```

**3. Add your key**

Copy `.env.example` to `.env`, then fill in your NVIDIA key and the path to `wikipedia_index.db`.

**4. Run**

```powershell
.\.venv\Scripts\python.exe -m streamlit run curio_app.py
```

The app opens at http://localhost:8501. Only your own computer can open it (see `.streamlit/config.toml`).

## Check that search works

```powershell
.\.venv\Scripts\python.exe test_search.py
```

This runs 19 searches, such as "world war 2" and "Who is Beyoncé?", and checks that the right article comes first.

## Files

| File | What it does |
|---|---|
| `curio_app.py` | The page: chat, sources, article reader, saved chats |
| `backend.py` | Search, ranking, reading articles, and the AI calls |
| `build_dataset.py`, `build_index.py` | Build the database |
| `test_search.py` | Checks the search |

## Limits

- Search matches words, not meaning, so unusual wording can miss an article.
- The database is a snapshot and doesn't contain newer articles.
- The AI needs an internet connection. The search itself works offline.
- The AI can still make mistakes. Check important facts in the linked articles.

## Credits

The first versions of the search and the answer prompt came from a friend's project. Article text comes from
[Wikipedia](https://www.wikipedia.org) and is available under CC BY-SA 4.0.
