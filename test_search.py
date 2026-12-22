"""Checks that the search finds the right article, and that full articles can be read. Doesn't use the AI.

Run:  .\\.venv\\Scripts\\python.exe test_search.py
"""
import logging
import time

logging.disable(logging.CRITICAL)      # hides Streamlit's "missing ScriptRunContext" notes
import backend  # noqa: E402

CASES = [      # question, the title that should come first
    ("spider man", "Spider-Man"),
    ("Spider-Man", "Spider-Man"),
    ("What is COVID-19?", "COVID-19"),
    ("x-ray", "X-ray"),
    ("GPT-4", "GPT-4"),
    ("Who is Beyoncé?", "Beyoncé"),
    ("pokemon", "Pokémon"),
    ("what is 5g", "5G"),
    ("the who", "The Who"),
    ("world war 2", "World War II"),
    ("World War I", "World War I"),
    ("Tell me about Apollo 11", "Apollo 11"),
    ("history of india", "History of India"),
    ("India", "India"),
    ("Explain photosynthesis in 100 words", "Photosynthesis"),
    ("Who was Albert Einstein?", "Albert Einstein"),
    ("what are black holes", "Black hole"),
    ("Who invented the telephone?", "Telephone"),
    ("what is ai", "Artificial intelligence"),
]


def main():
    problems = backend.check_configuration()
    if problems:
        print("\n".join(problems))
        return
    passed = 0
    for question, wanted in CASES:
        start = time.time()
        articles = backend.search_wikipedia(question)
        titles = [a["title"] for a in articles]
        ok = bool(titles) and titles[0] == wanted and all("//en.wikipedia.org/" in a["url"] for a in articles)
        passed += ok
        print(f"{'ok  ' if ok else 'MISS'} {time.time() - start:5.1f}s  {question}  ->  {', '.join(titles) or '(nothing)'}")
    article = {"title": "Photosynthesis", "abstract": "", "url": "https://en.wikipedia.org/wiki/Photosynthesis"}
    text = backend.read_articles("Where does the Calvin cycle happen?", [article])[0]["text"]
    print(f"\nReading a full article: {'ok' if 'calvin' in text.lower() else 'FAILED (is the internet connected?)'}, {len(text):,} characters")
    print(f"{passed} of {len(CASES)} found the right article first, with English sources only.")


if __name__ == "__main__":
    main()
