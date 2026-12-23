"""Used by the other test files: keeps the AI from being asked too fast, and saves the results in test_results/."""
import logging
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

logging.disable(logging.CRITICAL)      # hides Streamlit's "missing ScriptRunContext" notes
import backend  # noqa: E402
from openai import APIConnectionError, InternalServerError, RateLimitError  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")       # some Windows terminals can't show Hindi or Chinese letters

CALLS_PER_MINUTE = 25                  # NVIDIA's free keys have a limit per minute
RESULTS = Path(__file__).with_name("test_results")


def slow_down():
    """Space out all questions to the AI, and wait and try again when it is busy."""
    # Only the normal model is tested, and the waiting is done here
    backend.AI_WAITS, backend.BACKUP_MODELS, backend._find_ollama, backend.FIRST_WORD_TIME = (), [], lambda: "", 90
    completions = backend.get_ai_client().chat.completions
    if getattr(completions, "slowed_down", False):
        return
    ask, lock, next_call = completions.create, threading.Lock(), [0.0]

    def create(**details):
        backend._too_slow.clear()
        for attempt in range(8):
            with lock:
                start = max(time.monotonic(), next_call[0])
                next_call[0] = start + 60 / CALLS_PER_MINUTE
            time.sleep(max(0, start - time.monotonic()))
            try:
                return ask(**details)
            except (RateLimitError, APIConnectionError, InternalServerError):
                if attempt == 7:
                    raise
                with lock:                          # everybody waits, otherwise the others keep it busy
                    next_call[0] = max(next_call[0], time.monotonic() + 15 * (attempt + 1))

    completions.create, completions.slowed_down = create, True


class Report:
    """Prints lines and keeps them, so that they can be saved as a file."""

    def __init__(self, name: str, title: str):
        self.path, self.lines = RESULTS / f"{name}.md", [f"# {title}", "", f"{datetime.now():%d %B %Y, %H:%M}. Model: {backend.MODEL}", ""]

    def add(self, line: str = ""):
        print(line, flush=True)
        self.lines.append(line)

    def table(self, header: list, rows: list):
        self.add("| " + " | ".join(header) + " |")
        self.add("|" + "---|" * len(header))
        for row in rows:
            self.add("| " + " | ".join(" ".join(str(cell).split()).replace("|", "/") for cell in row) + " |")
        self.add()

    def save(self):
        RESULTS.mkdir(exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        print(f"Saved in test_results/{self.path.name}\n", flush=True)
