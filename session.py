"""The sentence being built from recognised signs."""
import threading

from config import LETTERS, NUMBERS
from grammar import to_english


class SignSession:
    def __init__(self):
        self.lock = threading.Lock()
        self.tokens = []        # each: {"text": "GO", "spelled": False}
        self.commits = 0        # goes up every time a sign is accepted (used by the quiz)
        self.last_sign = None

    def add(self, sign):
        with self.lock:
            self.commits += 1
            self.last_sign = sign
            single = sign in LETTERS or sign in NUMBERS
            if single and self.tokens and self.tokens[-1]["spelled"]:
                self.tokens[-1]["text"] += sign          # keep finger-spelling one word
            else:
                self.tokens.append({"text": sign, "spelled": single and sign != "I"})

    def space(self):
        with self.lock:
            if self.tokens:
                self.tokens[-1]["spelled"] = False      # finish the spelled word

    def undo(self):
        with self.lock:
            if not self.tokens:
                return
            last = self.tokens[-1]
            if last["spelled"] and len(last["text"]) > 1:
                last["text"] = last["text"][:-1]
            else:
                self.tokens.pop()

    def clear(self):
        with self.lock:
            self.tokens = []

    def snapshot(self):
        with self.lock:
            words = [t["text"] for t in self.tokens]
            return {"gloss": words, "english": to_english(words), "commits": self.commits,
                    "last_sign": self.last_sign}
