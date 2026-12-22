from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from typing import Dict, List, Literal, Optional, Sequence, Tuple

Mode = Literal["word", "char"]
State = Tuple[str, ...]


class MarkovChainTextGenerator:
    """N-order Markov chain statistical text generator for word or character tokens."""

    def __init__(self, order: int = 2, mode: Mode = "word") -> None:
        if order < 1:
            raise ValueError("order must be at least 1.")
        if mode not in ("word", "char"):
            raise ValueError("mode must be either 'word' or 'char'.")

        self.order: int = order
        self.mode: Mode = mode
        self.transitions: Dict[State, Counter[str]] = defaultdict(Counter)
        self.start_states: List[State] = []

    def tokenize(self, text: str) -> List[str]:
        """Split text into word or character tokens."""
        if self.mode == "word":
            return text.split()
        return list(text)

    def detokenize(self, tokens: Sequence[str]) -> str:
        """Join generated tokens back into readable text."""
        if self.mode == "word":
            return " ".join(tokens)
        return "".join(tokens)

    def train(self, text: str) -> "MarkovChainTextGenerator":
        """Build transition count tables from a training text corpus."""
        tokens = self.tokenize(text)
        if len(tokens) <= self.order:
            raise ValueError(
                f"Training corpus is too short ({len(tokens)} tokens) for order={self.order}."
            )

        self.transitions.clear()
        self.start_states.clear()

        # Record sentence/line beginnings when possible for natural generation starts.
        if self.mode == "word":
            for line in text.splitlines():
                line_tokens = self.tokenize(line)
                if len(line_tokens) > self.order:
                    self.start_states.append(tuple(line_tokens[: self.order]))

        for idx in range(len(tokens) - self.order):
            state = tuple(tokens[idx : idx + self.order])
            next_token = tokens[idx + self.order]
            self.transitions[state][next_token] += 1

        if not self.start_states:
            self.start_states = list(self.transitions.keys())

        return self

    def next_probabilities(self, state: State) -> Dict[str, float]:
        """Return the empirical probability distribution P(next | state)."""
        counts = self.transitions.get(state)
        if not counts:
            return {}
        total = sum(counts.values())
        return {token: count / total for token, count in counts.items()}

    def _pick_initial_state(
        self, prompt: Optional[str], rng: random.Random
    ) -> Tuple[List[str], State]:
        if not self.transitions:
            raise RuntimeError("Model has not been trained yet.")

        if prompt:
            prompt_tokens = self.tokenize(prompt)
            if len(prompt_tokens) >= self.order:
                candidate = tuple(prompt_tokens[-self.order :])
                if candidate in self.transitions:
                    return list(prompt_tokens), candidate

            # Fallback: find a learned state matching the end of the prompt case-insensitively.
            if self.mode == "word" and prompt_tokens:
                last_word = prompt_tokens[-1].lower()
                matching = [
                    s for s in self.transitions if s[-1].lower() == last_word
                ]
                if matching:
                    chosen = rng.choice(matching)
                    return list(prompt_tokens[:-1]) + list(chosen), chosen

        chosen = rng.choice(self.start_states)
        return list(chosen), chosen

    def _sample_next_token(
        self, state: State, temperature: float, rng: random.Random
    ) -> Optional[str]:
        counts = self.transitions.get(state)
        if not counts:
            return None

        tokens = list(counts.keys())
        raw_counts = list(counts.values())

        if temperature == 1.0:
            weights = [float(c) for c in raw_counts]
        else:
            total = sum(raw_counts)
            weights = [
                math.exp(math.log(c / total) / temperature) for c in raw_counts
            ]

        return rng.choices(tokens, weights=weights, k=1)[0]

    def generate(
        self,
        length: int = 50,
        prompt: Optional[str] = None,
        temperature: float = 1.0,
        seed: Optional[int] = None,
    ) -> str:
        """Generate text of approximately `length` tokens."""
        if length <= 0:
            raise ValueError("length must be positive.")
        if temperature <= 0:
            raise ValueError("temperature must be greater than 0.")

        rng = random.Random(seed)
        output_tokens, current_state = self._pick_initial_state(prompt, rng)

        steps_needed = max(0, length - len(output_tokens))
        if prompt and len(self.tokenize(prompt)) >= len(output_tokens):
            # When seeded with a prompt, generate `length` additional tokens.
            steps_needed = length

        for _ in range(steps_needed):
            next_token = self._sample_next_token(current_state, temperature, rng)
            if next_token is None:
                # Jump to a valid state rather than terminating prematurely.
                fallback_state = rng.choice(self.start_states)
                next_token = self._sample_next_token(
                    fallback_state, temperature, rng
                )
                if next_token is None:
                    break
                output_tokens.append(next_token)
                current_state = tuple(output_tokens[-self.order :])
                continue

            output_tokens.append(next_token)
            current_state = tuple(output_tokens[-self.order :])

        return self.detokenize(output_tokens)

    def save(self, path: str) -> None:
        """Serialize the trained Markov model to JSON."""
        payload = {
            "order": self.order,
            "mode": self.mode,
            "start_states": [list(s) for s in self.start_states],
            "transitions": [
                {"state": list(state), "counts": dict(counts)}
                for state, counts in self.transitions.items()
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "MarkovChainTextGenerator":
        """Load a trained Markov model from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        model = cls(order=payload["order"], mode=payload["mode"])
        model.start_states = [tuple(s) for s in payload["start_states"]]
        for entry in payload["transitions"]:
            model.transitions[tuple(entry["state"])] = Counter(entry["counts"])
        return model
