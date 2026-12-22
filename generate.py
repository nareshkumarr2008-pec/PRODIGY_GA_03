import argparse
import os
from typing import Optional

from markov_chain import MarkovChainTextGenerator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CORPUS = os.path.join(BASE_DIR, "corpus.txt")


def print_sample_probabilities(
    model: MarkovChainTextGenerator, prompt: Optional[str], top_k: int = 5
) -> None:
    """Display learned transition probabilities for inspection."""
    print("\n--- Transition Probabilities ---")
    shown = 0
    if prompt:
        tokens = model.tokenize(prompt)
        if len(tokens) >= model.order:
            state = tuple(tokens[-model.order :])
            probs = model.next_probabilities(state)
            if probs:
                ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:top_k]
                formatted = ", ".join(f"{tok!r}: {p:.2%}" for tok, p in ranked)
                print(f"State {state} -> {formatted}")
                return

    ranked_states = sorted(
        model.transitions.items(), key=lambda kv: sum(kv[1].values()), reverse=True
    )
    for state, _ in ranked_states[:3]:
        probs = model.next_probabilities(state)
        ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:top_k]
        formatted = ", ".join(f"{tok!r}: {p:.2%}" for tok, p in ranked)
        print(f"State {state} -> {formatted}")
        shown += 1
    if shown == 0:
        print("No transitions learned.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task-03: Text Generation with Markov Chains"
    )
    parser.add_argument(
        "-c",
        "--corpus",
        type=str,
        default=DEFAULT_CORPUS,
        help="Path to the training text corpus.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        type=str,
        default="word",
        choices=["word", "char"],
        help="Tokenization mode: 'word' or 'char'.",
    )
    parser.add_argument(
        "-o",
        "--order",
        type=int,
        default=None,
        help="Markov chain order / context window size (default: 2 for word, 4 for char).",
    )
    parser.add_argument(
        "-l",
        "--length",
        type=int,
        default=None,
        help="Number of tokens to generate (default: 40 for word, 220 for char).",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        default=None,
        help="Optional seed text to continue from.",
    )
    parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (>0; lower is more deterministic, higher is more varied).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible generation.",
    )
    parser.add_argument(
        "--show-probs",
        action="store_true",
        help="Print example learned transition probabilities.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt interactively for seed text.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    order = args.order if args.order is not None else (2 if args.mode == "word" else 4)
    length = args.length if args.length is not None else (40 if args.mode == "word" else 220)

    with open(args.corpus, "r", encoding="utf-8") as f:
        corpus_text = f.read()

    model = MarkovChainTextGenerator(order=order, mode=args.mode).train(corpus_text)

    prompt = args.prompt
    if args.interactive and prompt is None:
        raw = input("Enter a starting prompt (leave blank for random start): ").strip()
        prompt = raw or None

    print(
        f"Trained {args.mode}-level Markov chain (order={order}, "
        f"states={len(model.transitions)})"
    )

    if args.show_probs:
        print_sample_probabilities(model, prompt)

    generated = model.generate(
        length=length,
        prompt=prompt,
        temperature=args.temperature,
        seed=args.seed,
    )

    print("\n--- Generated Text ---")
    print(generated)


if __name__ == "__main__":
    main()
