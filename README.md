# Task-03: Text Generation with Markov Chains

A pure-Python statistical text generator using n-order Markov chains for both **word-level** and **character-level** modeling.

## How It Works

1. Tokenizes the input corpus (`corpus.txt`) into words (`mode="word"`) or characters (`mode="char"`).
2. Builds an empirical transition table mapping each `order`-token state $(w_{t-n}, \dots, w_{t-1})$ to frequency counts of the next token $w_t$.
3. Computes next-token probabilities $P(w_t \mid w_{t-n}, \dots, w_{t-1})$ and samples sequentially, with optional temperature scaling and seed prompts.

## Files

- `markov_chain.py`: `MarkovChainTextGenerator` class (training, probability lookup, temperature-scaled sampling, JSON save/load).
- `generate.py`: CLI and interactive text generation script.
- `corpus.txt`: Sample multi-topic prose corpus.
- `test_markov_chain.py`: Unit tests covering probability calculation, word/char modes, seeding, temperature, and serialization.

## Usage

No external dependencies are required (uses Python's standard library).

### Word-level Generation

```powershell
cd markov-chain-text-generation
python generate.py --mode word --order 2 --length 40 --seed 42 --show-probs
```

With a starting prompt:

```powershell
python generate.py --mode word --order 2 --prompt "The morning sun" --length 30 --seed 42
```

### Character-level Generation

```powershell
python generate.py --mode char --order 4 --length 220 --seed 42 --show-probs
```

### Interactive Mode

```powershell
python generate.py --interactive
```

### Run Tests

```powershell
python -m unittest discover -v
```
