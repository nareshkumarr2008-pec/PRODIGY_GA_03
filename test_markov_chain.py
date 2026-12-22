import os
import tempfile
import unittest

from markov_chain import MarkovChainTextGenerator


SAMPLE_TEXT = (
    "the cat sat on the mat\n"
    "the cat chased the mouse\n"
    "the dog sat on the rug\n"
)


class TestMarkovChainTextGenerator(unittest.TestCase):
    def test_word_transition_probabilities(self) -> None:
        model = MarkovChainTextGenerator(order=1, mode="word").train(SAMPLE_TEXT)
        probs = model.next_probabilities(("cat",))
        self.assertAlmostEqual(probs["sat"], 0.5)
        self.assertAlmostEqual(probs["chased"], 0.5)

        on_probs = model.next_probabilities(("on",))
        self.assertEqual(on_probs, {"the": 1.0})

    def test_char_mode_probabilities_and_generation(self) -> None:
        model = MarkovChainTextGenerator(order=2, mode="char").train("abababac")
        ab_probs = model.next_probabilities(("a", "b"))
        self.assertEqual(ab_probs, {"a": 1.0})

        ba_probs = model.next_probabilities(("b", "a"))
        self.assertAlmostEqual(ba_probs["b"], 2 / 3)
        self.assertAlmostEqual(ba_probs["c"], 1 / 3)

        output = model.generate(length=20, prompt="ab", seed=42)
        self.assertGreaterEqual(len(output), 20)
        self.assertTrue(output.startswith("ab"))

    def test_deterministic_with_seed(self) -> None:
        model = MarkovChainTextGenerator(order=2, mode="word").train(SAMPLE_TEXT)
        out1 = model.generate(length=15, seed=7)
        out2 = model.generate(length=15, seed=7)
        self.assertEqual(out1, out2)

    def test_temperature_sampling(self) -> None:
        model = MarkovChainTextGenerator(order=1, mode="word").train(
            "a b a b a b a c"
        )
        out = model.generate(length=12, prompt="a", temperature=0.3, seed=1)
        self.assertIn("b", out)

    def test_save_and_load_round_trip(self) -> None:
        model = MarkovChainTextGenerator(order=2, mode="word").train(SAMPLE_TEXT)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.json")
            model.save(path)
            loaded = MarkovChainTextGenerator.load(path)

        self.assertEqual(loaded.order, model.order)
        self.assertEqual(loaded.mode, model.mode)
        self.assertEqual(
            loaded.generate(length=12, seed=99),
            model.generate(length=12, seed=99),
        )

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            MarkovChainTextGenerator(order=0)
        with self.assertRaises(ValueError):
            MarkovChainTextGenerator(mode="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MarkovChainTextGenerator(order=3, mode="word").train("too short")

        model = MarkovChainTextGenerator(order=1, mode="word").train(SAMPLE_TEXT)
        with self.assertRaises(ValueError):
            model.generate(length=0)
        with self.assertRaises(ValueError):
            model.generate(length=5, temperature=0.0)


if __name__ == "__main__":
    unittest.main()
