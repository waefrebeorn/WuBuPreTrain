"""Compare the planned duration and pitch to HTS on held-out phrases."""

import argparse

import numpy as np

from .prepare import examples
from .teacher import targets


def evaluate(model):
    errors = []
    voiced_errors = []
    training = {tuple(ws) for ws, _ in examples("phrases.txt")}
    for words, mark in examples("test.txt"):
        if tuple(words) in training:
            raise ValueError("test phrase also used for training")
        phones = model.phones(words)
        duration, pitch, voiced, _ = targets(words, mark, phones)
        spans, _ = model.plan(words, mark)
        lengths = np.array([span[6] for span in spans])
        errors.extend(5 * np.abs(lengths - duration))

        # Compare the pitch after smoothing and sentence-final inflection.
        frames = np.array([frame[0] for frame in model.phrase(words, mark)])
        curves = np.split(frames, lengths.cumsum()[:-1])
        predicted = np.stack(
            [
                np.interp(np.linspace(0.06, 0.94, 9), (np.arange(n) + 0.5) / n, curve)
                for n, curve in zip(lengths, curves, strict=True)
            ]
        )
        voiced_errors.extend(np.abs(predicted - pitch)[voiced])
    print(f"duration MAE {np.mean(errors):.2f} ms ({len(errors)} phones)")
    print(
        f"pitch MAE {np.mean(voiced_errors):.2f} Hz ({len(voiced_errors)} voiced points)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt", action="store_true", help="evaluate build/tts.py")
    if parser.parse_args().rebuilt:
        from build import tts
    else:
        import tts
    evaluate(tts)
