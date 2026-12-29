"""Compute teacher targets for the fixed set of template sentences."""

import numpy as np

import tts

from .pack import ROOT
from .teacher import DATA, targets


def examples(name):
    for line in (DATA / name).read_text().splitlines():
        yield from tts.phrases(line)


def prepare():
    holdout = {tuple(ws) for ws, _ in examples("test.txt")}
    rows = []
    for idx, (ws, mark) in enumerate(examples("phrases.txt")):
        if tuple(ws) in holdout:
            raise ValueError(f"test phrase in training data: {ws}")
        phones = tts.phones(ws)
        rows.append(
            (
                phones,
                *targets(ws, mark, phones),
                np.full(len(phones), mark == "?"),
                np.full(len(phones), idx),
            )
        )
    names = ("phones", "duration", "pitch", "voiced", "spectrum", "question", "phrase")
    data = {key: np.concatenate(col).astype("f") for key, col in zip(names, zip(*rows))}
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    np.savez(build / "labels.npz", **data)
    print(len(rows), "phrases,", len(data["phones"]), "phones")


if __name__ == "__main__":
    prepare()
