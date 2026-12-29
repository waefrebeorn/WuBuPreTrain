"""Encode the four integer matrices as Python literals using base-92 rANS."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ALPHABET = "".join(chr(i) for i in range(33, 127) if i not in (34, 92))
TOTAL = 4096
SHAPES = ((210, 44), (40, 44), (41, 40), (141, 18))


def encode(weights):
    if tuple(w.shape for w in weights) != SHAPES:
        raise ValueError("unexpected model dimensions")
    values = np.concatenate([w.ravel() for w in weights])
    if (
        not np.issubdtype(values.dtype, np.integer)
        or np.abs(values.astype(int)).max() > 31
    ):
        raise ValueError("expected integer weights in [-31, 31]")
    symbols = values.astype(int) + 31
    counts = np.bincount(symbols, minlength=63)
    # Reserve one slot per symbol, then distribute leftover slots by remainder.
    target = 1 + counts * (TOTAL - len(counts)) / counts.sum()
    freq = target.astype(int)
    freq[np.argsort(freq - target)[: TOTAL - freq.sum()]] += 1
    start = freq.cumsum() - freq
    state = 1 << 24
    digits = []

    def emit(x):
        x, digit = divmod(x, len(ALPHABET))
        digits.append(ALPHABET[digit])
        return x

    for symbol in reversed(symbols):
        width = int(freq[symbol])
        while state >= TOTAL * len(ALPHABET) * width:
            state = emit(state)
        block, offset = divmod(state, width)
        state = block * TOTAL + offset + int(start[symbol])
    while state:
        state = emit(state)
    data = "".join(reversed(digits))
    chunks = [f' b"{data[i : i + 120]}"' for i in range(0, len(data), 120)]
    return "A,U,O,H = unpack(\n" + "\n".join(chunks) + ",\n " + str(freq.tolist()) + ")"


def export():
    import ast

    from tts import unpack

    build = ROOT / "build"
    with np.load(build / "weights.npz") as saved:
        weights = [saved[key] for key in "AUOH"]
    assignment = encode(weights)
    args = ast.parse(assignment).body[0].value.args
    decoded = unpack(*(ast.literal_eval(arg) for arg in args))
    for matrix, expected in zip(decoded, weights, strict=True):
        np.testing.assert_array_equal(matrix, expected)

    # Replace only the weight assignment. Leave the checked-in file alone.
    source = (ROOT / "tts.py").read_text()
    (node,) = (
        stmt
        for stmt in ast.parse(source).body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == "unpack"
    )
    lines = source.splitlines(keepends=True)
    lines[node.lineno - 1 : node.end_lineno] = [assignment + "\n"]
    output = build / "tts.py"
    output.write_text("".join(lines))
    print(output.name, output.stat().st_size, "bytes")


if __name__ == "__main__":
    export()
