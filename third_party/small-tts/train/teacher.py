"""Read the duration, pitch and cepstral trees of HTS Voice CMU ARCTIC SLT 1.05."""

import hashlib
import re
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d

from tts import P, V

DATA = Path(__file__).parent / "data"
SHA256 = "edddb61fb58cbddf63a8a191d0fe0a7ab03897029c28fdfd929046058bc4267b"


def sections():
    voice = (DATA / "slt.htsvoice").read_bytes()
    if hashlib.sha256(voice).hexdigest() != SHA256:
        raise ValueError("expected CMU ARCTIC SLT 1.05")
    header, data = voice.split(b"[DATA]\n")
    offsets = re.findall(rb"(\w+(?:\[\w+\])?):(\d+)-(\d+)", header)
    return {name.decode(): data[int(lo) : int(hi) + 1] for name, lo, hi in offsets}


def pattern(mask):
    # The questions in this voice only use '*' at the edges.
    literal = re.escape(mask.strip("*")).replace(r"\?", ".")
    return (
        ("" if mask.startswith("*") else "^")
        + literal
        + ("" if mask.endswith("*") else "$")
    )


def tree(text, questions, leaves):
    def branch(token):
        if token.startswith('"'):
            return leaves[int(token.rstrip('"').split("_")[-1]) - 1]
        return int(token)

    nodes = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 4:
            index, name, no, yes = fields
            nodes[int(index)] = questions[name], branch(no), branch(yes)

    def lookup(label):
        node = 0
        while isinstance(node, int):
            test, no, yes = nodes[node]
            node = yes if test(label) else no
        return node

    return lookup


def forest(raw, stream, width):
    def key(kind):
        return f"STREAM_{kind}[{stream}]" if stream else f"DURATION_{kind}"

    header, *trees = re.split(r"\{\*\}\[\d+\]", raw[key("TREE")].decode())
    questions = {}
    for line in header.splitlines():
        if line.startswith("QS "):
            masks = re.findall('"([^"]+)"', line)
            questions[line.split()[1]] = re.compile(
                "|".join(map(pattern, masks))
            ).search

    pdf = raw[key("PDF")]
    counts = np.frombuffer(pdf, "<u4", len(trees))
    params = (
        np.frombuffer(pdf, "<f4", offset=counts.nbytes).reshape(-1, width).astype(float)
    )
    groups = np.split(params, counts.cumsum()[:-1].astype(int))
    return [
        tree(text, questions, leaves)
        for text, leaves in zip(trees, groups, strict=True)
    ]


raw = sections()
(duration,) = forest(raw, None, 10)
pitch = forest(raw, "LF0", 7)
cepstra = forest(raw, "MCP", 210)
del raw

CMU = "pau iy ih eh ae aa ao ow uh uw ah ax er ey y w r l m n ng s z sh zh f v th dh hh p b t d k g ay aw oy ch jh".split()
POS = {
    word: k
    for k, t in [
        (
            "aux",
            "are were am is was be do did have will would shall can could might may should has does had",
        ),
        ("cc", "and or but nor"),
        (
            "in",
            "of in on for by from with at into after out as than before about across up over",
        ),
        ("to", "to"),
        ("wp", "what when where how why who which"),
        ("pps", "he i they we she her his you me your my our their them us it him"),
        ("det", "a an the this that these those some"),
    ]
    for word in t.split()
}


def labels(words, punc, phones):
    """Approximate HTS context from word classes, vowel nuclei and stress."""
    word_count = len(words)
    tags = [POS.get(word, "content") for word in words]
    syllables = []
    counts = []
    numbers = []
    for j in range(word_count):
        indices = [i for i, z in enumerate(phones) if z[7] == j]
        if not indices:
            counts.append(0)
            continue
        vowel = [i for i in indices if P[phones[i][0]] in V] or indices[:1]
        bounds = (
            indices[:1]
            + [max(a + 1, start - 1) for a, start in zip(vowel, vowel[1:])]
            + [indices[-1] + 1]
        )
        counts.append(len(vowel))
        for local, (start, e, k) in enumerate(zip(bounds, bounds[1:], vowel)):
            numbers.extend([len(syllables)] * (e - start))
            stress = int(phones[k][3] > 0 and (not phones[k][5] or len(vowel) > 1))
            syllables.append(
                (
                    stress,
                    int(stress and tags[j] == "content"),
                    e - start,
                    CMU[phones[k][0]],
                    j,
                    start,
                    local,
                )
            )
    syllable_count = len(syllables)
    seq = ["x", "pau"] + [CMU[z[0]] for z in phones] + ["pau", "x"]

    def neighbors(q, i):
        a = [i - j for j in range(i) if q[j]]
        after = [j - i for j in range(i + 1, len(q)) if q[j]]
        return len(a), len(after), min(a, default=0), min(after, default=0)

    wordscores = [k == "content" for k in tags]
    tone = "L-H%" if punc in "?," else "L-L%"

    def word_label(j):
        return (tags[j] + "_" + str(counts[j])) if 0 <= j < word_count else "0_0"

    def group(i, sep):
        return sep.join(
            map(str, syllables[i][:3] if 0 <= i < syllable_count else (0, 0, 0))
        )

    for i, k in enumerate(numbers):
        stress, accent, n, vowel, j, start, offset = syllables[k]
        sa, sb, sc, sd = neighbors([a[0] for a in syllables], k)
        aa, ab, ax, ay = neighbors([a[1] for a in syllables], k)
        wa, wb, wc, wd = neighbors(wordscores, j)
        outer_left, left, c, r, outer_right = seq[i : i + 5]
        yield (
            f"{outer_left}^{left}-{c}+{r}={outer_right}@{i - start + 1}_{n - i + start}/A:{group(k - 1, '_')}/B:{stress}-{accent}-{n}@{offset + 1}-{counts[j] - offset}&{k + 1}-{syllable_count - k}"
            f"#{sa}-{sb}$"
            + f"{aa}-{ab}!{sc}-{sd};{ax}-{ay}|{vowel}/C:{group(k + 1, '+')}/D:{word_label(j - 1)}/E:{tags[j]}+{counts[j]}@{j + 1}+{word_count - j}&{wa}+{wb}#{wc}+{wd}"
            f"/F:{word_label(j + 1)}/G:0_0/H:{syllable_count}={word_count}^1=1|{tone}/I:0=0/J:{syllable_count}+{word_count}-1"
        )


# Project 35 mel cepstral coefficients onto the student's 40 frequency bands.
freq = np.array(
    [*range(100, 3201, 100), 3500, 3800, 4150, 4600, 5200, 5900, 6700, 7600]
)
angle = 2 * np.pi * freq / 48000
warped = angle + 2 * np.arctan2(0.55 * np.sin(angle), 1 - 0.55 * np.cos(angle))
basis = np.cos(np.arange(35)[:, None] * warped[None, :]) / np.log(2)


def trajectory(run):
    """Solve for log F0 from static, delta and acceleration observations."""
    if len(run) <= 2:
        return run[:, 0]
    means = run[:, :3]
    precision = 1 / np.maximum(run[:, 3:6], 1e-8)
    # Dynamic windows require a neighbor on both sides.
    precision[[0, -1], 1:] = 0
    bands = np.zeros((3, len(run)))
    bands[0] = precision[:, 0]
    rhs = means[:, 0] * precision[:, 0]
    for k, window in enumerate(([-0.5, 0, 0.5], [1, -2, 1]), 1):
        weights = precision[1:-1, k]
        for i, coef in enumerate(window):
            region = slice(i, i + len(weights))
            rhs[region] += coef * weights * means[1:-1, k]
            for j in range(i, 3):
                bands[j - i, region] += coef * window[j] * weights
    return solveh_banded(bands, rhs, lower=True)


def targets(words, punc, phones):
    context = list(labels(words, punc, phones))
    lengths = np.stack([duration(label)[:5] for label in context])
    frames = np.maximum(1, np.rint(lengths).astype(int))
    repeats = frames.ravel()
    params = np.repeat(
        [fn(label) for label in context for fn in pitch], repeats, axis=0
    )
    voiced = (params[:, 6] > 0.5) & (params[:, 0] > 4.6) & (params[:, 0] < 5.9)
    indices = np.flatnonzero(voiced)
    log_f0 = np.full(len(params), np.log(175))
    if indices.size:
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            log_f0[run] = trajectory(params[run])
        log_f0 = np.interp(np.arange(len(params)), indices, log_f0[indices])
    hz = np.exp(gaussian_filter1d(log_f0, 3))
    coefficients = np.stack([fn(label)[:35] for label in context for fn in cepstra])
    spectrum = gaussian_filter1d(
        np.repeat(coefficients @ basis, repeats, axis=0), 1.6, axis=0
    )
    # Sample at nine relative positions within each phone.
    widths = frames.sum(1)
    starts = widths.cumsum() - widths
    grid = (starts[:, None] + widths[:, None] * np.linspace(0.06, 0.94, 9)).astype(int)
    return lengths.sum(1), hz[grid], voiced[grid], spectrum[grid]
