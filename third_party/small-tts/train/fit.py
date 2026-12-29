"""Train the timing network and adapt the spectrum network from Vox Nova."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from tts import P, V

from .pack import ROOT

DATA = ROOT / "train" / "data"
BUILD = ROOT / "build"


def ids(symbols):
    return np.array([P.index(c) for c in symbols])


def features(data):
    phone, begin, end, stress, last, weak, peak, word = data["phones"].T
    phrase = data["phrase"].astype(int)
    question = data["question"]
    center = phone.astype(int)
    left = np.r_[0, center[:-1]] * (phrase == np.r_[-1, phrase[:-1]])
    right = np.r_[center[1:], 0] * (phrase == np.r_[phrase[1:], -1])
    size = np.bincount(phrase)[phrase]
    rows = np.arange(len(phone))
    pos = rows - np.maximum.accumulate((left == 0) * rows)
    remaining = size - 1 - pos

    # Same three phone lookups and fifteen scalar inputs as tts.plan.
    context = np.zeros((len(phone), 123), "f")
    context[rows, center] = context[rows, left + 41] = context[rows, right + 82] = 1
    x = np.column_stack(
        (
            context,
            begin,
            end,
            stress,
            last,
            weak,
            peak,
            word == 0,
            pos / size - 0.5,
            1 / (1 + pos * 0.4),
            1 / (1 + remaining * 0.4),
            remaining < 3,
            question,
            question / (1 + remaining * 0.3),
            np.isin(center, ids(V)),
            np.ones(len(phone)),
        )
    )
    return x.astype("f"), (left, center, right)


class Optimizer:
    """Adam with a fixed random order for snapping weights onto the integer grid."""

    def __init__(self, params, scales, limit, rng):
        self.params = params
        self.scales = scales
        self.limit = limit
        self.moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        self.order = [rng.permutation(p.size).reshape(p.shape) / p.size for p in params]

    def freeze(self, fraction):
        self.free = [rank >= fraction for rank in self.order]
        for p, step, mask in zip(self.params, self.scales, self.free):
            p[~mask] = np.rint(p[~mask] / step) * step

    def update(self, grads, rate, decay):
        for i, (p, g) in enumerate(zip(self.params, grads)):
            m, v = self.moments[i]
            g += p * decay
            m *= 0.9
            m += 0.1 * g
            v *= 0.99
            v += 0.01 * g * g
            p -= rate * self.free[i] * m / (1e-6 + np.sqrt(v))
            bound = self.limit * self.scales[i]
            np.clip(p, -bound, bound, out=p)

    def quantize(self):
        return [
            np.rint(p / step).astype("i1") for p, step in zip(self.params, self.scales)
        ]


def prosody(x, data):
    rng = np.random.default_rng(804)
    pitch, duration, voiced = data["pitch"], data["duration"], data["voiced"]
    targets = np.stack(
        (
            np.log2(duration / 16) * 1.7,
            (pitch[:, 1:4].mean(1) - 180) / 14,
            (pitch[:, 5:8].mean(1) - 180) / 14,
        ),
        axis=1,
    )
    w = rng.normal(0, 0.16, (x.shape[1], 18)).astype("f")
    out = rng.normal(0, 0.16, (18, 3)).astype("f")
    opt = Optimizer([w, out], [1 / 16, 1 / 16], 31, rng)
    weights = np.array([2.1, 0.72, 0.72], "f")
    for i in range(8500):
        progress = i / 8500
        if i % 100 == 0:
            opt.freeze(max(0, 2 * progress - 1) ** 0.75)
        batch = rng.integers(0, len(x), size=240)
        hidden = np.tanh(x[batch] @ w)
        error = hidden @ out - targets[batch]
        grad = error * weights / np.sqrt(1 + error * error * 0.7)
        grad[:, 1:] *= 0.6 + 0.4 * voiced[batch, 4:5]
        back = (grad @ out.T) * (1 - hidden * hidden)
        opt.update(
            [x[batch].T @ back, hidden.T @ grad],
            0.009 * (1 - progress) ** 0.65 + 0.0001,
            0.014,
        )
    a, b = opt.quantize()
    return np.vstack((a, b.T))


def acoustic_inputs(x, context, duration):
    """Sample the same quadratic phone features as tts.predict at five positions."""
    left, center, right = context
    t = np.arange(-0.8, 0.81, 0.4, dtype="f")
    frames = np.zeros((len(center), 5, 210), "f")
    i, j = np.arange(len(center))[:, None], np.arange(5)
    for index, value in [
        (center, 1),
        (41 + center, t),
        (82 + center, t * t),
        (123 + left, (1 - t) ** 2 / 4),
        (164 + right, (1 + t) ** 2 / 4),
    ]:
        frames[i, j, index[:, None]] = value
    frames[:, :, -5:-2] = x[:, None, 123:126] * 0.65
    frames[:, :, -2] = np.log2(duration[:, None] / 17) * 0.46
    frames[:, :, -1] = 1
    return frames


def adapt(pred, center, data):
    """Remove the channel difference before mixing teacher residuals into Nova."""
    voiced = data["voiced"]
    stable = np.isin(center, ids(V + "rnlmNwy")) & (voiced[:, 4] > 0.5)
    target = data["spectrum"][:, ::2, :] + np.minimum(
        np.arange(1, 41) * 0.39 + 1.75, 6.3
    )
    residual = target - pred[:, :, 1:]
    channel = np.median(residual[stable, 1:4], axis=(0, 1))
    residual -= gaussian_filter1d(channel, 2.5)
    residual -= 0.60 * np.median(residual[:, :, :25], axis=2, keepdims=True)
    residual = gaussian_filter1d(residual, 0.6, axis=-1)
    typical = np.zeros((41, 5, 40), "f")
    for k in np.unique(center):
        typical[k] = np.median(residual[center == k], axis=0)
    residual = 0.32 * typical[center] + 0.68 * residual
    weights = np.ones(41, "f")
    weights[ids("ptkbdgBCT")] = 0.56
    weights[ids("Y@aeEOiu")] = 0.74
    pred[:, :, 1:] += 0.34 * weights[center, None, None] * np.clip(residual, -2, 2)
    pred[:, :, 0] += (
        0.46 * 0.34 * np.clip(7 * (voiced[:, ::2] - 0.5) - pred[:, :, 0], -2, 2)
    )
    return pred


def classifier(name):
    with np.load(DATA / name) as model:
        w, b, out, bias = (model[key] for key in ("a", "b", "o", "u"))

    def gradient(x, labels, scale=1):
        h = np.tanh(x @ w + b)
        logits = (h @ out + bias) * scale
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[np.arange(len(p)), labels] -= 1
        return ((p @ out.T) * (1 - h * h)) @ w.T

    return gradient


def acoustic(x, context, data):
    rng = np.random.default_rng(3254)
    center = context[1]
    inputs = acoustic_inputs(x, context, data["duration"])
    scales = np.array([2.2, 1.45, 1.7], "f") / 15
    with np.load(DATA / "nova.npz") as base:
        params = [
            p.astype("f") * s
            for p, s in zip((base["A"], base["U"].T, base["O"].T), scales)
        ]
    w, u, out = params
    targets = adapt(np.tanh(np.tanh(inputs @ w) @ u) @ out, center, data)
    frame_grad = classifier("ear.npz")
    phone_grad = classifier("segment.npz")
    prob = np.bincount(center)[center] ** -0.61
    batches = rng.choice(len(center), size=(3800, 78), p=prob / prob.sum())
    opt = Optimizer(params, scales, 15, rng)
    weights = np.ones(41, "f")
    weights[:26] = 1.22
    weights[0] = 1.6
    confidence = np.ones(41, "f")
    confidence[ids("YWQ@BCRoyhrvDfT")] = 0.28
    emphasis = np.ones(41, "f")
    emphasis[ids("bnmdpIv")] = 1.6
    taper = np.array([0.17, 0.6, 1, 0.6, 0.17], "f")
    for i, batch in enumerate(batches):
        progress = i / len(batches)
        if i % 80 == 0:
            opt.freeze(max(0, (progress - 0.25) / 0.75) ** 0.85)
        rate = (0.00165 * (1 - progress) ** 0.65 + 0.0001) * (1 - 0.39 * (i % 80 / 80))
        xx = inputs[batch].reshape(-1, 210)
        labels = center[batch]
        h = np.tanh(xx @ w)
        b = np.tanh(h @ u)
        pred = b @ out
        error = pred - targets[batch].reshape(-1, 41)
        grad = error * weights / np.sqrt(1 + (error / 1.75) ** 2)
        delta = error[:, 2:] - error[:, 1:-1]
        grad[:, 2:] += 0.64 * delta
        grad[:, 1:-1] -= 0.64 * delta

        # Keep phones recognizable to two frozen classifiers under gain and tilt noise.
        noise = rng.normal(size=pred.shape).astype("f") * 0.14
        noise[:, 1:] += rng.normal(size=(len(grad), 1)) * 0.28
        frame = frame_grad(pred + noise, np.repeat(labels, 5))
        grad += frame * (confidence[labels, None] * taper).reshape(-1, 1) * 1.5
        segment = pred.copy().reshape(-1, 5, 41)
        segment += rng.normal(size=segment.shape) * 0.14
        shape = (len(labels), 1, 1)
        segment[:, :, 1:] += rng.normal(size=shape) * 0.37 + np.linspace(
            -0.44, 0.44, 40
        ) * rng.normal(size=shape)
        phone = phone_grad(segment.reshape(-1, 205), labels, 0.72)
        grad += (phone * (emphasis[labels] * 12)[:, None]).reshape(-1, 41)

        db = (grad @ out.T) * (1 - b * b)
        dh = (db @ u.T) * (1 - h * h)
        opt.update([xx.T @ dh, h.T @ db, b.T @ grad], rate, 0.016)
        if (i + 1) % 950 == 0:
            print("acoustic step", i + 1, flush=True)
    a, b, c = opt.quantize()
    return a, b.T, c.T


if __name__ == "__main__":
    with np.load(BUILD / "labels.npz") as labels:
        data = dict(labels)
    x, context = features(data)
    h = prosody(x, data)
    print("prosody done", flush=True)
    a, u, o = acoustic(x, context, data)
    np.savez(BUILD / "weights.npz", A=a, U=u, O=o, H=h)
