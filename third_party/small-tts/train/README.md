# Rebuilding the voice

Run these from the repository root with Python 3.12. Only training and
evaluation need NumPy and SciPy.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r train/requirements.txt
python -m train.prepare
python -m train.fit
python -m train.pack
python -m train.evaluate --rebuilt
```

The result is `build/tts.py`. The scripts leave the original alone.
To check the shipped voice, run `python -m train.evaluate`.

## What gets trained

The starting point is Vox Nova. Its acoustic weights are in `data/nova.npz`.
They were trained on spectra from CMU Flite SLT and an earlier online
speech synthesizer. The earlier training pipeline isn't included.

1. `prepare` runs 1,600 template sentences through the pronunciation code
   and builds approximate HTS context labels. It reads the teacher's
   duration, pitch and cepstral trees to get targets for 32,454 phones.
2. `fit` trains the timing and pitch network for 8,500 steps, then adapts
   the acoustic network for 3,800 steps. Two fixed classifiers from Vox Lilt
   (`ear.npz` and `segment.npz`) score individual frames and whole phones.
   Weights gradually snap to a 6-bit grid for timing and 5 bits for acoustics.
3. `pack` encodes the four matrices with rANS, verifies the decoded integers
   and replaces the weight assignment in a copy of the synthesizer.
   Floating-point differences across machines can change some rounded weights.

On the 30 sentences in [test.txt](data/test.txt), the shipped voice has
11.09 ms mean absolute duration error over 726 phones and 7.12 Hz mean
absolute pitch error over 4,802 voiced points. These compare the plan
with the teacher. They don't measure how well a listener understands the audio.

## Teacher

[data/slt.htsvoice](data/slt.htsvoice) is the HTS Working Group's
[CMU ARCTIC SLT 1.05](https://github.com/nlphacker/OpenSpeech/tree/master/models/hts_voice_cmu_us_arctic_slt-1.05)
voice, renamed and otherwise unchanged. The student weights are an adaptation.
Credit goes to Carnegie Mellon University, Nagoya Institute of Technology
and Tokyo Institute of Technology. See [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)
and the [original notices](../HTS-COPYING.txt).
