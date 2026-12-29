import ast
import pathlib
import subprocess
import sys
import tempfile
import unittest
import wave

import tts


class Speech(unittest.TestCase):
    def test_phrases(self):
        self.assertEqual(
            list(tts.phrases("It's 12, isn't it?\nYes!")),
            [
                (["its", "one", "two"], ","),
                (["isnt", "it"], "?"),
                (["yes"], "!"),
            ],
        )

    def test_pronunciation(self):
        for word, phones in {
            "hello": "h@lo",
            "world": "wRld",
            "cats": "kats",
            "dogs": "dOgz",
            "singing": "sININ",
        }.items():
            with self.subTest(word=word):
                self.assertEqual(tts.read(word), phones)

    def test_weights(self):
        for matrix, rows, cols, limit in [
            (tts.A, 210, 44, 15),
            (tts.U, 40, 44, 15),
            (tts.O, 41, 40, 15),
            (tts.H, 141, 18, 31),
        ]:
            self.assertEqual(len(matrix), rows)
            for row in matrix:
                self.assertEqual(len(row), cols)
                self.assertLessEqual(max(map(abs, row)), limit)

    def test_audio(self):
        pcm = tts.speak("Can you hear my voice?")
        self.assertIsInstance(pcm, bytes)
        self.assertEqual(len(pcm), 55840)
        self.assertTrue(any(pcm))
        self.assertNotEqual(pcm, tts.speak("Can you hear my voice."))
        self.assertEqual(tts.speak("42"), tts.speak("four two"))

    def test_standalone(self):
        source = pathlib.Path(tts.__file__).read_bytes()
        for node in ast.walk(ast.parse(source)):
            self.assertNotIsInstance(node, (ast.Import, ast.ImportFrom))

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "tts.py").write_bytes(source)
            (root / "voice.wav").write_bytes(b"keep")
            cmd = [sys.executable, "-I", "-S", "tts.py"]
            result = subprocess.run(
                cmd, cwd=root, input=b"Hello!", capture_output=True, check=True
            )
            self.assertEqual(result.stdout.strip(), b"voice1.wav")
            self.assertEqual((root / "voice.wav").read_bytes(), b"keep")
            with wave.open(str(root / "voice1.wav")) as audio:
                self.assertEqual(audio.getparams()[:3], (1, 2, 16000))
                self.assertEqual(
                    audio.readframes(audio.getnframes()), tts.speak("Hello!")
                )
            for bad in (b"", b"?!"):
                result = subprocess.run(cmd, cwd=root, input=bad, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"English", result.stderr)
                self.assertFalse((root / "voice2.wav").exists())


if __name__ == "__main__":
    unittest.main()
