"""tiny-voca text to speech: a 4.5M-parameter English model with two voices, F2 and M2 (n4ze3m/tiny-voca, Apache-2.0).

It runs inside the controller with ONNX Runtime (Debian's python3-onnxruntime), next to Phonon. Text becomes phonemes
with dizione (n4ze3m/dizione, Apache-2.0), vendored at a pinned commit in /opt/dizione. The model and the phonemizer's
data (about 27 MB) are downloaded from Hugging Face at a pinned revision the first time a tiny-voca voice is chosen,
checked against the SHA-256 values below, and kept in /share/potato-assist/tiny-voca.

Text is read as tiny_voca/infer.py's speak_text reads it: one model call per sentence, a full stop added when the text
ends without a mark, and a sentence too long for one call cut after commas, then between words. sentences(), finished()
and shorter() are ported from that file.
"""

import asyncio
import contextlib
import hashlib
import io
import logging
import os
import re
import sys
import time
import wave
from pathlib import Path

import aiohttp

log = logging.getLogger("potato-assist.tinyvoca")

REPO = "n4ze3m/tiny-voca"
REVISION = "d94d2a0338fd1e0eab7dd896ec0ad23d8cdf7c14"  # 16 Nov 2026
FILES = {  # path in the repository -> SHA-256
    "onnx/model.onnx": "fe6d918791a15b82e37465981d7f27a070e46b46635e5a3482fc8dff87a1ae46",
    "phonemizer/lexicon.tsv": "3fc930345c6b3cabc533981c4b212fa309eec83913fcdbd42919338270d64b06",
    "phonemizer/align.json": "864763dbd558a864950266b2c30627f1cad203e75062ee842ee63c653e823b75",
    "phonemizer/g2p.json": "c518fd839ea0109c0b2b4f778c17506bf0d7653557b8b8c97a4c8dd9883d4432",
    "phonemizer/g2p.npz": "eb3fd519ff00e72d850928d2fccb968adc36134bca2f3bda09de7e794c2ed01b",
    "phonemizer/homographs.json": "9c3a96fcdf79fa27d1b3686dc6a507c37e4f754966928608ee9ddb617ba39192",
    "phonemizer/LICENSE.cmudict": "bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a",
    "phonemizer/LICENSE.homograph-data": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}
DOWNLOAD_MB = 27
DIZIONE_DIR = os.environ.get("POTATO_DIZIONE", "/opt/dizione")
VOICES = {"tiny-voca F2": 0, "tiny-voca M2": 1}  # name -> the model's voice input
LABELS = {"tiny-voca F2": "female", "tiny-voca M2": "male"}
RATE = 24000
MAX_PHONEMES = 300  # per model call: the model takes 512 tokens and 32 s of audio; 300 phonemes stay well inside both
PEAK = 0.99  # the model can peak a little above 1.0; a sentence that does is scaled down to this

_SPACE = re.compile("[\\s" + chr(0xFEFF) + "]+")
_SENTENCE_END = re.compile(r"""(?:(?<=[.!?…])|(?<=[.!?…]["')\]]))\s+(?=["'(\[]?[A-Z0-9])""")
_NOT_AN_END = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
                         re.IGNORECASE | re.ASCII)
_CLAUSE_END = re.compile(r"(?<=[,;:—])\s+")
_TEXT_END = re.compile("[\\s" + chr(0xFEFF) + "]+$")
_CLOSING = "\"'”’)]»"


def is_voice(name):
    return isinstance(name, str) and name.lower() in (v.lower() for v in VOICES)


def canonical(name):
    return next((v for v in VOICES if v.lower() == str(name).lower()), None)


def sentences(text):
    """The sentences of ``text``, without a break after a title or an initial or inside a number."""
    parts, current = [], ""
    for piece in _SENTENCE_END.split(_SPACE.sub(" ", text).strip()):
        current = f"{current} {piece}" if current else piece
        if not _NOT_AN_END.search(current):
            parts.append(current)
            current = ""
    if current:
        parts.append(current)
    return [part for part in parts if any(char.isalnum() for char in part)]


def finished(text):
    """``text`` with a full stop added when it ends without a mark (without one the audio breaks off)."""
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    last = _SPACE.split(body)[-1]
    if any(char.isalnum() for char in last):
        marked = last.rstrip(_CLOSING)[-1:] in tuple(".!?…,;:")
    else:
        marked = any(char in ".!?…" for char in last) or last in (",", ";", ":")
    return text if marked else body + "."


def shorter(text):
    """``text`` in smaller pieces: after commas and the like if it has any, else in two between words."""
    pieces = _CLAUSE_END.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split(" ")
    if len(words) < 2:
        return []
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])]


def take_sentences(buffer):
    """For text that arrives in pieces (Home Assistant streams the reply): the sentences known to be complete, and
    the rest, kept for the next piece. A sentence counts as complete once the next one has started."""
    parts = sentences(buffer)
    if len(parts) < 2:
        return [], buffer
    rest = parts[-1] + (" " if buffer[-1:].isspace() else "")
    return parts[:-1], rest


def wav_bytes(pcm):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return buf.getvalue()


class TinyVoca:
    def __init__(self, share, logs):
        self.dir = Path(share) / "tiny-voca" / REVISION[:12]
        self.logs = logs  # the voice log (deque of lines)
        self.state = "ready-to-download"  # ready-to-download | downloading | loading | ready | error
        self.message = ""
        self.load_seconds = None
        self._session = None
        self._phonemizer = None
        self._tokenize = None
        self._threads = None
        self._lock = asyncio.Lock()

    def status(self):
        return {"voices": list(VOICES), "labels": LABELS, "state": self.state, "message": self.message,
                "download_mb": DOWNLOAD_MB, "revision": REVISION[:12], "load_seconds": self.load_seconds}

    def _log(self, text):
        self.logs.append(f"[tiny-voca] {text}")
        log.info(text)

    # ------------------------------------------------------------ files and loading
    def _missing(self):
        """Files that are absent or differ from their pinned SHA-256."""
        out = []
        for path, digest in FILES.items():
            p = self.dir / path
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                out.append(path)
        return out

    async def ensure(self, threads=0):
        """Download (once) and load the model; again only when the thread count changed."""
        threads = threads or 4
        if self._session is not None and self._threads == threads:
            return
        async with self._lock:
            if self._session is not None and self._threads == threads:
                return
            loop = asyncio.get_running_loop()
            try:
                missing = await loop.run_in_executor(None, self._missing)
                if missing:
                    self.state, self.message = "downloading", f"downloading tiny-voca (~{DOWNLOAD_MB} MB)"
                    await self._download(missing)
                self.state, self.message = "loading", "loading tiny-voca"
                started = time.monotonic()
                self._session, self._phonemizer, self._tokenize = await loop.run_in_executor(None, self._load, threads)
                self._threads = threads
                self.load_seconds = round(time.monotonic() - started, 2)
                self.state, self.message = "ready", ""
                self._log(f"loaded in {self.load_seconds} s, {threads} threads")
            except Exception as err:
                log.exception("tiny-voca failed to load")
                self._session = None
                self.state, self.message = "error", f"tiny-voca: {err}"[:400]
                self._log(self.message)
                raise

    async def _download(self, paths):
        timeout = aiohttp.ClientTimeout(total=600, sock_read=60)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for path in paths:
                url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{path}"
                target = self.dir / path
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_name(target.name + ".part")
                digest = hashlib.sha256()
                self._log(f"downloading {path}")
                async with session.get(url) as r:
                    if r.status != 200:
                        raise RuntimeError(f"{path}: HTTP {r.status}")
                    with open(tmp, "wb") as f:
                        async for chunk in r.content.iter_chunked(1 << 16):
                            digest.update(chunk)
                            f.write(chunk)
                if digest.hexdigest() != FILES[path]:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"{path}: SHA-256 does not match the pinned value")
                tmp.replace(target)

    @staticmethod
    @contextlib.contextmanager
    def _quiet_stderr():
        """Debian's onnxruntime 1.21 prints ~1,000 harmless "Schema error: ... already registered" lines to stderr when
        the first session is made (libonnx registers its schemas twice). Keep them out of the app log."""
        sys.stderr.flush()
        saved = os.dup(2)
        try:
            with open(os.devnull, "wb") as null:
                os.dup2(null.fileno(), 2)
                yield
        finally:
            os.dup2(saved, 2)
            os.close(saved)

    def _load(self, threads):
        import numpy as np  # noqa: F401  (onnxruntime needs it; imported here so the app starts without it)
        with self._quiet_stderr():
            import onnxruntime as ort
        if DIZIONE_DIR not in sys.path:
            sys.path.insert(0, DIZIONE_DIR)
        from dizione.engine import Phonemizer
        from dizione.symbols import tokenize
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        with self._quiet_stderr():
            session = ort.InferenceSession(str(self.dir / "onnx/model.onnx"), opts, providers=["CPUExecutionProvider"])
        phonemizer = Phonemizer(self.dir / "phonemizer")
        tokenize(phonemizer.pieces("Warm up."))
        return session, phonemizer, tokenize

    # ------------------------------------------------------------ speaking
    def _render(self, text, voice_id, speed):
        """One sentence -> 16-bit PCM at 24 kHz (b"" when there is nothing to say)."""
        import numpy as np
        out = []

        def read(piece):
            try:
                phones = self._tokenize(self._phonemizer.pieces(piece))
            except ValueError:  # nothing to pronounce: signs, emoji, another script
                return
            if len(phones.ids) <= MAX_PHONEMES:
                one = lambda v: np.array([v], dtype=np.float32)  # noqa: E731
                audio, _ = self._session.run(None, {
                    "tokens": np.array([phones.ids], dtype=np.int64),
                    "stress": np.array([phones.stress], dtype=np.int64),
                    "voice": np.array([voice_id], dtype=np.int64),
                    "speed": one(speed), "pitch_shift": one(0.0), "pitch_range": one(1.0)})
                out.append(audio[0])
                return
            for part in shorter(piece):
                read(part)

        read(text)
        if not out:
            return b""
        wave_ = np.concatenate(out)
        if not np.isfinite(wave_).all():
            raise RuntimeError("tiny-voca produced non-finite audio")
        loudest = float(np.abs(wave_).max()) if wave_.size else 0.0
        if loudest > PEAK:
            wave_ = wave_ * (PEAK / loudest)
        return (np.clip(wave_, -1.0, 1.0) * 32767).astype("<i2").tobytes()

    async def speak(self, text, voice, speed=1.0, threads=0):
        """Text of any length -> 16-bit PCM at 24 kHz, one piece per sentence, as each is ready."""
        await self.ensure(threads)
        voice_id = VOICES[canonical(voice)]
        loop = asyncio.get_running_loop()
        for sentence in sentences(finished(text)):
            pcm = await loop.run_in_executor(None, self._render, sentence, voice_id, speed)
            if pcm:
                yield pcm

    def preload(self, threads=0):
        """Start downloading and loading in the background (when a tiny-voca voice is chosen)."""
        async def run():
            with contextlib.suppress(Exception):
                await self.ensure(threads)
        return asyncio.create_task(run())
