"""Record wake-word training clips by voice, through the Assist satellite's own microphones.

Potato Assist's Wyoming server also fronts speech to text: it passes each Home Assistant transcription request to
Whisper (core-whisper:10300 by default) and returns the transcript unchanged. While **recording mode** is on (the
Voice tab's switch, "rec_enabled"), every utterance after the wake word is saved as a clip instead: silence trimmed,
the satellite's 16 kHz mono audio. The transcript becomes "wake word recording saved N of T" ("finished" from the
target on, "empty" when nothing was said), and a Home Assistant automation with sentence triggers on those
transcripts speaks the count.

So: turn the mode on, say "<wake word>, <the phrase>" as often as needed, turn the mode off, and download the clips
as a ZIP from the Voice tab. Clips go to /share/potato-assist/wakeword/<clip name>/ and stay on the Pi.
"""

import array
import asyncio
import contextlib
import copy
import io
import json
import logging
import os
import re
import time
import wave
import zipfile
from pathlib import Path

from aiohttp import web

log = logging.getLogger("potato-assist.wakeword")

STT_UPSTREAM = os.environ.get("POTATO_STT_UPSTREAM", "core-whisper:10300")
STT_ANSWER_S = 3  # Home Assistant gives up on the whole answer after 5 s
STT_FORGET_S = 3600  # Whisper has been gone for so long that it was probably removed
MARK = "wake word recording"  # transcripts the HA automation listens for
_FILE_RE = re.compile(r"^[a-z0-9_]+_\d{8}-\d{6}_\d{3}\.wav$")


def slug(phrase):
    return re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_") or "wake_word"


def trim_silence(pcm, rate, width, pad_s=0.3):
    """Cut leading and trailing silence (16-bit PCM). None if nothing louder than room noise."""
    if width != 2 or not pcm:
        return pcm
    samples = array.array("h", pcm[: len(pcm) // 2 * 2])
    frame = max(1, rate // 100)  # 10 ms
    rms = []
    for i in range(0, len(samples), frame):
        chunk = samples[i:i + frame]
        rms.append((sum(x * x for x in chunk) / len(chunk)) ** 0.5 if chunk else 0)
    if not rms:
        return None
    floor = sorted(rms)[len(rms) // 10]  # the quietest 10 %: room noise
    threshold = max(300.0, floor * 3, max(rms) * 0.08)
    voiced = [i for i, r in enumerate(rms) if r > threshold]
    if not voiced:
        return None
    pad = int(pad_s * 100)
    start, end = max(0, voiced[0] - pad), min(len(rms), voiced[-1] + 1 + pad)
    return samples[start * frame:end * frame].tobytes()


class Recorder:
    def __init__(self, voice, share):
        self.voice = voice  # settings live in the voice settings: rec_enabled, rec_phrase (clip name), rec_target
        self.root = Path(share) / "wakeword"
        self.last_event = None  # {"what", "time", "text", "count"}

    # ------------------------------------------------------------ settings and files
    @property
    def enabled(self):
        return self.voice.settings["rec_enabled"]

    @property
    def phrase(self):
        return self.voice.settings["rec_phrase"]

    @property
    def target(self):
        return self.voice.settings["rec_target"]

    @property
    def folder(self):
        return self.root / slug(self.phrase)

    def files(self):
        with contextlib.suppress(OSError):
            return sorted((p for p in self.folder.glob("*.wav") if _FILE_RE.match(p.name)), key=lambda p: p.name)
        return []

    def count(self):
        return len(self.files())

    def _heard_file(self):
        return self.folder / "heard.json"

    def heard(self):
        """What speech to text made of each clip, by file name, to spot a bad take."""
        with contextlib.suppress(OSError, ValueError):
            return json.loads(self._heard_file().read_text())
        return {}

    def _write_heard(self, heard):
        tmp = self._heard_file().with_suffix(".tmp")
        tmp.write_text(json.dumps(heard, indent=1))
        os.chmod(tmp, 0o600)
        tmp.replace(self._heard_file())

    # ------------------------------------------------------------ transcripts
    def on_transcript(self, text, pcm, fmt):
        """In recording mode, save the turn's audio and return the recorder's transcript; otherwise None."""
        if not self.enabled:
            return None
        n, t = self.count(), self.target
        rate, width = fmt.get("rate", 16000), fmt.get("width", 2)
        clip = trim_silence(pcm, rate, width)
        if not clip or len(clip) < 0.3 * rate * width:
            return self._say("empty", n, t, text)
        name, n = self._save(clip, fmt, n + 1)
        heard = self.heard()
        heard[name] = text
        self._write_heard(heard)
        return self._say("finished" if n >= t else "saved", n, t, text)

    def _say(self, what, n, t, heard):
        self.last_event = {"what": what, "time": time.time(), "text": heard, "count": n}
        log.info("wake-word recording %s (%s of %s), heard %r", what, n, t, heard)
        return f"{MARK} {what} {n} of {t}"

    def _save(self, clip, fmt, number):
        self.folder.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.root, 0o700)
            os.chmod(self.folder, 0o700)
        existing = {p.name for p in self.files()}
        while True:
            name = f"{slug(self.phrase)}_{time.strftime('%Y%m%d-%H%M%S')}_{number:03d}.wav"
            if name not in existing:
                break
            number += 1
        path = self.folder / name
        with wave.open(str(path), "wb") as w:
            w.setnchannels(fmt.get("channels", 1))
            w.setsampwidth(fmt.get("width", 2))
            w.setframerate(fmt.get("rate", 16000))
            w.writeframes(clip)
        os.chmod(path, 0o600)
        return name, self.count()

    # ------------------------------------------------------------ HTTP API
    def register(self, router):
        router.add_get("/api/wakeword", self.api_get)
        router.add_post("/api/wakeword", self.api_set)
        router.add_delete("/api/wakeword", self.api_delete_all)
        router.add_get("/api/wakeword/zip", self.api_zip)
        router.add_get("/api/wakeword/files/{name}", self.api_file)
        router.add_delete("/api/wakeword/files/{name}", self.api_delete)

    def status(self):
        heard = self.heard()
        files = []
        for p in self.files():
            with contextlib.suppress(OSError, wave.Error), wave.open(str(p)) as w:
                files.append({"name": p.name, "bytes": p.stat().st_size, "time": p.stat().st_mtime,
                              "seconds": round(w.getnframes() / w.getframerate(), 2), "heard": heard.get(p.name)})
        return {"enabled": self.enabled, "name": self.phrase, "slug": slug(self.phrase), "target": self.target,
                "count": len(files), "files": files, "last": self.last_event,
                "folder": str(self.folder), "stt_upstream": STT_UPSTREAM}

    async def api_get(self, request):
        return web.json_response(self.status())

    async def api_set(self, request):
        body = await request.json()
        await self.voice.update({k: body[k] for k in ("rec_enabled", "rec_phrase", "rec_target") if k in body})
        return web.json_response(self.status())

    def _path(self, request):
        name = request.match_info["name"]
        if not _FILE_RE.match(name):
            raise web.HTTPNotFound()
        path = self.folder / name
        if not path.is_file():
            raise web.HTTPNotFound()
        return path

    async def api_file(self, request):
        return web.FileResponse(self._path(request), headers={"Content-Type": "audio/wav", "Cache-Control": "no-store"})

    async def api_delete(self, request):
        path = self._path(request)
        path.unlink()
        heard = self.heard()
        if heard.pop(path.name, None) is not None:
            self._write_heard(heard)
        return web.json_response(self.status())

    async def api_delete_all(self, request):
        for p in self.files():
            p.unlink()
        with contextlib.suppress(OSError):
            self._heard_file().unlink()
        return web.json_response(self.status())

    async def api_zip(self, request):
        """All clips as one ZIP (the WAVs plus heard.json), built in memory: 50 clips are about 3 MB."""
        buf = io.BytesIO()
        base = slug(self.phrase)
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for p in self.files():
                z.write(p, f"{base}/{p.name}")
            if heard := self.heard():
                z.writestr(f"{base}/heard.json", json.dumps(heard, indent=1))
        name = f"{base}-{time.strftime('%Y%m%d-%H%M')}.zip"
        return web.Response(body=buf.getvalue(), headers={
            "Content-Type": "application/zip", "Content-Disposition": f'attachment; filename="{name}"',
            "Cache-Control": "no-store"})


class SttProxy:
    """Pass Home Assistant's Wyoming transcription requests to Whisper, letting the recorder see each turn.

    Home Assistant decides only once, when it loads the Wyoming entry, whether there is speech to text. After a
    reboot it often asks before Whisper has started, so Whisper's last answer is kept in the app's settings
    ("whisper_info") and given until Whisper answers again."""

    def __init__(self, recorder, settings, save_settings):
        self.recorder = recorder
        self.settings = settings
        self.save_settings = save_settings
        self.missing_since = None  # when Whisper first didn't answer, None while it does
        host, _, port = STT_UPSTREAM.rpartition(":")
        self.host, self.port = host or STT_UPSTREAM, int(port or 10300)
        self.requests = 0

    async def describe(self, read_event, encode_event, event_data):
        """Whisper's info event data, its last known one while it can't be reached, or None. The caller may change it."""
        info = None
        with contextlib.suppress(OSError, EOFError, asyncio.TimeoutError, ValueError):
            info = await asyncio.wait_for(self._ask(read_event, encode_event, event_data), STT_ANSWER_S)
        if info is not None:
            self.missing_since = None
            if info.get("asr"):
                self._remember({"asr": info["asr"]})
            return info
        now = time.monotonic()
        if self.missing_since is None:
            self.missing_since = now
            log.info("Whisper (%s:%s) does not answer yet%s", self.host, self.port,
                     "; offering the speech to text it had before" if self.settings.get("whisper_info") else "")
        elif now - self.missing_since > STT_FORGET_S:
            self._remember(None)
        return copy.deepcopy(self.settings.get("whisper_info"))

    async def learn(self, read_event, encode_event, event_data):
        """Ask until Whisper answers once: Home Assistant may not ask again before the next reboot."""
        while True:
            await self.describe(read_event, encode_event, event_data)
            if self.missing_since is None:
                return
            await asyncio.sleep(30)

    def _remember(self, info):
        if info == self.settings.get("whisper_info"):
            return
        self.settings["whisper_info"] = copy.deepcopy(info)
        try:
            self.save_settings(self.settings)
        except OSError as err:
            log.warning("could not save what Whisper offers: %s", err)

    async def _ask(self, read_event, encode_event, event_data):
        r, w = await asyncio.open_connection(self.host, self.port)
        try:
            w.write(encode_event({"type": "describe"}, {}))
            await w.drain()
            while (ev := await read_event(r)) is not None:
                header, data, _ = ev
                if header.get("type") == "info":
                    return event_data(header, data)
            return None
        finally:
            w.close()

    async def session(self, first, reader, writer, read_event, encode_event, event_data):
        up_r, up_w = await asyncio.wait_for(asyncio.open_connection(self.host, self.port), 5)
        audio = bytearray()
        fmt = {"rate": 16000, "width": 2, "channels": 1}
        self.requests += 1

        async def downstream():
            while (ev := await read_event(up_r)) is not None:
                header, data, payload = ev
                obj = event_data(header, data)
                if header.get("type") == "transcript":
                    new = self.recorder.on_transcript(obj.get("text", ""), bytes(audio), fmt)
                    if new is not None:
                        obj["text"] = new
                writer.write(encode_event(header, obj, payload))
                await writer.drain()

        def forward(ev):
            header, data, payload = ev
            obj = event_data(header, data)
            kind = header.get("type")
            if kind in ("audio-start", "audio-chunk"):
                for k in ("rate", "width", "channels"):
                    if k in obj:
                        fmt[k] = int(obj[k])
                if kind == "audio-start":
                    audio.clear()
                elif len(audio) < 30 * fmt["rate"] * fmt["width"]:  # 30 s is plenty for a phrase
                    audio.extend(payload)
            up_w.write(encode_event(header, obj, payload))

        down = asyncio.create_task(downstream())
        try:
            forward(first)
            await up_w.drain()
            while (ev := await read_event(reader)) is not None:
                forward(ev)
                await up_w.drain()
            up_w.write_eof()
            await down
        finally:
            down.cancel()
            with contextlib.suppress(Exception):
                up_w.close()
