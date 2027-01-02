"""Potato Assist voice: Phonon or tiny-voca text to speech for Home Assistant, set from the app's UI.

The controller runs Gradium's ptts-openai-server (Phonon 31m, English) on loopback, HTTP on 127.0.0.1:8881 and
Wyoming on 127.0.0.1:10201, and answers Home Assistant's Wyoming connections on :10200 itself. That proxy lists one
voice, "Potato Assist", and puts the voice chosen in the UI into every request, so the voice is changed here and a
pipeline never needs editing. Speed and weight format are server flags: changing them restarts the server
(a few seconds; the model is cached in /share/potato-assist/phonon).

Your own voices: each `<name>.safetensors` Phonon voice file in /share/potato-assist/voices is offered as `<name>`.
They stay on the Pi; the image and the repository carry none.

tiny-voca (tinyvoca.py) is a second engine with two fixed voices, "tiny-voca F2" and "tiny-voca M2". It runs in this
process; when one of its voices is chosen, Home Assistant's requests are answered here instead of by Phonon.
"""

import asyncio
import contextlib
import json
import logging
import os
import re
import socket
import time
from collections import deque
from pathlib import Path

import aiohttp
from aiohttp import web

import tinyvoca
from tinyvoca import TinyVoca
from wakeword import Recorder, SttProxy

log = logging.getLogger("potato-assist.voice")

PHONON_BIN = os.environ.get("POTATO_PHONON", "/opt/phonon/ptts-openai-server")
PHONON_HTTP = ("127.0.0.1", 8881)
PHONON_WYOMING = ("127.0.0.1", 10201)
WYOMING_PORT = int(os.environ.get("POTATO_WYOMING_PORT", "10200"))
VOICE_NAME = "Potato Assist"  # the one voice Home Assistant sees
MAX_EVENT = 1 << 20  # header + data + payload; requests are a few KB of text

DEFAULTS = {"enabled": True, "voice": "default", "speed": 0.0, "quant": "q8", "threads": 0,
            "rec_enabled": False, "rec_phrase": "wake word", "rec_target": 50}  # wake-word recording (wakeword.py)
QUANTS = ["q8", "q4k", "f32"]
# duration_delta: negative speaks faster. Phonon's docs: small values work best, large ones are less reliable.
SPEED_MIN, SPEED_MAX = -0.5, 0.5


def clean(settings):
    out = dict(DEFAULTS)
    s = settings or {}
    if isinstance(s.get("enabled"), bool):
        out["enabled"] = s["enabled"]
    if isinstance(s.get("rec_enabled"), bool):
        out["rec_enabled"] = s["rec_enabled"]
    if isinstance(s.get("voice"), str) and s["voice"].strip():
        out["voice"] = s["voice"].strip()[:120]
    with contextlib.suppress(TypeError, ValueError):
        out["speed"] = round(max(SPEED_MIN, min(SPEED_MAX, float(s.get("speed", 0.0)))), 2)
    if s.get("quant") in QUANTS:
        out["quant"] = s["quant"]
    with contextlib.suppress(TypeError, ValueError):
        out["threads"] = max(0, min(4, int(s.get("threads", 0))))
    phrase = " ".join(re.findall(r"[a-z0-9']+", str(s.get("rec_phrase", "")).lower()))[:40]
    if phrase:
        out["rec_phrase"] = phrase
    with contextlib.suppress(TypeError, ValueError):
        out["rec_target"] = max(1, min(500, int(s.get("rec_target", 50))))
    return out


def restart_keys(a, b):
    """Settings that are server flags: a change restarts the server."""
    return any(a.get(k) != b.get(k) for k in ("enabled", "speed", "quant", "threads"))


# ---------------------------------------------------------------- Wyoming framing

async def read_event(reader):
    """(header, data bytes, payload bytes), or None at the end of the connection."""
    line = await reader.readline()
    if not line:
        return None
    if len(line) > MAX_EVENT or not line.endswith(b"\n"):
        raise ValueError("bad Wyoming header")
    header = json.loads(line)
    data_len = int(header.get("data_length") or 0)
    payload_len = int(header.get("payload_length") or 0)
    if data_len + payload_len > MAX_EVENT * 8:
        raise ValueError("Wyoming event too large")
    data = await reader.readexactly(data_len) if data_len else b""
    payload = await reader.readexactly(payload_len) if payload_len else b""
    return header, data, payload


def encode_event(header, data_obj, payload=b""):
    """Re-encode an event with its data as a separate block, as the Wyoming library writes it."""
    header = {k: v for k, v in header.items() if k not in ("data", "data_length", "payload_length")}
    data = json.dumps(data_obj, separators=(",", ":")).encode() if data_obj else b""
    if data:
        header["data_length"] = len(data)
    if payload:
        header["payload_length"] = len(payload)
    return json.dumps(header, separators=(",", ":")).encode() + b"\n" + data + payload


def event_data(header, data):
    obj = dict(header.get("data") or {})
    if data:
        obj.update(json.loads(data))
    return obj


# ---------------------------------------------------------------- the voice service

class Voice:
    def __init__(self, settings, save_settings, share):
        self.all_settings = settings  # the app's settings dict; the voice keeps its part under "voice"
        self.save_settings = save_settings
        self.cache_dir = Path(share) / "phonon"  # Phonon's own Hugging Face cache: model + catalog voices
        self.voice_dir = Path(share) / "voices"  # the user's own voice files, loaded at server start
        self.settings = clean(settings.get("voice"))
        self.state = "stopped"  # stopped | starting | ready | error | off
        self.message = ""
        self.logs = deque(maxlen=200)
        self.voices = []
        self.proc = None
        self.started_at = None
        self.ready_seconds = None
        self.last = None  # {"chars", "first_audio_s", "total_s", "audio_s", "source", "time"}
        self.requests = 0
        self._task = None
        self._lock = asyncio.Lock()
        self._server = None
        self._learning = None
        self._discovered = False
        self.hostname = socket.gethostname()
        self.recorder = Recorder(self, share)
        self.stt = SttProxy(self.recorder, settings, save_settings)
        self.tiny = TinyVoca(share, self.logs)

    # ------------------------------------------------------------ server process
    def _args(self):
        s = self.settings
        args = [PHONON_BIN, "--lang", "en", "--addr", f"{PHONON_HTTP[0]}:{PHONON_HTTP[1]}",
                "--wyoming-addr", f"{PHONON_WYOMING[0]}:{PHONON_WYOMING[1]}", "--ignore-speed",
                # Two at once, so a preview from the UI never makes Home Assistant wait (or the reverse).
                "--max-concurrent-requests", "2"]
        if s["quant"] != "f32":
            args += ["--quant", s["quant"]]
        if s["speed"]:
            args += ["--condition", f"duration_delta={s['speed']}"]
        if self.custom_files():
            args += ["--voice-dir", str(self.voice_dir)]
        return args

    def custom_files(self):
        """Voice names from the user's voice folder (file stems), sorted."""
        with contextlib.suppress(OSError):
            return sorted(p.stem for p in self.voice_dir.glob("*.safetensors") if p.is_file())
        return []

    def _env(self):
        env = dict(os.environ)
        env["HF_HOME"] = str(self.cache_dir)
        if self.settings["threads"]:
            env["RAYON_NUM_THREADS"] = str(self.settings["threads"])
        env.setdefault("RUST_LOG", "info")
        return env

    async def start(self):
        async with self._lock:
            await self._stop()
            if not self.settings["enabled"]:
                self.state, self.message = "off", ""
                return
            if self.tiny_selected():
                self.tiny.preload(self.settings["threads"])
            if not Path(PHONON_BIN).exists():
                self.state, self.message = "error", f"{PHONON_BIN} is missing from the image"
                return
            self.state, self.message = "starting", "starting Phonon"
            self._task = asyncio.create_task(self._run())

    async def _stop(self):
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 10)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self.proc = None
        self.state = "stopped"

    async def stop(self):
        async with self._lock:
            await self._stop()

    async def _run(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        args = self._args()
        self.logs.append("$ " + " ".join(args))
        self.started_at = time.time()
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *args, env=self._env(), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            pump = asyncio.create_task(self._pump(self.proc))
            async with aiohttp.ClientSession() as session:
                while True:
                    if self.proc.returncode is not None:
                        raise RuntimeError("Phonon exited: " + " | ".join(list(self.logs)[-3:]))
                    with contextlib.suppress(aiohttp.ClientError, asyncio.TimeoutError):
                        async with session.get(self.http("/v1/audio/voices"),
                                               timeout=aiohttp.ClientTimeout(total=2)) as r:
                            if r.status == 200:
                                self.voices = (await r.json()).get("voices", [])
                                break
                    await asyncio.sleep(1)
            self.ready_seconds = round(time.time() - self.started_at, 1)
            if self.settings["voice"] != "default" and not self.tiny_selected() and \
                    self.settings["voice"].lower() not in (v.lower() for v in self.voices):
                self.message = f"voice {self.settings['voice']} is not in this model; using default"
            else:
                self.message = ""
            self.state = "ready"
            asyncio.create_task(self.announce())
            await pump
            if self.state == "ready":
                self.state, self.message = "error", "Phonon exited: " + " | ".join(list(self.logs)[-3:])
        except asyncio.CancelledError:
            raise
        except Exception as err:
            log.exception("Phonon failed")
            self.state, self.message = "error", str(err)[:600]

    async def _pump(self, proc):
        while True:
            line = await proc.stdout.readline()
            if not line:
                await proc.wait()
                return
            text = line.decode(errors="replace").rstrip()
            # strip ANSI colours from tracing output
            while "\x1b[" in text:
                i = text.index("\x1b[")
                j = i + 2
                while j < len(text) and not text[j].isalpha():
                    j += 1
                text = text[:i] + text[j + 1:]
            self.logs.append(text)
            if self.state == "starting" and text:
                self.message = text[-160:]

    def http(self, path):
        return f"http://{PHONON_HTTP[0]}:{PHONON_HTTP[1]}{path}"

    def tiny_selected(self):
        return tinyvoca.is_voice(self.settings["voice"])

    def tiny_speed(self):
        """Phonon's speed setting (duration delta, -0.5 faster to +0.5 slower) as tiny-voca's rate (1.0 = as trained)."""
        return round(1.0 - 0.6 * self.settings["speed"], 3)

    def voice_in_use(self):
        return tinyvoca.canonical(self.settings["voice"]) if self.tiny_selected() else self.voice_for_request()

    def voice_for_request(self):
        """The UI's Phonon voice, or the model's default when that voice is not on this model."""
        v = self.settings["voice"]
        match = next((x for x in self.voices if x.lower() == v.lower()), None)
        return match or "default"

    # ------------------------------------------------------------ settings
    async def update(self, body):
        new = clean({**self.settings, **(body or {})})
        old, self.settings = self.settings, new
        self.all_settings["voice"] = new
        self.save_settings(self.all_settings)
        if restart_keys(old, new):
            await self.start()
        elif self.tiny_selected() and new["enabled"]:
            self.tiny.preload(new["threads"])
        return new

    def status(self):
        return {"state": self.state, "message": self.message, "settings": self.settings,
                "voices": self.voices, "voice_in_use": self.voice_in_use() if self.state == "ready" else None,
                "tiny": self.tiny.status(),
                "ready_seconds": self.ready_seconds, "requests": self.requests, "last": self.last,
                "wyoming": {"host": self.hostname, "port": WYOMING_PORT, "announced": self._discovered,
                            "voice_name": VOICE_NAME},
                "speed_range": [SPEED_MIN, SPEED_MAX], "quants": QUANTS,
                "custom": [n for n in self.custom_files()], "voice_dir": str(self.voice_dir),
                "custom_pending": [n for n in self.custom_files()
                                   if self.state == "ready" and n.lower() not in (v.lower() for v in self.voices)]}

    # ------------------------------------------------------------ Home Assistant discovery
    async def announce(self):
        """Tell Home Assistant (through the Supervisor) where the Wyoming service is. HA asks once to add it."""
        token = os.environ.get("SUPERVISOR_TOKEN")
        if not token or self._discovered:
            return
        body = {"service": "wyoming", "config": {"uri": f"tcp://{self.hostname}:{WYOMING_PORT}"}}
        try:
            async with aiohttp.ClientSession() as s, s.post(
                    "http://supervisor/discovery", json=body, headers={"Authorization": f"Bearer {token}"},
                    timeout=aiohttp.ClientTimeout(total=15)) as r:
                self._discovered = r.status == 200
                if not self._discovered:
                    log.warning("Supervisor discovery returned HTTP %s", r.status)
        except aiohttp.ClientError as err:
            log.warning("Supervisor discovery failed: %s", err)

    # ------------------------------------------------------------ Wyoming proxy
    async def serve_wyoming(self):
        self._server = await asyncio.start_server(self._client, "0.0.0.0", WYOMING_PORT)
        log.info("Wyoming text to speech on :%s", WYOMING_PORT)
        self._learning = asyncio.create_task(self.stt.learn(read_event, encode_event, event_data))

    async def close(self):
        if self._server:
            self._server.close()
        if self._learning:
            self._learning.cancel()
        await self.stop()

    def _info(self, header, data):
        info = event_data(header, data)
        for prog in info.get("tts", []):
            prog["name"] = VOICE_NAME
            prog["description"] = "Phonon or tiny-voca text to speech in Potato Assist; choose the voice in the app"
            langs = (prog.get("voices") or [{}])[0].get("languages", ["en"])
            prog["voices"] = [{"name": VOICE_NAME, "description": f"{VOICE_NAME} (set in the app)",
                               "attribution": {"name": "Gradium Phonon", "url": "https://huggingface.co/gradium/phonon-31m-en"},
                               "installed": True, "languages": langs}]
        return encode_event(header, info)

    async def _wait_ready(self, seconds=30):
        for _ in range(seconds * 2):
            if self.state in ("ready", "off", "error"):
                break
            await asyncio.sleep(0.5)
        return self.state == "ready"

    async def _describe(self):
        """One info event for both services: Phonon's voice (as one "Potato Assist" voice) and Whisper's
        speech to text, so Home Assistant makes a TTS and an STT entity from this one Wyoming entry."""
        info = {}
        if await self._wait_ready():
            with contextlib.suppress(OSError, asyncio.TimeoutError, ValueError):
                r, w = await asyncio.wait_for(asyncio.open_connection(*PHONON_WYOMING), 5)
                w.write(encode_event({"type": "describe"}, {}))
                await w.drain()
                while (ev := await asyncio.wait_for(read_event(r), 10)) is not None:
                    if ev[0].get("type") == "info":
                        info = json.loads(self._info(*ev[:2]).split(b"\n", 1)[1] or b"{}")
                        break
                w.close()
        if not info.get("tts") and self.settings["enabled"]:  # Phonon is down; tiny-voca can still speak
            info["tts"] = [{"name": VOICE_NAME, "description": "Text to speech in Potato Assist; choose the voice in the app",
                            "attribution": {"name": "Potato Assist", "url": "https://github.com/potato-os/potato-assist"},
                            "installed": True, "version": "1", "supports_synthesize_streaming": True,
                            "voices": [{"name": VOICE_NAME, "description": f"{VOICE_NAME} (set in the app)",
                                        "attribution": {"name": "Potato Assist", "url": "https://github.com/potato-os/potato-assist"},
                                        "installed": True, "languages": ["en"]}]}]
        asr = await self.stt.describe(read_event, encode_event, event_data)
        if asr and asr.get("asr"):
            for prog in asr["asr"]:
                prog["description"] = f"{prog.get('description') or prog.get('name')} (through Potato Assist)"
                prog["name"] = VOICE_NAME
            info["asr"] = asr["asr"]
        return encode_event({"type": "info"}, info)

    async def _client(self, reader, writer):
        """Route a Wyoming connection: describe is answered here, transcription goes to Whisper (with the
        wake-word recorder watching), synthesis goes to Phonon."""
        try:
            first = await read_event(reader)
            if first and first[0].get("type") == "describe":
                writer.write(await self._describe())
                await writer.drain()
                first = await read_event(reader)
            if first is None:
                return
            kind = first[0].get("type")
            asked = (event_data(*first[:2]).get("voice") or {}).get("name")
            if kind in ("transcribe", "audio-start", "audio-chunk", "audio-stop"):
                await self.stt.session(first, reader, writer, read_event, encode_event, event_data)
            elif self.tiny_selected() or tinyvoca.is_voice(asked):
                await self._tiny_session(first, reader, writer, tinyvoca.canonical(asked) or self.voice_in_use())
            else:
                await self._tts_session(first, reader, writer)
        except (ConnectionError, asyncio.IncompleteReadError, asyncio.TimeoutError, OSError, ValueError) as err:
            log.debug("Wyoming connection ended: %s", err)
        finally:
            with contextlib.suppress(Exception):
                writer.close()

    async def _tts_session(self, first, reader, writer):
        if not await self._wait_ready():
            return  # let HA retry while Phonon is (re)starting
        up_reader, up_writer = await asyncio.open_connection(*PHONON_WYOMING)
        timing = {}

        async def downstream():
            while (ev := await read_event(up_reader)) is not None:
                header, data, payload = ev
                kind = header.get("type")
                if kind == "info":
                    writer.write(self._info(header, data))
                else:
                    writer.write(encode_event(header, event_data(header, data), payload))
                    if kind == "audio-chunk" and timing.get("start"):
                        timing.setdefault("first", time.monotonic())
                        timing["audio"] = timing.get("audio", 0) + len(payload)
                        rate = event_data(header, data)
                        timing["rate"] = rate.get("rate", 24000) * rate.get("width", 2) * rate.get("channels", 1)
                    elif kind in ("audio-stop", "synthesize-stopped") and timing.get("start"):
                        self._record(timing, "Home Assistant")
                await writer.drain()

        def forward(ev):
            header, data, payload = ev
            kind = header.get("type")
            obj = event_data(header, data)
            if kind in ("synthesize", "synthesize-start"):
                obj["voice"] = {"name": self.voice_for_request()}
                if kind == "synthesize-start" or not timing.get("start"):
                    timing.clear()
                    timing.update(start=time.monotonic(), chars=len(obj.get("text", "")))
                    self.requests += 1
            elif kind == "synthesize-chunk":
                timing["chars"] = timing.get("chars", 0) + len(obj.get("text", ""))
            up_writer.write(encode_event(header, obj, payload))

        down = asyncio.create_task(downstream())
        try:
            forward(first)
            await up_writer.drain()
            while (ev := await read_event(reader)) is not None:
                forward(ev)
                await up_writer.drain()
            up_writer.write_eof()
            await down
        finally:
            down.cancel()
            with contextlib.suppress(Exception):
                up_writer.close()

    async def _tiny_session(self, first, reader, writer, voice):
        """Answer a synthesis request with tiny-voca, sending what Phonon sends: in streaming mode one audio-start,
        the audio sentence by sentence as the text arrives, audio-stop and synthesize-stopped (the compatibility
        "synthesize" event is ignored); otherwise audio-start, the audio and audio-stop."""
        if not self.settings["enabled"]:
            return
        fmt = {"rate": tinyvoca.RATE, "width": 2, "channels": 1}
        chunk = tinyvoca.RATE // 5 * 2  # 200 ms per audio-chunk
        streaming, started, buffer, timing = False, False, "", {}

        def send(kind, data=None, payload=b""):
            writer.write(encode_event({"type": kind, "version": "1.7.0"}, data or {}, payload))

        async def say(text):
            nonlocal started
            try:
                async for pcm in self.tiny.speak(text, voice, self.tiny_speed(), self.settings["threads"]):
                    if not started:
                        send("audio-start", fmt)
                        started = True
                    timing.setdefault("first", time.monotonic())
                    timing["audio"] = timing.get("audio", 0) + len(pcm)
                    for i in range(0, len(pcm), chunk):
                        send("audio-chunk", fmt, pcm[i:i + chunk])
                    await writer.drain()
            except Exception as err:  # a failed sentence must not hang Home Assistant
                log.warning("tiny-voca could not speak %r: %s", text[:60], err)

        def begin(text=""):
            timing.clear()
            timing.update(start=time.monotonic(), chars=len(text), rate=tinyvoca.RATE * 2)
            self.requests += 1

        async def end(stopped):
            nonlocal started
            if not started:
                send("audio-start", fmt)
            send("audio-stop")
            if stopped:
                send("synthesize-stopped")
            await writer.drain()
            started = False
            self._record(timing, "Home Assistant")

        ev = first
        while ev is not None:
            header, data, _ = ev
            kind, obj = header.get("type"), event_data(header, data)
            if kind == "synthesize-start":
                streaming, buffer = True, ""
                begin()
            elif kind == "synthesize-chunk" and streaming:
                text = obj.get("text", "")
                timing["chars"] = timing.get("chars", 0) + len(text)
                done, buffer = tinyvoca.take_sentences(buffer + text)
                for sentence in done:
                    await say(sentence)
            elif kind == "synthesize-stop" and streaming:
                if buffer.strip():
                    await say(buffer)
                buffer, streaming = "", False
                await end(stopped=True)
            elif kind == "synthesize" and not streaming:
                begin(obj.get("text", ""))
                await say(obj.get("text", ""))
                await end(stopped=False)
            ev = await read_event(reader)

    def _record(self, timing, source):
        now = time.monotonic()
        rate = timing.get("rate") or 48000
        self.last = {"source": source, "chars": timing.get("chars", 0), "time": time.time(),
                     "first_audio_s": round(timing["first"] - timing["start"], 2) if timing.get("first") else None,
                     "total_s": round(now - timing["start"], 2),
                     "audio_s": round(timing.get("audio", 0) / rate, 2)}
        timing.clear()

    # ------------------------------------------------------------ HTTP API
    def register(self, router):
        router.add_get("/api/voice", self.api_get)
        router.add_post("/api/voice", self.api_set)
        router.add_post("/api/voice/preview", self.api_preview)
        router.add_get("/api/voice/logs", self.api_logs)
        router.add_post("/api/voice/reload", self.api_reload)
        self.recorder.register(router)

    async def api_get(self, request):
        return web.json_response(self.status())

    async def api_set(self, request):
        settings = await self.update(await request.json())
        return web.json_response({"ok": True, "settings": settings})

    async def api_reload(self, request):
        """Restart the server so voice files added to the voice folder are loaded."""
        await self.start()
        return web.json_response({"ok": True})

    async def api_logs(self, request):
        return web.Response(text="\n".join(self.logs))

    async def api_preview(self, request):
        """Speak a test sentence in a voice (the chosen one by default); MP3 back from Phonon (streamed), WAV from
        tiny-voca."""
        body = await request.json()
        text = str(body.get("text") or "Hello! I'm your Potato Assist voice.")[:600]
        voice = body.get("voice") or self.voice_in_use()
        started = time.monotonic()
        if tinyvoca.is_voice(voice):
            pcm, first = b"", None
            try:
                async for piece in self.tiny.speak(text, voice, self.tiny_speed(), self.settings["threads"]):
                    first = first or time.monotonic()
                    pcm += piece
            except Exception as err:
                return web.json_response({"error": str(err)[:400]}, status=503)
            self.last = {"source": "preview", "chars": len(text), "time": time.time(),
                         "first_audio_s": round(first - started, 2) if first else None,
                         "total_s": round(time.monotonic() - started, 2), "audio_s": round(len(pcm) / 2 / tinyvoca.RATE, 2)}
            return web.Response(body=tinyvoca.wav_bytes(pcm), headers={"Content-Type": "audio/wav", "Cache-Control": "no-store"})
        if self.state != "ready":
            return web.json_response({"error": f"voice not ready ({self.state})"}, status=503)
        session = request.app["client"]
        body = {"model": "tts-1", "input": text, "voice": voice, "response_format": "mp3"}
        for _ in range(40):  # a slot frees a moment after the previous generation; wait up to ~10 s for one
            up = await session.post(self.http("/v1/audio/speech"), json=body)
            if up.status != 429:
                break
            up.release()
            await asyncio.sleep(0.25)
        async with up:
            if up.status != 200:
                return web.json_response({"error": (await up.text())[:400]}, status=up.status)
            resp = web.StreamResponse(headers={"Content-Type": "audio/mpeg", "Cache-Control": "no-store"})
            await resp.prepare(request)
            first = None
            async for chunk in up.content.iter_any():
                if first is None:
                    first = time.monotonic()
                await resp.write(chunk)
            await resp.write_eof()
        self.last = {"source": "preview", "chars": len(text), "time": time.time(),
                     "first_audio_s": round(first - started, 2) if first else None,
                     "total_s": round(time.monotonic() - started, 2), "audio_s": None}
        return resp
