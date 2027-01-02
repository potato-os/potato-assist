# Changelog

## 0.5.7

- Voice devices no longer stop working after a reboot. When Home Assistant asked before the Whisper app had started, Potato Assist
  offered only its voice, and Home Assistant then had no speech to text ("No speech-to-text provider for: stt.potato_assist") until
  its Wyoming entry was reloaded. Now the app remembers what Whisper offers and says so while Whisper is still starting.
- Speech to text is also offered when the voice is turned off in the app or could not start.

## 0.5.6

- The files of `lfm3-1.7b-home-assistant-ternary` are public on Hugging Face now, so the app downloads all three versions itself.
- `lfm3-1.7b-home-assistant-ternary-v0.2` uses the published v0.2 files: the same weights as the test files before, under another name.
- llama.cpp's build no longer downloads a web page that the app does not use (as in the published 0.2.0).
- Updating from 0.2.0: Home Assistant's Ollama agent still asks for `lfm3-1.7b-home-assistant`, and the app switches back to it on each
  request. To use the new default, choose `lfm3-1.7b-home-assistant-ternary` in the agent's settings.

## 0.5.5

- Voice devices: "turn off the light in two and a half minutes" is no longer turned into a timer that only rings. When the model starts
  a timer for something that should be switched, the app sends the delayed command instead, or asks for a time or a name.
- Timers get the length you said: "a ninety second timer" is no longer one minute. Without a length you are asked for one.
- Reminders with a length of time ("remind me to call mum in an hour") may start a timer of that length. "Tomorrow morning" and "at
  seven" do not.
- "In one minute thirty" is read as 90 seconds.

## 0.5.4

- `lfm3-1.7b-home-assistant-ternary` is now v0.3: better with devices called by a loose name and with colours when a light script is
  also there, at the same size and speed. The app's checks of its commands did not change. v0.2 stays available as
  `lfm3-1.7b-home-assistant-ternary-v0.2`, v0.1 as before.

## 0.5.3

- "Turn it off later" or "in a while": the model used to make up a time. Now you are asked when, and can answer "in ten minutes".
- "Turn it off at seven" no longer turns it off at once. Commands can only wait for a length of time, so you are asked for one.
- "Remind me to ..." is no longer queued as if it were a command for a device.
- Aliases from Home Assistant work: when the model sends a device's name together with its aliases, only the name is passed on.
- When the model uses a name that no device has, you are asked which one you mean.

## 0.5.2

- `lfm3-1.7b-home-assistant-ternary` is now v0.2: delayed commands, script modes and colours work far more often, at the same
  size and speed. v0.1 stays available as `lfm3-1.7b-home-assistant-ternary-v0.1`.
- Delayed commands: "in half an hour", "in one and a half hours" or "in an hour and twenty minutes" are turned into plain minutes
  before the model reads them, and the time in the model's command is checked against what you said and corrected if it differs.
  English only.
- A delayed command without a time, or with a time of 0, is no longer sent. Home Assistant would run it at once. You are asked to
  say it again with a time instead.

## 0.5.1

- Pictures: the app now puts the picture before the question. With the question first, `lfm3-1.7b-home-assistant-ternary` found the
  right page but often read the wrong line of it. The app's own page did the same and is fixed too.

## 0.5.0

- New default model `lfm3-1.7b-home-assistant-ternary` v0.1 with images: the ternary version of `lfm3-1.7b-home-assistant`, half the
  size, made for the same Home Assistant prompt. It runs on the fast ternary engine from 0.3.1, which did not change.
- `lfm3-1.7b-home-assistant` stays available. If you had chosen a model yourself, it stays the loaded one: choose the new one in
  the app, and in Home Assistant's Ollama agent.
- Removed `lfm3-1.7b-potato-ternary`. It answered questions well but was unreliable at controlling devices. Its two files in
  `/share/potato-assist/models` are no longer used and can be deleted.

## 0.4.1

- `inkling-2-mini-potato-ternary` is faster, with the same answers: short questions are written at about 4.4 to 4.7 instead of
  4 tokens/s, a new text after a long article at 3.7 instead of 3.5, and loading takes 5 instead of 11 s. Home Assistant's
  questions, with their long prompt, take about as long as before.
  - The ternary weights are packed in a new way, at the same size, that unpacks with table lookups.
  - The output layer works in two steps: a ternary copy (96 MB, made in under a second at the start) finds the candidates
    and the real weights score them. When the choice is wide open, the whole layer is used as before.
  - The engine no longer reads the whole file at the start, more than fits into the RAM. It reads the experts that are used most,
    whole, as the last step of loading.
  - Layers that only look back 1024 tokens no longer store 8192, and the saved Home Assistant prompt is half the size.
- The model file has a new layout. A file prepared by 0.4.0 does not work with this version: the model is downloaded and
  prepared once more, and the old file is deleted then.

## 0.4.0

- New model `inkling-2-mini-potato-ternary` (Inkling 2 Mini Potato Ternary, a 26B mixture of experts, 6.6 GB) with
  images. The file stays on the SSD: the parts in use sit in free RAM, which Home Assistant gets back when it needs it,
  and rare experts are read as soon as the model chooses them. It needs an NVMe drive and the 8 GB Pi.
- The first start repacks its download once into the engine's fast weight layout (about 2 minutes, 14 GB free).
- It answers without thinking first unless thinking is on, and keeps the Home Assistant prompt as a saved state on the
  SSD, so after the first request that prompt is loaded in about a second instead of read for minutes.
- The engine for it is the one of the ternary LFM3, with one more patch (`0006`). That patch also fixes Inkling's tool
  calls: the model sometimes puts another name in the header of a call, and the right one only in the call itself.
- The chat page shows a model's thoughts apart from its answer.

## 0.3.1

- `lfm3-1.7b-potato-ternary` reads prompts a third faster (raw speed on a Pi 5: 74 to 99 tok/s, about the level of the
  default model) with bit-identical results. A Home Assistant question with one tool call went from 6.6 to 5.5 s. Only
  the engine of this model changed: an 8x4 multiplication kernel in assembly, tiles that fit the first level cache, and
  a faster Hadamard rotation.

## 0.3.0

- New model `lfm3-1.7b-potato-ternary` (LFM3-1.7B-Potato-Ternary v0.2) with images: a 0.5 GB ternary model that needs
  about 1 GB of RAM with images loaded, where the default model needs 2.6 GB. It writes twice as fast and answers
  questions well, but is unreliable at controlling devices, so the default model does not change.
- A new engine for it: ik_llama.cpp `4502d8e` with three patches: LFM3-VL images (ik PR #3036, not merged yet), a fix
  that applies the model's Hadamard rotations on LFM3, and faster prompt reading for its 2-bit weights. Bonsai 2 stays
  on the ik_llama.cpp version it was tested with.
- llama.cpp updated from `eb4e244` (October) to b13747. The LFM3 models now use flash attention and a q8_0 cache, which
  is the fastest setting there; in a check of 22 requests every action stayed the same and two refusals were reworded.
- The tool-loop guard also covers the new engine.

## 0.2.0

- Voice: Phonon 31m text to speech (Gradium's `ptts-openai-server` 0.7.0), served to Home Assistant over Wyoming on
  port 10200 and announced through the Supervisor, so Home Assistant offers to add it.
- A Voice tab in the app: 38 voices with samples, a test box, speaking rate, weight format, threads, and timings of
  the last reply. The voice is chosen in the app; Home Assistant sees one voice, "Potato Assist".
- Your own Phonon voice files in `/share/potato-assist/voices` are offered next to the stock voices.
- Two more voices from tiny-voca, a 4.5M-parameter model that is faster still.
- Speech to text through Potato Assist (passed to the Whisper app), with a wake-word clip recorder: while recording
  mode is on, each phrase said after the wake word is saved and the speaker says the count. Clips can be played,
  deleted and downloaded as a ZIP from the Voice tab.
- The image can be built again: llama.cpp's build no longer downloads a web page that the app does not use.

## 0.1.0

- First release.
- Default model `lfm3-1.7b-home-assistant` v0.1, fine-tuned for Home Assistant. Also included: LFM3-VL 2B,
  Bonsai 2 2B and Millie 1.1.
- Ollama-compatible API for Home Assistant's Ollama integration, an OpenAI-compatible `/v1`, a chat UI with vision,
  and Pi 5 telemetry (temperature, throttling, clock, power).
