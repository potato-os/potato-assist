# Potato Assist

Potato Assist runs a small language model and a voice on your Raspberry Pi 5, next to Home Assistant. The model
connects to Assist through Home Assistant's built-in **Ollama** integration, and the voice (Phonon text to speech)
through the **Wyoming** integration. Nothing leaves your network except the one-time model downloads from Hugging
Face.

## Requirements

- Raspberry Pi 5 running Home Assistant OS. The engines are built for the Pi 5's CPU (Cortex-A76), not for a Pi 4.
- Tested on the 8 GB Pi 5. The default model uses about 1 GB of RAM, the other 2B models about 2.5 GB.
- About 0.7 GB of free disk for the default model. Millie 1.1 needs 8.5 GB and an NVMe drive, Inkling 2 Mini 14 GB
  for its first start (7 GB afterwards) and an NVMe drive.

## Setup

1. Install and start the app. On first start it downloads the default model (about 0.7 GB). Open the app's web UI
   to follow the download and to chat with the model.
2. Copy the app's **Hostname** from its Info page (it looks like `xxxxxxxx-potato-assist`).
3. In Home Assistant, go to **Settings → Devices & services → Add integration → Ollama** and enter
   `http://<hostname>:8080` as the URL.
4. Add a conversation agent, pick the model `lfm3-1.7b-home-assistant-ternary`, and turn on **Assist** control.
5. In **Settings → Voice assistants**, select the agent for your assistant. Keep **Prefer handling commands locally**
   on: Home Assistant then handles simple commands instantly, and the model answers everything else.

## Models

| Model | Size | Notes |
|---|---|---|
| `lfm3-1.7b-home-assistant-ternary` (default) | 0.5 GB + 0.2 GB vision | Ternary, trained for Home Assistant. About 1 GB of RAM instead of 2.6 GB, writes twice as fast. The versions before are there as `...-v0.2` and `...-v0.1`. |
| `lfm3-1.7b-home-assistant` | 1.05 GB + 0.2 GB vision | Trained for Home Assistant, the default before 0.5.0. Better at pictures with text and at documents. |
| `lfm3-vl-2b` | 1.05 GB + 0.2 GB vision | Liquid AI's base model, general purpose. |
| `inkling-2-mini-potato-ternary` | 6.6 GB + 0.2 GB vision | 26B mixture of experts that stays on the SSD. Reads about 20 and writes about 3.7 to 4.7 tokens/s. |
| `bonsai-2-2b` | 0.55 GB + 0.36 GB vision | Ternary 2B, fastest at writing long answers. |
| `millie-1.1` | 8.3 GB + 0.3 GB vision | 35B mixture of experts that streams from disk. Slow (about 4.6 tokens/s), but knows the most. |

Switch models in the app's web UI. Only one model is loaded at a time. Models are stored in
`/share/potato-assist/models`.

Tips for good results with a small model:

- Expose only the entities you want Assist to control (**Settings → Voice assistants → Expose**). Fewer entities
  mean faster and more accurate answers.
- Put devices in areas. The model sees the home grouped by area.
- The first request after Home Assistant's prompt changes (new exposed entities, new instructions) takes about 30 s;
  later requests take a few seconds.

## Voice

Potato Assist also speaks: [Phonon 31m](https://huggingface.co/gradium/phonon-31m-en), Gradium's 31M-parameter
English text-to-speech model, runs about 3× faster than real time on a Pi 5 and starts speaking within a fraction
of a second. It downloads once (about 60 MB) into `/share/potato-assist/phonon` and uses about 0.25 GB of RAM.

1. After the app starts, Home Assistant shows a discovered **Potato Assist** (Wyoming Protocol) under
   **Settings → Devices & services**. Add it.
2. In **Settings → Voice assistants**, open your assistant and choose **Potato Assist** as the text-to-speech
   engine, with the voice **Potato Assist**.
3. Pick the actual voice in the app's **Voice** tab: there are 38 voices, each with a ▶ sample. The choice takes
   effect on the next reply, with no change in Home Assistant.

The Voice tab also sets the speaking rate, the weight format and the number of threads, and can turn the voice off.
Measured on a Pi 5: q8 on all cores is the fastest (0.32 s of work per second of speech, first audio after ~0.18 s);
on a single core, f32 is the fastest (0.42 s per second, first audio after ~0.28 s) and leaves three cores to the
model. Changing those restarts the voice, which takes a few seconds.

**Your own voices.** Phonon voices are small `.safetensors` files (about 250 KB). Put one in
`/share/potato-assist/voices` as `<name>.safetensors` and it appears in the Voice tab as `<name>`, marked as yours
(press **Load** if the app was already running). Make or use a voice only with the speaker's consent.

**tiny-voca.** The gallery also has the two voices of [tiny-voca](https://huggingface.co/n4ze3m/tiny-voca), a
separate 4.5M-parameter English model: **tiny-voca F2** (female) and **tiny-voca M2** (male), both American, with no
voice cloning. Choosing one downloads the model once (about 27 MB, from a pinned revision, each file checked against
its SHA-256) into `/share/potato-assist/tiny-voca`. It runs inside the app with ONNX Runtime and the dizione
phonemizer. Measured on a Pi 5 with one thread: about 0.06 s of work per second of speech, first audio after about
0.05 s. The speaking rate and thread count apply to it too; the weight format is Phonon's only.

## Recording wake-word clips by voice

To train your own wake word (for example with an openWakeWord trainer), you need recordings of yourself saying it,
ideally through the speaker that will listen for it. Potato Assist records them by voice:

1. In your voice assistant's pipeline, set **Speech-to-text** to **Potato Assist**. It passes everything to the
   Whisper app unchanged, so recognition is the same as before. If you installed Whisper after Potato Assist, reload
   Potato Assist once under **Settings > Devices & services > Wyoming Protocol**, so Home Assistant sees it.
2. Add an automation with conversation triggers on `wake word recording saved {n} of {t}` (and `finished`, `empty`)
   that answers with the count, so the speaker tells you how many you have.
3. In the Voice tab, set a **Clip name** (it names the files and the ZIP) and a **Target**, and turn on
   **Recording mode**.
4. Say your current wake word, then the phrase: "*wake word*, hey potato". Each phrase is saved and counted instead of
   answered. Repeat in different rooms, at different distances and in different moods.
5. Turn **Recording mode** off, then **Download all (ZIP)**. Each clip also shows what speech to text heard, to spot a
   bad take, and can be played or deleted.

While the mode is on, everything said to that speaker after the wake word is recorded, not answered. Clips are 16 kHz
mono WAV with the silence trimmed, kept in `/share/potato-assist/wakeword/<clip name>/`.

## Network ports

Home Assistant talks to the app over the internal network, so its ports are closed by default. Opening 8080 in the
app's **Network** settings makes the chat UI, an OpenAI-compatible API (`/v1`) and an Ollama-compatible API (`/api`)
available to your whole LAN **without a password**; opening 10200 does the same for the Wyoming voice.

## Troubleshooting

- **Logs:** the app's Log tab shows engine output and download progress. The voice has its own log, linked from
  the Voice tab.
- **Engine trace:** create an empty file `debug-engine` in `/share/potato-assist`. After the next model load, the
  engine log is written in full to `/share/potato-assist/engine-debug.log`.
- **Last request:** create an empty file `debug-ollama` in `/share/potato-assist`. Each request from Home Assistant
  is then saved to `/share/potato-assist/last-ollama-request.json`. It contains your home's exposed entities and
  states, so delete both files afterwards.

## Licenses

The app is Apache-2.0. The engines are llama.cpp, ik_llama.cpp and millie-runtime (all MIT). The voice server is
Gradium's `ptts-openai-server` (Apache-2.0 or MIT) and Phonon 31m is Apache-2.0. tiny-voca and its phonemizer,
dizione, are Apache-2.0; dizione's dictionary data comes from the CMU Pronouncing Dictionary (its license is
downloaded with the model, in `phonemizer/`). Each model has its own
license on its Hugging Face page; the LFM3 models use the LFM Open License v1.0, which limits commercial use to
companies with under US$10 million annual revenue.
