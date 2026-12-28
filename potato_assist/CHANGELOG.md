# Changelog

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
