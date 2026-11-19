# What leaves the device, and what does not

Kodec captures camera and microphone. This document states **exactly** what leaves the browser in
each mode, so that you can answer your data protection officer without reading the code.

Everything below can be verified in `kodec.js`: the place in the code is given in each case.

---

## First, because it shapes everything else

**Facial landmarks are derived biometric data.** Kodec does not send images, but it does send
**478 3D points of a face's geometry** and 52 expression coefficients, thirty times per second.
Under the European GDPR that is personal data, and if it is used to identify someone it falls under
Article 9 (special categories). In Illinois, Texas or Washington, BIPA and its equivalents have their
own definitions that may reach it.

Not being a photograph **does not take it out of scope**. Plan consent, legal basis and retention as
you would for any biometric data. This document tells you what is transmitted; what you may do with
it depends on your jurisdiction and your use case.

---

## The two modes, in order of what they expose

Kodec has no mode that transmits raw audio: neither the waveform nor PCM samples leave the device
in any configuration.

### 1. KPN over WebSocket — only if you turn it on

By default (`skipWs: true`, since 5.0.0) Kodec opens no connection and transmits nothing by itself:
it emits events inside the page (see the summary). What follows describes what leaves if the
integrator opens the WebSocket with `skipWs: false` and an endpoint.

**What leaves:** a 10,240-byte binary frame per video frame (~2.46 Mbit/s at 30 fps) with:

| Block | Contents |
|---|---|
| Face | 478 3D landmarks, 52 blendshapes (MediaPipe order), head pose (pitch, yaw, roll, in radians) |
| rPPG | 6 green-channel scalars (forehead, cheeks, nose, chin) — the cardiac signal |
| Audio | mel, MFCC, deltas, pitch, formants, jitter, shimmer, HNR, energy, VAD |
| Hands and body | only if you turn them on; off by default |
| Status | delegate, capture route, measured rate, audio quality, which models ran |

**What does not leave:** not one pixel of video, not one audio sample. The video frame is processed
in an `OffscreenCanvas` and discarded; audio goes through the `AudioWorklet` and only the
coefficients leave.

⚠️ **The audio features are not text, but they describe the voice.** Pitch, formants, jitter and
shimmer are characteristics of a specific person's voice.

🔴 **An earlier version of this document said «they do not allow what was said to be
reconstructed». That was an overclaim and is withdrawn.** The frame's audio block does not carry
scalars only: it carries an **80-band log-mel spectrogram between 80 and 7,600 Hz**, computed over
contiguous blocks of 2,048 samples —about 23 per second at 48 kHz— plus f0, three formants, energy
and 40 MFCCs with their deltas (`kodec.js`, `_extract()` in the AudioWorklet).

An 80-band log-mel is exactly the representation that speech-synthesis vocoders invert back to
audible audio, and f0 plus F1/F2/F3 plus energy is the stream of a classic formant vocoder. With
43 ms blocks and no overlap the quality of a reconstruction would be poor, but **it cannot be ruled
out that part of the content would be intelligible**. The honest statement:

> The frame **does not transmit the waveform**, so there is no recording to play back. But it
> transmits a spectrogram of the voice detailed enough that **a partial reconstruction of the
> content cannot be ruled out**. Treat it as voice data, not as an aggregate metric.

If your processing needs to maintain that the content is unrecoverable, there are two routes and
both are your decision: do not turn on the audio block, or ask us for a degraded variant (fewer
bands, a larger hop between blocks, no deltas). With today's configuration, that claim does not
hold.

### 2. Local transcription — no audio leaves

`enableLocalTranscription()` runs Whisper **in the browser**. The audio is not transmitted
anywhere; what leaves is the text, in the `transcript` event, for you to decide what to do with
it. It is the option to choose if you need words and do not want to move voice.

**If the optional WebSocket is also open** (`skipWs: false` with an endpoint), each transcribed
utterance is also sent over it, as a JSON message with the text and its metadata (speech timings,
language, model confidence), at the same time as the event is emitted (`kodec.js`, the
transcript's `#ws.send(JSON.stringify(msg))`). With `skipWs: true` nothing is sent.

It has a compute cost. Inference runs in a dedicated Worker and does not block the main thread;
only on the fallback path, when the worker cannot start (`transcriptionStats.usesWorker:
false`), does it run on the main thread and block it while it lasts, which freezes the video.

---

## What leaves even if you do not ask: third-party downloads

**With the default configuration, every session downloads model weights from servers that are not
yours.** That reveals the user's IP address and a usage pattern to those third parties, even though
no captured data reaches them.

| What is downloaded | From where, by default |
|---|---|
| MediaPipe's WASM runtime and the `.task` files | `cdn.jsdelivr.net` and `storage.googleapis.com` |
| transformers.js (only with transcription) | `cdn.jsdelivr.net` |
| onnxruntime-web binaries (only with transcription) | `cdn.jsdelivr.net` (`onnxruntime-web`); redirected with `wasmPaths` |
| Whisper weights (only with transcription) | `huggingface.co` → redirects to `*.hf.co` |
| Silero VAD model, `silero_vad_v5.onnx` (only with the `sileroVad` option) | `cdn.jsdelivr.net` (`@ricky0123/vad-web@0.0.30`); redirected with `sileroVad.url` |

**It can be closed off completely.** Point `visionUrl`, `wasmUrl`, the model URLs,
`transformersUrl`, `modelHost` and `wasmPaths` at your own origin and the CSP reduces to `'self'`.
The recipe is in `MinSpecs.md`, section *Content Security Policy*.

For a privacy-sensitive deployment this is not optional: it is the difference between «audio does
not leave» and «nothing leaves».

⚠️ **These downloads can happen before there is a session.** `Kodec.prepare()` loads the models
without camera or microphone, and with `level: 'cache'` it only fills the browser's caches (the
HTTP cache for the face, `transformers-cache` for speech). It captures nothing, but it does make
those requests to third parties and writes to the device: if your privacy notice makes them
conditional on the person starting, call `prepare()` after that moment, not on page load.

---

## Two limits worth knowing before promising anything

### The transport is not encrypted for you

Kodec opens the WebSocket you give it. If you give it plain `ws://`, the features and the
transcribed text travel unencrypted. The codec warns (`insecure-transport`) when the endpoint is
neither `wss://` nor localhost, but **it cannot prevent it**. In production, `wss://`.

### `audio_quality.trust` does not cover the whole path

Kodec asks for automatic gain control to be disabled and declares in every frame whether it
succeeded. But that only sees **the browser layer**: it does not detect the AGC of Bluetooth
headphones, Windows microphone enhancements or macOS/iOS Voice Isolation.

On iOS it is simply `unknown`, because WebKit does not implement that constraint. **`unknown` is not
«off»** — it is «not known», and that is why the field has three states and not two.

---

## Four options load CODE, and you should know which

This document and `MinSpecs.md` recommend redirecting several URLs to your own origin —it is the
right thing to do to close the metadata leak to the CDNs— and you should know that **four of them
run code with your page's privileges**:

| option | what it loads | privilege |
|---|---|---|
| `visionUrl` | the MediaPipe module | **code, on the main thread** |
| `wasmUrl` | MediaPipe's WASM runtime and its `.js` loader | **code, on the main thread** |
| `transformersUrl` | transformers.js | **code**: in the worker, and on the main thread if the worker does not start — which is a normal path |
| `wasmPaths` | the onnxruntime binaries… and their `.mjs` glue | **code**, inside the worker |
| `modelHost`, `faceModel`/`handModel`/`poseModel`, `sileroVad.url` | model weights | data: smaller surface |
| ⚠️ **`sileroVad.url` is easy to forget** | Silero's `.onnx` (2.2 MB) | include it in the self-hosting recipe of `MinSpecs.md`: with everything else at your origin and `sileroVad` on, that download **does** go out to the CDN |
| `endpoint` | — | whoever controls it receives the whole stream **and the session token** |

**Pin them in your build.** Never take them from a query string, from an editable remote
configuration or from anything you do not control: whoever decides those URLs decides what code
runs on your page. It is not a flaw of the package —it is what being able to self-host means— but
it deserved to be written down.

---

## Retention: not Kodec's business

**Nothing captured is stored.** Once a frame has been transmitted, the codec forgets it: there is
no session buffer, no queue on disk, no backup copy of the landmarks or the audio.

⚠️ **But «Kodec stores nothing» was false as it stood, and is corrected.** There are four things
that do remain on the device, none with data about the person, and all four are declared here
because writing to the device must be declared even when it is strictly necessary:

| what | where | what it contains | how it is deleted |
|---|---|---|---|
| The memory-ladder record | `localStorage`, key `kodec.stt.v4` | Only facts about the **device**: whether a configuration killed its tab and with which binary, the worst stall and the worst latency measured, the browser's major version, and timestamps of when loading the model was attempted. **No text, no speech timings, no person identifiers** | `forgetMemoryLimit()` deletes the whole key |
| The tab identifier | `sessionStorage`, key `kodec.stt.tab` | A random identifier (UUID) of **this tab**, so that two tabs of the same application do not overwrite each other's record of the previous row. It is written the first time the memory ladder is used. **No data about the person or the device** | It disappears when the tab is closed (it survives a reload). `forgetMemoryLimit()` does **not** touch it |
| The speech model's weights and the inference runtime | The browser's Cache Storage, cache `transformers-cache`. transformers.js writes it when loading and, when it prefetches (never on Safari/iOS), **so does Kodec**, which downloads the files there before loading them | ~145 MB of Whisper weights, and onnxruntime-web's `.wasm` and `.mjs`. It is not personal data, but **it reveals that this origin used, or prepared, transcription** | The browser, or the user clearing site data. `forgetMemoryLimit()` does **not** touch it |
| The session's accumulated transcript | **memory**, not disk | The literal text and its speech timings, so that the integrator can compose its submission when the session closes. **It survives `stop()` on purpose**, because that is where it is requested | `forgetSessionSpeech()`, or `sessionSpeech({ consume: true })`, which returns it and releases it |

🔴 **The last one, the accumulated transcript, is the one to look at twice.** Keeping it is deliberate —the closing submission
is composed after the session is closed— but it is the literal content of what someone said, and
until 2.1 there was no public way to release it: it stayed readable until the next `start()` or
until the garbage collector ran. **If your policy has a retention period, call
`forgetSessionSpeech()` once you have composed your submission.** We do not do it automatically
because we do not know when you are done with it.

Everything to do with retention, deletion and access happens **in your backend**, with whatever
you decide to keep. If your policy is «we do not persist biometrics», you can comply with it:
nothing on the client forces you to write.

---

## Summary for the record of processing

| Mode | What is transmitted | Does it reconstruct the person? |
|---|---|---|
| **Events** (default) | Nothing leaves through Kodec: it emits events in the page, and what leaves is whatever the integrator sends from them | Depends on what the integrator sends |
| **KPN over WebSocket** (only with `skipWs: false`) | Facial geometry, expression, cardiac signal and an **80-band log-mel spectrogram** of the voice | It does not reconstruct the image. **For the voice, a partial reconstruction of the content cannot be ruled out** — see the frame section. And it is derived biometric data |
| **Local transcription** | Text, not audio — through the `transcript` event and, if the optional WebSocket is open, through it as well | Depends on what is said. The text **accumulates in memory** and survives `stop()`: see Retention |

In every mode: **no image or raw audio ever leaves the device.** And the KPN frame's spectrogram
**needs the WebSocket**, which the events path (`skipWs: true`, the default) does not open. On that
path Kodec transmits nothing by itself: it emits events inside the page —`landmarks` (landmarks,
blendshapes and their `meta` block), `packet` (head pose, an **rPPG pulse signal from the face's
green channel**, global and per region, and scalar audio features) and, with transcription,
`transcript`— and what leaves the device is whatever the integrator decides to send from them.

⚠️ **A correction to this very document**, noted here because a record of processing made with the
previous version would under-classify the data: it said the frame «does not allow what was said
to be reconstructed» —see why that does not hold.

---

> This document describes the client's technical behaviour, verifiable in the code. **It is not
> legal advice** and does not replace the impact assessment your organisation may need: how this
> data is classified and the applicable legal basis depend on your jurisdiction, on what you use
> it for and on whom you capture it from.
