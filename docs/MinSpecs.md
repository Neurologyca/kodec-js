# Kodec.js — Client Minimum Specifications

These are the minimum specs for the **browser-side capture only** — the machine running `Kodec.js` in the browser. Server, model inference, and data processing requirements are separate.

---

## Browser (Hard Requirement)

**Chrome/Edge 94+, or Safari 16.4+ / iOS 16.4+.** Firefox is **untested**: it has `requestVideoFrameCallback` since Firefox 132, so the `rvfc` route should apply, but Kodec has never been run there.

Kodec.js needs a per-frame capture API and picks whichever the browser provides:

| Route | API | Browsers |
|---|---|---|
| `mstp` | `MediaStreamTrackProcessor` | Chrome/Edge 94+, Chrome for Android |
| `rvfc` | `HTMLVideoElement.requestVideoFrameCallback` | Safari 16.4+ / iOS 16.4+, Chrome 83+ |

WebKit **does** implement `MediaStreamTrackProcessor` (Safari 18 / iOS 18), but per spec it is `Exposed=DedicatedWorker` — it is absent from the main thread, so on Apple platforms the `rvfc` route is the one that applies. Chrome is the outlier here: it exposes the interface on `Window`, which is flagged as a partial implementation in browser-compat data.

Selection is automatic. `new Kodec('', { skipWs: true, capture: 'rvfc' })` forces a route, which is useful for testing the Safari path on a desktop Chromium. If neither API exists the constructor's `start()` rejects with a message naming both.

**On Safari and every iOS browser, transcription runs onnxruntime's plain WASM build**, even where the
engine reports JSPI: that path is not yet verified there, so Kodec holds it back.
`capabilities().transcription` reports it as `jspiHeldBack: true` with `jspiHeldBackBecause: 'webkit'`.

**iOS caveat — audio only:** WebKit does not implement the `autoGainControl` constraint, so automatic gain control cannot be turned off on iPhone/iPad. Video, landmarks and rPPG are unaffected, but audio features that depend on absolute intensity (energy, shimmer) are degraded on iOS.

---

## Hardware Minimums

### CPU
**Intel Core i5 8th gen / AMD Ryzen 5 3000 series or newer**

The GPU delegate offloads the MediaPipe models you enable (by default only the face; hands and pose are optional) to the GPU, so the CPU handles: frame scheduling at 30fps, AudioWorklet DSP (2048-point FFT, mel filterbank, MFCC, pitch, formants), binary frame packing (10,240 bytes/frame with CRC32), and adaptive gamma correction.

Older or very low-power CPUs (e.g., Celeron, early Atom) will struggle with the AudioWorklet DSP at 30fps.

### GPU
**Integrated graphics with WebGL 2.0 support — and it is not optional in practice**

MediaPipe's GPU delegate uses WebGL — Intel UHD 620/630 or newer, AMD integrated graphics (Vega or newer), and Apple M-series integrated graphics are all enough.

The delegate is where the frame rate lives. Indicatively, from a single run on a recent laptop with
an integrated GPU at 640×480, with all three models detecting on 100% of frames:

| Delegate | ms/frame | fps | face | hands | pose |
|---|---|---|---|---|---|
| CPU | 137.4 | 7.2 | 27.9 | 48.6 | 60.9 |
| **GPU** | **36.7** | **26.9** | 13.7 | 10.1 | 12.9 |

**On the CPU delegate, do not expect the codec to reach 30 fps with three models on any hardware.** Kodec therefore defaults to `delegate: 'auto'` (GPU,
falling back to CPU only if the models cannot be created, and emitting a
`mediapipe-gpu-unavailable` error when it does). Read `kodec.delegate` to know which one a
session actually got: with **three models** a fallback to CPU costs roughly 4× the frame time, and
that is otherwise invisible.

⚠️ That 4× is for three models. With the 2.0.0 default —**face only**— the delegate is much less
decisive and the direction is not settled: on some phones CPU and GPU land within a couple of fps of
each other, and on others either can come out ahead between sessions. Do not quote the 4× for a
face-only session.

Swapping `pose_landmarker_full` for `pose_landmarker_lite` is **not** worth it on the GPU
delegate — it saves about 0.8 ms/frame. It only matters on the CPU delegate.

Dedicated GPU is not required but improves headroom significantly.

### RAM
**8 GB minimum, 16 GB recommended**

The models you enable load into browser memory at init (only the face by default):
- `face_landmarker.task` (float16) — ~3.5 MB
- `hand_landmarker.task` (float16) — ~8.8 MB
- `pose_landmarker_full.task` (float16) — ~29 MB
- MediaPipe WASM runtime — ~25 MB

Total footprint is modest, but browsers are hungry and 8 GB is tight with other tabs open. 16 GB is comfortable.

### Camera
**Any 720p webcam; a microphone for the audio features**

`getUserMedia` requests video + audio. The audio track feeds the AudioWorklet for the acoustic features; without one Kodec emits `error` with `code: 'no-audio-track'` and the session continues with video only. 720p is fine; the rPPG ROI and landmark quality improve at 1080p but the difference is small for landmark detection.

### Storage
**None required** — the browser caches MediaPipe assets after first load; no local files required.
Transcription keeps ~145 MB of speech weights and the onnxruntime binary in the browser's Cache
Storage (`transformers-cache`), and `Kodec.prepare({ level: 'cache' })` can fill it before a session.
When Kodec prefetches speech (not on Safari or iOS, and only in the conditions the reference README
lists), it checks `navigator.storage.estimate()` first and does not prefetch when it would not fit.

---

## Network

**Internet required on first load** — the MediaPipe WASM runtime and the model files you enable are pulled from CDN (jsDelivr + Google Storage: ~29 MB with the default face-only model, ~66 MB with all three) and cached by the browser. Transcription adds ~145 MB of speech weights. Subsequent sessions load from cache.

At runtime Kodec sends nothing to your backend: it emits events, and what you forward is up to you.

---

## Content Security Policy

Kodec fetches code and model weights at runtime, so a strict CSP will block it silently — the
symptom is a codec that never reaches `ready` with a console error that does not obviously point
here. These are the directives it needs.

🔴 **`blob:` must be in `script-src`, not only in `worker-src`.** `AudioWorklet.addModule()` is
governed by **`script-src`**, so a policy with `blob:` only in `worker-src` blocks the audio
worklet — and with it every audio feature: energy, pitch, jitter, shimmer, HNR and the VAD. Nothing
else reports it. `blob:` in `worker-src`, on the other hand, is **not needed** for the inference
worker in Chromium. The policies below take both into account.

**Defaults (everything from CDNs):**

```
script-src  'self' 'wasm-unsafe-eval' blob: https://cdn.jsdelivr.net;
worker-src  'self' blob:;
connect-src 'self' https://cdn.jsdelivr.net https://storage.googleapis.com https://huggingface.co https://*.hf.co;
```

**Everything self-hosted** — point `visionUrl`, `wasmUrl`, the model URLs, `transformersUrl`,
`modelHost`, `wasmPaths` and — ⚠️ **easy to miss** — `sileroVad.url` at your own origin, and it
collapses to the policy below. The transcription ones (`transformersUrl`, `modelHost`, `wasmPaths`,
`sileroVad.url`) are handed to a Worker started from a `blob:` URL, where a path like
`/vendor/x.js` would not resolve, so Kodec resolves relative URLs against the page before handing
them over. ⚠️ Before 5.0.0 it did not: pass absolute URLs to an earlier version, or the Worker fails
and transcription falls back to the main thread.

> ⚠️ `sileroVad.url` is the one most often forgotten. With everything else self-hosted and `sileroVad`
> enabled, that 2.2 MB `.onnx` still goes out to the CDN — or, with `connect-src 'self'`, the fetch
> is blocked and Silero degrades with a warning, which is fail-safe but not what you asked for.

```
script-src  'self' 'wasm-unsafe-eval' blob:;
worker-src  'self' blob:;
connect-src 'self';
```

⚠️ **Self-hosting onnxruntime with a `wasmPaths` prefix: serve under it the build Kodec uses —
`ort-wasm-simd-threaded.jspi.{mjs,wasm}` for WebGPU with JSPI, and `ort-wasm-simd-threaded.{mjs,wasm}`
for WASM and on Safari and iOS. The `.asyncify` pair alone is not enough.** Kodec turns the prefix
into that pair and checks both files before loading; if one answers 404 or 410, transcription fails
with `code: 'stt-runtime-missing'` and an error message that names the missing file.

Why each one:

| Directive | Needed by |
|---|---|
| `'wasm-unsafe-eval'` | MediaPipe and onnxruntime-web instantiate WebAssembly. `'unsafe-eval'` is **not** required — the narrower token is enough, and Safari has supported it since 16 |
| **`blob:` in `script-src`** | **The audio worklet — the one most often missing.** `AUDIO_WORKLET_SRC` is inlined and loaded via `addModule()` from a Blob URL, and `addModule()` is governed by `script-src` — in Chromium, with `blob:` only in `worker-src` it fails with *«Unable to load a worklet's module.»*, and moving `blob:` to `script-src` fixes it. Without this you lose **every audio feature** and the VAD, silently |
| `blob:` in `worker-src` | Kodec's own inference worker (`STT_WORKER_SRC`, created from a Blob URL in `KodecTranscriber.init()`). ⚠️ **In Chromium it is not needed** — the worker starts even with `blob:` in no directive at all, because the Blob URL inherits the document's origin and `'self'` matches it. It stays here because that inheritance is exactly where engines have historically differed and it is **not** verified on WebKit or Firefox; granting it costs nothing. **Not** for onnxruntime's own worker (`proxy: true`, off by default): that path fails to initialise (`no available backend found`), so it never reaches the point of needing `blob:` |
| `connect-src` | Model weights and `.wasm` binaries are fetched, not scripted |

**If transcription runs on the main thread and you don't know why**, check this first. Kodec reports a
CSP-blocked worker separately from every other failure — `transcriptionStats.workerBlockedByCsp` —
precisely because it is the only cause an integrator fixes with one line instead of another device.

⚠️ **`https://*.hf.co` is not optional.** Weight downloads from the Hugging Face hub answer with
a 302 to a CDN host under `hf.co`, and CSP validates **every hop of a redirect chain** — listing
only `huggingface.co` blocks the download, producing exactly the symptom this section warns
about: a codec that never reaches `ready`.

**Do not enable cross-origin isolation** (COOP/COEP) to get WASM threads: `crossOriginIsolated`
applies to the whole page and would break every cross-origin resource on it, MediaPipe included.

> **Note for privacy-sensitive deployments.** Kodec sends no images or raw audio, but with
> the defaults every session still fetches model weights from third-party hosts, which reveals an
> IP address and a usage pattern. Self-hosting the weights closes that; the options above exist
> for exactly this.

---

## What to expect on each device

> ⚠️ **Indicative, not a guarantee.** Frames per second of the whole codec with a live camera at
> 640×480 on the GPU delegate (the default), by device class. Each figure is either the median
> interval between frames over a ~40 s run, or the mean over 10 s after warm-up. The spread within
> one device is large — temperature, load, lighting — and one device can land well outside its
> class, so read the range, not one end of it. The median is blind to stalls. Kodec caps at 30 fps.

**Face only** (the default since 2.0.0):

| Device class | fps |
|---|---|
| Recent laptop with an integrated GPU (Chrome/Edge) | 29 – 30 |
| Recent phone on iOS (Safari) | 26 – 30 |
| Recent upper-range Android phone (Chrome) | 24 – 28 |
| Older or mid-range Android phone (Chrome) | 8 – 22 |

⚠️ The bottom of the last class sits on the pulse floor (~8 fps), and a single phone of a fast class
can run far below its class — a recent iOS phone has delivered under 7 fps, for a reason not yet
known. Do not assume the class: read the rate at run time (below).

**With more models loaded:**

| Device class | face + hands | all three |
|---|---|---|
| Recent upper-range Android phone | 15 – 18 | 10 – 11 |
| Older or mid-range Android phone | 5 – 9 | 0 – 7.6 (it can reach 0 fps, with no face detected) |

**This is why hands and body ship off.** A pulse estimate needs on the order of 8 fps sustained, and
on a mid-range phone the extra models take the codec below it. It is not that they do not work on
mobile: if you know your device fleet, turn them on —
`new Kodec('', { skipWs: true, models: { hands: true, body: true } })`. Switching the body model off
also skips a **~29 MB** download (`pose_landmarker_full.task`), which matters on a first mobile load.

Below the pulse floor a device still produces face, blendshapes, head pose, audio and rPPG correctly —
only a pulse estimate computed from them degrades, and silently. What predicts a device's place in
these tables is **not** its year or its price: it is how well MediaPipe's WebGL delegate performs on
its GPU, which the spec sheet does not show.

**Sessions get slower as a phone heats up.** On a mid-range phone, repeating the same configuration
within one session can give as little as half the initial rate. Treat a long session on a mid-range
phone as degraded, not stable.

**Read `kodec.captureQuality` in production rather than guessing from the model name.** It carries
the rate the codec is actually delivering on that device, at that moment, the delegate it got and the
frames it dropped — and from wire version 5 the same travels in every frame. The first ~5 s after
`start()` are not representative: MediaPipe is still warming up.

For laptops, a 2019–2020 mid-range machine with integrated graphics is a reasonable rule of thumb —
an estimate, not a measurement. Below the RAM minimum above or with a pre-2018 CPU, expect dropped
frames and audio-worklet overruns.

### Transcription costs frame rate

Local transcription competes with the video for the device. Kodec measures that cost during the
session and switches transcription off when it would degrade the video (`transcription-refused`),
and it refuses up front on devices where it has learned it cannot keep up. Without WebGPU the
inference is much slower, and where it has to run on the main thread it freezes capture for its
whole duration. Sessions that need a sustained frame rate on a weak device should leave
`enableLocalTranscription()` off.
