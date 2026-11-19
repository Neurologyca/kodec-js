# Kodec

[Leer en español](README.es.md)

> **About this repository and package.** This is a **read-only mirror** of `@neurologyca/kodec`:
> each release is published here as it ships on npm, and pull requests are not accepted. Kodec is
> distributed under a **proprietary license** (see `LICENSE`): installing and using it requires an
> active Neurologyca **DevLab account**, on any plan, or a written agreement with Neurologyca.
> **`kodec.js` is a generated artifact**, built from Neurologyca's sources for publication; do not edit
> it. To report a problem, write to support@neurologyca.com; for security issues, see `SECURITY.md`.

Affective signal codec for the browser: it captures camera and microphone, extracts on the device
itself facial landmarks, blendshapes, head pose, a pulse signal (rPPG) and acoustic features, and
delivers them to you as **events**. Neither images nor raw audio leave Kodec.

```
npm install @neurologyca/kodec
```

A single ES module (`kodec.js`) with its types (`kodec.d.ts`): no build step and no dependencies.
Kodec sends nothing to your backend — you decide what you batch and where you send it.

---

## How it loads

**With a bundler** (Vite, webpack, Rollup, Next.js) the specifier resolves on its own:

```js
import { Kodec } from '@neurologyca/kodec';
```

`sideEffects: false` lets the bundler drop what you do not use: if you only call `capabilities()`,
the bundle can stay at a fraction of the file.

**Without a bundler**, straight in the browser, **one** import-map entry is enough:

```html
<script type="importmap">
{ "imports": { "@neurologyca/kodec": "/node_modules/@neurologyca/kodec/kodec.js" } }
</script>
<script type="module">
  import { Kodec, capabilities } from '@neurologyca/kodec';
</script>
```

`kodec.js` has no static imports, so nothing else is needed in the map. The server must return
`text/javascript` for the `.js`. Without a bundler and without an import map, the browser fails
with `Failed to resolve module specifier "@neurologyca/kodec"`: it does not mean you need a
bundler, it means the map is missing.

Serve the page over `https://` (or `http://localhost`): the camera does not work on `file://`.

---

## Minimal usage

```js
import { Kodec } from '@neurologyca/kodec';

const stream = await navigator.mediaDevices.getUserMedia({
  video: true,
  // All three `false`: gain control flattens intensity, and noise suppression and echo
  // cancellation contaminate jitter, shimmer and HNR. Kodec receives the track already created and
  // cannot reconfigure it; it can only measure it and warn. See docs/CAPTURE-SPEC.md.
  audio: { autoGainControl: false, noiseSuppression: false, echoCancellation: false },
});

const kodec = new Kodec('', { skipWs: true });   // no WebSocket: events only

kodec.addEventListener('landmarks', (e) => {
  // e.detail: { clientTsMs, landmarks: 478 × [x, y, z] ([] with no face),
  //             blendshapes: 52 in MediaPipe order (`_neutral` at 0) ([] with no face), meta }
  // Store `meta` alongside whatever you keep: it declares how to read the coordinates.
});

kodec.addEventListener('audio-quality', (e) => {
  // On iOS the browser does not allow gain control to be switched off: `trust` comes out `false`
  // even if you asked for it. Gate any absolute-intensity feature on this.
  if (!e.detail.trust) console.warn('audio processed by the browser: do not compare intensities');
});

await kodec.start(stream);
```

The full reference — API, options, every event, the integration guide and the KPN binary format —
is in the [reference README](docs/README.md) · [ES](docs/README.es.md). The detail of each signal,
in [SIGNALS](docs/SIGNALS.md) · [ES](docs/SIGNALS.es.md).

### Loading: no limit by default

**By default the model load has no limit**: `timeoutMs` is `null`, and `stallMs` (20 s) only
reports a stalled download, it does not end it. `start(stream, { signal, timeoutMs, stallMs })` and
`enableLocalTranscription({ …, signal, timeoutMs, stallMs })` bound it, and the `load-stage` event
says which stage it is at. As a starting point, 120 s for the face, 600 s for speech and 20 s of
stall; ⚠️ **they have not been validated on iOS**, and speech reports bytes and stall by default only
when Kodec prefetches it, which never happens on Safari/iOS (the conditions are in the reference).
`Kodec.prepare()` loads the models before the camera is opened, so that the session adopts them,
and `Kodec.cacheStatus()` says what is already downloaded, without network. All of it, in
[Loading](docs/README.md#loading-limits-stages-and-preparing-ahead) ·
[ES](docs/README.es.md#la-carga-límites-etapas-y-preparar-por-adelantado).

---

## What it downloads at run time, and how to self-host it

`npm install` brings none of this: Kodec downloads it **the first time it needs it**, from third
parties. Review it before deploying behind a Content Security Policy or on a closed network.

| When | Origin | What | To serve it yourself |
|---|---|---|---|
| Always, in `start()` | `cdn.jsdelivr.net` | `@mediapipe/tasks-vision@0.10.14` (module and `wasm/`) | `visionUrl`, `wasmUrl` |
| Always, in `start()` | `storage.googleapis.com` | `face_landmarker.task` | `faceModel` |
| Only with `models.hands` / `models.body` | `storage.googleapis.com` | `hand_landmarker.task` · `pose_landmarker_full.task` | `handModel`, `poseModel` |
| Only when transcribing | `cdn.jsdelivr.net` | `@huggingface/transformers@4.2.0` and `onnxruntime-web` | `transformers` (injected), `transformersUrl`, `wasmPaths` |
| Only when transcribing | `huggingface.co` | the speech model's weights (~145 MB) | `modelHost` |
| Only with `sileroVad` | `cdn.jsdelivr.net` | the Silero VAD model | `sileroVad: { url }` |

The models and the weights are static files: copying them to your domain and passing the option is
enough. The CSP you need (including `blob:` in `script-src`, without which audio does not start) is
in [MinSpecs](docs/MinSpecs.md).

Do not add `@huggingface/transformers` or `@mediapipe/tasks-vision` to your `package.json` unless
you use them yourself: Kodec does not read the installed package. If you transcribe and do not want
the CDN, serve the library yourself and pass its URL with
`enableLocalTranscription({ transformersUrl })`. Injecting the module with `{ transformers }`
without `transformersUrl` works, but takes inference out of the Worker: it runs on the main thread
and, in WASM, stops the video while it lasts.

⚠️ **If you self-host onnxruntime with a string `wasmPaths`, serve under that prefix the build Kodec
uses:** `ort-wasm-simd-threaded.jspi.{mjs,wasm}` for WebGPU with JSPI and
`ort-wasm-simd-threaded.{mjs,wasm}` for WASM and on Safari and iOS. Kodec converts the prefix into
that pair, and if either of the two is missing the load fails with `code: 'stt-runtime-missing'` and
the file name; hosting only the `.asyncify` pair is not enough.

---

## Browsers

| Browser | Status |
|---|---|
| Chrome / Edge 94+ (desktop and Android) | supported |
| Safari 16.4+ / iOS 16.4+ | supported. On iOS the microphone's gain control cannot be switched off: audio intensity features come out degraded, and `trust` declares it |
| Firefox | **untested**. The `requestVideoFrameCallback` capture route exists since Firefox 132, but nobody has run Kodec there |

Kodec chooses the capture route in `start()` (`MediaStreamTrackProcessor` where it exists,
`requestVideoFrameCallback` otherwise); if there is neither, `start()` rejects naming both.

---

## What to expect on each device

> ⚠️ **Indicative, not a guarantee.** Frames per second of the whole codec with a live camera, face
> only (the default configuration), 640×480, GPU delegate, by device class. Each figure is the
> median interval between frames over a ~40 s run or the mean over 10 s after warm-up. The spread
> within one device is large — temperature, load, lighting — and one device can land well outside
> its class, so read the range, not one end of it. Kodec caps at 30 fps.

| Device class | fps, face only |
|---|---|
| Recent laptop with an integrated GPU (Chrome/Edge) | 29 – 30 |
| Recent phone on iOS (Safari) | 26 – 30 |
| Recent upper-range Android phone (Chrome) | 24 – 28 |
| Older or mid-range Android phone (Chrome) | 8 – 22 |

⚠️ The bottom of the last class sits on the pulse floor (~8 fps, see below), and a single phone of a
fast class can run far below its class — a recent iOS phone has delivered under 7 fps, for a reason
not yet known. Do not assume the class: read the rate (below).

Turning hands and body on costs a lot on mobile:

| Device class | face + hands | all three |
|---|---|---|
| Recent upper-range Android phone | 15 – 18 | 10 – 11 |
| Older or mid-range Android phone | 5 – 9 | 0 – 7.6 (it can reach 0 fps, with no face detected) |

That is why they ship off: `new Kodec('', { skipWs: true, models: { hands: true, body: true } })`
turns them on.

A usable pulse signal needs on the order of 8 fps sustained; below that, face, expression, pose and
audio remain valid. **Do not infer it from the phone model: read it at run time** with
`kodec.captureQuality` (measured fps, delegate, dropped frames) or the `capture-quality` event.

---

## Speech transcription (optional)

`enableLocalTranscription()` transcribes **on the device**; only text leaves, and only if you send
it. Before downloading the model, Kodec checks whether the device can transcribe without degrading
the video, and if it cannot, it refuses (`transcription-refused`): video is the guaranteed service.

The language is taken from the page (`<html lang>`, or else `navigator.language`). Pin it with
`language` when you know it; pinning a wrong one is worse than not pinning it.

---

## When something fails

| Symptom | What to check |
|---|---|
| `status: 'ready'` never arrives | A CSP is blocking a download. See *Content Security Policy* in [MinSpecs](docs/MinSpecs.md) |
| Every audio feature at zero | `blob:` is missing from `script-src`: the `AudioWorklet` does not start |
| `start()` rejects naming two APIs | The browser has no per-frame capture route |
| `error` with `code: 'mediapipe-gpu-unavailable'` | It fell back to CPU. It works, but landmarks are not bit-identical between delegates: do not mix sessions from both when training |
| `frame-dropped` event | MediaPipe rejected a frame. Occasionally it is not serious; sustained, the device cannot keep up |
| `error` with `code: 'capture-stalled'` | Frames stopped arriving (on iOS: incoming call, lock, app switch) |
| `trust` is `false` | It is not established that the browser's audio processing is off. On iOS this is normal |
| `start()` or `enableLocalTranscription()` never finish | Without `timeoutMs` the load has no limit. Pass one and listen to `load-stage`: it says which stage went `stalled` |

---

## Documentation included in the package

| Document | Contents |
|---|---|
| [README](docs/README.md) · [ES](docs/README.es.md) | Full reference: API, events, integration guide, KPN format |
| [SIGNALS](docs/SIGNALS.md) · [ES](docs/SIGNALS.es.md) | Each signal: landmark indices, Action Units, offsets in the frame |
| [MinSpecs](docs/MinSpecs.md) | Client requirements: browser, hardware, network, CSP |
| [CAPTURE-SPEC](docs/CAPTURE-SPEC.md) · [ES](docs/CAPTURE-SPEC.es.md) | How to capture audio, and why |
| [PRIVACY](docs/PRIVACY.md) · [ES](docs/PRIVACY.es.md) | What leaves the device and what does not |
| [CHANGELOG](CHANGELOG.md) | Changes per version |

---

Licence: proprietary. Its use requires a written agreement with Neurologyca; see [`LICENSE`](LICENSE).
