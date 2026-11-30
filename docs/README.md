# Kodec

Browser-native affective signal codec. Captures camera and microphone, detects the face mesh —
and, if enabled, hands and body pose — and extracts a full acoustic feature set from the
microphone through an inlined `AudioWorklet` DSP pipeline. All of that is emitted as **events**
(`landmarks`, `packet`, `transcript`); grouping them into batches and sending them to an analysis
engine is the integrator's job, not Kodec's. No images or raw audio leave the device — only
derived features.

> Kodec still packs the same signals into a fixed-size binary frame (KPN format, 10,240 bytes)
> meant to stream over a WebSocket. **That transport is optional** — see
> [KPN Binary Frame Format](#kpn-binary-frame-format) below, and the
> [Integration guide](#integration-guide) for the events-based path most integrations use.

---

## How it loads

Two routes, both first-class: `kodec.js` is **a single ES module with no build step**.

**With a bundler** (Vite, webpack, Rollup) — the bare specifier resolves on its own:

```js
import { Kodec } from '@neurologyca/kodec';
```

✅ **Works with Vite and TypeScript 5.9+**, installed from the tarball into an empty project: the
build passes, the page runs, and `tsc --noEmit --strict` is clean under `moduleResolution`
`bundler`, `node16` and `nodenext`.

🔴 **webpack (Next.js builds included) needs 4.2.2 or later.** Up to 4.2.1 the dynamic `import()` that
loads MediaPipe had no `/* webpackIgnore: true */`, so webpack replaced it with an empty module
context: the build passes with a `Critical dependency: the request of a dependency is an expression`
warning, and `init()` then fails **at runtime**, before the camera opens, with
`Cannot find module 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@…/vision_bundle.mjs'`.
Reproduced with webpack 5.112.2; Turbopack has not been tested.

⚠️ And the bundle stays at a fraction of the file: `sideEffects: false` lets a bundler drop
what you do not use. Call only `capabilities()` and you do not ship the whole codec.

**Without a bundler**, straight in the browser — an import map and nothing else:

```html
<script type="importmap">
{ "imports": { "@neurologyca/kodec": "/node_modules/@neurologyca/kodec/kodec.js" } }
</script>
<script type="module">
  import { Kodec, capabilities } from '@neurologyca/kodec';
</script>
```

The server must serve the `.js` as `text/javascript`. **With no bundler and no import map the bare
specifier does not resolve**: the browser fails with `Failed to resolve module specifier
"@neurologyca/kodec"`, and from there it is easy to conclude a bundler is required. It is not.

🔴 **This second route is what makes Kodec's design worth anything:** one file, no build step. It also
stays clear of the transformers.js static-specifier territory, which can break the build of an
integrator who does not have that library installed.

**One entry in the map is enough.** `kodec.js` has not one static import: MediaPipe, transformers.js and
onnxruntime are loaded with dynamic `import()` and a **full URL**, so they never go through the map. To
serve those from your own origin, use the `visionUrl`, `transformersUrl`, `modelHost` and `wasmPaths`
options — not the import map.

**Model integrity.** The default model downloads are pinned and verified: the speech model is
requested at a fixed revision, and the MediaPipe `.task` files and the speech weights fetched by
the prefetch are checked against a SHA-384 shipped in `kodec.js` (`MODEL_INTEGRITY`). A file that
does not match is rejected with `reason: 'integrity'` and is not loaded by any other route. **If you
self-host the models, you verify them**: a custom `faceModel`, `handModel`, `poseModel` or
`modelHost` is fetched without that check. Where the prefetch does not run (Safari and iOS, an
injected `transformers` module, a browser without the Cache API or without room for the weights)
transformers.js downloads them without that check; a file already in the browser cache is not
checked again, and the voice-activity model is never checked.

## Setup (installed package)

`kodec.js` is a self-contained ES module — no build step, no dependencies of its own.

```js
import { Kodec } from '@neurologyca/kodec';

const stream = await navigator.mediaDevices.getUserMedia({
  video: true,
  // 🔴 All three `false`, and this is not optional. AGC flattens the dynamic range and destroys the
  // intensity/arousal signal; NS and EC contaminate jitter, shimmer and HNR (the suppressor attenuates
  // per band and per frame based on energy, which is exactly what shimmer measures). Kodec receives
  // the track ALREADY created and **cannot reconfigure it** — only measure it and warn. See
  // CAPTURE-SPEC.md, «Regla dura: AGC / NS / EC en `false`» (in Spanish).
  audio: { autoGainControl: false, noiseSuppression: false, echoCancellation: false },
});
const kodec  = new Kodec('', { skipWs: true });   // no WebSocket: today's path

kodec.addEventListener('status', e => console.log(e.detail));
// 'loading' | 'ready' | 'connected' | 'reconnecting' | 'ws-error' | 'stalled' | 'stopped'

kodec.addEventListener('landmarks', e => { /* see Events below — this is what you send to your backend */ });
kodec.addEventListener('packet',    e => { /* per-frame metadata, mostly for local preview */ });
// And check what you ACTUALLY got, because asking is not having: on iOS the AGC constraint is not
// implemented, so `trust` is false even when you asked. Gate any absolute-intensity feature
// (`energy`, `shimmer`, and the arousal derived from them) on this.
kodec.addEventListener('audio-quality', e => {
  if (!e.detail.trust) console.warn('browser-processed audio: do not compare intensities');
});

await kodec.start(stream);
// 30 fps is the CEILING, not a promise: the real rate depends on the device and the models
// enabled (per-device ranges in MinSpecs.md). Read `kodec.delegate` and
// `kodec.captureQuality.fps` if the rate matters to you.
```

The constructor still accepts a WebSocket URL as its first argument (`new Kodec('wss://...',
{ skipWs: false })`; since 5.0.0 `skipWs` defaults to `true`, so the URL alone opens nothing) — that is the transport documented under
[KPN Binary Frame Format](#kpn-binary-frame-format) below, and no backend ships in the package to
listen on it. The events-based integration builds Kodec exactly as above.

Expected frame-rate ranges by device class, with a live camera: [What to expect on each
device](MinSpecs.md#what-to-expect-on-each-device).

**Requirements:** Chrome/Edge 94+ or Safari 16.4+ / iOS 16.4+ (capture uses `MediaStreamTrackProcessor` where available, else `requestVideoFrameCallback`). Must be served from a secure context — `https://`, or `http://localhost`: on plain `http://` elsewhere the camera API does not exist, and `start()`/`startOffline()` need `crypto.randomUUID()` unless you pass a `sessionId`. Camera is blocked on `file://`.

### API

| Method | Description |
|--------|-------------|
| `new Kodec(endpoint, opts?)` | `endpoint` — WebSocket URL (`ws://` or `wss://`), or `''` with `options.skipWs: true` for today's no-WebSocket path. See [Options](#options) |
| `kodec.start(stream, limits?)` | Load MediaPipe, open the WebSocket (unless `skipWs`), begin emitting events. Returns a promise. `limits` bounds the model load — see [Loading](#loading-limits-stages-and-preparing-ahead) |
| `Kodec.prepare(opts?)` | Load the face and speech models **before** any session or camera, for an instance to adopt. See [`Kodec.prepare()`](#kodecprepare--load-before-the-session) |
| `Kodec.cacheStatus(opts?)` | What the browser's cache already holds of what transcription would download. No network |
| `kodec.stop()` | Stop capture, close audio context, close the WebSocket cleanly if one is open. |
| `capabilities()` | What this device can do, **before downloading anything**: capture route, whether transcription is possible and why not, which model would be fetched and how big. Ask this before rendering a transcription button. |
| `kodec.enableLocalTranscription(opts?)` | Transcribe speech on-device; only text leaves the browser. Call **only after explicit consent** — transcribing speech is processing personal data. **Resolves to `false` where transcription would cost the video** (see below) — it fetches nothing and capture is untouched. |
| `kodec.disableLocalTranscription()` | Stop transcribing and release the model. |
| `kodec.pauseLocalTranscription()` · `resumeLocalTranscription()` | Gate transcription **without reloading the model**. While paused audio is discarded, not buffered. Reloading costs 2–18 s, so `disable`/`enable` is not a gate. |
| `kodec.flushLocalTranscription({timeoutMs})` | Transcribe the tail and drain the queue, bounded. Whisper works in windows, so when you stop, the last seconds are captured but not yet transcribed. |
| `kodec.takeTranscriptDelta()` | What has been transcribed since the last call, then clears it. Times in **epoch ms**. |
| `kodec.sessionSpeech()` | Everything transcribed this session, accumulated, and it does **not** clear. Its pair: `takeTranscriptDelta()` is for incremental sends (if your backend concatenates, resending the accumulated text would duplicate it), this is for the close of the session. Call it after `flushLocalTranscription()`. Survives `stop()`, so you can close first and ask afterwards. 🔴 Times come as `startMsEpoch`/`endMsEpoch`, deliberately named as epoch: Kodec does not convert them to the frame timeline (you subtract your own skew once, or it would be corrected twice). |
| `kodec.toFrameTime(ts)` | Put any DOM event timestamp on the same scale as a frame's `t` (epoch seconds). |
| `kodec.audioQuality` · `kodec.vadStats` · `kodec.timeBase` | Diagnostics: audio processing state, what the voice detector sees, and the session clocks. |
| `kodec.delegate` | Where MediaPipe actually ran — `'GPU'`, `'CPU'`, or `null` before `start()`. Worth logging: see [Options](#options). |

### Video is guaranteed, transcription is conditional

**Capture is the guaranteed service. Transcription is not, and Kodec decides that for you.**

The reason is the cost of inference. Inference runs in a dedicated Worker by default, but where the
Worker cannot start (`transcriptionStats.usesWorker: false`) it runs on the main thread and **blocks
it for as long as it runs**, so video does not slow down — it **stops**. On WebGPU the inference is
short and the block is invisible. In WASM it is roughly **5–18 s per utterance** on phones,
depending on the device and on how hot it is (it is thermal), and a hole that size destroys the
10-second window heart rate needs. Inside the Worker, WASM does not freeze the video, but the text
arrives late and loading the weights can exhaust the tab's memory (see
[`allowWasmWorker`](#allowwasmworker--transcribing-where-the-gate-refuses-without-losing-the-safety-nets)),
which is why the gate still requires WebGPU by default. Beware the average frame rate: it can stay
near 30 fps during a freeze of several seconds.

So a device that cannot do both **does video**, which is what it can do:

```js
const cap = await capabilities();
if (cap.transcription.possible) showTranscriptionButton();
else console.log('no transcription here:', cap.transcription.blocker, cap.transcription.why);

// Or just call it — it refuses safely and tells you why. Subscribe BEFORE calling: the event is
// dispatched before the promise resolves, so a listener added after the `await` never hears it.
kodec.addEventListener('transcription-refused', (e) => console.log(e.detail.reason));
await kodec.start(stream);              // transcription needs a running session with an audio track
const on = await kodec.enableLocalTranscription({ language: 'en' });
```

`enableLocalTranscription()` **resolves `false`** when the gate refuses, and **rejects** when there is
nothing to transcribe: Kodec is not running, the stream has no audio track, or audio has not started
(or failed to start — the `error` event says which).

⚠️ **Injecting the library with `{ transformers }` takes inference off the Worker.** A live module
cannot cross `postMessage`, so with `transformers` and no `transformersUrl` Kodec does not attempt the
Worker: inference runs on the main thread and, in WASM, stops the video for as long as it lasts
(`transcriptionStats.usesWorker` reads `false`, and the console says why). To keep the Worker while
serving the library yourself, pass `transformersUrl` — the URL of your copy of `@huggingface/transformers` — with
or without `transformers`. Relative URLs in these options are resolved against the page.

#### `enableLocalTranscription()` options

Every option is optional; the types in `kodec.d.ts` (`LocalTranscriptionOptions`) carry the measured
reasons behind each default.

| Option | Default | What it does |
|---|---|---|
| `language` | the page's language (`<html lang>`, then `navigator.language`) | Language to pin. `null` auto-detects (and warns): on short utterances Whisper then tends to answer in English, translated. Pinning the wrong language costs 5–6× and causes repetition loops |
| `model` · `dtype` | chosen for the device | Speech model and quantisation. With an explicit `model` on WASM, pass `dtype` too, or the gate refuses with `dtype-required` |
| `allowWasmWorker` | `false` | Transcribe where there is no usable WebGPU, waiving only that check — the memory ladder and the measured-cost veto still apply. Read its risks before turning it on |
| `device` | `null` (detected) | Force `webgpu` or `wasm`. ⚠️ `wasm` also bypasses the measured-cost veto; use `allowWasmWorker` instead |
| `transformers` · `transformersUrl` | CDN | Inject the library, or say where to load it from. Inject without `transformersUrl` and there is no Worker (see above). Relative URLs are resolved against the page |
| `modelHost` | Hugging Face hub | Where the weights (~145 MB) come from. Relative URLs are resolved against the page |
| `wasmPaths` | CDN | Where onnxruntime-web comes from: a prefix or `{ wasm, mjs }`. Relative URLs are resolved against the page |
| `vad` | `{}` | Utterance VAD tuning, including `minVoicedRatio` (0.30). Set it to 0 if people whisper |
| `minAvgLogprob` | `-1.0` | Discard text below this confidence. `null` measures without discarding |
| `repetitionLoop` | `true` | Discard repetition loops. `false` switches it off; `{ minTokens }` raises the bar |
| `sileroVad` | `false` | Silero VAD as a per-utterance gate: `true`, `'measure'`, or `{ url, threshold, minRatio }` |
| `diarization` | `false` | Who-spoke-when, on-device: `true` or `{ threshold, maxSpeakers }` |
| `progress` | `false` | Emit `model-progress` while the weights load. Send `Content-Length` from your own `modelHost` first |
| `proxy` | `false` | onnxruntime's own proxy worker. Does not work on transformers.js 4.2.0; Kodec's own Worker is the one that runs |
| `signal` · `timeoutMs` · `stallMs` | none · none · 20 s | Bound the load: abort it, end it (resolves `false`), or report it `stalled`. See [Loading](#loading-limits-stages-and-preparing-ahead) |

`blocker` is `'no-webgpu'`, `'ladder-exhausted'`, `'video-cost-veto'`, `'no-memory-to-learn'`,
`'no-secure-context'`, `'no-capture-route'` or `'dtype-required'`. Passing `device: 'wasm'` explicitly
still works — a deliberate choice wins — and warns with the measured cost.

`'ladder-exhausted'` means that loading the speech model killed the tab on this device and origin, and
it lasts across sessions. **A death recorded by Kodec 5.0.0 can be false**: in that version, reading the
learned state while the speech model was loading (`learnedState()`, `capabilities()`,
`canTranscribe()`, `safeConfiguration()`, or `start()` on another instance) recorded the load still in progress as a death.
5.0.1 fixes it, but what 5.0.0 already recorded stays until `forgetMemoryLimit()` is called. Call it only
after an explicit action by the person — never at start-up and never in an automatic retry: it erases the
whole record, the video-cost veto and the worst cases included, and on a device whose tab really dies
loading the model, the next attempt kills it once more. Known limit: a duplicated tab, a window opened
with `opener` and a same-origin iframe share the tab's identity, so reading the state in one of them while
another is loading can still record a false death.

**Nothing is hardcoded per device, and no verdict is cached by brand or GPU.** Two examples of why that
matters: Samsung Xclipse GPUs get no WebGPU adapter today only because Chrome has not qualified them
yet — the code that allows them is already in Chromium `main`, and the gate that decides is
recomputed every session, so those phones will gain transcription on a browser update with no change
here. And where a configuration once killed
the tab, Kodec remembers *that configuration on that device* and steps down, with the memory expiring
when the browser's major version changes.

`transcription-cost` is emitted after every inference with what it cost the video, viable or not.

### Options

`new Kodec(endpoint, options)` accepts:

| Option | Default | Description |
|--------|---------|-------------|
| `delegate` | `'auto'` | Where MediaPipe runs: `'auto'`, `'GPU'`, `'CPU'`. **This sets your frame rate** — see below |
| `models` | `{ hands: false, body: false }` | Which models to load. The face is always loaded. **Read this before assuming you get hands or body** — see below |
| `capture` | `'auto'` | Per-frame capture route: `'auto'`, `'mstp'`, `'rvfc'`. Forcing `'rvfc'` on desktop Chromium exercises the Safari path |
| `fps` | `30` | Upper bound on processing rate. Frames arriving faster are dropped; **nothing guarantees the rate is reached** |
| `sessionId` | generated | A UUID shared with your own system. Rejected if not UUID-shaped, so personal data cannot travel here |
| `token` | `null` | Signed session token, sent as `?token=` on the WebSocket handshake (WebSocket path only) |
| `skipWs` | `true` (since 5.0.0) | Skip the WebSocket entirely. **`true` is the usual path**; pass `false` with an endpoint to open the socket — Kodec emits events instead and sends nothing over the network |
| `visionUrl` · `wasmUrl` · `faceModel` · `handModel` · `poseModel` | CDN | Self-host MediaPipe and its weights |
| `prepared` | `null` | What `Kodec.prepare()` returned: `start()` and `enableLocalTranscription()` adopt its models instead of loading them |

**About `models`.** Kodec loads three MediaPipe models: face, hands and body. **Since 2.0.0 only
the face is loaded by default.**

That is not a performance tweak — it fixes a broken signal. With all three models, whole-codec fps
on an older or mid-range Android phone ranges **0–7.6** (it can reach 0 fps with no face detected), and
with face plus hands **5–9** — mostly under the ~8 fps a pulse estimate needs. The expected ranges by
device class are in [MinSpecs](MinSpecs.md#what-to-expect-on-each-device). Turning the body
off also skips a ~29 MB download.

```js
new Kodec('', { skipWs: true, models: { hands: true, body: true } })   // everything, as before 2.0.0
```

**If you switch a model off, its blocks in the frame go to zero — and the frame says so.** Bytes
8,840–8,842 carry a three-state per model (`0=unknown, 1=off, 2=on`), so `hands: 'on'` with zero
hands means "looked, found none" and `hands: 'off'` means "did not look". Never infer "nobody is
in front of the camera" from `body_detected == 0` without checking `models.body` first.

**About `delegate`.** Indicatively, on a laptop with an integrated GPU at 640×480, all three models
detecting on 100% of frames:

| Delegate | ms/frame | fps |
|---|---|---|
| CPU | 137.4 | 7.2 |
| **GPU** | **36.7** | **26.9** |

`'auto'` uses the GPU and falls back to CPU only if the models cannot be created, firing an
`error` with code `mediapipe-gpu-unavailable`. **Pinning a value disables that fallback** —
`start()` rejects instead, because someone who pins is diagnosing something and needs to see the
failure. Read `kodec.delegate` to know which one a session actually got; with all three models a
fallback session runs at roughly a quarter of the frame rate, and that is otherwise invisible; with the
default face-only configuration the gap is much smaller and not settled (see MinSpecs).

### Events

| Event | `e.detail` | Description |
|-------|------------|-------------|
| `status` | `string` | Codec state changes: `loading`, `ready`, `stopped` |
| `packet` | `object` | Per-frame metadata emitted locally |
| `landmarks` | `object` | Face landmarks, blendshapes and the feature `meta` block — see below. This is what the integrator groups into batches for its own backend — see the [Integration guide](#integration-guide) |
| `delegate` | `string` | Which MediaPipe delegate the session got. Fires once, after the models load |
| `error` | `object` | `{ code, message }`. Codes: `capture-failed`, `capture-stalled`, `video-play-failed`, `kpn-pack-drift`, `transcribe-failed`, `mediapipe-gpu-unavailable`, `no-video-track`, `no-audio-track`, `audio-suspended`, `audio-start-failed`, `track-ended` |
| `audio-quality` | `object` | AGC / noise suppression / echo cancellation state and whether intensity features can be trusted |
| `transcript` | `object` | A transcribed utterance, with epoch-ms timings. Only when local transcription is on |
| `response` | `unknown` | Whatever a WebSocket backend sent back, parsed as JSON. **WS-only** — with `skipWs: true` (today's default) this never fires |

The less obvious `error` codes:

- `no-video-track` — the stream has no video track: `start()` rejects.
- `no-audio-track` — the stream has no audio track; the session continues with video only, and
  every audio feature in the frame will be zero.
- `audio-suspended` — the `AudioContext` did not start within the deadline (typically iOS outside
  a user gesture).
- `audio-start-failed` — starting audio threw; the session continues with video only.
- `track-ended` — a track ended (device disconnected); `e.detail` carries `kind: 'video' | 'audio'`.
  Also when `start()` gets a video track that has already ended (a stopped or reused stream): then
  `start()` rejects as well, and the remedy is a new stream.

### The `landmarks` event

Separate from `packet` because it is bulky and most consumers do not need it every frame.

```js
kodec.addEventListener('landmarks', (e) => {
  const { clientTsMs, landmarks, blendshapes, meta } = e.detail;
});
```

| Field | Type | Description |
|-------|------|-------------|
| `clientTsMs` | `number` | Epoch ms of the frame these came from |
| `landmarks` | `[x, y, z][]` | 478 face landmarks when a face is detected; `[]` (and `blendshapes: []`) when none is — never another count. **Read [How to read `z`](#️-how-to-read-z--this-one-is-expensive-to-get-wrong) before feeding these to a model** |
| `blendshapes` | `number[]` | The 52 coefficients in MediaPipe's order (`_neutral` at 0, no `tongueOut` — not ARKit's order; see SIGNALS.md §2) |
| `faceLuma` | `object \| null` | `{ median, gamma, corrected }` — the median luma (BT.601, 0–255) of the face crop, uncorrected; the gamma it would call for; whether this frame was gamma-corrected. **`null` means no reading** (no face in the previous frame), never "dark". Computed over the previous frame's face box, so the first frame after a face appears is `null` and the first one after it leaves is not. Where "too dark" starts is yours to decide (5.1.0) |
| `meta` | `object` | How to interpret the above — below |

**`meta` fields.** This block exists so that a mismatch between how features were extracted and
how a model was trained is **detectable instead of silent**:

| Field | Example | Why it is here |
|-------|---------|----------------|
| `space` | `'frame'` | `x`,`y` are fractions of the frame |
| `z` | `'mediapipe_width'` | `z` is in units of image width, **not** [0, 1] |
| `image_width` · `image_height` | `640` · `480` | Without the aspect ratio you cannot rebuild a bbox-relative space, and `z` comes out compressed by H/W |
| `mode` | `'VIDEO'` | `runningMode` of the FaceLandmarker |
| `thresholds` | `[0.3, 0.3, 0.3]` | Detection / presence / tracking. They are 0.3 to match how the models were trained |
| `delegate` | `'GPU'` | **Where the model ran.** The `.task` files are float16; the CPU delegate runs them in FP32 and the GPU one in FP16, with different image preprocessing, so landmarks are **not** bit-identical between the two. Features extracted under one delegate and served under the other are a train/serve skew |
| `wire` | `1` | Version of this block, not of the KPN frame |
| `extractor` | `'kodec'` | Who produced the features |
| `capture` | `'mstp'` | Where the frame came from: `'mstp'` / `'rvfc'` from a live camera, `'offline'` from a recorded file (4.2.0) |
| `client_ts_ms` | `1730000000000` | Copy of `clientTsMs`: it **changes every frame**, so persist `meta` per frame, not once per session |

Adding keys here is backwards compatible; anything that does not read them is unaffected. If you
persist features for training, **persist this block alongside them**.

**`packet` fields:**

| Field | Type | Description |
|-------|------|-------------|
| `session` | `string` | UUID for this session (generated at `start()`) |
| `seq` | `number` | Frame sequence number |
| `t` | `number` | Unix timestamp (seconds) |
| `face.detected` | `boolean` | Face present this frame |
| `face.pose` | `object \| null` | `{ pitch, yaw, roll }` in radians |
| `face.luma` | `object \| null` | The same value as the `landmarks` event's `faceLuma` (5.1.0) |
| `rppg` | `object` | `{ r, g, b }` — green-channel cardiac signal; R and B are always 0 |
| `rppg_regions` | `object` | `{ forehead, left_cheek, right_cheek, nose, chin }` — the same green-channel signal per face region |
| `gamma` | `object` | `{ applied, val }` — whether γ correction was applied and the γ value used |
| `audio` | `object` | Key scalar audio features (see below) |
| `hands` | `number` | Number of hands detected (0–2) |
| `body` | `boolean` | Body pose detected this frame |
| `models` | `object` | `{ face, hands, body }` — which models ran, so `hands: 0` with hands off reads as "did not look" |

**`audio` packet fields (scalars only — full feature arrays are in the binary frame):**

| Field | Description |
|-------|-------------|
| `energy` | RMS amplitude |
| `zcr` | Zero-crossing rate |
| `vad` | Voice activity (boolean) |
| `f0` | Fundamental frequency in Hz (0 if unvoiced) |
| `voiced` | Voicing flag (boolean) |
| `hnr` | Harmonics-to-noise ratio in dB |
| `centroid` | Spectral centroid in Hz |
| `rolloff` | Spectral rolloff (85%) in Hz |
| `f1` | First formant in Hz |
| `f2` | Second formant in Hz |

> Full feature arrays (mel filterbank, MFCCs, deltas, formant bandwidths, etc.) travel in the binary KPN frame over WebSocket, not in the `packet` event.

---

### Every event, and the four you must not ignore

The reference table above lists the ones you consume; this is the complete set of **20**, because an
event you do not know exists is one you cannot react to. `KodecEventMap` in `kodec.d.ts` is the source of
truth and is generated from the same list.

🔴 **These four change what your application should do.** Ignoring them means shipping a session that
looks healthy and is not:

| event | why you cannot ignore it |
|---|---|
| `transcription-refused` | Transcription was refused, or the in-session guard switched it off. `detail.reason` says which of the seven reasons. Without this you render a voice UI where there is no voice |
| `transcription-latency` | How late each utterance's text arrived. In worker mode this is the magnitude that matters — stalls stay three orders of magnitude below their threshold |
| `frame-dropped` | MediaPipe rejected a frame and it was dropped. The session stays alive and frames simply arrive less often, so the degradation is otherwise silent |
| `error` with `code: 'capture-stalled'` | Capture stopped for longer than a heartbeat. It is a **code inside `error`**, not an event of its own — easy to miss |

The rest:

| event | what it carries |
|---|---|
| `landmarks` | 478 landmarks, 52 blendshapes, `clientTsMs` and the `meta` block. **This is what the integrator batches and sends to its backend** |
| `packet` | The full feature packet — head pose, rPPG, audio, gamma |
| `transcript` | One utterance: text, epoch times, `avgLogprob`, `latencyMs`, `closedBy` |
| `transcript-discarded` | An utterance was discarded — `low-confidence`, `silero-vad`, `only-annotation`, `anti-stuck` or `repetition-loop` — **with its text**, so false positives can be audited. Page-local: never leaves the device. ⚠️ The last two are new in 4.0.0: text that used to reach you now does not. See `repetitionLoop` to tune or switch off the loop filter. **Since 4.1.3** it also carries `utteranceSeq`, `startMs`, `endMs`, `spokenMs` and `closedBy`, so a discard can be attributed in time; and a 15 s `max-length` cut that scores below `minAvgLogprob` is first **re-run in two halves**, each through the same filters, before anything is discarded (`retried: true` on what is rescued) |
| `local-transcription-enabled` / `local-transcription-disabled` | Transcription started (with the model, dtype, executor and binary it got) or stopped |
| `load-stage` | Each stage of a model load — face and speech — with its status, bytes when known, and why it failed or was skipped. See [Loading](#loading-limits-stages-and-preparing-ahead) |
| `keep-result` | What a `stop()` with `keepModels` kept, and why each part was not. See [Keeping the models](#stop-keepmodels---keep-the-models-for-the-next-session) |
| `model-progress` | Bytes loaded, **per file**, while the weights download. Only with `progress: true` — opt-in because asking for it makes transformers.js stream the body, and on a host with no `Content-Length` that reallocates its buffer on every chunk. `total`/`progress` arrive as `null` with `totalKnown: false` when that happens |
| `transcription-cost` | What the last inference cost the video. Emitted always, vetoed or not |
| `capture-quality` | Once per second: measured fps, delegate, dropped frames |
| `delegate` | Which MediaPipe delegate the session got — GPU or CPU. **Landmarks are not bit-identical between them** |
| `audio-quality` / `audio-processing-on` | Whether AGC/NS/EC are provably off, and a warning when they are not |
| `insecure-transport` | Something is about to travel over cleartext `ws://`. `detail.what` names what |
| `status` | Always: `loading`, `ready`, `stopped`, `stalled`; with the WebSocket also `connected`, `reconnecting`, `ws-error` |
| `response` | WebSocket path only: server replies |

And the `error` codes: `capture-failed`, `capture-stalled`, `no-video-track`, `no-audio-track`,
`track-ended`, `video-play-failed`, `audio-start-failed`, `audio-suspended`,
`mediapipe-gpu-unavailable`, `transcribe-failed`, `transcript-no-clock`, `kpn-pack-drift`,
`prepared-already-adopted`, `prepared-stale`, `prepared-face-lost`, `face-context-lost`,
`wasm-needs-worker`.

⚠️ `transcript-no-clock` is worth knowing: the audio clock has no anchor, so the transcript's
`startMs`/`endMs` are `null`. **The text is valid; the times are not** — and `null - x` is `0`, which as
an epoch is 1970.

## Integration guide

Kodec issues no request to your backend: it emits events, and your code decides what to batch and
where to send it. The usual path creates Kodec with `skipWs: true` and an empty URL, listens to
`landmarks` (one per processed frame: `clientTsMs`, 478 landmarks, 52 blendshapes, `meta`) and
`transcript`, and posts what it needs on its own schedule. The pulse, voice, hands and body features
are in the `packet` event; forwarding them is optional and up to you. Things that are easy to get
wrong:

- **Persist the `meta` block of `landmarks` next to the features** you store. It declares the
  coordinate space, the `z` convention, the thresholds and the delegate; without it a mismatch
  between extraction and training is undetectable.
- **Gate absolute-intensity audio features on `trust`** (`audio-quality` event). `false` (`0` in
  the frame) means "not provably clean", and on WebKit it is the normal value.
- **Pin the transcription language when you know it.** By default Kodec takes it from
  `<html lang>`, then `navigator.language`. A regional code such as `'es-ES'` is accepted and the region
  is stripped. Pinning the *wrong* language is worse than not pinning it: Whisper translates or loops.
- **Transcript times are epoch milliseconds stamped at capture.** Kodec does not convert them to
  the frame timeline; subtract your own skew once. If the tab was hidden during the session, check
  them before aligning: a time outside the session, or earlier than the previous utterance, is wrong.
- **Do not assume one `transcript` is one conversational turn.** With steady background noise the
  VAD may not see the silence between two sentences and closes at `maxUtteranceMs` instead.
- **`transcriptionStats` and `vadStats` are properties, not methods.** Calling them throws, and a
  `?.()` hides the failure.
- **The first seconds after `start()` are not representative.** MediaPipe warms up its graphs; take
  any frame-rate baseline after the first ~5 s.
- **Under a Content Security Policy, `blob:` must be in `script-src`**, or the audio worklet does
  not start — see the CSP section further down, and `MinSpecs.md`.
- **Watch the four events in the table above** (`transcription-refused`, `transcription-latency`,
  `frame-dropped`, `error` with `capture-stalled`): they are how a degraded session tells you so.

## Loading: limits, stages, and preparing ahead

**There is no load timeout by default.** `timeoutMs` is `null` unless you pass one; `stallMs` defaults
to 20 s and ends nothing — it only reports. As a starting point for a page that loads over a mobile
network, **120 s for the face, 600 s for transcription and 20 s of stall** are reasonable values to
begin with; ⚠️ they are **not validated on iOS**, so tune them against your own throttled-network
tests. A 120 s limit on the face is about 1 Mbps sustained: below that the guaranteed service fails, and
setting it is a risk you accept.

⚠️ **Speech reports bytes and stall by default only when Kodec prefetches it**, and it prefetches only
when all of these hold: the browser is not Safari or iOS, the inference worker runs, the speech model is
one whose file list Kodec knows (the one it picks for the device, not an arbitrary `model`), the library
is transformers.js 4.2.0 loaded by URL (not an injected module), and the onnxruntime files are known as a
`{ wasm, mjs }` pair — which is the case on WebGPU with JSPI, with a `wasmPaths` object of your own,
or with a `wasmPaths` prefix outside WebGPU-without-JSPI (see below). Each speech stage of the prefetch
ends as soon as its own files are stored: `stt-runtime` does not wait for the weights.
Anywhere else the speech model loads as before, with stages but without bytes, unless you pass
`progress: true` (then the weights report bytes and `stallMs` applies to them). Limits and cancellation
work everywhere.

### Limits: `signal`, `timeoutMs`, `stallMs`

```js
const ac = new AbortController();
await kodec.start(stream, { signal: ac.signal, timeoutMs: 120_000, stallMs: 20_000 });
const on = await kodec.enableLocalTranscription({ language: 'en', signal: ac.signal, timeoutMs: 600_000 });
```

- `init(limits)`, `start(stream, limits)` and `startOffline(options, limits)` take them for the **model
  load only** — not the camera, and not the audio start-up, which has its own fixed deadline and never
  rejects. They **reject** with an `Error` carrying `code: 'load-timeout' | 'load-aborted'`,
  `stage: 'face-model'` and `subStage`. After `'vision-runtime'`, a retry in the same page waits on the
  same pending module import and may time out again: **reload**. After `'face-asset'` or
  `'vision-create'`, **retrying** is worth it. The instance stays stopped and reusable.
- `enableLocalTranscription({ signal, timeoutMs, stallMs })` covers the wait on a provisional veto, the
  gate and the load. It **resolves `false`** — the session goes on without voice — and the
  `load-stage` event says `failed` with its `reason`. It is not a cut: `transcription-refused` is not
  emitted and `transcriptionCutBy` is not written. `kodec.transcriptionLoad` keeps
  `{ outcome, stage, reason, ms }` of the session's last attempt — a new `start()` or `startOffline()`
  resets it to `null` — so a field report can tell a load that ran out
  from a session that never asked for voice.
- For `timeoutMs`, `undefined` and `null` mean "no limit". For `stallMs` they mean the default, 20 s:
  the stall report cannot be switched off, and it ends nothing. `0`, negatives and `NaN` throw
  `TypeError`.
- **Use one clock.** If you pass a limit to Kodec, do not also run your own timer over the same load:
  two equal clocks give an undetermined result.

**What is really cut, and what is only abandoned.** Kodec's own downloads (the face `.task`, and the
speech weights and onnxruntime binary when it prefetches them) are cancelled with an `AbortController`, and the
speech worker is terminated, which frees its memory. The MediaPipe module import, `createFromOptions`
and a speech load already running **on the main thread** cannot be cut: they are abandoned. An
abandoned load never overwrites a newer one — if it finishes later, Kodec closes it.

**One speech load at a time.** A second load waits for the first to finish or be cancelled, and reports
`pending: 'another-load'` while it waits, under its own limits. The queue belongs to one copy of
`kodec.js`: two copies, or an iframe, do not share it. ⚠️ A load abandoned on the main thread keeps its
turn until it finishes: without `timeoutMs`, a later load waits for it indefinitely. `stop()` and
`disableLocalTranscription()` cancel the wait.

### The `load-stage` event

```js
kodec.addEventListener('load-stage', (e) => {
  const { stage, parent, status, reason, blocker, pending, ms, bytes, total, source } = e.detail;
});
```

| field | values |
|---|---|
| `stage` | `face-model` (with its three sub-stages, which carry `parent: 'face-model'`: `vision-runtime`, `face-asset`, `vision-create`), `stt-library`, `stt-weights`, `stt-runtime`, `stt-session`, `vad` |
| `status` | `pending`, `running`, `stalled`, `done`, `failed`, `skipped`. `stalled` is not terminal: it goes back to `running` when bytes arrive |
| `reason` | only on `failed`: `timeout`, `aborted`, `network`, `error` |
| `blocker` | only on `skipped`: the gate's `blocker`, `not-requested` or `unsupported` |
| `pending` | only on `pending`: `provisional-video-veto` or `another-load` |
| `bytes` · `total` | what is known; `null` when not, never `0` |
| `source` | `cache`, `network` or `unknown` |

- The face: `vision-runtime` is the import of the MediaPipe module (silent, cannot be cut);
  `face-asset` is the `.task` download, with bytes, stall and abort (hand and body models count here
  when enabled); `vision-create` is `createFromOptions`, which also downloads MediaPipe's WASM without
  visible bytes, and the GPU → CPU fallback.
- With the default model host, `face-asset` reports `source: 'unknown'` always: that host sends no
  `Timing-Allow-Origin`, so the browser does not say whether it came from its cache.
- Speech: `stt-library` → `stt-weights` and `stt-runtime` in parallel → `stt-session` → `vad`.
  `failed` is emitted only when the load gives up as a whole; an internal fallback (worker → main
  thread, WebGPU → WASM) sends the stage back to `running`.
- A gate refusal emits the `stt-*` stages as `skipped` with its `blocker`.
- `model-progress` is unchanged.

### `Kodec.prepare()` — load before the session

```js
const prepared = Kodec.prepare({
  vision: { delegate: 'auto' },                 // the vision options the session will use
  speech: { language: 'en' },                   // or false (the default)
  face: { timeoutMs: 120_000 },                 // true (default), false, or its own limits
  onStage: (d) => render(d),                    // same detail as `load-stage`
});
// … later, when the person starts:
const kodec = new Kodec('', { skipWs: true, prepared });
await kodec.start(stream);                       // adopts the face models instead of loading them
await kodec.enableLocalTranscription({ language: 'en' });   // adopts the speech model
```

- Synchronous; the loading runs behind it, with **no instance and no camera**. Face and speech load
  **in parallel**, and the speech gate never holds the face back.
- `await prepared.ready` **never rejects**: read `prepared.outcome` — `'ready'`, `'partial'` (one part
  ready, the other failed or skipped) or `'failed'`. `outcome` and `stages` are `null` / `{}` until
  `ready`. `prepared.transcription` is what the gate said
  (`{ possible, pending, blocker, effectiveExecutor, artifactItWouldUse, message }`), or `null` when
  speech was not requested or the gate did not answer within its limits.
- **Each part of a handle is adopted once.** While one instance holds the handle, a second instance
  given it loads normally and emits `error` with `code: 'prepared-already-adopted'`. A part that was
  adopted is never handed out again: the next instance loads its own.
- **Adoption can happen in flight.** If the session starts before a part is ready, `start()` and
  `enableLocalTranscription()` wait for it under their own limits instead of loading another. If their
  limit runs out, that part of the handle is released and reported `failed` with `reason: 'timeout'`.
  The wait and the load that follows when nothing could be adopted share one `timeoutMs`: the load
  gets only what the wait left. `kodec.facePrepared` is `true` while the face models in use came
  from `prepare()`.
- **Every `failed` stage of the handle says who ended that part.** `cutBy: 'adopter'` when the
  instance adopting it let it go, with `adopterReason`: `'timeout'` or `'aborted'` (its `timeoutMs` or
  `signal` ran out while it waited), `'refused'` (the session's gate said no), `'stale'` (other load
  options) or `'stopped'` (`stop()`, or `disableLocalTranscription()` while it waited). `cutBy:
  'prepare'` for the preparation's own `timeoutMs` or `signal`, `release()` or a load error.
- **Load options must match, or that part is not adopted.** Vision: `delegate`, `models`, `visionUrl`,
  `wasmUrl`, `faceModel`, `handModel`, `poseModel`. Speech: `model`, `dtype`, `device`, `wasmPaths`,
  `transformersUrl`, `transformers`, `modelHost`, `sileroVad`, `proxy`, `allowWasmWorker`. A difference
  emits `error` with `code: 'prepared-stale'` and `fields`, releases the prepared part and loads what was
  asked. **Run options are re-applied** without reloading: `language`, `vad`, `minAvgLogprob`,
  `repetitionLoop`, `diarization`. An adopted speech model reports `modelLoad.prepared: true`.
- **The gate decides in `prepare()` too.** A definitive refusal downloads nothing. A **provisional**
  video-cost veto still loads, with `pending: 'provisional-video-veto'`, and the session has the last
  word — so up to ~145 MB may be downloaded for a session that then refuses. The files are those of the
  executor the session would run on once the veto expires, and `transcription.effectiveExecutor` names
  it: pass it as `device` to `cacheStatus()` to ask about the same files. A provisional veto in front
  of a refusal that would remain once it expires (no WebGPU and no `allowWasmWorker`) downloads
  nothing. Without a handle, `canTranscribe()` and `capabilities().transcription` give the same
  executor as `executorAfterVeto`; their `effectiveExecutor` stays `null` while the gate is closed.
  The gate runs inside the
  speech part's limits (`timeoutMs`, `signal`): a gate that does not answer ends that part as
  `failed` at `stt-library`, and the load gets only what the gate left.
- **Release.** `stop()` of a session that actually ran also releases whatever it did not adopt; a
  `start()` that failed or was cancelled does not, so a retry can still adopt. A `stop()` while
  `start()` or `startOffline()` is still loading cuts it at once: it rejects with
  `code: 'load-aborted'`, and a prepared face it was waiting for is released. Wait for that rejection
  before calling `start()` again on the same instance. Once the models are loaded and `start()` is
  waiting for the audio to start, `stop()` makes it resolve a few microtasks later, without the audio
  deadline; wait for that too. A part released after it finished loading has
  no `failed` stage, so it carries no `cutBy`. What is never adopted
  lives until `prepared.release()` (synchronous, idempotent). `disableLocalTranscription()` while waiting
  for an adoption releases the speech part, unless `keepUnadopted` is set or the speech is waiting in a
  handle that `stop({ keepModels })` returned: then it stops waiting and the handle keeps it.
- **`keepUnadopted: true`** (a `new Kodec()` option) keeps in the handle what the session did not
  adopt. `stop()` of a session that ran — including the internal one after `capture-failed` — leaves
  those parts in the handle, still loading if they were, and frees it, so the next instance with the
  same handle adopts them instead of loading again. A `stop()` while `start()` is still waiting for
  the handle's face releases that face, as without the option. An `enableLocalTranscription()`
  waiting for the handle's speech
  rejects at once with "Kodec is not running", and `disableLocalTranscription()` stops waiting
  without releasing it. It has no effect after `startOffline()`. On WebKit the speech part is
  released anyway: `Kodec.keepHeldBack()` returns `{ speech: 'webkit' }` there and
  `{ speech: null }` elsewhere, synchronously. Call `prepared.release()` when no instance will adopt
  what is left.
- **`prepared.parts`** is the live state of each part, `{ face, speech }`, each
  `{ state, reason, origin }` — readable from the moment the handle exists, unlike `outcome` and
  `stages`, which are a snapshot taken at `ready`. `state` is `'none'`, `'loading'`, `'ready'`,
  `'adopted'`, `'released'`, `'failed'`, `'skipped'` or `'cached'`; `reason` says why, or `null`;
  `origin` is `'prepare'` or `'stop'`.
- **A face adopted from a handle that loses its first frames is reloaded once.** If MediaPipe rejects
  the first 10 frames in a row (chosen, not measured), Kodec emits `error` with
  `code: 'prepared-face-lost'` and `dropped`, closes it and loads it again with the limits `start()`
  received: `status` goes `'loading'` → `'ready'`, frames are skipped meanwhile, and
  `facePrepared` turns `false`. If the reload fails, or the reloaded model loses its first frames too,
  the session stops with `capture-failed` and `cause: 'prepared-face-lost'`. Live sessions only.

### `stop({ keepModels })` — keep the models for the next session

```js
const kodec = new Kodec('', { skipWs: true, keepModels: true });   // or stop({ keepModels: true })
await kodec.start(stream);
await kodec.enableLocalTranscription({ language: 'en' });
// …
const kept = kodec.stop();                       // a KodecPrepared, or null
const next = new Kodec('', { skipWs: true, prepared: kept ?? undefined });
await next.start(stream2);                       // adopts the same face models, no reload
```

- **`stop()` returns a handle or `null`.** With `keepModels` — from the call, or from the constructor
  when the call does not say — the face models and the speech model the session was using go into a
  `KodecPrepared`, `origin: 'stop'`, together with what it did not adopt from its own `prepared`
  handle. Without anything to keep, and always without the option, it returns `null`.
  `stop({ keepModels: false })` releases as before.
- **The capture is torn down as always.** The camera light goes off; the handle holds no stream, audio
  context, timer or socket — only the models.
- **The speech model waits until its engine is idle**: `parts.speech` reads `'loading'` until then and
  `'ready'` after, or `'failed'` with `'settle-timeout'` if that takes over 45 s. The next session
  passes the transcription gate again before adopting it; a refusal releases it with `'refused'`.
- **What is not kept, and why.** The synchronous `keep-result` event, emitted before
  `status: 'stopped'`, carries `{ kept, parts, released }`. It fires once per `start()` or `startOffline()`
  attempted since the last `stop()`: `'offline'` after `startOffline()` (which neither returns nor
  adopts a handle from `stop()`), `'not-running'` when the session never got running. The speech is
  not kept when its worker failed (`'engine-died'`), the session's last inference failed
  (`'engine-failing'`), the session was still loading it (`'load-in-flight'`) or on WebKit
  (`'webkit'`); the face is not kept when its last frames were all rejected (`'frames-dropped'`) or
  it lost its GPU context (`'context-lost'`). `released` lists what was released from the instance's
  own `prepared` handle instead of moved: `{ part, reason }`, with `'superseded'`, `'webkit'` or
  `'offline'` (after `startOffline()`, which keeps nothing); `[]` when nothing was.
- **After `capture-failed`** the internal stop keeps what it can with `keepModels` in the
  constructor, emits `keep-result`, and the next `stop()` returns that handle without emitting again.
  A `start()` without `stop()` in between releases it with `'superseded'`.
- **`disableLocalTranscription()`** with `keepModels` in the constructor keeps the speech model
  instead of releasing it: a later `enableLocalTranscription()` of the same session adopts it when the
  load options match and the gate allows, and `stop()` returns it. It is released as without the
  option on WebKit, after the speech worker or the last inference failed, when another speech model is
  already in use or loading, and always after a video-cost veto.
- Release a handle nobody will adopt with `kept.release()`.

**`level: 'cache'`** only fills the browser's caches — nothing is created in memory and no load attempt
is recorded in the memory ladder. The face's files go to the HTTP cache; the default `.task` is served
with `max-age=3600`, so "in cache" lasts about an hour before the browser revalidates it. On Safari and
iOS, speech is not prefetched in this version: the `stt-*` stages come out `skipped` with
`'unsupported'`, and the outcome is `'partial'` if the face was prepared. Elsewhere it needs the same
conditions as the prefetch above; when the onnxruntime files are not known as a pair, only the weights
are cached.

### `Kodec.cacheStatus()` — what is already downloaded

```js
const c = await Kodec.cacheStatus();   // or with the model / host options you will load
// { speechWeights, sttRuntime, faceModel, sttLibrary, visionRuntime }: 'cached' | 'not-cached' | 'unknown'
```

No network, no download. `speechWeights` and `sttRuntime` read the speech library's cache
(`transformers-cache`) with the same keys the prefetch writes. They are `'unknown'` without the Cache
API, with a `transformersUrl` other than the default, an injected module, a `wasmPaths` prefix on
WebGPU without JSPI, or a model whose file list is not known. A `wasmPaths` prefix is checked against
the pair Kodec would request under it; pass the `device` the session will use, since it defaults to
`'webgpu'` and a WASM session requests a different runtime. `faceModel`, `sttLibrary` and `visionRuntime` are always `'unknown'`:
they live in the HTTP cache, which a page cannot read. ⚠️ `'cached'` says what was there when asked, not
that it will stay: the browser can evict it.

### On WebKit, onnxruntime runs its plain WASM build

On Safari and every iOS browser, Kodec keeps onnxruntime on its plain WASM build even where the engine
reports JSPI, because the JSPI path is not yet verified there. `capabilities()` still reports `jspi`
(what the engine has) and adds `jspiHeldBack` and `jspiHeldBackBecause` (`'webkit'`, `'no-window'` or
`null`).

The speech prefetch is held back on the same engines, with or without JSPI:
`capabilities().transcription.speechPrefetchHeldBack` is `'webkit'`, `'no-window'` or `null`, and
`Kodec.speechPrefetchHeldBack()` gives the same answer synchronously, without waiting for the gate. Read
this one, not `jspiHeldBackBecause`, to know whether the engine holds the prefetch back — on a WebKit
without JSPI `jspiHeldBackBecause` is `null`. `null` means only that the engine does not hold it back;
the other conditions listed above still apply. To prepare only the face on Safari and iOS, call
`Kodec.prepare()` without `speech` when it is not `null`, and let `enableLocalTranscription()` load
speech when the session starts.

⚠️ **If you self-host onnxruntime with a `wasmPaths` prefix, serve under it the build Kodec uses:
`ort-wasm-simd-threaded.jspi.{mjs,wasm}` for WebGPU with JSPI, and `ort-wasm-simd-threaded.{mjs,wasm}`
for WASM and on Safari and iOS.** Kodec turns the prefix into that pair, so the prefetch,
`cacheStatus()` and the load request the same files, and checks both with a `HEAD` before loading. If
one answers 404, transcription fails with `code: 'stt-runtime-missing'`, carrying `url` (the missing
file), `status`, `variant` (`'jspi'` or `'plain'`) and `wasmPaths`, and a message that names the
file; its `stt-runtime` stage fails with `reason: 'network'`. A 410 counts as a 404; a `HEAD` that gets
no answer decides nothing, the check is skipped while the browser reports no connection, and a file
already in the library's cache is not checked. Hosting only the `.asyncify` pair is not enough. If WebGPU then fails to
start and the load falls back to WASM, it keeps the pair already checked. `Kodec.prepare({ level:
'cache' })` runs the same check: a missing file fails `stt-runtime` with `'network'`, the weights are
still cached, and the speech part is not ready. On WebGPU without JSPI the prefix is passed through as
is. Outside a
window (a `KodecTranscriber` inside your own worker) Kodec cannot tell the engine, so it does not use
JSPI and runs WASM.

## Processing a recorded video — offline capture (4.2.0)

`start(stream)` reads a live camera. **`startOffline()` + `processFrame()`** read a video that was
**recorded earlier**, one frame at a time, and produce the same `landmarks` and `packet` events a live
session would — so whoever consumes them cannot tell, and does not need to tell, whether a frame came from
a camera or from a file. The typical setup: a phone records the session, and later a processor (Chrome,
headless or not) decodes the file with WebCodecs and hands every frame to Kodec.

```js
import { Kodec } from '@neurologyca/kodec';

const kodec = new Kodec('', { skipWs: true, delegate: 'GPU' });   // pin the delegate: see below
kodec.addEventListener('landmarks', (e) => batch.push(e.detail));

await kodec.startOffline({ originEpochMs: recordingStartedAtEpochMs });
for await (const frame of decodedVideoFrames()) {          // VideoFrame from a VideoDecoder
  const ptsMs = (frame.timestamp - firstTimestamp) / 1000;  // position in the recording, ms
  const r = await kodec.processFrame(frame, ptsMs);         // { clientTsMs, faceDetected, faceLuma } | null
  frame.close();                                            // YOU close it — Kodec never does
}
kodec.stop();
```

`decodedVideoFrames()` is yours to write: WebCodecs decodes but does not demux, so you need a
demuxer (for example mp4box.js for MP4) to feed `EncodedVideoChunk`s to a `VideoDecoder`. This runs
in a browser — Chrome, headless included, served from a secure context — not in Node.js: it needs
`OffscreenCanvas` and loads MediaPipe from a URL.

### `startOffline({ originEpochMs })`

Starts **without a `MediaStream`**: no camera, no microphone. `originEpochMs` is the epoch ms at which
the recording started; it is required and must be a finite number (`TypeError` otherwise).

- **Events.** The same ones `start()` emits when the models have to load: `status: 'loading'`, then
  `delegate` (`'GPU'` or `'CPU'`), then `status: 'ready'`. If the models were already loaded it emits
  nothing — exactly like `start()`. There is no `'running'` status, live or offline.
- **No audio, and no `localStorage`.** Nothing is read from or written to `localStorage` by
  `startOffline()`, `processFrame()` or `stop()` — the memory ladder and the vetoes describe a *device that captures*, and there is none
  here. So `enableLocalTranscription()` rejects in this mode. (`capabilities()`
  and `canTranscribe()` still read it if you call them: they answer about the device.) `packet.audio` and
  `timeBase` start clean, even on an instance that ran a live session before.
- **No stall watchdog and no capture loop.** The caller sets the pace.
- **`stop()`** is the usual one: it releases the models and emits `status: 'stopped'`. A later
  `startOffline()` creates them again, with MediaPipe's tracking from scratch — so one instance can
  process several videos in a row, and the adaptive-gamma state of the previous video is forgotten.
- Calling `startOffline()` while running rejects with `Kodec already running`.

### `processFrame(frame, ptsMs)`

Processes ONE frame. `frame` is a `VideoFrame` (dimensions from `displayWidth`/`displayHeight`) or an
`ImageBitmap` (`width`/`height`).

- **It resolves AFTER this frame's `packet` and `landmarks` events have fired**, with
  `{ clientTsMs, faceDetected, faceLuma }`. That is the back-pressure: when the promise resolves, the frame is
  fully emitted, so closing a step right after the last frame cannot race it.
- **A frame with no face still emits `landmarks`**, with empty `landmarks` and `blendshapes` arrays,
  and resolves with `faceDetected: false`.
- **It resolves `null` when no event was emitted for the frame** — in practice because MediaPipe
  rejected it, which also emits `frame-dropped`.
- **Not reentrant: await each call.** Calling `processFrame()` from inside a `landmarks` or `packet`
  listener throws, because the result of the frame in flight would be overwritten.
- **The caller closes the `VideoFrame`.** `processFrame` never does.
- **`ptsMs` is the frame's position in the recording**, in ms, `>= 0`, and it **must increase
  by at least 0.001 ms (1 µs)** — MediaPipe's VIDEO mode demands increasing microseconds. A `ptsMs`
  that repeats, goes backwards or advances less throws `RangeError` **before** the frame reaches
  MediaPipe, and the session stays usable: the next frame is compared against the last one accepted.
  The step is counted on the timestamp MediaPipe receives, so in floating point a step of exactly
  0.001 ms can fall short and be rejected; the frames of a real video are milliseconds apart.
- **Frames must arrive upright: Kodec does not rotate.** A `VideoFrame` with a non-zero `rotation` or
  with `flip` is **rejected** (`Error: processFrame() does not rotate…`) rather than rotated, because the
  caller is expected to rotate already and doing it here too would rotate twice. If your file carries a
  rotation matrix, rotate the pixels first (for example, draw onto a canvas and pass an `ImageBitmap`).
  `meta.image_width`/`image_height` describe the frame as received.
- A closed `VideoFrame` (no dimensions) throws `TypeError`. Calling it without `startOffline()`, or after
  `stop()`, throws.
- **No fps grid.** Live capture drops frames that arrive faster than the `fps` cap; offline, every frame
  you pass is processed.

### The clock in offline mode

The clock is **the file's**, never the wall clock:

| Where | Value |
|---|---|
| `landmarks.clientTsMs` | `Math.round(originEpochMs + ptsMs)` |
| `landmarks.meta.client_ts_ms` | the same value — same variable, same line |
| `packet.t` | `(originEpochMs + ptsMs) / 1000`, **not rounded**: `t × 1000` equals `clientTsMs` to within 0.5 ms, as it does live |
| what MediaPipe receives | `ptsMs + 1` |

Processing a recorded video "in real time" through a live `<video>` would make *which* frames are
processed depend on the clock, and a hiccup in the processor would slip into the data. Here it cannot.

### Capture quality and `meta.capture`

- **`captureQuality.fps` is `null` throughout an offline session**, and no `capture-quality` event is
  emitted: it would measure the speed of whoever feeds the frames, not the rate of the recording.
  `captureQuality.capture` is `'offline'`.
- **`meta.capture`** (new in 4.2.0) declares where the frame came from: `'mstp'` or `'rvfc'` from a live
  camera, `'offline'` from a recorded file. It is **also present in live sessions** — additive, nothing
  that ignores it is affected.
- On the **KPN binary frame** the capture-route byte has no value for `offline`, so it travels as `0`
  (unknown). Giving it one would be a wire-format change, and the product path does not read the frame.

### What was measured

Indicatively, on a laptop with an integrated GPU in desktop Chrome, processing a phone recording —
720×1280 H.264, 600 frames — four times, with a new `Kodec` each pass:

- **Two passes with the same delegate give bit-identical landmarks and blendshapes** — on GPU and on CPU,
  600 of 600 frames, maximum difference 0.
- **GPU and CPU are not identical** (up to 0.0083 in landmarks, 0.22 in blendshapes). That is what
  `meta.delegate` declares. **Pin the delegate** (`delegate: 'GPU'` or `'CPU'`) if you compare or
  reprocess videos.
- **Cost of `processFrame`, face only**, excluding the first 10 frames: median **18.9–19.4 ms on GPU**
  (p90 23.0–23.2) and **25.4–27.5 ms on CPU** (p90 38.6–63.0). The first GPU frame pays the shader
  compilation (~2.4 s on a fresh page). In that video the adaptive gamma corrected 599 of 600 frames, and
  its cost is included. One video and two passes per point: read these as ranges, not as a figure.

## Where each field lives — six surfaces, and two of them fire once

**Read this before wiring anything.** The information that explains one session is spread across six
places, and no single one of them is enough. Wiring from the type declarations alone, four mistakes are
easy to make — and all four return `null` or `undefined`, never an error:

| what is easy to write | what exists | what happens |
|---|---|---|
| `kodec.captureRoute` | `kodec.captureQuality.capture` | `null` for the whole run — and the capture route is what distinguishes WebKit from Chromium |
| `enabled.executor`, `.modelName` | `backend`, `model` | the **executor**, the central datum, `null` always |
| `transcript.inferenceMs`, `.queueWaitMs`, `.deviceCostMs` | only on the `transcription-latency` event | the three of them `null`, exactly where the queue is measured |
| computing `latencyMs` by hand | the transcript already carries it | two numbers, one name, diverging with no warning |

| surface | what only lives there |
|---|---|
| `kodec.captureQuality` | measured fps, delegate, capture route, dropped frames |
| `local-transcription-enabled` event | `backend`, `model`, `dtype`, `language`, `languageSource`, `modelReason`, `artifact`, `usesWorker` |
| `transcript` event | `text`, `avgLogprob`, `startMs`/`endMs`, `spokenMs`, `closedBy`, `latencyMs` |
| `transcription-latency` event | `inferenceMs`, `queueWaitMs`, `deviceCostMs`, `thresholdMs`, `utteranceSeq` |
| `kodec.transcriptionStats` | `usesWorker`, `workerFailedBecause`, `workerBlockedByCsp`, `pending`, VAD counters |
| `kodec.transcriptionCutBy` | whether it was cut, when, why, against what threshold |

🔴 **Two of those events fire once and are never replayed.** `local-transcription-enabled` fires when
transcription starts; `transcription-latency` fires once per utterance. **Subscribe before you call**
— `addEventListener` before `enableLocalTranscription()`, not after. Subscribe late and you never get
them, and your report goes out with no executor, which is **indistinguishable from a device that does
not transcribe**.

✅ **Or do not wire any of it: `kodec.sessionReport()` returns all six, accumulated by Kodec.** That is
what turns "you had to be listening from before" into "ask at the end". It survives `stop()`, for the
same reason as `sessionSpeech()`: close the session, *then* ask — **except the capture route**
(`decisions.captureRoute`, `capture.route`), which `stop()` clears: read it before stopping, or from
`meta.capture` of any `landmarks` event.

```js
const r = kodec.sessionReport();
r.decisions.transcription.backend   // the executor, without having caught the one-shot event
r.capture.fps                       // 0 means measured and delivering nothing; null means unmeasured
r.latency.p50Ms                     // accumulated per utterance, paired by utteranceSeq
r.cutBy                             // null = measured, and it was not cut
```

⚠️ It is deliberately **not** a dump: what is not there stays on its own surface — the VAD counters in
`transcriptionStats`, the per-frame feature packet on the `packet` event. A report that returns
everything is one nobody reads.

## Transcription in detail

### Whether transcription was **cut**: `transcriptionCutBy`

Both guards can switch transcription off mid-session. Without a mark, a consumer receiving text that
covers the first 60 s of a 120 s session **cannot tell "the person stopped talking" from "Kodec stopped
transcribing"** — the text is clean and every field is populated.

```js
kodec.transcriptionCutBy
// null  → measured, and it was not cut
// { reason, when, atEpochMs, executor, utterancesBefore, magnitude, magnitudeMs, thresholdMs,
//   cutsTotal }
```

The same object also travels in `sessionSpeech().cutBy` and `transcriptionStats.cutBy` —
one definition, three surfaces.

⚠️ **`null` explicit, never absent.** `null` means "measured, and it was not cut"; an **absent** key
means a Kodec older than 2.2, which could not answer at all. Treating `undefined` and `null` alike
throws away the one distinction the field exists for.

⚠️ **`sessionSpeech()?.cutBy` is not the authoritative surface.** When the gate refuses up front
no transcriber ever exists, so that method returns `null` and the `?.` takes the mark with it — but that
case you already know, because `enableLocalTranscription()` returned `false` at the time. The invisible
case is the mid-session cut. Read the getter.

⚠️ **Two precedence rules make the `'at-the-gate'` invariant real rather than merely documented**, and
an integration that switches transcription on and off between the steps of a session triggers them
constantly: a gate refusal never overwrites a real mid-session cut (the refusal is that cut's
*consequence* — the guard stored a veto the gate then reads), and a transcription that actually starts
clears a previous refusal, never a real cut. So `when: 'at-the-gate'` **guarantees** there was no text
in the whole session, and `cutsTotal` counts cuts rather than refusals.

**Where it goes in what you send is your decision.** Keep it beside the transcribed text rather than
inside it, so a consumer can tell "nothing was said" from "transcription was cut".

`transcriptionStats.pending` sits beside it: how many utterances are waiting their turn. Without it
that could only be estimated by subtracting across two different objects, and it is the number that
**explains** a high latency — on a slow phone, inferences of 12–14 s can show latencies of 12–19 s,
and the difference is the queue.

### 🔴 The learning record, and what updating from before 2.1 resets

What Kodec learns about a device — configurations that killed the tab, measured video-cost vetoes — is
kept in `localStorage` under `kodec.stt.v4`. On a device that still holds the older `kodec.stt.v3` key,
**that key is deleted**. That is deliberate: every death recorded under v3 happened with the onnxruntime
binary that 2.1 replaced, so keeping them would leave devices that now work without voice forever.

**What that costs, so nobody is surprised:** a device with a *real* video-cost veto also loses it and will
retry transcription **once**. If the worker does not start there, it pays one more stall before vetoing
again. Capped at one session per device and origin.

### The onnxruntime binary, which is invisible from the API

`transformers.js` picks the onnxruntime binary by asking «is this Safari?» via `navigator.vendor` — which
**does not exist inside a Worker**. So in a worker that check is `false` in *every* browser, Safari
included, and the library would serve `.asyncify`: 23.57 MB that also rewrite the code, the binary
implicated in WebKit bug 304810. On recent iOS phones, changing only the
binary: **0 of 4 runs worked with the library's default, 7 of 7 with the plain one, with zero video
stalls.**

Nothing to do on your side — the worker derives the plain artefact's name from whatever the library
set. Three fields let a report say what actually ran:
`capabilities().transcription.effectiveExecutor`, `.artifactItWouldUse`, and `artifact` on
`local-transcription-enabled`.

### Two refusal reasons worth knowing

`'no-memory-to-learn'` is a value of `capabilities().transcription.blocker`; `'slow-transcription'` is a
reason on the `transcription-refused` event:

| value | what it means | what you do about it |
|---|---|---|
| `'no-memory-to-learn'` | Private mode: Kodec cannot record that a configuration killed the tab, so "dies once" would become "dies every session". **Only refused when the effective executor would be WASM** — over WebGPU there is not one measured death, so private mode still transcribes there. | Nothing. The device does video. |
| `'slow-transcription'` | Measured **during** the session: recognition costs more than the threshold on this device, so the text arrives too late to be useful. | Nothing — it switched itself off. Read `transcription-latency` if you want to know how close you were. |

`transcription` also carries `vetoReason` (`'stall'` \| `'latency'`), so a stored veto says which
magnitude produced it without parsing prose, and `riskAccepted` — see below.

### `transcription-latency`, on every utterance

It carries three magnitudes and **the distinction between them is the whole point**:

- `latencyMs` — what the person actually waited: the VAD's closing silence + **the queue** + the
  inference. This is the number to show a user.
- `deviceCostMs` — the same without the queue. **This is what the guard judges**, because the queue
  rises with the load of the moment: a recent phone that infers in 2,758–3,612 ms is perfectly
  usable, but with two utterances queued its total latency reaches 11,436 ms. Vetoing on that would
  switch off the voice during a burst of speech.
- `queueWaitMs` — how much was spent waiting behind other utterances. Not judged, but if it grows
  across a session this device cannot keep up with the speech.

Threshold **11,000 ms** with 2-of-3 hysteresis. ⚠️ It is a **chosen** number, not derived: 8,000
would exclude recent phones that work, and 12,000 would let through, in half its sessions, the kind
of slow phone the veto exists for.

### The transcript's `latencyMs` and `closedBy`

`closedBy` is `'silence'` \| `'max-length'` \| `'flush'`. Worth reading: a `spokenMs` equal to
`vad.maxUtteranceMs` is a **forced cut**, not a coincidence.

⚠️ **A VAD threshold pinned at its floor predicts neither outcome.** A session whose
`vadStats.threshold` sits at the exact 0.002 floor usually closes on silence normally, with no
`max-length` cut — but it can also have **zero** silence closes, every utterance ending `max-length`
or `flush`. And a threshold seven times above the floor (0.0139) can also force a cut. A candidate
mechanism, not a determined one: `_trackNoise()` only learns outside speech and `_learnFromStuck()`
only runs from inside a forced cut, so a high `noiseFloor` can be the **consequence** of forced cuts
rather than their cause.

### `allowWasmWorker` — transcribing where the gate refuses, without losing the safety nets

`false` by default: the gate requires WebGPU for everyone. But the criterion is a proxy, and a proxy
excludes devices that **can** — a phone without a WebGPU adapter is refused, yet some such phones run
9,181–12,993 ms inferences in the worker with **zero capture stalls**.

```js
await kodec.enableLocalTranscription({ allowWasmWorker: true, language: 'spanish' })
```

**And only that requirement is waived.** An exhausted memory ladder and a measured video-cost veto are
checked *before* it and keep blocking, and the in-session guard still switches transcription off if it
measures the cost. That is the difference from `device: 'wasm'`, which bypasses the veto as well — a
hammer, not a switch. Do not use it for this.

⚠️ **What you are accepting.** On a phone like that the text arrives 12–25 s late. And on some
adapter-less devices loading the weights inside the Worker can kill the tab, taking the video
with it. The ladder caps that at one session per device and origin.

**It promises a Worker, and keeps the promise.** If the inference Worker does not start (a
Content-Security-Policy without `blob:`, memory), transcription is **not** enabled instead of falling
back to the main thread, where WASM would block video for each whole inference: the promise resolves
`false`, an `error` with `code: 'wasm-needs-worker'` carries `workerFailedBecause` and
`workerBlockedByCsp`, and `transcriptionLoad.reason` is `'needs-worker'`.

If you use it, **keep `riskAccepted`**: both the gate and `capabilities().transcription` report
`riskAccepted: 'allowWasmWorker'`. Without it, a session from an adapter-less device that transcribes is
indistinguishable in your data from one that has WebGPU. And pass the same option to `capabilities()`, or
the diagnostic describes a different configuration from the one you are building.

### `transcriptionStats`: three fields worth knowing

- `transcriber.lostOnClose` — utterances queued or in flight when the session stopped, so never
  transcribed. Counted in the same tick as `stop()`, and after `stop()` no `transcript` is emitted.
  **Not** a failure, but it *is* lost text. Stopping mid-sentence gives 1 on a healthy device; a value
  that grows with the queue says this device cannot keep up with the speech.
- `workerBlockedByCsp` — `true` only when the worker failed because your CSP forbids `blob:`. It is
  separate from `workerFailedBecause` because it is the one cause you fix with a line of configuration
  instead of a different device.
- And the stats survive `stop()`, so the session where the guard switched the voice off is still
  explainable.

### 🔴 If you serve Kodec with a CSP, you need `blob:` in `script-src`

Not only in `worker-src`. `AudioWorklet.addModule()` is governed by `script-src`, and without it **the
audio worklet does not start — you lose every audio feature and the VAD**, silently. See `MinSpecs.md`.

## KPN Binary Frame Format

**Still built every frame, and still contract — but a transport nobody consumes today.** The
events-based path (`skipWs: true`) never asks for this frame: it builds its own JSON from the
`landmarks` event instead (see the [Integration guide](#integration-guide)). What follows is what
a WebSocket backend would decode if that transport is switched on.

Fixed **10,240 bytes** per frame. All multi-byte fields are little-endian.

| Offset | Size | Field | Type |
|--------|------|-------|------|
| 0 | 4 | magic `KPN\x00` | bytes |
| 4 | 4 | seq | uint32 |
| 8 | 8 | timestamp (Unix seconds) | float64 |
| 16 | 1 | face_detected | uint8 |
| 17 | 1 | gamma_applied | uint8 (0 = raw frame used, 1 = γ correction applied) |
| 18 | 1 | gamma_u8 | uint8 (encoded γ: `val = u8/255×3.9+0.1`; 0 when not applied) |
| 19 | 1 | wire version (5; **0 = frame predates versioning**) | uint8 |
| 20 | 5,736 | face: 478 landmarks × (x, y, z) | float32[1434] |
| 5,756 | 12 | face euler: pitch, yaw, roll (radians) | float32[3] |
| 5,768 | 12 | rPPG: G only (R=B=0, green-channel cardiac signal, normalized 0–1) | float32[3] |
| 5,780 | 872 | **audio block** (detail below) | — |
| 6,652 | 208 | face blendshapes 52× (MediaPipe order: `_neutral` first) | float32[52] |
| 6,860 | 1 | hand_count (0–2) | uint8 |
| 6,861 | 3 | padding | — |
| 6,864 | 512 | hand[0]: handedness(1)+pad(3)+confidence(4)+norm_lm(252)+world_lm(252) | — |
| 7,376 | 512 | hand[1]: same layout, zeroed if absent | — |
| 7,888 | 1 | body_detected | uint8 |
| 7,889 | 3 | padding | — |
| 7,892 | 528 | body norm landmarks: 33 × (x, y, z, visibility) | float32[132] |
| 8,420 | 396 | body world landmarks: 33 × (x, y, z) in metres | float32[99] |
| 8,816 | 20 | regional rPPG: forehead, left_cheek, right_cheek, nose, chin | float32[5] |
| 8,836 | 1 | audio AGC state — 0=unknown, 1=off, 2=on | uint8 |
| 8,837 | 1 | audio noise-suppression state — same encoding | uint8 |
| 8,838 | 1 | audio echo-cancellation state — same encoding | uint8 |
| 8,839 | 1 | audio trust — 1 only if AGC, NS **and** EC are all provably off | uint8 |
| 8,840 | 1 | face model state — 0=unknown, 1=off, 2=on. Always `on` | uint8 |
| 8,841 | 1 | hand model state — same encoding | uint8 |
| 8,842 | 1 | body model state — same encoding | uint8 |
| 8,843 | 1 | pad | uint8 |
| 8,844 | 1 | delegate — 0=unknown, 1=CPU, 2=GPU | uint8 |
| 8,845 | 1 | capture route — 0=unknown, 1=mstp, 2=rvfc | uint8 |
| 8,846 | 2 | measured fps ×100 — **0 means "not measured yet", not "zero fps"** | uint16 |
| 8,848 | 2 | frames dropped in the last ~1 s window | uint16 |
| 8,850 | 2 | frames dropped since `start()` (saturates at 65,535) | uint16 |
| 8,852 | 1,384 | reserved (zero-filled, ignored on decode, covered by the CRC) | — |
| 10,236 | 4 | CRC32 (IEEE 802.3, over bytes 0–10,235) | uint32 |

**Audio block detail** (872 bytes, offset 5,780):

| Sub-offset | Size | Field | Shape |
|------------|------|-------|-------|
| +0 | 320 | log mel filterbank energies (80–7600 Hz, log scale) | float32[80] |
| +320 | 160 | MFCC coefficients | float32[40] |
| +480 | 160 | delta MFCC (first-order difference) | float32[40] |
| +640 | 160 | delta-delta MFCC (second-order difference) | float32[40] |
| +800 | 12 | pitch: f0_hz, voiced (0/1), hnr_db | float32[3] |
| +812 | 8 | prosodic: jitter, shimmer | float32[2] |
| +820 | 20 | spectral: centroid_hz, spread_hz, rolloff_hz, flux, flatness | float32[5] |
| +840 | 20 | formants: f1_hz, f2_hz, f3_hz, bw1_hz, bw2_hz | float32[5] |
| +860 | 12 | legacy: energy (RMS), ZCR, VAD (0.0 or 1.0) | float32[3] |

Audio features are extracted from a 2048-sample analysis window (~43 ms at 48 kHz) via an inlined AudioWorklet. The worklet taps the existing `MediaStream` track — no additional permission prompt is triggered. Raw audio never leaves the device.

**Hand slot detail** (512 bytes each, two slots always present):

| Sub-offset | Size | Field |
|------------|------|-------|
| 0 | 1 | handedness: `0`=Left, `1`=Right, `255`=absent |
| 1 | 3 | padding |
| 4 | 4 | handedness confidence float32 |
| 8 | 252 | 21 hand landmarks × (x, y, z) float32 — `x`,`y` in [0,1]; `z` in width units |
| 260 | 252 | 21 world landmarks × (x, y, z) float32 — metres, wrist origin |

If a block's detected flag is `0`, that block is all zeros.

---

## The WebSocket transport (future)

**Today's path opens no network connection.** Kodec runs as `new Kodec('', { skipWs: true })`: it
sends no audio or video anywhere, only emits events carrying already-derived vectors, and it is
the integrator who decides what to do with them (batch them, send them to its own backend).

What follows describes what would travel **if you connect Kodec to a backend over
WebSocket** (`skipWs: false` plus a real URL) — the future, undated transport that the KPN format
belongs to.

KPN frames would be sent, plus the transcribed text if transcription is on. No raw audio or video
leaves the browser — only pre-computed feature vectors. The MediaPipe models you enabled and the
AudioWorklet DSP pipeline run regardless of whether that WebSocket is in use.

---

## WebSocket Server (Python)

**This documents the future WS transport, and the package ships no server at all.** The snippet
below is a minimal reference decoder for the [KPN Binary Frame Format](#kpn-binary-frame-format). An
integrator does not need any of this to use Kodec today: see the
[Integration guide](#integration-guide) for the events-based path.

Install dependencies:
```
pip install websockets numpy
```

Minimal listener — decodes a KPN frame the way a WebSocket backend would, if one is connected:

```python
import asyncio, struct, zlib
import numpy as np
import websockets

FRAME_SIZE = 10240
MAGIC      = b'KPN\x00'
_AQ        = {0: 'unknown', 1: 'off', 2: 'on'}   # audio-processing state; 0 = nothing declared

def decode_kpn(raw: bytes) -> dict | None:
    if len(raw) != FRAME_SIZE or raw[:4] != MAGIC:
        return None
    crc_recv, = struct.unpack_from('<I', raw, 10236)
    if (zlib.crc32(raw[:10236]) & 0xFFFFFFFF) != crc_recv:
        return None

    seq, = struct.unpack_from('<I', raw, 4)
    ts,  = struct.unpack_from('<d', raw, 8)
    face = bool(raw[16])
    gamma_applied = bool(raw[17])
    gamma_val     = round(raw[18] / 255 * 3.9 + 0.1, 2) if gamma_applied else 0.0

    face_lm     = np.frombuffer(raw[20:5756],   dtype=np.float32).copy().reshape(478, 3)
    face_euler  = np.frombuffer(raw[5756:5768], dtype=np.float32).copy()
    rppg        = np.frombuffer(raw[5768:5780], dtype=np.float32).copy()

    # Audio block (offset 5780, 872 bytes)
    mel         = np.frombuffer(raw[5780:6100],  dtype=np.float32).copy()        # (80,)
    mfcc        = np.frombuffer(raw[6100:6260],  dtype=np.float32).copy()        # (40,)
    delta       = np.frombuffer(raw[6260:6420],  dtype=np.float32).copy()        # (40,)
    ddelta      = np.frombuffer(raw[6420:6580],  dtype=np.float32).copy()        # (40,)
    pitch       = np.frombuffer(raw[6580:6592],  dtype=np.float32).copy()        # [f0, voiced, hnr]
    prosodic    = np.frombuffer(raw[6592:6600],  dtype=np.float32).copy()        # [jitter, shimmer]
    spectral    = np.frombuffer(raw[6600:6620],  dtype=np.float32).copy()        # [centroid, spread, rolloff, flux, flatness]
    formants    = np.frombuffer(raw[6620:6640],  dtype=np.float32).copy()        # [f1, f2, f3, bw1, bw2]
    audio_leg   = np.frombuffer(raw[6640:6652],  dtype=np.float32).copy()        # [energy, zcr, vad]

    blendshapes = np.frombuffer(raw[6652:6860], dtype=np.float32).copy()

    hand_count = raw[6860]
    hands = []
    for i in range(2):
        base = 6864 + i * 512
        side        = raw[base]
        confidence, = struct.unpack_from('<f', raw, base + 4)
        norm_lm     = np.frombuffer(raw[base +   8 : base + 260], dtype=np.float32).copy().reshape(21, 3)
        world_lm    = np.frombuffer(raw[base + 260 : base + 512], dtype=np.float32).copy().reshape(21, 3)
        hands.append({
            'present':    side != 255,
            'handedness': 'Right' if side == 1 else 'Left' if side == 0 else None,
            'confidence': confidence,
            'landmarks':  norm_lm,
            'world':      world_lm,
        })

    body       = bool(raw[7888])
    body_norm  = np.frombuffer(raw[7892:8420], dtype=np.float32).copy().reshape(33, 4)
    body_world = np.frombuffer(raw[8420:8816], dtype=np.float32).copy().reshape(33, 3)
    rppg_rgn   = np.frombuffer(raw[8816:8836], dtype=np.float32).copy()  # [forehead, left_cheek, right_cheek, nose, chin]
    aq         = raw[8836:8840]                                          # agc, ns, ec, trust
    models     = raw[8840:8843]                                          # face, hands, body — same 0/1/2 encoding
    delegate   = raw[8844]                                               # 0=unknown 1=CPU 2=GPU
    fps        = struct.unpack_from('<H', raw, 8846)[0] / 100 or None     # None = not measured
    # bytes 8852..10236 are reserved (zero-filled) — skip them; the CRC covers them anyway

    return {
        'seq': seq, 't': ts, 'face': face,
        'landmarks':  face_lm,      # (478, 3)
        'euler':      face_euler,   # [pitch, yaw, roll] radians
        'rppg':       rppg,         # [0, G, 0] — green channel only (global)
        'rppg_regions': {           # landmark-ROI green channel per region
            'forehead':    rppg_rgn[0], 'left_cheek':  rppg_rgn[1],
            'right_cheek': rppg_rgn[2], 'nose':        rppg_rgn[3], 'chin': rppg_rgn[4],
        },
        'audio_quality': {          # 0=unknown, 1=off, 2=on
            'agc': _AQ[aq[0]], 'ns': _AQ[aq[1]], 'ec': _AQ[aq[2]],
            'trust': bool(aq[3]),   # False -> energy/shimmer not comparable across sessions
        },
        'models': {                 # 0=unknown, 1=off, 2=on — 'off' means "did not look", not "found nothing"
            'face': _AQ[models[0]], 'hands': _AQ[models[1]], 'body': _AQ[models[2]],
        },
        'capture_quality': {
            'delegate': {0: 'unknown', 1: 'CPU', 2: 'GPU'}.get(delegate, 'unknown'),
            'fps':      fps,        # None = not measured yet, never "zero fps"
        },
        'gamma':      {'applied': gamma_applied, 'val': gamma_val},
        'mel':        mel,          # (80,)  log mel energies
        'mfcc':       mfcc,         # (40,)
        'delta':      delta,        # (40,)
        'ddelta':     ddelta,       # (40,)
        'f0':         pitch[0],     # Hz
        'voiced':     bool(pitch[1]),
        'hnr':        pitch[2],     # dB
        'jitter':     prosodic[0],
        'shimmer':    prosodic[1],
        'centroid':   spectral[0],  # Hz
        'spread':     spectral[1],  # Hz
        'rolloff':    spectral[2],  # Hz
        'flux':       spectral[3],
        'flatness':   spectral[4],
        'f1': formants[0], 'f2': formants[1], 'f3': formants[2],
        'bw1': formants[3], 'bw2': formants[4],
        'energy':     audio_leg[0],
        'zcr':        audio_leg[1],
        'vad':        bool(audio_leg[2]),
        'blendshapes': blendshapes, # (52,) 0–1, MediaPipe order (_neutral first)
        'hand_count': hand_count,
        'hands':      hands,
        'body':       body,
        'body_norm':  body_norm,    # (33, 4) x,y,z,visibility
        'body_world': body_world,   # (33, 3) metres
    }

async def handler(ws):
    async for raw in ws:
        if not isinstance(raw, bytes):
            continue
        frame = decode_kpn(raw)
        if frame is None:
            continue
        # your logic here

async def main():
    async with websockets.serve(handler, 'localhost', 8080):
        await asyncio.Future()

asyncio.run(main())
```

---

## Signals

What you would have after decoding a KPN frame, if a WebSocket backend is consuming it. In the
events path used today, the same face and audio signals arrive through the `landmarks` and
`packet` events documented above instead.

| Signal | Shape | Description |
|--------|-------|-------------|
| `landmarks` | `(478, 3)` | Face landmarks. **`x` and `y` are fractions of the frame [0, 1]; `z` is not.** See below |
| `blendshapes` | `(52,)` | Blendshape scores 0–1 in MediaPipe's order (`_neutral`, browDownLeft … noseSneerRight) |
| `euler` | `(3,)` | Head orientation — pitch, yaw, roll in radians (ZYX Euler) |
| `rppg` | `(3,)` | Global green-channel cardiac signal — `rppg[1]` is the meaningful value; `rppg[0]` and `rppg[2]` are always 0 |
| `rppg_regions` | `dict` | Regional green-channel cardiac signal: `forehead`, `left_cheek`, `right_cheek`, `nose`, `chin` — each normalized [0, 1] |
| `gamma` | `dict` | `{'applied': bool, 'val': float}` — γ correction metadata for the frame |
| `audio_quality` | `dict` | `agc`, `ns`, `ec` as `'unknown'` / `'off'` / `'on'`, and `trust` — `True` only if all three are provably off. Gate absolute-intensity features (`energy`, `shimmer`) on it |
| `models` | `dict` | `face`, `hands`, `body` as `'unknown'` / `'off'` / `'on'`. `'off'` means the model did not run, not that it found nothing |
| `capture_quality` | `dict` | `delegate` (`'CPU'` / `'GPU'` / `'unknown'`) and measured `fps` — `None` means not measured yet, never zero fps |
| `mel` | `(80,)` | Log mel filterbank energies, 80 bands 80–7600 Hz |
| `mfcc` | `(40,)` | MFCC coefficients (DCT of log mel) |
| `delta` | `(40,)` | First-order MFCC difference (velocity) |
| `ddelta` | `(40,)` | Second-order MFCC difference (acceleration) |
| `f0` | scalar | Fundamental frequency in Hz; 0 if unvoiced |
| `voiced` | bool | Voicing flag |
| `hnr` | scalar | Harmonics-to-noise ratio in dB |
| `jitter` | scalar | YIN aperiodicity, not period jitter (lower = more periodic; 0 when unvoiced — gate on `voiced`) |
| `shimmer` | scalar | Cycle-to-cycle amplitude variation |
| `centroid` | scalar | Spectral centroid in Hz |
| `spread` | scalar | Spectral spread (std dev) in Hz |
| `rolloff` | scalar | Frequency below which 85% of spectral energy lies, in Hz |
| `flux` | scalar | Spectral flux (frame-to-frame change) |
| `flatness` | scalar | Spectral flatness (Wiener entropy, 0–1) |
| `f1` / `f2` / `f3` | scalar | Formant frequencies in Hz (LPC-based) |
| `bw1` / `bw2` | scalar | Formant bandwidths in Hz |
| `energy` | scalar | RMS amplitude |
| `zcr` | scalar | Zero-crossing rate |
| `vad` | bool | Voice activity |
| `hands[i]['landmarks']` | `(21, 3)` | Hand landmarks — same convention as the face: `x`,`y` in [0, 1], `z` in width units relative to the wrist |
| `hands[i]['world']` | `(21, 3)` | Hand landmarks in metres, wrist as origin |
| `hands[i]['handedness']` | `str` | `'Left'` or `'Right'` (camera perspective) |
| `body_norm` | `(33, 4)` | Body landmarks — `x`,`y` in [0, 1], `z` in width units relative to the hips, plus a visibility score |
| `body_world` | `(33, 3)` | Body landmarks in metres, hip as origin |

### ⚠️ How to read `z` — this one is expensive to get wrong

Kodec passes MediaPipe's coordinates through untouched, which means:

- **`x` is a fraction of the frame WIDTH and `y` a fraction of its HEIGHT**, both roughly in
  [0, 1]. They are normalised against *different* denominators, so a landmark pair is only
  isotropic once you multiply back by the actual resolution.
- **`z` is NOT in [0, 1].** It is a depth offset in units of image **width**, centred near the
  head (for the face) or the wrist/hips (hands/body), and it is **routinely negative**.

Getting this wrong is silent and costly: treating `z` as normalised image space **degrades any
downstream model** trained on the real convention. Nothing crashes — the model just quietly gets
worse.

Because `z` scales with width while `y` scales with height, **you cannot reconstruct a
bbox-relative space without knowing the resolution**, and `z` ends up compressed by H/W if you
assume a square frame. That is why the `landmarks` event carries a `meta` block declaring the
resolution and the convention — see [The `landmarks` event](#the-landmarks-event) above.
