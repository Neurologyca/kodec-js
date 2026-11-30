# Changelog

All notable changes to `@neurologyca/kodec` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [5.1.0] - 2026-11-30

### Added

- **`faceLuma`: the luminance of the face, per frame.** The `landmarks` event carries
  `faceLuma: { median, gamma, corrected } | null` at its root, `packet.face.luma` carries the same value,
  and so does what `processFrame()` resolves with. `median` is the median BT.601 luma (0–255) of the face
  crop before any correction, `gamma` the gamma it would call for, and `corrected` whether the frame was
  gamma-corrected before MediaPipe saw it. It is the median the adaptive gamma already computed to decide,
  so it adds no per-frame cost. `null` means there is no reading — no face in the previous frame — never "dark".
  Nothing changes in the KPN frame.

### Fixed

- **The type of the internal `gammaForFace()` described a function that does not exist.** `kodec.d.ts`
  declared a `{ originX, originY, width, height }` box and a `{ median, gamma } | null` result; the code
  takes `{ x, y, w, h }` and returns the gamma as a number. The declaration now matches the code, and the
  median with the gamma is the new internal `faceLuma()`.

## [5.0.2] - 2026-11-27

### Fixed

- **`cacheKeysFor()` no longer takes quadratic time on a URL part with many repeated slashes.** It removed the
  trailing slashes of each part with a regular expression whose cost grows with the square of the number of
  consecutive `/` followed by another character (about a second for 60 000 of them). It now runs in linear time and
  builds the same keys. The parts come from the page's own configuration (`modelHost`, the path template, the model
  name), not from the person using it.

## [5.0.1] - 2026-11-27

### Fixed

- **A false memory-ladder death could leave a healthy device without transcription.** Reading the
  learned state while the speech model was loading — `learnedState()`, `capabilities()`,
  `canTranscribe()`, `safeConfiguration()`, or `start()` on another instance in the same page —
  recorded the load still in progress as a death of the tab. The load then finished normally, but the
  next session reported `'ladder-exhausted'` and did not transcribe again on that device and origin.
  The attempt now carries the identity of the page load that made it, and an attempt of the current
  load stays in flight (`attemptInFlight: true`) instead of being recorded. Deaths of an earlier load,
  including those recorded by 5.0.0, are interpreted as before.

### Changed

- Documentation: a death recorded by 5.0.0 can be false, it is not erased automatically, and
  `forgetMemoryLimit()` — which erases the whole record, video-cost veto included — belongs behind an
  explicit action by the person. A duplicated tab, a window opened with `opener` and a same-origin
  iframe share the tab's identity, so a reading in one while another is loading can still record a
  false death; this is documented as a known limit.

## [5.0.0] - 2026-11-19

First public release on npmjs.com. Versions 1.x–4.x were distributed privately; if you are coming
from one of them, read **Upgrading from 4.x** below.

### Added

- **The package**: a single self-contained ES module (`kodec.js`) with its TypeScript declarations
  (`kodec.d.ts`), no build step and no dependencies. It loads directly in the browser through one
  import-map entry, or through any bundler. Install it with `npm install @neurologyca/kodec`, with no
  access token.
- **What it captures**, on the device, delivered as events:
  - face landmarks (478), ARKit blendshapes (52) and head pose from MediaPipe, on the GPU delegate when
    available; hands and body pose are optional and **off by default**;
  - a remote-photoplethysmography signal (green channel) sampled from the face;
  - acoustic features computed by an inlined `AudioWorklet`: energy, pitch, jitter, shimmer, HNR,
    formants, mel and MFCC with deltas, and a voice-activity flag;
  - optional on-device transcription (`enableLocalTranscription()`), gated by what the device can
    sustain without degrading the video, with a voice-activity detector, a confidence filter and a
    repetition-loop filter.
- **Offline processing** of a recorded video, frame by frame (`startOffline()` / `processFrame()`).
- **Model loading you can control**: `Kodec.prepare()` loads the face and speech models before any
  session or camera, and `new Kodec(endpoint, { prepared })` adopts them; `stop({ keepModels })` hands
  them to the next instance. Loads accept an `AbortSignal`, a timeout and a stall threshold, and every
  stage is reported by the `load-stage` event. `Kodec.cacheStatus()` says what the browser already
  holds.
- **Pinned and verified model downloads.** The speech model is requested at a fixed revision. The
  MediaPipe `.task` files and the speech weights fetched by the prefetch are checked against a SHA-384
  shipped in `kodec.js` (`MODEL_INTEGRITY`); a file that does not match is rejected with
  `reason: 'integrity'` and is not loaded by any other route. Where the prefetch does not run (Safari
  and iOS, an injected `transformers` module, no Cache API or no room for the weights) the speech
  weights are downloaded without that check, and the voice-activity model is never checked.
  Self-hosted models are not checked: if you self-host the models, you verify them.
- **Diagnostics**: `capabilities()`, `canTranscribe()`, `sessionReport()`, `captureQuality`,
  `transcriptionStats`, `transcriptionLoad`, and the `capture-quality`, `audio-quality`,
  `frame-dropped`, `capture-stalled` and `transcription-*` events.
- An optional fixed-size binary frame (KPN, 10,240 bytes, wire version 5) for a WebSocket transport.
- `SECURITY.md` (how to report a vulnerability) and `THIRD-PARTY-NOTICES.md` (the components Kodec
  downloads at runtime, with their versions and licences).

### Upgrading from 4.x

- **Install from npmjs.com.** `npm install @neurologyca/kodec` needs no token and no registry entry
  for the `@neurologyca` scope. Remove any `@neurologyca:registry` line that points elsewhere.
- **Licence**: proprietary, see `LICENSE`.
- **`skipWs` now defaults to `true`.** Passing an endpoint is no longer enough to open the WebSocket:
  pass `skipWs: false` as well. Kodec logs a warning when it receives an endpoint without an explicit
  `skipWs`. Integrations that already pass `skipWs: true` are unaffected.
- **The two opt-in raw-audio streaming channels are gone**, with their enable and revoke methods,
  their four events and the anchor field they added to `timeBase` (`timeBase` itself stays). No raw
  audio leaves the device through Kodec.
- **Fourteen exports are now marked `@internal`** in `kodec.d.ts`: `markAttempt`, `markSurvived`,
  `saveVideoVeto`, `recordWorstMeasurement`, `STT_WORKER_SRC`, `makeMeter`, `registryKey`, `tabNonce`,
  `expectedArtifact`, `makeModelProgress`, `judgeWithHysteresis`, `stallMeter`, `gammaForFace` and
  `applyGammaLut`. Nothing changes at runtime, but they are not stable API.
- **Self-hosting onnxruntime with a `wasmPaths` prefix requires the build Kodec uses**:
  `ort-wasm-simd-threaded.jspi.{mjs,wasm}` on WebGPU with JSPI, `ort-wasm-simd-threaded.{mjs,wasm}`
  on WASM and on Safari and iOS. Hosting only the `.asyncify` pair fails with
  `code: 'stt-runtime-missing'`.
- **The documents moved.** English is the main language; Spanish lives next to it as `X.es.md`.

  | 4.x | 5.0.0 |
  |---|---|
  | `Kodec Documents/README.md` | `docs/README.md` |
  | `Kodec Documents/README-ES.md` | `docs/README.es.md` |
  | `Kodec Documents/SIGNALS.md` | `docs/SIGNALS.md` |
  | `Kodec Documents/SIGNALS-ES.md` | `docs/SIGNALS.es.md` |
  | `Kodec Documents/MinSpecs.md` | `docs/MinSpecs.md` |
  | `Kodec Documents/CAPTURE-SPEC.md` (Spanish) | `docs/CAPTURE-SPEC.es.md`, in English `docs/CAPTURE-SPEC.md` |
  | `Kodec Documents/PRIVACIDAD-Y-DATOS.md` | `docs/PRIVACY.es.md`, in English `docs/PRIVACY.md` |
  | `README.md` (Spanish) | `README.es.md`, in English `README.md` |

  Two internal documents that travelled in the 4.x tarballs are no longer shipped; what they held for
  integrators is in the **Integration guide** of `docs/README.md`.
- **The speech model is downloaded again, once.** It is now requested at a pinned revision, so the
  ~145 MB of weights cached by 4.x under the moving `main` branch are not reused: they are downloaded
  once more. Outside Safari and iOS, where Kodec prefetches the weights, the old cache entries are
  deleted; elsewhere they stay until the browser evicts them. The MediaPipe `.task` files are
  unchanged.
- **Defects fixed since 4.x** that are most likely to have affected you:
  - **2.1.0 – 4.0.1: no transcription with a minified bundle.** Every inference in the worker threw,
    silently. Fixed in 4.0.2.
  - **≤ 4.2.1: capture fails to start with webpack** (`Cannot find module '…/vision_bundle.mjs'`).
    Fixed in 4.2.2.
  - **Before 4.1.2: long continuous answers lost their tail** (45–60 s stretches of uninterrupted
    speech). Fixed in 4.1.2.
  - **Before 4.1.3: the confidence filter could discard real speech** on forced 15 s cuts.
  - **Before 4.0.0: a healthy device could be vetoed from transcription permanently** after two
    repetition loops. Use `forgetVideoVeto()` to lift a video-cost veto, not `forgetMemoryLimit()`.
  - **≤ 4.2.0: a second live session on the same instance inherited the first one's gamma and audio**
    for its first frames. Fixed in 4.2.1.
  - **2.0.0: declared optional peer dependencies installed ~375 MB** that the module never imports.
    Fixed in 2.0.1.
  - **Documentation before 2.1.0 recommended a Content Security Policy that blocks the audio
    worklet** (`blob:` in `worker-src` only). `AudioWorklet.addModule()` is governed by `script-src`:
    without `blob:` there, every audio feature and the VAD are lost. See `docs/MinSpecs.md`.

### Upgrading from a 5.0.0 pre-release

The 5.0.0 pre-releases were distributed privately. Everything in **Upgrading from 4.x** that they already
had stays as it was; what changes from the last of them is this:

- **Install from npmjs.com.** Remove the `@neurologyca:registry` line from your `.npmrc`, and from the
  `~/.npmrc` of your user if you added it there: `npm config get @neurologyca:registry` must print
  `undefined` or `https://registry.npmjs.org/`.
- **Licence**: the Neurologyca SDK License 1.0, see `LICENSE`.
- **The documents moved**, to the paths of the table above (`docs/README.md` and the rest; Spanish in
  `X.es.md`).
- **The MediaPipe `.task` files, and the speech weights fetched by the prefetch, are verified with
  SHA-384**, and a file that does not match is rejected with `reason: 'integrity'` and not loaded by any
  other route. Not on Safari and iOS, where the prefetch does not run, nor for the voice-activity
  model. For the face, the `load-stage` event reports
  `face-asset` and `start()` rejects. For the voice, `enableLocalTranscription()`
  rejects and `transcriptionLoad` reads `{ stage: 'stt-weights', reason: 'integrity' }`. New exports:
  `WHISPER_REVISION`, `MODEL_INTEGRITY` and `integrityFor()`.
- **The speech model is requested at a pinned revision**, so its ~145 MB are downloaded once more. Outside
  Safari and iOS the entries cached under the moving `main` branch are deleted; elsewhere they stay until
  the browser evicts them. With a custom `modelHost` the revision is not pinned and nothing is verified:
  you serve the files, you verify them.
- **`engines.node` goes from `>=18` to `>=22.12`.** It concerns tooling that loads the package in Node; the
  browser requirements do not change.
- **The documented size of the speech weights goes from 136 to 145 MB.** The download did not grow: 145 MB
  is the sum of the pinned files in decimal megabytes, the unit of the download progress.
