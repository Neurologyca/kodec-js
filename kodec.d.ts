/**
 * Type declarations for @neurologyca/kodec.
 *
 * Hand-written on purpose: the package ships `kodec.js` as plain ESM with no build step,
 * so there is no `tsc` to generate these. They describe the public surface of `kodec.js`;
 * anything reachable from the module and not declared here is internal and carries no
 * stability guarantee.
 */

/**
 * The PACKAGE version. **Not** `KPN_WIRE_VERSION`, which is the frame format's and moves on its own.
 *
 * Put it in any report or log you keep: without it there is no way to tell later which version
 * produced the data, short of reading `node_modules/@neurologyca/kodec/package.json`. It always
 * equals the package's `package.json` version.
 */
export const VERSION: string;

/** Fixed size of a KPN binary frame, in bytes. */
export const FRAME_SIZE: 10240;

/**
 * The STT Worker's source, as a string. `init()` turns it into a Blob.
 * @internal Not stable API: it may change or disappear in any release.
 */
export const STT_WORKER_SRC: string;

/**
 * The gamma that would bring the median luma of the face crop to mid-grey (0.1–4.0). An empty crop
 * gives the gamma of a mid-grey median (128), which never corrects. The decision to actually correct
 * is taken using the PREVIOUS frame's bbox.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function gammaForFace(imageData: ImageData, bbox: { x: number; y: number; w: number; h: number }): number;

/**
 * Median luma (0–255, unrounded) of the face crop and the gamma it would call for; `null` when the
 * crop has no pixels. What feeds {@link FaceLuma}.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function faceLuma(imageData: ImageData, bbox: { x: number; y: number; w: number; h: number }):
  { median: number; gamma: number } | null;

/**
 * Applies gamma through a 256-entry lookup table, not `Math.pow` per channel.
 *
 * Each channel is an integer 0–255, so there are only 256 possible outputs. The table is verified
 * byte-for-byte against `Math.pow`: the corrected image is MediaPipe's INPUT, so a
 * ±1 drift moves the landmarks.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function applyGammaLut(imageData: ImageData, gamma: number): void;

/**
 * Silero VAD as a per-utterance gate. **Off by default**: it is here so its criterion can be compared
 * against the VAD's own `minVoicedRatio` over the same audio, and so the question of whether its
 * 2.2 MB add anything the autocorrelation does not give for free can be settled with data.
 *
 * It reuses the onnxruntime session transformers.js already loaded, so the cost is only the model.
 */
export class SileroGate {
  static readonly DEFAULT_URL: string;
  constructor(opts?: { url?: string; threshold?: number; minRatio?: number });
  readonly url: string;
  readonly threshold: number;
  readonly minRatio: number;
  init(liveSession: unknown, Tensor: unknown): Promise<boolean>;
  probabilities(pcm16k: Float32Array): Promise<number[]>;
  /** Releases the onnxruntime session. Idempotent. */
  release(): Promise<void>;
  /** The verdict that travels in the `transcript` event's `silero` field. */
  judge(pcm16k: Float32Array): Promise<{ windows: number; voiced?: number; ratio: number | null;
                                         mean: number | null; max: number | null;
                                         accepted: boolean }>;
}

/**
 * The `logits_processor` that measures `avg_logprob` without a second pass.
 *
 * transformers.js does not expose `output_scores` —there is a `// TODO: scores, logits` in
 * `modeling_utils.js`— but it does forward `logits_processor` to `generate`, and with greedy decoding
 * the chosen token's logprob is exactly `max − logsumexp`. One pass, no allocation.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function makeMeter(specialLimit?: number):
  { processor: (inputIds: unknown, logits: unknown) => unknown;
    readonly result: number | null; readonly tokens: number };

/**
 * The `logits_processor` that ends a generation early: once `shouldCut()` returns `true`, the
 * end-of-text token is the only one left and the model stops at the next step. `cut` says whether it
 * fired.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function makeCutter(eosId: number, shouldCut: () => boolean):
  { processor: (inputIds: unknown, logits: unknown) => unknown; readonly cut: boolean };

/**
 * Which onnxruntime artefact would be used with that executor: `'plain'`, `'from-library'`,
 * `'explicit'` or `'webgpu'`. Asked BEFORE loading, so a tab death can be attributed to a binary.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function expectedArtifact(device: 'webgpu' | 'wasm' | null,
                                 wasmPaths?: unknown): string | null;

/**
 * Opens an attempt in the memory ladder's record: if the process dies along the way, the orphaned mark
 * is the only signal available — on iOS a memory-pressure failure kills the tab with no exception.
 *
 * ⚠️ An attempt shorter than one second does NOT count as a device death: ORT fails its memory
 * reservation at 250–550 ms, and under a second there has not been time to even ask for the weights.
 * That discount does not apply to an attempt marked after the weights were downloaded
 * (`desde: 'pre-pipeline'`): what follows the mark there is the memory reservation itself.
 *
 * Returns the attempt's id for `markSurvived(id)`, or `null` when there is no storage.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function markAttempt(rung: number, ctx?: { models?: object | null; artifact?: string | null;
                                                  executor?: string | null;
                                                  desde?: 'pre-descarga' | 'pre-pipeline' }): string | null;

/**
 * Closes the in-flight attempt. **It does not erase what was learned**: a death is permanent in
 * `murioEn`.
 *
 * 🔴 Clearing the whole record here would make a memory-tight device crash on **alternate sessions,
 * indefinitely**: die at rung 0 → degrade → survive at rung 1 → record cleared → back to rung 0 → die
 * again.
 *
 * With an `id` it closes only the attempt that `markAttempt()` opened with that id: a load that
 * comes back late cannot close the attempt of the one that came after it. An attempt recorded
 * without an id is closed as before.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function markSurvived(id?: string | null): void;

/**
 * Wire format version, carried in byte 19 of every frame header.
 * A decoder reading `0` there is looking at a frame from a client that predates versioning.
 */
export const KPN_WIRE_VERSION: 5;

// ── Speech-to-text building blocks ───────────────────────────────────────────
// Exported because they are pure, framework-free code, useful on their own. The supported
// entry point is `Kodec.enableLocalTranscription()`.

export interface VadOptions {
  sampleRate?: number;
  frameMs?: number;
  /**
   * Fixed RMS threshold. `null` (the default) tracks the background noise floor instead,
   * which is what a microphone without AGC needs — a fixed threshold assumes an input gain
   * nobody guarantees, and on a quiet mic it may never be crossed.
   */
  energyThreshold?: number | null;
  silenceMs?: number;
  /** Utterances shorter than this are dropped. Defaults to 150 ms: "yes"/"no" are signal. */
  minSpeechMs?: number;
  maxUtteranceMs?: number;
  /** How many times the noise floor counts as speech. */
  noiseRatio?: number;
  /** Absolute floor; below this is quantisation noise. */
  minThreshold?: number;
  /**
   * Exit ratio of the hysteresis gate: once in speech, RMS must fall below `threshold * exitRatio`
   * to be read back as silence. Default `0.6`.
   *
   * ⚠️ **Do not lower this.** It turns forced cuts into premature mid-word cuts, and it is not yet
   * known why the input never falls below ~1.8× the noise floor.
   */
  exitRatio?: number;
  /**
   * Called when the anti-stuck guard discards audio instead of emitting it — after three
   * consecutive forced cuts (`maxUtteranceMs`) with no pause between them, the VAD concludes it was
   * not speech. The audio never reached a transcription model, so there is nothing to hand back but
   * how much was lost.
   *
   * **A forced cut whose window passes the voicedness gate (`minVoicedRatio`) is speech and does
   * not count**, so a person who speaks for a long stretch without pausing is not thrown away. With
   * `minVoicedRatio: 0` there is nothing to tell voice from continuous noise, and cuts are counted as before.
   */
  onDiscard?: (info: { reason: 'anti-stuck'; discardedAudioMs: number }) => void;
}

/** An utterance, with the sample positions that let it be placed in time. */
export interface VadUtterance {
  samples: Float32Array;
  startSample: number;
  endSample: number;
}

export class VadChunker {
  constructor(opts?: VadOptions);
  /** RMS threshold currently in force. */
  readonly threshold: number;
  /** Exit ratio of the hysteresis gate — see `VadOptions.exitRatio`. Default `0.6`. */
  readonly exitRatio: number;
  readonly stats: { utterances: number; discardedShort: number; discardedNoise: number; framesSeen: number; voicedFrames: number };
  /** Push mono PCM. Returns any utterances the push completed. */
  push(samples: Float32Array): VadUtterance[];
  /** Close the stream, returning the utterance in flight if it is long enough. */
  flush(): VadUtterance | null;
}

/** Linear-interpolation resample of mono PCM to 16 kHz. */
export function resampleTo16k(samples: Float32Array, srcRate: number): Float32Array;

/** MFCC-statistics embedding of an utterance, used for speaker assignment. */
export function embedUtterance(samples: Float32Array, sampleRate?: number): Float32Array;

export class OnlineDiarizer {
  constructor(opts?: { threshold?: number; maxSpeakers?: number });
  /** Assign a speaker id to an utterance, creating one if it matches nobody so far. */
  assignUtterance(samples: Float32Array, sampleRate?: number): number | null;
}

/** `'webgpu'` when a real adapter answers, `'wasm'` otherwise. */
export function pickDevice(): Promise<'webgpu' | 'wasm'>;

/**
 * Which onnxruntime build the chosen executor needs, or `null` when there is none safe to pin.
 *
 * Undoes a decision transformers.js 4.2.0 makes by user-agent: it detects Safari by UA and serves it
 * the CPU-only artefact, which has no WebGPU executor. That pin made sense against WebKit bug 284752
 * (Asyncify blew the stack on Safari 18.0–18.3, fixed by Apple in 18.4), but it still applies to
 * *every* Safari — including iOS 26, which does have WebGPU: there `navigator.gpu` exists, the
 * adapter answers, and onnxruntime then calls `webgpuInit()` on a module that lacks it. Upstream
 * issue: transformers.js#1604.
 *
 * onnxruntime ships **four** artefacts, and two of them carry the WebGPU executor:
 *
 * | artefact | size | what it is |
 * |---|---|---|
 * | `ort-wasm-simd-threaded.wasm` | 12.94 MB | CPU only |
 * | `ort-wasm-simd-threaded.jspi.wasm` | **14.56 MB** | WebGPU via JSPI |
 * | `ort-wasm-simd-threaded.asyncify.wasm` | 23.57 MB | WebGPU via Asyncify |
 * | `ort-wasm-simd-threaded.jsep.wasm` | 26.10 MB | WebGPU, older naming |
 *
 * So this prefers **JSPI when available** — 9 MB lighter, and it does not rewrite the WASM, which is
 * precisely the mechanism WebKit 284752 broke. See {@link hasJspi}.
 *
 * **Without JSPI, nothing is pinned — `null`, meaning "no safe WebGPU artefact here", not "use the
 * default".** Falling back to Asyncify would mean forcing by hand exactly the binary WebKit chokes
 * on. Two findings outside this project, both in the WASM
 * compilation thread and both triggered by Asyncify:
 *
 * - **WebKit 304810** — "High memory usage in WASM compilation thread": a perpetual leak, triggered
 *   by Emscripten builds with Asyncify. Explicitly names ONNX models that shipped on iOS 18 and die
 *   on iOS 26. Open.
 * - **onnxruntime#26827** — JavaScriptCore's OMG compiler loops
 *   (`allocateStackByGraphColoring → HashTable::rehash`) on the JSEP artefacts (`.asyncify` /
 *   `.jsep`). Memory to 1 GB+, process killed. Confirmed workaround: the flat artefact works.
 *   Closed by the bot, no fix in ORT.
 *
 * Neither bug throws a catchable exception — the failure is memory climbing until the tab dies — so a
 * caller receiving `null` with `device === 'webgpu'` has to degrade to `wasm` *before* attempting
 * anything, not attempt it and wait for a `catch`. `KodecTranscriber.init()` and the `'load'` handler
 * in `STT_WORKER_SRC` both do exactly that.
 *
 * ⚠️ **Upstream change pending.** On `main` of transformers.js the Safari-protection condition becomes
 * `Safari < 26 && !WebGPU` — a Safari 26 with WebGPU (the case here) will STOP being protected by the
 * library itself the day that version ships, and would default back to Asyncify without this function
 * forcing anything. Re-check this function on any `TRANSFORMERS_URL` bump.
 *
 * **The condition is a capability, not a device**, at both levels: WebGPU in use decides *whether* to
 * pin, and JSPI support decides *whether there is a safe artefact at all*. A Safari without WebGPU is
 * left alone because of what it can do, not because it was recognised. Self-healing: the day a
 * browser ships JSPI, this function starts returning routes again with no code change here.
 */
export function runtimeForDevice(device: 'webgpu' | 'wasm', ortVersion?: string):
  { mjs: string; wasm: string; variante: 'jspi' } | null;

/**
 * Whether the browser has JSPI (WebAssembly JavaScript Promise Integration).
 *
 * Decides which WebGPU-capable onnxruntime artefact {@link runtimeForDevice} pins. JSPI is preferable
 * for two independent reasons: it is **9 MB smaller** than the Asyncify build, and it uses the
 * browser's native suspension primitive instead of **rewriting the WASM** — the very mechanism WebKit
 * bug 284752 broke.
 *
 * ⚠️ With the Asyncify artefact pinned, iOS 26 tabs can stop responding while loading the model. An
 * orphaned mark only says the tab did not come back, not why; WebKit 304810 ("High memory usage in
 * WASM compilation thread") documents a leak triggered by Emscripten builds with Asyncify, and
 * onnxruntime#26827 names the mechanism in JavaScriptCore. See {@link runtimeForDevice}: without
 * JSPI, Asyncify is never pinned — the caller degrades to `wasm`.
 *
 * Detected by capability (`WebAssembly.Suspending`), never by browser.
 */
export function hasJspi(): boolean;

/**
 * Whether JSPI is used here: it must exist ({@link hasJspi}) **and** the engine must not be WebKit.
 *
 * ⚠️ The one deliberate engine check in Kodec, and a temporary one: on WebKit, transcription uses
 * the plain WASM build even when JSPI exists, and WebGPU through JSPI is not used there.
 * The engine is read from `navigator.vendor` (`'Apple Computer, Inc.'` on Safari and every iOS
 * browser). Outside a `Window` — a transcriber running inside your own worker — `vendor` does not
 * exist and this fails closed: `false`.
 */
export function jspiUsable(): boolean;

/**
 * Derives the plain onnxruntime build from a `{ mjs, wasm }` pair that names an executor build
 * (`.asyncify.`, `.jsep.`, `.jspi.`), or returns `null` when there is nothing to derive.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function plainArtifactFrom(rutas: unknown): { mjs?: string; wasm?: string; [k: string]: unknown } | null;

/**
 * The heaviest speech configuration this device has proven it survives.
 *
 * Needed because the memory failure **cannot be caught**: when a page exceeds Safari's per-tab
 * budget — which is small on older iOS devices — iOS kills the process and the page starts over.
 * No exception, no event. On such a device the tab can reload while downloading the speech model.
 *
 * So the only way to react is beforehand: leave a mark before the risky part, and if it is still
 * there on the next start, the previous run never came back. **This is the opposite of hardcoding a
 * device**: each phone learns its own ceiling by trying once, so there is no list of models to
 * maintain. State lives in `localStorage` because it has to outlive the process being killed; where
 * that is unavailable (private mode, some WebViews) it is a no-op and the best configuration is
 * attempted, which is today's behaviour.
 *
 * **What survives matters as much as what dies.** Surviving clears only the in-flight attempt; the
 * recorded death is permanent. Deleting the whole record on success would mean the learning never
 * persists, and a memory-tight device would crash on *alternate sessions, indefinitely*.
 *
 * `exhausted: true` means **this device does not transcribe** — every verified configuration has
 * killed the tab here. It is a learned fact, and `model`/`dtype` are then absent.
 *
 * @param ctx `models` = the MediaPipe models loaded right now. What kills the tab is the *combined*
 *   peak, so if a death happened with hands or body on and they are off now, one retry is granted.
 */
export function safeConfiguration(ctx?: { models?: object | null }):
  { model?: string; dtype?: string; weightsMb?: number; rung: number; rungs: number;
    degradedByDeath: boolean; exhausted: boolean; retryBecauseLighter: boolean };

/**
 * Forget what this device learned, to retry the best configuration.
 *
 * It removes the WHOLE record: the memory-ladder death marks, the video-cost veto and the worst cases
 * recorded. Put it behind an explicit human action, never in a start-up path or an automatic retry: on
 * a device whose tab really dies loading the model, the next attempt kills it once more.
 *
 * ⚠️ **A death recorded by Kodec 5.0.0 can be false.** In 5.0.0, reading the learned state while the
 * speech model was loading (`learnedState()`, `capabilities()`, `canTranscribe()`,
 * `safeConfiguration()`, or `start()` on another instance) recorded the load still in progress as a
 * death, and the next session reported `'ladder-exhausted'` on a healthy device. Fixed in 5.0.1, but
 * what 5.0.0 already recorded is not erased automatically: this function, after an explicit action, is
 * the way out.
 */
export function forgetMemoryLimit(): void;

/**
 * Lift the video-cost veto and **nothing else**. Returns the veto that was there, or `null`.
 *
 * The alternative, {@link forgetMemoryLimit}, removes the WHOLE record: the memory-ladder death marks
 * go with it, and those are the net that keeps a device from repeating a crash. This is the surface
 * for a "try transcription again" control in advanced settings, without tearing down the ladder.
 *
 * ⚠️ **Still destructive, and destructive of something the device learned.** The veto exists because
 * a real session observed a cost over the threshold; clearing it asserts that the observation no
 * longer describes the device. Put it behind an explicit human action — never in a start-up path and never
 * in an automatic retry. A veto cleared automatically is a veto that does not exist, and with it
 * goes the protection of the video, which is the guaranteed service.
 *
 * The case that motivates it: a device whose normal inferences are fast can be vetoed permanently
 * by two long hallucinated repetition loops. `'repetition-loop'` discards address that cause, but a veto already written does not lift itself — latency vetoes
 * are never stored `provisional`.
 *
 * 🔴 **Limitation: a veto recorded with N MediaPipe models also vetoes configurations with
 * fewer.** The veto is stored per (executor, browser); the only `model` archived is the speech one,
 * never the MediaPipe set. So **the cheap configuration pays the expensive one's veto** — and since
 * the shipped default is face-only, a session that vetoed with face + hands + body leaves the
 * default configuration punished under a load it does not carry: the next session starts vetoed
 * until the veto is lifted by hand.
 *
 * If your app turns optional models on and off, this is the one case where clearing the veto is not
 * an override of an observation but a correction of one taken under a different configuration. Note
 * {@link safeConfiguration}'s `retryBecauseLighter` already does exactly this for memory deaths —
 * the video veto has no equivalent yet.
 */
export function forgetVideoVeto(): StoredVideoVeto | null;

/**
 * One `model-progress` event: the loading of ONE file of the model, as transformers.js reports it.
 *
 * 🔴 **This is per FILE, never a session-wide percentage.** The weights come in several files, and
 * composing a global percentage badly gives a bar that runs backwards — so Kodec does not compose
 * one. Someone seeing `progress: 43` three times is seeing three different files, not one bar
 * repeating. Aggregate it yourself if you want a single bar, keyed on {@link file}.
 *
 * ⚠️ **Events can restart for the same file.** If the executor falls back from `webgpu` to `wasm`,
 * `pipeline()` is called again and the same files are loaded again (usually from cache). Handle a
 * `loaded` that goes down.
 */
export interface KodecModelProgress {
  /** The model repo the file belongs to, e.g. `'onnx-community/whisper-base'`. */
  model: string | null;
  /** Path of the file inside the repo, e.g. `'onnx/encoder_model_q4.onnx'`. The key to group by. */
  file: string | null;
  /**
   * transformers.js's own status: `'initiate'`, `'download'`, `'progress'`, `'done'`.
   *
   * ⚠️ **It does NOT tell cache from network.** In transformers.js 4.2.0 `'download'` is dispatched
   * unconditionally right after the cache lookup, and the `cacheHit` flag the library computes internally never reaches any callback — so a file read
   * from the Cache API emits exactly the same sequence as a 145 MB download. If you need to know
   * whether to show a bar at all, time it: a cache read delivers the whole file in milliseconds.
   * Kodec does not guess it for you, because the only ways to guess are an arbitrary byte-rate
   * threshold or a proxy dressed as a capability.
   */
  status: string | null;
  /** Bytes read so far for this file. **Always honest** — it is a byte count, not a fraction. */
  loaded: number | null;
  /**
   * Size of the file, or `null` when it could not be known. See {@link totalKnown}.
   */
  total: number | null;
  /** 0-100 for this file, or `null` when {@link totalKnown} is `false`. */
  progress: number | null;
  /**
   * 🔴 `false` when the server did not send `Content-Length`, in which case {@link total} and
   * {@link progress} arrive as `null` rather than as the library's numbers.
   *
   * In transformers.js 4.2.0, with no `Content-Length`:
   * `readResponse` starts with `total = 0` and does `total = loaded` on every chunk, so it reports
   * **`progress: 100` on every single chunk of the download**. The hazard is not a missing total,
   * it is a false 100 %. Kodec detects it exactly — with no threshold and no heuristic — by the
   * fact that a real `Content-Length` never makes `total` grow.
   *
   * ⚠️ **The first event of a file can still say `true` for one event.** A first chunk where
   * `loaded === total` is either a one-chunk file or a synthetic total, and nothing distinguishes
   * them at that instant. Kodec holds that one event back and resolves it with the next one, so
   * you get a corrected event rather than a wrong one — at the cost of one chunk of delay.
   *
   * And a `false` here is worth acting on for a second reason: it means the library is
   * reallocating and copying its whole buffer on every chunk. See `progress` in
   * {@link Kodec.enableLocalTranscription}.
   */
  totalKnown: boolean;
}

/**
 * Limits on a model load — for `init()`, `start()` and `enableLocalTranscription()`.
 *
 * - `timeoutMs` **ends** the load: `init()`/`start()` reject with `code: 'load-timeout'`,
 *   `enableLocalTranscription()` resolves `false`. **No default** — without one there is no limit.
 * - `signal` aborts it the same way, with `code: 'load-aborted'`.
 * - `stallMs` **ends nothing**: a stage with no new byte for that long is reported `stalled`, and
 *   goes back to `running` when bytes arrive. Default **20,000 ms**.
 *
 * `undefined` and `null` mean "no limit" (or the default, for `stallMs`); `0`, negatives, `NaN` or
 * a non-number throw `TypeError`.
 *
 * Suggested starting points over a mobile network: 120 s for the face, 600 s for transcription,
 * 20 s of stall — tune them against your own throttled-network tests. The
 * speech load reports bytes and stall by default only when Kodec prefetches it: not on Safari or
 * iOS, and only with the speech model it picks for the device, transformers.js 4.2.0 by URL in the
 * worker, and the onnxruntime files known as a `{ wasm, mjs }` pair (WebGPU with JSPI, a
 * `wasmPaths` object, or a `wasmPaths` prefix outside WebGPU-without-JSPI). Each speech stage of the
 * prefetch ends as soon as its own files are stored. Elsewhere, only with `progress: true`. Kodec's own downloads and the speech worker are really cancelled; the MediaPipe
 * module import, `createFromOptions` and a speech load on the main thread cannot be cut and are
 * abandoned. Use one clock: do not run your own timer over a load you gave a limit to.
 */
export interface LoadLimits {
  signal?: AbortSignal | null;
  timeoutMs?: number | null;
  stallMs?: number | null;
}

/**
 * The rejection of `init()` / `start()` / `startOffline()` when a {@link LoadLimits} ends the load, or
 * when {@link Kodec.stop} cuts a pending `start()` / `startOffline()`. `subStage` is present when the
 * instance's own load was running; it is absent when the call was waiting for a prepared face. It says
 * where it was: after `'vision-runtime'` a retry in the same page waits on the same
 * pending module import and may time out again, so reload; after `'face-asset'` or
 * `'vision-create'` a retry is worth it.
 */
export interface KodecLoadError extends Error {
  code: 'load-timeout' | 'load-aborted';
  stage: 'face-model';
  subStage?: 'vision-runtime' | 'face-asset' | 'vision-create';
}

/** The stages a load reports through the `load-stage` event. */
export type LoadStageName = 'face-model' | 'vision-runtime' | 'face-asset' | 'vision-create'
  | 'stt-library' | 'stt-weights' | 'stt-runtime' | 'stt-session' | 'vad';

/**
 * The detail of a `load-stage` event. What is not known is `null` (`'unknown'` for `source`), never
 * `0`. `stalled` is not terminal; `done`, `failed` and `skipped` are.
 */
export interface LoadStage {
  stage: LoadStageName;
  /** `'face-model'` on its three sub-stages. */
  parent?: 'face-model';
  status: 'pending' | 'running' | 'stalled' | 'done' | 'failed' | 'skipped';
  /** Only with `status: 'failed'`. */
  reason?: 'timeout' | 'aborted' | 'network' | 'error' | 'integrity';
  /** Only with `status: 'skipped'`: the gate's `blocker`, `'not-requested'` or `'unsupported'`. */
  blocker?: string;
  /** Only with `status: 'pending'`: what it is waiting for. */
  pending?: 'provisional-video-veto' | 'another-load';
  /**
   * Only on a {@link KodecPrepared}'s `failed` stages (`stages` and `onStage`): who ended that part.
   * `'adopter'` when the instance adopting it let it go — see `adopterReason`. `'prepare'` for the
   * preparation's own `timeoutMs` or `signal`, `release()`, or an error while loading. A part released
   * after it had finished loading has no `failed` stage, so it carries no mark.
   */
  cutBy?: 'adopter' | 'prepare';
  /**
   * Only with `cutBy: 'adopter'`. `'timeout'` / `'aborted'`: the adopter's `timeoutMs` / `signal`
   * (of `start()`, `startOffline()` or `enableLocalTranscription()`) ran out while it waited.
   * `'refused'`: the session's transcription gate said no. `'stale'`: it was loaded with other load
   * options (the `prepared-stale` error). `'stopped'`: `stop()` — of a pending `start()` or of a
   * session that did not adopt it — or `disableLocalTranscription()` while it waited.
   */
  adopterReason?: 'timeout' | 'aborted' | 'refused' | 'stale' | 'stopped';
  /** Milliseconds since the stage started running; `null` if it never ran. */
  ms: number | null;
  bytes: number | null;
  total: number | null;
  source: 'cache' | 'network' | 'unknown';
}

/**
 * Validates and completes {@link LoadLimits}. Exported because it is pure and unit-tested.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function normalizeLoadLimits(limits?: LoadLimits | null):
  { signal: AbortSignal | null; timeoutMs: number | null; stallMs: number };

/**
 * Puts {@link LoadLimits} on a load promise: rejects with `code: 'load-timeout' | 'load-aborted'`
 * and calls `onAbandon(code)` once. A later rejection of the abandoned promise is swallowed.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function withLoadLimits<T>(promesa: Promise<T>, o?: { signal?: AbortSignal | null;
  timeoutMs?: number | null; onAbandon?: (code: string) => void }): Promise<T>;

/**
 * The files the speech pipeline requests for each ladder rung (`"model|dtype"`), as listed by
 * transformers.js 4.2.0. A model not listed here is not prefetched.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export const LADDER_FILES: Readonly<Record<string, readonly string[]>>;

/**
 * The cache keys transformers.js 4.2.0 uses for a remote model's files.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function cacheKeysFor(o: { remoteHost: string; remotePathTemplate: string; model: string;
  revision?: string; files: readonly string[] }): string[];

/** The commit of `onnx-community/whisper-base` that Kodec downloads by default. */
export declare const WHISPER_REVISION: string;

/**
 * SHA-384 (SRI format) of every file Kodec downloads by default: the MediaPipe `.task` files and
 * the whisper-base files at {@link WHISPER_REVISION}. Self-hosted models are not listed: if you
 * self-host the models, you verify them.
 */
export declare const MODEL_INTEGRITY: Readonly<Record<string, string>>;

/** The integrity required for a URL: its {@link MODEL_INTEGRITY} entry, or `undefined`. */
export function integrityFor(url: string): string | undefined;

/**
 * The revision a speech model is requested at: {@link WHISPER_REVISION} for whisper-base from the
 * default host, `undefined` for any other model or a custom `modelHost`.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function revisionFor(model: string, modelHost?: string | null): string | undefined;

/**
 * Deletes the whisper-base entries under `/resolve/main/` from `transformers-cache`, which nothing
 * reads once the revision is pinned.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function purgeStaleWhisper(o?: { cachesImpl?: CacheStorage | null }): Promise<{ deleted: number }>;

/**
 * Downloads a model file whole, reporting bytes as they arrive. With `integrity`, a body whose
 * SHA-384 does not match rejects with `reason: 'integrity'` and is not retried.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function downloadModelAsset(url: string, o: { signal?: AbortSignal;
  alBytes: (n: number, total: number | null) => void; integrity?: string }): Promise<Uint8Array>;

/**
 * Downloads the missing files into a Cache API cache under their exact keys. A truncated, failed
 * or aborted file leaves no entry, and neither does one whose SHA-384 does not match its
 * `integrity`. Rejects with an `Error` whose `reason` is `'aborted'`, `'network'`,
 * `'integrity'` or `'error'`.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function prefetchToCache(o: { files: { url: string; stage: string; integrity?: string }[]; cacheName: string;
  signal?: AbortSignal; fetchImpl?: typeof fetch; cachesImpl?: CacheStorage | null;
  storage?: StorageManager | null; expectedBytes?: number;
  onBytes?: (stage: string, loaded: number, total: number | null) => void;
  /** Called once per stage as soon as all of its files are stored, even if another stage then fails. */
  onStageDone?: (stage: string, source: 'cache' | 'network') => void }): Promise<
  | { prefetched: true; source: 'cache' | 'network'; sources: Record<string, 'cache' | 'network'>; bytes: number }
  | { prefetched: false; reason: 'unsupported' | 'no-quota' }>;

/**
 * Tracks the stages of a load and emits each change as a {@link LoadStage}.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function makeStageTracker(o: { emit: (d: LoadStage) => void; stallMs?: number | null;
  now?: () => number; setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (id: unknown) => void }): {
  set(stage: LoadStageName, status: LoadStage['status'], extra?: Partial<LoadStage>): void;
  bytes(stage: LoadStageName, loaded: number, total?: number | null): void;
  watch(stage: LoadStageName): void;
  done(stage: LoadStageName, extra?: Partial<LoadStage>): void;
  fail(stage: LoadStageName, reason: NonNullable<LoadStage['reason']>, extra?: Partial<LoadStage>): void;
  skip(stage: LoadStageName, blocker: string, extra?: Partial<LoadStage>): void;
  snapshot(): Partial<Record<LoadStageName, LoadStage>>;
  dispose(): void;
};

/**
 * The normaliser behind the `model-progress` event. Exported because it is pure and unit-tested;
 * you do not need it to consume the event.
 *
 * `emit` receives each {@link KodecModelProgress}. `minGapMs` throttles `progress` events per file
 * (default 100 ms); the last chunk of a file and every change
 * of `status` always get through, so the throttle cannot eat the end of a download.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function makeModelProgress(
  emit: (detail: KodecModelProgress) => void,
  opts?: { minGapMs?: number; onSyntheticTotal?: (file: string) => void },
): {
  onEvent(raw: unknown): void;
  readonly summary: { files: number; bytesLoaded: number | null; totalKnown: boolean | null };
};

/**
 * The storage key in use, with the record version inside. For debugging and diagnostics.
 * @internal Not stable API: it may change or disappear in any release.
 */
export function registryKey(): string;

/**
 * What this device LEARNED in earlier sessions. No instance, no camera, no permissions.
 *
 * 🔴 **It exists because `videoVeto()` and `safeConfiguration()` answer "what to do now", and neither
 * answers "what was there".** Without it a diagnostic report **cannot tell a pristine device from one with
 * history**, and the two lead to opposite conclusions about the same phone: a phone arriving with
 * `transcription: null` because it *never* could, and one arriving the same way because it was **vetoed
 * in an earlier session**, are the same JSON and different decisions.
 *
 * 🔴 **A module export, not part of `sessionReport()`, for a reason of ORDER.** This is read **before
 * `start()`**, and it has to be: afterwards, a veto from *this* session is already inside the record
 * and indistinguishable from the history — which is exactly the datum being separated.
 * `sessionReport()` carries `learnedAtStart` as a convenience (the snapshot taken at `start()`), but
 * only this export can be called before a session exists.
 */
export function learnedState(): {
  /** Whether there was a record at all. Different from having history — see `pristine`. */
  recordExisted: boolean;
  /**
   * No death, no veto, no attempt in flight.
   *
   * ⚠️ **`null` when there is no `localStorage`, not `true`.** Without storage nothing was learned, but
   * that is not "this device is clean" — it is "its history cannot be known". Returning `true` there
   * would say the same about a device that cannot remember as about one that ran with no
   * incidents: the same class of trap as reading `fps: 0` as a rate. Read it beside `storageAvailable`.
   *
   * ⚠️ And it is **not** "the record does not exist": Kodec writes the record as soon as it records
   * anything, and recording without incident is not having history.
   */
  pristine: boolean | null;
  /**
   * The rung it died at, or `null`.
   *
   * 🔴 **`0` is a real death, at the first rung.** A misplaced `?? null` turns it into "did not die",
   * which is exactly the device you most need to know about. Compare against `null` explicitly.
   */
  diedAtRung: number | null;
  /** Which binary and executor the death happened with — what makes a death readable. */
  diedWithArtifact: string | null;
  diedWithExecutor: string | null;
  /** The stored veto, or `null`. **The same {@link StoredVideoVeto} that {@link videoVeto} and
   *  {@link forgetVideoVeto} return** — one shape, so the three cannot drift apart. */
  veto: StoredVideoVeto | null;
  worstStallMs: number | null;
  worstLatencyMs: number | null;
  /**
   * The worst per-utterance DEVICE COST (inference + VAD closing, excluding queue) ever recorded on
   * this device — historical **for the device**, and it survives across sessions. Not to be confused
   * with `sessionReport().latency.worstDeviceCostMs`, which is scoped to the CURRENT session and is
   * lost when it ends: same name, two scopes.
   *
   * ⚠️ A `worstLatencyMs` written by a version before 4.0.0 may mix total latency and device cost,
   * and is kept as is: since `deviceCostMs <= latencyMs` for the same utterance, the total latency
   * already recorded there dominates. The only gap is an utterance with `latencyMs === null` and a
   * known `deviceCostMs`, which earlier versions recorded nowhere. Neither is a reason to wipe the
   * record.
   */
  worstDeviceCostMs: number | null;
  /** Whether the one lighter-MediaPipe retry has already been spent. */
  retryUsed: boolean;
  /**
   * An attempt to load the speech model that has not been closed. Either this page is loading it right
   * now (since 5.0.1 a reading during the load leaves the attempt in flight instead of recording it as
   * a death), or it belongs to another tab, alive or dead. An attempt left by an earlier load of THIS
   * tab is not in flight: by the time this returns it has been recorded as a death.
   */
  attemptInFlight: boolean;
  /**
   * `false` in private mode or with storage blocked. **Read `pristine` against this**: without storage
   * the device cannot learn, which is not the same as having nothing to learn.
   */
  storageAvailable: boolean;
};

/**
 * This tab's identifier, so two tabs of the same app cannot clobber each other's record.
 * @internal Not stable API: it may change or disappear in any release.
 */
export function tabNonce(): string;

/**
 * Whether this device can transcribe **without costing the video**.
 *
 * This is *the* gate, and it lives in one place so {@link Kodec.enableLocalTranscription} and a
 * diagnostic page cannot answer differently. Video is the guaranteed service; transcription is
 * conditional. A device that cannot do both does video.
 *
 * Today the condition is usable WebGPU. With the same `whisper-base/q4` and only the executor
 * changing, WebGPU keeps main-thread stalls short and the frame rate unchanged; WASM does not.
 *
 * In WASM the inference blocks the main thread for its whole duration — several seconds on phones:
 * video does not slow down, it **stops**, and a hole that size invalidates the 10 s window heart rate
 * needs. Beware the average fps — it can stay close to 30 across a freeze of several seconds.
 *
 * Decided **before downloading anything**, which is the point: knowing the stall would require
 * having fetched 145 MB and paid the first inference — the very harm. Capability is free to check.
 *
 * `device` and `model` are deliberate integrator choices and each wins over its own concern: an
 * explicit executor bypasses the WebGPU gate, but *not* an exhausted ladder (what ran out is
 * weights, and the executor does not change how much they weigh). An explicit model bypasses both.
 *
 * ## `allowWasmWorker`: opting in, without losing the safety nets
 *
 * `false` by default — the gate keeps requiring WebGPU for everyone. Set it to `true` and the
 * WebGPU requirement is waived, **and only that**: an exhausted ladder (this device already died
 * loading these weights) and a recorded video-cost veto (transcription already cost the video here)
 * are checked *before* it and keep blocking. The in-session guardian still switches transcription
 * off if it observes the cost.
 *
 * That is the difference from `device: 'wasm'`, which is a hammer: an explicit executor returns
 * before the veto is consulted, so what this device learned about itself never reaches the
 * integrator again.
 *
 * ⚠️ **What you are accepting, and which number to look at.** The one that matters is **latency, not
 * inference time**: on mid-range Android phones in WASM the text can arrive tens of seconds after the
 * person spoke. The encoder costs per 30 s window, but the decoder scales with output tokens, so
 * **the more is said, the longer it takes**. Capture stalls, by contrast, stay well under the
 * threshold: the worker holds up its end.
 *
 * The first-attempt risk: on an iOS device without a WebGPU adapter, loading the weights inside the
 * Worker can lose the tab, taking the video with it — though **no adapter does not imply death**.
 * The ladder caps the damage at one session per device and origin, but it is one lost video session.
 */
export function canTranscribe(opts?: {
  device?: 'webgpu' | 'wasm' | null; model?: string | null; models?: object | null;
  /** Waive the WebGPU requirement — and only that. See above. */
  allowWasmWorker?: boolean;
  /**
   * The integrator's own onnxruntime paths, needed to know the **effective** executor.
   *
   * Without them the `no-memory-to-learn` rule would judge on the *candidate* and let through
   * exactly the devices it exists to stop: an iOS device with an adapter that degrades to WASM for lack
   * of JSPI reports `webgpu` as its candidate.
   */
  wasmPaths?: string | { wasm?: string; mjs?: string } | null;
  /**
   * Force the quantisation. An explicit `model` over WASM REQUIRES this — see `blocker:
   * 'dtype-required'` below — because Kodec will not guess what a model it does not know exports,
   * and the universal fallback (fp32) is 4x the weights of a quantised export: enough to reload the
   * tab on an iOS device without WebGPU.
   */
  dtype?: string | null;
}): Promise<{
  possible: boolean;
  /**
   * `'dtype-required'`: an explicit `model` was requested and the effective executor (not the
   * candidate — see `executor` below) is WASM, with no `dtype` to say which export to fetch.
   * Passing `device: 'wasm'` explicitly does not skip this: that branch approves without computing
   * the effective executor, and without this check first `enableLocalTranscription()` would refuse
   * what this function just approved.
   */
  blocker: 'no-webgpu' | 'ladder-exhausted' | 'video-cost-veto'
    | 'no-memory-to-learn' | 'dtype-required' | null;
  /** Which magnitude the stored veto was about. Present only with `blocker: 'video-cost-veto'`. */
  vetoReason?: 'stall' | 'latency';
  executor: 'webgpu' | 'wasm' | null;
  /** Whether the EXECUTOR was explicit (an integrator-supplied `device`) — unrelated to `model`. */
  explicit: boolean;
  rung: number; rungs: number; exhausted: boolean; degradedByDeath: boolean;
  /**
   * Whether the MODEL was explicit. A separate field from `explicit` on purpose: that one has meant
   * "explicit executor" since this gate existed (`device: 'wasm'` sets it `true` even with no
   * `model`), and it travels in already-archived reports. Two concepts, two fields — reusing
   * `explicit` for this would have silently changed what already-shipped data means.
   */
  modelExplicit: boolean;
  /**
   * The model that will ACTUALLY load, not the one the ladder would have chosen — an explicit
   * `model` wins. `weightsMb` is `null` in that case: Kodec does not know how much an unrecognised
   * model weighs, and guessing (e.g. carrying over the ladder's figure) would be a false claim.
   */
  model: string | null; dtype: string | null; weightsMb: number | null;
  message: string | null;
  /**
   * `'allowWasmWorker'` when the gate opened only because the integrator asked for it, absent
   * otherwise. Without it, a report from an adapter-less device that transcribes is
   * indistinguishable from one that has WebGPU.
   */
  riskAccepted?: 'allowWasmWorker';
  /**
   * The executor the session WOULD run on — `executor` is the candidate, and without JSPI a WebGPU
   * candidate runs in WASM. `null` whenever `blocker` is set: nothing is downloaded then.
   */
  effectiveExecutor: 'webgpu' | 'wasm' | null;
  /** The onnxruntime binary it would ask for, same rule as `capabilities()`. `null` with a `blocker`. */
  artifactItWouldUse: 'webgpu' | 'plain' | 'explicit' | null;
  /**
   * `true` when `blocker` is `'video-cost-veto'` and that veto is provisional: it was recorded while
   * capture was already below the pulse floor, and it expires as soon as a session passes an `fps`
   * above it. Without a running session there is no `fps`, so here it still blocks.
   */
  vetoProvisional: boolean;
  /**
   * With a provisional `video-cost-veto` (`vetoProvisional: true`), the executor the session would
   * run on once that veto expires — same degradation rule as `effectiveExecutor`, which stays `null`
   * while the gate is closed. Pass it as `device` to `cacheStatus()` to ask about the files that
   * session would load. `null` without a provisional veto, and also when the gate would still refuse
   * once it expires (no WebGPU and no `allowWasmWorker`).
   */
  executorAfterVeto: 'webgpu' | 'wasm' | null;
}>;

/**
 * Which speech model and quantisation this device can actually handle.
 *
 * Exists for the same reason as {@link pickDevice}: an integrator cannot know what fits on each
 * phone, and if they have to find out, they don't — and their app dies on half the fleet.
 *
 * The old default was one model *and one quantisation* for everyone, which handed the heaviest
 * weights to the weakest device: without WebGPU the quantisation fell back to `fp32`, so
 * `whisper-base` went from 143 MB (q4) to **278 MB** — enough to **reload the tab** on an iOS
 * device without WebGPU loading it alongside MediaPipe, and to leave a mid-range Android phone with
 * stalls of over ten seconds.
 *
 * **The quantisation was the problem, not the model.** Over WASM, `base` in `q4` gives the same text
 * and the same `avgLogprob` as it does on WebGPU, at a higher inference cost. Dropping to
 * `whisper-tiny` instead would halve Spanish accuracy (WER 30.3 % vs 19.6 % on Common Voice 9) and
 * would invalidate the `minAvgLogprob` calibration, which was made with `base`.
 *
 * ⚠️ `q4` does not make WASM cheap for the main thread: end to end, `base/q4` in WASM stalls the
 * main thread for several seconds on phones, and for longer on mid-range Android. See
 * {@link canTranscribe}, which is why WASM transcription is gated off by default.
 *
 * `device` does **not** branch the choice — it only appears in `why`. The choice comes from the
 * ladder, and the ladder is WebGPU-only.
 *
 * `exhausted: true` means this device does not transcribe, and then `model`/`dtype` are `null`.
 */
export function pickSpeechModel(device: 'webgpu' | 'wasm', ctx?: { models?: object | null }):
  { model: string | null; dtype: string | null; why: string; exhausted: boolean;
    rung: number; degradedByDeath: boolean; retryBecauseLighter: boolean };

/**
 * Which per-frame capture route works here: `'mstp'`, `'rvfc'`, or `null` if neither.
 *
 * A module function rather than a private method for a concrete reason: while this decision lived
 * only inside the class, a diagnostic page reimplemented it and **drifted** — it forgot
 * `OffscreenCanvas`, the *first* condition, so a browser with rVFC and no `OffscreenCanvas` showed
 * green while `start()` failed. One definition now, shared with {@link capabilities}.
 *
 * `OffscreenCanvas` is required by both routes (rPPG and gamma) and is what sets the real floor on
 * Apple: Safari/iOS **16.4**, not 15.4 when rVFC landed. WebKit exposes `MediaStreamTrackProcessor`
 * only inside a `DedicatedWorker`, so on the main thread the check fails on its own and falls back to
 * rVFC — there is no per-browser condition anywhere.
 */
export function resolveCaptureRoute(preference?: 'auto' | 'mstp' | 'rvfc'):
  'mstp' | 'rvfc' | null;

/**
 * What Kodec can do on this device, as a serialisable object, without requesting any permission.
 *
 * Exists because "can I offer this user transcription?" could not be answered without downloading
 * 145 MB of weights and seeing whether the tab survived. Now it is free.
 *
 * **`decided` is not `verified`.** With no session running, `capture.route` and
 * `transcription.executor` are what *will be attempted*, not an outcome: some Android phones
 * announce `navigator.gpu` and yield no adapter (caught by {@link pickDevice}), and some iOS devices
 * have an adapter that onnxruntime still fails to initialise. Promising results where there are only
 * intentions would fail exactly in the case that matters.
 *
 * Recalculates nothing — it calls the same functions the codec uses.
 *
 * @param opts `kodec` = a running instance, to fill in the *verified* half (the fps Kodec computes, the
 *   delegate actually obtained, dropped frames). Without it, `video` is `null` and `verified` is
 *   `false`. `allowWasmWorker` = the same switch {@link enableLocalTranscription} takes; pass it if
 *   you are going to use it, or this answer describes a different configuration from the one you
 *   will build.
 */
export function capabilities(opts?: {
  kodec?: Kodec | null; capture?: 'auto' | 'mstp' | 'rvfc';
  device?: 'webgpu' | 'wasm' | null; model?: string | null; models?: object | null;
  validLanguages?: Set<string> | null;
  /**
   * Same paths that would be passed to `KodecTranscriber`/`enableLocalTranscription()`. `init()`
   * consults them to decide whether it degrades from `webgpu` to `wasm` for lack of JSPI (it only
   * degrades when there are NO own `wasmPaths`) — so without passing them here, `effectiveExecutor`
   * can say `wasm` when the real session would run `webgpu`.
   */
  wasmPaths?: string | { wasm?: string; mjs?: string } | null;
  /** The same switch {@link enableLocalTranscription} takes. See {@link canTranscribe}. */
  allowWasmWorker?: boolean;
  /**
   * This session's capture rate, so a **provisional** video-cost veto can expire. Kodec
   * passes it for you from `enableLocalTranscription()`; a standalone diagnostic that omits it
   * honours the veto, which only costs a "no" the real session will revisit with its own
   * capture rate. See {@link saveVideoVeto}.
   */
  fps?: number | null;
  /**
   * Same as {@link canTranscribe}'s `dtype`. Without it, a diagnostic for an explicit `model` on a
   * WASM-effective device always answers `'dtype-required'`, with no way to tell it the real session
   * will actually pass one — so the diagnostic could never agree with a correctly configured session.
   */
  dtype?: string | null;
}): Promise<{
  version: number;
  secureContext: boolean;
  capture: { route: 'mstp' | 'rvfc' | null; offscreenCanvas: boolean; mstp: boolean; rvfc: boolean };
  /** `null` without a session. `fps` is `null` until the first ~1 s window closes; `0` means running and delivering nothing. */
  video: { fps: number | null; delegate: 'CPU' | 'GPU' | null; dropped: number } | null;
  transcription: {
    possible: boolean;
    /**
     * `t.blocker` from {@link canTranscribe} is forwarded here verbatim (unless a cheaper
     * `'no-capture-route'`/`'no-secure-context'` pre-empts it), so `'dtype-required'` reaches this
     * field exactly as it reaches `canTranscribe().blocker` — declare it here too, or a value this
     * function can genuinely return is a type error for a consumer matching on it.
     */
    blocker: 'no-webgpu' | 'ladder-exhausted' | 'video-cost-veto'
      | 'no-memory-to-learn' | 'no-capture-route' | 'no-secure-context' | 'dtype-required' | null;
    executor: 'webgpu' | 'wasm' | null;
    model: string | null; dtype: string | null; weightsMb: number | null;
    rung: number; rungs: number; degraded: boolean; exhausted: boolean;
    why: string | null;
    /** `false` with no usable `localStorage`: the device cannot remember what killed it, so it will retry every session. */
    learningAvailable: boolean;
    /**
     * `'allowWasmWorker'` when the gate opened only because it was asked to, `null` when it opened
     * on the device's own merits. See {@link canTranscribe}.
     */
    riskAccepted: 'allowWasmWorker' | null;
    /**
     * Which magnitude produced the stored veto. Present only with `blocker:
     * 'video-cost-veto'` — it exists so counting how many devices each criterion vetoes does not
     * require matching against prose that changes.
     */
    vetoReason?: 'stall' | 'latency';
    /** Whether the browser has JSPI. See {@link hasJspi}. */
    jspi: boolean;
    /** Present only when `blocker === 'no-webgpu'`: which GPU it is and why it got no adapter. */
    gpu?: ReturnType<typeof gpuViaWebgl>;
    /**
     * Which WebGPU onnxruntime artefact will be pinned. Decided from `effectiveExecutor`, not from
     * `executor` — otherwise a closed gate or a JSPI-less degradation could report `executor:
     * 'webgpu'` right beside `runtimeOrt: 'jspi'`, naming a binary that will never load. `null` now
     * has THREE readings, now that Asyncify is never pinned (see {@link runtimeForDevice}): (1)
     * `effectiveExecutor !== 'webgpu'` because the candidate itself was never `webgpu` — nothing to
     * pin; (2) `effectiveExecutor` degraded from `webgpu` to `wasm` because this browser lacks JSPI
     * (and no own `wasmPaths` were passed to override that); (3) `effectiveExecutor` is `null`
     * because the gate is closed (`blocker !== null`) — nothing runs at all, so nothing loads any
     * artefact either.
     */
    runtimeOrt: 'jspi' | null;
    /**
     * `true` when JSPI exists in this browser but transcription does not use it — see
     * {@link jspiUsable}. `jspiHeldBackBecause` says why: `'webkit'` (held back on WebKit),
     * `'no-window'` (the engine cannot be known outside a `Window`, so it fails closed), or
     * `null` when nothing is held back.
     */
    jspiHeldBack: boolean;
    jspiHeldBackBecause: 'webkit' | 'no-window' | null;
    /**
     * Why this engine holds back the speech prefetch into the cache, with or without JSPI:
     * `'webkit'` (Safari and every iOS browser), `'no-window'` (the
     * engine cannot be known, so it fails closed), or `null`. `null` means only that the engine does
     * not hold it back: the prefetch has other conditions (see the reference README). Unlike
     * `jspiHeldBackBecause`, it does not depend on JSPI existing — use this one to decide, for
     * example, to call {@link Kodec.prepare} without `speech` on Safari and iOS.
     */
    speechPrefetchHeldBack: 'webkit' | 'no-window' | null;
    /**
     * `true` when `blocker` is `'video-cost-veto'` and that veto is provisional — the same as
     * {@link canTranscribe}'s `vetoProvisional`, so one call is enough.
     */
    vetoProvisional: boolean;
    /** The same as {@link canTranscribe}'s `executorAfterVeto`; `null` when something else blocks. */
    executorAfterVeto: 'webgpu' | 'wasm' | null;
    /**
     * The EFFECTIVE executor, which is not always the candidate — and `null` whenever the gate says
     * no (`blocker !== null`), even if `executor` has a value: `enableLocalTranscription()` bails
     * out before instantiating the transcriber then, so nothing downloads and no artefact runs.
     * With the gate open: `pickDevice()` says `webgpu` as soon as there is an adapter, but without
     * JSPI `runtimeForDevice('webgpu')` returns `null` and `init()` degrades to `wasm` on its own —
     * so without this field the gate would answer one thing while running another, and an iOS device
     * with an adapter but no JSPI would declare `webgpu` over a WASM session. `executor` still tells you what the device *has*,
     * gate open or closed.
     */
    effectiveExecutor: 'webgpu' | 'wasm' | null;
    /**
     * Which onnxruntime binary this session would actually load — computed with the SAME function
     * `init()` uses to mark its own attempt, `expectedArtifact(effectiveExecutor, wasmPaths)`, so
     * there is one rule instead of three copies of it. That is the SAME vocabulary as
     * `KodecTranscriber.artifact` and the event's `artifact`, never `'jspi'`: the Worker labels
     * `artifact = 'webgpu'` whenever it runs there, whatever internal binary ORT actually loaded,
     * so a prediction of `'jspi'` could never match what gets observed. Which concrete WebGPU
     * binary is in play is what `runtimeOrt` already says. `'explicit'` when `wasmPaths` were
     * passed to `capabilities()` and the effective device is `wasm`. `null` whenever the gate says
     * no, same reasoning as `effectiveExecutor`.
     */
    artifactItWouldUse: 'webgpu' | 'plain' | 'explicit' | null;
  };
  /**
   * The page's language, and where it came from — **the same two names and the same flat shape as the
   * `local-transcription-enabled` event**, deliberately.
   *
   * 🔴 Flat on purpose: a `language` that is an object here and a string in the event would let a
   * consumer who learned the shape in one place read it wrong in the other, with nothing failing.
   *
   * Only `'page'` and `'autodetect'` are reachable here — the gate has not been given an explicit
   * language — while the event can also report `'explicit'` and `'monolingual'`.
   */
  language: string | null;
  languageSource: 'page' | 'autodetect';
  decided: true;
  verified: boolean;
}>;

/**
 * Which GPU this device has, per WebGL, and what explains the missing WebGPU adapter.
 *
 * Exists because `requestAdapter()` returning `null` is a black box: it does not distinguish "no
 * hardware" from "the browser has not qualified this GPU yet", and the spec provides no reason. WebGL
 * does say, and **is not masked on Chrome for Android**: it reports the GPU and even its Vulkan
 * driver version.
 *
 * The cause, in Chromium's `gpu/config/webgpu_blocklist_impl.cc`: **it is an allow-list of GPU
 * vendors, not a block-list**, rolled out in phases by vendor and Android version; anything not yet
 * allowed is blocked with `AndroidLimitedSupport`, whose comment says other combinations "may be
 * fine, but have not had sufficient testing yet".
 *
 * So some Android GPUs (Xclipse, for instance) get no adapter while reporting a recent Vulkan, and
 * others (Adreno, PowerVR D-Series) do. As Chromium widens the allow-list, those devices gain
 * transcription on a browser update, with no change to Kodec. The gate is recomputed every session, so no Kodec update is needed when it lands.
 *
 * ⚠️ Hence a rule: **never persist "this device cannot transcribe" by brand or by GPU.** The
 * `no-webgpu` block is recomputed every session on purpose, and the cost veto that *is* stored
 * expires when the browser's major version changes, precisely for this.
 */
export function gpuViaWebgl(): {
  vendor: string | null;
  renderer: string | null;
  gpu: 'xclipse' | 'adreno' | 'mali' | 'powervr' | 'apple' | 'other' | null;
  whyNoAdapter: string | null;
};

/** How often the stall meter beats — and therefore its **resolution**. See {@link stallMeter}. */
export const STALL_TICK_MS: 250;

/** The window an rPPG heart-rate estimate needs (10 s), and the minimum frame rate for it (8 fps). */
export const PULSE_WINDOW_SEC: 10;
export const PULSE_MIN_FPS: 8;

/**
 * Measures how long the wrapped work stops the main thread.
 *
 * If the thread is blocked the beat does not happen; the browser coalesces the missed fires into one
 * and **the gap between beats *is* the stall**. The only instrument that works here —
 * `PerformanceObserver('longtask')` does not exist on Safari/iOS and `requestAnimationFrame` pauses in
 * hidden tabs.
 *
 * Three things make it correct:
 *
 * 1. **`cierra()` must be awaited before reading.** An `await` continuation is a microtask and runs
 *    ahead of the coalesced timer tick still queued from the block, so reading right after the work
 *    returns the value from *before* it: read too early, a block of several seconds reports **0 ms**.
 * 2. **`worstMs` is `null`, not 0, if the page was hidden.** Zero is not a measurement, it is the
 *    absence of one — same principle as `fps == 0` on the wire.
 * 3. **`STALL_TICK_MS` is the resolution.** A 285 ms WebGPU inference measures ~250 ms; that is the
 *    instrument's floor. Below one beat, say "under 250 ms", never the figure.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function stallMeter(tickMs?: number): {
  cierra(): Promise<void>;
  readonly worstMs: number | null;
  readonly ocultaMs: number;
};

/**
 * How long the video may stop before heart rate breaks, given the rate this device delivers.
 *
 * **Derived, not chosen** — `WIN_SEC · (1 − MIN_FS/fps)`. A number taken from the gap between two
 * clusters of data ages with the next device; one taken from the actual damage does not.
 *
 * Returns `null` when there is no frame rate to compare against — and then nothing is vetoed.
 */
export function tolerableStallMs(fps: number | null): number | null;

/**
 * How much the recognition may cost on this device before transcription stops serving its purpose.
 * **11,000 ms.**
 *
 * Compared against `deviceCostMs` — inference + the VAD's closing silence, **without the queue** —
 * not against total latency. See `transcription-latency`: the queue rises with the load of the moment, so
 * vetoing on it would switch off the voice on a capable device during a burst of speech.
 *
 * 🔴 **A CHOSEN number, not a derived one** — unlike {@link tolerableStallMs}, whose threshold comes
 * from the damage (the 10 s window heart rate needs). The damage here *is* identified — an undrained queue
 * means text still missing when the session closes — but deriving the figure from it needs to know how
 * long real sessions run, and that depends on each integration.
 *
 * The value sits between two failures: a lower threshold switches off devices whose transcription
 * keeps up, including capable phones running warm, and a higher one keeps devices that fall behind.
 * Laptops over WebGPU and recent phones with the plain binary cost well below it.
 */
export const TOLERABLE_LATENCY_MS: 11000;

/**
 * "2 of the last 3" — the hysteresis both vetoes use. Mutates `historial`, trimming it to 3.
 *
 * One rule shared by both criteria, so there are not two definitions of one thing. **"Two in a row"
 * does not work**: stalls that alternate just above and just below the tolerance never fire a counter
 * that resets on each pass, and a device failing two out of every three is not fine.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function judgeWithHysteresis(history: boolean[], exceeded: boolean):
  { exceeded: number; outOf: number; veto: boolean };

/**
 * How many REPEATED TOKENS make a repetition loop, how much of the text that run must cover, and how
 * long a repeating unit is looked for. See {@link detectRepetitionLoop}.
 */
export const REPETITION_MIN_TOKENS: 48;
export const REPETITION_MIN_COVERAGE: 0.5;
export const REPETITION_MAX_N: 12;

/**
 * Is this text a repetition loop? `null` when it is not.
 *
 * 🔴 **Real speech and loops come close, and that fact governs everything else here.** In repeated
 * tokens of the longest run:
 *
 * - plausible real speech reaches 36 tokens: a litany, `ruega por nosotros` x12.
 * - the shortest known loop has 40 tokens: `Gracias por ver el vídeo` x8.
 *
 * **No threshold separates them cleanly.** The 48 sits above both lists, and nothing more than that:
 * it is not derived from a model of what a loop costs. That is why the switch matters more than the
 * number.
 *
 * ⚠️ **And hence `repetitionLoop: false`.** Every other layer here can be switched off
 * (`minAvgLogprob: null`, `sileroVad` opt-in, a configurable VAD) and this one could not. For an
 * AFFECTIVE codec that was serious: transcribed laughter (`ja ja ja…`) and distressed negation
 * (`no no no…`) are among the highest-value moments and they produce real repetition.
 *
 * ⚠️ The criterion is **REPEATED TOKENS**, not a repeat count. Counting repeats made a long n-gram
 * loop need N times more audio to reach the same bar, and Whisper's canonical loops went through
 * whole: `Gracias por ver el vídeo` (5 tokens), `Subtítulos realizados por la comunidad de Amara.org`
 * (8) and the English `Thanks for watching, don't forget to like and subscribe` (10 — the apostrophe
 * splits `don|t`). Counting repeats with `maxN = 4` lets all three pass.
 *
 * 🔴 **A unit longer than `maxN` passes whatever its length**, and that hole is structural: any fixed
 * ceiling has one. 12 covers every canonical loop listed above; a loop that repeats a whole
 * previous-window sentence can land above it. Raise `maxN` through `repetitionLoop` if you meet one.
 *
 * ⚠️ The real-speech examples above are constructed, not recorded, so the default may move in either
 * direction.
 *
 * Exported and pure for the same reason as {@link judgeWithHysteresis} and {@link tolerableStallMs}:
 * the only path that reaches it inside the class downloads a model, so this is how the criterion can
 * be checked directly against any text.
 */
export function detectRepetitionLoop(text: string, opts?: {
  minTokens?: number; minCoverage?: number; maxN?: number;
}): { unit: string; n: number; runs: number; tokens: number; coverage: number } | null;

/**
 * Record the worst measurement seen on this device, vetoed or not.
 *
 * ⚠️ Recorded outside the veto path on purpose: recorded only when vetoing, `worstStallMs` would mean
 * "the stall there was when it vetoed", not "the worst seen" — a device that never vetoed would
 * leave it at zero however close it came. All three fields live outside the veto and survive its expiry: "the worst seen here" does not stop
 * being true because the browser updated.
 *
 * `deviceCostMs` is the third magnitude, sibling of and independent from `latencyMs` — see
 * `worstDeviceCostMs` in {@link learnedState} for why an old `worstLatencyMs` can mix two populations
 * under one name, and why this is recorded on EVERY measurement rather than only when a veto fires.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function recordWorstMeasurement(m: { stallMs?: number | null; latencyMs?: number | null;
                                            deviceCostMs?: number | null }): void;

/**
 * Remember that transcription cost the video on this device, so 145 MB are not fetched to repeat it.
 *
 * Stores the **executor and the browser's major version, and expires when either changes**: a veto
 * recorded on `wasm` does not describe a `webgpu` session, and the iOS 18 → 26 jump brings WebGPU.
 * Without expiry a permanent terminal state would outlive the very
 * update that fixes it.
 *
 * @internal Not stable API: it may change or disappear in any release.
 */
export function saveVideoVeto(v: {
  executor: string;
  stallMs?: number | null;
  latencyMs?: number | null;
  reason?: 'stall' | 'latency';
  /**
   * The capture rate Kodec computed **before transcription started**.
   *
   * 🔴 It is the discriminator between "transcribing is expensive on this device" and "this device
   * was not delivering video anyway". A phone with a baseline well above the pulse floor that
   * collapses while transcribing and recovers when it stops: that veto reflects the **cost** and must
   * persist. A phone already below the floor before voice is requested, where `tolerableStallMs()`
   * returns 0 and any stall exceeds: that veto reflects the **state** the phone was in, not the cost of
   * transcribing — and such a baseline is not a property of a phone model.
   *
   * A stall veto whose baseline was below the floor is stored as **provisional** and
   * {@link videoVeto} drops it as soon as a later session runs above the floor. No new
   * threshold: the comparison is the same floor the pulse already uses.
   *
   * ⚠️ Omitting it does **not** mark the veto provisional. Nothing can be asserted from a
   * rate that was not supplied.
   */
  baseFps?: number | null;
  /**
   * The model the veto was recorded with. Stored and exposed (`learnedState().veto.model`,
   * `videoVeto()`'s return) so a later session does not misattribute one model's cost to another —
   * but NOT yet compared in `videoVeto()`: `r.veto` is a single slot, and comparing by (executor,
   * model) there would alternate between approving and vetoing across sessions as each veto
   * overwrites the last. That comparison needs a multi-slot record, which does not exist yet.
   */
  model?: string | null;
  /**
   * Which of the LATENCY guard's two magnitudes was judged for THIS veto, by name. `null` covers two
   * cases that cannot be told apart from this field alone: a **stall** veto (`reason: 'stall'`),
   * which judges `stallMs` instead — not this union — or a veto stored before 4.0.0 that never
   * recorded which one it was. Irrecoverable if not stored now. See {@link learnedState}'s `veto` for
   * why this union is narrower than `TranscriptionCut.magnitude`, which also admits `'stallMs'`.
   */
  magnitude?: 'deviceCostMs' | 'latencyMs' | null;
}): void;

/**
 * The stored video-cost veto, in its public shape. **One definition, three functions**:
 * {@link videoVeto}, {@link forgetVideoVeto} and `learnedState().veto` all return this.
 *
 * ⚠️ **`browser`, not `navegador`.** The stored record keeps Spanish keys — the same as `murioEn` or
 * `intento` — because the public names are translated at the SURFACE, not in storage. So these three
 * functions return this mapped shape, never the raw record: one public name per field. Since 4.0.0.
 */
export interface StoredVideoVeto {
  executor: string;
  /** The browser major version the veto was recorded against. */
  browser: string | null;
  reason: 'stall' | 'latency';
  stallMs: number | null;
  latencyMs: number | null;
  baseFps: number | null;
  provisional: boolean;
  /** See {@link saveVideoVeto}. Exposed, not yet part of `videoVeto()`'s comparison. */
  model: string;
  atEpochMs: number | null;
  magnitude: 'deviceCostMs' | 'latencyMs' | null;
}

/**
 * The veto in force for this executor and browser, or `null` if there is none or it expired.
 *
 * Pass the **current** session's capture rate as `fps` so a provisional veto can expire: one stored
 * while the device was below the pulse floor did not measure the cost of transcribing, and it is
 * dropped the moment a session proves the device does deliver video. Without `fps` nothing expires —
 * the improvement cannot be checked — and the veto is honoured as before.
 */
export function videoVeto(executor: string, opts?: { fps?: number | null }): StoredVideoVeto | null;

/** Decode an audio ArrayBuffer to mono Float32 at 16 kHz. */
export function decode16kMono(buffer: ArrayBuffer): Promise<Float32Array>;

/**
 * The page's language as a bare ISO-639-1 code Whisper accepts, or `null` if nothing usable.
 *
 * Checks `<html lang>` first — declared by whoever published the page — then
 * `navigator.language` / `navigator.languages`, which describe the *device*: someone with an
 * English phone can be using a Spanish application, and what matters is the latter. Region
 * subtags are stripped because Whisper rejects them (`es-ES` throws).
 *
 * Pass the set of codes the model actually knows (from its `lang_to_id`) to have candidates
 * validated against it; without it, the first well-formed candidate wins.
 *
 * Returns `null` rather than guessing `'english'`: guessing would silently reproduce the very
 * bug this exists to prevent — with short utterances, autodetection returns the text translated
 * into English and nothing reports an error.
 */
export function pageLanguage(validLanguages?: Set<string> | null): string | null;

export class KodecTranscriber {
  constructor(opts?: LocalTranscriptionOptions & {
    onTranscript?: (t: TranscriptItem) => void;
    /**
     * Per-file progress while the weights load. Must be passed HERE, in the constructor: all of
     * the loading happens inside `init()`, so a callback assigned afterwards sees nothing.
     * See {@link KodecModelProgress} and the `progress` option of
     * {@link Kodec.enableLocalTranscription} for why it is opt-in.
     */
    onProgress?: (p: KodecModelProgress) => void;
  });
  /** What it cost to have the model ready. `null` until `init()` finishes. */
  readonly modelLoad: {
    ms: number | null; importMs: number | null; sessionMs: number | null;
    files: number; bytesLoaded: number | null; totalKnown: boolean | null;
    /** `true` when the model was loaded earlier by {@link Kodec.prepare} and adopted. */
    prepared?: boolean;
  } | null;
  /** Silero's verdict on the last utterance, or `null` when it is not loaded. */
  lastSilero: SileroMeasure | null;
  /**
   * Whether Silero VAD is actually filtering right now — not just requested. With the inference
   * worker the gate initialises *inside* it (the `load` message), and that can fail without
   * throwing anywhere an integrator would see; this is the programmatic way to check instead of
   * relying on the `console.warn` `init()` emits when `sileroVad` was requested but the gate
   * never came up.
   */
  readonly sileroReady: boolean;
  /**
   * `true` when inference runs in a dedicated Worker; `false` when it fell back to the main
   * thread (the Worker failed to start, or no `transformersUrl`/injected module reached it).
   * `false` is the case that costs video: every `transcribe()` call then blocks the thread that
   * also runs capture for as long as the inference takes — see
   * `local-transcription-enabled`'s `usesWorker`.
   */
  readonly usesWorker: boolean;
  /**
   * Why the Worker did not start, or `null` if it started — or was never attempted. Set by
   * `init()`; `usesWorker === false` on its own cannot tell "not attempted" from "attempted and
   * died", and those need different responses: a missing `transformersUrl` is yours to fix, a
   * `RangeError: Out of memory` from the device is not.
   */
  workerFailedBecause: string | null;
  /**
   * `true` only when the worker failed because the page's CSP forbids `blob:`: Kodec reads it from the
   * error text or, where the browser reports the block only to the page, from its
   * `securitypolicyviolation` event (`worker-src`, a `blob` URL). See
   * `Kodec.transcriptionStats.workerBlockedByCsp` for why it is separate from
   * `workerFailedBecause`.
   */
  workerBlockedByCsp: boolean;
  /**
   * Which onnxruntime binary the Worker actually loaded: `'plain'` | `'from-library'` |
   * `'explicit'` | `'webgpu'`, or `null` if the Worker never started. Set from the `load`
   * command's response. Without it a report cannot tell the plain artefact from `.asyncify`.
   */
  artifact: 'plain' | 'from-library' | 'explicit' | 'webgpu' | null;
  /** VAD counters for the whole session, including segments already closed by `pause()`. */
  readonly vadStats: Record<string, number>;
  /** `avg_logprob` of the last transcription — closer to 0 is more confident, `null` if no text. */
  lastAvgLogprob: number | null;
  /** Counters for what each anti-hallucination layer discarded. */
  stats: { discardedAnnotationOnly: number; discardedEmpty: number;
           discardedLowConfidence: number; discardedBySilero: number; emitted: number;
           /**
            * Utterances thrown away as repetition loops. Kept apart from `discardedLowConfidence`:
            * a low logprob says "the model was unsure", a loop says "the model got stuck" — and a
            * repeated token scores a HIGH logprob.
            */
           discardedRepetitionLoop: number;
           /**
            * `max-length` cuts below `minAvgLogprob` that were re-run split in two halves, and how
            * many ms of speech that recovered. Their ratio says whether the retry earns its cost.
            */
           retriedSplit: number;
           recoveredMs: number;
           /**
            * Utterances queued or in flight when the session stopped, so never transcribed.
            *
            * Counted in the same tick as `stop()` (`pending` reads 0 right after it), and
            * the utterance that was being transcribed counts here too, on both the worker and the
            * main-thread paths: after `stop()` no `transcript` or `transcribe-failed` is emitted and
            * nothing more enters `sessionSpeech()`.
            *
            * **Not a failure**, but it *is* lost text, so it is counted instead of being reported as
            * `transcribe-failed`: reported as errors, a session closed with a queue would be
            * indistinguishable from a broken inference.
            *
            * Stopping in the middle of a sentence gives 1 on a healthy device. A value that keeps
            * growing with the length of the queue is what says the device cannot keep up with the
            * speech: inference is slower than utterances arrive.
            *
            * ⚠️ **Do not reach for `vad.maxUtteranceMs` to fix it — it makes it worse.** On a slow
            * device the inference cost has a floor that barely tracks utterance length, so shorter
            * utterances mean more inferences at the same floor price: the queue grows faster and this
            * counter goes up.
            */
           lostOnClose: number;
           /**
            * Inferences that **threw**. The counter that makes a total failure distinguishable from
            * a total silence.
            *
            * 🔴 Without it, a total failure and a silent room produce the identical object: the
            * inference chain swallows the throw — correctly, or the chain would stay rejected — so
            * `emitted` and all five discard counters read `0`, with `vad.utterances` beside them
            * proving otherwise.
            *
            * A cause that makes **every** inference of a session throw — a configuration error, for
            * instance — leaves every other counter looking like silence, while the `error` event
            * carries the literal cause.
            *
            * **The event is still where the *why* lives** — this is what makes the failure visible
            * in the object an integrator already polls. Utterances rejected by `dispose()` are not
            * counted here; they are {@link lostOnClose}.
            *
            * If this is not zero, no amount of `emitted: 0` should be read as silence. Listen to
            * the `error` event with code `transcribe-failed` for the message.
            */
           inferenceErrors: number;
           /**
            * Utterances whose `avg_logprob` could not be read at all — `null`, not a low value.
            *
            * `makeMeter` derives its special-token cutoff from the loaded model's `eos_token_id`.
            * In multilingual Whisper the specials are the HIGH ids and this works. In a tokenizer
            * whose `eos` is LOW — `moonshine-base-ONNX` declares 2 — it counts no token at all, and
            * every utterance comes back `avgLogprob: null`. See {@link confidenceFilter}.
            *
            * ⚠️ **Per INSTANCE, not per session.** `enableLocalTranscription()` creates a new
            * `KodecTranscriber` on every call, and an integration that gates transcription by
            * segments calls `disableLocalTranscription()` once per segment — `pause()`/`resume()`
            * are not enough when the model itself has to be released. So this counter (and its
            * sibling) restart at zero on every segment; they do not describe the whole session.
            */
           confidenceMeasured: number; confidenceUnmeasurable: number };
  /**
   * Whether the `minAvgLogprob` confidence filter is actually able to discard anything, in three
   * DERIVED states — never stored:
   *
   * - `'off'` — the integrator passed `minAvgLogprob: null`. Nothing is being filtered, on purpose.
   * - `'inoperative'` — a threshold IS set, but this model's `avg_logprob` never comes back
   *   measurable (see `confidenceUnmeasurable`), so `discardedLowConfidence: 0` does not mean
   *   "everything passed" — it means nothing could be scored.
   * - `'active'` — at least one utterance has been scored, **or nothing has been scored yet**.
   *   This is the initial state, deliberately: declaring the filter broken before any evidence exists
   *   would be worse than the alternative, and `'off'` would be tautological when a threshold IS set.
   *   It also DOMINATES as soon as anything is scored, even after an earlier `'inoperative'` reading:
   *   `makeMeter` also returns `null` on a perfectly healthy meter when an utterance emitted no text
   *   token at all (pure `[Music]`), so latching on the first `null` would declare a working Whisper
   *   filter inoperative over one room noise. Consequence for a report read later: a
   *   session in which nobody spoke also reads `'active'`.
   *
   * ⚠️ **Describes this INSTANCE, not the session.** It is derived from `stats.confidenceMeasured`
   * / `confidenceUnmeasurable`, which restart at zero on every segment — see those fields for why. A
   * session gated in segments can read `'active'` on the current segment after an earlier one was
   * `'inoperative'`, with no memory of it.
   */
  readonly confidenceFilter: 'active' | 'inoperative' | 'off';
  /** The language actually in use once `init()` has run, or `null` when autodetecting. */
  language: string | null;
  /** Where {@link language} came from. `'autodetect'` means the text may come back in English. */
  languageSource: 'explicit' | 'page' | 'autodetect' | 'monolingual' | null;
  /**
   * Resolves to `this` once the model is loaded and ready, or to `false` when it refuses to load:
   * an explicit model on an effective `wasm` executor with no explicit `dtype` would silently fall
   * back to `fp32` — up to 4× the weights — so `init()` rejects it instead (see
   * `DTYPE_REQUIRED_MESSAGE`). Check for `false` before using the instance.
   */
  init(): Promise<this | false>;
  transcribe(mono16k: Float32Array, opts?: { language?: string }): Promise<string>;
  pushAudio(samples: Float32Array, srcRate?: number, startSample?: number | null): Promise<void>;
  /**
   * Install the translator from a VAD sample index (in the `startSample` scale given to
   * {@link pushAudio}) to epoch ms. `Kodec` sets it itself when it owns the transcriber; set it
   * only if you drive a standalone `KodecTranscriber`. Without it, `startMs`/`endMs` are `null`.
   */
  setSampleClock(fn: ((sample: number) => number) | null): void;
  pause(): void;
  resume(): void;
  flush(opts?: { timeoutMs?: number }): Promise<void>;
  takeDelta(): TranscriptDelta | null;
  /** Closes the stream: transcribes the utterance in progress, if any. */
  endStream(): Promise<void>;
  /**
   * Releases the model and all state. Synchronous and idempotent — `stop()` cannot afford to
   * wait on anyone. With a worker, the worker is terminated at once. Without one, the model's
   * onnxruntime sessions are released once the inference in progress (if any) settles — never under
   * a running inference, so an inference that never settles keeps them.
   */
  dispose(): void;
}

/** Which per-frame capture API to use. `'auto'` picks whatever the browser provides. */
export type CaptureMode = 'auto' | 'mstp' | 'rvfc';

/** Where the MediaPipe models run. `'auto'` = GPU, falling back to CPU if unavailable. */
export type MediaPipeDelegate = 'auto' | 'GPU' | 'CPU';

/**
 * Which MediaPipe models to load. The face model is **not** optional and has no key here:
 * all affect scoring depends on it, and its bounding box also drives rPPG sampling and the
 * adaptive gamma correction. Without a face there is no codec.
 *
 * **Both default to `false`.** This is not a performance tweak: on mid-range Android phones each
 * extra model takes a large share of the frame rate, and with hands or body on the rate can fall
 * below the 8 fps an rPPG pulse estimator needs (indicative ranges in MinSpecs). Turning hands on is
 * the difference between the pulse being estimable or not on the target device class.
 */
export interface ModelSelection {
  /** Hand landmarks, 21 points per hand, up to 2 hands. */
  hands?: boolean;
  /** Body pose, 33 points. Enabling it costs frame rate: see above. */
  body?: boolean;
}

/**
 * Whether a model was running, as it travels on the wire and in the backend's JSON reply.
 * `unknown` is what a frame from a client older than wire v4 decodes to — those frames carry
 * zeros there, and zero must never assert "off".
 *
 * The JS-side `packet.models` uses plain booleans instead: in the browser there is no such
 * thing as "unknown", the client knows exactly what it loaded.
 */
export type ModelState = 'unknown' | 'off' | 'on';

/** Delegate MediaPipe actually got. Landmarks are **not** bit-identical between the two. */
export type DelegateName = 'CPU' | 'GPU';
/**
 * Where the frames come from. `mstp` / `rvfc` are the live routes picked at `start()` (`rvfc` is the
 * only one on WebKit); `offline` means a recorded file fed through {@link Kodec.processFrame} after
 * {@link Kodec.startOffline}. On the KPN wire `offline` travels as `0` (unknown): the frame's capture
 * byte has no value for it, and adding one would be a wire-format change.
 */
export type CaptureRoute = 'mstp' | 'rvfc' | 'offline';

/**
 * Luminance of the face, computed on every frame whose PREVIOUS frame had a face. Since 5.1.0.
 *
 * It is the median of the BT.601 luma (`0.299 R + 0.587 G + 0.114 B`) over the face crop, taken from
 * the uncorrected pixels — the same median the adaptive gamma already computes to decide whether to
 * correct, so exposing it costs nothing. The crop is the PREVIOUS frame's face box over THIS frame's
 * pixels, which is how the gamma decision works: on the first frame after a face (re)appears there is
 * no reading, and on the first frame after it leaves there still is one.
 *
 * `null` means **no reading**, never "dark". Where "too dark" starts is the consumer's decision:
 * `corrected` only says what the codec did for MediaPipe's input, not a judgement on capture quality.
 */
export interface FaceLuma {
  /** Median luma of the face crop, 0–255, rounded to 0.1. */
  median: number;
  /** The gamma that would bring that median to mid-grey, rounded to 0.01 (0.1–4.0). */
  gamma: number;
  /** Whether this frame was gamma-corrected before MediaPipe saw it (`gamma < 0.85`). */
  corrected: boolean;
}

/** What {@link Kodec.processFrame} resolves with once the frame's `landmarks` event has fired. */
export interface OfflineFrameResult {
  /** `originEpochMs + ptsMs`, rounded — the same value as the event's `clientTsMs`. */
  clientTsMs: number;
  faceDetected: boolean;
  /** The same value as the event's `faceLuma`. Since 5.1.0. */
  faceLuma: FaceLuma | null;
}

/**
 * How the capture is actually going, over the last closed ~1 s window. Wire v5.
 *
 * Exists because the real frame rate ranges from ~5 to 30 fps across devices and none of it
 * used to travel in the frame — `TARGET_FPS = 30` only caps from above. Gate anything that
 * assumes a rate on this, the way audio features gate on `audio_quality.trust`.
 */
export interface CaptureQuality {
  /**
   * Frames per second delivered, or `null` when no window has closed yet — which is not
   * the same as `0`. Zero means the session is running and delivering nothing.
   *
   * Always `null` after {@link Kodec.startOffline}: there it would measure the speed of whoever
   * feeds the frames, not the rate of the recording.
   */
  fps: number | null;
  delegate: DelegateName | null;
  capture: CaptureRoute | null;
  /** Frames MediaPipe rejected during the last window. */
  droppedWindow: number;
  /** Frames rejected since `start()`. Saturates at 65,535, as it does on the wire. */
  droppedTotal: number;
  /**
   * Frames discarded by the `fps` cap since `start()` — they arrived before their slot on the
   * `1000/fps` grid. **This is the cap working, not loss**: a 60 fps source under `fps: 30` caps
   * half its frames and is perfectly healthy. Kept apart from `droppedTotal`, which only ever means
   * MediaPipe rejected a frame. Event only — it does not travel in the KPN frame.
   */
  cappedTotal: number;
}

export interface KodecOptions {
  /**
   * What {@link Kodec.prepare} returned. `start()` adopts its face models instead of loading them
   * (waiting for them under its own limits if they are still loading), and
   * `enableLocalTranscription()` adopts its speech model when the load options match. Each part of a
   * handle is adopted once; `stop()` of a session that ran releases whatever it did not adopt,
   * unless `keepUnadopted` is set.
   */
  prepared?: KodecPrepared;
  /**
   * Keep in the `prepared` handle what this session did not adopt. Default `false`: `stop()` of a
   * session that ran releases it. With any truthy value, `stop()` of a session that ran — including
   * the internal one after `capture-failed` — leaves the unadopted parts in the handle, still loading
   * if they were, and frees the handle so the next instance can adopt them. A `stop()` while
   * `start()` is still waiting for the handle's face releases that face, as without the option. An
   * `enableLocalTranscription()` waiting for
   * the handle's speech rejects at once with "Kodec is not running", and
   * `disableLocalTranscription()` stops waiting without releasing it. What the session did adopt is
   * closed as always. It has no effect after `startOffline()`, and where
   * {@link Kodec.keepHeldBack} reports `speech`, the speech part is released anyway. Release the
   * handle yourself with `release()` when no instance will adopt it.
   */
  keepUnadopted?: boolean;
  /**
   * The default of every `stop()` of this instance: keep the loaded models for the next session — see
   * {@link Kodec.stop}. It is also what the internal stop after `capture-failed` and
   * `disableLocalTranscription()` follow. It includes `keepUnadopted`, except that what this session
   * did not adopt from its `prepared` handle goes to the returned handle instead of staying in the
   * original one.
   */
  keepModels?: boolean;
  /**
   * Capture route. `'mstp'` = `MediaStreamTrackProcessor` (Chromium); `'rvfc'` = hidden
   * `<video>` + `requestVideoFrameCallback`, the only route available on WebKit/iOS.
   * `'auto'` (default) prefers `mstp` and falls back to `rvfc`.
   * Forcing `'rvfc'` on desktop Chromium is the way to exercise the Safari path.
   */
  capture?: CaptureMode;
  /**
   * MediaPipe delegate for the three landmark models. Defaults to `'auto'` — GPU, falling
   * back to CPU if the models cannot be created, with a `mediapipe-gpu-unavailable` error.
   *
   * The gap is not marginal: on a laptop integrated GPU with all three models detecting, the CPU
   * delegate runs at roughly a quarter of the GPU's frame rate.
   * On CPU the codec cannot reach the 30 fps its own frame contract assumes. Pin `'CPU'` only
   * for a driver that cannot do the GPU delegate, and expect to lose the frame rate.
   *
   * Pinning a value disables the fallback: `init()` rejects instead of degrading silently,
   * because someone who pins is diagnosing something and needs to see the failure.
   */
  delegate?: MediaPipeDelegate;
  /**
   * Which models to load. Defaults to `{ hands: false, body: false }` — face only.
   * See {@link ModelSelection} for why.
   */
  models?: ModelSelection;
  /** Target frame rate. Defaults to 30. */
  fps?: number;
  /** Signed session token presented on the WebSocket handshake (required for real audio). */
  token?: string | null;
  /**
   * Session identifier supplied by the integrator — pass the one your own system already
   * uses so both sides name the same session. When
   * omitted, Kodec generates its own with `crypto.randomUUID()`.
   *
   * **Must be a UUID.** Anything else is rejected with a warning and a fresh one is
   * generated instead: this value surfaces in events and is the obvious candidate to end
   * up in telemetry, so an identifier carrying personal data must not get in this way.
   */
  sessionId?: string;
  /**
   * Skip opening the WebSocket entirely — when your app delivers the events itself, or offline.
   * **Defaults to `true` since 5.0.0**: an `endpoint` alone no longer opens a socket, pass
   * `skipWs: false` as well. An endpoint without an explicit `skipWs` logs a warning.
   */
  skipWs?: boolean;
  /** Override the MediaPipe tasks-vision ESM bundle URL. */
  visionUrl?: string;
  /** Override the MediaPipe WASM runtime URL. */
  wasmUrl?: string;
  /** Override the face landmarker model URL. */
  faceModel?: string;
  /** Override the hand landmarker model URL. */
  handModel?: string;
  /** Override the pose landmarker model URL (`pose_landmarker_lite` for constrained devices). */
  poseModel?: string;
}

/**
 * State of a browser audio-processing feature.
 * `'unknown'` is not an edge case: it is what WebKit returns, since it does not implement
 * the `autoGainControl` constraint nor report it in `getSettings()`.
 */
export type AudioProcessingState = 'off' | 'on' | 'unknown';

export interface AudioQuality {
  /** Automatic gain control. */
  agc: AudioProcessingState;
  /** Noise suppression. */
  ns: AudioProcessingState;
  /** Echo cancellation. */
  ec: AudioProcessingState;
  /**
   * `true` only when AGC, noise suppression and echo cancellation are *all* provably off.
   *
   * Gate anything that depends on absolute audio intensity (`energy`, `shimmer`, and arousal
   * derived from them) on this flag: when it is `false`, those values are not comparable
   * across sessions or devices. Always `false` on iOS.
   *
   * Covers the browser layer only — it cannot see Bluetooth headset AGC, Windows microphone
   * enhancements or macOS/iOS Voice Isolation.
   */
  trust: boolean;
}

export type KodecStatus =
  | 'loading' | 'ready' | 'connected' | 'reconnecting'
  | 'ws-error' | 'stalled' | 'stopped';

/**
 * Head orientation in **radians**, as ZYX Euler angles extracted from MediaPipe's facial
 * transformation matrix (column-major, OpenGL convention), rounded to four decimals.
 */
export interface EulerAngles {
  /** Radians. */
  pitch: number;
  /** Radians. */
  yaw: number;
  /** Radians. */
  roll: number;
}

export interface RppgRegions {
  forehead: number;
  left_cheek: number;
  right_cheek: number;
  nose: number;
  chin: number;
}

/** Per-frame metadata emitted locally. The full feature arrays travel in the binary frame. */
export interface KodecPacket {
  session: string;
  seq: number;
  /** Unix timestamp in seconds. */
  t: number;
  /** `luma` is the same value as the `landmarks` event's `faceLuma` (since 5.1.0). */
  face: { detected: boolean; n_landmarks: number; pose: EulerAngles | null; luma: FaceLuma | null };
  /** Green-channel cardiac signal. `r` and `b` are always 0. */
  rppg: { r: number; g: number; b: number };
  rppg_regions: RppgRegions;
  gamma: { applied: boolean; val: number };
  audio: {
    energy: number; zcr: number; vad: boolean;
    f0: number; voiced: boolean; hnr: number;
    centroid: number; rolloff: number;
    f1: number; f2: number;
  };
  /** Hands detected this frame (0–2). Meaningless unless `models.hands` is true. */
  hands: number;
  /** Body pose detected this frame. Meaningless unless `models.body` is true. */
  body: boolean;
  /**
   * Which models were running. Without this, `hands: 0` and `body: false` cannot be told apart
   * from "the model was switched off" — the same ambiguity the audio-quality block exists to
   * avoid. Check it before concluding anything from the two fields above.
   */
  models: { face: true; hands: boolean; body: boolean };
  /**
   * Size of the binary frame this packet describes, in bytes.
   *
   * It is a constant of the wire format, not a measurement of this frame, and it CHANGES between
   * wire versions — 8,840 in 1.0.4, 10,240 from 2.0.0. Declared `number` on purpose: a literal
   * type would make every value TypeScript accepts wrong as soon as the wire version changes, and a
   * comparison against the real one a compile error. Do not narrow it.
   */
  frame_bytes: number;
}

/*
 * ⚠️ There is deliberately NO `capture_quality` on the packet.
 *
 * The frame rate, delegate and dropped-frame counts travel on the `capture-quality` event and
 * the `captureQuality` getter, which is where they belong: they describe the SESSION, not this
 * frame, and repeating them 30 times a second on the hot path buys nothing.
 */

/**
 * What {@link Kodec.vadStats} and `KodecTranscriber.vadStats` deliver (typed there as
 * `Record<string, number>`).
 *
 * The counters are summed over the whole session, including segments already closed by `pause()`,
 * and other counters (`discardedNoise`, `discardedUnvoiced`) travel beside the ones declared here.
 * `threshold` and `noiseFloor` are not summed: they come from the live detector, or from the last
 * one closed, and they are absent until a detector has run.
 *
 * Those two are what separate "nobody spoke" from "the mic comes in below the threshold" — from the
 * outside both are an empty transcript, and they call for opposite actions: retake, or raise the gain.
 */
export interface VadStats {
  /** Utterances emitted so far. */
  utterances: number;
  /** Utterances thrown away for being shorter than `minSpeechMs`. */
  discardedShort: number;
  framesSeen: number;
  /** Frames taken for speech. Zero with `framesSeen > 0` means the threshold is wrong. */
  voicedFrames: number;
  /** RMS threshold currently in force. */
  threshold: number;
  /** Background noise level the detector has learned. */
  noiseFloor: number;
}

/**
 * Silero's verdict on one utterance — or, when its inference blew up, only the error. After a Silero
 * failure there is no `accepted`: narrow with `'error' in m` before reading it.
 */
export type SileroMeasure =
  | { windows: number; voiced?: number; ratio: number | null; mean: number | null;
      max: number | null; accepted: boolean }
  | { error: string };

export interface TranscriptItem {
  text: string;
  lang?: string;
  final: boolean;
  speaker: string | number | null;
  /**
   * Ordinal of this utterance within the session, assigned when it is QUEUED — so it has gaps where
   * utterances were discarded, and it is the real timeline (arrival order is not). The `transcript`
   * event composes `utteranceId` from it as `<sessionId>:<utteranceSeq>`. Always there at runtime;
   * optional in the type so that code building these objects keeps compiling.
   */
  utteranceSeq?: number;
  /**
   * ⚠️ **Optional, and in practice absent here.** The items that `takeTranscriptDelta()` returns
   * (and that a standalone `KodecTranscriber` passes to `onTranscript`) never carry it: the id is composed only on the `transcript` EVENT, which is where
   * the session id lives. Read {@link KodecTranscript.utteranceId} there, or build it from
   * `utteranceSeq`.
   */
  utteranceId?: string;
  /**
   * Epoch ms when this utterance *started being spoken* — not when inference finished.
   *
   * ⚠️ `null` when the audio clock anchor is unavailable. **Check it before doing arithmetic**:
   * `null - offset` is `0` in JavaScript, and `0` read as an epoch is the epoch itself. Kodec warns
   * once and raises `transcript-no-clock` the first time it happens.
   */
  startMs: number | null;
  /** Epoch ms when it finished. */
  endMs: number | null;
  /** Milliseconds of actual speech, silence excluded. */
  spokenMs: number;
  /**
   * `true` when this text was RESCUED: a 15 s `max-length` cut scored below `minAvgLogprob`, Kodec
   * re-ran it split in two halves, and this is what passed the same filters. `startMs`/`endMs`/
   * `spokenMs` then describe the rescued halves only. Always a boolean in current builds — absent
   * means an older Kodec.
   *
   * Why it exists: in those cuts Whisper often has not written "the speech, with doubts" but STOPPED —
   * «Gracias.» or «The» for 15 s of clear talk. Discarding those cuts outright can lose tens of
   * seconds of one long answer.
   */
  retried?: boolean;
  /** Same as {@link KodecTranscript.avgLogprob}. Declared on the item since 4.2.1; always there at runtime. */
  avgLogprob?: number | null;
  /** Same as {@link KodecTranscript.closedBy}. Declared on the item since 4.2.1; always there at runtime. */
  closedBy?: 'silence' | 'max-length' | 'flush' | null;
  /** Same as {@link KodecTranscript.latencyMs}. Declared on the item since 4.2.1; always there at runtime. */
  latencyMs?: number;
  /** Silero's measure on this utterance, or `null` when Silero is not loaded (the default). Since 4.2.1. */
  silero?: SileroMeasure | null;
}

export interface TranscriptDelta {
  text: string;
  startMs: number | null;
  endMs: number | null;
  /** Sum of spoken time across the utterances in this delta — not the span. */
  spokenMs: number;
  items: TranscriptItem[];
}

export interface KodecTranscript {
  type: 'transcript';
  text: string;
  lang?: string;
  final?: boolean;
  speaker?: string | number | null;
  seq?: number;
  /**
   * Stable id for this utterance, unique within the session (`<sessionId>:<utteranceSeq>`). Use it to
   * group: if a per-word breakdown is ever sent, every word of one utterance shares it. Always present on
   * the event. Optional in the type only so that code building these objects (mocks)
   * keeps compiling.
   */
  utteranceId?: string;
  /** Silero's measure on this utterance, or `null` when Silero is not loaded (the default). Since 4.2.1. */
  silero?: SileroMeasure | null;
  /**
   * How long this text took to arrive, from the moment the person stopped speaking: the VAD's closing
   * silence + the wait in the queue + the inference. **Not** the inference time: on a slow
   * device the queue can add several seconds on top of the inference.
   *
   * Monotonic (`performance.now()`), so it exists even where the audio clock has no anchor and
   * `startMs`/`endMs` are `null`.
   */
  latencyMs?: number;
  /**
   * How the VAD closed this utterance.
   *
   * `'max-length'` means it hit `vad.maxUtteranceMs` **without a single pause** — so `spokenMs` equalling the
   * cap is a forced cut, not a coincidence. Worth reading: back-to-back `'max-length'` cuts mean the VAD
   * never closed on silence, and sentences are being fused.
   */
  closedBy?: 'silence' | 'max-length' | 'flush' | null;
  /**
   * Epoch seconds when this was *emitted* — kept for compatibility, but it lands seconds
   * after the speech it describes. **Use `startMs` to attribute speech.**
   */
  t?: number;
  /** Epoch ms when the utterance started being spoken. `null` if the clock is unavailable. */
  startMs: number | null;
  endMs: number | null;
  /** Milliseconds of actual speech, silence excluded. */
  spokenMs: number;
  /**
   * `avg_logprob`: how confident the model is in this text. Negative; closer to 0 is better.
   * Clear speech scores close to 0; noise scores far below `-1`. `null` when there were no text
   * tokens to score.
   *
   * Emitted always so a threshold can be chosen from real sessions; filtering by it is opt-in via
   * `minAvgLogprob`.
   */
  avgLogprob?: number | null;
  /**
   * `true` when this text was RESCUED: a 15 s `max-length` cut scored below `minAvgLogprob`, Kodec
   * re-ran it split in two halves, and this is what passed the same filters. `startMs`/`endMs`/
   * `spokenMs` then describe the rescued halves only. Always a boolean in current builds — absent
   * means an older Kodec.
   *
   * Why it exists: in those cuts Whisper often has not written "the speech, with doubts" but STOPPED —
   * «Gracias.» or «The» for 15 s of clear talk. Discarding those cuts outright can lose tens of
   * seconds of one long answer.
   */
  retried?: boolean;
}

/** A transcription that was thrown away, so false positives can be audited. Page-local. */
export interface KodecTranscriptDiscarded {
  /**
   * The raw text, before it was discarded. Never leaves the device — this is a DOM event.
   *
   * **Breaking: was `string`, now `string | null`.** `'anti-stuck'` discards audio the VAD never
   * handed to a model at all, so there is no text — and it travels as `null`, explicit, never
   * absent: an absent key would make this discard indistinguishable from one produced by an older
   * Kodec that could not report it.
   */
  text: string | null;
  /**
   * **Breaking: `'repetition-loop'` is new in 4.0.0.** It closes the one hallucination that gets
   * through every other layer here: Whisper repeating a word — or a group — a hundred times over.
   * The VAD passes it because the audio really was speech, and `minAvgLogprob` passes it because a
   * REPEATED token scores HIGH confidence. A typical case is speech in one language with the model
   * pinned to another: a single token repeated a hundred times.
   */
  reason: 'only-annotation' | 'low-confidence' | 'silero-vad' | 'anti-stuck' | 'repetition-loop';
  /**
   * Only present for `reason: 'repetition-loop'`: what repeated, and how much of the text it ate.
   *
   * ⚠️ `tokens` — repeated tokens, `runs * n` — is **the whole criterion**, so it is the field to read
   * when auditing a discard.
   */
  repetition?: { unit: string; n: number; runs: number; tokens: number; coverage: number };
  avgLogprob?: number | null;
  /** Silero's measure on the same utterance, so the layers' criteria can be compared. */
  silero?: SileroMeasure | null;
  /**
   * Only present for `reason: 'anti-stuck'`: how much audio was thrown away, in milliseconds. Up
   * to `maxUtteranceMs` per discard.
   */
  discardedAudioMs?: number;
  /**
   * **WHEN the discarded utterance was spoken, and how much speech it took with it.** Present on
   * every reason except `'anti-stuck'`, which comes from the VAD and has `discardedAudioMs` instead.
   * Same clock and same meaning as on `transcript`: `startMs`/`endMs` are epoch ms stamped at capture,
   * `null` without an audio clock anchor.
   *
   * Without them a discard cannot be attributed to a step of your flow — and the confidence filter can
   * throw away two consecutive 15 s cuts of one long answer.
   */
  utteranceSeq?: number;
  startMs?: number | null;
  endMs?: number | null;
  spokenMs?: number;
  closedBy?: 'silence' | 'max-length' | 'flush' | null;
  /**
   * `true` when this is one HALF of a `max-length` cut that was re-run after scoring below
   * `minAvgLogprob`, and that half failed again. Both halves share the cut's `utteranceSeq`; the times
   * are the half's own. Nothing is counted twice: when a cut is retried, only its halves can be discarded.
   *
   * ⚠️ A half that came back EMPTY is reported as `reason: 'low-confidence'` with `text: ''` and usually
   * `avgLogprob: null` (no text tokens to score): the reason is the WINDOW's, which had already failed —
   * it was half a window of continuous voice, not "nobody spoke".
   */
  retried?: boolean;
}

export interface KodecError {
  /**
   * - `capture-failed` — the capture loop could not start, or the face model was lost and could not be
   *   reloaded (`cause: 'prepared-face-lost'` or `'face-context-lost'`); the session is being stopped.
   * - `capture-stalled` — no frames for several seconds (iOS pauses `<video>` on interruptions).
   * - `video-play-failed` — the hidden `<video>` element refused to play.
   * - `kpn-pack-drift` — layout invariant broken; the frame was dropped rather than sent corrupt.
   * - `transcribe-failed` — one inference failed; the chain recovers and keeps going.
   * - `mediapipe-gpu-unavailable` — the GPU delegate could not be created; running on CPU at
   *   roughly a quarter of the frame rate. Not fatal, but the session is degraded.
   * - `no-video-track` — the stream has no video track: `start()` rejects.
   * - `no-audio-track` — the stream has no audio track; the session continues with video only.
   * - `audio-suspended` — the `AudioContext` did not start within the deadline (typically iOS
   *   outside a user gesture).
   * - `audio-start-failed` — starting audio threw; the session continues with video only.
   * - `track-ended` — a track ended (device disconnected); carries `kind`. Also when `start()` gets a
   *   video track that has already ended (a stopped or reused stream): `start()` rejects, open a new
   *   stream.
   * - `prepared-already-adopted` — the prepared handle was adopted by another instance; this one
   *   loads normally.
   * - `prepared-stale` — part of the prepared handle was loaded with different load options
   *   (listed in `fields`); it is released and the requested configuration is loaded.
   * - `prepared-face-lost` — an adopted face model rejected its first frames (`dropped` of them in a
   *   row, currently 10). It is closed and reloaded once with the limits given
   *   to `start()`; while it reloads, frames are skipped and `status` goes `'loading'` → `'ready'`.
   *   If the reload fails, or the reloaded model loses its first frames too, the session stops with
   *   `capture-failed`. Live sessions only. With `cause: 'context-lost'` (and `dropped: 0`) the
   *   adopted model lost its GPU context instead — see `face-context-lost`; the reload is the same.
   * - `face-context-lost` — the face model this session loaded lost its GPU context (a driver reset,
   *   the system resuming from sleep, a GPU process crash). Without a context the model returns no
   *   faces and throws nothing, so this is the only sign of it. It is closed and reloaded once, exactly
   *   like `prepared-face-lost`: no `landmarks` while it reloads, `status` goes `'loading'` →
   *   `'ready'` when it is back. The reload takes the `timeoutMs` and `stallMs` given to `start()` and
   *   counts them again from zero — not what was left of them. Without a `timeoutMs` it has no bound,
   *   and there are no `landmarks` until it finishes or `stop()` is called. A second loss in the
   *   same session, or a failed reload, stops it with `capture-failed` and
   *   `cause: 'face-context-lost'`. A loss before the first frame does not make `start()` reject:
   *   the warning arrives with the first frame. Only with the GPU delegate (the CPU one has no context
   *   to lose), and live sessions only. Known limit: where `OffscreenCanvas` has no WebGL2
   *   (Safari 16.x) the loss is not watched, so there it is still silent — the session goes on with
   *   no faces and no error.
   * - `wasm-needs-worker` — transcription was enabled with `allowWasmWorker` and the inference
   *   Worker did not start, so it is not enabled (see that option). With `workerFailedBecause` and
   *   `workerBlockedByCsp`.
   */
  code: 'capture-failed' | 'capture-stalled' | 'video-play-failed' | 'kpn-pack-drift'
      | 'transcribe-failed' | 'transcript-no-clock' | 'mediapipe-gpu-unavailable'
      | 'no-video-track' | 'no-audio-track' | 'audio-suspended' | 'audio-start-failed'
      | 'track-ended' | 'prepared-already-adopted' | 'prepared-stale' | 'prepared-face-lost'
      | 'face-context-lost' | 'wasm-needs-worker' | string;
  message?: string;
  /** On `prepared-stale`: the load options that differ. */
  fields?: string[];
  /** On `prepared-face-lost`: how many frames in a row the model rejected (`0` with `cause: 'context-lost'`). */
  dropped?: number;
  /**
   * Present on `capture-stalled`, and it separates the two causes an integrator would otherwise have
   * to guess between: `'main-thread-blocked'` means the tick that measures capture did not run —
   * something on the main thread held it, typically a WASM inference — while `'no-frames'` means the
   * tick ran fine and no new frame arrived — iOS pausing the `<video>` on an interruption, or a source
   * that keeps repeating the same timestamp (those frames are skipped, so they do not count). Different cause, different fix. On `capture-failed`,
   * `'prepared-face-lost'` or `'face-context-lost'` when it was the face model, not the capture loop.
   * On `prepared-face-lost`, `'context-lost'` when the adopted model lost its GPU context rather than
   * rejecting frames.
   */
  cause?: 'main-thread-blocked' | 'no-frames' | 'prepared-face-lost' | 'face-context-lost' | 'context-lost';
  /**
   * Present on `capture-stalled` with `cause: 'main-thread-blocked'`, always as a boolean: `true`
   * when the tab was hidden at any point during the gap. Hidden tabs space timers out (Chrome's
   * intensive throttling, to one minute), so the gap can exceed the threshold with nothing blocking
   * the thread. It is marked, not silenced — a hidden tab can be blocked too. Count these apart.
   */
  hidden?: boolean;
  [key: string]: unknown;
}

/**
 * The `landmarks` event. Unlike the KPN frame this is plain JS, so adding keys is backwards
 * compatible — but the shape is a contract for anyone feeding these into a model.
 */
export interface LandmarksEvent {
  /** Epoch ms of the frame these landmarks came from. */
  clientTsMs: number;
  /**
   * 478 face landmarks as `[x, y, z]` when a face is detected, and an **empty array** when none is
   * (no face in the frame, or MediaPipe found none). Never another count. See {@link FeatureMeta}
   * for the coordinate space.
   */
  landmarks: [number, number, number][];
  /**
   * The 52 blendshape scores in **MediaPipe's order**, copied without reordering: `_neutral` at
   * index 0, then 51 ARKit-named shapes (no `tongueOut`) — `jawOpen` is 25, `mouthSmileLeft` /
   * `mouthSmileRight` are 44 / 45. Not ARKit's order. Empty when `landmarks` is.
   */
  blendshapes: number[];
  /** Luminance of the face, or `null` when there is no reading — never "dark". See {@link FaceLuma}. Since 5.1.0. */
  faceLuma: FaceLuma | null;
  meta: FeatureMeta;
}

/**
 * How to read the landmarks. This block exists because getting it wrong is expensive and
 * silent: treating `z` as normalised image space degrades any model trained on the real
 * convention, and nothing fails — the model just quietly gets worse.
 */
export interface FeatureMeta {
  /** Version of this metadata block, not of the KPN wire format. */
  wire: number;
  extractor: 'kodec';
  /** `x`,`y` are fractions of the frame — so you need the resolution below to un-normalise. */
  space: 'frame';
  /** `z` is in units of image WIDTH (MediaPipe's convention), not normalised to [0,1]. */
  z: 'mediapipe_width';
  /** `runningMode` of the FaceLandmarker. */
  mode: string;
  /** Detection / presence / tracking confidence thresholds. */
  thresholds: [number, number, number];
  image_width: number;
  image_height: number;
  /**
   * The client's **per-frame** timestamp in epoch ms — the same value as the event's `clientTsMs`,
   * duplicated inside the block on purpose: whoever persists `meta` as a block gets the real spacing
   * between frames for free, while a receiver's own timestamp arrives in bursts when frames are
   * batched, so it only works as a coarse ordering.
   *
   * ⚠️ **This is the one field here that is not configuration.** Everything else in this block is
   * constant for the whole session; this changes every frame. A consumer that reasonably stores `meta`
   * **once per session** would keep the timestamp of whichever frame happened to be first, with no way
   * to know it means nothing. If you persist it, persist it per frame.
   *
   * And it is not a second source of truth: `clientTsMs` outside the block stays primary. This is a
   * convenience copy for block-persisters, and it comes from the same variable on the same line, so the
   * two cannot diverge.
   */
  client_ts_ms: number;
  /**
   * Where MediaPipe actually ran. The `.task` models are float16 and the CPU delegate runs
   * them in FP32 while the GPU one runs FP16, with different image preprocessing — so
   * landmarks are **not** bit-identical between the two. Features extracted under one
   * delegate and served under the other are a train/serve skew; this field is what makes
   * that detectable. `null` only before `init()`.
   */
  delegate: Exclude<MediaPipeDelegate, 'auto'> | null;
  /**
   * Where the frame came from: `'mstp'` / `'rvfc'` from a live camera, `'offline'` from a recorded
   * file fed through {@link Kodec.processFrame}. Since 4.2.0; absent from older builds.
   */
  capture: CaptureRoute;
}

/**
 * Why the transcription stopped, when, and what was judged. `null` means **checked, and it did not
 * stop** — the key itself is never absent from a 2.2+ build, and that asymmetry is the whole point:
 * an **absent** key means a Kodec older than 2.2, which could not answer the question at all.
 *
 * 🔴 **Why it exists.** The `transcription-refused` event fires once and travels nowhere, so without
 * this a backend receiving text that covers the first 60 s of a 120 s session **cannot tell "the
 * person stopped talking" from "Kodec stopped transcribing"**.
 *
 * Read it from {@link Kodec.transcriptionCutBy}, which answers even when there is no text.
 */
export interface TranscriptionCut {
  /**
   * The two `'while-running'` motives are the in-session guards; the rest are the gate refusing up front.
   * Same string as the matching `transcription-refused` event's `reason`, deliberately — one vocabulary.
   */
  reason: 'slow-transcription' | 'video-cost'
    | 'no-webgpu' | 'ladder-exhausted' | 'video-cost-veto' | 'no-memory-to-learn'
    | 'dtype-required';
  /**
   * `'at-the-gate'` = it never started, so there is no text and never was. `'while-running'` = it was
   * transcribing and a guard switched it off, which is the case that is otherwise invisible.
   *
   * Without this discriminator, `utterancesBefore: 0` is ambiguous — it also happens when the
   * session started fine and nobody spoke before the cut. Same rule as everywhere else in this
   * codebase: zero is not an answer.
   */
  when: 'at-the-gate' | 'while-running';
  /*
   * ⚠️ The `'at-the-gate'` invariant above — *no text, and never was* — is **enforced**, not merely
   * documented. A gate refusal cannot overwrite an `'while-running'` mark, and starting clears a previous
   * `'at-the-gate'` one. Without both, gating transcription by segments would break it: a guard veto
   * in segment 1 makes the gate refuse segment 2, and that refusal would land `'at-the-gate'` on a
   * session that demonstrably had text.
   */
  /**
   * Wall-clock epoch ms, from `Date.now()` — **not** the audio clock. The transcript's own timestamps
   * come from the `AudioContext` sample counter plus its anchor, and that **freezes while the tab is
   * hidden**, so it can drift by tens of seconds. This instant does not have that failure mode.
   */
  atEpochMs: number;
  executor: 'webgpu' | 'wasm' | null;
  /**
   * How many utterances had arrived before the cut, across every segment of the session.
   *
   * `null` means it could not be counted — the read is guarded, because `#anotaCorte()` runs *before*
   * `disableLocalTranscription()` and a throw there would leave the veto half-done: recorded, and the
   * transcription still on. `null` is honest; a `0` would look like a measurement.
   */
  utterancesBefore: number | null;
  /**
   * Which magnitude was **judged**, by name. One per guard, plus the degraded case:
   *
   * - `'deviceCostMs'` — the latency guard's normal criterion: inference plus the VAD's closing
   *   silence, **without** the queue.
   * - `'latencyMs'` — the same guard when the inference could not be timed. Worse criterion, but
   *   better than judging nothing, and named so a report never compares it against the other.
   * - `'stallMs'` — the **stall** guard: how long capture stopped. Judged against
   *   `tolerableStallMs(fps)`, so its `thresholdMs` moves with the frame rate rather than being
   *   a constant.
   * - `null` — at the gate, which decides on capability or on a stored veto rather than by measuring
   *   now.
   *
   * Named inside the object on purpose: a report carrying `magnitudeMs` without saying *what* it
   * is cannot be compared against anything. Same reasoning as `timesIn: 'epoch'`.
   */
  magnitude: 'deviceCostMs' | 'latencyMs' | 'stallMs' | null;
  /**
   * The judged magnitude in ms — **not** the total latency. The queue rises with the load of the
   * moment, so `latencyMs` describes the instant and not the device. Same criterion as
   * `saveVideoVeto()`, and for the same reason.
   */
  magnitudeMs: number | null;
  /** `TOLERABLE_LATENCY_MS`, or `tolerableStallMs(fps)` for the stall guard. `null` at the gate. */
  thresholdMs: number | null;
  /**
   * How many times this session was left without transcription. The object itself describes **the
   * last** event, because what matters when the session closes is how it ended; the counter is
   * what keeps a cut/re-enable/cut sequence from reading as a single cut.
   *
   * 🔴 **It counts cuts, not refusals.** An `'while-running'` veto always increments. A gate refusal
   * increments only when nothing had happened yet — because a guard veto **stores a veto**, so the
   * gate refuses on it for every following segment, and counting those would give N cuts for one physical
   * hole. A repeated refusal updates the details without inventing a cut.
   *
   * The two precedence rules make the counter self-consistent, and they are worth knowing:
   * `'at-the-gate'` never overwrites `'while-running'`, and a transcription that actually **starts**
   * clears a previous `'at-the-gate'` mark (never an `'while-running'` one). Since `'while-running'` can only
   * arise after a successful start, the two states never mix: the counter is `0`, or `1` for a
   * refusal, or `N` for N guard vetoes.
   *
   * Inside the object rather than beside it: whatever carries this object under one key keeps it whole,
   * and a second key would re-create the absent-versus-zero problem this field exists to solve.
   */
  cutsTotal: number;
}

/** Event name → `event.detail` payload. */
export interface KodecEventMap {
  status: KodecStatus;
  packet: KodecPacket;
  landmarks: LandmarksEvent;
  /** Whatever the server sent back, parsed as JSON. */
  response: unknown;
  error: KodecError;
  /** Which MediaPipe delegate the session actually got, fired once after the models load. */
  delegate: Exclude<MediaPipeDelegate, 'auto'>;
  'audio-quality': AudioQuality;
  /** Only fired when something is explicitly `on`. Prefer `audio-quality`. */
  'audio-processing-on': { enabled: string[] };
  /**
   * Something is about to travel over cleartext `ws://` (localhost excepted).
   *
   * It fires when the WebSocket connects, so it covers everything that uses the socket: a KPN session
   * over `ws://` sends 478 facial landmarks — biometric data —, an 80-band mel spectrogram of the voice
   * and, with transcription on, the literal text, unencrypted. `what` names what is about to travel, so
   * the event is actionable rather than just an alarm.
   */
  'insecure-transport': { endpoint: string; what?: string };
  /**
   * Progress loading the speech model. **Only fires if you passed `progress: true`** to
   * {@link Kodec.enableLocalTranscription} — see there for why it is opt-in.
   *
   * It exists because the load can take **well over a minute** on a phone over a mobile network, and without
   * it Kodec says nothing during all of it. A non-technical person reloads; that reload leaves an
   * orphan attempt in the memory record, lasts longer than a second so it is not discarded as too
   * short, and with a one-rung ladder `safeConfiguration()` then returns `exhausted` — the device
   * does video and no voice in every future session of that origin. The silence manufactures false
   * death marks.
   */
  'model-progress': KodecModelProgress;
  /**
   * A stage of a model load changed: the face (`face-model` and its sub-stages `vision-runtime`,
   * `face-asset`, `vision-create`) or the speech load. `stalled` only warns — it ends nothing.
   */
  'load-stage': LoadStage;
  transcript: KodecTranscript;
  /**
   * Transcription is ready. Carries the language actually in use and where it came from —
   * `'autodetect'` means the text may come back translated into English, so it has to be
   * visible without comparing transcriptions against what was said.
   */
  'local-transcription-enabled': {
    backend: string; model: string; diarization: boolean;
    language: string | null;
    languageSource: 'explicit' | 'page' | 'autodetect' | 'monolingual' | null;
    /** Quantisation actually in use. */
    dtype: string;
    /** Why this model/dtype was chosen — `'explicit'` when the integrator passed one. */
    modelReason: string | null;
    /**
     * Whether Silero VAD is actually filtering, mirroring `KodecTranscriber.sileroReady`. `false`
     * both when `sileroVad` failed to start and when it was never requested — the two are not
     * distinguished here; a request that failed also produced a `console.warn` from `init()`.
     */
    sileroReady: boolean;
    /**
     * Mirrors `KodecTranscriber.usesWorker`. `true`: inference runs in a dedicated Worker and
     * video capture is unaffected. `false`: inference runs on the main thread, so **every
     * intervention stops video capture for as long as it takes** — several seconds per utterance
     * on WASM (see {@link canTranscribe}). An integrator relying on a steady frame rate must react to
     * `false` here, not assume the worker started just because transcription is enabled.
     */
    usesWorker: boolean;
    /**
     * Which onnxruntime binary actually ran, mirroring `KodecTranscriber.artifact`. Without it a
     * report cannot tell the plain artefact from `.asyncify`.
     */
    artifact: 'plain' | 'from-library' | 'explicit' | 'webgpu' | null;
    /**
     * The executor that was tried FIRST, only when the session fell back away from it (e.g.
     * `'webgpu'` when this browser lacks JSPI, or the Worker degraded on its own). `null` when
     * there was no fallback. A session that fell back still transcribes, but competes with the
     * main thread for it — a consumer needs to see that without inferring it from timings.
     */
    deviceFellBackFrom: 'webgpu' | 'wasm' | null;
    /**
     * A **provisional** video-cost veto that this session removed from storage, because it started
     * transcription with a capture rate above the pulse floor; `null` otherwise. Same shape
     * as `learnedState().veto`. A provisional veto was recorded while capture was already below the
     * floor, so it describes the device's state rather than the cost of transcribing; once a session
     * proves video, it no longer applies and is no longer kept.
     */
    provisionalVetoLifted: StoredVideoVeto | null;
  };
  /** An utterance was thrown away as noise. Page-local: the text never leaves the device. */
  'transcript-discarded': KodecTranscriptDiscarded;
  'local-transcription-disabled': null;
  /**
   * Transcription was **not** enabled, and video capture is unaffected — that is the whole point.
   *
   * `'no-webgpu'`: in WASM the inference blocks the main thread for its whole duration, so video
   * does not slow down, it stops — for several seconds per utterance on phones, against short
   * stalls with WebGPU. `'ladder-exhausted'`: every verified configuration has
   * killed the tab on this device; `forgetMemoryLimit()` retries from scratch.
   *
   * See {@link canTranscribe} to ask the same question *before* calling, so a UI never offers
   * a button that will refuse.
   */
  'transcription-refused': {
    /**
     * `'slow-transcription'` is the latency criterion, and it is the one that fires in worker mode.
     * The stall guard rarely can: with inference in a Worker, capture stalls stay far below their
     * threshold while the text can arrive tens of seconds late and utterances can be lost on close.
     * The video is fine; the text is what stopped being useful.
     *
     * ⚠️ Below the pulse floor the tolerable stall is **0**, so any stall exceeds. There the
     * hysteresis is what prevents a veto, not the margin.
     *
     * `'no-memory-to-learn'`: no storage, so a tab death could not be recorded and would repeat
     * every session. Only refused when the **effective** executor would be WASM, so private mode
     * still transcribes over WebGPU.
     */
    reason: 'no-webgpu' | 'ladder-exhausted' | 'video-cost-veto'
      // What the in-session stall guard emits when it vetoes. Distinct from
      // `'video-cost-veto'`, which is the GATE refusing on a veto stored in a previous session.
      | 'video-cost'
      | 'slow-transcription' | 'no-memory-to-learn'
      // See {@link canTranscribe}'s `blocker`: an explicit `model` over an effective WASM executor
      // with no explicit `dtype`.
      | 'dtype-required';
    executor: 'webgpu' | 'wasm' | null;
    message?: string;
    rung?: number;
    /** Present when the refusal came from measuring a stall, not from capability. */
    stallMs?: number | null;
    /** Present when the refusal came from measuring latency. */
    latencyMs?: number | null;
    thresholdMs?: number | null;
  };
  /**
   * How long the text took to arrive, from the moment the person stopped speaking. Emitted for **every**
   * utterance that finished processing — including the ones discarded without text, flagged with
   * `discarded` — and whether or not it vetoes, same reason as `transcription-cost`. The one case it is
   * **not** emitted is a failed inference: there is no latency to measure there, and counting it would
   * poison the history with a number that does not describe how long this device takes to return text.
   *
   * **This is not `inferenceMs`.** It is the sum of three things, and the middle one is why the
   * distinction matters: the silence the VAD waited to close the utterance (0 when it cut on the
   * `maxUtteranceMs` cap or on flush), plus **the wait in the queue**, plus the inference.
   *
   * Timed with `performance.now()`, never with the audio clock — `startMs`/`endMs` are epoch and are
   * `null` without an anchor, so a rule built on them would never fire on the device that lacks one,
   * silently.
   *
   * Vetoed at {@link TOLERABLE_LATENCY_MS} with 2-of-3 hysteresis, independent of the stall criterion
   * and OR'd with it.
   */
  'transcription-latency': {
    /**
     * What the person actually waited: the VAD's closing silence + **the wait in the queue** + the
     * inference. This is the number to show a user, and the one to watch if your flow displays the text.
     */
    latencyMs: number;
    /**
     * The same measurement **without the queue** — what this device takes to return text once it gets
     * its turn. A property of the device, not of the moment.
     *
     * 🔴 **This is what the veto judges, and the distinction is not academic.** Vetoing on `latencyMs`
     * would mean vetoing on the load of the moment: a device whose inferences are perfectly usable can,
     * with two utterances queued, reach a total latency over the threshold, and a burst of speech would
     * switch off its voice. On a device that does deserve the veto, judging the cost instead of the
     * total latency does not change the outcome.
     *
     * `null` when the inference time could not be read; the guard then falls back to `latencyMs`.
     */
    deviceCostMs: number | null;
    /** How much of `latencyMs` was waiting behind other utterances. Not judged — but if it grows across
     *  a session, this device cannot keep up with the speech; see `lostOnClose`. */
    queueWaitMs: number | null;
    /**
     * How much of `latencyMs` went into re-running a low-confidence `max-length` cut in two
     * halves (see `TranscriptItem.retried`); `0` when there was no retry. Kept out of `queueWaitMs`, which
     * would otherwise blame a rescue on a queue that did not exist. Not judged, like the retry itself.
     */
    retryMs: number;
    /** How the VAD closed this utterance. `'max-length'` means it hit `maxUtteranceMs` without a pause. */
    closedBy: 'silence' | 'max-length' | 'flush' | null;
    inferenceMs: number | null;
    /** The part of the latency that had already elapsed when the utterance reached the transcriber. */
    closingWaitMs: number;
    /**
     * `true` when this utterance cost its full latency and produced no text — discarded by confidence,
     * by Silero, or as annotation-only.
     *
     * It still counts towards the veto, and it must: 20 s spent to end up discarding are 20 s all the
     * same. But it reads differently — an integrator seeing many of these has a microphone problem, not
     * a speed one. ⚠️ Leaving them out would open a hole: a slow device in a noisy room would never
     * accumulate history and the latency veto could not fire, which is precisely where it is needed.
     */
    discarded: boolean;
    executor: 'webgpu' | 'wasm';
    thresholdMs: number;
  };
  /**
   * What the last inference cost the video. Emitted **always**, viable or not: a cost that is
   * computed and not reported is a cost nobody can check.
   *
   * `stallMs` is `null` when the page was backgrounded during the inference — that is the absence of a
   * measurement, not a zero, and nothing is vetoed on it. `thresholdMs` is what heart rate tolerates at
   * the current frame rate (see {@link tolerableStallMs}), `null` until the first fps window closes.
   *
   * Beware the resolution: stalls at or below {@link STALL_TICK_MS} are the instrument's floor.
   */
  'transcription-cost': {
    stallMs: number | null;
    inferenceMs: number;
    executor: 'webgpu' | 'wasm';
    thresholdMs: number | null;
    fps: number | null;
    accumulatedMs: number;
    /** Fraction of elapsed session time the video has spent stopped by transcription. */
    sessionFraction: number | null;
    ocultaMs: number;
    /**
     * `true` for the inferences of a split retry (see `TranscriptItem.retried`). They are
     * published so their cost is visible, and **never judged**: a veto here never expires, and a slow
     * device must not lose transcription altogether for trying to recover one window.
     */
    retry?: boolean;
  };
  /**
   * MediaPipe rejected a frame and the codec dropped it. The session stays alive and frames
   * simply arrive less often, so without this the degradation is silent.
   */
  'frame-dropped': { message: string; total: number };
  /** Emitted once per second with the frame rate, delegate and dropped-frame counts. */
  'capture-quality': CaptureQuality;
  /**
   * What a `stop()` with `keepModels` kept, and why each part was not. Synchronous, before
   * `status: 'stopped'`. Emitted once per `start()` or `startOffline()` attempted since the last
   * `stop()`: also when the session never got running (`'not-running'`) or ran offline
   * (`'offline'`), and by the internal stop after `capture-failed` — then not again by the `stop()`
   * that collects its handle. Never without the option.
   */
  'keep-result': KeepResult;
}

export interface KodecEvent<K extends keyof KodecEventMap> extends CustomEvent {
  detail: KodecEventMap[K];
}

export interface TimeBase {
  session: string;
  /** `Date.now() − performance.now()`, fixed at `start()`. Converts DOM event timestamps. */
  wallClockOffset: number;
  /** What the packer adds to the frame timestamp. May differ a lot from the above on the
   *  `mstp` route, where `VideoFrame.timestamp` has a user-agent-specific base; both,
   *  however, land on epoch. `null` until the first frame. */
  videoClockOffset: number | null;
  /** The video anchor is estimated over the first ~10 frames, then frozen. */
  videoAnchorSettled: boolean;
  captureMode: CaptureRoute | null;
  /** Which rVFC metadata field the timestamp comes from. `null` on the `mstp` route. */
  videoTimestampField: 'captureTime' | 'expectedDisplayTime' | null;
  wireVersion: number;
}

/** Options of {@link Kodec.prepare}. */
export interface PrepareOptions {
  /** Prepare the face models: `true` (default), `false`, or its own load limits. */
  face?: boolean | { timeoutMs?: number | null; stallMs?: number | null };
  /** The vision options of `new Kodec()` the session will use: delegate, models, URLs. */
  vision?: Pick<KodecOptions, 'delegate' | 'models' | 'visionUrl' | 'wasmUrl' | 'faceModel' | 'handModel' | 'poseModel'>;
  /** Prepare transcription with these options (`false` by default). */
  speech?: false | LocalTranscriptionOptions;
  /** `'memory'` (default) loads everything; `'cache'` only fills the browser's caches. */
  level?: 'memory' | 'cache';
  /** Aborts both parts. */
  signal?: AbortSignal;
  /** Every stage change, shaped like the `load-stage` event. */
  onStage?: (detail: LoadStage) => void;
}

export interface LocalTranscriptionOptions {
  /**
   * An already-imported transformers.js module. It replaces only the download of the **library**:
   * the weights still come from `modelHost` and onnxruntime from `wasmPaths` (by default, public
   * CDNs).
   *
   * ⚠️ **On its own it takes inference off the Worker.** A live module cannot cross `postMessage`,
   * so with `transformers` and no `transformersUrl` Kodec does not attempt the Worker: inference
   * runs on the main thread and, in WASM, stops video capture for as long as it lasts
   * (`transcriptionStats.usesWorker` reads `false`). Pass `transformersUrl` as well to keep it.
   *
   * ```ts
   * import * as transformers from '@huggingface/transformers';
   * await kodec.enableLocalTranscription({ transformers, transformersUrl: 'https://your.cdn/transformers.min.js' });
   * ```
   */
  transformers?: unknown;
  /**
   * URL to load transformers.js from, in the Worker and on the main thread. Defaults to a CDN.
   * A relative URL is resolved against the page, on both paths: the Worker starts from a `blob:`
   * URL where a relative path would not resolve, and on the main thread a relative `import()` would
   * resolve against `kodec.js` instead. Versions before 5.0.0 need an absolute URL.
   */
  transformersUrl?: string;
  /**
   * Where model weights are fetched from. Defaults to the Hugging Face hub.
   *
   * Worth setting for a privacy-first deployment: the audio never leaves the device, but
   * every session still asks a third party for the weights, which reveals an IP and a usage
   * pattern. Point this at your own copy to close that. Relative URLs are resolved against the
   * page (see `transformersUrl`).
   */
  modelHost?: string;
  /**
   * Where to load self-hosted onnxruntime-web binaries from — a path prefix, or `{ wasm, mjs }` with
   * one URL each. Relative URLs are resolved against the page (see `transformersUrl`), then passed to
   * `env.backends.onnx.wasm.wasmPaths`. Required for true offline use.
   *
   * A prefix is turned into the build Kodec uses on the device, under that prefix:
   * `ort-wasm-simd-threaded.jspi.{mjs,wasm}` on WebGPU with JSPI, `ort-wasm-simd-threaded.{mjs,wasm}`
   * on WASM and on Safari/iOS. On WebGPU without JSPI it is passed through unchanged. Before loading,
   * both files are checked with a `HEAD`; if one answers 404 or 410 the load rejects with an error
   * carrying `code: 'stt-runtime-missing'`, `url` (the missing file), `status`, `variant`
   * (`'jspi'` or `'plain'`) and `wasmPaths` (the prefix), and the `stt-runtime` stage fails with
   * `reason: 'network'`. The check is skipped while the browser reports no connection, and a file
   * already in the library's cache is not checked. If WebGPU then fails to start and the load falls back to WASM, it keeps the
   * pair already checked. In `Kodec.prepare({ level: 'cache' })` the same check runs: a missing file
   * fails `stt-runtime` with `'network'`, the weights are still cached, and the speech part is not
   * ready. An object is used as given.
   */
  wasmPaths?: string | { wasm?: string; mjs?: string } | null;
  /**
   * Force the inference backend instead of detecting it. Needed in practice: WebGPU under
   * onnxruntime-web has documented failures on Safari/iOS, so an integrator must be able to
   * stay on WASM even where the browser advertises WebGPU.
   *
   * Note that a backend cannot be swapped at runtime — transformers.js initialises its
   * runtime once per context, and a second backend in the same page fails.
   */
  device?: 'webgpu' | 'wasm' | null;
  /**
   * Allow transcription on a device with no usable WebGPU — **and waive only that**.
   *
   * `false` by default: the gate ({@link canTranscribe}) requires WebGPU for everyone,
   * because a WASM inference on the main thread is a hole of several seconds in the capture. But
   * inference goes to a Worker, and on some devices WASM inference there leaves capture with **no
   * stalls**.
   *
   * What this does **not** waive, because both are checked before it: an exhausted memory ladder
   * (this device already died loading these weights) and a recorded video-cost veto (transcription
   * already cost the video here). The in-session guardian still switches it off if it observes the
   * cost. That is the difference from `device: 'wasm'`, which bypasses the veto as well — a hammer,
   * not a switch.
   *
   * ⚠️ The risk you accept is the first attempt: on an iOS device without an adapter, loading the
   * weights inside the Worker can lose the tab, taking the video with it — though no adapter does not
   * imply death. The ladder caps that at one session per device and origin.
   *
   * ⚠️ And the cost that is not in any stall figure: **latency**. On mid-range Android phones the
   * text can arrive tens of seconds after the person spoke, and having the model ready at all —
   * 145 MB over a mobile network — can take well over a minute, with no download progress exposed. Use `modelHost` to serve the weights
   * yourself, and show your own indicator.
   *
   * **The switch promises a Worker, and keeps the promise.** When the gate opened only because of
   * it and the inference Worker does not start (a Content-Security-Policy without `blob:`, memory),
   * transcription is **not** enabled — it does not fall back to WASM on the main thread, which would
   * block video for each whole inference. The promise resolves `false`, an `error` event with
   * `code: 'wasm-needs-worker'` carries `workerFailedBecause` and `workerBlockedByCsp`, and
   * `transcriptionLoad` reads `{ outcome: 'failed', stage: 'stt-session', reason: 'needs-worker' }`.
   * An injected `transformers` module with no `transformersUrl` never attempts the Worker, so it
   * still runs on the main thread, as it always did.
   */
  allowWasmWorker?: boolean;
  /**
   * Use **onnxruntime's own** proxy worker instead of Kodec's.
   *
   * **Off by default because it does not work** with transformers.js 4.2.0: whether `wasmPaths` is
   * a base string or the `{mjs, wasm}` object, `init()` fails with `no available backend found`,
   * because onnxruntime normalises the path to root-relative before the proxy worker's dynamic
   * `import()`, and inside a blob worker that resolves against nothing.
   *
   * You do not need it. `init()` puts the inference in **Kodec's own worker** by default, which keeps
   * the camera close to its own baseline during an inference, where the main thread would stop it for
   * the whole inference. The limitation is *ORT's* proxy, not workers.
   */
  proxy?: boolean;
  /**
   * Options for the utterance VAD (threshold, silence, min/max utterance length), plus
   * `minVoicedRatio` (default 0.30): the fraction of frames that must be *voiced* — near-periodic,
   * i.e. actual vocal folds — for an utterance to be emitted at all.
   *
   * It is the primary defence against Whisper inventing sentences over noise, and the only one
   * that runs before the inference is paid for. Set it to 0 if your use case includes whispering,
   * which is not voiced and would be dropped.
   */
  vad?: Record<string, unknown>;
  /**
   * Discard a transcription whose `avg_logprob` falls below this.
   *
   * **Defaults to −1.0, active.** It is the threshold all four reference implementations use. Real
   * speech usually scores well above it; noise and invented text score below it.
   *
   * Pass `null` to score without filtering. Discards stay observable through the
   * `transcript-discarded` event and the `discardedLowConfidence` counter.
   */
  minAvgLogprob?: number | null;
  /**
   * Silero VAD as a per-utterance gate, the same mechanism `faster-whisper` and `WhisperX` use.
   *
   * `false` (default) does not load it. `'measure'` loads it and records its verdict on every
   * `transcript` without discarding anything — that is the calibration mode, and it exists so its
   * criterion can be compared against `vad.minVoicedRatio`, which attacks the same problem for
   * microseconds. `true` (or an options object) discards what does not pass.
   *
   * Costs **2.2 MB** of model and tens of milliseconds per second of audio. It reuses the onnxruntime
   * session transformers.js already loaded, so it does not pull in a second copy of the runtime —
   * which is what `@ricky0123/vad-web` would do.
   */
  sileroVad?: false | true | 'measure' | { url?: string; threshold?: number; minRatio?: number };

  /**
   * The repetition-loop filter. `true` (default) uses {@link REPETITION_MIN_TOKENS} and friends;
   * `false` switches it OFF; an object overrides only what it carries.
   *
   * 🔴 **Switch it off if legitimate speech is disappearing.** For an AFFECTIVE codec this matters
   * more than it looks: transcribed laughter (`ja ja ja…`), distressed negation (`no no no…`), a
   * child calling out, a chant — all produce real repetition, and all are high-value moments. The
   * two populations almost touch (see {@link detectRepetitionLoop}), so a default that is right for
   * most sessions can be wrong for yours.
   *
   * Raising the bar instead of switching it off keeps the protection for the pathological case:
   *
   * ```ts
   * await kodec.enableLocalTranscription({ repetitionLoop: { minTokens: 96 } });
   * await kodec.enableLocalTranscription({ repetitionLoop: false });   // off entirely
   * ```
   *
   * ⚠️ Off means the loops come through as normal transcripts — and a long one costs seconds of
   * inference, enough to persist a latency veto and stop transcription for the whole session.
   * That trade is the reason the default is ON.
   */
  repetitionLoop?: boolean | { minTokens?: number; minCoverage?: number; maxN?: number };
  /**
   * Emit `model-progress` while the weights load. Default `false`.
   *
   * 🔴 **Opt-in, and not because of the number of events.** Passing a `progress_callback` changes
   * how transformers.js reads the response: without one it reads the body in a single
   * `.arrayBuffer()`; with one it streams chunk by chunk. That is fine when the server sends
   * `Content-Length` — but when it does not, `readResponse` grows its buffer by **reallocating and
   * copying the whole thing on every chunk**, which for 145 MB in ~32 KB chunks is thousands of
   * copies of an ever-growing buffer, on devices where the tab already dies from memory. So
   * turning progress on can be genuinely expensive on a misconfigured origin, and off it cannot.
   *
   * If you serve the weights yourself via `modelHost`, send `Content-Length` on the `.onnx` files
   * (no chunked or compressed transfer encoding) before enabling this. Kodec warns once per session
   * when it detects the synthetic total, and `model-progress` carries `totalKnown: false`.
   */
  progress?: boolean;
  /**
   * Aborts the load: the waiting on a provisional video veto, the gate and the model load. The
   * promise resolves `false` — the session goes on without voice — and the `load-stage` event says
   * `failed` with `reason: 'aborted'`. See {@link LoadLimits}.
   */
  signal?: AbortSignal | null;
  /**
   * Ends the load after this many milliseconds, resolving `false` with `reason: 'timeout'`. **No
   * default.** It is not a cut: `transcription-refused` is not emitted and `transcriptionCutBy` is
   * not written. The inference worker is terminated, and a timed-out load never falls back to the
   * main thread. A load already running **on the main thread** cannot be cut: it is abandoned, and
   * its memory is released when it returns.
   */
  timeoutMs?: number | null;
  /**
   * Reports a stage `stalled` after this long without a new byte. Ends nothing. Default 20,000 ms.
   * Without `progress: true` the weights give no bytes in this version, so nothing stalls.
   */
  stallMs?: number | null;
  /** @deprecated The transcriber ships inside the package since 2.1. Ignored. */
  transcriberUrl?: string;
  /**
   * Model repo to use. **Omit it and Kodec picks one the device can handle** — see
   * {@link pickSpeechModel}. Passing one wins, and Kodec warns if it is a model that reloads the
   * tab on iOS.
   */
  model?: string;
  /**
   * Quantisation. **With no explicit `model`**, omit it and it comes from {@link pickSpeechModel}
   * (`q4` today, on both backends).
   *
   * 🔴 **With an explicit `model` and an effective executor of `wasm`, omitting it is now a
   * rejection, not a fallback.** `canTranscribe()` and `enableLocalTranscription()` answer
   * `blocker: 'dtype-required'`: Kodec does not know what quantisation a model it does not
   * recognise exports, so it will not guess `fp32` — 4× the weights of `q4` — behind your back.
   * Pass `dtype` explicitly whenever you also pass `model`.
   *
   * ⚠️ `q8`/`int8`/`uint8` **do not start** with the onnxruntime transformers.js currently bundles:
   * the session fails with `TransposeDQWeightsForMatMulNBits Missing required scale`, a known
   * regression in ORT ≥ 1.25 over these exports (onnxruntime#28306). Kodec warns if you pass one.
   * `fp32` works but quadruples the weights — 278 MB for `whisper-base`, which can reload the tab on
   * an iOS device without WebGPU.
   */
  dtype?: string;
  /**
   * Language to pin. **Defaults to the page's language** (`<html lang>`, then
   * `navigator.language`), not to auto-detect.
   *
   * Auto-detection is not a safe default here: with the short utterances the VAD produces (2-6 s)
   * Whisper predicts English and returns the text TRANSLATED, deterministically and without any
   * error. Pass `null` to auto-detect anyway (it warns), or a language name/code to pin one.
   * Region subtags are not accepted by Whisper (`es-ES` throws), so they are stripped — **on the
   * explicit path too**, so a BCP-47 tag passed through from elsewhere in your app works.
   *
   * Pinning improves quality when you are right, but pinning *wrong* is expensive: English
   * audio with `'spanish'` sends the model into a repetition loop costing several times more, which
   * on WASM is enough to push the cost past the utterance duration so the queue never
   * drains. Do not pin unless you know the speaker's language.
   *
   * English-only models (`whisper-*.en`) reject a language outright; Kodec detects them from
   * the model's own config and drops it, with a warning.
   */
  language?: string | null;
  /** `true` uses the defaults; pass an object to tune it. */
  diarization?: boolean | { threshold?: number; maxSpeakers?: number };
}

/**
 * Why a part of a {@link KodecPrepared} is where it is, or why it was not kept. `null` when there is
 * nothing to explain.
 * - `'timeout'` / `'aborted'`: a limit ended the load or the wait — of `prepare()`, `start()` or
 *   `enableLocalTranscription()`.
 * - `'refused'`: the transcription gate said no, in `prepare()` or in the session adopting it.
 * - `'not-supported'`: the speech model cannot run here.
 * - `'stale'`: the adopter asked for other load options (the `prepared-stale` error).
 * - `'stopped'`: `stop()` without keeping, or `disableLocalTranscription()` while it waited.
 * - `'superseded'`: a handle parked by `capture-failed` that a `start()` without `stop()` replaced,
 *   or a part of the original `prepared` handle replaced by the one the session was using.
 * - `'released'`: `release()` of the handle, also while loading.
 * - `'load-failed'`: the load threw, including the one reload after `prepared-face-lost`.
 * - `'webkit'`: held back on WebKit — see {@link Kodec.keepHeldBack}.
 * - `'offline'`: `stop()` after `startOffline()`, or a face from `stop()` that `startOffline()`
 *   does not adopt.
 * - `'not-running'`: the session never got running (only in `keep-result`).
 * - `'frames-dropped'`: the face model rejected the last frames in a row; it is not kept.
 * - `'context-lost'`: the face model lost its GPU context; it is not kept.
 * - `'engine-died'`: the speech worker failed, before stopping or while kept. Also when the
 *   speech engine could not be handed over once idle — for instance a `KodecTranscriber.transcribe()`
 *   called directly was still running on it. Kodec itself never does that.
 * - `'engine-failing'`: the session's last inference failed; the speech is not kept.
 * - `'settle-timeout'`: the speech engine did not go idle within 45 s of `stop()`.
 * - `'load-in-flight'`: the session was still loading its own speech when it stopped.
 * - `'not-requested'`: nobody asked for that part.
 */
export type PartReason = 'timeout' | 'aborted' | 'refused' | 'not-supported' | 'stale' | 'stopped'
  | 'superseded' | 'released' | 'load-failed' | 'webkit' | 'offline' | 'not-running' | 'frames-dropped' | 'context-lost'
  | 'engine-died' | 'engine-failing' | 'settle-timeout' | 'load-in-flight' | 'not-requested';

/** The live state of one part of a {@link KodecPrepared}. */
export interface PartState {
  /** `'ready'`: loaded and waiting to be adopted. `'adopted'`: an instance took it. */
  state: 'none' | 'loading' | 'ready' | 'adopted' | 'released' | 'failed' | 'skipped' | 'cached';
  reason: PartReason | null;
  /**
   * `'prepare'`: loaded by {@link Kodec.prepare}. `'stop'`: the model a session was using, returned
   * by `stop({ keepModels: true })`. `null` with `state: 'none'`.
   */
  origin: 'prepare' | 'stop' | null;
}

/** The detail of the `keep-result` event. `kept` is whether `stop()` returned a handle. */
export interface KeepResult {
  kept: boolean;
  parts: { face: PartState; speech: PartState };
  /**
   * The parts of the instance's `prepared` handle that `stop()` released instead of moving
   * them into the returned handle, with why: `'superseded'` when the session already returns its own
   * model of that part, `'webkit'` for speech where keeping it is held back
   * (`Kodec.keepHeldBack()`), `'offline'` when the session ran `startOffline()`, which keeps nothing.
   * `parts` describes what is returned, so without this a released part of the handle would leave no
   * trace in the event. Always present: `[]` when nothing was released.
   */
  released: { part: 'face' | 'speech'; reason: 'superseded' | 'webkit' | 'offline' }[];
}

/**
 * A load done ahead of a session by {@link Kodec.prepare}, for an instance to adopt through
 * `new Kodec(endpoint, { prepared })`.
 */
export class KodecPrepared {
  private constructor();
  /** Resolves when both parts have settled. It never rejects: read `outcome`. */
  readonly ready: Promise<void>;
  /**
   * `'partial'`: one part ready and the other failed or skipped. `null` until `ready`. A snapshot
   * taken at `ready` that never changes afterwards: read {@link parts} for what happened since. A
   * handle from `stop()` can read `'failed'`.
   */
  readonly outcome: 'ready' | 'partial' | 'failed' | null;
  /** The last state of each stage. `{}` until `ready`. A snapshot, like `outcome`. */
  readonly stages: Partial<Record<LoadStageName, LoadStage>>;
  /** The live state of each part, readable from the moment the handle exists. */
  readonly parts: { face: PartState; speech: PartState };
  /**
   * What the gate said about transcription, or `null` when speech was not requested or the gate did
   * not answer within the speech part's limits.
   */
  readonly transcription: {
    possible: boolean;
    /** `'provisional-video-veto'`: loaded anyway; the session has the last word. */
    pending: 'provisional-video-veto' | null;
    blocker: string | null;
    /**
     * With `pending: 'provisional-video-veto'`, the executor the session would run on once the veto
     * expires — the one the speech files were loaded for — not `null`. Pass it as `device` to
     * `cacheStatus()` to ask about the same files. `null` with any other `blocker`. A provisional
     * veto that hides a refusal the gate would still give once it expires (no WebGPU and no
     * `allowWasmWorker`) is not pending: nothing is downloaded, and `blocker` stays the veto's.
     */
    effectiveExecutor: 'webgpu' | 'wasm' | null;
    /** Same rule as `effectiveExecutor`. */
    artifactItWouldUse: 'webgpu' | 'plain' | 'explicit' | null;
    message: string | null;
  } | null;
  /** Releases whatever was not adopted, cancelling what is still loading. Synchronous and idempotent. */
  release(): void;
}

/** Whether a download is in the browser's cache: `'unknown'` when it cannot be known. */
export type CacheState = 'cached' | 'not-cached' | 'unknown';

/** The result of {@link Kodec.cacheStatus}. */
export interface CacheStatus {
  /** Every file of the speech model, in the transformers.js cache. */
  speechWeights: CacheState;
  /** The onnxruntime `.wasm` transcription would use. */
  sttRuntime: CacheState;
  /** Always `'unknown'`: it lives in the browser's HTTP cache, which cannot be queried. */
  faceModel: CacheState;
  /** Always `'unknown'`, for the same reason. */
  sttLibrary: CacheState;
  /** Always `'unknown'`, for the same reason. */
  visionRuntime: CacheState;
}

/**
 * Browser-native affective signal codec.
 *
 * Requires Chrome/Edge 94+ or Safari 16.4+ / iOS 16.4+. Firefox is not verified; it has
 * `requestVideoFrameCallback` since Firefox 132, so the `rvfc` route may apply. Must be served over `http://` or `https://` — cameras are blocked
 * on `file://`, and non-localhost origins need HTTPS for `getUserMedia` to appear at all.
 */
export class Kodec extends EventTarget {
  constructor(endpoint: string, options?: KodecOptions);

  /**
   * Loads the face and speech models ahead of any session or camera, in parallel, for an instance to
   * adopt later. Synchronous: loading runs behind it. A definitive refusal of the transcription gate
   * downloads nothing; a provisional video-cost veto still loads (`transcription.pending`) and the
   * session decides. `level: 'cache'` only fills the browser's caches and records no load attempt.
   * On WebKit, speech is not prefetched in this version.
   */
  static prepare(opts?: PrepareOptions): KodecPrepared;

  /**
   * Why {@link Kodec.prepare} would not prefetch speech into the cache here. Synchronous: the same as
   * `capabilities().transcription.speechPrefetchHeldBack`, without waiting for the gate.
   */
  static speechPrefetchHeldBack(): 'webkit' | 'no-window' | null;

  /**
   * What `keepUnadopted` would not keep here. `{ speech: 'webkit' }`: on WebKit the unadopted speech
   * model is released at `stop()` anyway: keeping it between sessions is not supported there. `{ speech: null }`: it is kept. Synchronous, and always an object.
   */
  static keepHeldBack(): { speech: 'webkit' | null };

  /**
   * What the browser's cache holds of what transcription would download — no network, no download.
   * It reads the transformers.js cache with the same keys the download uses. `speechWeights` and
   * `sttRuntime` are `'unknown'` without the Cache API or with a non-default `transformersUrl` or an
   * injected `transformers` module; `speechWeights` also for a model whose file list is not known. A
   * `wasmPaths` prefix leaves `speechWeights` readable, and `sttRuntime` is checked against the pair
   * Kodec would request under it (see `wasmPaths` in the transcription options); only on WebGPU
   * without JSPI is it then `'unknown'`. Pass the `device` the session will use: it defaults to
   * `'webgpu'`, and a WASM session requests a different runtime. `sttLibrary`, `faceModel` and
   * `visionRuntime` are always `'unknown'`: they live in the HTTP cache, which a page cannot read. `'cached'` describes the moment of the call: the browser may evict the cache at any time.
   */
  static cacheStatus(opts?: { model?: string; dtype?: string; device?: 'webgpu' | 'wasm'; modelHost?: string;
    transformersUrl?: string; transformers?: object;
    wasmPaths?: string | { wasm?: string; mjs?: string } }): Promise<CacheStatus>;

  /**
   * Load the MediaPipe models. Called automatically by `start()` if needed.
   *
   * The face model (`.task`) is downloaded by Kodec with `fetch` and handed to MediaPipe as a buffer,
   * so its bytes are reported through the `load-stage` event (`face-asset`). With `limits`, a timeout
   * or an abort rejects with a {@link KodecLoadError} and the instance stays reusable; whatever that
   * abandoned load returns later is released without touching the instance. Malformed limits throw
   * `TypeError` before anything loads.
   */
  init(limits?: LoadLimits): Promise<void>;

  /**
   * Begin capturing. The stream must carry a video track; an audio track is required for
   * the acoustic features. Rejects if no capture API is available.
   *
   * `limits` cover **only** the model load (see {@link init}) — not the camera, which arrives already
   * open, and not the start of the audio, which has its own fixed deadline and never rejects.
   *
   * A {@link stop} while the models are still loading, or while it waits for the prepared ones, ends
   * that wait at once: it rejects with `code: 'load-aborted'`, and a prepared face it was waiting for
   * is released (`cutBy: 'adopter'`, `adopterReason: 'stopped'`). The same holds for
   * {@link startOffline}. The rejection settles a few microtasks after `stop()` returns: wait for it
   * before calling `start()` again on the same instance. A `stop()` once the models are loaded, while
   * `start()` waits for the audio to start, makes `start()` resolve a few microtasks later, without
   * waiting for the audio deadline; here too, wait for it before calling `start()` again.
   */
  start(stream: MediaStream, limits?: LoadLimits): Promise<void>;

  /**
   * Start WITHOUT a `MediaStream`, to process a recorded video frame by frame with
   * {@link processFrame}. Since 4.2.0.
   *
   * - **The clock is the file's**: `clientTsMs = originEpochMs + ptsMs`, never anchored to `Date.now()`.
   * - **No fps grid**: every frame passed is processed.
   * - **`captureQuality.fps` stays `null`**, and `capture` is `'offline'`.
   * - **Nothing is read from or written to `localStorage`**, and there is no audio:
   *   `enableLocalTranscription()` rejects.
   * - No stall watchdog and no capture loop: the caller sets the pace.
   *
   * Emits what `start()` emits when the models have to load — `status: 'loading'`, `delegate`,
   * `status: 'ready'` — and nothing if they were already loaded. {@link stop} works as usual: it
   * releases the models and emits `status: 'stopped'`; a later `startOffline()` creates them again,
   * with MediaPipe's tracking from scratch, so one instance can process several videos.
   *
   * @param options.originEpochMs Epoch ms at which the recording started.
   * @param limits Limits on the model load, as in {@link init}.
   */
  startOffline(options: { originEpochMs: number }, limits?: LoadLimits): Promise<void>;

  /**
   * Process ONE frame of a recorded video. Only after {@link startOffline}.
   *
   * Resolves **after** this frame's `packet` and `landmarks` events have fired, with
   * `{ clientTsMs, faceDetected, faceLuma }`; or with `null` when no event was emitted for the frame — in
   * practice because MediaPipe rejected it, which also emits `frame-dropped`. A frame with no face
   * still emits `landmarks`, with empty arrays.
   *
   * Not reentrant: await each call. Calling it from inside a `landmarks`/`packet` listener throws.
   *
   * - `ptsMs` is the frame's position in the recording, `>= 0`, and must increase by at least
   *   0.001 ms (1 µs) — MediaPipe's VIDEO mode demands increasing microseconds. A `ptsMs` that does
   *   not throws `RangeError` before touching the graph. The step is counted on the timestamp
   *   MediaPipe receives, so in floating point a step of exactly 0.001 ms can fall short and be
   *   rejected; the frames of a real video are milliseconds apart. That rejection changes nothing: the session
   *   stays usable, and the next frame is compared against the last frame that was accepted, not
   *   against the rejected one.
   * - **The caller closes the `VideoFrame`**; this method never does.
   * - **No rotation is applied.** Pass upright frames: a `VideoFrame` with a non-zero `rotation` or
   *   `flip` is rejected rather than rotated. `image_width/height` describe the frame as received.
   */
  processFrame(frame: VideoFrame | ImageBitmap, ptsMs: number): Promise<OfflineFrameResult | null>;

  /**
   * Stop capture, close the audio context and the WebSocket, and release the models. A pending
   * {@link start} or {@link startOffline} is cut at once (`load-aborted`). After a session that ran,
   * what it did not adopt from its prepared handle is released, unless the instance was created with
   * `keepUnadopted`; a part that was still loading reports its `failed` stages with
   * `adopterReason: 'stopped'`.
   *
   * With `keepModels` — here, or from the constructor when `opts.keepModels` is `undefined`; any
   * other value counts as `!!value` — the face models and the speech model the session was using
   * are returned in a {@link KodecPrepared} for another instance to adopt through `prepared`, along
   * with what it did not adopt from its own `prepared` handle. The capture is torn down exactly as
   * without the option: the handle holds no stream, audio context or timer. The speech part is
   * `'loading'` until its engine goes idle (at most 45 s), then `'ready'`. `parts` says what was
   * kept, and the `keep-result` event why the rest was not. Returns `null` when nothing is kept —
   * after `startOffline()`, when the session never got running, and always without the option.
   * Release the handle with `release()` when no instance will adopt it.
   *
   * After `stop()`, no `transcript` or `transcribe-failed` is emitted, also for the utterance being
   * transcribed when it was called: it is counted in `lostOnClose`.
   */
  stop(opts?: { keepModels?: boolean }): KodecPrepared | null;

  /** Set or replace the signed session token. Reconnects if a socket is already open. */
  setSessionToken(token: string | null): void;

  /** Current audio-processing state. See {@link AudioQuality.trust}. */
  readonly audioQuality: AudioQuality;

  /**
   * The MediaPipe delegate actually in use, or `null` before `init()`. Worth logging: a
   * session that fell back to `'CPU'` runs at roughly a quarter of the frame rate, and the
   * only other sign is the `mediapipe-gpu-unavailable` error.
   */
  readonly delegate: Exclude<MediaPipeDelegate, 'auto'> | null;
  /**
   * `true` when the face models in use were loaded by {@link Kodec.prepare} and adopted by this
   * instance; `false` when it loaded them itself, or when none are loaded (before `start()`, after
   * `stop()`). It turns `false` once the reload after `prepared-face-lost` finishes.
   */
  readonly facePrepared: boolean;

  /**
   * Which models this session loads. `face` is always `true`. Available right after the
   * constructor — unlike `delegate`, it does not depend on `init()`.
   */
  readonly models: { face: true; hands: boolean; body: boolean };

  /** Capture quality over the last closed ~1 s window. `fps` is `null` before the first one. */
  readonly captureQuality: CaptureQuality;

  /** Frames MediaPipe rejected since `start()`. Saturates at 65,535. */
  readonly droppedFrames: number;

  /**
   * Places any `DOMHighResTimeStamp` — a pointer/touch/motion event's `timeStamp`, or a
   * `performance.now()` reading — on the same scale as the `t` field of KPN frames:
   * epoch seconds.
   *
   * ```ts
   * el.addEventListener('pointerdown', e => {
   *   const tap = kodec.toFrameTime(e.timeStamp);   // comparable with packet.t
   * });
   * ```
   *
   * Returns `null` when no session is running. Timestamps from before `start()` convert
   * correctly: `performance.now()` is anchored to the document, not to the session.
   *
   * ⚠️ **Not for transcript timestamps.** `startMs`/`endMs`/`startMsEpoch` are already **epoch
   * milliseconds**; this function's input is a monotonic `performance.now()` and its output is epoch
   * **seconds**. Passing one to the other silently produces a number around 3.5e9. For transcript times,
   * subtract your own clock skew in ms.
   */
  toFrameTime(domHighResTimeStamp?: number): number | null;

  /**
   * The session's clocks, for auditing synchronisation. To convert an event, use
   * {@link toFrameTime} — it already applies the right one. `null` when not running.
   */
  readonly timeBase: TimeBase | null;

  /**
   * Transcribe speech in the browser; only text leaves the device.
   *
   * The transcriber ships inside the package — no extra files to host. transformers.js is
   * fetched from a CDN unless you inject it or point {@link LocalTranscriptionOptions.transformersUrl}
   * elsewhere.
   *
   * **Resolves to `false` when the device cannot transcribe without costing the video**, having
   * downloaded nothing and left capture untouched; a `'transcription-refused'` event carries the
   * reason. Video is the guaranteed service and transcription is conditional, so this refuses
   * instead of degrading the capture. Call {@link canTranscribe} first if you need to decide
   * what to render before asking.
   *
   * Ordering is an invariant: `start()` → capture running → `enableLocalTranscription()`, never the
   * reverse. Loading the speech model first would leave a slow phone for many seconds with no image, and if
   * the tab died there the user would have seen nothing at all.
   *
   * **With a provisional video-cost veto stored** (`learnedState().veto.provisional`), this first
   * waits up to 3 s for a capture-quality window above the pulse floor, so that the veto can expire
   * even when called right after the first frame. It never refuses because of the wait: after 3 s
   * the gate decides with the capture quality it has. When the veto expires this way it is also removed
   * from storage (`provisionalVetoLifted` on `local-transcription-enabled`). Without a provisional
   * veto there is no wait.
   *
   * A call made while another is still in flight returns that same promise: its options are
   * ignored, and the first call's apply.
   *
   * **Called off while loading.** `disableLocalTranscription()` during the wait or the model load
   * cancels it: the worker and its download are terminated and the promise resolves `false`, with no
   * `transcription-refused` event, because nothing refused. `stop()` during the load terminates it
   * too, and the promise rejects with `Kodec is not running`. Loading on the main thread (no
   * worker) cannot be interrupted: what arrives is released when it does.
   */
  enableLocalTranscription(options?: LocalTranscriptionOptions): Promise<boolean>;
  /**
   * How the last speech load of this session ended, or `null` if none was attempted. Kept until the
   * next `enableLocalTranscription()`, `start()` or `startOffline()`. Separate from `transcriptionStats` because a load that timed
   * out or was aborted is exactly the one that leaves no transcriber, and there `transcriptionStats`
   * is `null`.
   */
  readonly transcriptionLoad: {
    outcome: 'done' | 'failed' | 'skipped' | null;
    stage: LoadStageName | null;
    /**
     * `'needs-worker'`: see `allowWasmWorker` — the Worker it promises did not start.
     * `'integrity'`: a default speech-model file did not match its SHA-384; the promise rejects with
     * an `Error` whose `reason` is `'integrity'`, and nothing is loaded by another route.
     */
    reason: 'timeout' | 'aborted' | 'network' | 'error' | 'needs-worker' | 'integrity' | null;
    ms: number | null;
  } | null;
  /**
   * What each anti-hallucination layer discarded, or `null` if transcription is off.
   *
   * A filter that is not counted cannot be maintained. If `discardedLowConfidence` climbs, the room
   * got noisier or the threshold is wrong; if it climbs while `emitted` falls, real speech is being
   * lost — the worse failure, because it leaves no trace. The `transcript-discarded` event carries
   * the text and its measure, so you can see *what* was dropped and not only how much.
   */
  readonly transcriptionStats: {
    transcriber: { discardedAnnotationOnly: number; discardedEmpty: number;
                    discardedLowConfidence: number; discardedBySilero: number; emitted: number;
                    /**
                     * Utterances thrown away as repetition loops. Kept apart from
                     * `discardedLowConfidence` because it is a different pathology needing a
                     * different action: a low logprob says "the model was unsure", a loop says "the
                     * model got stuck" — and a repeated token scores a HIGH logprob. Merging
                     * the two would hide that the confidence filter does not cover this case.
                     */
                    discardedRepetitionLoop: number;
                    /** Low-confidence `max-length` cuts re-run in two halves. See the class. */
                    retriedSplit: number;
                    /** Ms of speech recovered by those retries. */
                    recoveredMs: number;
                    /** Utterances still queued when the session closed. See the class field. */
                    lostOnClose: number;
                    /**
                     * Inferences that threw. See {@link KodecTranscriber.stats}'s field of the same
                     * name. 🔴 **Check this before reading `emitted: 0` as silence** — without it a
                     * total failure and a silent room produce the identical object.
                     */
                    inferenceErrors: number;
                    /**
                     * See {@link KodecTranscriber.stats}'s field of the same name. ⚠️ Per
                     * transcriber INSTANCE, not per session — restarts at zero on every segment of
                     * a session that gates transcription by segments.
                     */
                    confidenceMeasured: number; confidenceUnmeasurable: number } | null;
    vad: Record<string, number> | null;
    /**
     * What it cost to have the model ready. `null` before `init()` finishes.
     *
     * So a report carries this cost by itself: it can range from tens of seconds to well over a
     * minute on a phone over a mobile network. `importMs`/`sessionMs` are the worker's own
     * breakdown.
     *
     * `bytesLoaded` and `totalKnown` are `null` unless `progress: true` was passed: nobody counted,
     * which is not the same as nothing having been downloaded.
     */
    modelLoad: {
      /** `true` when the model was loaded earlier by {@link Kodec.prepare} and adopted. */
      prepared?: boolean;
      /** Wall-clock of the whole `init()`, weights included. */
      ms: number | null;
      /** Worker only: fetching transformers.js itself. `null` on the main-thread path. */
      importMs: number | null;
      /** Worker only: onnxruntime backend + the 145 MB of weights, the two costs iOS dies on. */
      sessionMs: number | null;
      /** Files seen. `0` when progress was not requested. */
      files: number;
      /** Sum of the per-file maximum `loaded`. `null` when progress was not requested. */
      bytesLoaded: number | null;
      /** `false` if any file arrived without `Content-Length`. See {@link KodecModelProgress}. */
      totalKnown: boolean | null;
    } | null;
    /**
     * Mirrors `KodecTranscriber.sileroReady`. Read this before treating a flat
     * `transcriber.discardedBySilero` as "the gate ran and found nothing to discard" — it is
     * also flat at zero when the gate never started at all.
     */
    sileroReady: boolean;
    /**
     * Mirrors `KodecTranscriber.usesWorker`. Unlike the one-shot `local-transcription-enabled`
     * event, this is polled repeatedly during a session — the only way to notice that a Worker
     * which started fine has since died mid-session (`onerror`) and inference silently fell back
     * to the main thread, where every intervention now blocks video capture.
     */
    usesWorker: boolean;
    /**
     * Mirrors `KodecTranscriber.workerFailedBecause`: why the Worker did not start, or `null`.
     * Read it beside `usesWorker: false` — without it the fallback is indistinguishable from a
     * configuration you could have fixed.
     */
    workerFailedBecause: string | null;
    /**
     * How many utterances are waiting their turn **right now**.
     *
     * Estimating it from the other counters does not work: they live in two different objects and
     * stop adding up once a `pause()` closes a segment. It is the number that explains a high latency:
     * the difference between latency and inference time **is the queue**.
     *
     * Counted, not estimated: +1 on enqueue and −1 in the `finally` that covers all five paths — the
     * four discards and a failed inference included.
     *
     * `null` only if the transcriber does not expose the counter at all — which the real class always
     * does. It is `null` rather than `0` on purpose: a zero nobody counted is not a count.
     */
    pending: number | null;
    /**
     * The same object as {@link Kodec.transcriptionCutBy}. Here because this is what an integrator
     * polls **live** — same criterion that put `sileroReady` and `usesWorker` here as well as in the
     * one-shot event.
     */
    cutBy: TranscriptionCut | null;
    /**
     * Whether the `minAvgLogprob` confidence filter can actually discard anything right now, in
     * three DERIVED states. See {@link KodecTranscriber.confidenceFilter} for the full contract —
     * `'inoperative'` is not `'off'`: a threshold IS set, the loaded model just never returns a
     * measurable `avg_logprob`, and reading `discardedLowConfidence: 0` as "everything passed" in
     * that case is exactly the mistake this field closes.
     *
     * ⚠️ Describes the LIVE transcriber instance, not the accumulated session: a session gated in
     * segments gets a fresh `KodecTranscriber` per segment, so this can read `'active'` right after
     * a previous segment was `'inoperative'`, with no memory of it.
     */
    confidenceFilter: 'active' | 'inoperative' | 'off';
    /**
     * `true` only when the worker failed because the page's CSP forbids `blob:`.
     *
     * Separate from `workerFailedBecause` because it is the one cause an integrator fixes with a line of
     * configuration instead of a different device: a report with this `true` says nothing about
     * the phone. Kodec needs `blob:` in **`script-src`** (for the AudioWorklet — without it every audio
     * feature and the VAD are gone) and grants it in `worker-src` too; see `MinSpecs.md`.
     */
    workerBlockedByCsp: boolean;
  } | null;
  /**
   * Turns local transcription off, transcribing the utterance in progress first. If an
   * `enableLocalTranscription()` is still waiting or loading, it is cancelled and resolves `false`.
   * With `keepModels` in the constructor and the session running, the speech model is kept instead of
   * released: a later `enableLocalTranscription()` of the same session adopts it when the load options
   * match and the gate allows, and `stop()` returns it. It is released as without the option on WebKit,
   * after the speech worker failed or the last inference failed, when another speech model is already
   * in use or loading, and when the gate's video-cost veto turns transcription off.
   */
  disableLocalTranscription(): Promise<void>;

  /**
   * Stop transcribing without releasing the model, and resume without reloading it.
   *
   * `disable`/`enable` reloads the pipeline — seconds, more on slow devices — which is not
   * viable if transcription has to open and close on every segment of a session. While
   * paused the audio is **discarded**, not buffered: buffering it would let speech from
   * outside the segment end up in the transcript anyway.
   */
  pauseLocalTranscription(): void;
  resumeLocalTranscription(): void;

  /**
   * Transcribe whatever is still pending and wait for the queue to drain, with a deadline.
   *
   * Whisper works in windows, so when a segment closes the last seconds of speech are
   * captured but not yet transcribed. Without this they would surface during the *next*
   * segment — attributed to it — or be lost if it was the last one.
   */
  flushLocalTranscription(opts?: { timeoutMs?: number }): Promise<void>;

  /**
   * Return what has been transcribed since the last call, and clear it.
   *
   * Times are **epoch milliseconds**, not the frame timeline — the caller decides whether to convert,
   * by subtracting their own clock skew **in milliseconds**.
   *
   * 🔴 **Do NOT use {@link toFrameTime} for these.** `toFrameTime()` takes a `performance.now()`
   * reading and returns **epoch seconds**, so feeding it an epoch-in-ms adds the offset twice and
   * divides by a thousand: a number around 3.5e9, and nothing downstream will flag it.
   *
   * `spokenMs` tells "36 s of window" apart from "6 s of speech".
   */
  takeTranscriptDelta(): TranscriptDelta | null;

  /**
   * Everything transcribed this session, in one object for the closing send. `null` when
   * transcription is not active.
   *
   * Closing a session needs the transcript accumulated over the **whole session**, and the only thing
   * available was `takeTranscriptDelta()` — which empties. Both consumers are legitimate and no longer
   * collide: the delta feeds incremental sends (if your receiver concatenates, resending the
   * accumulated text would duplicate the whole transcription), this feeds the closing one.
   *
   * Call it **after** `flushLocalTranscription()` so the last utterance is not missing.
   *
   * 🔴 **`startMs`/`endMs` are deliberately absent.** In a payload those names are naturally read on
   * the **frame timeline**, comparable with the `landmarks` event's `clientTsMs`. Kodec holds epoch and
   * does not convert — the consumer subtracts its own clock skew, and converting here would correct
   * twice (see `toFrameTime`). Under those names, epoch would land where frame time is expected and
   * nothing would catch it. So they travel as `startMsEpoch`/`endMsEpoch`, and a consumer expecting
   * `startMs` finds an **absent field** instead of a number from the wrong scale.
   *
   * `accuracy` is always `null` (there is no per-token confidence; `avgLogprob` is a per-utterance
   * mean on another scale, and it travels as `avgLogprobMean`, named for what it is).
   * `list` is always `[]` — no per-word timestamps. `language` is `null` only under autodetection,
   * the one case where what was used is genuinely unknown.
   */
  sessionSpeech(opts?: { consume?: boolean }): {
    language: string | null;
    accuracy: null;
    text: string;
    list: [];
    spokenMs: number;
    startMsEpoch: number | null;
    endMsEpoch: number | null;
    /** Stated inside the object too, so a serialised report states its own scale. */
    timesIn: 'epoch';
    utterances: number;
    /** Mean `avgLogprob` across the session. NOT `accuracy` — hence the name. */
    avgLogprobMean: number | null;
    /**
     * How many segments the accumulated text spans, when it spans more than one: each
     * `disableLocalTranscription()` / `enableLocalTranscription()` cycle starts a new one — i.e.
     * transcription gated by segments. Absent otherwise. The text of every earlier segment is
     * included, also after `stop()`.
     */
    segments?: number;
    /**
     * Why transcription stopped, or `null` if it did not. **Always present** on a 2.2+ build — the
     * absence of this key means an older Kodec, and that asymmetry is what makes the field worth
     * anything. This is what lets your backend tell "the person stopped talking" from "Kodec stopped
     * transcribing" on a `speech.text` that covers half the session.
     *
     * ⚠️ **`sessionSpeech()?.cutBy` is not the authoritative surface.** When the gate refuses
     * up front no transcriber ever exists, so this method returns `null` and the `?.` takes the mark
     * with it. Use {@link Kodec.transcriptionCutBy}, which answers in every case. That said, the
     * gate case is one the integrator already knows: `enableLocalTranscription()` returned `false` at
     * that moment. The invisible case is the mid-session cut, and there all three surfaces agree.
     */
    cutBy: TranscriptionCut | null;
  } | null;

  /**
   * Why the transcription was cut in this session, and `null` if it was not. **The authoritative
   * surface** — see {@link TranscriptionCut}.
   *
   * Not cleared by `forgetSessionSpeech()` — it is session metadata, not content of what anyone
   * said — nor by `forgetMemoryLimit()`: if the retry works, the session **did** have a cut, and
   * saying otherwise would be false. Only `start()` clears it, because that opens a new session.
   */
  readonly transcriptionCutBy: TranscriptionCut | null;

  /**
   * Everything that explains one session, in one object: what the codec decided, at what rate it
   * captured, what it heard, how long it took, and whether it was cut.
   *
   * 🔴 **It exists because that information lives in SIX surfaces and two of them are one-shot
   * events.** Reassembling it by hand is easy to get wrong silently: the route is
   * `captureQuality.capture` (there is no `kodec.captureRoute`), the enabled event names the executor
   * and model `backend`/`model`, the latency breakdown lives on `transcription-latency` and not on the
   * `transcript`, and the transcript already carries its own latency. **A wrong guess yields `null`
   * or `undefined`, never an error.**
   *
   * And `local-transcription-enabled` and `transcription-latency` are never replayed: subscribe late
   * and you never get them, so your report goes out with no executor — **indistinguishable from a
   * device that does not transcribe**. Kodec accumulates both, so this asks at the end instead.
   *
   * **Survives `stop()`**, for the same reason as {@link sessionSpeech}: the natural order is to
   * close and *then* ask.
   *
   * ⚠️ **Deliberately not a dump.** What is not here stays on its own surface: the VAD counters in
   * `transcriptionStats`, the per-frame feature packet on the `packet` event.
   */
  sessionReport(): {
    version: string;
    /** What the codec decided on its own — the part a report cannot reconstruct. */
    decisions: {
      delegate: 'CPU' | 'GPU' | null;
      captureRoute: CaptureRoute | null;
      models: { face: boolean; hands: boolean; body: boolean };
      /** The `local-transcription-enabled` detail, kept because the event fires once. */
      transcription: KodecEventMap['local-transcription-enabled'] | null;
    };
    /** `fps: 0` means running and delivering nothing; not yet known is `null`. */
    capture: { fps: number | null; delegate: 'CPU' | 'GPU' | null;
               route: CaptureRoute | null; droppedWindow: number; droppedTotal: number;
               cappedTotal: number };
    speech: ReturnType<Kodec['sessionSpeech']>;
    /**
     * Per utterance and summarised. `perUtterance` is paired by `utteranceSeq`, which is assigned
     * **on enqueue** — one per utterance, discarded or not. Do not pair by arrival order, which
     * silently shifts precisely where there are discards.
     *
     * ⚠️ The `transcript` event's `seq` is not a substitute: it is the audio-packet counter.
     */
    latency: {
      perUtterance: Array<{ utteranceSeq: number | null; latencyMs: number | null;
                            deviceCostMs: number | null; queueWaitMs: number | null;
                            /** Time spent re-running a low-confidence cut; 0 if none. */
                            retryMs: number;
                            inferenceMs: number | null;
                            closedBy: 'silence' | 'max-length' | 'flush' | null;
                            discarded: boolean }>;
      measured: number;
      p50Ms: number | null;
      worstMs: number | null;
      /**
       * Scoped to the CURRENT session and lost when it ends. Not to be confused with
       * `learnedState().worstDeviceCostMs`, which is historical for the device and survives across
       * sessions — same name, two scopes.
       */
      worstDeviceCostMs: number | null;
      thresholdMs: number;
      /**
       * How many utterances the latency guardian actually judged.
       *
       * 🔴 Can be less than the count of utterances with a latency number, because **an utterance
       * whose text was discarded is left out of the judgement** — not counted as an excess and not counted as a pass. The guardian decides
       * whether transcription is useful *to the person*, and text that gets thrown away is useful to
       * nobody; and the 11,000 ms threshold was chosen with inferences of real speech, so applying
       * it to another population uses a calibration outside where it was calibrated.
       */
      judged: number;
      /** Of those judged, how many crossed `thresholdMs`. A veto needs 2 of the last 3. */
      excesses: number;
      /**
       * Judgements not made because that utterance's text was discarded.
       *
       * Read it beside `excesses`: without this counter, "this device never crossed the threshold"
       * and "it crossed twice and both were discounted" are the same report and opposite conclusions
       * about the same phone. Same rule that put `lostOnClose` next to a silence — count, don't
       * stay quiet.
       *
       * ⚠️ Limit: the exclusion does not cover an invented text that passes the confidence filter
       * (`discarded: false`). Nothing in Kodec separates it from real speech — the VAD already called
       * it voiced and the logprob already called it good — and it costs like real speech, because the
       * decoder scales with output tokens.
       */
      skippedAsDiscarded: number;
      /**
       * Judgements not made because the guardian had already stopped judging — i.e. after a veto,
       * while shutdown drains the queue.
       *
       * 🔴 Without it the arithmetic does not close in the sessions cut mid-way, which are exactly the
       * ones that most need reading. With this and {@link skippedNoMagnitude}:
       *
       * `perUtterance.length === judged + skippedAsDiscarded + skippedAfterCut + skippedNoMagnitude`
       *
       * (The count of utterances carrying a latency number is a weaker figure; the identity holds
       * against `perUtterance.length`.)
       */
      skippedAfterCut: number;
      /**
       * Judgements not made because the utterance carried no usable magnitude — neither
       * `deviceCostMs` nor a positive `latencyMs`. Kept apart from {@link skippedAfterCut} because
       * "I no longer judge" and "there is nothing to judge with" are different facts.
       */
      skippedNoMagnitude: number;
    };
    /**
     * What the device had already learned when this session started — the snapshot taken in `start()`.
     *
     * Convenience, so a report reads in one piece. The canonical route is the {@link learnedState}
     * export, which can be called **before** `start()` — and to separate history from what this
     * session did, before is the only option.
     */
    learnedAtStart: ReturnType<typeof learnedState> | null;
    transcriber: Kodec['transcriptionStats'];
    /**
     * At the root, not only inside `transcriber` — same criterion as `cutBy` one line below: it is
     * what a report needs without going one level down. `null` only when there is no
     * transcriber at all.
     *
     * ⚠️ Same caveat as {@link KodecTranscriber.confidenceFilter}: this describes the transcriber
     * instance alive when the report was requested, not the whole session — a session gated in
     * segments has one instance per segment.
     */
    confidenceFilter: 'active' | 'inoperative' | 'off' | null;
    cutBy: TranscriptionCut | null;
  };

  /**
   * Release the session's accumulated transcript.
   *
   * 🔴 **`stop()` keeps it on purpose** — the accumulated text is meant to be read *after* closing, for
   * the closing send — which means the literal text of what a person said, with their speech timestamps,
   * stays readable from the console until the next `start()` or until GC gets to it. On a long-lived page
   * that can be hours.
   *
   * Holding it briefly is the design; this is how you end it.
   *
   * It is tens of kilobytes, not the model's 145 MB — `disableLocalTranscription()` releases that — but
   * volume is not the point: it is literal content of what someone said, and the integrator has to be
   * able to decide when it stops existing. Call it once your closing send is composed, or use
   * `sessionSpeech({ consume: true })`, which returns and releases in one step.
   */
  forgetSessionSpeech(): void;

  /**
   * What the voice detector is seeing: utterance and discard counts, plus `framesSeen` vs.
   * `voicedFrames`.
   *
   * `voicedFrames === 0` with `framesSeen > 0` is the difference between "nobody spoke" and
   * "the microphone comes in so quiet it never crosses the threshold" — from the outside both
   * are an empty transcript.
   *
   * It also carries `threshold` and `noiseFloor` once a detector has run, and those two are what
   * tell the cases apart — see {@link VadStats} for the shape.
   */
  readonly vadStats: Record<string, number> | null;

  addEventListener<K extends keyof KodecEventMap>(
    type: K,
    listener: (this: Kodec, ev: KodecEvent<K>) => void,
    options?: boolean | AddEventListenerOptions,
  ): void;
  addEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject | null,
    options?: boolean | AddEventListenerOptions,
  ): void;

  removeEventListener<K extends keyof KodecEventMap>(
    type: K,
    listener: (this: Kodec, ev: KodecEvent<K>) => void,
    options?: boolean | EventListenerOptions,
  ): void;
  removeEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject | null,
    options?: boolean | EventListenerOptions,
  ): void;
}
