# Audio capture spec (affective features)

kodec does **not** open the microphone: it receives the `MediaStream` already configured in
`kodec.start(stream)`. That is why the capture constraints are the responsibility of the
**integrator** (whoever calls `getUserMedia`), not of kodec.

## Hard rule: AGC / NS / EC set to `false`

Audio for affective features (intensity→arousal, jitter/shimmer, prosody) must be captured
**without** browser processing:

```js
const stream = await navigator.mediaDevices.getUserMedia({
  video: true,
  audio: { autoGainControl: false, noiseSuppression: false, echoCancellation: false },
});
```

Why:

- **AGC** (automatic gain control) flattens the dynamics → it destroys the
  intensity/arousal signal.
- **NS** (noise suppression) and **EC** (echo cancellation) introduce spectral artefacts
  that contaminate jitter/shimmer/HNR.

It is **not** enough to open an `AudioContext` at a custom `sampleRate` (16 kHz) and trust
that Chrome disables its AEC/NS/AGC chain as a side effect: that behaviour is unspecified
and not portable to other browsers. **Request the constraints explicitly.**

## Verification

kodec inspects the track when it receives it and reads
`track.getSettings()`. It cannot reconfigure the track (it is not its own) — only measure
and warn. The integrator must fix the `getUserMedia` call.

**There are three states, not two.** `getSettings()` can return `true`, `false`, or **not
return the key at all**:

| Value | Meaning | Encoding in the frame |
|---|---|---|
| key absent | `unknown` — the browser does not report it | `0` |
| `false` | `off` — switched off and confirmed | `1` |
| `true` | `on` — active | `2` |

`unknown` is not an exotic case: **it is what WebKit returns**, since it does not implement
the `autoGainControl` constraint ([bug 204444](https://bugs.webkit.org/show_bug.cgi?id=204444),
open). Treating it as "off" would pass off iOS sessions as comparable when they are not.

Zero means *absent*, never an affirmative state: a frame from a client older than this
block arrives with those bytes at zero, and a zero-filled area must not claim "AGC off".

**Events and fields:**

- `audio-quality` — emitted **always** when the track opens, with `{agc, ns, ec, trust}`.
- `audio-processing-on` — kept for compatibility; it only fires if something is
  explicitly `true`.
- `kodec.audioQuality` — getter with the current state.
- In every KPN frame, offsets 8,836–8,839; a frame decoder exposes it as
  `audio_quality`.

**`trust`** is `true` in the event and the getter (`1` in the frame) only if **all three** are provably `off`, because all three
damage the signal: AGC destroys intensity, and NS and EC introduce spectral artefacts
that contaminate `jitter`/`shimmer`/`HNR` (§ above). Any consumer that uses `energy`,
`shimmer` or the arousal derived from them **must** gate it on `audio_quality.trust`.

⚠️ `trust: true` covers only the browser layer. `getSettings()` does not see the hardware AGC
of a Bluetooth headset, Windows microphone *enhancements* or the macOS/iOS Voice
Isolation the user turns on from Control Center. It is not a guarantee
for the whole chain.

## Transport and session token

- **Transport:** whatever travels over WebSocket (KPN frames and, if you transcribe, the text) must go over **`wss://`**. Over non-localhost `ws://`,
  kodec warns (`insecure-transport`).
- **Session token:** when the server requires it, consent and the session travel
  in a **server-signed token** (unforgeable). It is passed when constructing kodec
  (`new Kodec(endpoint, { skipWs: false, token })`) or with `kodec.setSessionToken(token)`; kodec
  attaches it as `?token=` in the WS handshake. The real authorisation is the token.
