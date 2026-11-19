# KPN Signal Reference

Every signal Kodec captures, packed into a fixed 10,240-byte KPN frame at up to 30 fps. No raw video or audio leaves the device — only derived features.

> **How to read the "affective" columns.** They summarise what the research literature associates
> with each signal, as a guide to what a model might learn from it. They are not capabilities of
> Kodec: Kodec emits measurements, infers no emotion or state, and has no diagnostic capability.

---

## Contents

1. [Face Landmarks — Affective Hitlist](#1-face-landmarks--affective-hitlist)
2. [Blendshapes — the 52 MediaPipe scores](#2-blendshapes--the-52-mediapipe-scores)
3. [Hand Landmarks — All 21 per hand](#3-hand-landmarks--all-21-per-hand)
4. [Body / Kinematic Landmarks — All 33](#4-body--kinematic-landmarks--all-33)
5. [Audio Features — Full Set](#5-audio-features--full-set)

---

## 1. Face Landmarks — Affective Hitlist

MediaPipe FaceLandmarker returns **478 landmarks** as `(x, y, z)`: `x` and `y` are normalised to the image (`[0,1]` of its width and height); `z` is **not** — it is a depth offset in units of image width, routinely negative. You don't need all 478 for affective work. The ~65 below cover every major FACS action unit and emotion-relevant region. Coordinates are per-landmark `(x, y, z)` float32 in the binary frame starting at offset 20.

> **z note:** Depth is relative to face size and camera distance — useful for relative comparisons (nose protrusion, brow depth) but not absolute distance.

### Brow Region — AU1, AU2, AU4 (Anger, Fear, Concern, Concentration)

| Index | Location | Affective use |
|-------|----------|---------------|
| 9 | Glabella (between brows, forehead base) | AU4 furrow depth — anchor for relative brow position |
| 10 | Center forehead | AU1+AU2 rise reference |
| 52 | Left brow inner oblique | AU4 corrugator contraction (L) |
| 53 | Left brow inner | AU4, AU1 (L) |
| 55 | Left brow inner peak | AU1 inner brow raise (L) — most sensitive AU1 point |
| 63 | Left brow center-inner | AU4 descent (L) |
| 65 | Left brow center | General brow shape |
| 66 | Left brow center-outer | AU2 rise (L) |
| 70 | Left brow outer peak | AU2 outer brow raise (L) |
| 105 | Left brow outer | AU2 reference (L) |
| 107 | Left brow arch peak | Combined AU1+AU2 height (L) |
| 282 | Right brow inner oblique | AU4 (R) |
| 283 | Right brow inner | AU4, AU1 (R) |
| 285 | Right brow inner peak | AU1 (R) |
| 293 | Right brow center-inner | AU4 (R) |
| 295 | Right brow center | General brow shape (R) |
| 296 | Right brow center-outer | AU2 (R) |
| 300 | Right brow outer peak | AU2 (R) |
| 334 | Right brow outer | AU2 reference (R) |
| 336 | Right brow arch peak | Combined AU1+AU2 height (R) |

### Eye Region — AU5, AU6, AU7, AU46 (Surprise, Enjoyment, Fear, Blink/Fatigue)

The 6-point Eye Aspect Ratio (EAR) is the primary signal. EAR = (‖p2–p6‖ + ‖p3–p5‖) / (2 × ‖p1–p4‖).

| Index | Location | Affective use |
|-------|----------|---------------|
| 33 | Left eye outer corner | EAR p1 (L) — horizontal extent |
| 133 | Left eye inner corner | EAR p4 (L) |
| 144 | Left eye lower-outer | EAR p6 (L) |
| 153 | Left eye lower-inner | EAR p5 (L) |
| 158 | Left eye upper-inner | EAR p3 (L) |
| 160 | Left eye upper-outer | EAR p2 (L) |
| 263 | Right eye outer corner | EAR p1 (R) |
| 362 | Right eye inner corner | EAR p4 (R) |
| 373 | Right eye lower-inner | EAR p5 (R) |
| 380 | Right eye lower-outer | EAR p6 (R) |
| 385 | Right eye upper-inner | EAR p3 (R) |
| 387 | Right eye upper-outer | EAR p2 (R) |

Derived metrics from EAR:
- **Blink** — EAR drop below ~0.2
- **AU5 (wide eye)** — EAR above resting baseline
- **AU46 (wink/fatigue)** — sustained asymmetric EAR suppression
- **Gaze direction** — centroid of iris landmarks 468–472 (L) and 473–477 (R) are included in the 478-point set

### Nose Region — AU9 (Disgust, Contempt)

| Index | Location | Affective use |
|-------|----------|---------------|
| 1 | Nose tip | Absolute position; nose wrinkle reference |
| 4 | Nose apex | Z-depth of nose tip (protrusion) |
| 48 | Left nostril outer | AU9 nostril flare (L) |
| 278 | Right nostril outer | AU9 nostril flare (R) |
| 6 | Nose bridge upper | Nose wrinkle elevation |
| 197 | Nose bridge mid | AU9 bridge compression |

### Cheek Region — AU6 (Enjoyment, Duchenne Smile)

| Index | Location | Affective use |
|-------|----------|---------------|
| 50 | Left cheek | AU6 cheek raise (L) — distinguishes genuine from posed smile |
| 280 | Right cheek | AU6 (R) |
| 187 | Left nasolabial crease | AU6 depth |
| 411 | Right nasolabial crease | AU6 depth |

### Mouth Region — AU10–AU28 (Most emotions)

This is the highest-density affective region. Use these 20 points to compute Mouth Aspect Ratio (MAR), corner orientation, lip compression, and jaw drop.

| Index | Location | Affective use |
|-------|----------|---------------|
| 0 | Upper lip center top | AU10 upper lip rise |
| 13 | Upper lip center inner | MAR vertical (top) — lips-part distance |
| 14 | Lower lip center inner | MAR vertical (bottom) |
| 17 | Lower lip center bottom | AU16 lower lip depressor |
| 37 | Upper lip left | AU10 (L) |
| 61 | Left mouth corner | AU12/14/15/20 — corner puller, dimpler, depressor, stretcher |
| 82 | Upper lip left inner | Lip shape |
| 84 | Lower lip left | AU16 (L) |
| 87 | Lower lip left inner | Lip roll / compression |
| 267 | Upper lip right | AU10 (R) |
| 291 | Right mouth corner | AU12/14/15/20 (R) |
| 311 | Upper lip right inner | Lip shape |
| 312 | Upper lip right inner-2 | Lip shape |
| 314 | Lower lip right | AU16 (R) |
| 317 | Lower lip right inner | Lip roll / compression |
| 405 | Lower lip left-outer | Lip fullness |
| 409 | Lower lip right-outer | Lip fullness |

Derived metrics:
- **MAR** = `(|13–14| + |82–314| + |87–317|) / (2 × |61–291|)` — jaw openness, AU26/27
- **Corner angle** = vector from 61→291 vs baseline — smile (up = AU12) vs frown (down = AU15)
- **Lip compression** = `|13–14|` when jaw is closed — AU23/24

### Jaw / Chin — AU26, AU27, AU28

| Index | Location | Affective use |
|-------|----------|---------------|
| 152 | Chin center | Jaw drop magnitude |
| 175 | Under-chin | AU17 chin raiser |
| 234 | Left jaw corner | Jaw width / clench |
| 454 | Right jaw corner | Jaw width / clench |

---

## 2. Blendshapes — the 52 MediaPipe scores

Packed in the binary frame at offset 6,652 (208 bytes). Each is a float32 `[0.0–1.0]`. Index here is the array index in the frame, in the `blendshapes` array of the `landmarks` event, and in `faceBlendshapes[0].categories`: Kodec copies MediaPipe's order without reordering.

⚠️ **This is MediaPipe's order, not ARKit's.** MediaPipe's FaceLandmarker returns `_neutral` at index 0 followed by 51 of the 52 ARKit shapes: there is no `tongueOut`. The names are ARKit's, so `jawOpen` is index **25** and `mouthSmileLeft` / `mouthSmileRight` are **44** / **45**. If you build this array yourself (for example from ARKit on iOS, which returns a dictionary by name, with no order), build it in this order: an array in ARKit order shifts every coefficient by one and nothing reports an error.

⚠️ **Six coefficients do not respond with the default face model.** `cheekPuff` (6), `cheekSquintLeft` / `cheekSquintRight` (7 / 8), `jawForward` (23) and `noseSneerLeft` / `noseSneerRight` (50 / 51) stay near zero whatever the face does. This is a known limitation of MediaPipe's face blendshape model, reported upstream (google-ai-edge/mediapipe issues #4436 and #5329), not something Kodec does: Kodec forwards the values as MediaPipe returns them. Indicative measurement on six devices (phones and a laptop, eight sessions, n = 721 samples): the session maximum of `cheekSquintLeft` / `cheekSquintRight` was between 0 and 9.4e-5 in every session, including the six where `mouthSmileLeft` reached 0.70–0.96, so even a broad smile does not move them. The other four never went above 3.4e-3, but those sessions did not ask for puffed cheeks, a forward jaw or a wrinkled nose. The values are present in the frame and in the event; read them as "not measured", not as "absent". If you need the cheek raise (AU6) or the nose wrinkle (AU9), derive it from the landmarks of §1 (cheek and nasal regions), converting to pixels with `meta.image_width` / `meta.image_height`: normalised `x` and `y` are fractions of different dimensions.

| Idx | Name | FACS AU | Description | Top emotions |
|-----|------|---------|-------------|--------------|
| 0 | _neutral | — | Overall neutral-expression score (MediaPipe output, not an ARKit shape) | — |
| 1 | browDownLeft | AU4L | Left brow pulls down and together | Anger, concentration, pain |
| 2 | browDownRight | AU4R | Right brow pulls down and together | Anger, concentration |
| 3 | browInnerUp | AU1+AU2 | Both inner brows rise (oblique shape) | Fear, sadness, worry |
| 4 | browOuterUpLeft | AU2L | Left outer brow rises independently | Surprise (L), skepticism |
| 5 | browOuterUpRight | AU2R | Right outer brow rises | Surprise (R), skepticism |
| 6 | cheekPuff | AU33/34 | Cheeks balloon outward | Effort, holding breath |
| 7 | cheekSquintLeft | AU6L | Left cheek rises, compresses lower lid | Genuine smile, enjoyment, pain |
| 8 | cheekSquintRight | AU6R | Right cheek rises | Same (R) |
| 9 | eyeBlinkLeft | AU46L | Left eyelid closes | Blink, fatigue, wink |
| 10 | eyeBlinkRight | AU46R | Right eyelid closes | Blink, fatigue, wink |
| 11 | eyeLookDownLeft | — | Left eye gaze downward | Shame, sadness, avoidance |
| 12 | eyeLookDownRight | — | Right eye gaze downward | Same (R) |
| 13 | eyeLookInLeft | — | Left eye gaze toward nose (medial) | Convergence, focus |
| 14 | eyeLookInRight | — | Right eye gaze toward nose | Convergence |
| 15 | eyeLookOutLeft | — | Left eye gaze outward (lateral) | Distraction, lateral scan |
| 16 | eyeLookOutRight | — | Right eye gaze outward | Same (R) |
| 17 | eyeLookUpLeft | — | Left eye gaze upward | Recall, defiance |
| 18 | eyeLookUpRight | — | Right eye gaze upward | Recall |
| 19 | eyeSquintLeft | AU44L | Left lower lid rises (squint/tighten) | Disgust, anger, concentration |
| 20 | eyeSquintRight | AU44R | Right lower lid rises | Same (R) |
| 21 | eyeWideLeft | AU5L | Left upper lid rises, sclera visible | Surprise, fear, alarm |
| 22 | eyeWideRight | AU5R | Right upper lid rises | Same (R) |
| 23 | jawForward | — | Jaw protrudes forward | Aggression, jaw tension |
| 24 | jawLeft | AU29L | Jaw shifts laterally left | Chewing, jaw tension |
| 25 | jawOpen | AU26/27 | Jaw drops — mouth opens | Fear, surprise, disgust, speech |
| 26 | jawRight | AU29R | Jaw shifts laterally right | Chewing, jaw tension |
| 27 | mouthClose | — | Lips press together (counters jawOpen) | Suppression, lip compression |
| 28 | mouthDimpleLeft | AU14L | Left lip corner draws back and in | Suppressed smile, smirk |
| 29 | mouthDimpleRight | AU14R | Right lip corner draws back | Suppressed smile |
| 30 | mouthFrownLeft | AU15L | Left lip corner pulls downward | Sadness, distaste |
| 31 | mouthFrownRight | AU15R | Right lip corner pulls down | Sadness, distaste |
| 32 | mouthFunnel | AU28 | Lips form a rounded O shape | Surprise (vocal), effort |
| 33 | mouthLeft | — | Mouth moves laterally left | Asymmetric expressions |
| 34 | mouthLowerDownLeft | AU16L | Left lower lip pulls down and out | Disgust, contempt |
| 35 | mouthLowerDownRight | AU16R | Right lower lip pulls down | Disgust |
| 36 | mouthPressLeft | AU24L | Left lip presses inward and together | Anger, determination, suppression |
| 37 | mouthPressRight | AU24R | Right lip presses inward | Same (R) |
| 38 | mouthPucker | AU18 | Both lips round and push forward | Concentration, displeasure |
| 39 | mouthRight | — | Mouth moves laterally right | Asymmetric expressions |
| 40 | mouthRollLower | — | Lower lip rolls inward over lower teeth | Suppression, anxiety |
| 41 | mouthRollUpper | — | Upper lip rolls inward over upper teeth | Suppression, lip bite |
| 42 | mouthShrugLower | AU17 | Lower lip and chin push upward | Doubt, pouting |
| 43 | mouthShrugUpper | — | Upper lip rises and thickens | Disgust (upper lip) |
| 44 | mouthSmileLeft | AU12L | Left lip corner pulls up and out | Happiness, enjoyment |
| 45 | mouthSmileRight | AU12R | Right lip corner pulls up | Happiness (most reliable side) |
| 46 | mouthStretchLeft | AU20L | Left lip corner pulls laterally (fear mouth) | Fear, tension |
| 47 | mouthStretchRight | AU20R | Right lip corner pulls laterally | Fear, tension |
| 48 | mouthUpperUpLeft | AU10L | Left upper lip rises, teeth visible | Disgust, sneer |
| 49 | mouthUpperUpRight | AU10R | Right upper lip rises | Disgust, sneer |
| 50 | noseSneerLeft | AU9L | Left nose wrinkles, nostril raises | Disgust, contempt |
| 51 | noseSneerRight | AU9R | Right nose wrinkles | Disgust (contempt often asymmetric) |

**Key combos for basic emotions** (the combinations that use `cheekSquint` or `noseSneer` cannot rely on them with the default model — see the warning at the top of this section):
- **Happiness:** `mouthSmileL+R` high, `cheekSquintL+R` high (Duchenne), `eyeSquintL+R` mild
- **Sadness:** `browInnerUp` high, `mouthFrownL+R` high, `mouthShrugLower` moderate
- **Anger:** `browDownL+R` high, `eyeSquintL+R` high, `mouthPressL+R` or `mouthStretchL+R`
- **Fear:** `browInnerUp` + `browOuterUpL+R` all high, `eyeWideL+R` high, `jawOpen` moderate, `mouthStretchL+R`
- **Disgust:** `noseSneerL+R`, `mouthUpperUpL+R`, `mouthLowerDownL+R`, `eyeSquintL+R`
- **Surprise:** `browOuterUpL+R` high, `eyeWideL+R` high, `jawOpen` high
- **Contempt:** asymmetric — one side only: `noseSneer` + `mouthDimple` or `mouthSmile`

---

## 3. Hand Landmarks — All 21 per hand
> ⚠️ **Not loaded by default since 2.0.0.** Pass `models: { hands: true }` (or `body: true`) to
> get these. When a model is off its blocks are zero-filled, and bytes 8,841/8,842 of the frame
> say so — check `models` before reading a zero as "nothing detected".

Two hand slots in the frame (hand[0] at offset 6,864, hand[1] at 7,376). Each slot carries:
- **Handedness:** `0`=Left, `1`=Right, `255`=absent
- **Confidence:** float32
- **Norm landmarks:** 21 × (x, y, z) — `x`, `y` in image space `[0,1]`; `z` is depth relative to the wrist, not in `[0,1]`
- **World landmarks:** 21 × (x, y, z) in metres, wrist as origin — use these for actual joint distances and angles

| Idx | Name | Joint type | Affective / behavioral use |
|-----|------|------------|---------------------------|
| 0 | WRIST | Wrist | Anchor for all hand geometry; wrist-to-face distance (self-touch); tremor |
| 1 | THUMB_CMC | Carpometacarpal | Thumb base abduction; grip shape |
| 2 | THUMB_MCP | Metacarpophalangeal | Thumb base flexion |
| 3 | THUMB_IP | Interphalangeal | Thumb mid flex |
| 4 | THUMB_TIP | Tip | Thumb tip — pinch, OK gesture, pointing |
| 5 | INDEX_MCP | Metacarpophalangeal | Index base — knuckle prominence (clenching) |
| 6 | INDEX_PIP | Proximal interphalangeal | Index mid joint — curl degree |
| 7 | INDEX_DIP | Distal interphalangeal | Index upper joint |
| 8 | INDEX_TIP | Tip | Index tip — pointing gesture, touch detection |
| 9 | MIDDLE_MCP | Metacarpophalangeal | Middle base — fist tightness |
| 10 | MIDDLE_PIP | Proximal interphalangeal | Middle curl |
| 11 | MIDDLE_DIP | Distal interphalangeal | Middle upper |
| 12 | MIDDLE_TIP | Tip | Middle tip — gesture recognition |
| 13 | RING_MCP | Metacarpophalangeal | Ring base |
| 14 | RING_PIP | Proximal interphalangeal | Ring curl |
| 15 | RING_DIP | Distal interphalangeal | Ring upper |
| 16 | RING_TIP | Tip | Ring tip |
| 17 | PINKY_MCP | Metacarpophalangeal | Pinky base — hand spread |
| 18 | PINKY_PIP | Proximal interphalangeal | Pinky curl |
| 19 | PINKY_DIP | Distal interphalangeal | Pinky upper |
| 20 | PINKY_TIP | Tip | Pinky tip — open/spread hand extent |

**Key derived metrics for affective:**

| Metric | Landmarks | Signal |
|--------|-----------|--------|
| Hand openness | MCP–TIP distances (5–8, 9–12, 13–16, 17–20) | A closed fist is associated in the literature with tension and stress; an open hand, with relaxation |
| Finger spread | Inter-tip distances (4–8, 8–12, 12–16, 16–20) | High spread is associated in the literature with surprise and arousal |
| Wrist-to-face distance | 0 vs face landmark centroid | Self-touch, associated in the literature with anxiety and self-soothing |
| Hand tremor | High-freq variance in world coords over time | Anxiety, fear |
| Grip pattern | Curl of all 4 fingers simultaneously | Frustration, effort, tension |
| Thumb opposition | 4 vs 8 (tip-to-tip distance) | A pinch is associated in the literature with concentration and fine motor activity |

> **Note:** MediaPipe returns 21 landmarks per hand (indices 0–20). The "22" figure sometimes cited includes the palm centroid as a virtual point — it is not in the raw output and must be computed as the mean of the 5 MCP joints (5, 9, 13, 17) plus the wrist (0).

---

## 4. Body / Kinematic Landmarks — All 33
> ⚠️ **Not loaded by default since 2.0.0.** Pass `models: { body: true }` to get these. When a
> model is off its blocks are zero-filled, and byte 8,842 of the frame says so — check
> `models` before reading a zero as "nothing detected".

Two coordinate systems, both in the binary frame:
- **Norm landmarks** (offset 7,892): 33 × (x, y, z, visibility) — `x`, `y` in image space `[0,1]`; `z` in units of image width relative to the hips, not in `[0,1]`; visibility `[0,1]`
- **World landmarks** (offset 8,420): 33 × (x, y, z) — metres, hip midpoint as origin

Use norm coords for screen-space geometry (lean angle, head-over-shoulder). Use world coords for actual limb lengths, joint angles in 3D, and distances.

| Idx | Name | Side | Affective / behavioral use |
|-----|------|------|---------------------------|
| 0 | NOSE | Center | Head position in frame; gaze direction proxy; head lean |
| 1 | LEFT_EYE_INNER | Left | Head tilt and rotation cross-reference |
| 2 | LEFT_EYE | Left | Eye position in body space |
| 3 | LEFT_EYE_OUTER | Left | Head rotation |
| 4 | RIGHT_EYE_INNER | Right | Head tilt cross-reference |
| 5 | RIGHT_EYE | Right | Eye position |
| 6 | RIGHT_EYE_OUTER | Right | Head rotation |
| 7 | LEFT_EAR | Left | Head yaw (ear visibility = turned head) |
| 8 | RIGHT_EAR | Right | Head yaw |
| 9 | MOUTH_LEFT | Left | Head position / nodding |
| 10 | MOUTH_RIGHT | Right | Head position / nodding |
| 11 | LEFT_SHOULDER | Left | Shoulder elevation (tension), posture, body lean |
| 12 | RIGHT_SHOULDER | Right | Shoulder elevation; asymmetry is associated in the literature with unease |
| 13 | LEFT_ELBOW | Left | Arm position; self-hug / crossed-arms |
| 14 | RIGHT_ELBOW | Right | Arm position |
| 15 | LEFT_WRIST | Left | Hand-to-body position; self-touch proximity |
| 16 | RIGHT_WRIST | Right | Same (R) |
| 17 | LEFT_PINKY | Left | Hand extremity tracking |
| 18 | RIGHT_PINKY | Right | Same (R) |
| 19 | LEFT_INDEX | Left | Hand gesture in body space |
| 20 | RIGHT_INDEX | Right | Same (R) |
| 21 | LEFT_THUMB | Left | Hand orientation |
| 22 | RIGHT_THUMB | Right | Same (R) |
| 23 | LEFT_HIP | Left | Body center / root — all angles relative to this |
| 24 | RIGHT_HIP | Right | Hip midpoint = world coordinate origin |
| 25 | LEFT_KNEE | Left | Leg position (seated posture shift) |
| 26 | RIGHT_KNEE | Right | Leg position |
| 27 | LEFT_ANKLE | Left | Foot position (restlessness) |
| 28 | RIGHT_ANKLE | Right | Foot position |
| 29 | LEFT_HEEL | Left | Ground contact / weight shift |
| 30 | RIGHT_HEEL | Right | Ground contact |
| 31 | LEFT_FOOT_INDEX | Left | Foot direction / restlessness |
| 32 | RIGHT_FOOT_INDEX | Right | Foot direction |

**Key derived metrics for affective:**

| Metric | Landmarks | Signal |
|--------|-----------|--------|
| Head-shoulder angle | 0 vs midpoint(11,12) | Forward lean is associated in the literature with engagement or submission; back lean, with dominance or discomfort |
| Shoulder elevation | y(11), y(12) vs y(23),y(24) | Raised shoulders are associated in the literature with tension and stress |
| Shoulder symmetry | y(11) – y(12) | Asymmetry is associated in the literature with unease and a protective posture |
| Arm cross | x(15)–x(16), elbow angle | Self-hug and folded arms are associated in the literature with defensiveness, feeling cold or anxiety |
| Wrist-to-hip distance | 15/16 vs 23/24 | Hands in the lap are associated in the literature with submission; wide, with confidence |
| Body lean forward | z(0) vs z(11/12) in world | Engagement, interest |
| Head tilt | y(7)–y(8) ear height delta | Curiosity, empathy |
| Fidget / restlessness | High-freq variance in 27–32 | Anxiety, boredom |
| Postural collapse | Shoulder height drop over time | Fatigue, sadness, disengagement |

> **Visibility score** (`body_norm[:, 3]`): Values below 0.5 mean the landmark is likely occluded. Always check before using kinematics for a landmark.

---

## 5. Audio Features — Full Set

The audio block (872 bytes) is computed from a 2,048-sample analysis window (~43 ms at 48 kHz) by an inlined AudioWorklet. Features fire at ~23 Hz and are held until the next video frame. **No raw audio crosses the wire.**

### Log Mel Filterbank — 80 values (offset +0, 320 bytes)

| Field | `mel[0]`–`mel[79]` |
|-------|---------------------|
| Type | float32[80] |
| Units | Log energy (nats, log base e) |
| Range | Approx. −18 to 0 (silence to loud) |
| Frequency range | 80–7,600 Hz mel-spaced |
| Band spacing | Mel-linear (lower bands narrower in Hz, wider at high freq) |

This is the primary neural input. Every modern audio deep-learning model (wav2vec2, HuBERT, Whisper, SER transformers) operates on log mel or its close derivative. Log mel discards phase, but that does **not** make it safe: an 80-band log mel is exactly the representation neural vocoders turn back into audible speech. Kodec computes it over isolated ~43 ms windows without overlap, which would make a reconstruction poor, but it cannot be ruled out that part of the content would be intelligible. Treat these features as voice data.

**Affective signal:** Full spectral texture of voice. Angry speech flattens and brightens the spectrum (higher energy in upper bands). Fear raises energy in high-frequency bands. Sadness concentrates energy in lower bands with low overall level.

### MFCC — 40 coefficients (offset +320, 160 bytes)

| Field | `mfcc[0]`–`mfcc[39]` |
|-------|----------------------|
| Type | float32[40] |
| Units | Cepstral (dimensionless) |
| Derivation | DCT-II of log mel — orthogonal decorrelated components |

MFCC[0] tracks overall log energy. MFCC[1–4] carry most speaker-invariant emotion signal. MFCC[5–13] add fine spectral shape. MFCC[14–39] are fine detail — useful for training but diminishing FACS-level returns. Classical SER models (SVM, GMM-HMM) typically use MFCC[1–13].

### Delta MFCC — 40 values (offset +480, 160 bytes)

| Field | `delta[0]`–`delta[39]` |
|-------|------------------------|
| Type | float32[40] |
| Units | Cepstral / frame |
| Derivation | First-order difference of MFCC (velocity of spectral change) |

**Affective signal:** Rate of change of voice quality. A high delta marks a rapid tonal shift, which the literature associates with surprise onset, laughter or excitement. A low delta marks monotone speech, associated in the literature with low mood or boredom. The delta of MFCC[0] gives loudness dynamics (crescendo/decrescendo).

### Delta-Delta MFCC — 40 values (offset +640, 160 bytes)

| Field | `ddelta[0]`–`ddelta[39]` |
|-------|--------------------------|
| Type | float32[40] |
| Units | Cepstral / frame² |
| Derivation | Second-order difference of MFCC (acceleration of spectral change) |

**Affective signal:** Voice quality inflection points. Peaks in ddelta mark onsets and offsets of emotional prosody. Highly useful for detecting speech rhythm and stress pattern boundaries.

### Pitch & Voicing (offset +800, 12 bytes)

| Field | Index | Units | Range | Description |
|-------|-------|-------|-------|-------------|
| `f0` | pitch[0] | Hz | 0, 60–500 | Fundamental frequency. 0 = unvoiced. Male speech ~85–180 Hz; female ~165–255 Hz |
| `voiced` | pitch[1] | 0.0 or 1.0 | 0–1 | Voicing flag from YIN. 1 = periodic, voiced segment |
| `hnr` | pitch[2] | dB | −40 to +30 | Harmonics-to-noise ratio. High = clear voice; low = breathy, tense, or noisy |

**Affective signal:** F0 is the single most informative affective audio feature. In the literature, elevated F0 is associated with arousal (anger, excitement, fear); a declining F0 contour, with sadness and finality; a wide F0 range, with emotional expressiveness; and a narrow or flat F0, with low arousal and flat, monotone delivery. HNR: a breathy voice (low HNR) is associated with sadness and intimacy; a pressed or tense voice (low HNR, high energy), with anger and effort.

### Prosodic Micros (offset +812, 8 bytes)

| Field | Index | Units | Range | Description |
|-------|-------|-------|-------|-------------|
| `jitter` | prosodic[0] | dimensionless | 0 when unvoiced; below 0.15 when voiced | YIN aperiodicity (the CMND value at the chosen period): a periodicity score, **not** cycle-to-cycle period jitter. Lower = more periodic, but **0 also means "unvoiced"** — gate on `voiced` before reading it |
| `shimmer` | prosodic[1] | ratio | 0–1 | Mean absolute amplitude variation between consecutive pitch cycles / mean amplitude |

**Affective signal:**
- **Aperiodicity** (reported as `jitter`; read it only where `voiced` is 1): Elevated in stress, fear and vocal strain. Near-zero in calm, modal speech.
- **Shimmer** (amplitude irregularity): Elevated in anger (pressed voice), anxiety, and fatigue. Correlates with vocal effort.

Both are widely used in the voice-quality literature. Kodec reports them as acoustic measurements; it has no diagnostic capability and makes no clinical claim.

### Spectral Shape (offset +820, 20 bytes)

| Field | Index | Units | Range | Description |
|-------|-------|-------|-------|-------------|
| `centroid` | spectral[0] | Hz | 0–24,000 | Spectral center of mass. "Brightness" of voice |
| `spread` | spectral[1] | Hz | 0–10,000 | Std deviation around centroid. Width of spectral energy distribution |
| `rolloff` | spectral[2] | Hz | 0–24,000 | Frequency below which 85% of energy lies. High = bright/energetic speech |
| `flux` | spectral[3] | dimensionless | ≥0 | Frame-to-frame magnitude change. High = rapid articulation or onset |
| `flatness` | spectral[4] | ratio | 0–1 | Geometric mean / arithmetic mean (Wiener entropy). Near 0 = tonal; near 1 = noise-like |

**Affective signal:**
- **Centroid:** Angry, excited speech has higher centroid (brighter). Sad, calm speech is darker (lower centroid).
- **Rolloff:** Tracks overall vocal energy and spectral brightness together.
- **Flux:** Captures speaking rate and articulatory agitation. High flux → excited, anxious. Low flux → subdued, monotone.
- **Flatness:** Near-0 = clear tonal speech. Elevated = breathiness, whisper, laughter, or vocal fry.

### Formants — LPC-based (offset +840, 20 bytes)

| Field | Index | Units | Range | Description |
|-------|-------|-------|-------|-------------|
| `f1` | formants[0] | Hz | 200–1,100 | First formant — jaw height / vowel openness |
| `f2` | formants[1] | Hz | 600–3,000 | Second formant — tongue front-back position |
| `f3` | formants[2] | Hz | 1,500–4,000 | Third formant — lip rounding / voice quality |
| `bw1` | formants[3] | Hz | 50–500 | First formant bandwidth — vocal tract damping |
| `bw2` | formants[4] | Hz | 50–700 | Second formant bandwidth |

Derived from LPC order-14 via Levinson-Durbin recursion on the pre-emphasized, windowed signal. Peak-picking on the LPC spectral envelope in the 200–4,000 Hz range.

**Affective signal:**
- **F1:** Higher in open vowels. Stress and arousal tend to raise F1 (more open jaw, more effortful speech).
- **F2:** The single most important formant for vowel identity. Emotional speech shows F2 dispersion (vowel space expansion with arousal, contraction with low arousal/monotone).
- **F1–F2 vowel space area:** A larger area is associated in the literature with higher arousal and clearer articulation. A collapsed vowel space goes with low arousal and flat, monotone speech.
- **Bandwidths:** Wide bandwidths indicate less precise vocal tract shaping — breathiness, fatigue, or emotional suppression.

### Legacy Scalars (offset +860, 12 bytes)

| Field | Index | Units | Range | Description |
|-------|-------|-------|-------|-------------|
| `energy` | legacy[0] | amplitude | 0–1 | RMS amplitude of the analysis window |
| `zcr` | legacy[1] | crossings/sample | 0–1 | Zero-crossing rate. High in fricatives and unvoiced segments |
| `vad` | legacy[2] | 0.0 or 1.0 | 0–1 | Voice activity detection. 1 = energy > 0.008 threshold |

**Affective signal:**
- **Energy (RMS):** Loudness proxy. Anger and excitement raise energy. Sadness and low arousal lower it. Most useful as a normalizer or in temporal trajectory (a crescendo is associated in the literature with escalating arousal).
- **ZCR:** High ZCR + low energy = unvoiced fricatives, whispering. High ZCR + high energy = harsh, tense voice. Low ZCR = voiced, tonal speech.
- **VAD:** Binary gate for all other audio features — suppress features when VAD=0 to avoid silence contaminating training data.

---

## Summary counts

| Signal group | Values per frame |
|---|---|
| Face landmarks (norm + depth) | 478 × 3 = 1,434 floats |
| Face euler (pitch, yaw, roll) | 3 floats |
| rPPG global (G only; R=B=0) | 3 floats |
| rPPG regional (forehead, left_cheek, right_cheek, nose, chin) | 5 floats |
| Blendshapes | 52 floats |
| Hand landmarks norm (2 hands) | 2 × 21 × 3 = 126 floats |
| Hand landmarks world (2 hands) | 2 × 21 × 3 = 126 floats |
| Body landmarks norm (x,y,z,vis) | 33 × 4 = 132 floats |
| Body landmarks world | 33 × 3 = 99 floats |
| Log mel filterbank | 80 floats |
| MFCCs | 40 floats |
| Delta MFCCs | 40 floats |
| Delta-delta MFCCs | 40 floats |
| Pitch (F0, voiced, HNR) | 3 floats |
| Prosodic (jitter, shimmer) | 2 floats |
| Spectral shape | 5 floats |
| Formants + bandwidths | 5 floats |
| Legacy audio (energy, ZCR, VAD) | 3 floats |
| **Total** | **2,198 floats per frame** |

Plus 4 `uint8` of audio-quality metadata (`agc`, `ns`, `ec`, `trust` — see `CAPTURE-SPEC.md`), which describe how far the audio features above can be trusted rather than being signals themselves.

At 30 fps: ~65,940 derived affective values per second. Frame size: 10,240 bytes.
