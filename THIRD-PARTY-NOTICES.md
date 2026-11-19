# Third-party notices

`kodec.js` contains no third-party code and declares no npm dependencies. At runtime it downloads
the components below from their public hosts, at the exact versions listed, unless you configure
other URLs (`visionUrl`, `wasmUrl`, `faceModel`, `handModel`, `poseModel`, `transformersUrl`,
`wasmPaths`, `modelHost`, `sileroVad`). Each component is governed by its own licence.

| Component | Version | Licence | Downloaded from | Used for |
|---|---|---|---|---|
| `@mediapipe/tasks-vision` | 0.10.14 | Apache-2.0 | `cdn.jsdelivr.net` | Face, hand and pose landmark runtime (JavaScript and WASM) |
| MediaPipe Face Landmarker model (`face_landmarker.task`) | float16/1 | Apache-2.0 | `storage.googleapis.com/mediapipe-models` | Face landmarks and blendshapes |
| MediaPipe Hand Landmarker model (`hand_landmarker.task`) | float16/1 | Apache-2.0 | `storage.googleapis.com/mediapipe-models` | Hand landmarks (off by default) |
| MediaPipe Pose Landmarker model (`pose_landmarker_full.task`) | float16/1 | Apache-2.0 | `storage.googleapis.com/mediapipe-models` | Body pose (off by default) |
| `@huggingface/transformers` | 4.2.0 | Apache-2.0 | `cdn.jsdelivr.net` | Speech-recognition pipeline (transcription only) |
| `onnxruntime-web` | 1.26.0-dev.20260416-b7804b056c | MIT | `cdn.jsdelivr.net` | Inference runtime for the speech and voice-activity models |
| `onnx-community/whisper-base` | 27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c | Apache-2.0 | `huggingface.co` | Speech-recognition model weights (transcription only) |
| `@ricky0123/vad-web` (`silero_vad_v5.onnx`) | 0.0.30 | ISC (package); MIT (Silero VAD model) | `cdn.jsdelivr.net` | Voice-activity detection model (transcription only) |

The licence of each component is the one its publisher declares for that version: the npm
registry for the packages, the model card on Hugging Face for `onnx-community/whisper-base`
(derived from OpenAI Whisper), and the MediaPipe model cards for the `.task` files. The full licence
texts are distributed with each component at the URLs above.
