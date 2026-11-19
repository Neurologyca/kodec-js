# Kodec

[Read in English](README.md)

> **Sobre este repositorio y este paquete.** Esto es un **espejo de solo lectura** de
> `@neurologyca/kodec`: cada versión se publica aquí tal como sale en npm, y no se aceptan pull
> requests. Kodec se distribuye con una **licencia propietaria** (ver `LICENSE`): instalarlo y usarlo
> requiere una **cuenta de DevLab** de Neurologyca activa, en cualquier plan, o un acuerdo escrito con
> Neurologyca. **`kodec.js` es un artefacto generado** a partir de las fuentes de Neurologyca para su
> publicación; no lo edites. Para avisar de un problema, escribe a support@neurologyca.com; para
> problemas de seguridad, ver `SECURITY.md`.

Códec de señales afectivas para el navegador: captura cámara y micrófono, extrae en el propio
dispositivo landmarks faciales, blendshapes, pose de cabeza, una señal de pulso (rPPG) y
características acústicas, y te las entrega como **eventos**. Ni imágenes ni audio crudo salen de
Kodec.

```
npm install @neurologyca/kodec
```

Un solo módulo ES (`kodec.js`) con sus tipos (`kodec.d.ts`): sin paso de build y sin
dependencias. Kodec no envía nada a tu backend — tú decides qué agrupas y adónde lo mandas.

---

## Cómo se carga

**Con bundler** (Vite, webpack, Rollup, Next.js) el especificador resuelve solo:

```js
import { Kodec } from '@neurologyca/kodec';
```

`sideEffects: false` deja al bundler descartar lo que no uses: si sólo llamas a `capabilities()`, el
bundle puede quedarse en una fracción del fichero.

**Sin bundler**, directo en el navegador, basta **una** entrada en un import map:

```html
<script type="importmap">
{ "imports": { "@neurologyca/kodec": "/node_modules/@neurologyca/kodec/kodec.js" } }
</script>
<script type="module">
  import { Kodec, capabilities } from '@neurologyca/kodec';
</script>
```

`kodec.js` no tiene importaciones estáticas, así que no hace falta nada más en el mapa. El servidor
tiene que devolver `text/javascript` para el `.js`. Sin bundler y sin import map, el navegador falla
con `Failed to resolve module specifier "@neurologyca/kodec"`: no significa que haga falta un
bundler, sino que falta el mapa.

Sirve la página por `https://` (o `http://localhost`): la cámara no funciona en `file://`.

---

## Uso mínimo

```js
import { Kodec } from '@neurologyca/kodec';

const stream = await navigator.mediaDevices.getUserMedia({
  video: true,
  // Las tres en `false`: el control de ganancia aplana la intensidad, y la supresión de ruido y la
  // cancelación de eco contaminan jitter, shimmer y HNR. Kodec recibe la pista ya creada y no puede
  // reconfigurarla; sólo medirla y avisar. Ver CAPTURE-SPEC.md.
  audio: { autoGainControl: false, noiseSuppression: false, echoCancellation: false },
});

const kodec = new Kodec('', { skipWs: true });   // sin WebSocket: sólo eventos

kodec.addEventListener('landmarks', (e) => {
  // e.detail: { clientTsMs, landmarks: 478 × [x, y, z] ([] sin cara),
  //             blendshapes: 52 en orden de MediaPipe (`_neutral` en el 0) ([] sin cara), meta }
  // Guarda `meta` junto a lo que almacenes: declara cómo leer las coordenadas.
});

kodec.addEventListener('audio-quality', (e) => {
  // En iOS el navegador no permite apagar el control de ganancia: `trust` sale `false` aunque lo
  // hayas pedido. Condiciona a esto cualquier feature de intensidad absoluta.
  if (!e.detail.trust) console.warn('audio procesado por el navegador: no compares intensidades');
});

await kodec.start(stream);
```

La referencia completa —API, opciones, todos los eventos, la guía de integración y el formato binario
KPN— está en el [README de referencia](docs/README.es.md) ·
[EN](docs/README.md). El detalle de cada señal, en
[SIGNALS](docs/SIGNALS.es.md) · [EN](docs/SIGNALS.md).

### La carga: sin tope por defecto

**Por defecto la carga de los modelos no tiene tope**: `timeoutMs` vale `null`, y `stallMs` (20 s)
sólo avisa de una descarga atascada, no la termina. `start(stream, { signal, timeoutMs, stallMs })` y
`enableLocalTranscription({ …, signal, timeoutMs, stallMs })` la acotan, y el evento `load-stage`
dice en qué etapa va. Como punto de partida, 120 s para la cara, 600 s para la voz y 20 s de atasco;
⚠️ **no están validados en iOS**, y la voz sólo informa de bytes y de atasco por defecto
cuando Kodec la pre-descarga, lo que nunca ocurre en Safari/iOS (las condiciones, en la referencia). `Kodec.prepare()` carga los modelos antes de abrir la cámara, para que la
sesión los adopte, y `Kodec.cacheStatus()` dice qué hay ya descargado, sin red. Todo, en
[La carga](docs/README.es.md#la-carga-límites-etapas-y-preparar-por-adelantado) ·
[EN](docs/README.md#loading-limits-stages-and-preparing-ahead).

---

## Qué descarga en ejecución, y cómo autoalojarlo

`npm install` no trae nada de esto: Kodec lo descarga **la primera vez que lo necesita**, desde
terceros. Revísalo antes de desplegar tras una Content Security Policy o en una red cerrada.

| Cuándo | Origen | Qué | Para servirlo tú |
|---|---|---|---|
| Siempre, en `start()` | `cdn.jsdelivr.net` | `@mediapipe/tasks-vision@0.10.14` (módulo y `wasm/`) | `visionUrl`, `wasmUrl` |
| Siempre, en `start()` | `storage.googleapis.com` | `face_landmarker.task` | `faceModel` |
| Sólo con `models.hands` / `models.body` | `storage.googleapis.com` | `hand_landmarker.task` · `pose_landmarker_full.task` | `handModel`, `poseModel` |
| Sólo al transcribir | `cdn.jsdelivr.net` | `@huggingface/transformers@4.2.0` y `onnxruntime-web` | `transformers` (inyectado), `transformersUrl`, `wasmPaths` |
| Sólo al transcribir | `huggingface.co` | los pesos del modelo de voz (~145 MB) | `modelHost` |
| Sólo con `sileroVad` | `cdn.jsdelivr.net` | el modelo Silero VAD | `sileroVad: { url }` |

Los modelos y los pesos son ficheros estáticos: copiarlos a tu dominio y pasar la opción basta. La
política CSP necesaria (incluido `blob:` en `script-src`, sin el cual el audio no arranca) está en
[MinSpecs](docs/MinSpecs.md).

No añadas `@huggingface/transformers` ni `@mediapipe/tasks-vision` a tu `package.json` salvo que los
uses tú: Kodec no lee el paquete instalado. Si transcribes y no quieres el CDN, sirve tú la
librería y pasa su URL con `enableLocalTranscription({ transformersUrl })`. Inyectar el
módulo con `{ transformers }` sin `transformersUrl` funciona, pero saca la inferencia del Worker: corre
en el hilo principal y, en WASM, para el vídeo mientras dura.

⚠️ **Si alojas onnxruntime con un `wasmPaths` de texto, sirve bajo ese prefijo la versión que usa
Kodec:** `ort-wasm-simd-threaded.jspi.{mjs,wasm}` para WebGPU con JSPI y
`ort-wasm-simd-threaded.{mjs,wasm}` para WASM y en Safari e iOS. Kodec convierte el prefijo en esa
pareja, y si falta uno de los dos la carga falla con `code: 'stt-runtime-missing'` y el nombre del
fichero; alojar sólo la pareja `.asyncify` no basta.

---

## Navegadores

| Navegador | Estado |
|---|---|
| Chrome / Edge 94+ (escritorio y Android) | soportado |
| Safari 16.4+ / iOS 16.4+ | soportado. En iOS no se puede apagar el control de ganancia del micrófono: las features de intensidad de audio salen degradadas, y `trust` lo declara |
| Firefox | **sin probar**. La ruta de captura `requestVideoFrameCallback` existe desde Firefox 132, pero nadie ha ejecutado Kodec allí |

Kodec elige la ruta de captura en `start()` (`MediaStreamTrackProcessor` donde exista,
`requestVideoFrameCallback` si no); si no hay ninguna, `start()` rechaza nombrando las dos.

---

## Qué esperar en cada dispositivo

> ⚠️ **Orientativo, no es una garantía.** Fotogramas por segundo del códec entero con cámara real,
> sólo con la cara (la configuración por defecto), 640×480, delegado GPU, por clase de dispositivo.
> Cada cifra es la mediana del intervalo entre fotogramas de una tanda de ~40 s o la media de 10 s
> tras el calentamiento. La variación dentro de un mismo aparato es grande —temperatura, carga,
> luz— y un aparato puede quedar muy fuera de su clase, así que lee el rango, no un extremo. Kodec
> limita a 30 fps.

| Clase de dispositivo | fps, sólo cara |
|---|---|
| Portátil reciente con GPU integrada (Chrome/Edge) | 29 – 30 |
| Teléfono reciente con iOS (Safari) | 26 – 30 |
| Android reciente de gama media-alta (Chrome) | 24 – 28 |
| Android antiguo o de gama media (Chrome) | 8 – 22 |

⚠️ El extremo bajo de la última clase está en el suelo del pulso (~8 fps, ver abajo), y un teléfono
concreto de una clase rápida puede ir muy por debajo de ella —un teléfono reciente con iOS ha dado
menos de 7 fps, por una causa aún desconocida—. No supongas la clase: lee la tasa (abajo).

Encender manos y cuerpo cuesta mucho en móvil:

| Clase de dispositivo | cara + manos | los tres |
|---|---|---|
| Android reciente de gama media-alta | 15 – 18 | 10 – 11 |
| Android antiguo o de gama media | 5 – 9 | 0 – 7,6 (puede llegar a 0 fps, sin detectar la cara) |

Por eso vienen apagados por defecto: `new Kodec('', { skipWs: true, models: { hands: true, body: true } })`
los enciende.

Una señal de pulso útil necesita del orden de 8 fps sostenidos; por debajo, la cara, la expresión,
la pose y el audio siguen siendo válidos. **No lo deduzcas del modelo de teléfono: léelo en
ejecución** con `kodec.captureQuality` (fps medidos, delegado, fotogramas descartados) o el evento
`capture-quality`.

---

## Transcripción de voz (opcional)

`enableLocalTranscription()` transcribe **en el dispositivo**; sólo sale texto, y sólo si tú lo
envías. Antes de descargar el modelo, Kodec comprueba si el aparato puede transcribir sin degradar el
vídeo, y si no puede, se niega (`transcription-refused`): el vídeo es el servicio garantizado.

El idioma se toma de la página (`<html lang>`, y si no `navigator.language`). Fíjalo con `language`
cuando lo sepas; fijar uno equivocado es peor que no fijarlo.

---

## Cuando algo falla

| Síntoma | Qué mirar |
|---|---|
| Nunca llega `status: 'ready'` | Una CSP bloquea una descarga. Ver *Content Security Policy* en [MinSpecs](docs/MinSpecs.md) |
| Todas las features de audio a cero | Falta `blob:` en `script-src`: el `AudioWorklet` no arranca |
| `start()` rechaza nombrando dos APIs | El navegador no tiene ninguna ruta de captura por fotograma |
| `error` con `code: 'mediapipe-gpu-unavailable'` | Se cayó a CPU. Funciona, pero los landmarks no son idénticos bit a bit entre delegados: no mezcles sesiones de los dos al entrenar |
| Evento `frame-dropped` | MediaPipe rechazó un fotograma. Suelto no es grave; sostenido, el dispositivo no da abasto |
| `error` con `code: 'capture-stalled'` | Dejaron de llegar fotogramas (en iOS: llamada entrante, bloqueo, cambio de app) |
| `trust` en `false` | No consta que el procesado de audio del navegador esté apagado. En iOS es lo normal |
| `start()` o `enableLocalTranscription()` no terminan | Sin `timeoutMs` la carga no tiene tope. Pásale uno y escucha `load-stage`: dice qué etapa se quedó `stalled` |

---

## Documentación incluida en el paquete

| Documento | Contenido |
|---|---|
| [README](docs/README.md) · [ES](docs/README.es.md) | Referencia completa: API, eventos, guía de integración, formato KPN |
| [SIGNALS](docs/SIGNALS.md) · [ES](docs/SIGNALS.es.md) | Cada señal: índices de landmarks, Action Units, desplazamientos en la trama |
| [MinSpecs](docs/MinSpecs.md) | Requisitos del cliente: navegador, hardware, red, CSP |
| [CAPTURE-SPEC](docs/CAPTURE-SPEC.es.md) · [EN](docs/CAPTURE-SPEC.md) | Cómo capturar el audio y por qué |
| [Privacidad y datos](docs/PRIVACY.es.md) · [EN](docs/PRIVACY.md) | Qué sale del dispositivo y qué no |
| [CHANGELOG](CHANGELOG.md) | Cambios por versión (en inglés) |

---

Licencia: propietaria. Su uso requiere un acuerdo por escrito con Neurologyca; ver [`LICENSE`](LICENSE).
