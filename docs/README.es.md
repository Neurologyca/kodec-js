# Kodec

Códec de señales afectivas nativo del navegador. Captura la cámara y el micrófono, detecta la
malla facial —y, si las activas, manos y pose corporal— y extrae un conjunto completo de
características acústicas del micrófono mediante un pipeline DSP `AudioWorklet` integrado. Todo
eso sale como **eventos** (`landmarks`, `packet`, `transcript`); agruparlos en lotes y mandarlos a
un motor de análisis es tarea del integrador, no de Kodec. Ninguna imagen ni audio en bruto
abandona el dispositivo — solo características derivadas.

> Kodec sigue empaquetando las mismas señales en una trama binaria de tamaño fijo (formato KPN,
> 10.240 bytes) pensada para viajar por WebSocket. **Ese transporte es opcional** — ver
> [Formato del frame binario KPN](#formato-del-frame-binario-kpn) más abajo, y la
> [Guía de integración](#guía-de-integración) para el camino por eventos que usan casi todas las integraciones.

> El registro de cambios del paquete (`CHANGELOG.md`) está en inglés, como la API pública: es un único
> documento para todos los integradores y así no hay dos versiones que puedan divergir.

---

## Cómo se carga

Dos rutas, las dos de primera clase: `kodec.js` es **un único fichero ESM sin build step**.

**Con bundler** (Vite, webpack, Rollup) — el especificador desnudo resuelve solo:

```js
import { Kodec } from '@neurologyca/kodec';
```

✅ **Funciona con Vite y TypeScript 5.9+**, instalado desde el tarball en un proyecto vacío: el
`build` pasa, la página arranca, y `tsc --noEmit --strict` está limpio con `moduleResolution` en
`bundler`, `node16` y `nodenext`.

🔴 **Con webpack (también la build de Next.js) hace falta la 4.2.2 o posterior.** Hasta la 4.2.1 el `import()`
dinámico que carga MediaPipe no llevaba `/* webpackIgnore: true */`, y webpack lo sustituía por un
contexto de módulos vacío: el `build` pasa con un warning `Critical dependency: the request of a
dependency is an expression`, y `init()` revienta **en ejecución**, antes de abrir la cámara, con
`Cannot find module 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@…/vision_bundle.mjs'`.
Reproducido con webpack 5.112.2; Turbopack no se ha probado.

⚠️ Y el bundle se queda en una fracción del fichero: `sideEffects: false` permite descartar lo
que no uses. Si sólo llamas a `capabilities()`, no te llevas el códec entero.

**Sin bundler**, directo en el navegador — un import map y nada más:

```html
<script type="importmap">
{ "imports": { "@neurologyca/kodec": "/node_modules/@neurologyca/kodec/kodec.js" } }
</script>
<script type="module">
  import { Kodec, capabilities } from '@neurologyca/kodec';
</script>
```

El servidor tiene que devolver `text/javascript` para el `.js`. **Sin bundler y sin import map el
especificador desnudo no resuelve**: el navegador falla con `Failed to resolve module specifier
"@neurologyca/kodec"`, y de ahí es fácil concluir que hace falta un bundler. No hace falta.

🔴 **Esta segunda ruta es la que hace valioso el diseño de Kodec:** un solo fichero, sin build step.
Además evita entrar en el terreno del especificador estático de transformers.js, que puede romper el
build de un integrador que no tenga la librería instalada.

**Una sola entrada en el mapa es suficiente.** `kodec.js` no tiene ni una importación estática: MediaPipe,
transformers.js y onnxruntime se cargan con `import()` dinámico y **URL completa**, así que no pasan por
el mapa. Si quieres servirlos desde tu propio origen, eso son las opciones `visionUrl`,
`transformersUrl`, `modelHost` y `wasmPaths`, no el import map.

**Integridad de los modelos.** Las descargas por defecto están fijadas y verificadas: el modelo de voz
se pide en una revisión fija, y los `.task` de MediaPipe y los pesos de voz que baja la pre-descarga
se comprueban contra un SHA-384 que viaja en `kodec.js` (`MODEL_INTEGRITY`). Un fichero que no cuadra
se rechaza con `reason: 'integrity'` y no se carga por ningún otro camino. **Si alojas tú los modelos,
los verificas tú**: un `faceModel`, `handModel`, `poseModel` o `modelHost` propios se descargan sin esa
comprobación. Donde la pre-descarga no corre (Safari e iOS, un módulo `transformers` inyectado, un
navegador sin Cache API o sin sitio para los pesos), transformers.js los descarga sin esa comprobación;
un fichero que ya está en la caché del navegador no se vuelve a comprobar, y el modelo de actividad de voz
no se comprueba nunca.

## Configuración (paquete instalado)

`kodec.js` es un módulo ES autocontenido — sin paso de compilación, sin dependencias propias.

```js
import { Kodec } from '@neurologyca/kodec';

const stream = await navigator.mediaDevices.getUserMedia({
  video: true,
  // 🔴 Las tres en `false`, y no es opcional. El AGC aplana la dinámica y destruye la señal de
  // intensidad y arousal; NS y EC contaminan jitter, shimmer y HNR (el supresor atenúa por banda y
  // por frame según la energía, que es justo lo que shimmer mide). Kodec recibe la pista YA creada
  // y **no puede reconfigurarla** — sólo medirla y avisar. Ver CAPTURE-SPEC.md, «Regla dura: AGC / NS / EC en `false`».
  audio: { autoGainControl: false, noiseSuppression: false, echoCancellation: false },
});
const kodec  = new Kodec('', { skipWs: true });   // sin WebSocket: el camino de hoy

kodec.addEventListener('status', e => console.log(e.detail));
// 'loading' | 'ready' | 'connected' | 'reconnecting' | 'ws-error' | 'stalled' | 'stopped'

kodec.addEventListener('landmarks', e => { /* ver Eventos más abajo — esto es lo que envías a tu backend */ });
kodec.addEventListener('packet',    e => { /* metadatos por fotograma, sobre todo para previsualizar en local */ });
// Y comprueba qué conseguiste DE VERDAD, porque pedirlo no es tenerlo: en iOS la constraint de AGC
// no está implementada, así que `trust` vale false aunque la hayas pedido. Cualquier feature de
// intensidad absoluta (`energy`, `shimmer`, y el arousal que sale de ellas) se gatea con esto.
kodec.addEventListener('audio-quality', e => {
  if (!e.detail.trust) console.warn('audio procesado por el navegador: no compares intensidades');
});

await kodec.start(stream);
// 30 fps es el TECHO, no una promesa: la tasa real depende del dispositivo y de los modelos
// activados (rangos por dispositivo en MinSpecs.md). Consulta `kodec.delegate` y
// `kodec.captureQuality.fps` si la tasa te importa.
```

El constructor sigue aceptando una URL de WebSocket como primer argumento (`new Kodec('wss://...',
{ skipWs: false })`; desde la 5.0.0 `skipWs` vale `true` por defecto, así que la URL sola no abre nada) — es el transporte documentado en
[Formato del frame binario KPN](#formato-del-frame-binario-kpn) más abajo, y ningún backend viaja
en el paquete para escucharlo. La integración por eventos construye Kodec exactamente así.

Rangos de fps esperables por clase de dispositivo, con cámara en vivo: [What to expect on each
device](MinSpecs.md#what-to-expect-on-each-device) (en inglés).

**Requisitos:** Chrome/Edge 94+ o Safari 16.4+ / iOS 16.4+ (la captura usa `MediaStreamTrackProcessor` donde exista, si no `requestVideoFrameCallback`). Debe servirse desde un contexto seguro —`https://`, o `http://localhost`—: en `http://` normal fuera de localhost la API de cámara no existe, y `start()`/`startOffline()` necesitan `crypto.randomUUID()` salvo que pases un `sessionId`. El navegador bloquea la cámara en `file://`.

### API

| Método | Descripción |
|--------|-------------|
| `new Kodec(endpoint, opts?)` | `endpoint` — URL del WebSocket (`ws://` o `wss://`), o `''` con `options.skipWs: true` para el camino de hoy, sin WebSocket. Ver [Opciones](#opciones) |
| `kodec.start(stream, limits?)` | Carga MediaPipe, abre el WebSocket (salvo `skipWs`) y empieza a emitir eventos. Devuelve una promesa. `limits` acota la carga de los modelos — ver [La carga](#la-carga-límites-etapas-y-preparar-por-adelantado) |
| `Kodec.prepare(opts?)` | Carga los modelos de la cara y de la voz **antes** de cualquier sesión o cámara, para que una instancia los adopte. Ver [`Kodec.prepare()`](#kodecprepare--cargar-antes-de-la-sesión) |
| `Kodec.cacheStatus(opts?)` | Qué guarda ya la caché del navegador de lo que descargaría la transcripción. Sin red |
| `kodec.stop()` | Detiene la captura, cierra el contexto de audio y cierra el WebSocket correctamente si hay uno abierto. |
| `capabilities()` | Qué puede este dispositivo, **antes de descargar nada**: ruta de captura, si se puede transcribir y por qué no, qué modelo se bajaría y cuánto pesa. Pregúntalo antes de pintar un botón de transcripción. |
| `kodec.enableLocalTranscription(opts?)` | Transcribe en el dispositivo; solo sale texto del navegador. Llamar **únicamente tras consentimiento explícito** — transcribir voz es tratar datos personales. **Devuelve `false` donde transcribir costaría el vídeo** (ver abajo) — no descarga nada y la captura no se toca. |
| `kodec.disableLocalTranscription()` | Detiene la transcripción y suelta el modelo. |
| `kodec.pauseLocalTranscription()` · `resumeLocalTranscription()` | Gatea la transcripción **sin recargar el modelo**. En pausa el audio se descarta, no se acumula. Recargar cuesta entre 2 y 18 s, así que `disable`/`enable` no sirve de gate. |
| `kodec.flushLocalTranscription({timeoutMs})` | Transcribe la cola pendiente, con límite. Whisper trabaja por ventanas: al parar, los últimos segundos están capturados pero sin transcribir. |
| `kodec.takeTranscriptDelta()` | Lo transcrito desde la última llamada, y lo retira. Tiempos en **epoch ms**. |
| `kodec.sessionSpeech()` | Todo lo transcrito en la sesión, acumulado, y **no** lo vacía. Es el par de `takeTranscriptDelta()`: el delta sirve para los envíos incrementales —si tu backend concatena, reenviar el acumulado lo duplicaría— y esto, para el cierre de la sesión. Llámalo tras `flushLocalTranscription()`. Sobrevive a `stop()`, así que puedes cerrar primero y pedirlo después. 🔴 Los tiempos vienen como `startMsEpoch`/`endMsEpoch`, nombrados como epoch a propósito: Kodec no los convierte a la línea de tiempo de los fotogramas (restas tu propio desfase una vez, o se corregiría dos veces). |
| `kodec.toFrameTime(ts)` | Sitúa el timestamp de cualquier evento del DOM en la escala del campo `t` de las tramas (segundos epoch). |
| `kodec.audioQuality` · `kodec.vadStats` · `kodec.timeBase` | Diagnóstico: estado del procesado de audio, qué ve el detector de voz, y los relojes de la sesión. |
| `kodec.delegate` | Dónde corrió MediaPipe realmente — `'GPU'`, `'CPU'`, o `null` antes de `start()`. Conviene registrarlo: ver [Opciones](#opciones). |

### El vídeo está garantizado; la transcripción es condicional

**La captura es el servicio garantizado. La transcripción no, y Kodec lo decide por ti.**

El motivo es lo que cuesta la inferencia. La inferencia corre por defecto en un Worker dedicado,
pero donde el Worker no puede arrancar (`transcriptionStats.usesWorker: false`) corre en el hilo
principal y **lo bloquea mientras dura**, así que el vídeo no se ralentiza — **se detiene**. En
WebGPU la inferencia es corta y el bloqueo es invisible. En WASM son unos **5–18 s por
intervención** en teléfonos, según el aparato y lo caliente que esté (es térmico), y un hueco así
destruye la ventana de 10 segundos que necesita la frecuencia cardíaca. Dentro del Worker, WASM no
congela el vídeo, pero el texto llega tarde y cargar los pesos puede agotar la memoria de la pestaña
(ver
[`allowWasmWorker`](#allowwasmworker--transcribir-donde-la-puerta-se-niega-sin-perder-las-redes)), y
por eso la puerta sigue exigiendo WebGPU por defecto. Ojo con la tasa media: puede seguir cerca de
30 fps durante una congelación de varios segundos.

Así que un dispositivo que no puede con las dos cosas **hace vídeo**, que es lo que sí puede:

```js
const cap = await capabilities();
if (cap.transcription.possible) muestraBotonDeTranscripcion();
else console.log('aquí no se transcribe:', cap.transcription.blocker, cap.transcription.why);

// O llámala directamente — se niega sin romper nada y dice por qué. Suscríbete ANTES de llamar: el
// evento se emite antes de que la promesa resuelva, así que un oyente añadido tras el `await` no lo oye.
kodec.addEventListener('transcription-refused', (e) => console.log(e.detail.reason));
await kodec.start(stream);              // transcribir exige una sesión en marcha con pista de audio
const activa = await kodec.enableLocalTranscription({ language: 'es' });
```

`enableLocalTranscription()` **resuelve `false`** cuando la puerta se niega, y **rechaza** cuando no hay
nada que transcribir: Kodec no está en marcha, el stream no tiene pista de audio, o el audio no ha
arrancado (o falló al arrancar — el evento `error` dice cuál).

⚠️ **Inyectar la librería con `{ transformers }` saca la inferencia del Worker.** Un módulo vivo no
cruza `postMessage`, así que con `transformers` y sin `transformersUrl` Kodec no intenta el Worker: la
inferencia corre en el hilo principal y, en WASM, para el vídeo mientras dura
(`transcriptionStats.usesWorker` sale `false`, y la consola dice por qué). Para conservar el Worker
sirviendo tú la librería, pasa `transformersUrl` —la URL de tu copia de `@huggingface/transformers`—, con o
sin `transformers`. Las URLs relativas de estas opciones se resuelven contra la página.

#### Opciones de `enableLocalTranscription()`

Todas son opcionales; los tipos de `kodec.d.ts` (`LocalTranscriptionOptions`) llevan los motivos
medidos de cada valor por defecto.

| Opción | Por defecto | Qué hace |
|---|---|---|
| `language` | el idioma de la página (`<html lang>`, después `navigator.language`) | Idioma que se fija. `null` autodetecta (y avisa): con intervenciones cortas Whisper tiende entonces a contestar en inglés, traducido. Fijar un idioma equivocado cuesta 5–6× y provoca bucles de repetición |
| `model` · `dtype` | elegidos para el dispositivo | Modelo de voz y cuantización. Con un `model` explícito en WASM, pasa también `dtype`, o la puerta se niega con `dtype-required` |
| `allowWasmWorker` | `false` | Transcribe donde no hay WebGPU utilizable, saltándose sólo esa comprobación — la escalera de memoria y el veto por coste medido siguen. Lee sus riesgos antes de activarlo |
| `device` | `null` (detectado) | Fuerza `'webgpu'` o `'wasm'`. ⚠️ `'wasm'` se salta también el veto por coste medido; usa `allowWasmWorker` |
| `transformers` · `transformersUrl` | CDN | Inyecta la librería, o di de dónde cargarla. Inyectada sin `transformersUrl` no hay Worker (ver arriba). Las URLs relativas se resuelven contra la página |
| `modelHost` | Hugging Face hub | De dónde vienen los pesos (~145 MB). Las URLs relativas se resuelven contra la página |
| `wasmPaths` | CDN | De dónde viene onnxruntime-web: un prefijo o `{ wasm, mjs }`. Las URLs relativas se resuelven contra la página |
| `vad` | `{}` | Ajuste del VAD de intervenciones, incluido `minVoicedRatio` (0,30). Ponlo a 0 si la gente susurra |
| `minAvgLogprob` | `-1.0` | Descarta el texto por debajo de esta confianza. `null` mide sin descartar |
| `repetitionLoop` | `true` | Descarta los bucles de repetición. `false` lo apaga; `{ minTokens }` sube el listón |
| `sileroVad` | `false` | Silero VAD como filtro por intervención: `true`, `'measure'` o `{ url, threshold, minRatio }` |
| `diarization` | `false` | Quién habló cuándo, en el dispositivo: `true` o `{ threshold, maxSpeakers }` |
| `progress` | `false` | Emite `model-progress` mientras cargan los pesos. Antes, envía `Content-Length` desde tu `modelHost` |
| `proxy` | `false` | El worker proxy del propio onnxruntime. No funciona con transformers.js 4.2.0; el que corre es el Worker de Kodec |
| `signal` · `timeoutMs` · `stallMs` | ninguno · ninguno · 20 s | Acotan la carga: la abortan, la terminan (resuelve `false`) o la marcan `stalled`. Ver [La carga](#la-carga-límites-etapas-y-preparar-por-adelantado) |

`blocker` es `'no-webgpu'`, `'ladder-exhausted'`, `'video-cost-veto'`, `'no-memory-to-learn'`,
`'no-secure-context'`, `'no-capture-route'` o `'dtype-required'`. Pasar `device: 'wasm'`
explícitamente sigue funcionando —quien lo fija está haciendo algo a propósito— y avisa con el coste
medido.

`'ladder-exhausted'` significa que cargar el modelo de voz mató la pestaña en este dispositivo y este
origen, y dura entre sesiones. **Una muerte registrada por Kodec 5.0.0 puede ser falsa**: en esa versión,
leer el estado aprendido mientras el modelo de voz cargaba (`learnedState()`, `capabilities()`,
`canTranscribe()`, `safeConfiguration()` o `start()` en otra instancia) registraba como muerte la carga todavía en curso.
5.0.1 lo corrige, pero lo que 5.0.0 ya registró sigue ahí hasta que se llame a `forgetMemoryLimit()`.
Llámala sólo tras una acción explícita de la persona —nunca al arrancar ni en un reintento automático—:
borra el registro entero, incluidos el veto de coste de vídeo y los peores casos, y en un dispositivo cuya
pestaña de verdad muere cargando el modelo, el siguiente intento la vuelve a matar una vez. Límite
conocido: una pestaña duplicada, una ventana abierta con `opener` y un iframe del mismo origen comparten
la identidad de la pestaña, así que leer el estado en una mientras otra carga todavía puede registrar una
muerte falsa.

**Nada está hardcodeado por dispositivo, y ningún veredicto se cachea por marca ni por GPU.** Dos
ejemplos de por qué importa: las GPU Samsung Xclipse no dan adaptador de WebGPU hoy sólo porque Chrome
no las ha cualificado todavía — el código que las permite ya está en el `main` de Chromium, y la
puerta que decide se recalcula en cada sesión, así que esos teléfonos ganarán la transcripción al
actualizar el navegador sin que aquí cambie nada. Y donde una configuración mató la pestaña, Kodec
recuerda *esa configuración en ese
dispositivo* y baja un escalón, con lo aprendido caducando al cambiar la versión mayor del navegador.

`transcription-cost` se emite tras cada inferencia con lo que ha costado al vídeo, viable o no.

### Opciones

`new Kodec(endpoint, options)` acepta:

| Opción | Por defecto | Descripción |
|--------|-------------|-------------|
| `delegate` | `'auto'` | Dónde corre MediaPipe: `'auto'`, `'GPU'`, `'CPU'`. **Esto fija tu tasa de fotogramas** — ver abajo |
| `models` | `{ hands: false, body: false }` | Qué modelos se cargan. La cara siempre. **Léelo antes de dar por hecho que recibes manos o cuerpo** — ver abajo |
| `capture` | `'auto'` | Ruta de captura por fotograma: `'auto'`, `'mstp'`, `'rvfc'`. Forzar `'rvfc'` en un Chromium de escritorio ejercita el camino de Safari |
| `fps` | `30` | Cota SUPERIOR del ritmo de proceso. Los fotogramas que llegan más rápido se descartan; **nada garantiza que se alcance** |
| `sessionId` | generado | UUID compartido con tu propio sistema. Se rechaza si no tiene forma de UUID, para que no puedan colarse datos personales por aquí |
| `token` | `null` | Token de sesión firmado, que viaja como `?token=` en el handshake del WebSocket (sólo camino WebSocket) |
| `skipWs` | `true` (desde la 5.0.0) | Omite el WebSocket por completo. **`true` es el camino habitual**; pasa `false` con un endpoint para abrir el socket — Kodec emite eventos en su lugar y no manda nada por red |
| `visionUrl` · `wasmUrl` · `faceModel` · `handModel` · `poseModel` | CDN | Servir MediaPipe y sus pesos desde tu propio origen |
| `prepared` | `null` | Lo que devolvió `Kodec.prepare()`: `start()` y `enableLocalTranscription()` adoptan sus modelos en vez de cargarlos |

**Sobre `models`.** Kodec carga tres modelos de MediaPipe: cara, manos y cuerpo. **Desde la 2.0.0
sólo se carga la cara por defecto.**

No es un ajuste de rendimiento: corrige una señal rota. Con los tres modelos, el códec entero en
un Android antiguo o de gama media va de **0 a 7,6 fps** (puede llegar a 0 fps sin detectar la cara), y
con cara y manos de **5 a 9** — la mayoría por debajo de los ~8 fps que necesita una estimación de
pulso. Los rangos esperables por clase de dispositivo están en
[MinSpecs](MinSpecs.md#what-to-expect-on-each-device). Apagar el cuerpo ahorra además una descarga de
~29 MB.

```js
new Kodec('', { skipWs: true, models: { hands: true, body: true } })   // todo, como antes de la 2.0.0
```

**Si apagas un modelo, sus bloques en la trama van a cero — y la trama lo declara.** Los bytes
8.840–8.842 llevan un tri-estado por modelo (`0=desconocido, 1=apagado, 2=activo`), de modo que
`hands: 'on'` con cero manos significa «miré y no había» y `hands: 'off'` significa «no miré».
Nunca deduzcas «no hay nadie delante de la cámara» de `body_detected == 0` sin mirar antes
`models.body`.

**Sobre `delegate`.** Orientativo, en un portátil con GPU integrada a 640×480, con los tres modelos
detectando en el 100 % de los fotogramas:

| Delegado | ms/fotograma | fps |
|---|---|---|
| CPU | 137,4 | 7,2 |
| **GPU** | **36,7** | **26,9** |

`'auto'` usa la GPU y cae a CPU solo si los modelos no se pueden crear, emitiendo un `error` con
código `mediapipe-gpu-unavailable`. **Fijar un valor desactiva esa caída**: `start()` falla en su
lugar, porque quien lo fija está diagnosticando algo y necesita ver el fallo. Consulta
`kodec.delegate` para saber cuál le tocó a una sesión: con los tres modelos, una que
haya caído a CPU corre a aproximadamente un cuarto de la tasa, y eso no se nota de ninguna otra forma;
con la configuración por defecto, sólo la cara, la diferencia es mucho menor y no está establecida
(ver MinSpecs).

### Eventos

| Evento | `e.detail` | Descripción |
|--------|------------|-------------|
| `status` | `string` | Cambios de estado del códec: `loading`, `ready`, `stopped` |
| `packet` | `object` | Metadatos por frame emitidos localmente |
| `landmarks` | `object` | Landmarks faciales, blendshapes y el bloque `meta` — ver abajo. Es lo que el integrador agrupa en lotes para su propio backend — ver la [Guía de integración](#guía-de-integración) |
| `delegate` | `string` | Qué delegado de MediaPipe le tocó a la sesión. Se emite una vez, al cargar los modelos |
| `error` | `object` | `{ code, message }`. Códigos: `capture-failed`, `capture-stalled`, `video-play-failed`, `kpn-pack-drift`, `transcribe-failed`, `mediapipe-gpu-unavailable`, `no-video-track`, `no-audio-track`, `audio-suspended`, `audio-start-failed`, `track-ended` |
| `audio-quality` | `object` | Estado de AGC / supresión de ruido / cancelación de eco, y si se puede confiar en las características de intensidad |
| `transcript` | `object` | Un enunciado transcrito, con tiempos en epoch ms. Solo con la transcripción local activa |
| `response` | `unknown` | Lo que devuelva un backend por WebSocket, parseado como JSON. **Sólo camino WS** — con `skipWs: true` (el default de hoy) nunca se dispara |

Los códigos de `error` menos evidentes:

- `no-video-track` — el stream no trae pista de vídeo: `start()` rechaza.
- `no-audio-track` — el stream no trae pista de audio; la sesión sigue sólo con vídeo, y todas
  las características de audio de la trama saldrán a cero.
- `audio-suspended` — el `AudioContext` no arrancó dentro del plazo (típico de iOS fuera de un
  gesto del usuario).
- `audio-start-failed` — el arranque del audio lanzó una excepción; la sesión sigue sólo con vídeo.
- `track-ended` — una pista terminó (dispositivo desconectado); `e.detail` trae `kind: 'video' | 'audio'`.
  También cuando `start()` recibe una pista de vídeo que ya había terminado (un stream parado o
  reutilizado): entonces `start()` además rechaza, y el remedio es un stream nuevo.

### El evento `landmarks`

Separado de `packet` porque es voluminoso y la mayoría de consumidores no lo necesita en cada
fotograma.

```js
kodec.addEventListener('landmarks', (e) => {
  const { clientTsMs, landmarks, blendshapes, meta } = e.detail;
});
```

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `clientTsMs` | `number` | Epoch ms del fotograma del que salieron |
| `landmarks` | `[x, y, z][]` | 478 landmarks faciales cuando se detecta una cara; `[]` (y `blendshapes: []`) cuando no — nunca otro número. **Lee [Cómo leer `z`](#️-cómo-leer-z--equivocarse-aquí-sale-caro) antes de dárselos a un modelo** |
| `blendshapes` | `number[]` | Los 52 coeficientes en el orden de MediaPipe (`_neutral` en el 0, sin `tongueOut` — no es el orden de ARKit; ver SIGNALS.es.md §2) |
| `faceLuma` | `object \| null` | `{ median, gamma, corrected }` — la mediana de la luma (BT.601, 0–255) del recorte de la cara, sin corregir; la gamma que pediría; si este fotograma se corrigió. **`null` significa sin lectura** (sin cara en el fotograma anterior), nunca «oscuro». Se mide en el recuadro de la cara del fotograma anterior, así que el primer fotograma tras aparecer la cara es `null` y el primero tras irse no. Dónde empieza «demasiado oscuro» lo decides tú (5.1.0) |
| `meta` | `object` | Cómo interpretar lo anterior — abajo |

**Campos de `meta`.** Este bloque existe para que un desajuste entre cómo se extrajeron las
características y cómo se entrenó un modelo sea **detectable en vez de silencioso**:

| Campo | Ejemplo | Por qué está aquí |
|-------|---------|-------------------|
| `space` | `'frame'` | `x`,`y` son fracciones del fotograma |
| `z` | `'mediapipe_width'` | `z` va en unidades de ancho de imagen, **no** en [0, 1] |
| `image_width` · `image_height` | `640` · `480` | Sin la relación de aspecto no se puede reconstruir el espacio relativo al bbox, y `z` sale comprimido por H/W |
| `mode` | `'VIDEO'` | `runningMode` del FaceLandmarker |
| `thresholds` | `[0.3, 0.3, 0.3]` | Detección / presencia / seguimiento. Son 0.3 para casar con cómo se entrenaron los modelos |
| `delegate` | `'GPU'` | **Dónde corrió el modelo.** Los `.task` son float16; el delegado CPU los ejecuta en FP32 y el de GPU en FP16, con preprocesado de imagen distinto, así que los landmarks **no** son idénticos bit a bit entre ambos. Extraer características con un delegado y servirlas con el otro es un desajuste entrenamiento/servicio |
| `wire` | `1` | Versión de este bloque, no de la trama KPN |
| `extractor` | `'kodec'` | Quién produjo las características |
| `capture` | `'mstp'` | De dónde salió el fotograma: `'mstp'` / `'rvfc'` desde una cámara en vivo, `'offline'` desde un fichero grabado (4.2.0) |
| `client_ts_ms` | `1730000000000` | Copia de `clientTsMs`: **cambia en cada fotograma**, así que guarda `meta` por fotograma, no una vez por sesión |

Añadir claves aquí es compatible hacia atrás: lo que no las lea no se entera. Si guardas
características para entrenar, **guarda este bloque junto a ellas**.

**Campos de `packet`:**

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `session` | `string` | UUID de la sesión (generado en `start()`) |
| `seq` | `number` | Número de secuencia del frame |
| `t` | `number` | Marca de tiempo Unix (segundos) |
| `face.detected` | `boolean` | Cara detectada en este frame |
| `face.pose` | `object \| null` | `{ pitch, yaw, roll }` en radianes |
| `face.luma` | `object \| null` | El mismo valor que `faceLuma` del evento `landmarks` (5.1.0) |
| `rppg` | `object` | `{ r, g, b }` — señal cardíaca del canal verde; R y B valen siempre 0 |
| `rppg_regions` | `object` | `{ forehead, left_cheek, right_cheek, nose, chin }` — la misma señal del canal verde por región de la cara |
| `gamma` | `object` | `{ applied, val }` — si se aplicó la corrección γ y el valor de γ usado |
| `audio` | `object` | Características acústicas escalares clave (ver abajo) |
| `hands` | `number` | Número de manos detectadas (0–2) |
| `body` | `boolean` | Pose corporal detectada en este frame |
| `models` | `object` | `{ face, hands, body }` — qué modelos corrieron, para que `hands: 0` con las manos apagadas se lea como «no miré» |

**Campos de `audio` en el evento packet (solo escalares — los arrays completos van en el frame binario):**

| Campo | Descripción |
|-------|-------------|
| `energy` | Amplitud RMS |
| `zcr` | Tasa de cruces por cero |
| `vad` | Actividad de voz (booleano) |
| `f0` | Frecuencia fundamental en Hz (0 si no hay sonoridad) |
| `voiced` | Indicador de sonoridad (booleano) |
| `hnr` | Relación armónicos-ruido en dB |
| `centroid` | Centroide espectral en Hz |
| `rolloff` | Rolloff espectral (85%) en Hz |
| `f1` | Primer formante en Hz |
| `f2` | Segundo formante en Hz |

> Los arrays completos de características (banco mel, MFCCs, deltas, anchos de banda de formantes, etc.) viajan en el frame binario KPN por WebSocket, no en el evento `packet`.

---

### Todos los eventos, y los cuatro que no puedes ignorar

La tabla de referencia de arriba lista los que se consumen; ésta es la lista completa de **20**, porque
un evento que no sabes que existe es uno al que no puedes reaccionar. `KodecEventMap` en `kodec.d.ts` es
la fuente de verdad y sale de la misma lista.

🔴 **Estos cuatro cambian lo que tu aplicación debería hacer.** Ignorarlos es publicar una sesión que
parece sana y no lo está:

| evento | por qué no puedes ignorarlo |
|---|---|
| `transcription-refused` | La transcripción se rechazó, o el guardián en sesión la apagó. `detail.reason` dice cuál de los siete motivos. Sin esto montas una interfaz de voz donde no hay voz |
| `transcription-latency` | Cuánto tardó en llegar el texto de cada intervención. En modo worker es **la** magnitud que importa: los parones se quedan tres órdenes de magnitud por debajo de su umbral |
| `frame-dropped` | MediaPipe rechazó un fotograma y se descartó. La sesión sigue viva y los fotogramas simplemente llegan menos a menudo, así que la degradación es invisible sin esto |
| `error` con `code: 'capture-stalled'` | La captura se detuvo más de un latido. Es un **código dentro de `error`**, no un evento propio — fácil de pasar por alto |

El resto:

| evento | qué lleva |
|---|---|
| `landmarks` | 478 landmarks, 52 blendshapes, `clientTsMs` y el bloque `meta`. **Es lo que el integrador agrupa en lotes y envía a su backend** |
| `packet` | El paquete de features completo — pose de cabeza, rPPG, audio, gamma |
| `transcript` | Una intervención: texto, tiempos epoch, `avgLogprob`, `latencyMs`, `closedBy` |
| `transcript-discarded` | Una intervención descartada — `low-confidence`, `silero-vad`, `only-annotation`, `anti-stuck` o `repetition-loop` — **con su texto**, para poder auditar los falsos positivos. Es local a la página: nunca sale del dispositivo. ⚠️ Los dos últimos son nuevos en la 4.0.0: texto que antes te llegaba ya no llega. Ver `repetitionLoop` para ajustar o apagar el filtro de bucles. **Desde la 4.1.3** lleva además `utteranceSeq`, `startMs`, `endMs`, `spokenMs` y `closedBy`, para situar el descarte en el tiempo; y un corte `max-length` de 15 s que queda bajo `minAvgLogprob` se **reintenta en dos mitades**, cada una por los mismos filtros, antes de tirar nada (`retried: true` en lo rescatado) |
| `local-transcription-enabled` / `local-transcription-disabled` | La transcripción arrancó (con el modelo, dtype, ejecutor y binario que le tocaron) o se detuvo |
| `load-stage` | Cada etapa de una carga de modelos —cara y voz— con su estado, los bytes cuando se saben, y por qué falló o se omitió. Ver [La carga](#la-carga-límites-etapas-y-preparar-por-adelantado) |
| `keep-result` | Qué conservó un `stop()` con `keepModels`, y por qué no cada parte que no. Ver [Conservar los modelos](#stop-keepmodels---conservar-los-modelos-para-la-sesión-siguiente) |
| `model-progress` | Bytes cargados, **por fichero**, mientras bajan los pesos. Sólo con `progress: true` — opt-in porque pedirlo hace que transformers.js lea el cuerpo por trozos, y en un origen sin `Content-Length` eso reasigna el búfer en cada trozo. Ahí `total`/`progress` llegan como `null` con `totalKnown: false` |
| `transcription-cost` | Lo que la última inferencia le costó al vídeo. Se emite siempre, vete o no |
| `capture-quality` | Una vez por segundo: fps medidos, delegado, fotogramas perdidos |
| `delegate` | Qué delegado de MediaPipe consiguió la sesión — GPU o CPU. **Los landmarks no son idénticos bit a bit entre los dos** |
| `audio-quality` / `audio-processing-on` | Si AGC/NS/EC están demostrablemente apagados, y un aviso cuando no |
| `insecure-transport` | Algo va a viajar sobre `ws://` en claro. `detail.what` dice qué |
| `status` | Siempre: `loading`, `ready`, `stopped`, `stalled`; con el WebSocket también `connected`, `reconnecting`, `ws-error` |
| `response` | Sólo en el camino WebSocket: respuestas del servidor |

Y los códigos de `error`: `capture-failed`, `capture-stalled`, `no-video-track`, `no-audio-track`,
`track-ended`, `video-play-failed`, `audio-start-failed`, `audio-suspended`,
`mediapipe-gpu-unavailable`, `transcribe-failed`, `transcript-no-clock`, `kpn-pack-drift`,
`prepared-already-adopted`, `prepared-stale`, `prepared-face-lost`, `face-context-lost`,
`wasm-needs-worker`.

⚠️ `transcript-no-clock` merece conocerse: el reloj de audio no tiene ancla, así que el `startMs`/`endMs`
del transcript vienen `null`. **El texto es válido; los tiempos no** — y `null - x` da `0`, que como
epoch es 1970.

## Guía de integración

Kodec no hace ninguna petición a tu backend: emite eventos, y tu código decide qué agrupa y adónde lo
envía. El camino habitual crea Kodec con `skipWs: true` y una URL vacía, escucha `landmarks` (uno por
fotograma procesado: `clientTsMs`, 478 landmarks, 52 blendshapes, `meta`) y `transcript`, y envía lo
que necesita a su propio ritmo. Las señales de pulso, voz, manos y cuerpo van en el evento `packet`;
reenviarlas es opcional y decisión tuya. Lo que es fácil hacer mal:

- **Guarda el bloque `meta` de `landmarks` junto a los features** que almacenes. Declara el espacio de
  coordenadas, la convención de `z`, los umbrales y el delegado; sin él, un desajuste entre extracción
  y entrenamiento no se puede detectar.
- **Condiciona los features de intensidad absoluta del audio a `trust`** (evento `audio-quality`). `false`
  (`0` en la trama) significa «no consta que esté limpio», y en WebKit es el valor normal.
- **Fija el idioma de la transcripción cuando lo sepas.** Por defecto Kodec lo toma de `<html lang>`, y
  si no de `navigator.language`. Un código regional como `'es-ES'` se acepta y se le quita la región.
  Fijar el idioma *equivocado* es peor que no fijarlo: Whisper traduce o entra en bucle.
- **Los tiempos del transcript son epoch en milisegundos, sellados en la captura.** Kodec no los
  convierte a la línea de tiempo de los fotogramas; resta tu propio desfase una sola vez. Si la pestaña
  estuvo oculta durante la sesión, compruébalos antes de alinear: un tiempo fuera de la sesión, o
  anterior a la intervención previa, está mal.
- **No supongas que un `transcript` es un turno de conversación.** Con ruido de fondo constante el VAD
  puede no ver el silencio entre dos frases y cerrar por `maxUtteranceMs`.
- **`transcriptionStats` y `vadStats` son propiedades, no métodos.** Llamarlas lanza, y un `?.()`
  esconde el fallo.
- **Los primeros segundos tras `start()` no son representativos.** MediaPipe calienta sus grafos; toma
  cualquier línea base de fps pasados los primeros ~5 s.
- **Con una Content Security Policy, `blob:` tiene que estar en `script-src`**, o el worklet de audio no
  arranca — ver la sección de CSP más abajo, y `MinSpecs.md`.
- **Atiende a los cuatro eventos de la tabla de arriba** (`transcription-refused`,
  `transcription-latency`, `frame-dropped`, `error` con `capture-stalled`): son la forma en que una
  sesión degradada te lo dice.

## La carga: límites, etapas y preparar por adelantado

**Por defecto no hay tope de carga.** `timeoutMs` vale `null` salvo que lo pases; `stallMs` vale 20 s
por defecto y no termina nada: sólo avisa. Como punto de partida para una página que carga por red
móvil, **120 s para la cara, 600 s para la transcripción y 20 s de atasco** son valores razonables para
empezar; ⚠️ **no están validados en iOS**, así que ajústalos con tus propias pruebas de red
estrangulada. Un tope de 120 s en la cara equivale a ~1 Mbps sostenido: por debajo falla el servicio
garantizado, y ponerlo es un riesgo que aceptas.

⚠️ **La voz informa de bytes y de atasco por defecto sólo cuando Kodec la pre-descarga**, y sólo la
pre-descarga si se cumple todo esto: el navegador no es Safari ni iOS, el worker de inferencia corre, el
modelo de voz es uno cuya lista de ficheros conoce Kodec (el que elige para el aparato, no un `model`
cualquiera), la librería es transformers.js 4.2.0 cargada por URL (no un módulo inyectado), y los
ficheros de onnxruntime se conocen como pareja `{ wasm, mjs }` —lo que ocurre con WebGPU y JSPI, con
un `wasmPaths` objeto tuyo, o con un `wasmPaths` de texto salvo en WebGPU sin JSPI (ver más abajo)—.
Cada etapa de voz de la pre-descarga termina en cuanto se guardan sus propios ficheros: `stt-runtime`
no espera a los pesos. En cualquier otro caso el modelo de voz carga como antes, con etapas pero
sin bytes, salvo que pases `progress: true` (entonces los pesos informan de bytes y `stallMs` les
aplica). Los límites y la cancelación funcionan en todas partes.

### Límites: `signal`, `timeoutMs`, `stallMs`

```js
const ac = new AbortController();
await kodec.start(stream, { signal: ac.signal, timeoutMs: 120_000, stallMs: 20_000 });
const on = await kodec.enableLocalTranscription({ language: 'es', signal: ac.signal, timeoutMs: 600_000 });
```

- `init(limits)`, `start(stream, limits)` y `startOffline(options, limits)` los aplican **sólo a la
  carga de los modelos**: ni a la cámara ni al arranque del audio, que tiene su propio plazo fijo y
  nunca rechaza. **Rechazan** con un `Error` que lleva `code: 'load-timeout' | 'load-aborted'`,
  `stage: 'face-model'` y `subStage`. Tras `'vision-runtime'`, un reintento en la misma página espera
  al mismo `import()` pendiente y puede volver a vencer: **recarga**. Tras `'face-asset'` o
  `'vision-create'`, **reintentar** vale la pena. La instancia queda parada y reutilizable.
- `enableLocalTranscription({ signal, timeoutMs, stallMs })` cubre la espera de un veto provisional, la
  puerta y la carga. **Resuelve `false`** —la sesión sigue sin voz— y el evento `load-stage` dice
  `failed` con su `reason`. No es un corte: no se emite `transcription-refused` ni se anota
  `transcriptionCutBy`. `kodec.transcriptionLoad` guarda `{ outcome, stage, reason, ms }` del último
  intento de la sesión —un `start()` o `startOffline()` nuevo lo vuelve a `null`—, para que un informe de campo distinga una carga que venció de una sesión que nunca pidió voz.
- En `timeoutMs`, `undefined` y `null` significan «sin límite». En `stallMs` significan el valor por
  defecto, 20 s: el aviso de atasco no se puede apagar, y no termina nada. `0`, negativos y `NaN`
  lanzan `TypeError`.
- **Un solo reloj.** Si le pasas un límite a Kodec, no lleves además un temporizador propio sobre la
  misma carga: dos relojes iguales dan un resultado indeterminado.

**Qué se corta de verdad y qué sólo se abandona.** Las descargas que hace Kodec (el `.task` de la cara
y, cuando los pre-descarga, los pesos de voz y el binario de onnxruntime) se cancelan con un `AbortController`,
y el worker de voz se termina, lo que suelta su memoria. El `import()` del módulo de MediaPipe,
`createFromOptions` y una carga de voz que ya corre **en el hilo principal** no se pueden cortar: se
abandonan. Una carga abandonada nunca pisa a una más nueva: si termina después, Kodec la cierra.

**Una carga de voz cada vez.** Una segunda espera a que la primera termine o se cancele, y mientras
espera informa `pending: 'another-load'`, bajo sus propios límites. La cola es de una copia de
`kodec.js`: dos copias, o un iframe, no la comparten. ⚠️ Una carga abandonada en el hilo principal
conserva el turno hasta que termina: sin `timeoutMs`, una carga posterior la espera indefinidamente.
`stop()` y `disableLocalTranscription()` cancelan la espera.

### El evento `load-stage`

```js
kodec.addEventListener('load-stage', (e) => {
  const { stage, parent, status, reason, blocker, pending, ms, bytes, total, source } = e.detail;
});
```

| campo | valores |
|---|---|
| `stage` | `face-model` (con sus tres sub-etapas, que llevan `parent: 'face-model'`: `vision-runtime`, `face-asset`, `vision-create`), `stt-library`, `stt-weights`, `stt-runtime`, `stt-session`, `vad` |
| `status` | `pending`, `running`, `stalled`, `done`, `failed`, `skipped`. `stalled` no es terminal: vuelve a `running` cuando llegan bytes |
| `reason` | sólo con `failed`: `timeout`, `aborted`, `network`, `error` |
| `blocker` | sólo con `skipped`: el `blocker` de la puerta, `not-requested` o `unsupported` |
| `pending` | sólo con `pending`: `provisional-video-veto` o `another-load` |
| `bytes` · `total` | lo que se sabe; `null` si no, nunca `0` |
| `source` | `cache`, `network` o `unknown` |

- La cara: `vision-runtime` es el `import()` del módulo de MediaPipe (silencioso, no se puede cortar);
  `face-asset` es la descarga del `.task`, con bytes, atasco y abort (los modelos de manos y cuerpo
  cuentan aquí si están activos); `vision-create` es `createFromOptions`, que además descarga el WASM
  de MediaPipe sin bytes visibles, y la caída GPU → CPU.
- Con el host de modelos por defecto, `face-asset` informa siempre `source: 'unknown'`: ese host no
  manda `Timing-Allow-Origin`, así que el navegador no dice si vino de su caché.
- La voz: `stt-library` → `stt-weights` y `stt-runtime` en paralelo → `stt-session` → `vad`. `failed`
  sólo se emite cuando la carga se rinde entera; una caída interna (worker → hilo principal, WebGPU →
  WASM) devuelve la etapa a `running`.
- Una negativa de la puerta emite las etapas `stt-*` como `skipped` con su `blocker`.
- `model-progress` no cambia.

### `Kodec.prepare()` — cargar antes de la sesión

```js
const prepared = Kodec.prepare({
  vision: { delegate: 'auto' },                 // las opciones de visión que usará la sesión
  speech: { language: 'es' },                   // o false (por defecto)
  face: { timeoutMs: 120_000 },                 // true (por defecto), false, o sus propios límites
  onStage: (d) => pinta(d),                     // el mismo detalle que `load-stage`
});
// … más tarde, cuando la persona empieza:
const kodec = new Kodec('', { skipWs: true, prepared });
await kodec.start(stream);                       // adopta los modelos de la cara en vez de cargarlos
await kodec.enableLocalTranscription({ language: 'es' });   // adopta el modelo de voz
```

- Síncrono; la carga corre detrás, **sin instancia ni cámara**. Cara y voz cargan **en paralelo**, y la
  puerta de la voz nunca retiene la cara.
- `await prepared.ready` **nunca rechaza**: lee `prepared.outcome` —`'ready'`, `'partial'` (una parte
  lista y la otra fallida u omitida) o `'failed'`—. `outcome` y `stages` valen `null` / `{}` hasta
  `ready`. `prepared.transcription` es lo que dijo la puerta
  (`{ possible, pending, blocker, effectiveExecutor, artifactItWouldUse, message }`), o `null` si no se
  pidió voz o la puerta no contestó dentro de sus límites.
- **Cada parte de un handle se adopta una vez.** Mientras una instancia tiene el handle, una segunda
  instancia con el mismo carga normal y emite `error` con `code: 'prepared-already-adopted'`. Una
  parte adoptada no se vuelve a entregar: la instancia siguiente carga la suya.
- **Se puede adoptar en vuelo.** Si la sesión empieza antes de que una parte esté lista, `start()` y
  `enableLocalTranscription()` la esperan bajo sus propios límites en vez de cargar otra. Si su límite
  vence, esa parte del handle se suelta y queda `failed` con `reason: 'timeout'`. La espera y la
  carga que sigue cuando no se pudo adoptar comparten un solo `timeoutMs`: la carga recibe sólo lo
  que dejó la espera. `kodec.facePrepared` vale `true` mientras los modelos de cara en uso vengan de
  `prepare()`.
- **Cada etapa `failed` del handle dice quién terminó esa parte.** `cutBy: 'adopter'` si la soltó la
  instancia que la adopta, con `adopterReason`: `'timeout'` o `'aborted'` (su `timeoutMs` o su
  `signal` vencieron mientras esperaba), `'refused'` (la puerta de la sesión dijo que no), `'stale'`
  (otras opciones de carga) o `'stopped'` (`stop()`, o `disableLocalTranscription()` durante la
  espera). `cutBy: 'prepare'` para el `timeoutMs` o la `signal` de la propia preparación,
  `release()` o un error de carga.
- **Las opciones de carga tienen que coincidir, o esa parte no se adopta.** Visión: `delegate`,
  `models`, `visionUrl`, `wasmUrl`, `faceModel`, `handModel`, `poseModel`. Voz: `model`, `dtype`,
  `device`, `wasmPaths`, `transformersUrl`, `transformers`, `modelHost`, `sileroVad`, `proxy`,
  `allowWasmWorker`. Una diferencia emite `error` con `code: 'prepared-stale'` y `fields`, suelta la
  parte preparada y carga lo pedido. **Las opciones de ejecución se re-aplican** sin recargar:
  `language`, `vad`, `minAvgLogprob`, `repetitionLoop`, `diarization`. Un modelo de voz adoptado marca
  `modelLoad.prepared: true`.
- **La puerta decide también en `prepare()`.** Una negativa definitiva no descarga nada. Un veto de
  coste de vídeo **provisional** carga igual, con `pending: 'provisional-video-veto'`, y la última
  palabra la tiene la sesión: se pueden descargar hasta ~145 MB para una sesión que luego rechace. Los
  ficheros son los del ejecutor con el que correría la sesión cuando el veto caduque, y
  `transcription.effectiveExecutor` lo nombra: pásalo como `device` a `cacheStatus()` para preguntar
  por los mismos ficheros. Un veto provisional delante de una negativa que seguiría al caducar (sin
  WebGPU y sin `allowWasmWorker`) no descarga nada. Sin asa, `canTranscribe()` y
  `capabilities().transcription` dan ese mismo ejecutor como `executorAfterVeto`; su
  `effectiveExecutor` sigue en `null` mientras la puerta está cerrada. La
  puerta corre dentro de los límites de la parte de voz (`timeoutMs`, `signal`): una puerta que no
  contesta termina esa parte como `failed` en `stt-library`, y la carga recibe sólo lo que dejó la
  puerta.
- **Liberación.** El `stop()` de una sesión que llegó a estar en marcha suelta también lo que no
  adoptó; un `start()` fallido o cancelado no, para que un reintento aún pueda adoptar. Un `stop()`
  mientras `start()` o `startOffline()` siguen cargando los corta en el acto: rechazan con
  `code: 'load-aborted'`, y la cara preparada que esperaban se suelta. Espera a ese rechazo antes de
  volver a llamar a `start()` en la misma instancia. Con los modelos ya cargados y `start()` esperando
  a que arranque el audio, `stop()` hace que resuelva unos microtasks después, sin el plazo del audio;
  espera también a eso. Una parte que se suelta cuando ya había terminado
  de cargar no tiene etapa `failed`, así que no lleva `cutBy`. Lo que nunca se
  adopta vive hasta `prepared.release()` (síncrono e idempotente). `disableLocalTranscription()`
  durante la espera de una adopción suelta la parte de voz, salvo con `keepUnadopted` o si la voz espera
  en un handle que devolvió `stop({ keepModels })`: entonces deja de esperar y el handle la conserva.
- **`keepUnadopted: true`** (una opción de `new Kodec()`) conserva en el handle lo que la sesión no
  adoptó. El `stop()` de una sesión que llegó a estar en marcha —también el interno tras
  `capture-failed`— deja esas partes en el handle, cargando todavía si lo estaban, y lo libera, para que
  la instancia siguiente con el mismo handle las adopte en vez de volver a cargarlas. Un `stop()`
  mientras `start()` aún espera la cara del handle suelta esa cara, como sin la opción. Una `enableLocalTranscription()` que esperaba la voz del handle rechaza en
  el acto con «Kodec is not running», y `disableLocalTranscription()` deja de esperarla sin soltarla.
  No tiene efecto tras `startOffline()`. En WebKit la parte de voz se suelta igualmente:
  `Kodec.keepHeldBack()` devuelve allí `{ speech: 'webkit' }` y `{ speech: null }` en los demás,
  de forma síncrona. Llama a `prepared.release()` cuando ninguna instancia vaya a adoptar lo que quede.
- **`prepared.parts`** es el estado en vivo de cada parte, `{ face, speech }`, cada una
  `{ state, reason, origin }`, legible desde que existe el handle, a diferencia de `outcome` y
  `stages`, que son una foto tomada en `ready`. `state` es `'none'`, `'loading'`, `'ready'`,
  `'adopted'`, `'released'`, `'failed'`, `'skipped'` o `'cached'`; `reason` dice por qué, o `null`;
  `origin` es `'prepare'` o `'stop'`.
- **Una cara adoptada de un handle que pierde sus primeros fotogramas se recarga una vez.** Si
  MediaPipe rechaza los 10 primeros fotogramas seguidos (elegido, no medido), Kodec emite `error` con
  `code: 'prepared-face-lost'` y `dropped`, la cierra y la vuelve a cargar con los límites que
  recibió `start()`: `status` pasa por `'loading'` → `'ready'`, los fotogramas se saltan mientras
  tanto, y `facePrepared` pasa a `false`. Si la recarga falla, o el modelo recargado también pierde
  sus primeros fotogramas, la sesión para con `capture-failed` y `cause: 'prepared-face-lost'`. Sólo
  en sesiones en vivo.

### `stop({ keepModels })` — conservar los modelos para la sesión siguiente

```js
const kodec = new Kodec('', { skipWs: true, keepModels: true });   // o stop({ keepModels: true })
await kodec.start(stream);
await kodec.enableLocalTranscription({ language: 'es' });
// …
const kept = kodec.stop();                       // un KodecPrepared, o null
const next = new Kodec('', { skipWs: true, prepared: kept ?? undefined });
await next.start(stream2);                       // adopta los mismos modelos de cara, sin recargar
```

- **`stop()` devuelve un handle o `null`.** Con `keepModels` —el de la llamada, o el del
  constructor si la llamada no dice nada— los modelos de cara y el de voz que usaba la sesión van a un
  `KodecPrepared`, `origin: 'stop'`, junto con lo que no adoptó de su propio handle `prepared`. Si no
  hay nada que conservar, y siempre sin la opción, devuelve `null`. `stop({ keepModels: false })`
  suelta como antes.
- **La captura se desmonta como siempre.** La luz de la cámara se apaga; el handle no retiene stream,
  contexto de audio, temporizadores ni socket: sólo los modelos.
- **El modelo de voz espera a que su motor quede quieto**: `parts.speech` dice `'loading'` hasta
  entonces y `'ready'` después, o `'failed'` con `'settle-timeout'` si tarda más de 45 s. La sesión
  siguiente vuelve a pasar la puerta de transcripción antes de adoptarlo; si niega, se suelta con
  `'refused'`.
- **Lo que no se conserva, y por qué.** El evento síncrono `keep-result`, que sale antes de
  `status: 'stopped'`, lleva `{ kept, parts, released }`. Sale una vez por cada `start()` o `startOffline()`
  intentado desde el último `stop()`: `'offline'` tras `startOffline()` (que ni devuelve ni adopta
  un handle de `stop()`), `'not-running'` cuando la sesión no llegó a estar en marcha. La voz no se
  conserva si su worker falló (`'engine-died'`), si la última inferencia de la sesión falló
  (`'engine-failing'`), si la sesión aún la estaba cargando (`'load-in-flight'`) o en WebKit
  (`'webkit'`); la cara no se conserva si sus últimos fotogramas fueron todos rechazados
  (`'frames-dropped'`) o si perdió su contexto de GPU (`'context-lost'`). `released` lista lo que se
  soltó del propio handle `prepared` de la instancia en vez de moverlo: `{ part, reason }`, con
  `'superseded'`, `'webkit'` u `'offline'` (tras `startOffline()`, que no conserva nada); `[]` si no
  se soltó nada.
- **Tras `capture-failed`** la parada interna conserva lo que puede con `keepModels` en el
  constructor y emite `keep-result`, y el `stop()` siguiente devuelve ese handle sin volver a emitir.
  Un `start()` sin `stop()` entre medias lo suelta con `'superseded'`.
- **`disableLocalTranscription()`** con `keepModels` en el constructor conserva el modelo de voz en
  vez de soltarlo: un `enableLocalTranscription()` posterior de la misma sesión lo adopta si las
  opciones de carga casan y la puerta lo permite, y `stop()` lo devuelve. Se suelta como sin la opción
  en WebKit, si falló el worker de voz o la última inferencia, si ya hay otro modelo de voz en uso o
  cargando, y siempre tras un veto por coste de vídeo.
- Suelta con `kept.release()` un handle que nadie vaya a adoptar.

**`level: 'cache'`** sólo llena las cachés del navegador: no crea nada en memoria ni anota ningún
intento en la escalera de memoria. Los ficheros de la cara van a la caché HTTP; el `.task` por defecto
se sirve con `max-age=3600`, así que «en caché» dura alrededor de una hora antes de que el navegador lo
revalide. En Safari y en iOS la voz no se pre-descarga en esta versión: las etapas `stt-*` salen
`skipped` con `'unsupported'`, y el resultado es `'partial'` si se preparó la cara. En el resto
necesita las mismas condiciones que la pre-descarga de arriba; si los ficheros de onnxruntime no se
conocen como pareja, sólo se guardan los pesos.

### `Kodec.cacheStatus()` — qué hay ya descargado

```js
const c = await Kodec.cacheStatus();   // o con las opciones de modelo / host que vayas a cargar
// { speechWeights, sttRuntime, faceModel, sttLibrary, visionRuntime }: 'cached' | 'not-cached' | 'unknown'
```

Sin red ni descarga. `speechWeights` y `sttRuntime` leen la caché de la librería de voz
(`transformers-cache`) con las mismas claves que escribe la pre-descarga. Valen `'unknown'` sin Cache
API, con un `transformersUrl` distinto del de por defecto, un módulo inyectado, un `wasmPaths` de texto
en WebGPU sin JSPI o un modelo cuya lista de ficheros no se conoce. Un `wasmPaths` de texto se mira con
la pareja que Kodec pediría bajo él; pasa el `device` que usará la sesión, porque por defecto es
`'webgpu'` y una sesión en WASM pide otro runtime. `faceModel`, `sttLibrary` y `visionRuntime` valen
siempre `'unknown'`: viven en la caché HTTP, que una página no puede leer. ⚠️ `'cached'` dice lo que
había al preguntar, no que vaya a seguir ahí: el navegador puede desalojarlo.

### En WebKit, onnxruntime corre su versión WASM plana

En Safari y en todos los navegadores de iOS, Kodec mantiene onnxruntime en su versión WASM plana
aunque el motor declare JSPI, porque ese camino aún no está verificado allí. `capabilities()` sigue
informando `jspi` (lo que tiene el motor) y añade `jspiHeldBack` y `jspiHeldBackBecause`
(`'webkit'`, `'no-window'` o `null`).

La pre-descarga de la voz se retiene en esos mismos motores, con JSPI o sin él:
`capabilities().transcription.speechPrefetchHeldBack` vale `'webkit'`, `'no-window'` o `null`, y
`Kodec.speechPrefetchHeldBack()` da la misma respuesta de forma síncrona, sin esperar a la puerta. Lee
éste, y no `jspiHeldBackBecause`, para saber si el motor retiene la pre-descarga: en un WebKit sin JSPI
`jspiHeldBackBecause` es `null`. `null` sólo dice que el motor no la retiene; el resto de condiciones
de arriba siguen aplicando. Para preparar sólo la cara en Safari y en iOS, llama a `Kodec.prepare()`
sin `speech` cuando no sea `null`, y deja que `enableLocalTranscription()` cargue la voz al empezar la
sesión.

⚠️ **Si alojas onnxruntime tú con un `wasmPaths` de texto, sirve bajo ese prefijo la versión que usa
Kodec: `ort-wasm-simd-threaded.jspi.{mjs,wasm}` para WebGPU con JSPI, y
`ort-wasm-simd-threaded.{mjs,wasm}` para WASM y en Safari e iOS.** Kodec convierte el prefijo en esa
pareja —así la pre-descarga, `cacheStatus()` y la carga piden los mismos ficheros— y comprueba los dos
con un `HEAD` antes de cargar. Si uno responde 404, la transcripción falla con
`code: 'stt-runtime-missing'`, con `url` (el fichero que falta), `status`, `variant` (`'jspi'` o
`'plain'`) y `wasmPaths`, y un mensaje que nombra el fichero; su etapa `stt-runtime` falla con
`reason: 'network'`. Un 410 cuenta como un 404; un `HEAD` sin respuesta no decide nada, no se
comprueba nada mientras el navegador dice que no hay conexión, y un fichero que ya está en la caché de
la librería no se comprueba. Alojar sólo la
pareja `.asyncify` no basta. Si después WebGPU no arranca y la carga cae a WASM, sigue con la pareja ya
comprobada. `Kodec.prepare({ level: 'cache' })` hace la misma comprobación: si falta un fichero,
`stt-runtime` falla con `'network'`, los pesos se guardan igual y la parte de voz no queda lista. En
WebGPU sin JSPI el prefijo se pasa tal cual. Fuera de una ventana (un `KodecTranscriber` dentro de tu propio worker) Kodec
no puede saber el motor, así que no usa JSPI y corre en WASM.

## Procesar un vídeo grabado — captura diferida (4.2.0)

`start(stream)` lee una cámara en vivo. **`startOffline()` + `processFrame()`** leen un vídeo **grabado
antes**, fotograma a fotograma, y producen los mismos eventos `landmarks` y `packet` que una sesión en vivo
— así que quien los consume no puede distinguir, ni necesita hacerlo, si un fotograma salió de una cámara o
de un fichero. El montaje típico: un móvil graba la sesión y después un procesador (Chrome, headless o no)
decodifica el fichero con WebCodecs y le pasa cada fotograma a Kodec.

```js
import { Kodec } from '@neurologyca/kodec';

const kodec = new Kodec('', { skipWs: true, delegate: 'GPU' });   // fija el delegado: ver abajo
kodec.addEventListener('landmarks', (e) => lote.push(e.detail));

await kodec.startOffline({ originEpochMs: inicioDeLaGrabacionEpochMs });
for await (const frame of fotogramasDecodificados()) {     // VideoFrame de un VideoDecoder
  const ptsMs = (frame.timestamp - primerTimestamp) / 1000; // posición en la grabación, ms
  const r = await kodec.processFrame(frame, ptsMs);         // { clientTsMs, faceDetected, faceLuma } | null
  frame.close();                                            // lo cierras TÚ — Kodec nunca lo hace
}
kodec.stop();
```

`fotogramasDecodificados()` lo escribes tú: WebCodecs decodifica pero no desmultiplexa, así que hace
falta un demuxer (por ejemplo mp4box.js para MP4) que entregue `EncodedVideoChunk` a un
`VideoDecoder`. Esto corre en un navegador —Chrome, también headless, servido desde un contexto
seguro—, no en Node.js: necesita `OffscreenCanvas` y carga MediaPipe desde una URL.

### `startOffline({ originEpochMs })`

Arranca **sin `MediaStream`**: sin cámara ni micrófono. `originEpochMs` es el epoch en ms en que empezó la
grabación; es obligatorio y tiene que ser un número finito (si no, `TypeError`).

- **Eventos.** Los mismos que emite `start()` cuando tiene que cargar los modelos: `status: 'loading'`,
  después `delegate` (`'GPU'` o `'CPU'`) y después `status: 'ready'`. Si los modelos ya estaban cargados no
  emite nada — exactamente como `start()`. No hay estado `'running'`, ni en vivo ni en diferido.
- **Sin audio y sin `localStorage`.** `startOffline()`, `processFrame()` y `stop()` no leen ni escriben
  nada en `localStorage`: la escalera de memoria y los vetos describen un *dispositivo que captura*, y aquí no hay ninguno. Por eso
  `enableLocalTranscription()` rechaza en este modo. (`capabilities()` y
  `canTranscribe()` sí lo leen si los llamas: responden sobre el dispositivo.) `packet.audio` y `timeBase`
  arrancan limpios, aunque la instancia viniera de una sesión en vivo.
- **Sin vigilante de parones ni bucle de captura.** El ritmo lo marca quien llama.
- **`stop()`** es el de siempre: suelta los modelos y emite `status: 'stopped'`. Un `startOffline()`
  posterior los vuelve a crear, con el tracking de MediaPipe desde cero — así una instancia procesa varios
  vídeos seguidos, y el estado de la gamma adaptativa del vídeo anterior se olvida.
- Llamar a `startOffline()` con la sesión en marcha rechaza con `Kodec already running`.

### `processFrame(frame, ptsMs)`

Procesa UN fotograma. `frame` es un `VideoFrame` (dimensiones de `displayWidth`/`displayHeight`) o un
`ImageBitmap` (`width`/`height`).

- **Resuelve DESPUÉS de que hayan salido los eventos `packet` y `landmarks` de este fotograma**, con
  `{ clientTsMs, faceDetected, faceLuma }`. Esa es la contrapresión: cuando la promesa resuelve el fotograma está
  emitido entero, así que cerrar un paso justo después del último fotograma no puede adelantarse a él.
- **Un fotograma sin cara también emite `landmarks`**, con los arrays `landmarks` y `blendshapes` vacíos,
  y resuelve con `faceDetected: false`.
- **Resuelve `null` cuando no salió ningún evento del fotograma** — en la práctica porque MediaPipe
  lo rechazó, que además emite `frame-dropped`.
- **No es reentrante: espera cada llamada.** Llamar a `processFrame()` desde dentro de un oyente de
  `landmarks` o `packet` lanza, porque se pisaría el resultado del fotograma en curso.
- **El `VideoFrame` lo cierra quien llama.** `processFrame` no lo cierra nunca.
- **`ptsMs` es la posición del fotograma en la grabación**, en ms, `>= 0`, y **tiene que crecer
  al menos 0,001 ms (1 µs)** — el modo VIDEO de MediaPipe exige microsegundos crecientes. Un `ptsMs` que
  se repite, va hacia atrás o avanza menos lanza `RangeError` **antes** de llegar a MediaPipe, y la
  sesión sigue utilizable: el siguiente fotograma se compara con el último aceptado. El paso se cuenta
  sobre la marca que recibe MediaPipe, así que en coma flotante un paso de 0,001 ms exactos puede
  quedarse corto y rechazarse; los fotogramas de un vídeo real distan milisegundos.
- **Los fotogramas tienen que llegar derechos: Kodec no rota.** Un `VideoFrame` con `rotation` distinta
  de cero o con `flip` se **rechaza** (`Error: processFrame() does not rotate…`) en vez de girarse, porque
  quien llama ya debe rotar y hacerlo aquí también lo giraría dos veces. Si tu fichero lleva matriz de
  rotación, rota los píxeles antes (por ejemplo, pinta en un canvas y pasa un `ImageBitmap`).
  `meta.image_width`/`image_height` describen el fotograma tal como llega.
- Un `VideoFrame` cerrado (sin dimensiones) lanza `TypeError`. Llamarlo sin `startOffline()`, o después de
  `stop()`, lanza.
- **Sin rejilla de fps.** En vivo se descartan los fotogramas que llegan más deprisa que el tope `fps`; en
  diferido se procesa cada fotograma que se pasa.

### El reloj en modo diferido

El reloj es **el del fichero**, nunca el de pared:

| Dónde | Valor |
|---|---|
| `landmarks.clientTsMs` | `Math.round(originEpochMs + ptsMs)` |
| `landmarks.meta.client_ts_ms` | el mismo valor — misma variable, misma línea |
| `packet.t` | `(originEpochMs + ptsMs) / 1000`, **sin redondear**: `t × 1000` coincide con `clientTsMs` a menos de 0,5 ms, igual que en vivo |
| lo que recibe MediaPipe | `ptsMs + 1` |

Procesar un vídeo grabado «en tiempo real» a través de un `<video>` en vivo haría depender del reloj *qué*
fotogramas se procesan, y un parón del procesador se colaría en los datos. Aquí no puede pasar.

### Calidad de captura y `meta.capture`

- **`captureQuality.fps` es `null` durante toda una sesión diferida**, y no se emite `capture-quality`:
  mediría la velocidad de quien pasa los fotogramas, no la tasa de la grabación. `captureQuality.capture`
  vale `'offline'`.
- **`meta.capture`** (nuevo en 4.2.0) declara de dónde salió el fotograma: `'mstp'` o `'rvfc'` desde una
  cámara en vivo, `'offline'` desde un fichero grabado. **También aparece en las sesiones en vivo** — es
  aditivo, y a quien no lo lea no le afecta.
- En la **trama binaria KPN** el byte de ruta de captura no tiene valor para `offline`, así que viaja como
  `0` (desconocido). Darle uno sería un cambio de formato de cable, y el camino de producto no lee la trama.

### Lo medido

Orientativo, en un portátil con GPU integrada y Chrome de escritorio, procesando una grabación de
móvil —720×1280 H.264, 600 fotogramas— cuatro veces, con un `Kodec` nuevo en cada pasada:

- **Dos pasadas con el mismo delegado dan landmarks y blendshapes idénticos bit a bit** — en GPU y en CPU,
  600 de 600 fotogramas, diferencia máxima 0.
- **GPU y CPU no son idénticos** (hasta 0,0083 en landmarks y 0,22 en blendshapes). Eso es lo que declara
  `meta.delegate`. **Fija el delegado** (`delegate: 'GPU'` o `'CPU'`) si comparas o reprocesas vídeos.
- **Coste de `processFrame`, sólo cara**, sin los 10 primeros fotogramas: mediana **18,9–19,4 ms en GPU**
  (p90 23,0–23,2) y **25,4–27,5 ms en CPU** (p90 38,6–63,0). El primer fotograma en GPU paga la compilación
  de shaders (~2,4 s en una página recién abierta). En ese vídeo la gamma adaptativa corrigió 599 de 600
  fotogramas, y su coste va incluido. Un vídeo y dos pasadas por punto: léelo como rangos, no como cifra.

## Dónde vive cada campo — seis superficies, y dos se emiten una sola vez

**Lee esto antes de cablear nada.** La información que explica una sesión está repartida en seis
sitios, y ninguno por sí solo basta. Cableando sólo a partir de las declaraciones de tipos es fácil
cometer cuatro errores — y los cuatro devuelven `null` o `undefined`, nunca un error:

| lo que es fácil escribir | lo que existe | qué pasa |
|---|---|---|
| `kodec.captureRoute` | `kodec.captureQuality.capture` | `null` en toda la tanda — y la ruta de captura es lo que distingue WebKit de Chromium |
| `enabled.executor`, `.modelName` | `backend`, `model` | el **ejecutor**, el dato central, `null` siempre |
| `transcript.inferenceMs`, `.queueWaitMs`, `.deviceCostMs` | sólo en el evento `transcription-latency` | los tres a `null`, justo donde se mide la cola |
| calcular `latencyMs` a mano | el transcript **ya la trae** | dos números, un nombre, divergiendo sin avisar |

| superficie | qué sólo está ahí |
|---|---|
| `kodec.captureQuality` | fps medidos, delegado, ruta de captura, fotogramas perdidos |
| evento `local-transcription-enabled` | `backend`, `model`, `dtype`, `language`, `languageSource`, `modelReason`, `artifact`, `usesWorker` |
| evento `transcript` | `text`, `avgLogprob`, `startMs`/`endMs`, `spokenMs`, `closedBy`, `latencyMs` |
| evento `transcription-latency` | `inferenceMs`, `queueWaitMs`, `deviceCostMs`, `thresholdMs`, `utteranceSeq` |
| `kodec.transcriptionStats` | `usesWorker`, `workerFailedBecause`, `workerBlockedByCsp`, `pending`, contadores del VAD |
| `kodec.transcriptionCutBy` | si se cortó, cuándo, por qué, contra qué umbral |

🔴 **Dos de esos eventos se emiten una vez y no se repiten.** `local-transcription-enabled` al arrancar
la transcripción; `transcription-latency` una vez por intervención. **Suscríbete ANTES de llamar** —
`addEventListener` antes de `enableLocalTranscription()`, no después. Si te enchufas tarde no los
recibes nunca, y tu informe sale sin ejecutor, que es **indistinguible de un aparato que no
transcribe**.

✅ **O no cablees nada de eso: `kodec.sessionReport()` devuelve las seis, acumuladas por Kodec.** Es lo
que convierte «había que estar escuchando desde antes» en «se pregunta al final». Sobrevive a `stop()`,
por el mismo motivo que `sessionSpeech()`: cerrar la sesión y *luego* pedir — **salvo la ruta de captura**
(`decisions.captureRoute`, `capture.route`), que `stop()` borra: léela antes de parar, o del
`meta.capture` de cualquier evento `landmarks`.

```js
const r = kodec.sessionReport();
r.decisions.transcription.backend   // el ejecutor, sin haber cazado el evento de una sola vez
r.capture.fps                       // 0 = medido y no entrega nada; null = todavía sin medir
r.latency.p50Ms                     // acumulada por intervención, emparejada por utteranceSeq
r.cutBy                             // null = medido, y no se cortó
```

⚠️ **No es un volcado** a propósito: lo que no está ahí sigue en su superficie — los contadores del VAD
en `transcriptionStats`, el paquete de features por fotograma en el evento `packet`. Un informe que
devuelve todo es uno que nadie lee.

## La transcripción en detalle

### Si la transcripción se **cortó**: `transcriptionCutBy`

Los dos guardianes pueden apagar la transcripción a media sesión. Sin una marca, un consumidor que recibe
un texto que cubre los primeros 60 s de una sesión de 120 **no puede distinguir «la persona dejó de
hablar» de «Kodec dejó de transcribir»** — el texto sale limpio y todos los campos poblados.

```js
kodec.transcriptionCutBy
// null  → medido, y no se cortó
// { reason, when, atEpochMs, executor, utterancesBefore, magnitude, magnitudeMs, thresholdMs,
//   cutsTotal }
```

El mismo objeto viaja también en `sessionSpeech().cutBy` y en `transcriptionStats.cutBy` —
una sola definición, tres superficies.

⚠️ **`null` explícito, nunca ausente.** `null` significa «medido, y no se cortó»; la **ausencia** de la
clave significa «un Kodec anterior a la 2.2, que no sabía contestar». Tratar `undefined` y `null` igual
tira justo la distinción por la que el campo existe.

⚠️ **`sessionSpeech()?.cutBy` no es la superficie autoritativa.** Cuando la puerta se niega de
entrada nunca llega a existir un transcriptor, así que ese método devuelve `null` y el `?.` se lleva la
marca — pero ese caso ya lo conoces, porque `enableLocalTranscription()` te devolvió `false` en el
momento. El caso invisible es el corte a media sesión. Lee el getter.

⚠️ **Dos reglas de precedencia hacen real la invariante de `'at-the-gate'`**, en vez de sólo
documentarla, y una integración que enciende y apaga la transcripción entre los pasos de una sesión las
provoca constantemente: una negativa de puerta nunca machaca un corte real a media sesión (la negativa es
la *consecuencia* de ese corte — el guardián persistió un veto que la puerta luego lee), y una
transcripción que arranca de verdad borra una negativa anterior, nunca un corte real. Así que
`when: 'at-the-gate'` **garantiza** que no hubo texto en toda la sesión, y `cutsTotal` cuenta cortes y no
negativas.

**Dónde va en lo que envías lo decides tú.** Ponlo al lado del texto transcrito y no dentro, para que
quien lo consuma distinga «no se dijo nada» de «la transcripción se cortó».

`transcriptionStats.pending` va al lado: cuántas intervenciones esperan turno. Sin él sólo se podría
estimar restando entre dos objetos distintos, y es el número que **explica** una latencia alta — en un
teléfono lento, inferencias de 12–14 s pueden dar latencias de 12–19 s, y la diferencia es la cola.

### 🔴 El registro de aprendizaje, y lo que reinicia actualizar desde antes de la 2.1

Lo que Kodec aprende de un dispositivo —configuraciones que mataron la pestaña, vetos medidos por coste
de vídeo— se guarda en `localStorage` bajo `kodec.stt.v4`. En un dispositivo que aún conserve la clave
anterior, `kodec.stt.v3`, **esa clave se borra**. Es deliberado: todas las muertes anotadas bajo v3
ocurrieron con el binario de onnxruntime que la 2.1 sustituyó, así que mantenerlas dejaría sin voz para
siempre a dispositivos que ahora funcionan.

**Lo que cuesta, para que a nadie le sorprenda:** un dispositivo con un veto por coste de vídeo *real*
también lo pierde y volverá a intentar transcribir **una vez**. Si en su caso el worker no arranca, se
comerá otro parón antes de vetarse de nuevo. Acotado a una sesión por dispositivo y origen.

### El binario de onnxruntime, que es invisible desde la API

`transformers.js` elige el binario de onnxruntime preguntando «¿es Safari?» a través de
`navigator.vendor` — que **no existe dentro de un Worker**. Así que ahí esa comprobación evalúa `false` en
*todos* los navegadores, Safari incluido, y la librería serviría `.asyncify`: 23,57 MB que además
reescriben el código, el binario implicado en el bug de WebKit 304810. En teléfonos recientes con iOS,
cambiando sólo el binario: **0 de 4 tandas funcionaron con el que sirve la librería, 7 de 7 con el
plano, y con cero parones de vídeo.**

Nada que hacer por tu parte — el worker deriva el nombre del artefacto plano del que la librería ya puso.
Tres campos permiten que un informe diga qué corrió de verdad:
`capabilities().transcription.effectiveExecutor`, `.artifactItWouldUse`, y `artifact` en
`local-transcription-enabled`.

### Dos motivos de negativa que conviene conocer

`'no-memory-to-learn'` es un valor de `capabilities().transcription.blocker`; `'slow-transcription'` es un
motivo del evento `transcription-refused`:

| valor | qué significa | qué hacer |
|---|---|---|
| `'no-memory-to-learn'` | Modo privado: Kodec no puede anotar que una configuración le mató la pestaña, así que «muere una vez» pasaría a ser «muere cada sesión». **Sólo se niega cuando el ejecutor efectivo acabaría en WASM** — por WebGPU no hay ni una muerte medida, así que en privado se sigue transcribiendo ahí. | Nada. El dispositivo hace vídeo. |
| `'slow-transcription'` | Medido **durante** la sesión: el reconocimiento cuesta más que el umbral en este aparato, así que el texto llega demasiado tarde para servir. | Nada — se apagó él solo. Escucha `transcription-latency` si quieres saber por cuánto. |

`transcription` lleva además `vetoReason` (`'stall'` \| `'latency'`), para que un veto guardado diga qué
magnitud lo produjo sin analizar prosa, y `riskAccepted` — ver más abajo.

### `transcription-latency`, en cada intervención

Lleva tres magnitudes, y **la distinción entre ellas es todo el asunto**:

- `latencyMs` — lo que la persona esperó de verdad: el silencio de cierre del VAD + **la cola** + la
  inferencia. Es el número que se le muestra a un usuario.
- `deviceCostMs` — la misma medida sin la cola. **Es lo que el guardián juzga**, porque la cola sube
  con la carga del momento: un teléfono reciente que infiere en 2.758–3.612 ms es perfectamente
  utilizable, pero con dos intervenciones encoladas su latencia total llega a 11.436 ms. Vetar con
  eso apagaría la voz por una ráfaga de habla.
- `queueWaitMs` — cuánto se pasó esperando detrás de otras intervenciones. No se juzga, pero si crece a
  lo largo de una sesión, este dispositivo no sigue el ritmo del habla.

Umbral **11.000 ms** con histéresis 2 de 3. ⚠️ Es un número **elegido**, no derivado: 8.000 dejaría
fuera teléfonos recientes que funcionan, y 12.000 dejaría pasar, en la mitad de sus sesiones, el
tipo de teléfono lento para el que existe el veto.

### `latencyMs` y `closedBy` en el transcript

`closedBy` es `'silence'` \| `'max-length'` \| `'flush'`. Merece leerse: un `spokenMs` igual a
`vad.maxUtteranceMs` es un **corte forzado**, no una casualidad.

⚠️ **Un umbral del VAD pegado a su suelo no predice ninguno de los dos resultados.** Una sesión con
el `vadStats.threshold` en el suelo exacto de 0,002 suele cerrar por silencio con normalidad, sin
ningún corte `max-length` — pero también puede tener **cero** cierres por silencio, con todas sus
intervenciones terminando en `max-length` o `flush`. Y un umbral siete veces por encima del suelo
(0,0139) también puede forzar un corte. Un mecanismo candidato, no determinado: `_trackNoise()` sólo
aprende fuera del habla y `_learnFromStuck()` sólo se llama desde dentro de un corte forzado, así
que un `noiseFloor` alto puede ser la **consecuencia** de los cortes forzados, no su causa.

### `allowWasmWorker` — transcribir donde la puerta se niega, sin perder las redes

`false` por defecto: la puerta exige WebGPU para todo el mundo. Pero el criterio es un proxy, y un
proxy deja fuera aparatos que **sí pueden** — a un teléfono sin adaptador WebGPU la puerta le dice
no, y aun así algunos de esos teléfonos hacen inferencias de 9.181–12.993 ms en el worker con **cero
parones de captura**.

```js
await kodec.enableLocalTranscription({ allowWasmWorker: true, language: 'spanish' })
```

**Y sólo se releva ese requisito.** La escalera de memoria agotada y un veto medido por coste de vídeo se
comprueban *antes* y siguen bloqueando, y el guardián en sesión sigue apagando la transcripción si mide el
coste. Ésa es la diferencia con `device: 'wasm'`, que se salta también el veto — un martillo, no un
interruptor. No lo uses para esto.

⚠️ **Lo que aceptas.** En un teléfono así el texto llega 12–25 s tarde. Y en algunos aparatos sin
adaptador cargar los pesos dentro del Worker puede matar la pestaña, llevándose el vídeo. La escalera acota eso a una sesión por dispositivo y origen.

**Promete un Worker, y cumple la promesa.** Si el Worker de inferencia no arranca (una
Content-Security-Policy sin `blob:`, memoria), la transcripción **no** se habilita, en vez de caer al
hilo principal, donde WASM bloquearía el vídeo durante cada inferencia entera: la promesa resuelve
`false`, un `error` con `code: 'wasm-needs-worker'` trae `workerFailedBecause` y
`workerBlockedByCsp`, y `transcriptionLoad.reason` es `'needs-worker'`.

Si lo usas, **guarda `riskAccepted`**: tanto la puerta como `capabilities().transcription` traen
`riskAccepted: 'allowWasmWorker'`. Sin él, una sesión de un aparato sin adaptador que transcribe es
indistinguible en tus datos de una que tiene WebGPU. Y pasa la misma opción a `capabilities()`, o el
diagnóstico describirá otra configuración que la que vas a montar.

### `transcriptionStats`: tres campos que conviene conocer

- `transcriber.lostOnClose` — intervenciones en cola o en curso cuando se paró la sesión, así que
  nunca se transcribieron. Se cuentan en el mismo tick de `stop()`, y después de `stop()` no sale ningún
  `transcript`. **No** es un fallo, pero **sí** es texto perdido. Parar a mitad de una frase da 1 en un
  aparato sano; un valor que crece con la cola dice que este dispositivo no sigue el ritmo del habla.
- `workerBlockedByCsp` — `true` sólo cuando el worker no arrancó porque tu CSP prohíbe `blob:`. Va
  separado de `workerFailedBecause` porque es la única causa que se arregla con una línea de configuración
  en vez de con otro dispositivo.
- Y las estadísticas sobreviven a `stop()`, así que la sesión donde el guardián apagó la voz sigue
  siendo explicable.

### 🔴 Si sirves Kodec con una CSP, necesitas `blob:` en `script-src`

No sólo en `worker-src`. `AudioWorklet.addModule()` se rige por `script-src`, y sin él **el worklet de
audio no arranca: pierdes todas las features de audio y el VAD**, en silencio. Ver `MinSpecs.md`.

## Formato del frame binario KPN

**Se sigue construyendo en cada fotograma, y sigue siendo contrato — pero es un transporte que
hoy no consume nadie.** El camino por eventos (`skipWs: true`) nunca pide esta trama: construye su
propio JSON a partir del evento `landmarks` (ver la [Guía de integración](#guía-de-integración)).
Lo que sigue es lo que decodificaría un backend por WebSocket si ese transporte se activa.

**10.240 bytes** fijos por frame. Todos los campos multibyte están en little-endian.

| Desplazamiento | Tamaño | Campo | Tipo |
|----------------|--------|-------|------|
| 0 | 4 | magic `KPN\x00` | bytes |
| 4 | 4 | seq | uint32 |
| 8 | 8 | timestamp (segundos Unix) | float64 |
| 16 | 1 | face_detected | uint8 |
| 17 | 1 | gamma_applied | uint8 (0 = fotograma en bruto, 1 = corrección γ aplicada) |
| 18 | 1 | gamma_u8 | uint8 (γ codificada: `val = u8/255×3.9+0.1`; 0 si no se aplicó) |
| 19 | 1 | versión de cable (5; **0 = trama anterior al versionado**) | uint8 |
| 20 | 5.736 | cara: 478 landmarks × (x, y, z) | float32[1434] |
| 5.756 | 12 | euler facial: pitch, yaw, roll (radianes) | float32[3] |
| 5.768 | 12 | rPPG: solo G (R=B=0, señal cardíaca canal verde, normalizado 0–1) | float32[3] |
| 5.780 | 872 | **bloque de audio** (detalle abajo) | — |
| 6.652 | 208 | blendshapes faciales 52× (orden de MediaPipe: `_neutral` primero) | float32[52] |
| 6.860 | 1 | hand_count (0–2) | uint8 |
| 6.861 | 3 | relleno | — |
| 6.864 | 512 | mano[0]: lateralidad(1)+relleno(3)+confianza(4)+norm_lm(252)+world_lm(252) | — |
| 7.376 | 512 | mano[1]: misma estructura, ceros si ausente | — |
| 7.888 | 1 | body_detected | uint8 |
| 7.889 | 3 | relleno | — |
| 7.892 | 528 | landmarks corporales norm.: 33 × (x, y, z, visibilidad) | float32[132] |
| 8.420 | 396 | landmarks corporales mundo: 33 × (x, y, z) en metros | float32[99] |
| 8.816 | 20 | rPPG regional: frente, mejilla izq., mejilla der., nariz, mentón | float32[5] |
| 8.836 | 1 | estado del AGC de audio — 0=desconocido, 1=apagado, 2=activo | uint8 |
| 8.837 | 1 | estado de la supresión de ruido — misma codificación | uint8 |
| 8.838 | 1 | estado de la cancelación de eco — misma codificación | uint8 |
| 8.839 | 1 | fiabilidad del audio — 1 sólo si AGC, NS **y** EC están los tres demostrablemente apagados | uint8 |
| 8.840 | 1 | estado del modelo de cara — 0=desconocido, 1=apagado, 2=activo. Siempre activo | uint8 |
| 8.841 | 1 | estado del modelo de manos — misma codificación | uint8 |
| 8.842 | 1 | estado del modelo de cuerpo — misma codificación | uint8 |
| 8.843 | 1 | relleno | uint8 |
| 8.844 | 1 | delegado — 0=desconocido, 1=CPU, 2=GPU | uint8 |
| 8.845 | 1 | ruta de captura — 0=desconocida, 1=mstp, 2=rvfc | uint8 |
| 8.846 | 2 | tasa medida ×100 — **0 significa «aún sin medir», no «cero fps»** | uint16 |
| 8.848 | 2 | fotogramas perdidos en la última ventana de ~1 s | uint16 |
| 8.850 | 2 | fotogramas perdidos desde `start()` (satura en 65.535) | uint16 |
| 8.852 | 1.384 | reservado (a ceros, ignorado al decodificar, cubierto por el CRC) | — |
| 10.236 | 4 | CRC32 (IEEE 802.3, sobre bytes 0–10.235) | uint32 |

**Detalle del bloque de audio** (872 bytes, desplazamiento 5.780):

| Sub-desplazamiento | Tamaño | Campo | Forma |
|--------------------|--------|-------|-------|
| +0 | 320 | energías del banco de filtros mel logarítmico (80–7.600 Hz) | float32[80] |
| +320 | 160 | coeficientes MFCC | float32[40] |
| +480 | 160 | delta MFCC (diferencia de primer orden) | float32[40] |
| +640 | 160 | delta-delta MFCC (diferencia de segundo orden) | float32[40] |
| +800 | 12 | tono: f0_hz, sonoridad (0/1), hnr_db | float32[3] |
| +812 | 8 | prosódico: jitter, shimmer | float32[2] |
| +820 | 20 | espectral: centroide_hz, dispersión_hz, rolloff_hz, flujo, planicidad | float32[5] |
| +840 | 20 | formantes: f1_hz, f2_hz, f3_hz, bw1_hz, bw2_hz | float32[5] |
| +860 | 12 | legado: energía (RMS), ZCR, VAD (0,0 o 1,0) | float32[3] |

Las características de audio se extraen de una ventana de análisis de 2.048 muestras (~43 ms a 48 kHz) mediante un AudioWorklet integrado. El worklet accede al track del `MediaStream` existente — no se activa ninguna solicitud de permiso adicional. El audio en bruto nunca abandona el dispositivo.

**Detalle del slot de mano** (512 bytes cada uno, siempre dos slots presentes):

| Sub-desplazamiento | Tamaño | Campo |
|--------------------|--------|-------|
| 0 | 1 | lateralidad: `0`=Izquierda, `1`=Derecha, `255`=ausente |
| 1 | 3 | relleno |
| 4 | 4 | confianza de lateralidad float32 |
| 8 | 252 | 21 landmarks de mano × (x, y, z) float32 — `x`,`y` en [0,1]; `z` en unidades de ancho |
| 260 | 252 | 21 landmarks mundo × (x, y, z) float32 — metros, origen en muñeca |

Si el indicador de detección de un bloque es `0`, ese bloque son todo ceros.

---

## El transporte por WebSocket (futuro)

**El camino de hoy no abre ninguna conexión de red.** Kodec corre como `new Kodec('', { skipWs:
true })`: no manda audio ni vídeo a ningún sitio, sólo emite eventos con vectores ya derivados, y
es el integrador quien decide qué hacer con ellos (agruparlos, enviarlos a su propio backend).

Lo que sigue describe lo que viajaría **si conectas Kodec a un backend por
WebSocket** (`skipWs: false` más una URL real) — el transporte futuro, sin fecha, al que
pertenece el formato KPN.

Se enviarían las tramas KPN y, si la transcripción está activa, el texto transcrito. Ningún audio
ni vídeo en bruto sale del navegador: solo vectores de características ya calculados. Los modelos
de MediaPipe que hayas activado y el pipeline DSP del AudioWorklet corren igual, se use o no ese
WebSocket.

---

## Servidor WebSocket (Python)

**Esto documenta el transporte WS futuro, y el paquete no incluye ningún servidor.** El fragmento
de abajo es un decodificador mínimo de referencia del
[Formato del frame binario KPN](#formato-del-frame-binario-kpn). Un integrador no necesita nada de
esto para usar Kodec hoy: ver la [Guía de integración](#guía-de-integración) para el camino por
eventos.

Las claves del diccionario que devuelve son las mismas que en la versión inglesa de este documento;
sólo se traducen los comentarios.

Instalar dependencias:
```
pip install websockets numpy
```

Receptor mínimo — decodifica una trama KPN tal como lo haría un backend por WebSocket, si hay uno conectado:

```python
import asyncio, struct, zlib
import numpy as np
import websockets

FRAME_SIZE = 10240
MAGIC      = b'KPN\x00'
_AQ        = {0: 'unknown', 1: 'off', 2: 'on'}   # estado del procesado de audio; 0 = nada declarado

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

    # Bloque de audio (desplazamiento 5780, 872 bytes)
    mel         = np.frombuffer(raw[5780:6100],  dtype=np.float32).copy()        # (80,)
    mfcc        = np.frombuffer(raw[6100:6260],  dtype=np.float32).copy()        # (40,)
    delta       = np.frombuffer(raw[6260:6420],  dtype=np.float32).copy()        # (40,)
    ddelta      = np.frombuffer(raw[6420:6580],  dtype=np.float32).copy()        # (40,)
    pitch       = np.frombuffer(raw[6580:6592],  dtype=np.float32).copy()        # [f0, voiced, hnr]
    prosodic    = np.frombuffer(raw[6592:6600],  dtype=np.float32).copy()        # [jitter, shimmer]
    spectral    = np.frombuffer(raw[6600:6620],  dtype=np.float32).copy()        # [centroide, dispersión, rolloff, flujo, planicidad]
    formants    = np.frombuffer(raw[6620:6640],  dtype=np.float32).copy()        # [f1, f2, f3, bw1, bw2]
    audio_leg   = np.frombuffer(raw[6640:6652],  dtype=np.float32).copy()        # [energía, zcr, vad]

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
    rppg_rgn   = np.frombuffer(raw[8816:8836], dtype=np.float32).copy()  # [frente, mejilla izq., mejilla der., nariz, mentón]
    aq         = raw[8836:8840]                                          # agc, ns, ec, trust
    models     = raw[8840:8843]                                          # cara, manos, cuerpo — misma codificación 0/1/2
    delegate   = raw[8844]                                               # 0=desconocido 1=CPU 2=GPU
    fps        = struct.unpack_from('<H', raw, 8846)[0] / 100 or None     # None = sin medir
    # bytes 8852..10236 reservados (a ceros) — se saltan; el CRC los cubre igualmente

    return {
        'seq': seq, 't': ts, 'face': face,
        'landmarks':  face_lm,      # (478, 3)
        'euler':      face_euler,   # [pitch, yaw, roll] radianes
        'rppg':       rppg,         # [0, G, 0] — sólo canal verde (global)
        'rppg_regions': {           # canal verde por región (ROI por landmarks)
            'forehead':    rppg_rgn[0], 'left_cheek':  rppg_rgn[1],
            'right_cheek': rppg_rgn[2], 'nose':        rppg_rgn[3], 'chin': rppg_rgn[4],
        },
        'audio_quality': {          # 0=unknown, 1=off, 2=on
            'agc': _AQ[aq[0]], 'ns': _AQ[aq[1]], 'ec': _AQ[aq[2]],
            'trust': bool(aq[3]),   # False -> energy/shimmer no comparables entre sesiones
        },
        'models': {                 # 0=unknown, 1=off, 2=on — 'off' es «no miré», no «no encontré nada»
            'face': _AQ[models[0]], 'hands': _AQ[models[1]], 'body': _AQ[models[2]],
        },
        'capture_quality': {
            'delegate': {0: 'unknown', 1: 'CPU', 2: 'GPU'}.get(delegate, 'unknown'),
            'fps':      fps,        # None = aún sin medir, nunca «cero fps»
        },
        'gamma':      {'applied': gamma_applied, 'val': gamma_val},
        'mel':        mel,          # (80,)  energías mel logarítmicas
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
        'blendshapes': blendshapes, # (52,) 0–1, orden de MediaPipe (_neutral primero)
        'hand_count': hand_count,
        'hands':      hands,
        'body':       body,
        'body_norm':  body_norm,    # (33, 4) x,y,z,visibilidad
        'body_world': body_world,   # (33, 3) metros
    }

async def handler(ws):
    async for raw in ws:
        if not isinstance(raw, bytes):
            continue
        frame = decode_kpn(raw)
        if frame is None:
            continue
        # tu lógica aquí

async def main():
    async with websockets.serve(handler, 'localhost', 8080):
        await asyncio.Future()

asyncio.run(main())
```

---

## Señales

Lo que se tendría tras decodificar un frame KPN, si un backend por WebSocket lo consume. En el
camino de eventos que se usa hoy, las mismas señales de cara y audio llegan por los eventos
`landmarks` y `packet` documentados más arriba.

| Señal | Forma | Descripción |
|-------|-------|-------------|
| `landmarks` | `(478, 3)` | Landmarks faciales. **`x` e `y` son fracciones del fotograma [0, 1]; `z` no.** Ver más abajo |
| `blendshapes` | `(52,)` | Puntuaciones de blendshape 0–1 en el orden de MediaPipe (`_neutral`, browDownLeft … noseSneerRight) |
| `euler` | `(3,)` | Orientación de la cabeza — pitch, yaw, roll en radianes (Euler ZYX) |
| `rppg` | `(3,)` | Señal cardíaca global del canal verde — `rppg[1]` es el valor significativo; `rppg[0]` y `rppg[2]` son siempre 0 |
| `rppg_regions` | `dict` | Señal cardíaca del canal verde por región: `forehead`, `left_cheek`, `right_cheek`, `nose`, `chin` — cada una normalizada [0, 1] |
| `gamma` | `dict` | `{'applied': bool, 'val': float}` — metadatos de corrección γ del fotograma |
| `audio_quality` | `dict` | `agc`, `ns`, `ec` como `'unknown'` / `'off'` / `'on'`, y `trust` — `True` sólo si los tres están demostrablemente apagados. Condiciona a él los features de intensidad absoluta (`energy`, `shimmer`) |
| `models` | `dict` | `face`, `hands`, `body` como `'unknown'` / `'off'` / `'on'`. `'off'` significa que el modelo no corrió, no que no encontrara nada |
| `capture_quality` | `dict` | `delegate` (`'CPU'` / `'GPU'` / `'unknown'`) y `fps` medidos — `None` significa aún sin medir, nunca cero fps |
| `mel` | `(80,)` | Energías del banco de filtros mel logarítmico, 80 bandas 80–7.600 Hz |
| `mfcc` | `(40,)` | Coeficientes MFCC (DCT del mel logarítmico) |
| `delta` | `(40,)` | Diferencia MFCC de primer orden (velocidad) |
| `ddelta` | `(40,)` | Diferencia MFCC de segundo orden (aceleración) |
| `f0` | escalar | Frecuencia fundamental en Hz; 0 si no hay sonoridad |
| `voiced` | bool | Indicador de sonoridad |
| `hnr` | escalar | Relación armónicos-ruido en dB |
| `jitter` | escalar | Aperiodicidad de YIN, no jitter del período (menor = más periódico; 0 sin voz — filtra por `voiced`) |
| `shimmer` | escalar | Variación de amplitud ciclo a ciclo |
| `centroid` | escalar | Centroide espectral en Hz |
| `spread` | escalar | Dispersión espectral (desv. típica) en Hz |
| `rolloff` | escalar | Frecuencia por debajo de la cual se concentra el 85% de la energía espectral, en Hz |
| `flux` | escalar | Flujo espectral (cambio frame a frame) |
| `flatness` | escalar | Planicidad espectral (entropía de Wiener, 0–1) |
| `f1` / `f2` / `f3` | escalar | Frecuencias de formantes en Hz (basadas en LPC) |
| `bw1` / `bw2` | escalar | Anchos de banda de formantes en Hz |
| `energy` | escalar | Amplitud RMS |
| `zcr` | escalar | Tasa de cruces por cero |
| `vad` | bool | Actividad de voz |
| `hands[i]['landmarks']` | `(21, 3)` | Landmarks de mano — mismo convenio que la cara: `x`,`y` en [0, 1], `z` en unidades de ancho relativas a la muñeca |
| `hands[i]['world']` | `(21, 3)` | Landmarks de mano en metros, origen en la muñeca |
| `hands[i]['handedness']` | `str` | `'Left'` (izquierda) o `'Right'` (derecha), desde la perspectiva de la cámara |
| `body_norm` | `(33, 4)` | Landmarks corporales — `x`,`y` en [0, 1], `z` en unidades de ancho relativas a las caderas, más una puntuación de visibilidad |
| `body_world` | `(33, 3)` | Landmarks corporales en metros, origen en la cadera |

### ⚠️ Cómo leer `z` — equivocarse aquí sale caro

Kodec pasa las coordenadas de MediaPipe tal cual, lo que significa:

- **`x` es una fracción del ANCHO del fotograma e `y` una fracción de su ALTO**, ambas en torno
  a [0, 1]. Están normalizadas contra denominadores *distintos*, así que un par de landmarks solo
  es isótropo después de multiplicar por la resolución real.
- **`z` NO está en [0, 1].** Es un desplazamiento en profundidad en unidades de **ancho** de
  imagen, centrado cerca de la cabeza (cara) o de la muñeca y las caderas (manos y cuerpo), y
  **es negativo con normalidad**.

Equivocarse aquí es silencioso y caro: tratar `z` como espacio de imagen normalizado **degrada
cualquier modelo aguas abajo** entrenado con el convenio real. No falla nada — el modelo
simplemente empeora sin avisar.

Como `z` escala con el ancho mientras `y` escala con el alto, **no se puede reconstruir un
espacio relativo al bbox sin conocer la resolución**, y `z` acaba comprimido por H/W si se supone
un fotograma cuadrado. Por eso el evento `landmarks` lleva un bloque `meta` que declara la
resolución y el convenio — ver [El evento `landmarks`](#el-evento-landmarks).
