# Qué sale del dispositivo, y qué no

Kodec captura cámara y micrófono. Este documento dice **exactamente** qué abandona el navegador en
cada modo, para que puedas responder a tu responsable de protección de datos sin leer el código.

Todo lo que sigue es verificable en `kodec.js`: se indica el punto del código en cada caso.

---

## Lo primero, porque condiciona todo lo demás

**Los landmarks faciales son datos biométricos derivados.** Kodec no envía imágenes, pero sí envía
**478 puntos 3D de la geometría de una cara** y 52 coeficientes de expresión, treinta veces por
segundo. Bajo el RGPD europeo eso es dato personal, y si se usa para identificar a alguien entra en
el artículo 9 (categorías especiales). En Illinois, Texas o Washington, la BIPA y sus equivalentes
tienen definiciones propias que pueden alcanzarlo.

Que no sea una fotografía **no lo saca del ámbito**. Planifica el consentimiento, la base jurídica y
la retención como lo harías con cualquier dato biométrico. Este documento te dice qué se transmite;
qué puedes hacer con ello depende de tu jurisdicción y de tu caso de uso.

---

## Los dos modos, en orden de lo que exponen

Kodec no tiene ningún modo que transmita audio crudo: ni la forma de onda ni muestras PCM salen
del dispositivo en ninguna configuración.

### 1. KPN por WebSocket — sólo si lo activas

Por defecto (`skipWs: true`, desde la 5.0.0) Kodec no abre ninguna conexión y no transmite nada por
sí mismo: emite eventos dentro de la página (ver el resumen). Lo que sigue describe lo que sale si el
integrador abre el WebSocket con `skipWs: false` y un endpoint.

**Sale:** una trama binaria de 10.240 bytes por fotograma (~2,46 Mbit/s a 30 fps) con:

| Bloque | Contenido |
|---|---|
| Cara | 478 landmarks 3D, 52 blendshapes (orden de MediaPipe), pose de cabeza (pitch, yaw, roll, en radianes) |
| rPPG | 6 escalares del canal verde (frente, mejillas, nariz, mentón) — la señal cardíaca |
| Audio | mel, MFCC, deltas, tono, formantes, jitter, shimmer, HNR, energía, VAD |
| Manos y cuerpo | sólo si los activas; apagados por defecto |
| Estado | delegado, ruta de captura, tasa medida, calidad de audio, qué modelos corrieron |

**No sale:** ni un píxel de vídeo, ni una muestra de audio. El fotograma se procesa en un
`OffscreenCanvas` y se descarta; el audio pasa por el `AudioWorklet` y sólo salen los coeficientes.

⚠️ **Las features de audio no son texto, pero describen la voz.** El tono, los formantes, el jitter
y el shimmer son características de la voz de una persona concreta.

🔴 **Una versión anterior de este documento decía «no permiten reconstruir lo que dijo». Eso era un
sobreclaim y se retira.** El bloque de audio de la trama no lleva sólo escalares: lleva un
**espectrograma log-mel de 80 bandas entre 80 y 7.600 Hz**, calculado sobre bloques contiguos de 2.048
muestras —unos 23 por segundo a 48 kHz— más f0, tres formantes, energía y 40 MFCC con sus deltas
(`kodec.js`, `_extract()` del AudioWorklet).

Un log-mel de 80 bandas es exactamente la representación que los vocoders de síntesis de voz invierten
a audio audible, y f0 más F1/F2/F3 más energía es el flujo de un vocoder de formantes clásico. Con
bloques de 43 ms sin solape la calidad de una reconstrucción sería mala, pero **no se puede excluir que
parte del contenido resulte inteligible**. Lo honesto:

> La trama **no transmite la forma de onda**, así que no hay una grabación que reproducir. Pero
> transmite un espectrograma de la voz suficientemente detallado como para que **una reconstrucción
> parcial del contenido no pueda descartarse**. Trátala como dato de voz, no como métrica agregada.

Si tu tratamiento necesita sostener que el contenido es irrecuperable, hay dos vías y las dos son
decisión tuya: no activar el bloque de audio, o pedirnos una variante degradada (menos bandas, mayor
salto entre bloques, sin deltas). Con la configuración de hoy, esa afirmación no se sostiene.

### 2. Transcripción local — no sale audio

`enableLocalTranscription()` ejecuta Whisper **en el navegador**. El audio no se transmite a
ninguna parte; lo que sale es el texto, en el evento `transcript`, para que tú decidas qué hacer
con él. Es la opción a elegir si necesitas palabras y no quieres mover voz.

**Si además está abierto el WebSocket opcional** (`skipWs: false` con un endpoint), cada intervención
transcrita se envía también por él, como mensaje JSON con el texto y sus metadatos (tiempos de habla,
idioma, confianza del modelo), al mismo tiempo que se emite el evento (`kodec.js`, el
`#ws.send(JSON.stringify(msg))` del transcript). Con `skipWs: true` no se envía nada.

Tiene un coste de cómputo. La inferencia corre en un Worker dedicado y no bloquea el hilo principal;
sólo en el camino de respaldo, cuando el worker no puede arrancar (`transcriptionStats.usesWorker:
false`), corre en el hilo principal y lo bloquea mientras dura, lo que congela el vídeo.

---

## Lo que sale aunque no lo pidas: las descargas de terceros

**Con la configuración por defecto, cada sesión descarga pesos de modelos de servidores que no son
tuyos.** Eso revela a esos terceros la dirección IP del usuario y un patrón de uso, aunque ningún
dato capturado les llegue.

| Qué se descarga | De dónde, por defecto |
|---|---|
| Runtime WASM de MediaPipe y los `.task` | `cdn.jsdelivr.net` y `storage.googleapis.com` |
| transformers.js (sólo con transcripción) | `cdn.jsdelivr.net` |
| Binarios de onnxruntime-web (sólo con transcripción) | `cdn.jsdelivr.net` (`onnxruntime-web`); se redirige con `wasmPaths` |
| Pesos de Whisper (sólo con transcripción) | `huggingface.co` → redirige a `*.hf.co` |
| Modelo Silero VAD, `silero_vad_v5.onnx` (sólo con la opción `sileroVad`) | `cdn.jsdelivr.net` (`@ricky0123/vad-web@0.0.30`); se redirige con `sileroVad.url` |

**Se puede cerrar del todo.** Apunta `visionUrl`, `wasmUrl`, las URL de los modelos,
`transformersUrl`, `modelHost` y `wasmPaths` a tu propio origen y la CSP se reduce a `'self'`. La
receta está en `MinSpecs.md`, sección *Content Security Policy*.

Para un despliegue sensible a la privacidad, esto no es opcional: es la diferencia entre «el audio
no sale» y «no sale nada».

⚠️ **Estas descargas pueden ocurrir antes de que haya sesión.** `Kodec.prepare()` carga los modelos
sin cámara ni micrófono, y con `level: 'cache'` sólo llena las cachés del navegador (la HTTP para la
cara, `transformers-cache` para la voz). No captura nada, pero sí hace esas peticiones a terceros y
escribe en el dispositivo: si tu aviso de privacidad las condiciona a que la persona empiece, llama a
`prepare()` después de ese momento, no al cargar la página.

---

## Dos límites que conviene conocer antes de prometer nada

### El transporte no está cifrado por ti

Kodec abre el WebSocket que le des. Si le das `ws://` en claro, las features y el texto transcrito viajan
sin cifrar. El códec avisa (`insecure-transport`) cuando el endpoint no es
`wss://` ni localhost, pero **no puede impedirlo**. En producción, `wss://`.

### `audio_quality.trust` no cubre todo el camino

Kodec pide desactivar el control automático de ganancia y declara en cada trama si lo consiguió.
Pero eso sólo ve **la capa del navegador**: no detecta el AGC de unos auriculares Bluetooth, las
mejoras de micrófono de Windows ni el Aislamiento de voz de macOS/iOS.

En iOS es directamente `unknown`, porque WebKit no implementa esa restricción. **`unknown` no es
«apagado»** — es «no se sabe», y por eso el campo tiene tres estados y no dos.

---

## Cuatro opciones cargan CÓDIGO, y conviene saber cuáles

Este documento y `MinSpecs.md` recomiendan redirigir varias URLs a tu propio origen —es lo correcto
para cerrar la fuga de metadatos a los CDN— y conviene saber que **cuatro de ellas ejecutan
código con los privilegios de tu página**:

| opción | qué carga | privilegio |
|---|---|---|
| `visionUrl` | el módulo de MediaPipe | **código, en el hilo principal** |
| `wasmUrl` | el runtime WASM de MediaPipe y su cargador `.js` | **código, en el hilo principal** |
| `transformersUrl` | transformers.js | **código**: en el worker, y en el hilo principal si el worker no arranca — que es un camino normal |
| `wasmPaths` | los binarios de onnxruntime… y su `.mjs` de pegamento | **código**, dentro del worker |
| `modelHost`, `faceModel`/`handModel`/`poseModel`, `sileroVad.url` | pesos de modelos | datos: superficie menor |
| ⚠️ **`sileroVad.url` se olvida fácil** | el `.onnx` de Silero (2,2 MB) | inclúyelo en la receta de autohospedaje de `MinSpecs.md`: con todo lo demás en tu origen y `sileroVad` activo, esa descarga **sí** sale al CDN |
| `endpoint` | — | quien lo controle recibe el flujo entero **y el token de sesión** |

**Fíjalas en tu build.** Nunca las tomes de una query string, de una configuración remota editable ni de
nada que no controles: quien decida esas URLs decide qué código corre en tu página. No es un fallo del
paquete —es lo que significa poder autohospedar— pero merecía estar escrito.

---

## Retención: no es cosa de Kodec

**Nada de lo capturado se guarda.** Una vez transmitida una trama, el códec se olvida de ella: no hay
buffer de sesión, ni cola en disco, ni copia de respaldo de los landmarks o del audio.

⚠️ **Pero «Kodec no almacena nada» era falso tal cual, y se corrige.** Hay cuatro cosas que sí quedan en
el terminal, ninguna con datos de la persona, y las cuatro se declaran aquí porque escribir en el
dispositivo hay que declararlo aunque sea estrictamente necesario:

| qué | dónde | qué contiene | cómo se borra |
|---|---|---|---|
| El registro de la escalera de memoria | `localStorage`, clave `kodec.stt.v4` | Sólo hechos del **aparato**: si una configuración le mató la pestaña y con qué binario, el peor parón y la peor latencia medidos, la versión mayor del navegador, y marcas de tiempo de cuándo se intentó cargar el modelo. **Ni texto, ni tiempos de habla, ni identificadores de persona** | `forgetMemoryLimit()` borra la clave entera |
| El identificador de pestaña | `sessionStorage`, clave `kodec.stt.tab` | Un identificador aleatorio (UUID) de **esta pestaña**, para que dos pestañas de la misma aplicación no se pisen el registro de la fila anterior. Se escribe la primera vez que se usa la escalera de memoria. **Ni datos de la persona ni del aparato** | Desaparece al cerrar la pestaña (sobrevive a una recarga). `forgetMemoryLimit()` **no** lo toca |
| Los pesos del modelo de voz y el runtime de inferencia | Cache Storage del navegador, caché `transformers-cache`. La escribe transformers.js al cargar y, cuando pre-descarga (nunca en Safari/iOS), **también Kodec**, que descarga ahí los ficheros antes de cargarlos | ~145 MB de pesos de Whisper, y el `.wasm` y el `.mjs` de onnxruntime-web. No es dato personal, pero **delata que este origen usó, o preparó, transcripción** | El navegador, o el usuario borrando datos del sitio. `forgetMemoryLimit()` **no** lo toca |
| El transcript acumulado de la sesión | **memoria**, no disco | El texto literal y sus tiempos de habla, para que el integrador pueda componer su envío al cierre de la sesión. **Sobrevive a `stop()` a propósito**, porque ahí es donde se pide | `forgetSessionSpeech()`, o `sessionSpeech({ consume: true })`, que lo devuelve y lo suelta |

🔴 **El último, el transcript acumulado, es el que hay que mirar dos veces.** Retenerlo es deliberado —el envío de cierre
se compone después de cerrar la sesión— pero es contenido literal de lo que alguien dijo, y hasta la
2.1 no había forma pública de soltarlo: se quedaba legible hasta el siguiente `start()` o hasta que el
recolector pasara. **Si tu política tiene un plazo de retención, llama a `forgetSessionSpeech()`
cuando hayas compuesto tu envío.** No lo hacemos automáticamente porque no sabemos cuándo has terminado
con él.

Todo lo relativo a retención, borrado y acceso ocurre **en tu backend**, con lo que tú decidas
guardar. Si tu política es «no persistimos biometría», puedes cumplirla: nada en el cliente te
obliga a escribir.

---

## Resumen para la ficha de tratamiento

| Modo | Qué se transmite | ¿Reconstruye a la persona? |
|---|---|---|
| **Eventos** (por defecto) | Nada sale por Kodec: emite eventos en la página y sale lo que el integrador envíe de ellos | Depende de lo que el integrador envíe |
| **KPN por WebSocket** (sólo con `skipWs: false`) | Geometría facial, expresión, señal cardíaca y un **espectrograma log-mel de 80 bandas** de la voz | No reconstruye la imagen. **De la voz, no se puede descartar una reconstrucción parcial del contenido** — ver la sección de la trama. Y es dato biométrico derivado |
| **Transcripción local** | Texto, no audio — por el evento `transcript` y, si el WebSocket opcional está abierto, también por él | Depende de lo que se diga. El texto **se acumula en memoria** y sobrevive a `stop()`: ver Retención |

En todos: **ninguna imagen ni audio crudo sale nunca del dispositivo.** Y el espectrograma de la
trama KPN **necesita WebSocket**, que el camino por eventos (`skipWs: true`, el de por defecto) no abre. En ese camino
Kodec no transmite nada por sí mismo: emite eventos dentro de la página —`landmarks` (landmarks,
blendshapes y su bloque `meta`), `packet` (pose de cabeza, una **señal de pulso rPPG del canal verde
de la cara**, global y por región, y features escalares de audio) y, con transcripción, `transcript`—
y lo que sale del dispositivo es lo que el integrador decida enviar de ellos.

⚠️ **Una corrección de este mismo documento**, anotada aquí porque una ficha de tratamiento hecha con la versión anterior estaría infra-clasificando
el dato: decía que la trama «no permite reconstruir lo que dijo» —ver por qué no se sostiene.

---

> Este documento describe el comportamiento técnico del cliente, verificable en el código. **No es
> asesoramiento legal** y no sustituye la evaluación de impacto que tu organización necesite: la
> calificación de estos datos y la base jurídica aplicable dependen de tu jurisdicción, de para qué
> los uses y de a quién se los captures.
