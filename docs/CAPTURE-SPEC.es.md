# Spec de captura de audio (features afectivas)

kodec **no** abre el micrófono: recibe el `MediaStream` ya configurado en
`kodec.start(stream)`. Por eso las constraints de captura son responsabilidad del
**integrador** (quien llama a `getUserMedia`), no de kodec.

## Regla dura: AGC / NS / EC en `false`

El audio para features afectivas (intensidad→arousal, jitter/shimmer, prosodia) debe
capturarse **sin** procesado del navegador:

```js
const stream = await navigator.mediaDevices.getUserMedia({
  video: true,
  audio: { autoGainControl: false, noiseSuppression: false, echoCancellation: false },
});
```

Por qué:

- **AGC** (control automático de ganancia) aplana la dinámica → destruye la señal de
  intensidad/arousal.
- **NS** (supresión de ruido) y **EC** (cancelación de eco) introducen artefactos
  espectrales que contaminan jitter/shimmer/HNR.

**No** basta con abrir un `AudioContext` a un `sampleRate` custom (16 kHz) y confiar en
que Chrome desactive su cadena AEC/NS/AGC como efecto colateral: es un comportamiento
no especificado y no portable a otros navegadores. **Pide las constraints explícitas.**

## Verificación

kodec inspecciona la pista al recibirla y lee
`track.getSettings()`. No puede reconfigurar la pista (no es suya) — solo medir y avisar.
El integrador debe corregir el `getUserMedia`.

**Son tres estados, no dos.** `getSettings()` puede devolver `true`, `false`, o **no
devolver la clave**:

| Valor | Significado | Codificación en la trama |
|---|---|---|
| clave ausente | `unknown` — el navegador no informa | `0` |
| `false` | `off` — apagado y confirmado | `1` |
| `true` | `on` — activo | `2` |

`unknown` no es un caso exótico: **es lo que devuelve WebKit**, que no implementa la
constraint `autoGainControl` ([bug 204444](https://bugs.webkit.org/show_bug.cgi?id=204444),
abierto). Tratarlo como "apagado" haría pasar por comparables unas sesiones de iOS que no
lo son.

El cero significa *ausente*, nunca un estado afirmativo: una trama de un cliente anterior a
este bloque llega con esos bytes a cero, y un área a ceros no debe afirmar "AGC apagado".

**Eventos y campos:**

- `audio-quality` — se emite **siempre** al abrir la pista, con `{agc, ns, ec, trust}`.
- `audio-processing-on` — se mantiene por compatibilidad; solo se dispara si algo está
  explícitamente en `true`.
- `kodec.audioQuality` — getter con el estado actual.
- En cada trama KPN, offsets 8.836–8.839; un decodificador de la trama lo expone como
  `audio_quality`.

**`trust`** es `true` en el evento y en el getter (`1` en la trama) solo si los **tres** están demostrablemente en `off`, porque los tres
dañan la señal: el AGC destruye la intensidad, y NS y EC introducen artefactos espectrales
que contaminan `jitter`/`shimmer`/`HNR` (§ arriba). Cualquier consumidor que use `energy`,
`shimmer` o el arousal derivado de ellos **debe** condicionarlo a `audio_quality.trust`.

⚠️ `trust: true` cubre solo la capa del navegador. `getSettings()` no ve el AGC por hardware
de un manos libres Bluetooth, los *enhancements* de micrófono de Windows ni el Voice
Isolation de macOS/iOS que el usuario activa desde el Centro de Control. No es una garantía
de la cadena completa.

## Transporte y token de sesión

- **Transporte:** lo que viaje por WebSocket (tramas KPN y, si transcribes, el texto) debe ir por **`wss://`**. Sobre `ws://` no-localhost,
  kodec avisa (`insecure-transport`).
- **Token de sesión:** cuando el servidor lo exige, el consentimiento y la sesión viajan
  en un **token firmado por el servidor** (no falsificable). Se pasa al construir kodec
  (`new Kodec(endpoint, { skipWs: false, token })`) o con `kodec.setSessionToken(token)`; kodec lo
  adjunta como `?token=` en el handshake del WS. La autorización real es el token.
