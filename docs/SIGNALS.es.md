# Referencia de Señales KPN

Todas las señales que Kodec captura, empaquetadas en un frame KPN fijo de 10.240 bytes a hasta 30 fps. Ningún video ni audio en bruto abandona el dispositivo — solo características derivadas.

> **Cómo leer las columnas «afectivas».** Resumen lo que la literatura científica asocia a cada
> señal, como orientación sobre lo que un modelo podría aprender de ella. No son capacidades de
> Kodec: Kodec entrega medidas, no infiere ninguna emoción ni estado, y no tiene capacidad diagnóstica.

---

## Contenido

1. [Landmarks Faciales — Lista de Prioridades Afectivas](#1-landmarks-faciales--lista-de-prioridades-afectivas)
2. [Blendshapes — las 52 puntuaciones de MediaPipe](#2-blendshapes--las-52-puntuaciones-de-mediapipe)
3. [Landmarks de Mano — Los 21 por mano](#3-landmarks-de-mano--los-21-por-mano)
4. [Landmarks Corporales / Cinemáticos — Los 33 completos](#4-landmarks-corporales--cinemáticos--los-33-completos)
5. [Características de Audio — Conjunto Completo](#5-características-de-audio--conjunto-completo)

---

## 1. Landmarks Faciales — Lista de Prioridades Afectivas

MediaPipe FaceLandmarker devuelve **478 landmarks** como `(x, y, z)`: `x` e `y` van normalizadas a la imagen (`[0,1]` de su ancho y su alto); `z` **no** — es un desplazamiento de profundidad en unidades del ancho de la imagen, y a menudo negativo. No se necesitan los 478 para trabajo afectivo. Los ~65 siguientes cubren todas las unidades de acción FACS relevantes para afecto. Las coordenadas son `(x, y, z)` float32 por landmark en el frame binario a partir del desplazamiento 20.

> **Nota sobre z:** La profundidad es relativa al tamaño facial y la distancia a la cámara — útil para comparaciones relativas (prominencia nasal, profundidad de ceja) pero no como distancia absoluta.

### Región de Cejas — AU1, AU2, AU4 (Ira, Miedo, Preocupación, Concentración)

| Índice | Ubicación | Uso afectivo |
|--------|-----------|--------------|
| 9 | Glabela (entre cejas, base de frente) | Profundidad AU4 — ancla para posición relativa de ceja |
| 10 | Centro de frente | Referencia de elevación AU1+AU2 |
| 52 | Oblicuo interno de ceja izquierda | Contracción del corrugador AU4 (I) |
| 53 | Interno de ceja izquierda | AU4, AU1 (I) |
| 55 | Pico interno de ceja izquierda | AU1 elevación interna de ceja (I) — punto más sensible |
| 63 | Centro-interno de ceja izquierda | Descenso AU4 (I) |
| 65 | Centro de ceja izquierda | Forma general de ceja |
| 66 | Centro-externo de ceja izquierda | Elevación AU2 (I) |
| 70 | Pico externo de ceja izquierda | AU2 elevación externa (I) |
| 105 | Ceja izquierda exterior | Referencia AU2 (I) |
| 107 | Pico del arco de ceja izquierda | Altura combinada AU1+AU2 (I) |
| 282 | Oblicuo interno de ceja derecha | AU4 (D) |
| 283 | Interno de ceja derecha | AU4, AU1 (D) |
| 285 | Pico interno de ceja derecha | AU1 (D) |
| 293 | Centro-interno de ceja derecha | AU4 (D) |
| 295 | Centro de ceja derecha | Forma general (D) |
| 296 | Centro-externo de ceja derecha | AU2 (D) |
| 300 | Pico externo de ceja derecha | AU2 (D) |
| 334 | Ceja derecha exterior | Referencia AU2 (D) |
| 336 | Pico del arco de ceja derecha | Altura combinada AU1+AU2 (D) |

### Región Ocular — AU5, AU6, AU7, AU46 (Sorpresa, Alegría, Miedo, Parpadeo/Fatiga)

El Eye Aspect Ratio (EAR) de 6 puntos es la señal principal. EAR = (‖p2–p6‖ + ‖p3–p5‖) / (2 × ‖p1–p4‖).

| Índice | Ubicación | Uso afectivo |
|--------|-----------|--------------|
| 33 | Comisura externa ojo izquierdo | EAR p1 (I) — extensión horizontal |
| 133 | Comisura interna ojo izquierdo | EAR p4 (I) |
| 144 | Párpado inferior externo izq. | EAR p6 (I) |
| 153 | Párpado inferior interno izq. | EAR p5 (I) |
| 158 | Párpado superior interno izq. | EAR p3 (I) |
| 160 | Párpado superior externo izq. | EAR p2 (I) |
| 263 | Comisura externa ojo derecho | EAR p1 (D) |
| 362 | Comisura interna ojo derecho | EAR p4 (D) |
| 373 | Párpado inferior interno der. | EAR p5 (D) |
| 380 | Párpado inferior externo der. | EAR p6 (D) |
| 385 | Párpado superior interno der. | EAR p3 (D) |
| 387 | Párpado superior externo der. | EAR p2 (D) |

Métricas derivadas del EAR:
- **Parpadeo** — caída del EAR por debajo de ~0,2
- **AU5 (ojos abiertos)** — EAR por encima de la línea base en reposo
- **AU46 (guiño/fatiga)** — supresión asimétrica sostenida del EAR
- **Dirección de mirada** — los landmarks de iris 468–472 (I) y 473–477 (D) están incluidos en el conjunto de 478 puntos

### Región Nasal — AU9 (Asco, Desprecio)

| Índice | Ubicación | Uso afectivo |
|--------|-----------|--------------|
| 1 | Punta nasal | Posición absoluta; referencia de arrugado nasal |
| 4 | Ápex nasal | Profundidad z de la punta (prominencia) |
| 48 | Exterior fosa nasal izquierda | Dilatación AU9 (I) |
| 278 | Exterior fosa nasal derecha | Dilatación AU9 (D) |
| 6 | Puente nasal superior | Elevación del arrugado |
| 197 | Puente nasal medio | Compresión AU9 |

### Región de Mejillas — AU6 (Alegría, Sonrisa Duchenne)

| Índice | Ubicación | Uso afectivo |
|--------|-----------|--------------|
| 50 | Mejilla izquierda | Elevación AU6 (I) — distingue sonrisa genuina de posada |
| 280 | Mejilla derecha | AU6 (D) |
| 187 | Pliegue nasolabial izquierdo | Profundidad AU6 |
| 411 | Pliegue nasolabial derecho | Profundidad AU6 |

### Región de Boca — AU10–AU28 (La mayoría de las emociones)

Esta es la región afectiva de mayor densidad. Estos 20 puntos permiten calcular el Mouth Aspect Ratio (MAR), orientación de comisuras, compresión labial y apertura mandibular.

| Índice | Ubicación | Uso afectivo |
|--------|-----------|--------------|
| 0 | Centro superior del labio superior | Elevación AU10 |
| 13 | Centro interno del labio superior | MAR vertical (arriba) — distancia labios abiertos |
| 14 | Centro interno del labio inferior | MAR vertical (abajo) |
| 17 | Centro inferior del labio inferior | AU16 depresor del labio inferior |
| 37 | Labio superior izquierdo | AU10 (I) |
| 61 | Comisura labial izquierda | AU12/14/15/20 — tractor, hoyuelo, depresor, estiramiento |
| 82 | Labio superior interno izquierdo | Forma labial |
| 84 | Labio inferior izquierdo | AU16 (I) |
| 87 | Labio inferior interno izquierdo | Pliegue / compresión labial |
| 267 | Labio superior derecho | AU10 (D) |
| 291 | Comisura labial derecha | AU12/14/15/20 (D) |
| 311 | Labio superior interno derecho | Forma labial |
| 312 | Labio superior interno derecho-2 | Forma labial |
| 314 | Labio inferior derecho | AU16 (D) |
| 317 | Labio inferior interno derecho | Pliegue / compresión |
| 405 | Labio inferior externo izquierdo | Volumen labial |
| 409 | Labio inferior externo derecho | Volumen labial |

Métricas derivadas:
- **MAR** = `(|13–14| + |82–314| + |87–317|) / (2 × |61–291|)` — apertura mandibular, AU26/27
- **Ángulo de comisura** = vector 61→291 vs línea base — sonrisa (arriba = AU12) vs gesto triste (abajo = AU15)
- **Compresión labial** = `|13–14|` con mandíbula cerrada — AU23/24

### Mandíbula / Mentón — AU26, AU27, AU28

| Índice | Ubicación | Uso afectivo |
|--------|-----------|--------------|
| 152 | Centro del mentón | Magnitud de apertura mandibular |
| 175 | Bajo el mentón | Elevador del mentón AU17 |
| 234 | Comisura mandibular izquierda | Ancho / apretamiento mandibular |
| 454 | Comisura mandibular derecha | Ancho / apretamiento |

---

## 2. Blendshapes — las 52 puntuaciones de MediaPipe

Empaquetados en el frame binario en el desplazamiento 6.652 (208 bytes). Cada uno es un float32 `[0,0–1,0]`. El índice es la posición en el array del frame, en el array `blendshapes` del evento `landmarks` y en `faceBlendshapes[0].categories`: Kodec copia el orden de MediaPipe sin reordenarlo.

⚠️ **Es el orden de MediaPipe, no el de ARKit.** El FaceLandmarker de MediaPipe devuelve `_neutral` en el índice 0 y después 51 de las 52 formas ARKit: no hay `tongueOut`. Los nombres son los de ARKit, así que `jawOpen` es el índice **25** y `mouthSmileLeft` / `mouthSmileRight` son el **44** / **45**. Si construyes tú este array (por ejemplo desde ARKit en iOS, que entrega un diccionario por nombre, sin orden), constrúyelo en este orden: un array en orden ARKit desplaza todos los coeficientes en uno y nada avisa del error.

⚠️ **Seis coeficientes no responden con el modelo de cara por defecto.** `cheekPuff` (6), `cheekSquintLeft` / `cheekSquintRight` (7 / 8), `jawForward` (23) y `noseSneerLeft` / `noseSneerRight` (50 / 51) se quedan cerca de cero haga lo que haga la cara. Es una limitación conocida del modelo de blendshapes de cara de MediaPipe, notificada a sus autores (issues #4436 y #5329 de google-ai-edge/mediapipe), no algo que haga Kodec: Kodec entrega los valores tal como los devuelve MediaPipe. Medida orientativa en seis aparatos (móviles y un portátil, ocho sesiones, n = 721 muestras): el máximo por sesión de `cheekSquintLeft` / `cheekSquintRight` quedó entre 0 y 9,4e-5 en todas las sesiones, también en las seis en que `mouthSmileLeft` llegó a 0,70–0,96, así que ni una sonrisa amplia los mueve. Los otros cuatro nunca pasaron de 3,4e-3, pero en esas sesiones no se pidió inflar las mejillas, adelantar la mandíbula ni arrugar la nariz. Los valores están en el frame y en el evento; léelos como «no medido», no como «ausente». Si necesitas la elevación de mejillas (AU6) o el arrugado de nariz (AU9), derívalos de los landmarks de §1 (regiones de mejilla y nasal), pasando a píxeles con `meta.image_width` / `meta.image_height`: `x` e `y` normalizados son fracciones de dimensiones distintas.

| Índ | Nombre | AU FACS | Descripción | Emociones principales |
|-----|--------|---------|-------------|----------------------|
| 0 | _neutral | — | Puntuación global de expresión neutra (salida de MediaPipe, no es una forma ARKit) | — |
| 1 | browDownLeft | AU4I | Ceja izquierda baja y se acerca | Ira, concentración, dolor |
| 2 | browDownRight | AU4D | Ceja derecha baja y se acerca | Ira, concentración |
| 3 | browInnerUp | AU1+AU2 | Ambas cejas internas suben (forma oblicua) | Miedo, tristeza, preocupación |
| 4 | browOuterUpLeft | AU2I | Ceja externa izquierda sube independientemente | Sorpresa (I), escepticismo |
| 5 | browOuterUpRight | AU2D | Ceja externa derecha sube | Sorpresa (D), escepticismo |
| 6 | cheekPuff | AU33/34 | Mejillas se inflan hacia afuera | Esfuerzo, contener la respiración |
| 7 | cheekSquintLeft | AU6I | Mejilla izquierda sube, comprime párpado inferior | Sonrisa genuina, alegría, dolor |
| 8 | cheekSquintRight | AU6D | Mejilla derecha sube | Igual (D) |
| 9 | eyeBlinkLeft | AU46I | Párpado izquierdo se cierra | Parpadeo, fatiga, guiño |
| 10 | eyeBlinkRight | AU46D | Párpado derecho se cierra | Parpadeo, fatiga, guiño |
| 11 | eyeLookDownLeft | — | Mirada ojo izquierdo hacia abajo | Vergüenza, tristeza, evitación |
| 12 | eyeLookDownRight | — | Mirada ojo derecho hacia abajo | Igual (D) |
| 13 | eyeLookInLeft | — | Mirada ojo izquierdo hacia la nariz (medial) | Convergencia, enfoque |
| 14 | eyeLookInRight | — | Mirada ojo derecho hacia la nariz | Convergencia |
| 15 | eyeLookOutLeft | — | Mirada ojo izquierdo hacia afuera (lateral) | Distracción, exploración lateral |
| 16 | eyeLookOutRight | — | Mirada ojo derecho hacia afuera | Igual (D) |
| 17 | eyeLookUpLeft | — | Mirada ojo izquierdo hacia arriba | Recuerdo, desafío |
| 18 | eyeLookUpRight | — | Mirada ojo derecho hacia arriba | Recuerdo |
| 19 | eyeSquintLeft | AU44I | Párpado inferior izquierdo sube (entrecerrar) | Asco, ira, concentración |
| 20 | eyeSquintRight | AU44D | Párpado inferior derecho sube | Igual (D) |
| 21 | eyeWideLeft | AU5I | Párpado superior izquierdo sube, esclerótica visible | Sorpresa, miedo, alarma |
| 22 | eyeWideRight | AU5D | Párpado superior derecho sube | Igual (D) |
| 23 | jawForward | — | Mandíbula se protruye hacia adelante | Agresión, tensión mandibular |
| 24 | jawLeft | AU29I | Mandíbula se desplaza lateralmente a la izquierda | Masticación, tensión mandibular |
| 25 | jawOpen | AU26/27 | Mandíbula cae — boca se abre | Miedo, sorpresa, asco, habla |
| 26 | jawRight | AU29D | Mandíbula se desplaza a la derecha | Masticación, tensión |
| 27 | mouthClose | — | Labios se aprietan (contrarresta jawOpen) | Supresión, compresión labial |
| 28 | mouthDimpleLeft | AU14I | Comisura labial izquierda retrocede y entra | Sonrisa suprimida, sonrisa de medio lado |
| 29 | mouthDimpleRight | AU14D | Comisura labial derecha retrocede | Sonrisa suprimida |
| 30 | mouthFrownLeft | AU15I | Comisura labial izquierda baja | Tristeza, disgusto |
| 31 | mouthFrownRight | AU15D | Comisura labial derecha baja | Tristeza, disgusto |
| 32 | mouthFunnel | AU28 | Labios forman una O redondeada | Sorpresa (vocal), esfuerzo |
| 33 | mouthLeft | — | Boca se mueve lateralmente a la izquierda | Expresiones asimétricas |
| 34 | mouthLowerDownLeft | AU16I | Labio inferior izquierdo baja y sale | Asco, desprecio |
| 35 | mouthLowerDownRight | AU16D | Labio inferior derecho baja | Asco |
| 36 | mouthPressLeft | AU24I | Labio izquierdo se aprieta hacia adentro | Ira, determinación, supresión |
| 37 | mouthPressRight | AU24D | Labio derecho se aprieta | Igual (D) |
| 38 | mouthPucker | AU18 | Ambos labios se redondean y proyectan | Concentración, desagrado |
| 39 | mouthRight | — | Boca se mueve lateralmente a la derecha | Expresiones asimétricas |
| 40 | mouthRollLower | — | Labio inferior se dobla hacia adentro | Supresión, ansiedad |
| 41 | mouthRollUpper | — | Labio superior se dobla hacia adentro | Supresión, morderse el labio |
| 42 | mouthShrugLower | AU17 | Labio inferior y mentón suben | Duda, puchero |
| 43 | mouthShrugUpper | — | Labio superior sube y se engrosa | Asco (labio superior) |
| 44 | mouthSmileLeft | AU12I | Comisura izquierda sube y se extiende | Felicidad, alegría |
| 45 | mouthSmileRight | AU12D | Comisura derecha sube | Felicidad (lado más fiable) |
| 46 | mouthStretchLeft | AU20I | Comisura izquierda se estira lateralmente | Miedo, tensión |
| 47 | mouthStretchRight | AU20D | Comisura derecha se estira | Miedo, tensión |
| 48 | mouthUpperUpLeft | AU10I | Labio superior izquierdo sube, dientes visibles | Asco, mueca |
| 49 | mouthUpperUpRight | AU10D | Labio superior derecho sube | Asco, mueca |
| 50 | noseSneerLeft | AU9I | Nariz izquierda se arruga, fosa sube | Asco, desprecio |
| 51 | noseSneerRight | AU9D | Nariz derecha se arruga | Asco (desprecio frecuentemente asimétrico) |

**Combinaciones clave para emociones básicas** (las que usan `cheekSquint` o `noseSneer` no pueden contar con ellos con el modelo por defecto; ver el aviso al principio de esta sección):
- **Felicidad:** `mouthSmileI+D` alto, `cheekSquintI+D` alto (Duchenne), `eyeSquintI+D` moderado
- **Tristeza:** `browInnerUp` alto, `mouthFrownI+D` alto, `mouthShrugLower` moderado
- **Ira:** `browDownI+D` alto, `eyeSquintI+D` alto, `mouthPressI+D` o `mouthStretchI+D`
- **Miedo:** `browInnerUp` + `browOuterUpI+D` altos, `eyeWideI+D` alto, `jawOpen` moderado, `mouthStretchI+D`
- **Asco:** `noseSneerI+D`, `mouthUpperUpI+D`, `mouthLowerDownI+D`, `eyeSquintI+D`
- **Sorpresa:** `browOuterUpI+D` alto, `eyeWideI+D` alto, `jawOpen` alto
- **Desprecio:** asimétrico — solo un lado: `noseSneer` + `mouthDimple` o `mouthSmile`

---

## 3. Landmarks de Mano — Los 21 por mano
> ⚠️ **No se cargan por defecto desde la 2.0.0.** Pasa `models: { hands: true }` (o
> `body: true`) para obtenerlas. Con el modelo apagado sus bloques van a cero, y los bytes
> 8.841/8.842 de la trama lo declaran — mira `models` antes de leer un cero como «no se detectó
> nada».

Dos slots de mano en el frame (mano[0] en desplazamiento 6.864, mano[1] en 7.376). Cada slot contiene:
- **Lateralidad:** `0`=Izquierda, `1`=Derecha, `255`=ausente
- **Confianza:** float32
- **Landmarks normalizados:** 21 × (x, y, z) — `x`, `y` en espacio de imagen `[0,1]`; `z` es profundidad relativa a la muñeca, no está en `[0,1]`
- **Landmarks mundo:** 21 × (x, y, z) en metros, muñeca como origen — usar para distancias y ángulos reales

| Índ | Nombre | Tipo de articulación | Uso afectivo / conductual |
|-----|--------|----------------------|--------------------------|
| 0 | WRIST | Muñeca | Ancla para toda la geometría de mano; distancia muñeca-cara (autotoque); temblor |
| 1 | THUMB_CMC | Carpometacarpiana | Abducción de la base del pulgar; forma del agarre |
| 2 | THUMB_MCP | Metacarpofalángica | Flexión de la base del pulgar |
| 3 | THUMB_IP | Interfalángica | Flexión media del pulgar |
| 4 | THUMB_TIP | Punta | Punta del pulgar — pellizco, gesto OK, señalar |
| 5 | INDEX_MCP | Metacarpofalángica | Base del índice — prominencia de nudillos (cerrar puño) |
| 6 | INDEX_PIP | Interfalángica proximal | Articulación media del índice — grado de curvatura |
| 7 | INDEX_DIP | Interfalángica distal | Articulación superior del índice |
| 8 | INDEX_TIP | Punta | Punta del índice — gesto de señalar, detección de toque |
| 9 | MIDDLE_MCP | Metacarpofalángica | Base del dedo medio — tensión del puño |
| 10 | MIDDLE_PIP | Interfalángica proximal | Curvatura del dedo medio |
| 11 | MIDDLE_DIP | Interfalángica distal | Superior del dedo medio |
| 12 | MIDDLE_TIP | Punta | Punta del dedo medio — reconocimiento de gestos |
| 13 | RING_MCP | Metacarpofalángica | Base del anular |
| 14 | RING_PIP | Interfalángica proximal | Curvatura del anular |
| 15 | RING_DIP | Interfalángica distal | Superior del anular |
| 16 | RING_TIP | Punta | Punta del anular |
| 17 | PINKY_MCP | Metacarpofalángica | Base del meñique — apertura de la mano |
| 18 | PINKY_PIP | Interfalángica proximal | Curvatura del meñique |
| 19 | PINKY_DIP | Interfalángica distal | Superior del meñique |
| 20 | PINKY_TIP | Punta | Punta del meñique — extensión máxima de la mano abierta |

**Métricas derivadas clave para afecto:**

| Métrica | Landmarks | Señal |
|---------|-----------|-------|
| Apertura de mano | Distancias MCP–punta (5–8, 9–12, 13–16, 17–20) | El puño cerrado se asocia en la literatura con tensión y estrés; la mano abierta, con relajación |
| Separación de dedos | Distancias entre puntas (4–8, 8–12, 12–16, 16–20) | Una separación alta se asocia en la literatura con sorpresa y activación |
| Distancia muñeca-cara | 0 vs centroide de landmarks faciales | Autotoque, asociado en la literatura con ansiedad y autoconsuelo |
| Temblor de mano | Varianza de alta frecuencia en coords mundo | Ansiedad, miedo |
| Patrón de agarre | Curvatura simultánea de los 4 dedos | Frustración, esfuerzo, tensión |
| Oposición del pulgar | 4 vs 8 (distancia punta a punta) | El pellizco se asocia en la literatura con concentración y actividad motora fina |

> **Nota:** MediaPipe devuelve 21 landmarks por mano (índices 0–20). El "22" que a veces se menciona incluye el centroide de la palma como punto virtual — no está en la salida directa y debe calcularse como la media de las 5 articulaciones MCP (5, 9, 13, 17) más la muñeca (0).

---

## 4. Landmarks Corporales / Cinemáticos — Los 33 completos
> ⚠️ **No se cargan por defecto desde la 2.0.0.** Pasa `models: { body: true }` para obtenerlas.
> Con el modelo apagado sus bloques van a cero, y el byte 8.842 de la trama lo declara — mira
> `models` antes de leer un cero como «no se detectó nada».

Dos sistemas de coordenadas, ambos en el frame binario:
- **Landmarks normalizados** (desplazamiento 7.892): 33 × (x, y, z, visibilidad) — `x`, `y` en espacio de imagen `[0,1]`; `z` en unidades del ancho de la imagen relativa a la cadera, no está en `[0,1]`; visibilidad `[0,1]`
- **Landmarks mundo** (desplazamiento 8.420): 33 × (x, y, z) — metros, punto medio de cadera como origen

Usar coords normalizadas para geometría en espacio de pantalla (ángulo de inclinación, cabeza sobre hombros). Usar coords mundo para longitudes reales de extremidades, ángulos articulares en 3D y distancias.

| Índ | Nombre | Lado | Uso afectivo / conductual |
|-----|--------|------|--------------------------|
| 0 | NOSE | Centro | Posición de la cabeza en el frame; proxy de dirección de mirada; inclinación |
| 1 | LEFT_EYE_INNER | Izquierdo | Referencia cruzada de inclinación y rotación de cabeza |
| 2 | LEFT_EYE | Izquierdo | Posición del ojo en el espacio corporal |
| 3 | LEFT_EYE_OUTER | Izquierdo | Rotación de cabeza |
| 4 | RIGHT_EYE_INNER | Derecho | Referencia de inclinación de cabeza |
| 5 | RIGHT_EYE | Derecho | Posición del ojo |
| 6 | RIGHT_EYE_OUTER | Derecho | Rotación de cabeza |
| 7 | LEFT_EAR | Izquierdo | Guiñada de cabeza (visibilidad de oreja = cabeza girada) |
| 8 | RIGHT_EAR | Derecho | Guiñada de cabeza |
| 9 | MOUTH_LEFT | Izquierdo | Posición de cabeza / asentimiento |
| 10 | MOUTH_RIGHT | Derecho | Posición de cabeza / asentimiento |
| 11 | LEFT_SHOULDER | Izquierdo | Elevación de hombros (tensión), postura, inclinación corporal |
| 12 | RIGHT_SHOULDER | Derecho | Elevación del hombro; la asimetría se asocia en la literatura con malestar |
| 13 | LEFT_ELBOW | Izquierdo | Posición del brazo; autoabrazo / brazos cruzados |
| 14 | RIGHT_ELBOW | Derecho | Posición del brazo |
| 15 | LEFT_WRIST | Izquierdo | Posición mano-cuerpo; proximidad de autotoque |
| 16 | RIGHT_WRIST | Derecho | Igual (D) |
| 17 | LEFT_PINKY | Izquierdo | Seguimiento del extremo de la mano |
| 18 | RIGHT_PINKY | Derecho | Igual (D) |
| 19 | LEFT_INDEX | Izquierdo | Gesto de mano en espacio corporal |
| 20 | RIGHT_INDEX | Derecho | Igual (D) |
| 21 | LEFT_THUMB | Izquierdo | Orientación de la mano |
| 22 | RIGHT_THUMB | Derecho | Igual (D) |
| 23 | LEFT_HIP | Izquierdo | Centro corporal / raíz — todos los ángulos relativos a este |
| 24 | RIGHT_HIP | Derecho | Punto medio de cadera = origen de coordenadas mundo |
| 25 | LEFT_KNEE | Izquierdo | Posición de pierna (cambio postural sentado) |
| 26 | RIGHT_KNEE | Derecho | Posición de pierna |
| 27 | LEFT_ANKLE | Izquierdo | Posición del pie (inquietud) |
| 28 | RIGHT_ANKLE | Derecho | Posición del pie |
| 29 | LEFT_HEEL | Izquierdo | Contacto con el suelo / cambio de peso |
| 30 | RIGHT_HEEL | Derecho | Contacto con el suelo |
| 31 | LEFT_FOOT_INDEX | Izquierdo | Dirección del pie / inquietud |
| 32 | RIGHT_FOOT_INDEX | Derecho | Dirección del pie |

**Métricas derivadas clave para afecto:**

| Métrica | Landmarks | Señal |
|---------|-----------|-------|
| Ángulo cabeza-hombro | 0 vs punto medio (11,12) | La inclinación hacia adelante se asocia en la literatura con compromiso o sumisión; hacia atrás, con dominancia o incomodidad |
| Elevación de hombros | y(11), y(12) vs y(23),y(24) | Los hombros elevados se asocian en la literatura con tensión y estrés |
| Simetría de hombros | y(11) – y(12) | La asimetría se asocia en la literatura con malestar y una postura protectora |
| Brazos cruzados | x(15)–x(16), ángulo de codo | El autoabrazo y los brazos doblados se asocian en la literatura con actitud defensiva, frío o ansiedad |
| Distancia muñeca-cadera | 15/16 vs 23/24 | Las manos en el regazo se asocian en la literatura con sumisión; separadas, con confianza |
| Inclinación corporal hacia adelante | z(0) vs z(11/12) en mundo | Compromiso, interés |
| Inclinación de cabeza | y(7)–y(8) diferencia altura de orejas | Curiosidad, empatía |
| Agitación / inquietud | Varianza de alta frecuencia en 27–32 | Ansiedad, aburrimiento |
| Colapso postural | Caída de altura de hombros a lo largo del tiempo | Fatiga, tristeza, desconexión |

> **Puntuación de visibilidad** (`body_norm[:, 3]`): Valores por debajo de 0,5 indican que el landmark probablemente está ocluido. Siempre verificar antes de usar cinemáticas para ese landmark.

---

## 5. Características de Audio — Conjunto Completo

El bloque de audio (872 bytes) se calcula a partir de una ventana de análisis de 2.048 muestras (~43 ms a 48 kHz) mediante un AudioWorklet integrado. Las características se emiten a ~23 Hz y se retienen hasta el siguiente frame de video. **Ningún audio en bruto cruza la red.**

### Banco de Filtros Mel Logarítmico — 80 valores (desplazamiento +0, 320 bytes)

| Campo | `mel[0]`–`mel[79]` |
|-------|---------------------|
| Tipo | float32[80] |
| Unidades | Energía logarítmica (nepers, log base e) |
| Rango | Aprox. −18 a 0 (silencio a fuerte) |
| Rango de frecuencia | 80–7.600 Hz espaciado en escala mel |
| Espaciado de bandas | Lineal en mel (bandas inferiores más estrechas en Hz, más anchas en frecuencias altas) |

Esta es la entrada neuronal principal. Todo modelo moderno de aprendizaje profundo para audio (wav2vec2, HuBERT, Whisper, transformadores SER) opera sobre mel logarítmico o su derivado cercano. El mel logarítmico descarta la fase, pero eso **no** lo hace inocuo: un log-mel de 80 bandas es exactamente la representación que los vocoders neuronales vuelven a convertir en voz audible. Kodec lo calcula sobre ventanas aisladas de ~43 ms sin solape, lo que haría mala una reconstrucción, pero no se puede excluir que parte del contenido resultara inteligible. Trata estos features como datos de voz.

**Señal afectiva:** Textura espectral completa de la voz. El habla enojada aplana y aclara el espectro (mayor energía en bandas altas). El miedo eleva la energía en bandas de alta frecuencia. La tristeza concentra energía en bandas bajas con nivel general bajo.

### MFCC — 40 coeficientes (desplazamiento +320, 160 bytes)

| Campo | `mfcc[0]`–`mfcc[39]` |
|-------|----------------------|
| Tipo | float32[40] |
| Unidades | Cepstral (adimensional) |
| Derivación | DCT-II del mel logarítmico — componentes ortogonales decorrelacionados |

MFCC[0] rastrea la energía logarítmica global. MFCC[1–4] tienen la mayor señal emocional invariante al hablante. MFCC[5–13] añaden forma espectral fina. MFCC[14–39] son detalles finos — útiles para entrenamiento con rendimientos decrecientes en términos FACS. Los modelos SER clásicos (SVM, GMM-HMM) típicamente usan MFCC[1–13].

### Delta MFCC — 40 valores (desplazamiento +480, 160 bytes)

| Campo | `delta[0]`–`delta[39]` |
|-------|------------------------|
| Tipo | float32[40] |
| Unidades | Cepstral / frame |
| Derivación | Diferencia de primer orden del MFCC (velocidad del cambio espectral) |

**Señal afectiva:** Tasa de cambio de la calidad vocal. Una delta alta marca un cambio tonal rápido, que la literatura asocia con el inicio de una sorpresa, la risa o la excitación. Una delta baja marca un habla monótona, asociada en la literatura con ánimo bajo o aburrimiento. El delta de MFCC[0] proporciona la dinámica de volumen (crescendo/decrescendo).

### Delta-Delta MFCC — 40 valores (desplazamiento +640, 160 bytes)

| Campo | `ddelta[0]`–`ddelta[39]` |
|-------|--------------------------|
| Tipo | float32[40] |
| Unidades | Cepstral / frame² |
| Derivación | Diferencia de segundo orden del MFCC (aceleración del cambio espectral) |

**Señal afectiva:** Puntos de inflexión de la calidad vocal. Los picos en ddelta marcan inicios y finales de la prosodia emocional. Muy útil para detectar el ritmo del habla y los límites de los patrones de énfasis.

### Tono y Sonoridad (desplazamiento +800, 12 bytes)

| Campo | Índice | Unidades | Rango | Descripción |
|-------|--------|----------|-------|-------------|
| `f0` | pitch[0] | Hz | 0, 60–500 | Frecuencia fundamental. 0 = no sonoro. Habla masculina ~85–180 Hz; femenina ~165–255 Hz |
| `voiced` | pitch[1] | 0,0 o 1,0 | 0–1 | Indicador de sonoridad de YIN. 1 = segmento periódico, sonoro |
| `hnr` | pitch[2] | dB | −40 a +30 | Relación armónicos-ruido. Alta = voz clara; baja = voz entrecortada, tensa o ruidosa |

**Señal afectiva:** F0 es la característica de audio afectiva individualmente más informativa. En la literatura, un F0 elevado se asocia con activación (ira, excitación, miedo); un contorno de F0 descendente, con tristeza y finalidad; un rango amplio de F0, con expresividad emocional; y un F0 estrecho o plano, con baja activación y un habla plana y monótona. HNR: la voz entrecortada (HNR bajo) se asocia con tristeza e intimidad; la voz tensa o presionada (HNR bajo, energía alta), con ira y esfuerzo.

### Micros Prosódicos (desplazamiento +812, 8 bytes)

| Campo | Índice | Unidades | Rango | Descripción |
|-------|--------|----------|-------|-------------|
| `jitter` | prosodic[0] | adimensional | 0 sin voz; menor que 0,15 con voz | Aperiodicidad de YIN (el valor CMND en el período elegido): una puntuación de periodicidad, **no** el jitter ciclo a ciclo del período. Menor = más periódico, pero **0 también significa «sin voz»** — filtra por `voiced` antes de leerlo |
| `shimmer` | prosodic[1] | ratio | 0–1 | Variación media absoluta de amplitud entre ciclos de tono consecutivos / amplitud media |

**Señal afectiva:**
- **Aperiodicidad** (se publica como `jitter`; léela sólo donde `voiced` vale 1): Elevado en estrés, miedo y esfuerzo vocal. Cercano a cero en habla tranquila, modal.
- **Shimmer** (irregularidad de amplitud): Elevado en ira (voz presionada), ansiedad y fatiga. Correlaciona con el esfuerzo vocal.

Ambas se usan mucho en la literatura sobre calidad de voz. Kodec las entrega como medidas acústicas; no tiene capacidad diagnóstica ni hace ninguna afirmación clínica.

### Forma Espectral (desplazamiento +820, 20 bytes)

| Campo | Índice | Unidades | Rango | Descripción |
|-------|--------|----------|-------|-------------|
| `centroid` | spectral[0] | Hz | 0–24.000 | Centro de masa espectral. "Brillo" de la voz |
| `spread` | spectral[1] | Hz | 0–10.000 | Desviación típica alrededor del centroide. Anchura de distribución espectral |
| `rolloff` | spectral[2] | Hz | 0–24.000 | Frecuencia bajo la cual se concentra el 85% de la energía. Alta = habla brillante/energética |
| `flux` | spectral[3] | adimensional | ≥0 | Cambio de magnitud de frame a frame. Alta = articulación rápida u onset |
| `flatness` | spectral[4] | ratio | 0–1 | Media geométrica / media aritmética (entropía de Wiener). Cerca de 0 = tonal; cerca de 1 = ruido |

**Señal afectiva:**
- **Centroide:** El habla enojada y excitada tiene centroide más alto (más brillante). El habla triste y tranquila es más oscura (centroide bajo).
- **Rolloff:** Rastrea la energía vocal general y el brillo espectral conjuntamente.
- **Flux:** Captura la tasa del habla y la agitación articulatoria. Flux alto → excitado, ansioso. Flux bajo → apagado, monótono.
- **Flatness:** Cercana a 0 = habla tonal clara. Elevada = voz entrecortada, susurro, risa o voz crujiente.

### Formantes — basados en LPC (desplazamiento +840, 20 bytes)

| Campo | Índice | Unidades | Rango | Descripción |
|-------|--------|----------|-------|-------------|
| `f1` | formants[0] | Hz | 200–1.100 | Primer formante — altura mandibular / apertura vocálica |
| `f2` | formants[1] | Hz | 600–3.000 | Segundo formante — posición antero-posterior de la lengua |
| `f3` | formants[2] | Hz | 1.500–4.000 | Tercer formante — redondeamiento labial / calidad vocal |
| `bw1` | formants[3] | Hz | 50–500 | Ancho de banda del primer formante — amortiguación del tracto vocal |
| `bw2` | formants[4] | Hz | 50–700 | Ancho de banda del segundo formante |

Derivados mediante LPC de orden 14 vía recursión de Levinson-Durbin sobre la señal pre-enfatizada y enventanada. Detección de picos en la envolvente espectral LPC en el rango 200–4.000 Hz.

**Señal afectiva:**
- **F1:** Mayor en vocales abiertas. El estrés y la activación tienden a elevar F1 (mandíbula más abierta, habla más esforzada).
- **F2:** El formante individualmente más importante para la identidad vocálica. El habla emocional muestra dispersión de F2 (expansión del espacio vocálico con activación, contracción con baja activación/monotonía).
- **Área del espacio vocálico F1–F2:** Un área mayor se asocia en la literatura con mayor activación y una articulación más clara. Un espacio vocálico colapsado acompaña a la baja activación y al habla plana y monótona.
- **Anchos de banda:** Anchos de banda amplios indican conformación menos precisa del tracto vocal — entrecortamiento, fatiga o supresión emocional.

### Escalares Legado (desplazamiento +860, 12 bytes)

| Campo | Índice | Unidades | Rango | Descripción |
|-------|--------|----------|-------|-------------|
| `energy` | legacy[0] | amplitud | 0–1 | Amplitud RMS de la ventana de análisis |
| `zcr` | legacy[1] | cruces/muestra | 0–1 | Tasa de cruces por cero. Alta en fricativas y segmentos no sonoros |
| `vad` | legacy[2] | 0,0 o 1,0 | 0–1 | Detección de actividad de voz. 1 = energía > umbral 0,008 |

**Señal afectiva:**
- **Energía (RMS):** Proxy de volumen. La ira y la excitación elevan la energía. La tristeza y la baja activación la reducen. Más útil como normalizador o en trayectoria temporal (un crescendo se asocia en la literatura con una activación creciente).
- **ZCR:** ZCR alta + energía baja = fricativas no sonoras, susurro. ZCR alta + energía alta = voz áspera y tensa. ZCR baja = habla sonora, tonal.
- **VAD:** Puerta binaria para todas las demás características de audio — suprimir características cuando VAD=0 para evitar que el silencio contamine los datos de entrenamiento.

---

## Resumen de recuentos

| Grupo de señales | Valores por frame |
|---|---|
| Landmarks faciales (norm + profundidad) | 478 × 3 = 1.434 floats |
| Euler facial (pitch, yaw, roll) | 3 floats |
| rPPG global (solo G; R=B=0) | 3 floats |
| rPPG regional (frente, mejilla izq., mejilla der., nariz, mentón) | 5 floats |
| Blendshapes | 52 floats |
| Landmarks de mano norm (2 manos) | 2 × 21 × 3 = 126 floats |
| Landmarks de mano mundo (2 manos) | 2 × 21 × 3 = 126 floats |
| Landmarks corporales norm (x,y,z,vis) | 33 × 4 = 132 floats |
| Landmarks corporales mundo | 33 × 3 = 99 floats |
| Banco de filtros mel logarítmico | 80 floats |
| MFCCs | 40 floats |
| Delta MFCCs | 40 floats |
| Delta-delta MFCCs | 40 floats |
| Tono (F0, sonoridad, HNR) | 3 floats |
| Prosódico (jitter, shimmer) | 2 floats |
| Forma espectral | 5 floats |
| Formantes + anchos de banda | 5 floats |
| Audio legado (energía, ZCR, VAD) | 3 floats |
| **Total** | **2.198 floats por frame** |

Más 4 `uint8` de metadatos de calidad de audio (`agc`, `ns`, `ec`, `trust` — ver `CAPTURE-SPEC.es.md`), que describen hasta qué punto puede confiarse en las características de audio de arriba, en lugar de ser señales en sí mismos.

A 30 fps: ~65.940 valores afectivos derivados por segundo. Tamaño del frame: 10.240 bytes.
