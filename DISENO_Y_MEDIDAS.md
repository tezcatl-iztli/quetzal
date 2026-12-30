# Diseño y medidas

Quetzal es un asistente local: un motor propio en C++ que ejecuta Qwen4-35B-A3B y una página en `127.0.0.1`. Las cifras de este documento se midieron en un portátil con Ryzen 3 7320U (4 núcleos) y 7,2 GB de RAM, sin tarjeta gráfica dedicada, salvo que se diga otra cosa. En otro equipo serán distintas.

## El problema

El modelo tiene unos 32 000 millones de parámetros y sus archivos ocupan 43,6 GB. No cabe en la memoria del equipo: en cada token, la mayor parte se lee del SSD y en RAM fija quedan unos 1,9 GB.

## Cómo está hecho

| pieza | qué hace |
|---|---|
| Expertos | 4 bits (GPTQ) con 16 niveles de Lloyd–Max calibrados con 4 000 tokens que escribió el propio modelo |
| Atención lineal | `out_proj` a 8 bits; `in_proj_qkv` con q y v a 5 bits y k a 4; `in_proj_z` a 5 bits |
| Parte densa | enteros de 8 bits en grupos de 64 |
| Cabeza de salida | tabla en dos etapas |
| Caché de atención | K/V en 8 bits |
| Lectura por capas | los mensajes largos se leen capa a capa |
| Contexto | hasta 32 768 tokens |

El motor sólo necesita AVX2 y FMA. No usa AVX-512.

## Cómo se decide qué entra

Cada cambio de los pesos pasa por una regla fijada antes de medir:

- una medida nula que tiene que salir idéntica;
- la divergencia (KL) respecto a la referencia debe bajar al menos un 5 %;
- el tiempo no puede subir más de un 10 %.

La referencia es una copia del modelo con los expertos a 8 bits, que está a 44 dB del original. **No se ha comparado contra el modelo original sin cuantizar.**

## Calidad

60 caminos, 2 196 tokens:

| | KL a la referencia | mismo token que la referencia |
|---|---|---|
| 4 bits de partida | 0,1356 | 86,52 % |
| lo publicado | 0,0825 | 90,16 % |
| con el índice de más calidad (se elige solo, desde 3 000 MB para el motor) | 0,0738 | |

El índice de más calidad lleva toda la atención lineal a 8 bits. Con 2 331 MB costaba 1,31 veces el tiempo, porque lo denso no cabía entero en RAM. Con 3 000 MB cabe y cuesta 1,03 veces.

## RAM en marcha

De serie (se quita con `-SinDinamico`), la caché de expertos cambia de tamaño entre dos pasadas:

- si queda libre menos del 6 % de la RAM, devuelve lo que falta;
- si sobra, toma como mucho la mitad de lo que sobra;
- después de devolver, sólo recupera lo que los demás programas hayan soltado de verdad. Se mira la memoria que tienen pedida, porque la «RAM libre» también sube cuando el sistema los manda a disco.

Las salidas son idénticas bit a bit aunque el tamaño cambie en cada token. En el equipo medido, con el umbral bajado a 203 MB para tener margen y otro programa pidiendo 600 MB, pasó de 22 a 18 expertos por capa, y a 29 cuando terminó. Cada cambio tarda como mucho 0,33 s.

## Velocidad

| qué | medida |
|---|---|
| Escribir | entre 0,25 y 0,8 s por token, según el momento y lo que haya abierto |
| Escribir con temperatura | de 0,791 a 0,374 s por token (2,1 veces más rápido), con el mismo texto |
| Leer un mensaje de 7 024 tokens | de 1 208 s al empezar a 391 s |

Con temperatura hacen falta las 20 palabras más probables. Antes se leía la cabeza de salida entera en cada token. Ahora la tabla de dos etapas da una cota superior y otra inferior de cada palabra, y sólo se calculan las que pueden estar entre las 20: unas 349 de 248 320. El resultado es exacto.

La versión de Linux se probó sólo en WSL con 4 GB de RAM y fue más lenta: 1,10 s por token.

## Lo que se probó y no entró

| idea | resultado |
|---|---|
| Usar la gráfica integrada (Radeon 610M) para los productos | exacta, pero de 5 a 10 veces más lenta: comparte la RAM con el procesador. No vale para tarjetas con memoria propia, que son de 11 a 29 veces más anchas (teoría) |
| Más bits en la atención lineal | bajaba la KL, pero subía el tiempo: quedó el reparto de 5 y 4 bits |

## En desarrollo para la siguiente versión

- **Tarjeta de video con memoria propia.** El motor reparte los expertos entre la tarjeta y el procesador, compara tokens con y sin ella, y la apaga si no gana. Funciona en pruebas; falta medirlo en una tarjeta con memoria propia.
- **Varios tokens por pasada**, con la cabeza de predicción del modelo original. El código ya está en el motor (`--mtp`), apagado. Acierta el 75,7 % de las veces y no cambia el texto. En el equipo medido, con 2,3 GB para el motor, el tiempo queda entre 0,89 y 1,14 veces la velocidad normal, porque manda el disco. Falta medirlo con más RAM y publicar el archivo de la cabeza.
- **Medir en equipos con más RAM** la calidad y la RAM en marcha, y añadir una calidad mayor para los expertos.
- **Mismas salidas bit a bit en Windows y Linux.**

Parte de estas ideas viene del proyecto hermano, AetherSymplecta y NEXGEN-HYPERION, trabajado con Gemini.

## Modo agente y sus límites

- Nada escucha fuera de `127.0.0.1`.
- El agente trabaja en una carpeta propia. Escribir fuera de ella pide confirmación y se puede deshacer.
- **Límite conocido en Windows:** los comandos que declaran que van a escribir un archivo no comprueban si está oculto. Piden confirmación y se pueden deshacer, pero conviene leer la ruta antes de aceptar.
- Que una respuesta venga acompañada de una medida de duda no significa que sea verdadera.

## Huella de referencia

El motor produce, con el mismo equipo y compilador, las mismas salidas bit a bit. La huella de referencia y su texto se publicarán más adelante. En Windows el motor se compila con `ucrt64`; con `mingw64` cambian `exp` y `log` del sistema, y con ellos la huella.
