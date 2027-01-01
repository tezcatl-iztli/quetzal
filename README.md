> **Primer Core de aceleración de inteligencia artificial independiente en México**

# Quetzal

![Quetzal contesta en español por qué el cielo es azul](imagenes/captura.png)

Quetzal es un asistente local. Corre en una página en `127.0.0.1`, con herramientas, conectores y modo agente, sobre **un motor propio en C++ que ejecuta Qwen4-35B-A3B** (35 000 millones de parámetros, mezcla de expertos) en un portátil con 7 GB de RAM y sin tarjeta gráfica dedicada.

Este repositorio trae **el código**: el motor, la interfaz, la página y los conectores. **Los pesos** van aparte, en Hugging Face (9 archivos, 43,6 GB, ya cuantizados en nuestro formato).

## Instalar en Windows

Necesitas Windows 10 u 11, 8 GB de RAM y 46 GB libres, mejor en un SSD. No hace falta saber programar ni ser administrador.

**Con un comando**

1. Pulsa la tecla Windows, escribe `powershell` y pulsa Intro.
2. Copia esta línea, pégala en la ventana azul (con el botón derecho) y pulsa Intro:

```powershell
irm https://raw.githubusercontent.com/tezcatl-iztli/quetzal/main/instalar.ps1 | iex
```

3. Espera. Quetzal se prepara, descarga el modelo (43,6 GB: unas 2 horas con internet de 50 megas) y se abre solo en tu navegador.

**O con el ratón**

1. Descarga [el ZIP de Quetzal para Windows](https://github.com/tezcatl-iztli/quetzal/releases/latest/download/Quetzal-Windows.zip).
2. Púlsalo con el botón derecho y elige **Extraer todo**.
3. En la carpeta que aparece, haz doble clic en **INSTALAR**.

Si se corta el internet o apagas el equipo, repite el último paso: sigue donde se quedó. Al terminar tendrás dos accesos en el escritorio: **Quetzal**, para abrirlo, y **Cerrar Quetzal**.

## Instalar en Linux

```sh
curl -fsSL https://raw.githubusercontent.com/tezcatl-iztli/quetzal/main/instalar.sh | sh
```

Descarga los programas ya compilados y el modelo. Queda en `~/quetzal`. Para abrirlo otro día: `sh ~/quetzal/quetzal.sh`.

**¿Ya lo tienes?** En Windows y en Linux, el mismo comando lo actualiza, sin tocar el modelo ni tus pláticas.

¿Algo no salió? Mira las [notas de instalación](INSTALACION.md): qué significa cada aviso y cómo resolverlo.

## Lo que hace

**Calidad.** Se compara con una copia del modelo con expertos a 8 bits, en 60 caminos (2 196 tokens):

| | KL a la referencia | mismo token que la referencia |
|---|---|---|
| 4 bits de partida (GPTQ) | 0,1356 | 86,52 % |
| **los pesos de este modelo** | **0,0825 (−39 %)** | **90,16 %** |

Los pesos se calibraron con matemática y con tokens escritos por el propio modelo, sin texto ajeno:
- expertos de 4 bits con 16 niveles Lloyd–Max;
- `out_proj` de la atención lineal a 8 bits;
- `in_proj_qkv` (q y v a 5 bits, k a 4) e `in_proj_z` a 5 bits.

## Cabida y velocidad

Quetzal mete un modelo de 35 000 millones de parámetros en un equipo que ya tienes. Lo que cabe en la memoria rápida va rápido; el resto se lee del SSD.

**Medido** en un Ryzen 3 7320U (4 núcleos, 7,2 GB de RAM, sin tarjeta gráfica propia):

| RAM que se da al motor | Tiempo por token | Tokens por segundo |
|---|---|---|
| 1,6 GB | 0,50 a 0,54 s | cerca de 2 |
| 2,3 GB | 0,26 s | cerca de 4 |

Escribir con temperatura (textos creativos) es ahora 2,1 veces más rápido, con el mismo texto: de 0,791 a 0,374 s por token, medidos seguidos en el mismo equipo con 2,3 GB para el motor.

La velocidad baja con otros programas abiertos y con contextos largos, que llegan a 32 768 tokens.

**Lo que da la teoría en otros equipos.** Cada token necesita leer unos 2,3 GB de pesos, así que el límite lo pone el ancho de banda de la memoria donde están:

| Dónde están los pesos | Ancho de banda | Límite teórico |
|---|---|---|
| RAM del equipo medido | 25 GB/s | 10 tokens por segundo (hoy alcanza 4) |
| Tarjeta de 288 GB/s | 288 GB/s | 124 tokens por segundo |
| Tarjeta de 448 GB/s | 448 GB/s | 193 tokens por segundo |

Las filas de tarjeta son cálculo, no medida, y suponen el modelo entero en la tarjeta (de 20 a 24 GB de video). **De serie, Quetzal escribe sólo con el procesador.** En Windows la tarjeta se puede encender desde la página: el motor le da expertos, la compara con el procesador y la usa sólo si gana. No se ha medido en una tarjeta con memoria propia; en la integrada del equipo de prueba no gana. En Linux todavía no hay GPU.

Más en [DISENO_Y_MEDIDAS.md](DISENO_Y_MEDIDAS.md): cómo está hecho, qué se midió, qué no entró y los límites.

## Usarlo desde otros programas

Otros programas de tu equipo pueden usar el modelo con el formato de la API de OpenAI. Viene apagado. Para encenderlo, cierra Quetzal y ábrelo así, desde su carpeta:

```powershell
powershell -ExecutionPolicy Bypass -File quetzal.ps1 -Api    # Windows
```

```sh
sh quetzal.sh --api si    # Linux
```

En el otro programa pon la dirección `http://127.0.0.1:7373/v1`. Si pide una clave, escribe cualquier cosa. Por ejemplo, en Linux:

```sh
curl http://127.0.0.1:7373/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"¿Qué es un quetzal?"}]}'
```

- **Admite** `messages` con texto, `max_tokens` o `max_completion_tokens`, `temperature`, `seed` y `stream`.
- **No admite** `tools`, `stop`, `top_p`, `response_format`, `n` mayor que 1, penalizaciones, `logprobs` ni imágenes: contesta con un error 400 que dice cuál sobra. Si tu programa manda alguno, quítalo en sus ajustes.
- Sólo atiende a programas de este equipo, y una respuesta a la vez. No toca tus pláticas, la memoria ni las herramientas. Mientras está encendida, cualquier programa de este equipo puede usarla.
- Se probó con peticiones directas; todavía no con programas de terceros.

## Requisitos

- Windows 10 u 11 de 64 bits. En Linux arranca con `sh quetzal.sh`; se probó sólo en WSL y va más lento. macOS todavía no.
- Procesador x86-64 con **AVX2 y FMA** (no usa AVX-512).
- Unos 7 GB de RAM. Con menos, Quetzal reduce el contexto (ver «Se ajusta a cada equipo»).
- **44 GB libres en un SSD** para los pesos.
- Otros 2 GB si no tienes g++: se descarga solo.

## Qué hace el instalador

Los paquetes de cada versión (`Quetzal-Windows.zip` y `Quetzal-Linux.tar.gz`) traen los programas de Quetzal ya compilados desde este código, y saltan los pasos 1 y 2 salvo la comprobación del equipo. Desde el código:

1. **El compilador.** Si no hay g++, en Windows descarga [WinLibs](https://winlibs.com/) (GCC con UCRT), comprueba su SHA-256 y lo deja en `compilador\`, sin instalar nada en el sistema. En Linux lo instala con el gestor de paquetes, que pide tu contraseña.
2. **La compilación**, en `build\`. Después comprueba que el equipo puede con el modelo, antes de descargarlo.
3. **Los pesos** (43,6 GB), desde Hugging Face, comprobando el CRC32C de cada archivo.

Con `-SinDescargar` (en Linux, `SIN_DESCARGAR=1`), `quetzal.ps1` no descarga nada y dice qué falta.

**Ni este repositorio ni los paquetes traen programas ajenos**: sólo las ligas oficiales, en [`ligas.json`](ligas.json) y en el catálogo del modelo.

## Compilar aparte

```powershell
powershell -ExecutionPolicy Bypass -File compilar.ps1
```

Si tienes [MSYS2](https://www.msys2.org/) con g++ de `ucrt64` en `C:\msys64`, usa ése; si está en otra carpeta, indícala con `-Msys`. El motor se compila y se prueba con UCRT. El cálculo del modelo usa funciones matemáticas propias (`nucleo/mates.hpp`): en las pruebas, con los mismos ajustes, Windows y Linux dan el mismo resultado bit a bit. Por eso la v0.3 puede escribir un texto algo distinto del que escribía la v0.2.1; la calidad medida es la misma.

Deja en `build\`:
- `qwen4.exe` (el motor);
- `quetzal_web.exe` (la interfaz);
- `agente.exe` (informa de la RAM libre);
- los conectores.

Los conectores (calculadora, NEXLANG, Wikipedia) quedan en `quetzal_datos\conectores\`. **No se usan hasta que los apruebes** en el panel «Conectores».

## Los pesos

Se descargan solos de [Hugging Face](https://huggingface.co/tezcatl-iztli/Quetzal-Qwen4-35B-A3B-q4) a `modelos\qwen4\`, o a la carpeta que indiques con `-Pesos`. También puedes bajarlos a mano:

| archivo | qué es |
|---|---|
| `qwen4_lloyd_qkvqv5_z5.ngc` | índice: dónde está cada tensor y qué va en RAM |
| `qwen4_lloyd_lineal8.ngc` | el índice de más calidad: la atención lineal, a 8 bits |
| `denso_int8.nexllm` | atención, normas, embebido (int8 en grupos de 64) |
| `ngramas.nexllm` | tabla de n-gramas |
| `expertos_q4_lloyd.q4e` | 40 capas × 256 expertos, 4 bits con niveles Lloyd–Max |
| `lineal_qkv_qv5_z5.q4c` | atención lineal con bits por tramo de filas |
| `cabeza2_8x64_4x1984.tabla` | la cabeza de salida en dos etapas |
| `tokenizer.json` | tokenizador de Qwen |
| `visual_qwen4.ngv` | la torre visual |
| `metacognicion.cal` | calibración de la claridad de cada palabra |

En [`modelos/catalogo_escalon.json`](modelos/catalogo_escalon.json) están el tamaño y el CRC32C de cada archivo. Quetzal los comprueba y dice cuál falta.

## Arrancar con opciones

```powershell
powershell -ExecutionPolicy Bypass -File quetzal.ps1                 # pesos en modelos\qwen4
powershell -ExecutionPolicy Bypass -File quetzal.ps1 -Pesos D:\qwen4 # pesos en otra carpeta
powershell -ExecutionPolicy Bypass -File quetzal.ps1 -SinDinamico    # sin acoplar la calidad ni la RAM en marcha
powershell -ExecutionPolicy Bypass -File quetzal.ps1 -Api            # otros programas de este equipo pueden usar el modelo
powershell -ExecutionPolicy Bypass -File quetzal.ps1 -Cerrar         # cerrar Quetzal
```

Arranca la interfaz (puerto 7373) y el motor (puerto 7374), y abre `http://127.0.0.1:7373`. **Nada escucha fuera de `127.0.0.1`.**

Lo que puede tener riesgo está confinado, y la página lo muestra:
- los comandos corren en una carpeta de trabajo, aislados por Windows, sin leer tus archivos ni usar la red salvo que lo apruebes;
- cada cambio de archivo se aprueba viendo la diferencia y se puede deshacer;
- los conectores se aprueban uno por uno.

## Estructura

| carpeta | qué hay |
|---|---|
| `mediciones/qwen4.cpp` | el programa del motor (servidor en 127.0.0.1) |
| `nucleo/` | el paso hacia delante de Qwen4 y los formatos de los pesos |
| `nucleo/motor/` | lo genérico: productos de matrices (float, bf16, int8, 4 y 5 bits), hilos, atención con AVX2 |
| `familias/qwen4/` | lo propio del modelo: forma y plantilla de conversación |
| `piezas/` | piezas con interruptor: dudas, bucles, RoPE del toroide, confinamiento, efectos, RAG por líneas, reloj, conectores… |
| `interfaz/`, `web/` | el servidor de Quetzal y su página |
| `herramientas/` | el agente de equipo, el analizador de efectos y las fuentes de los conectores |
| `conectores/` | los manifiestos de los conectores |

Lo tuyo (pláticas, memoria, conectores aprobados) queda en `quetzal_datos\` y nunca sale del equipo.

## Se ajusta a cada equipo

Al arrancar, la interfaz mide el equipo (`nucleo/perfil_equipo.hpp`): procesador y sus núcleos, AVX2 y FMA, RAM total y libre, tarjeta de video, disco (SSD o de platos) y si el proceso es de 32 o de 64 bits. Con eso decide (`nucleo/plan_equipo.hpp`, opción `--ram auto` del catálogo):

| | regla |
|---|---|
| RAM fija para el modelo | el mayor entre 0,32 × la RAM total y la RAM total menos 6 GB; al menos 1 900 MB y como mucho 20 000 MB |
| contexto | 32 768 tokens con 6 GB de RAM o más; 16 384 con 4 GB o más; 8 192 si no |
| hilos | uno por núcleo de rendimiento (el motor los cuenta; `NG_HILOS` los fija a mano) |

Además, de serie (se quita con `-SinDinamico`; en Linux, `--sin-dinamico`):

- **Calidad.** Desde 3 000 MB de RAM fija (equipos de unos 10 GB o más), la atención lineal va a 8 bits. La KL baja de 0,0825 a 0,0738 y el tiempo es 1,03 veces el normal, medido con 3 000 MB. Son los mismos archivos con otro índice de 327 KB.
- **RAM en marcha.** La caché de expertos crece con la RAM libre y se encoge si queda menos del 6 %. Las respuestas son las mismas; sólo cambia cuánto se lee del disco. Está probado con el modelo en Windows con 7,2 GB; falta medirlo con el modelo en Linux y en equipos con más RAM.

**Los hilos no cambian las salidas.** Las sumas se parten siempre en los mismos 4 trozos, así que con 1, 2, 3, 4, 6, 8 o 16 hilos salen los mismos bits.

Si el equipo no puede correr el modelo, la página dice por qué y el motor no arranca. Pasa, por ejemplo, sin AVX2, con Windows de 32 bits (un proceso de 32 bits sólo tiene 2 GB de direcciones) o con poca RAM.

## Ligado al equipo donde se instala

Con `--sello si` (ya puesto en `quetzal.ps1`), la primera vez que arranca, Quetzal hace una llave y la guarda en `quetzal_datos\sello.bin`. En Windows la protege DPAPI, atada a tu usuario y a la huella del equipo:

> huella = SHA-256 (firma del procesador ‖ identificador de la placa ‖ identificador de la instalación de Windows)

Con esa llave se cifran las pláticas, la memoria y los conectores aprobados (ChaCha20-Poly1305, RFC 8439).

Los procesadores actuales no tienen número de serie: Intel lo quitó con el Pentium III y AMD nunca lo tuvo. Por eso se usa la huella, y se sella la instalación, no la descarga.

Si la carpeta se copia a otro equipo:
- lo de allá no se puede leer;
- Quetzal lo aparta, sin borrarlo, a `quetzal_datos\de_otro_equipo_<fecha>`;
- empieza como una instalación nueva.

## Pruebas

```powershell
g++ '-std=c++20' -O2 -static pruebas\prueba_plan_equipo.cpp -o build\prueba_plan_equipo.exe; build\prueba_plan_equipo.exe
g++ '-std=c++20' -O2 -static pruebas\prueba_sello.cpp -o build\prueba_sello.exe -lcrypt32 -lbcrypt; build\prueba_sello.exe build\sello_prueba
powershell -ExecutionPolicy Bypass -File pruebas\prueba_perfil_equipo.ps1
```

- `prueba_plan_equipo`: el plan con equipos simulados.
- `prueba_ram_elastica.cpp`: cuándo crece y cuándo suelta la caché, y que nunca confunde un experto con otro.
- `probar_calidad_interfaz.ps1 -Exe build\quetzal_web.exe`: qué pesos elige según la RAM, con un motor falso.
- `ram_elastica_servidor.ps1`: la RAM en marcha con el modelo real y otro programa pidiendo memoria.
- `prueba_mates.cpp`: las funciones matemáticas propias; en Windows y Linux tiene que salir la misma huella.
- `prueba_sello`: el cifrado con los vectores de los RFC 8439 y 5869, y el sello.
- `prueba_guardado_windows.cpp`: que no se pierden datos con archivos ocupados, registros cortados o rutas con acentos.
- `prueba_perfil_equipo.ps1`: lo que mide `perfil_equipo.hpp`, comparado con lo que dice Windows.
- `pruebas\sello\probar_sello_interfaz.ps1 -Exe build\quetzal_web.exe`: la interfaz con un motor falso. Comprueba que cifra, que aparta lo de otro equipo y que `--ram auto` funciona.

## Proyecto hermano

Quetzal se desarrolla junto a AetherSymplecta y NEXGEN-HYPERION, trabajados con Gemini. Los dos proyectos se revisan entre sí. De ese intercambio salieron una auditoría del código de este motor, la copia de partida del modelo y varias de las ideas de la siguiente versión: cadena de capas en la tarjeta, varios tokens por pasada y pesos en la retícula E8.

## Licencia

- **El código:** licencia doble, [AGPL-3.0](LICENSE) y comercial (por acuerdo escrito). Ver [LICENCIAS.md](LICENCIAS.md). Para proponer cambios: [CONTRIBUTING.md](CONTRIBUTING.md).
- **Los pesos:** AGPL-3.0. Derivan de Qwen4-35B-A3B (Qwen, Apache-2.0) y están modificados por cuantización propia.
