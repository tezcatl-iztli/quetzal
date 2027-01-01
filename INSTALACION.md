# Notas de instalación

Cómo instalar Quetzal está en el [README](README.md). Aquí está lo que puede pasar por el camino.

## Antes de empezar

| | hace falta |
|---|---|
| Sistema | Windows 10 u 11 de 64 bits, o Linux de 64 bits |
| Procesador | con AVX2 y FMA: casi todos los Intel Core desde 2013 y los AMD Ryzen |
| RAM | 8 GB |
| Disco | 46 GB libres, mejor en un SSD. En un disco de platos funciona, pero escribe mucho más lento |
| Internet | sólo para instalar. Después Quetzal trabaja sin conexión |

No sirve todavía en Mac ni en procesadores ARM. Quetzal comprueba el equipo antes de descargar el modelo; si no puede, dice por qué.

## Cuánto tarda la descarga del modelo

Son 43,6 GB:

| tu internet | tiempo aproximado |
|---|---|
| 20 megas | 5 horas |
| 50 megas | 2 horas |
| 100 megas | 1 hora |

Puedes apagar el equipo y seguir otro día: abre Quetzal otra vez y continúa donde se quedó.

## Si algo no sale en Windows

**«Windows protegió su PC».** Aparece con los programas descargados que Windows no conoce. Pulsa **Más información** y después **Ejecutar de todas formas**. Todo el código está a la vista en este repositorio.

**«Falta descomprimir».** Abriste INSTALAR dentro del ZIP. Pulsa el ZIP con el botón derecho, elige **Extraer todo** y abre INSTALAR en la carpeta nueva.

**«Hacen falta … GB libres».** Libera espacio, o mueve la carpeta de Quetzal a otro disco y vuelve a abrir INSTALAR. Con el comando de una línea puedes elegir la carpeta así:

```powershell
$env:QUETZAL_CARPETA = 'D:\Quetzal'
irm https://raw.githubusercontent.com/tezcatl-iztli/quetzal/main/instalar.ps1 | iex
```

**«Esta carpeta está dentro de OneDrive».** Muévela a `C:\Quetzal`: OneDrive intentaría subir los 44 GB a internet.

**La ventana parece detenida.** Si pulsaste dentro de ella, Windows la pausa (en el título dice «Seleccionar»). Pulsa la tecla Esc.

**«g++ falló» con «cannot find … default-manifest.o».** Pasaba en las versiones anteriores al 30 de diciembre de 2026 cuando la ruta tenía espacios, como `C:\Users\Juan Pérez`. Ya está corregido: descarga Quetzal otra vez.

**El antivirus borra o detiene `qwen4.exe` o `quetzal_web.exe`.** Son programas recién compilados en tu equipo y el antivirus no los conoce. Permite la carpeta de Quetzal en tu antivirus y vuelve a abrir INSTALAR.

**La página se abre pero el modelo no responde.** Tarda unos 2 minutos en cargar desde un SSD, y más desde un disco lento. Si pasa de ahí:

1. Con Quetzal abierto, haz doble clic en **DIAGNOSTICO**, en la carpeta de Quetzal.
2. En el escritorio queda `Quetzal_diagnostico.txt`. Dice qué equipo es, si los archivos están completos, la velocidad del disco y qué dijo el motor. No lleva tus pláticas y no se envía solo.
3. Míralo y pégalo en [Issues](https://github.com/tezcatl-iztli/quetzal/issues).

Mientras carga, la página dice «cargando» y puedes escribir ya: el mensaje queda en espera y se envía solo.

Si el motor se cae al cargar con los ajustes automáticos, Quetzal lo intenta otra vez con la configuración básica. Si tampoco puede, la página dice la causa.

**Quieres la versión nueva.** Cierra Quetzal y repite el comando de instalación: si ya está instalado, se actualiza. El modelo no se descarga otra vez, tus pláticas siguen igual y lo de antes queda en `anterior_<fecha>`, dentro de la carpeta de Quetzal.

**«Otro programa de este equipo está usando el puerto…».** Cierra ese programa o reinicia el equipo, y vuelve a abrir Quetzal.

**La GPU no se puede encender.** El botón está en la página y dice el motivo. Hace falta Windows y una tarjeta con DirectX 11. Al encenderla, el motor la compara con el procesador y sólo la usa si gana; con una gráfica integrada casi nunca gana. En Linux todavía no hay GPU.

**Quiero otro modelo.** Por ahora hay uno: el motor está hecho para Qwen4-35B-A3B. Se puede elegir la calidad de los pesos, en el mismo menú del modelo.

**Escribe muy despacio.** Cierra los programas que más memoria usen. Con 8 GB, lo normal son de 1 a 4 palabras o trozos de palabra por segundo.

## Si algo no sale en Linux

- **No hace falta compilar.** El comando descarga los programas ya hechos, que no dependen de tu distribución. Sólo se compila si los cambias o si descargas el código.
- **«g++ … es antiguo».** Sale sólo al compilar: hace falta la versión 13 o posterior. Ubuntu 24.04 ya la trae.
- **«Killed» al compilar.** Faltó memoria: g++ pide hasta 1,7 GB. Cierra programas y repite.
- **Versión nueva:** repite el comando de instalación. El modelo y tus pláticas se conservan.
- **«falta curl».** Instálalo; en Ubuntu: `sudo apt install curl`.
- **Otra carpeta:** `curl -fsSL https://raw.githubusercontent.com/tezcatl-iztli/quetzal/main/instalar.sh | QUETZAL_CARPETA=/datos/quetzal sh`

## Abrir, cerrar y quitar

- **Abrir:** el acceso **Quetzal** del escritorio. Es lo mismo que abrir INSTALAR otra vez: si ya está todo, sólo arranca.
- **Mientras lo usas:** deja abiertas las dos ventanas minimizadas, `quetzal_web` y `qwen4`. Son el programa.
- **Cerrar:** el acceso **Cerrar Quetzal**. En Linux, Ctrl+C en su terminal.
- **Quitar:** cierra Quetzal y borra su carpeta y los dos accesos del escritorio. No deja nada instalado en Windows. En la carpeta están también tus pláticas (`quetzal_datos`): cópiala antes si las quieres guardar. Van cifradas para este equipo y no se abren en otro. Tampoco se recuperan si cambias la placa del equipo, reinstalas Windows o un administrador restablece tu contraseña (cambiarla tú no afecta). Antes de algo así, guárdalas con «Importar y exportar».

## ¿Sigue sin funcionar?

Cuéntalo en [Issues](https://github.com/tezcatl-iztli/quetzal/issues) con una foto o copia del mensaje, tu procesador, la RAM y el tipo de disco.
