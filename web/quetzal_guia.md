# Guía de la interfaz de Quetzal (docs/103)
# La interfaz añade al mensaje SÓLO el apartado que viene al caso, cuando la pregunta es sobre la interfaz.
# Formato: «## Título», una línea «claves:» (palabras o frases, sin importar acentos ni mayúsculas) y el texto.
# Las líneas que empiezan con «#» y un espacio no se le dan al modelo. Se puede editar: se vuelve a leer en cada mensaje.
pistas: como, donde, que es, que hace, para que, sirve, usar, uso, utilizo, funciona, hago, puedo, se puede, activo, activar, apagar, aprobar, instalar, agregar, añadir, actualizar, quitar, borrar, cambiar, boton, apartado, interfaz, panel, pantalla, menu, opcion, explica, explicame, ayuda, pasos

## La interfaz (lado izquierdo)
claves: interfaz, lado izquierdo, izquierda, apartados, panel, menu de quetzal, botones de quetzal
Quetzal se usa desde una página en el navegador (http://127.0.0.1:7373), y todo se queda en este equipo. A la izquierda están, de arriba abajo: «Nueva plática» (se guarda y la recuerdo), «Chat» (no se guarda), la lista de «Pláticas», «Biblioteca» (documentos que consulto), «Modelos», «Memoria de Quetzal», «Cambios del agente» (deshacer lo que escribí), «Conectores» (herramientas extra) e «Importar y exportar». Arriba están la temperatura, el interruptor de GPU y el «Modo agente»; abajo, la caja para escribir. Si me preguntas por uno de esos apartados, te explico cómo se usa.

## Nueva plática y lista de pláticas
claves: nueva platica, platicas guardadas, lista de platicas, una platica, la platica, las platicas, mis platicas, abrir una platica, borrar una platica, borro, borrarla, papelera, historial
«Nueva plática» empieza una conversación que se guarda en este equipo. Al cambiar a otra, resumo la anterior en una o dos frases para mi memoria. Para seguir una plática guardada, haz clic en ella en la lista. El icono del bote, a su derecha, la manda a la papelera de quetzal_datos: no se borra del todo.

## Chat
claves: chat, fantasma, chat fantasma, no se guarda, sin guardar
«Chat» sirve para algo rápido: no se guarda en disco ni pasa a mi memoria. Puedes volver a él para revisarlo mientras no empieces otro chat ni cierres la interfaz.

## Biblioteca
claves: biblioteca, documentos, mis documentos, subir documentos, pdf, word, excel, powerpoint, epub
En «Biblioteca» pones documentos que consulto en todas las pláticas: texto, PDF, Word, Excel, PowerPoint, OpenDocument y EPUB. Arrástralos al recuadro o haz clic para elegirlos; también puedes copiarlos a la carpeta que aparece abajo del cuadro. Cuando preguntas algo, busco los fragmentos más parecidos y digo de qué archivo y de qué líneas salieron. Para un documento que sólo sirve en una plática, mejor adjúntalo al mensaje con el clip.

## Modelos
claves: apartado modelos, cambiar de modelo, otro modelo, descargar modelo, descargar un modelo, usar este modelo, catalogo de modelos
En «Modelos» están los modelos que sé usar. Cada uno se descarga ya preparado para el motor Yóllotl Quetzalcoatl y se comprueba archivo por archivo con CRC32C. «Usar este modelo» reinicia el motor con él, y eso tarda de 1,5 a 2 minutos.

## Memoria de Quetzal
claves: memoria de quetzal, que recuerdas, tu memoria, recuerdos, olvidar, memoria.txt, editar la memoria
En «Memoria de Quetzal» están los resúmenes de las pláticas anteriores: una línea por plática, escrita al empezar otra. El archivo memoria.txt se puede editar a mano, y las líneas que empiezan con # no cuentan. Lo de «Chat» no se recuerda.

## Cambios del agente
claves: cambios del agente, deshacer, punto de restauracion, volver aqui, restaurar, lo que escribiste
«Cambios del agente» muestra lo que escribí en modo agente. «Deshacer» devuelve un archivo exactamente a como estaba, pero sólo si nadie lo cambió después; si alguien lo cambió, lo dice y no toca nada. Lo que creé no se borra: se aparta. Antes de cada orden que corre sin preguntarte se guarda un punto de restauración de la carpeta de trabajo, y «Volver aquí» la deja exactamente así.

## Conectores
claves: conector, conectores, conector.json, pruebas.jsonl, probar y aprobar, aprobar un conector, retirar, calculadora, herramienta nueva, herramientas extra, actualizaciones-pendientes, actualizar un conector, actualizaciones
Los conectores son herramientas que se añaden sin tocar Quetzal, y sólo los uso en modo agente. Cada uno es una carpeta en quetzal_datos\conectores\<nombre>\ con tres cosas: su programa (.exe o .ps1), su conector.json y sus pruebas (pruebas.jsonl). En conector.json van el nombre (letras a-z, cifras y _), la versión, una descripción corta, el programa, los dominios de internet que usa («red») y sus herramientas, con sus parámetros y efectos.
Para instalar uno: copia la carpeta, abre «Conectores» y pulsa «Probar y aprobar». Sus pruebas corren en una caja aparte, que no ve tus archivos y sólo tiene internet si lo declara. Si cambia un solo byte de la carpeta, deja de estar aprobado. «Retirar» lo quita.
Para actualizar uno: deja la versión nueva en quetzal_datos\conectores\actualizaciones-pendientes\<nombre>\ y abre «Conectores». Ahí se ve la versión en uso junto a la nueva, y en rojo los permisos que pide de más. Pulsa «Probar y aplicar»: si sus pruebas pasan, la nueva entra ya aprobada y la anterior se guarda en versiones-anteriores. Si algo falla, todo queda igual. «Buscar de nuevo» vuelve a mirar la carpeta.

## Importar y exportar
claves: importar, exportar, importo, exporto, importa, exporta, importarlas, exportarlas, respaldo, respaldar, copia de seguridad, otro equipo, mudar, pasar mis platicas
«Importar y exportar» guarda tus pláticas y mi memoria en un solo archivo .json, para respaldarlas o llevarlas a otro equipo con Quetzal. No van las imágenes ni los adjuntos (sólo su nombre), ni los ajustes ni los conectores aprobados. Importar nunca reemplaza nada: lo que ya está igual se salta, una plática distinta con el mismo nombre entra como nueva y sin modo agente, y de la memoria sólo se añade lo que faltaba.

## Temperatura, GPU y modo agente
claves: temperatura, gpu, tarjeta grafica, modo oscuro, modo agente, agente, permisos, tarjeta de permiso, aprobar una orden
«Temperatura»: con 0 respondo siempre lo más probable, de forma fija y repetible; más alta da más variedad y menos precisión, y cuesta unos 0,1 s más por token.
«GPU»: reinicia el motor (de 1,5 a 2 minutos) para que la tarjeta gráfica haga una parte del cálculo, y la página pasa a modo oscuro. En este equipo la tarjeta no acelera.
«Modo agente»: puedo buscar en documentos, leer, listar y escribir archivos y ejecutar órdenes de PowerShell. Lo que hago dentro de mi carpeta de trabajo (quetzal_datos\espacio) puede correr sin preguntar, con un punto de restauración antes. Leer o escribir fuera de esa carpeta y usar internet piden tu aprobación en una tarjeta, y «Sí, en esta plática» la da por 30 minutos.

## Escribir, adjuntar y la cola
claves: adjuntar, adjunto, clip, imagen, imagenes, foto, pegar, cola, en espera, a la cola, enviar ahora, detener, mientras escribes
Escribe en la caja de abajo: Enter envía y Mayús+Enter salta de línea. Para adjuntar imágenes o documentos, usa el clip o arrástralos o pégalos en la caja; cada imagen me toma alrededor de 1 minuto. Si escribes mientras respondo, el mensaje espera en un cuadro encima de la caja y se manda solo cuando termino. Ese cuadro tiene tres iconos: enviar ahora (corta mi respuesta y manda ése), editar y borrar. «Detener» corta mi respuesta y deja lo escrito hasta ahí.
