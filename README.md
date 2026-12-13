# Tarea 5
## Detección de artefactos de streaking en QSM
Para cumplir con el objetivo de la tarea, el cual era lograr identificar los cinco vértices en los que se localizan los artefactos de streaking, el procedimiento
se dividió en 3 etapas principales.
1) Pre procesamiento:
Como se permitía el uso de rutinas y funciones externas para el preprocesamiento, se implementó una estrategia basada en el método de Canny en donde se utilizaron
las siguientes funciones:
- gaussian_filter(datos, sigma), que recibe dos parámetros principales:
  1. **"datos"**: Datos a los que se le busca aplicar el filtro. Para efectos de la tarea, este parámetro corresponde a los datos cargados del archivo de la tarea 5. 
  2. **"sigma"**: Controla cuánto se suaviza la imagen. En el caso de los datos que se querían suavizar, se buscaba que sigma no fuese lo suficientemente alto tal que
  se perdiera alguno de los artefactos, por lo que su valor final se ha dejado en 0.5. Sin embargo, si se quiere modificar solo hay que cambiar el parámetro dentro de la función.
- sobel(datos, axis), que recibe dos parámetros principales:
  1. **"datos"**: Datos a los que se les quiere calcular el gradiente de Sobel. En este caso, corresponden a los datos obtenidos luego del suavizado gaussiano.
  2. **"axis"**: Eje en el cual se calcula el gradiente. axis = 0 (eje x), axis = 1 (eje y), axis = 2 (eje z). 
- apply_hysteresis_threshold(datos, TH_LOW, TH_HIGH), que recibe tres parámetros principales:
  1. **"datos"**: Datos a los que se le busca aplicar la histéresis. En este caso, estos corresponden a la magnitud del gradiente de Sobel.
  2. **"TH_LOW"**: umbral bajo de histéresis. Se busca que presente los artefactos en su forma circular, sin convertirlos en manchas blancas. Por esta razón, en el código
  su valor es de 3.
  3. **"TH_HIGH"**: umbral alto de histéresis. Se busca que su valor elimine la anatomía del cerebro, y se enfoque exclusivamente en los artefactos. Por esta razón, en el código
  su valor es de 10.
  
  Tanto para TH_LOW como para TH_HIGH se puede probar modificando sus valores en la llamada que se hace en las funciones, pero los que se encuentran en este momento (3 y 10) fueron
  los utilizados para obtener los resultados del informe.

2) Transformada de Hough: para implementar la transformada no se han utilizado funciones externas, sino que se ha construido el kernel de forma manual con la forma
   de doble cono y luego se ha convolucionado con la imagen de bordes (detectados en el preprocesamiento) para obtener el acumulador de votos.
   
3) Acumulador e identificador de vértices: En este caso si se ha hecho uso de una función externa para el acumulador, puesto que se indicaba que estaba permitido hacer uso de
   funciones para fft y convolución. Siguiendo la sugerencia del enunciado se ha utilizado la función fftconvolve(datos, kernel, mode = "same"), que recibe 3 parámetros
   principales:
  1. **"datos"**: Datos a los que se le busca aplicar la función de convolución. En este caso, estos corresponden a los obtenidos de la histéresis del preprocesamiento.
  2. **"kernel"**: el arreglo que se desplaza sobre la entrada (el filtro o la plantilla). En este caso, la "plantilla" es el doble cono.
  3. **"mode"**: indica el tamaño del arreglo de salida de la convolución. En este caso se ha defindido como "same" de manera que la salida tenga el mismo tamaño
  que el arreglo de entrada.

  Por otro lado, para el identificador de votos se ha hecho uso de la función peak_local_max(datos, num_peaks, min_distance), puesto que, igualmente, se permitía el uso
  de funciones para detección de máximos locales. Esta función recibe 3 parámetros principales:
  1. **"datos"**: Datos en los que se quiere buscar máximos locales. En este caso, estos corresponden a los obtenidos del acumulador.
  2. **"num_peaks"**: número de máximos locales que entrega la función. En este caso, se ha colocado 5 para que entregué los cinco vértices. Como verificación más adelante
  en el código se pidieron 10 máximos locales para confirmar que del sexto detectado en adelante estos tenían votos despreciables.
  3. **"min_distance"**: indica la distancia mínima que debe haber entre dos máximos detectados. Se utiliza para evitar identificar múltiples veces un mismo artefacto, para lo que
  se le ha asignado un valor de 5 vóxels.

### Instrucciones de ejecución, cómo usar:
El código no cuenta con interfaz gráfica, y los vértices se entregan de forma automática una vez se ejecuta el código. Si se desea ver de forma gráfica el progreso del procedimiento se tiene una serie de gráficas comentadas que se pueden descomentar para ver su resultado.

1) Si se quiere ver la imagen original vs la imagen con el filtro gaussiano, se debe descomentar:
```python
# plt.figure(figsize = (8,8))

# plt.subplot(1,2,1)
# plt.imshow(datos1[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("Original")

# plt.subplot(1,2,2)
# plt.imshow(filtrog[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("Filtro gaussiano (sigma = 0.5)")

# plt.show()

```
2) Si se quiere observar la imagen original vs la magnitud de los gradientes de Sobel, descomentar:

```python
# plt.figure(figsize = (8,8))

# plt.subplot(1,2,1)
# plt.imshow(datos1[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("Original")

# plt.subplot(1,2,2)
# plt.imshow(magnitud[:, :, corteen], cmap="gray", vmin = 0, vmax = 10)
# plt.title("Magnitud gradiente")

# plt.show()

```
3) Si se quiere observar la imagen original vs el resultado entregado tras la aplicación de histéresis se debe descomentar:

```python
# plt.figure(figsize = (8,8))

# plt.subplot(1,2,1)
# plt.imshow(datos1[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("Original")

# plt.subplot(1,2,2)
# plt.imshow(histeresis[:, :, corteen], cmap="gray")
# plt.title("Histeresis aplicada")

# plt.show()
```
4) Si se quiere observar un corte vertical y horizontal del kernel de doble cono generado, descomentar:
 ```python
# plt.figure(figsize = (8,8))

# plt.subplot(1,2,1)
# plt.imshow(kernel[centro,:, : ], cmap="gray")
# plt.title("Corte vertical")

# plt.subplot(1,2,2)
# plt.imshow(kernel[:, :, centro + 10], cmap="gray")
# plt.title("Corte horizontal")

# plt.show()
```
Por último, si se quiere ver un corte en el x, en el eje y, y en el eje z de la imagen original, se puede descomentar lo siguiente:
 ```python
# plt.figure(figsize = (8,8))
# plt.subplot(1, 3, 1)

# #Tienen Vmin/Vmax = -0.05/0.05 ya que para valores más grandes no se alcanza a ver bien cada zona con su contraste
# plt.imshow(datos1[corteen, :, :], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("corte en eje x")

# plt.subplot(1, 3, 2)
# plt.imshow(datos1[:, corteen, :], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("corte en eje y")

# plt.subplot(1, 3, 3)
# plt.imshow(datos1[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("corte en eje z")

# plt.show()
```
Cabe recalcar que esta última gráfica se utilizó más que nada para entender el problema, y poder visualizar fácilmente a qué artefactos hacía referencia el enunciado. 

Para ejecutar el código se necesitan las librerías `numpy`, `scipy`, `scikit-image` y `matplotlib`. El archivo `tarea5.mat` debe estar en la misma carpeta que `P1.py` (ya está incluido en el repositorio), y basta con ejecutar el archivo `P1.py` para obtener los cinco vértices.

### Salida:
En este momento, la salida del código es una figura con dos imágenes, que muestran los últimos resultados de la implementación. Esto es, a la izquierda los bordes conseguidos 
tras el preprocesamiento y a la derecha un mapa de votos del acumulador en z = 80 (se eligió este corte ya que quedaba a la mitad de la imagen de 160x160x160, en donde
además los artefactos se observaban en el eje z).
Una vez cerrada la ventana de la imagen, se imprimen primero los cinco vértices detectados en orden, en donde además se indica el eje al que pertenece cada uno (el orden es X, Y, Z, 
y los índices utilizan la convención en donde se comienza desde 0). A continuación de los cinco vértices se imprimen 10 arreglos con la cantidad de votos que obtuvieron. Estos representan
los 10 máximos locales con mayor cantidad de votos, y nos permite observar que a partir del sexto punto los votos son despreciables.
