import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from scipy.ndimage import sobel
from skimage.filters import apply_hysteresis_threshold
from scipy.signal import fftconvolve
from skimage.feature import peak_local_max

datos = loadmat("tarea5.mat")#cargamos el archivo de la imagen tridimensional
#print(datos.keys()) 
#dict_keys(['__header__', '__version__', '__globals__', 'example'])

datos1 = datos["example"].astype(float)
#print(datos1.shape) 
#(160, 160, 160)
#print(datos1.min()) 
#-42.49519348144531
#print(datos1.max()) 
#42.538902282714844
corteen = 80 #Para visualizar elegimos un corte que quede en la mitad

#Y graficamos para poder entender como se ve la imagen tridimensional antes de preprocesarla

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

#Seguimos los pasos vistos en clases: filtro/detección de bordes -> agrupación por votación -> búsqueda de máx conteo de votos

#Detección de bordes
#En la primera mirada a la imagen y según el enunciado es posible saber que los artefactos son conos doble (en donde se ven 
#como cortes círculares en las imagenes). Para detectar los bordes tomaremos de referencia pasos del método de canny
#comenzamos con filtro pasabajos gausseano, como está permitido utilizar funciones para el preprocesamiento utilizare
#funciones para el filtro, sobel y para histeresis
filtrog = gaussian_filter(datos1, sigma = 0.5) #sigma = 1 no permite ver bien el círculo de abajo de los que se translapan

# plt.figure(figsize = (8,8))

# plt.subplot(1,2,1)
# plt.imshow(datos1[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("Original")

# plt.subplot(1,2,2)
# plt.imshow(filtrog[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("Filtro gaussiano (sigma = 0.5)")

# plt.show()

#determinamos los potenciales usando Sobel
gradx = sobel(filtrog, axis = 0)
grady = sobel(filtrog, axis = 1)
gradz = sobel(filtrog, axis = 2)
#Y sacamos la magnitud para poder aplicar histeresis después
magnitud = np.sqrt(gradx **2 + grady ** 2 + gradz ** 2)

# plt.figure(figsize = (8,8))

# plt.subplot(1,2,1)
# plt.imshow(datos1[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("Original")

# plt.subplot(1,2,2)
# plt.imshow(magnitud[:, :, corteen], cmap="gray", vmin = 0, vmax = 10)
# plt.title("Magnitud gradiente")

# plt.show()

#Definimos los threshold high y low para pasarselos a la función de histeresis
TH_HIGH = 10 #suficiente para no ver los detalles del cerebro, desde 5 desaparece así que se dejo cierto margen
TH_LOW = 3 #se probó con 2 pero los círculos que se traslapaban se veían como una mancha blanca completa, con 3 se alcanza a distinguir más cada anillo
histeresis = apply_hysteresis_threshold(magnitud, TH_LOW, TH_HIGH)

# plt.figure(figsize = (8,8))

# plt.subplot(1,2,1)
# plt.imshow(datos1[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("Original")

# plt.subplot(1,2,2)
# plt.imshow(histeresis[:, :, corteen], cmap="gray")
# plt.title("Histeresis aplicada")

# plt.show()

#Transformada de Hough
#Para hacer la transformada tomamos de referencia la tranformada de Hough circular de la clase 25
#usando la detección de circunferencias y aplicando la parametrización en polares

#Antes, graficamos una proyección de los conos dobles vistos desde el costado para estimar su altura
# plt.imshow(np.max(histeresis, axis=1), cmap="gray") #axis 1 es el eje y, es decir, vemos el plano xz
# plt.show()

centro = 20 #centro del kernel (el vértice). Es quien además define el tamaño del kernel en tamañodelk
tamañodelk = 2*centro + 1 
kernel = np.zeros((tamañodelk, tamañodelk, tamañodelk)) #se crea el kernel vacío con las dimensiones calculadas, en donde
#se dibujará el doble cono
theta = np.linspace(0, 2* np.pi, 1000) #ángulos para recorrer el círculo, es importante mencionar que se probó con 500 en vez de 1000 pero esto 
#hacía que los votos de los vértices incorrectos no fueran despreciables

for altura in range(-centro, centro + 1): #alturas del cono (centro también define su largo)
    #en polares, p (rho) es el radio del cono a una determinada altura
    p = abs(altura) / np.sqrt(2)
    x = centro + p * np.cos(theta) #parametrización del cono doble
    y = centro + p * np.sin(theta)
    z = centro + altura

    x1 = np.round(x).astype(int) #se redondea al vóxel más cercano para usarlo como índice
    y1 = np.round(y).astype(int)

    kernel[x1, y1, z] = 1 #marca en el kernel el círculo a distancia "altura" del vértice

# plt.figure(figsize = (8,8))

# plt.subplot(1,2,1)
# plt.imshow(kernel[centro,:, : ], cmap="gray")
# plt.title("Corte vertical")

# plt.subplot(1,2,2)
# plt.imshow(kernel[:, :, centro + 10], cmap="gray")
# plt.title("Corte horizontal")

# plt.show()

#implementamos el acumulador con una convolución tridimensional, acelerando el proceso mediante la transformada de Fourier
acumulador = fftconvolve(histeresis, kernel, mode = "same")

plt.figure(figsize = (8,8))

plt.subplot(1,2,1)
plt.imshow(histeresis[:,:, corteen], cmap="gray")
plt.title("Bordes")

plt.subplot(1,2,2)
plt.imshow(acumulador[:, :, corteen], cmap="gray")
plt.title("Acumulador")

plt.show()

#con ayuda de una función de máximos locales identificamos las 5 coordenadas que tienen mayor cantidad de votos, 
#es decir, las que tienen mayor probabilidad de ser vértices
vertices = peak_local_max(acumulador, num_peaks= 5, min_distance=5)
print("              X   Y   Z")
for i in range(5):
    print(f"Vértice {i + 1}: {vertices[i][0]:4}{vertices[i][1]:4}{vertices[i][2]:4}")

#Para confirmar que los puntos dados sean aquellos con la mayor cantidad de votos, identificamos los 10 con más votos
#e imprimimos cuantos tienen.
puntos = peak_local_max(acumulador, num_peaks=10, min_distance=5)
for punto in puntos:
    print(punto, acumulador[tuple(punto)])