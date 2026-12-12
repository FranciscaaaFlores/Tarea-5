import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from scipy.ndimage import sobel
from skimage.filters import apply_hysteresis_threshold
datos = loadmat("tarea5.mat")#cargamos el archivo de la imagen tridimensional
print(datos.keys()) #dict_keys(['__header__', '__version__', '__globals__', 'example'])

datos1 = datos["example"].astype(float)
print(datos1.shape) #(160, 160, 160)
print(datos1.min()) #-42.49519348144531
print(datos1.max()) #42.538902282714844
corteen = 80 #Para visualizar elegimos un corte que quede en la mitad

#Y graficamos para poder entender como se ve la imagen tridimensional antes de preprocesarla

# plt.figure(figsize = (8,8))
# plt.subplot(1, 3, 1)

#Tienen Vmin/Vmax = -0.05/0.05 ya que para valores más grandes no se alcanza a ver bien cada zona con su contraste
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
# plt.title("original")

# plt.subplot(1,2,2)
# plt.imshow(filtrog[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
# plt.title("filtro gaussiano")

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
# plt.title("original")

# plt.subplot(1,2,2)
# plt.imshow(magnitud[:, :, corteen], cmap="gray", vmin = 0, vmax = 10)
# plt.title("magnitud gradiente")

# plt.show()
#Definimos los threshold high y low para pasarselos a la función de histeresis
TH_HIGH = 10 #suficiente para no ver los detalles del cerebro, desde 5 desaparece así que se dejo cierto margen
TH_LOW = 3 #se probó con 2 pero los círculos que se traslapaban se veían como una mancha blanca completa, con 3 se alcanza a distinguir más cada anillo
histeresis = apply_hysteresis_threshold(magnitud, TH_LOW, TH_HIGH)

plt.figure(figsize = (8,8))

plt.subplot(1,2,1)
plt.imshow(datos1[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
plt.title("original")

plt.subplot(1,2,2)
plt.imshow(histeresis[:, :, corteen], cmap="gray")
plt.title("Histeresis aplicada")

plt.show()