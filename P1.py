import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
datos = loadmat("tarea5.mat")#cargamos el archivo de la imagen tridimensional
print(datos.keys()) #dict_keys(['__header__', '__version__', '__globals__', 'example'])

datos1 = datos["example"].astype(float)
print(datos1.shape) #(160, 160, 160)
print(datos1.min()) #-42.49519348144531
print(datos1.max()) #42.538902282714844
corteen = 80 #Para visualizar elegimos un corte que quede en la mitad

#Y graficamos para poder entender como se ve la imagen tridimensional antes de preprocesarla
plt.figure(figsize = (8,8))
plt.subplot(1, 3, 1)
#Tienen Vmin/Vmax = -0.05/0.05 ya que para valores más grandes no se alcanza a ver bien cada zona con su contraste
plt.imshow(datos1[corteen, :, :], cmap="gray", vmin = -0.05, vmax = 0.05)
plt.title("corte en eje x")

plt.subplot(1, 3, 2)
plt.imshow(datos1[:, corteen, :], cmap="gray", vmin = -0.05, vmax = 0.05)
plt.title("corte en eje y")

plt.subplot(1, 3, 3)
plt.imshow(datos1[:, :, corteen], cmap="gray", vmin = -0.05, vmax = 0.05)
plt.title("corte en eje z")

plt.show()

