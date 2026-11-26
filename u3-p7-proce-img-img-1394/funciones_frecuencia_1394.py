
# Gramillo Dereck NC: 1394
# Funciones para filtros Sobel en frecuencia

import numpy as np
import matplotlib.pyplot as plt
from skimage import data

def cargar_imagen():
    imagen = data.camera()
    return imagen.astype(float)

def aplicar_sobel_frecuencia(imagen, tipo):
    if tipo == "x":
        kernel = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ])
    else:
        kernel = np.array([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ])

    filas, columnas = imagen.shape

    kernel_completo = np.zeros((filas, columnas))
    kernel_completo[:3, :3] = kernel

    kernel_completo = np.roll(kernel_completo, -1, axis=0)
    kernel_completo = np.roll(kernel_completo, -1, axis=1)

    fft_imagen = np.fft.fft2(imagen)
    fft_kernel = np.fft.fft2(kernel_completo)

    resultado_fft = fft_imagen * fft_kernel
    resultado = np.real(np.fft.ifft2(resultado_fft))

    return resultado, fft_imagen, resultado_fft

def mostrar_espectro(fft, titulo):
    espectro = np.log1p(np.abs(np.fft.fftshift(fft)))

    plt.imshow(espectro, cmap="gray")
    plt.title(titulo)
    plt.axis("off")