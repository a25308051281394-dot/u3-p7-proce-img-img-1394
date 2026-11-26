
# Gramillo Dereck NC: 1394
# Ejemplo 2: Filtro Sobel X

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from funciones_frecuencia_1394 import (
    cargar_imagen,
    aplicar_sobel_frecuencia
)

BASE = Path(__file__).resolve().parent.parent
SALIDA = BASE / "resultados-img-1394"
SALIDA.mkdir(exist_ok=True)

imagen = cargar_imagen()

resultado, fft_original, fft_filtrado = aplicar_sobel_frecuencia(imagen, "x")

plt.figure(figsize=(12, 7))

plt.subplot(2, 2, 1)
plt.imshow(imagen, cmap="gray")
plt.title("Imagen original")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(resultado, cmap="gray")
plt.title("Sobel X")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(np.log1p(np.abs(np.fft.fftshift(fft_original))), cmap="gray")
plt.title("Espectro original")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(np.log1p(np.abs(np.fft.fftshift(fft_filtrado))), cmap="gray")
plt.title("Espectro filtrado X")
plt.axis("off")

plt.tight_layout()
plt.savefig(SALIDA / "ejemplo2-sobel-x-1394.png")
plt.show()

print("Ejemplo 2 realizado por Gramillo Dereck NC:1394")