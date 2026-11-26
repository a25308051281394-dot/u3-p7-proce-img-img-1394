
# Gramillo Dereck NC: 1394
# Ejemplo 1: Espectro de frecuencia

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from funciones_frecuencia_1394 import cargar_imagen

BASE = Path(__file__).resolve().parent.parent
SALIDA = BASE / "resultados-img-1394"
SALIDA.mkdir(exist_ok=True)

imagen = cargar_imagen()

fft = np.fft.fft2(imagen)
espectro = np.log1p(np.abs(np.fft.fftshift(fft)))

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(imagen, cmap="gray")
plt.title("Imagen original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(espectro, cmap="gray")
plt.title("Espectro de frecuencia")
plt.axis("off")

plt.tight_layout()
plt.savefig(SALIDA / "ejemplo1-espectro-1394.png")
plt.show()

print("Ejemplo 1 realizado por Gramillo Dereck")