
# Gramillo Dereck NC: 1394
# Ejemplo 4: Magnitud del gradiente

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

sobel_x, _, _ = aplicar_sobel_frecuencia(imagen, "x")
sobel_y, _, _ = aplicar_sobel_frecuencia(imagen, "y")

magnitud = np.sqrt(sobel_x**2 + sobel_y**2)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(imagen, cmap="gray")
plt.title("Imagen original")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(magnitud, cmap="gray")
plt.title("Magnitud del gradiente")
plt.axis("off")

plt.tight_layout()
plt.savefig(SALIDA / "ejemplo4-magnitud-gradiente-1394.png")
plt.show()

print("Ejemplo 4 realizado por Gramillo Dereck NC:1394")