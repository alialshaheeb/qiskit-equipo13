# LiH y LiF con VQE: curvas de energía, hardware real y estabilidad frente a campos eléctricos

**Equipo 13 · Qiskit Fall Fest Madrid 2026 · BasQ Track 1 (química cuántica)**

El resultado final del proyecto es el cuaderno **[`LiH_LiF_campo_electrico_VQE.ipynb`](LiH_LiF_campo_electrico_VQE.ipynb)** (en español). Es autocontenido: calcula todos los resultados y figuras por sí mismo y no necesita ningún otro archivo del repositorio.

## La pregunta

El LiH y el LiF forman parte de la capa protectora del ánodo de las baterías de litio-metal (la SEI), y esa capa soporta campos eléctricos intensos. El cuaderno compara los dos enlaces con el mismo método cuántico (VQE) y responde a una pregunta concreta: **¿cuál de los dos aguanta mejor un campo eléctrico?**

Es un primer paso para entender esos enlaces a nivel molecular, no una simulación de la batería: la SEI real es un sólido.

## Resultado principal

En la ejecución completa guardada en [`results/final`](results/final), **el LiF es más estable que el LiH en las 6 métricas** fijadas de antemano. Pasa con 2 y con 6 qubits. Los campos críticos, en V/Å, son:

| Molécula | Hacia el Li (2q / 6q) | Opuesto (2q / 6q) |
|---|---|---|
| LiH | 2.35 / 2.40 | 1.48 / 1.45 |
| LiF | 3.12 / 3.10 | 1.79 / 1.85 |

- **Hacia el Li:** el campo separa los iones Li⁺ y X⁻.
- **Opuesto:** el campo devuelve el electrón al Li.

Pasar de 2 a 6 qubits cambia cada campo crítico mucho menos de lo que separa al LiH del LiF, así que la conclusión no depende del tamaño del modelo.

## Método (el mismo para las dos moléculas)

- **Base:** 6-31G. Con STO-3G el LiF sale mucho menos iónico de lo que es; el cuaderno lo comprueba en la celda «¿Por qué 6-31G?».
- **Campo eléctrico:** método de campo finito. El campo uniforme a lo largo del enlace se añade al Hamiltoniano antes del Hartree-Fock: H(F) = H₀ − F·μ̂.
- **Espacio activo:** orbitales σ con orbitales CASSCF, optimizados en cada distancia y cada campo. Mapeo de paridad con reducción de 2 qubits.
  - **2 qubits** para los resultados principales y el hardware.
  - **6 qubits** como comprobación.
- **Ansatz:**
  - Hartree-Fock + UCCSD de 1 capa en las simulaciones.
  - Un ansatz eficiente en hardware (HEA: 1 capa de RY y un CX) para los circuitos que van al QPU. Con 2 qubits es igual de exacto y usa la mitad de puertas CZ.
- **Referencia exacta:** la diagonalización exacta en el espacio activo (CASCI), en cada punto.

## Estructura del cuaderno

| Sección | Contenido |
|---|---|
| **Opciones** (primera celda) | Interruptores de la ejecución (ver más abajo) |
| **0 · Preparación** | Importaciones, Hamiltoniano con campo, espacios activos, funciones auxiliares, comprobaciones de origen, signo, qubits y VQE para las dos moléculas, y «¿Por qué 6-31G?» |
| **1 · Curvas de energía** | Curvas de energía potencial (PES) de LiH y LiF sin campo, una tras otra, con VQE frente al exacto: distancia de enlace, frecuencia, energía de enlace, dipolo y cruce iónico-covalente |
| **2 · Hardware real de IBM** | **2.1** Recursos (qubits, CZ, fidelidad estimada y disparos).<br>**2.2** Escalera de ruido simulada: exacto → ideal → solo disparos → chip ruidoso (FakeFez) → ZNE.<br>**2.3** QPU real, sin mitigar y mitigado (TREX, ZNE, desacoplamiento dinámico y *twirling*). Solo se ejecuta con `TRUE_Hardware = True` |
| **3 · Campos eléctricos uniformes** | **3.1** PES con 0.44, 1.0, 1.5 y 2.0 V/Å en los dos sentidos.<br>**3.2** Comprobación con 6 qubits.<br>**3.3** Campos críticos.<br>**3.4** Comparación de estabilidad con 6 métricas |
| **4 · Para el caso de uso** | Qué números y qué código se pueden llevar al entregable de aplicación, y qué no se puede afirmar |
| **Apéndice A · Ansatz** | Comparación de UCCSD (1 y 2 capas), UCCD, pUCCD y ansatz eficientes en hardware, en las dos moléculas y los dos espacios activos |
| **Referencias** | Bibliografía citada en el cuaderno |

La sección 2 se puede ejecutar sin las secciones 1 y 3. Basta con ejecutar en orden: la celda de opciones, 0 · Preparación, Funciones auxiliares, 2.2 y 2.3.

### Opciones

| Variable | Valor por defecto | Para qué sirve |
|---|---|---|
| `QUICK` | `False` | `True` hace una ejecución de prueba: menos puntos y sin la comprobación de 6 qubits |
| `TRUE_Hardware` | `False` | `True` envía los circuitos de 2 qubits de la sección 2 a un QPU real de IBM |
| `IBM_BACKEND` | `"ibm_fez"` | QPU que se usa. Si vuestra cuenta no lo tiene, se elige el menos ocupado |
| `RUN_ANSATZ_APPENDIX` | `True` | `False` se salta el Apéndice A |
| `SIM_LADDER` (celda 2.2) | `True` | `False` se salta el chip ruidoso simulado y la ZNE |
| `HW_RUN`, `HW_JOB_IDS`, `HW_PRECISION` (celda 2.3) | — | Qué trabajos se envían al QPU, IDs de trabajos ya hechos (para recuperarlos sin reenviar) y precisión por observable |

### Tiempo de ejecución

Medido en nuestro equipo, sin QPU:

| Modo | Duración |
|---|---|
| Completo | ~230 min |
| `QUICK = True` | ~55 min |

## Requisitos e instalación

### Versión de Python

- **Probado con Python 3.14.6** (64 bits) en Windows 11.
- **Versión mínima: Python 3.11**, porque `qiskit-aer` 0.18.4, NumPy, SciPy, pandas y Matplotlib la exigen.
- PySCF 2.15.1 se instala sin problemas en Windows nativo con esta versión de Python.

### `requirements.txt`

[`requirements.txt`](requirements.txt) lista todo lo necesario:

- **Versiones exactas** para la pila cuántica, para que todo el equipo obtenga los mismos resultados:
  - `qiskit` 2.6.2
  - `qiskit-aer` 0.18.4
  - `qiskit-ibm-runtime` 0.52.1
  - `qiskit-nature` 0.8.0
  - `qiskit-algorithms` 0.4.0
  - `pyscf` 2.15.1
- **Versiones mínimas** para las librerías numéricas: `numpy`, `scipy`, `pandas` y `matplotlib`.
- **`jupyterlab`**, para abrir el cuaderno.

### Instalación

Se recomienda un entorno virtual. En Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab LiH_LiF_campo_electrico_VQE.ipynb
```

En Linux o macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab LiH_LiF_campo_electrico_VQE.ipynb
```

La carpeta `.venv/` ya está en `.gitignore`.

### Hardware real de IBM (opcional)

1. Guardad vuestra cuenta de IBM Quantum **una vez**, fuera del cuaderno:
   ```python
   from qiskit_ibm_runtime import QiskitRuntimeService
   QiskitRuntimeService.save_account(token="...", instance="...", set_as_default=True)
   ```
   Se guarda en `~/.qiskit/qiskit-ibm.json`. **Nunca pongáis el token en el cuaderno ni lo subáis al repositorio.**
2. Poned `TRUE_Hardware = True` y ejecutad la sección 2.
3. Tened en cuenta la cuota. El plan gratuito da 10 minutos de QPU cada 28 días. Con `HW_RUN = ("raw",)` se envía primero solo el trabajo sin mitigar; la celda imprime los segundos consumidos y los que quedan.

## Contenido del repositorio

| Archivo / carpeta | Qué es |
|---|---|
| [`LiH_LiF_campo_electrico_VQE.ipynb`](LiH_LiF_campo_electrico_VQE.ipynb) | **El cuaderno final** descrito arriba |
| [`results/final/`](results/final) | Salida de la ejecución completa: figuras (`figuras/`), tablas en CSV (`tablas/`) y texto impreso (`salida_texto.txt`). Los nombres empiezan por el número de la celda que los genera |
| [`lithium_battery_bonds_VQE.ipynb`](lithium_battery_bonds_VQE.ipynb) | Cuaderno anterior, en inglés y con base STO-3G: HeH⁺, LiH con menos recursos, hacia el hardware, LiF, dinámica nuclear y campos |
| [`results/HeH/`](results/HeH) | Figura de la curva de HeH⁺ del cuaderno anterior |
| [`requirements.txt`](requirements.txt) | Dependencias de Python |

## Créditos

Basado en el tutorial oficial de BasQ: B. Tirado, *Ground-State Energy of a Molecule with VQE*, BasQ Qiskit Fall Fest 2026 (código: Apache 2.0). Las referencias científicas están al final del cuaderno.
