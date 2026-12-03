# Bitácora del proceso de diseño

> Generada automáticamente desde `experiments/registry.jsonl` con `make report`. No editar a mano: cualquier cambio se registra desde los notebooks (`run_experiment` y las celdas Markdown de notas y conclusiones).

## Notas del proyecto

### N01 · Propiedad del problema — Referencias de partida

*2026-11-29T17:08:51+01:00*

El error Bayesiano del 3 % es el objetivo: un error de entrenamiento muy por debajo no es una mejora, sino una señal de que la red memoriza. En el otro extremo, predecir siempre «no satisfecho» da un 43,9 % de error. Las clases están moderadamente desbalanceadas (56/44), así que la accuracy es una métrica razonable. Con 2.589 ejemplos de dev, cada error vale 0,04 pp y entre repeticiones de una misma red hay diferencias de 0,2-0,4 pp, por lo que diferencias menores no se interpretan como mejoras.

### N02 · Desviación / limitación — Escalado de los datos preparados

*2026-11-29T17:08:51+01:00*

El notebook de preparación escala con min-max sobre todo el conjunto antes de separar las particiones. Se comprueba que en la partición de entrenamiento los 27 atributos también van de 0 a 1, así que el escalado equivale a uno calculado solo con entrenamiento y no hay fuga de información. Eso sí, los atributos no quedan centrados: sus medias van de 0,1 a 0,9. Las columnas one-hot complementarias (p. ej. Gender_female/Gender_male) se mantienen, porque no causan problemas a una red neuronal.

### N03 · Propiedad del problema — El sesgo depende del tamaño de la red, no del optimizador

*2026-11-29T17:08:51+01:00*

Cambiar de optimizador (SGD con momentum, RMSprop) o entrenar el doble de épocas apenas mueve el error de entrenamiento, mientras que pasar de 16 a 64 neuronas lo baja 1,5 pp. En la curva de error frente al tamaño, el error de dev tiene su mínimo hacia [64] (unos 2.000 parámetros); a partir de ahí las redes sin regularizar memorizan y generalizan peor.

### N04 · Propiedad del problema — Regularizar una red grande funciona mejor que usar una pequeña

*2026-11-29T17:08:51+01:00*

La red [64,64] con dropout (4,06 %) generaliza claramente mejor que la red simple [64] sin regularizar (4,90 %). La L2, AdamW y el early stopping, en cambio, solo llegan al nivel de la red simple. El dropout mantiene la capacidad de la red pero impide que dependa de neuronas concretas.

### N05 · Propiedad del problema — Dónde se equivoca la red (revisión 2)

*2026-11-29T21:37:52+01:00*

El 2,6 % de dev se falla en las 5 repeticiones y otro 2,6 % solo en algunas, casos frontera que dependen de la inicialización. Solo el 0,5 % se falla siempre y con mucha seguridad, y la mayoría de los errores tienen probabilidades cercanas a 0,5: la red duda, y hay pocos casos que parezcan etiquetas mal puestas. Los falsos negativos (43) son pasajeros satisfechos que viajan sobre todo por motivos personales y casi nunca en Business, un perfil que suele estar insatisfecho; lo que los distingue son las buenas valoraciones del wifi y del embarque online. Los falsos positivos (23) son viajeros de negocios, un perfil que suele salir satisfecho, que no lo estaban aunque sus valoraciones se parecen a las de los satisfechos. La red no falla al azar: falla con los pasajeros que se salen del comportamiento típico de su grupo, y para aprender esas excepciones harían falta más ejemplos de ellas.

### FINAL · Decisión de diseño — Modelo final congelado: E17 (semilla 0)

*2026-12-03T10:37:50+01:00*

E17 tiene el menor error de validación medio (3,58 ± 0,22 % en 5 repeticiones) sin sesgo ni varianza destacables; E18 (más dropout) no lo mejora y la curva de aprendizaje indica que el error restante depende de la cantidad de datos. Se entrena con la semilla 0, la repetición con menor error de validación (3,36 %).

## Experimentos

### E01 · logistic_regression

- **Ciclo / fase:** 0 / Línea base · **padre:** —
- **Configuración:** `[] (logística) | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** —
- **Ejecutado:** 2026-11-29T16:38:03+01:00 · commit `3245658`

**Diagnóstico previo.** Sin modelo previo; la clase mayoritaria da un 43,9 % de error.

**Hipótesis.** Un modelo lineal debería explicar buena parte del problema, pero lejos del 3 %.

**Cambio.** Red sin capas ocultas (regresión logística).

**Resultado.** 28 parámetros. Error train 12.57 ± 0.05 %, error dev 13.57 ± 0.05 %.

- Sesgo evitable: +9.57 pp (umbral de ruido ±0.46 pp) → **significativo**
- Varianza: +0.99 pp (umbral de ruido ±1.42 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** La regresión logística baja el error del 43,9 % al 12,6 % en train y al 13,6 % en dev: gran parte del problema es lineal, pero queda un sesgo enorme (+9,6 pp).

**Siguiente paso.** Añadir una capa oculta (E02).

### E02 · mlp_16

- **Ciclo / fase:** 0 / Línea base · **padre:** E01
- **Configuración:** `[16] | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [] → [16]
- **Ejecutado:** 2026-11-29T16:39:28+01:00 · commit `3245658`

**Diagnóstico previo.** E01 es lineal y no puede capturar interacciones entre atributos.

**Hipótesis.** Una capa oculta pequeña debería bajar claramente el error.

**Cambio.** Una capa oculta de 16 neuronas ReLU.

**Resultado.** 465 parámetros. Error train 5.36 ± 0.27 %, error dev 5.76 ± 0.24 %.

- Sesgo evitable: +2.36 pp (umbral de ruido ±0.31 pp) → **significativo**
- Varianza: +0.41 pp (umbral de ruido ±0.97 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Con una capa de 16 neuronas el error cae al 5,4 % en train y al 5,8 % en dev: las interacciones entre atributos explican más de la mitad del error lineal. Sigue habiendo sesgo (+2,4 pp).

**Siguiente paso.** Antes de buscar más capacidad, revisar la escala de las entradas (E03).

### E03 · mlp_16_standardized

- **Ciclo / fase:** 0 / Preprocesado · **padre:** E02
- **Configuración:** `[16] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.input_normalization`: none → standardize
- **Ejecutado:** 2026-11-29T16:40:53+01:00 · commit `3245658`

**Diagnóstico previo.** Las entradas están en [0,1] pero no centradas (medias de 0,1 a 0,9).

**Hipótesis.** Con entradas centradas el descenso por gradiente converge mejor y el error de entrenamiento debería bajar en las mismas épocas.

**Cambio.** Estandarización de entradas con la media y desviación de entrenamiento.

**Resultado.** 520 parámetros. Error train 4.77 ± 0.25 %, error dev 5.49 ± 0.33 %.

- Sesgo evitable: +1.77 pp (umbral de ruido ±0.30 pp) → **significativo**
- Varianza: +0.72 pp (umbral de ruido ±0.94 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Estandarizar las entradas baja el error de train de 5,36 % a 4,77 %, una mejora clara, y el de dev de 5,76 % a 5,49 %. Se adopta para todo lo que sigue. El sesgo (+1,8 pp) sigue siendo el problema principal.

**Siguiente paso.** Reducir el sesgo: más capacidad o un entrenamiento mejor.

### E04 · width_64

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[64] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [16] → [64]
- **Ejecutado:** 2026-11-29T16:42:20+01:00 · commit `3245658`

**Diagnóstico previo.** E03 tiene sesgo alto: error de train claramente por encima del 3 %.

**Hipótesis.** Con 16 neuronas la red se queda corta; con 64 debería ajustar mejor.

**Cambio.** Capa oculta de 16 → 64 neuronas.

**Resultado.** 1,912 parámetros. Error train 3.27 ± 0.20 %, error dev 4.90 ± 0.44 %.

- Sesgo evitable: +0.27 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +1.63 pp (umbral de ruido ±0.88 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Con 64 neuronas el error de train baja a 3,27 %, ya cerca del 3 %, y el de dev mejora claramente (4,90 %). Aparece algo de varianza (+1,6 pp).

**Siguiente paso.** Es el mejor tamaño sin regularizar.

### E05 · 64x2

- **Ciclo / fase:** 1 / Sesgo · **padre:** E04
- **Configuración:** `[64,64] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64] → [64, 64]
- **Ejecutado:** 2026-11-29T16:43:54+01:00 · commit `3245658`

**Diagnóstico previo.** Se busca el límite de capacidad útil.

**Hipótesis.** Una segunda capa permite combinar las características de la primera; se espera que el error de train baje más, con riesgo de memorizar.

**Cambio.** Segunda capa oculta de 64 neuronas: [64] → [64,64].

**Resultado.** 6,072 parámetros. Error train 1.11 ± 0.21 %, error dev 6.23 ± 0.25 %.

- Sesgo evitable: -1.89 pp (umbral de ruido ±0.15 pp) → no significativo
- Varianza: +5.12 pp (umbral de ruido ±0.96 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Con dos capas de 64 el error de train cae al 1,11 %, muy por debajo del 3 %: la red memoriza. El error de dev empeora claramente (6,23 %).

**Siguiente paso.** Base para probar la regularización: tiene capacidad de sobra.

### E06 · 128x2

- **Ciclo / fase:** 1 / Sesgo · **padre:** E05
- **Configuración:** `[128,128] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64, 64] → [128, 128]
- **Ejecutado:** 2026-11-29T16:45:40+01:00 · commit `3245658`

**Diagnóstico previo.** Se busca el límite de capacidad útil.

**Hipótesis.** Duplicando la anchura, la red debería memorizar aún más el entrenamiento.

**Cambio.** Anchura de las dos capas 64 → 128: [128,128].

**Resultado.** 20,280 parámetros. Error train 0.17 ± 0.13 %, error dev 5.77 ± 0.25 %.

- Sesgo evitable: -2.83 pp (umbral de ruido ±0.06 pp) → no significativo
- Varianza: +5.60 pp (umbral de ruido ±0.92 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Con [128,128] la red memoriza casi todo el entrenamiento (0,17 % de error) y el dev se queda en 5,77 %, peor que con [64].

**Siguiente paso.** Confirma que, sin regularizar, más tamaño no ayuda.

### E07 · 64_epochs_200

- **Ciclo / fase:** 1 / Sesgo · **padre:** E04
- **Configuración:** `[64] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=200` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.epochs`: 100 → 200
- **Ejecutado:** 2026-11-29T16:48:29+01:00 · commit `3245658`

**Diagnóstico previo.** Se comprueba si [64] había terminado de aprender en 100 épocas.

**Hipótesis.** Si la red no había convergido, más épocas reducirán el error de train.

**Cambio.** Épocas 100 → 200.

**Resultado.** 1,912 parámetros. Error train 2.73 ± 0.17 %, error dev 5.08 ± 0.47 %.

- Sesgo evitable: -0.27 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +2.35 pp (umbral de ruido ±0.89 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Con 200 épocas, [64] baja el error de train al 2,73 %, pero el de dev no mejora (5,08 %): lo ganado en entrenamiento se pierde en varianza.

**Siguiente paso.** Mantener 100 épocas.

### E08 · 64_sgd_momentum

- **Ciclo / fase:** 1 / Sesgo · **padre:** E04
- **Configuración:** `[64] | entrada estandarizada | - | sgd lr=0.01, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → sgd, `train.learning_rate`: 0.001 → 0.01
- **Ejecutado:** 2026-11-29T16:49:53+01:00 · commit `3245658`

**Diagnóstico previo.** Se comprueba si el optimizador limita el aprendizaje.

**Hipótesis.** SGD con momentum es la alternativa clásica a Adam; si Adam no fuera adecuado, se notaría aquí.

**Cambio.** Adam → SGD con momentum 0,9 (lr 1e-2, porque SGD no adapta el tamaño del paso).

**Resultado.** 1,912 parámetros. Error train 3.49 ± 0.26 %, error dev 5.55 ± 0.68 %.

- Sesgo evitable: +0.49 pp (umbral de ruido ±0.26 pp) → **significativo**
- Varianza: +2.05 pp (umbral de ruido ±0.94 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** SGD con momentum no mejora a Adam: el error de train es parecido (3,49 %) y el de dev peor y más irregular entre repeticiones (5,55 ± 0,68 %).

**Siguiente paso.** Mantener Adam.

### E09 · 64_rmsprop

- **Ciclo / fase:** 1 / Sesgo · **padre:** E04
- **Configuración:** `[64] | entrada estandarizada | - | rmsprop lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → rmsprop
- **Ejecutado:** 2026-11-29T16:51:18+01:00 · commit `3245658`

**Diagnóstico previo.** Se comprueba si el optimizador limita el aprendizaje.

**Hipótesis.** RMSprop adapta el paso de cada peso como Adam, pero sin momentum.

**Cambio.** Adam → RMSprop (lr 1e-3).

**Resultado.** 1,912 parámetros. Error train 3.39 ± 0.21 %, error dev 5.10 ± 0.42 %.

- Sesgo evitable: +0.39 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +1.71 pp (umbral de ruido ±0.90 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** RMSprop da prácticamente lo mismo que Adam (train 3,39 %, dev 5,10 %).

**Siguiente paso.** Mantener Adam: el optimizador no es lo que limita al modelo.

### E10 · 64x2_dropout03

- **Ciclo / fase:** 2 / Varianza · **padre:** E05
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.0 → 0.3
- **Ejecutado:** 2026-11-29T16:53:06+01:00 · commit `3245658`

**Diagnóstico previo.** E05 ([64,64]) memoriza: error de train muy por debajo del 3 % y varianza alta.

**Hipótesis.** Al no poder depender de neuronas concretas, la red debería memorizar menos.

**Cambio.** Dropout 0,3 tras cada capa oculta.

**Resultado.** 6,072 parámetros. Error train 3.21 ± 0.08 %, error dev 4.06 ± 0.17 %.

- Sesgo evitable: +0.21 pp (umbral de ruido ±0.25 pp) → no significativo
- Varianza: +0.85 pp (umbral de ruido ±0.81 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** El dropout 0,3 baja el error de dev de [64,64] de 6,23 % a 4,06 %, y también mejora claramente a la red más simple [64] (4,90 %). El error de train vuelve al nivel del 3 %.

**Siguiente paso.** Es el mejor regularizador; se combina con los demás en el paso siguiente.

### E11 · 64x2_l2_1e-3

- **Ciclo / fase:** 2 / Varianza · **padre:** E05
- **Configuración:** `[64,64] | entrada estandarizada | L2=1e-3 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 0.001
- **Ejecutado:** 2026-11-29T16:54:42+01:00 · commit `3245658`

**Diagnóstico previo.** E05 ([64,64]) memoriza: error de train muy por debajo del 3 % y varianza alta.

**Hipótesis.** Penalizar los pesos grandes suaviza la frontera de decisión.

**Cambio.** Penalización L2 con λ = 1e-3.

**Resultado.** 6,072 parámetros. Error train 3.87 ± 0.13 %, error dev 4.64 ± 0.34 %.

- Sesgo evitable: +0.87 pp (umbral de ruido ±0.27 pp) → **significativo**
- Varianza: +0.77 pp (umbral de ruido ±0.87 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** La L2 con λ = 1e-3 corta la varianza, pero a costa de sesgo (train 3,87 %): el dev se queda en 4,64 %.

**Siguiente paso.** Peor que el dropout; se probará una L2 más suave junto a él.

### E12 · 64x2_adamw

- **Ciclo / fase:** 2 / Varianza · **padre:** E05
- **Configuración:** `[64,64] | entrada estandarizada | - | adamw lr=1e-3, bs=64, ép=100, WD=0.1` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → adamw, `train.weight_decay`: 0.0 → 0.1
- **Ejecutado:** 2026-11-29T16:56:24+01:00 · commit `3245658`

**Diagnóstico previo.** E05 ([64,64]) memoriza: error de train muy por debajo del 3 % y varianza alta.

**Hipótesis.** El weight decay de AdamW encoge todos los pesos por igual en cada paso; debería tener un efecto parecido a la L2 pero más fácil de controlar.

**Cambio.** Adam → AdamW con weight decay 0,1.

**Resultado.** 6,072 parámetros. Error train 2.71 ± 0.14 %, error dev 4.59 ± 0.31 %.

- Sesgo evitable: -0.29 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +1.88 pp (umbral de ruido ±0.85 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** AdamW con weight decay 0,1 deja el dev en 4,59 %, parecido a la L2, y la red sigue con varianza alta (+1,9 pp).

**Siguiente paso.** Peor que el dropout; se probará también combinado con él.

### E13 · 64x2_early_stopping

- **Ciclo / fase:** 2 / Varianza · **padre:** E05
- **Configuración:** `[64,64] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.epochs`: 100 → 300, `train.early_stopping_patience`: None → 15
- **Ejecutado:** 2026-11-29T16:57:00+01:00 · commit `3245658`

**Diagnóstico previo.** E05 ([64,64]) memoriza: error de train muy por debajo del 3 % y varianza alta.

**Hipótesis.** Si la pérdida de dev empieza a subir durante el entrenamiento, parar antes evita la memorización.

**Cambio.** Early stopping (paciencia 15 épocas, máximo 300, recupera los mejores pesos).

**Resultado.** 6,072 parámetros. Error train 3.21 ± 0.20 %, error dev 5.02 ± 0.30 %.

- Sesgo evitable: +0.21 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +1.81 pp (umbral de ruido ±0.89 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** El early stopping detiene el entrenamiento hacia la época 21 y deja el dev en 5,02 %: para demasiado pronto, antes de que la red aprenda lo suficiente.

**Siguiente paso.** Por sí solo no basta; se probará con el dropout, que retrasa la memorización.

### E14 · dropout_l2

- **Ciclo / fase:** 3 / Varianza · **padre:** E10
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 0.0001
- **Ejecutado:** 2026-11-29T16:58:51+01:00 · commit `3245658`

**Diagnóstico previo.** E10 todavía tiene algo de varianza.

**Hipótesis.** Dropout y L2 actúan de forma distinta; una L2 suave podría sumarse sin quitar demasiada capacidad.

**Cambio.** Se añade L2 con λ = 1e-4.

**Resultado.** 6,072 parámetros. Error train 3.40 ± 0.06 %, error dev 3.89 ± 0.08 %.

- Sesgo evitable: +0.40 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.49 pp (umbral de ruido ±0.80 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Añadir L2 suave (1e-4) al dropout baja el dev a 3,89 %, con la menor variación entre repeticiones hasta ahora (±0,08 pp).

**Siguiente paso.** Se adopta y se le añade early stopping (E16).

### E15 · dropout_adamw

- **Ciclo / fase:** 3 / Varianza · **padre:** E10
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3 | adamw lr=1e-3, bs=64, ép=100, WD=0.1` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → adamw, `train.weight_decay`: 0.0 → 0.1
- **Ejecutado:** 2026-11-29T17:00:43+01:00 · commit `3245658`

**Diagnóstico previo.** E10 todavía tiene algo de varianza.

**Hipótesis.** El weight decay de AdamW podría complementar al dropout igual que la L2.

**Cambio.** Adam → AdamW con weight decay 0,1.

**Resultado.** 6,072 parámetros. Error train 3.69 ± 0.07 %, error dev 3.95 ± 0.17 %.

- Sesgo evitable: +0.69 pp (umbral de ruido ±0.26 pp) → **significativo**
- Varianza: +0.25 pp (umbral de ruido ±0.81 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** AdamW junto al dropout deja el dev en 3,95 %: no mejora a la combinación con L2 y añade algo más de sesgo.

**Siguiente paso.** Se descarta AdamW.

### E16 · dropout_l2_es

- **Ciclo / fase:** 3 / Varianza · **padre:** E14
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.epochs`: 100 → 300, `train.early_stopping_patience`: None → 15
- **Ejecutado:** 2026-11-29T17:02:47+01:00 · commit `3245658`

**Diagnóstico previo.** E14 (dropout + L2) es la mejor combinación de dos regularizadores.

**Hipótesis.** Parar en el mínimo de la pérdida de dev podría quitar la varianza que queda.

**Cambio.** Se añade early stopping (paciencia 15 épocas, máximo 300).

**Resultado.** 6,072 parámetros. Error train 3.41 ± 0.18 %, error dev 3.73 ± 0.10 %.

- Sesgo evitable: +0.41 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.32 pp (umbral de ruido ±0.79 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Con dropout, L2 y early stopping el dev baja a 3,73 %. El entrenamiento se detiene hacia la época 94, cuando la pérdida en dev deja de mejorar. A cambio, el error de train sube al 3,41 %: la regularización ha devuelto algo de sesgo.

**Siguiente paso.** Recuperar capacidad con una red más ancha, manteniendo la regularización (E17).

### E17 · 128x2_regularized

- **Ciclo / fase:** 4 / Sesgo · **padre:** E16
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64, 64] → [128, 128]
- **Ejecutado:** 2026-11-29T17:04:54+01:00 · commit `3245658`

**Diagnóstico previo.** E16 tiene poca varianza, pero el error de train ha vuelto a quedar algo por encima del 3 %.

**Hipótesis.** Con dropout, L2 y early stopping, una red más ancha debería recuperar capacidad sin volver a memorizar.

**Cambio.** Anchura de las dos capas 64 → 128: [128,128].

**Resultado.** 20,280 parámetros. Error train 2.93 ± 0.13 %, error dev 3.58 ± 0.22 %.

- Sesgo evitable: -0.07 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +0.65 pp (umbral de ruido ±0.77 pp) → no significativa
- Ni sesgo ni varianza superan el ruido de medida: el modelo está en el límite medible.

**Conclusión.** La red [128,128] con dropout 0,3, L2 1e-4 y early stopping consigue el menor error de dev (3,58 ± 0,22 %). El error de train (2,93 %) vuelve al nivel del 3 %, y ni el sesgo ni la varianza destacan ya sobre la variación entre repeticiones.

**Siguiente paso.** Candidato a modelo final.

### E18 · 128x2_dropout04

- **Ciclo / fase:** 4 / Varianza · **padre:** E17
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.4, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.3 → 0.4
- **Ejecutado:** 2026-11-29T17:07:32+01:00 · commit `3245658`

**Diagnóstico previo.** Se comprueba si la red ancha admite más regularización.

**Hipótesis.** Con el doble de neuronas, un dropout mayor podría bajar algo más la varianza.

**Cambio.** Dropout 0,3 → 0,4.

**Resultado.** 20,280 parámetros. Error train 3.11 ± 0.15 %, error dev 3.67 ± 0.11 %.

- Sesgo evitable: +0.11 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +0.56 pp (umbral de ruido ±0.78 pp) → no significativa
- Ni sesgo ni varianza superan el ruido de medida: el modelo está en el límite medible.

**Conclusión.** Con dropout 0,4 el dev queda en 3,67 %, sin diferencia clara con E17: más regularización ya no aporta.

**Siguiente paso.** Se mantiene E17.

### L01 · learning_curve_25pct

- **Ciclo / fase:** 4 / Diagnóstico · **padre:** E17
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15), train=25%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.25
- **Ejecutado:** 2026-11-29T18:14:22+01:00 · commit `a9137b9` (código con cambios sin commit)

**Diagnóstico previo.** E17 ya no tiene sesgo ni varianza destacables; se comprueba si el error restante depende de los datos.

**Hipótesis.** Si el error restante se debe a la falta de datos, el error de validación bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E17 entrenada con el 25% del conjunto de entrenamiento.

**Resultado.** 20,280 parámetros. Error train 1.52 ± 0.13 %, error dev 5.48 ± 0.14 %.

- Sesgo evitable: -1.48 pp (umbral de ruido ±0.34 pp) → no significativo
- Varianza: +3.97 pp (umbral de ruido ±0.96 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

### L02 · learning_curve_50pct

- **Ciclo / fase:** 4 / Diagnóstico · **padre:** E17
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15), train=50%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.5
- **Ejecutado:** 2026-11-29T18:15:34+01:00 · commit `a9137b9` (código con cambios sin commit)

**Diagnóstico previo.** E17 ya no tiene sesgo ni varianza destacables; se comprueba si el error restante depende de los datos.

**Hipótesis.** Si el error restante se debe a la falta de datos, el error de validación bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E17 entrenada con el 50% del conjunto de entrenamiento.

**Resultado.** 20,280 parámetros. Error train 2.21 ± 0.35 %, error dev 4.56 ± 0.15 %.

- Sesgo evitable: -0.79 pp (umbral de ruido ±0.29 pp) → no significativo
- Varianza: +2.35 pp (umbral de ruido ±0.87 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

### L03 · learning_curve_75pct

- **Ciclo / fase:** 4 / Diagnóstico · **padre:** E17
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15), train=75%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.75
- **Ejecutado:** 2026-11-29T18:17:05+01:00 · commit `a9137b9` (código con cambios sin commit)

**Diagnóstico previo.** E17 ya no tiene sesgo ni varianza destacables; se comprueba si el error restante depende de los datos.

**Hipótesis.** Si el error restante se debe a la falta de datos, el error de validación bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E17 entrenada con el 75% del conjunto de entrenamiento.

**Resultado.** 20,280 parámetros. Error train 2.67 ± 0.19 %, error dev 3.95 ± 0.33 %.

- Sesgo evitable: -0.33 pp (umbral de ruido ±0.26 pp) → no significativo
- Varianza: +1.28 pp (umbral de ruido ±0.81 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** El error de validación de la configuración de E17 baja de forma sostenida con el tamaño del entrenamiento (5,48 % con el 25 % de los datos, 4,56 % con el 50 %, 3,95 % con el 75 % y 3,58 % con el 100 %) y no se ha aplanado. La brecha con el error de entrenamiento se cierra a la vez (de 4,0 a 0,65 pp). El error que queda se debe sobre todo a la cantidad de datos, no al modelo.

**Siguiente paso.** Parar en E17: ningún cambio de arquitectura o regularización ataca ya el error restante, y la única medida que lo haría (más datos) no está disponible.

## Accesos al conjunto de test

- 2026-12-03T10:38:29+01:00: Evaluación final de E17 (semilla 0)
