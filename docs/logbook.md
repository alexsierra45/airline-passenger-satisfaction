# Bitácora del proceso de diseño

> Generada automáticamente desde `experiments/registry.jsonl` con `make report`. No editar a mano: cualquier cambio se registra desde los notebooks (`log_note`, `log_decision`, `run_experiment`).

## Notas del proyecto

### N01 · Propiedad del problema — Nivel de referencia: error Bayesiano del 3 %

*2026-11-23T22:31:49+01:00*

El enunciado fija un error Bayesiano (mínimo alcanzable) del 3 %, el de los mejores predictores actuales de satisfacción de clientes de aerolíneas. El acierto objetivo es por tanto 97 %. Un error de entrenamiento claramente inferior al 3 % no es una mejora: indica que la red memoriza ruido de las etiquetas.

### N02 · Propiedad del problema — Ruido de medida en el conjunto de validación

*2026-11-23T22:31:49+01:00*

Con 2589 ejemplos de validación, el error estándar de una tasa de error del 5 % es 0.43 pp (cada ejemplo vale 0.039 pp). Diferencias inferiores a ~0.9 pp entre dos entrenamientos aislados no son distinguibles del azar. Por eso cada configuración se entrena con 5 semillas y solo se consideran significativos sesgo o varianza que superen dos errores estándar.

### N03 · Propiedad del problema — Clasificador trivial (clase mayoritaria)

*2026-11-23T22:31:49+01:00*

Predecir siempre 'no satisfecho' (clase mayoritaria) da un error del 43.89 % en entrenamiento y del 43.88 % en dev. Las clases están moderadamente desbalanceadas (56/44), así que la accuracy es una métrica adecuada y no se aplica reponderación de clases.

### N04 · Desviación / limitación — El escalado min-max global no introduce fuga de información apreciable (revisión 2)

*2026-11-23T22:35:20+01:00*

El notebook del profesor escala con min-max sobre todo el conjunto antes de particionar, de modo que en teoría train 've' los extremos de dev y test. Se comprueba que el mínimo y el máximo de cada atributo en el subconjunto de entrenamiento son 0 y 1 (salvo redondeo en coma flotante) en 27 de 27 atributos: el escalado coincide con uno ajustado solo en entrenamiento. Además los extremos vienen fijados por el dominio (escalas 0-5, variables binarias) o por el recorte de outliers. Se acepta el fichero preparado tal cual.

### N05 · Decisión de diseño — Se mantienen las columnas one-hot redundantes

*2026-11-23T22:31:49+01:00*

El one-hot sin drop_first deja pares complementarios (Gender_female/Gender_male, Customer Type, Type of Travel). Esa colinealidad perfecta sí sería un problema en una regresión lineal sin regularizar, pero no lo es para una red entrenada por descenso de gradiente. Se usan los 27 atributos tal como los entrega la preparación del profesor.

### N06 · Propiedad del problema — La varianza restante se debe a la falta de datos

*2026-11-23T22:50:12+01:00*

Con regularización, el error de entrenamiento se queda cerca del 3 % para cualquier tamaño, mientras que el de dev baja sin aplanarse al pasar de 2.071 a 20.714 ejemplos (7,8 % → 4,4 %). Más datos reducirían la brecha. Con el conjunto disponible se espera un suelo de error en dev algo por encima del 4 %.

### N07 · Idea descartada — Ampliar el conjunto de entrenamiento con datos externos

*2026-11-23T22:50:12+01:00*

El dataset original de Kaggle incluye un fichero de entrenamiento con ~104.000 pasajeros adicionales, lo que atacaría directamente la varianza diagnosticada en N06. Se descarta porque el enunciado fija el conjunto de datos y la preparación del profesor, y los resultados dejarían de ser comparables con los de otros grupos.

### N08 · Propiedad del problema — Suelo del error de validación en ~4,1 % con los datos disponibles

*2026-11-23T23:04:23+01:00*

Desde E08, todas las configuraciones con capacidad suficiente y regularización (E08, E09, E10, E11) tienen un error de dev entre 4,05 % y 4,27 %, sin diferencias significativas entre ellas, aunque repartan el error de forma distinta entre sesgo y varianza. Junto con la curva de aprendizaje (N06), esto indica que el límite práctico con 20.714 ejemplos está en torno al 4 %: ~1 pp por encima del error Bayes, atribuible a la falta de datos.

### N09 · Decisión de diseño — Mejor configuración provisional y siguientes pasos

*2026-11-23T23:04:23+01:00*

Mejor configuración hasta ahora: E10, [128, 128, 128] ReLU, dropout 0,2, L2 1e-4, Adam lr 1e-3, batch 64, 100 épocas (error dev 4,05 ± 0,26 %). E08 y E09 no son significativamente distintas. El modelo final todavía NO se congela y el conjunto de test sigue sin usarse. Pasos propuestos: (1) fase de optimización sobre E10 (tamaño de batch, tasa de aprendizaje con decaimiento; BatchNorm solo como ayuda a la optimización); (2) análisis de errores en dev (atributos comunes a los mal clasificados); (3) comparar los finalistas, desempatando por simplicidad (menos parámetros) cuando no haya diferencia significativa; (4) congelar experiments/final_spec.json y ejecutar 03_final_evaluation.ipynb una única vez.

## Experimentos

### E00 · logistic_regression

- **Ciclo / fase:** 0 / Línea base · **padre:** —
- **Configuración:** `[] (logística) | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** —
- **Ejecutado:** 2026-11-23T22:33:07+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** Sin modelo previo. Clasificador trivial: 43,9 % de error (N03).

**Hipótesis.** Varias valoraciones de servicio y la clase del billete están muy correladas con la satisfacción, así que un modelo lineal debería explicar gran parte del problema, pero sin llegar al 3 %.

**Cambio.** Red sin capas ocultas (regresión logística): 27 entradas → 1 neurona sigmoide.

**Resultado.** 28 parámetros. Error train 12.57 ± 0.05 %, error dev 13.57 ± 0.05 %.

- Sesgo evitable: +9.57 pp (umbral de ruido ±0.46 pp) → **significativo**
- Varianza: +0.99 pp (umbral de ruido ±1.42 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** La regresión logística baja el error del 43,9 % (clase mayoritaria) al 12,6 % en entrenamiento y al 13,6 % en dev: gran parte del problema es linealmente separable, pero queda un sesgo evitable de ~9,6 pp, muy por encima del ruido. Train y dev apenas se separan (la diferencia no es significativa), como cabe esperar de un modelo con 28 parámetros.

**Siguiente paso.** Introducir no linealidad con una capa oculta (E01).

### E01 · mlp_16

- **Ciclo / fase:** 1 / Línea base · **padre:** E00
- **Configuración:** `[16] | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [] → [16]
- **Ejecutado:** 2026-11-23T22:34:29+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E00 es un modelo lineal: su error refleja la parte no lineal del problema que no puede capturar.

**Hipótesis.** Una sola capa oculta pequeña basta para capturar interacciones entre atributos y debería bajar claramente el error de entrenamiento respecto a la regresión logística.

**Cambio.** Se añade una capa oculta de 16 neuronas ReLU (inicialización He).

**Resultado.** 465 parámetros. Error train 5.36 ± 0.27 %, error dev 5.76 ± 0.24 %.

- Sesgo evitable: +2.36 pp (umbral de ruido ±0.31 pp) → **significativo**
- Varianza: +0.41 pp (umbral de ruido ±0.97 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Una sola capa oculta de 16 neuronas reduce el error de entrenamiento de 12,6 % a 5,4 %: más de la mitad del error lineal se debe a interacciones no lineales entre atributos. El sesgo evitable (+2,4 pp) sigue siendo significativo y la varianza (+0,4 pp) no lo es. Las curvas siguen bajando lentamente en la época 100.

**Siguiente paso.** Ciclo 1, fase de sesgo: aumentar la capacidad. Primero la anchura de la única capa oculta (E02).

### E02 · mlp_64

- **Ciclo / fase:** 1 / Sesgo · **padre:** E01
- **Configuración:** `[64] | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [16] → [64]
- **Ejecutado:** 2026-11-23T22:36:43+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E01: sesgo evitable +2,4 pp (significativo), varianza +0,4 pp (no significativa).

**Hipótesis.** Con 16 neuronas la capa oculta limita la variedad de combinaciones de atributos que se pueden representar. Cuadruplicar la anchura debería reducir el error de entrenamiento.

**Cambio.** Anchura de la capa oculta 16 → 64 neuronas.

**Resultado.** 1,857 parámetros. Error train 4.20 ± 0.12 %, error dev 4.93 ± 0.32 %.

- Sesgo evitable: +1.20 pp (umbral de ruido ±0.28 pp) → **significativo**
- Varianza: +0.73 pp (umbral de ruido ±0.90 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Cuadruplicar la anchura baja el error de entrenamiento de 5,4 % a 4,2 % y el de dev de 5,8 % a 4,9 %: la capacidad era un cuello de botella. El sesgo evitable (+1,2 pp) sigue siendo significativo. La brecha train-dev crece (+0,4 → +0,7 pp) pero todavía no supera el ruido.

**Siguiente paso.** Seguir reduciendo el sesgo, ahora con profundidad: añadir una segunda capa oculta (E03).

### E03 · mlp_64_64

- **Ciclo / fase:** 1 / Sesgo · **padre:** E02
- **Configuración:** `[64,64] | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64] → [64, 64]
- **Ejecutado:** 2026-11-23T22:38:30+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E02: sesgo evitable +1,2 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Una segunda capa oculta permite componer las características de la primera (interacciones de orden superior entre servicios, clase y tipo de viaje) con pocos parámetros extra; debería bajar el error de entrenamiento más que seguir ensanchando una sola capa.

**Cambio.** Se añade una segunda capa oculta de 64 neuronas ReLU: [64] → [64, 64].

**Resultado.** 6,017 parámetros. Error train 3.02 ± 0.17 %, error dev 4.73 ± 0.42 %.

- Sesgo evitable: +0.02 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +1.71 pp (umbral de ruido ±0.87 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** La segunda capa elimina el sesgo evitable: error de entrenamiento 3,02 %, igual al error Bayesiano. A cambio aparece varianza significativa (+1,7 pp): el error de dev solo baja de 4,9 % a 4,7 % y la pérdida en dev empeora (0,120 → 0,129). En las curvas, la pérdida de dev alcanza su mínimo entre las épocas 34 y 67 según la semilla y después sube mientras la de entrenamiento sigue bajando: es sobreajuste. Primera propiedad estructural del problema: con unos 6.000 parámetros la red ya tiene capacidad para alcanzar el error Bayes en entrenamiento.

**Siguiente paso.** Ciclo 1, fase de varianza: probar por separado, partiendo de E03, las tres técnicas de regularización (early stopping E04, L2 E05, dropout E06) para atribuir a cada una su efecto.

### E04 · mlp_64_64_es

- **Ciclo / fase:** 1 / Varianza · **padre:** E03
- **Configuración:** `[64,64] | - | adam lr=1e-3, bs=64, ép=100, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.early_stopping_patience`: None → 15
- **Ejecutado:** 2026-11-23T22:39:58+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E03: sesgo evitable +0,0 pp, varianza +1,7 pp (significativa); la pérdida de dev sube a partir de las épocas 34-67.

**Hipótesis.** Parar en el mínimo de la pérdida de dev evita la fase de sobreajuste sin tocar la arquitectura. El error de entrenamiento subirá algo y el de dev debería bajar.

**Cambio.** Early stopping sobre val_loss con paciencia 15 y restore_best_weights (máximo 100 épocas).

**Resultado.** 6,017 parámetros. Error train 3.77 ± 0.32 %, error dev 4.78 ± 0.32 %.

- Sesgo evitable: +0.77 pp (umbral de ruido ±0.26 pp) → **significativo**
- Varianza: +1.01 pp (umbral de ruido ±0.88 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** El early stopping para en torno a la época 47 (mejor pérdida de dev, 0,129 → 0,117), pero no mejora el acierto: error de dev 4,78 % frente a 4,73 % (diferencia no significativa). Sube el error de entrenamiento (3,0 → 3,8 %), así que cambia sesgo por varianza casi uno a uno. Mejora la calibración (pérdida) pero no la tasa de aciertos.

**Siguiente paso.** Se reserva como mecanismo de seguridad para entrenamientos largos, no como regularizador principal.

### E05 · mlp_64_64_l2

- **Ciclo / fase:** 1 / Varianza · **padre:** E03
- **Configuración:** `[64,64] | L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 0.0001
- **Ejecutado:** 2026-11-23T22:41:31+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E03: sesgo evitable +0,0 pp, varianza +1,7 pp (significativa); la pérdida de dev sube a partir de las épocas 34-67.

**Hipótesis.** La penalización L2 reduce la complejidad efectiva de la red y debería cerrar parte de la brecha train-dev a cambio de algo de sesgo.

**Cambio.** Regularización L2 = 1e-4 en los kernels de todas las capas.

**Resultado.** 6,017 parámetros. Error train 3.50 ± 0.11 %, error dev 4.47 ± 0.19 %.

- Sesgo evitable: +0.50 pp (umbral de ruido ±0.26 pp) → **significativo**
- Varianza: +0.97 pp (umbral de ruido ±0.85 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** L2 = 1e-4 baja el error de dev a 4,47 % (-0,26 pp frente a E03, no significativo con 5 semillas) y reduce a la mitad la dispersión entre semillas (0,42 → 0,19 pp). La varianza baja de 1,7 a 1,0 pp, pero sigue siendo significativa.

**Siguiente paso.** Candidato a combinar con dropout.

### E06 · mlp_64_64_dropout

- **Ciclo / fase:** 1 / Varianza · **padre:** E03
- **Configuración:** `[64,64] | DO=0.2 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.0 → 0.2
- **Ejecutado:** 2026-11-23T22:43:13+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E03: sesgo evitable +0,0 pp, varianza +1,7 pp (significativa); la pérdida de dev sube a partir de las épocas 34-67.

**Hipótesis.** El dropout introduce ruido multiplicativo que impide memorizar ejemplos concretos; debería reducir la varianza.

**Cambio.** Dropout 0,2 tras cada capa oculta.

**Resultado.** 6,017 parámetros. Error train 3.44 ± 0.10 %, error dev 4.40 ± 0.20 %.

- Sesgo evitable: +0.44 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.96 pp (umbral de ruido ±0.84 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Dropout 0,2 da el mejor error de dev del ciclo (4,40 %, -0,33 pp frente a E03, en el límite de la significación) y la mejor pérdida de dev (0,109) sin necesidad de parar antes. La varianza baja de 1,7 a 1,0 pp. Patrón común a los tres regularizadores: todos bajan la brecha a ~1 pp subiendo el error de entrenamiento, pero el error de dev se queda en 4,4-4,8 %. Esto sugiere que una parte de la brecha no es reducible regularizando.

**Siguiente paso.** Dos acciones: (1) combinar dropout y L2 (E07); (2) curva de aprendizaje con la configuración de E06 para comprobar si la brecha restante se cerraría con más datos (L01-L04).

### E07 · mlp_64_64_dropout_l2

- **Ciclo / fase:** 1 / Varianza · **padre:** E06
- **Configuración:** `[64,64] | DO=0.2, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 0.0001
- **Ejecutado:** 2026-11-23T22:45:40+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E06 (dropout 0,2): error dev 4,40 %, varianza +1,0 pp (significativa). E05 (L2) mostró que L2 reduce la dispersión entre semillas.

**Hipótesis.** Dropout y L2 actúan por mecanismos distintos (ruido en activaciones frente a penalizar la magnitud de los pesos), así que sus efectos podrían sumarse.

**Cambio.** Se añade L2 = 1e-4 al modelo con dropout 0,2.

**Resultado.** 6,017 parámetros. Error train 3.82 ± 0.05 %, error dev 4.35 ± 0.20 %.

- Sesgo evitable: +0.82 pp (umbral de ruido ±0.27 pp) → **significativo**
- Varianza: +0.53 pp (umbral de ruido ±0.84 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Combinar dropout 0,2 y L2 1e-4 deja por primera vez la varianza por debajo del ruido (+0,5 pp) y la dispersión entre semillas en dev en 0,20 pp, aunque el error de dev apenas cambia frente a E06 (4,35 % frente a 4,40 %, no significativo). El coste es sesgo: el error de entrenamiento sube a 3,8 % (+0,8 pp sobre el Bayes, significativo). El problema dominante vuelve a ser el sesgo: fin del ciclo 1.

**Siguiente paso.** Ciclo 2, fase de sesgo: recuperar capacidad sin quitar la regularización. Primero ensanchar las dos capas a 128 neuronas (E08).

### L01 · learning_curve_10pct

- **Ciclo / fase:** 1 / Diagnóstico · **padre:** E06
- **Configuración:** `[64,64] | DO=0.2 | adam lr=1e-3, bs=64, ép=100, train=10%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.1
- **Ejecutado:** 2026-11-23T22:46:16+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** Tras E04-E06 la varianza se queda en ~1 pp con cualquier regularizador.

**Hipótesis.** Si la brecha train-dev se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E06 entrenada con el 10% del conjunto de entrenamiento.

**Resultado.** 6,017 parámetros. Error train 2.75 ± 0.32 %, error dev 7.78 ± 0.37 %.

- Sesgo evitable: -0.25 pp (umbral de ruido ±0.72 pp) → no significativo
- Varianza: +5.03 pp (umbral de ruido ±1.27 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

### L02 · learning_curve_25pct

- **Ciclo / fase:** 1 / Diagnóstico · **padre:** E06
- **Configuración:** `[64,64] | DO=0.2 | adam lr=1e-3, bs=64, ép=100, train=25%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.25
- **Ejecutado:** 2026-11-23T22:47:04+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** Tras E04-E06 la varianza se queda en ~1 pp con cualquier regularizador.

**Hipótesis.** Si la brecha train-dev se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E06 entrenada con el 25% del conjunto de entrenamiento.

**Resultado.** 6,017 parámetros. Error train 2.95 ± 0.18 %, error dev 5.81 ± 0.15 %.

- Sesgo evitable: -0.05 pp (umbral de ruido ±0.47 pp) → no significativo
- Varianza: +2.85 pp (umbral de ruido ±1.03 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

### L03 · learning_curve_50pct

- **Ciclo / fase:** 1 / Diagnóstico · **padre:** E06
- **Configuración:** `[64,64] | DO=0.2 | adam lr=1e-3, bs=64, ép=100, train=50%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.5
- **Ejecutado:** 2026-11-23T22:48:12+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** Tras E04-E06 la varianza se queda en ~1 pp con cualquier regularizador.

**Hipótesis.** Si la brecha train-dev se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E06 entrenada con el 50% del conjunto de entrenamiento.

**Resultado.** 6,017 parámetros. Error train 3.28 ± 0.32 %, error dev 5.21 ± 0.33 %.

- Sesgo evitable: +0.28 pp (umbral de ruido ±0.35 pp) → no significativo
- Varianza: +1.93 pp (umbral de ruido ±0.94 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

### L04 · learning_curve_75pct

- **Ciclo / fase:** 1 / Diagnóstico · **padre:** E06
- **Configuración:** `[64,64] | DO=0.2 | adam lr=1e-3, bs=64, ép=100, train=75%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.75
- **Ejecutado:** 2026-11-23T22:49:39+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** Tras E04-E06 la varianza se queda en ~1 pp con cualquier regularizador.

**Hipótesis.** Si la brecha train-dev se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E06 entrenada con el 75% del conjunto de entrenamiento.

**Resultado.** 6,017 parámetros. Error train 3.12 ± 0.06 %, error dev 4.68 ± 0.24 %.

- Sesgo evitable: +0.12 pp (umbral de ruido ±0.28 pp) → no significativo
- Varianza: +1.56 pp (umbral de ruido ±0.88 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Curva de aprendizaje (configuración de E06, L01-L04 + E06 al 100 %): el error de dev baja de forma monótona con el tamaño del entrenamiento (7,8 % con 2.071 ejemplos → 5,8 % → 5,2 % → 4,7 % → 4,4 % con 20.714) y no se ha aplanado, mientras que el de entrenamiento se mantiene en torno al 3 %. La brecha restante es varianza por falta de datos.

**Siguiente paso.** Registrar la propiedad (N06). Como no se pueden añadir datos, la varianza solo puede seguir bajando con regularización o arquitectura.

### E08 · mlp_128_128_dropout_l2

- **Ciclo / fase:** 2 / Sesgo · **padre:** E07
- **Configuración:** `[128,128] | DO=0.2, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64, 64] → [128, 128]
- **Ejecutado:** 2026-11-23T22:52:22+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E07: sesgo evitable +0,8 pp (significativo), varianza +0,5 pp (no significativa).

**Hipótesis.** La regularización ha recortado la capacidad efectiva. Duplicar la anchura de ambas capas debería devolver el error de entrenamiento hacia el 3 %, mientras dropout y L2 contienen la varianza.

**Cambio.** Anchura de las dos capas ocultas 64 → 128: [64, 64] → [128, 128].

**Resultado.** 20,225 parámetros. Error train 3.42 ± 0.09 %, error dev 4.18 ± 0.14 %.

- Sesgo evitable: +0.42 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.76 pp (umbral de ruido ±0.83 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Ensanchar a [128, 128] con dropout + L2 baja el error de entrenamiento de 3,8 % a 3,4 % y el de dev de 4,35 % a 4,18 %, el mejor hasta ahora y con la menor dispersión entre semillas (0,14 pp). La varianza (+0,8 pp) sigue sin ser significativa. El sesgo (+0,4 pp) aún lo es. En las curvas medias la pérdida de entrenamiento sigue bajando en la época 100 (0,1250 → 0,1225 entre las épocas 80 y 100): con regularización la convergencia es más lenta.

**Siguiente paso.** Explorar por separado las dos palancas de sesgo que quedan: entrenar más tiempo (E09, 200 épocas) y más profundidad (E10, tercera capa).

### E09 · mlp_128_128_dropout_l2_200ep

- **Ciclo / fase:** 2 / Sesgo · **padre:** E08
- **Configuración:** `[128,128] | DO=0.2, L2=1e-4 | adam lr=1e-3, bs=64, ép=200` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.epochs`: 100 → 200
- **Ejecutado:** 2026-11-23T22:57:20+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E08: sesgo evitable +0,4 pp (significativo); la pérdida de entrenamiento no ha convergido en la época 100.

**Hipótesis.** Parte del sesgo es de optimización (falta de épocas) y no de capacidad. Duplicar las épocas debería bajar el error de entrenamiento sin cambiar la arquitectura.

**Cambio.** Épocas 100 → 200.

**Resultado.** 20,225 parámetros. Error train 3.07 ± 0.12 %, error dev 4.13 ± 0.17 %.

- Sesgo evitable: +0.07 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +1.06 pp (umbral de ruido ±0.82 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Duplicar las épocas lleva el error de entrenamiento al nivel Bayes (3,07 %, sesgo no significativo): el sesgo de E08 era sobre todo de optimización. El error de dev apenas se mueve (4,13 % frente a 4,18 %, no significativo) y la varianza vuelve a ser significativa (+1,1 pp). Lo que se gana en entrenamiento no se traslada a dev.

**Siguiente paso.** Comparar con la vía de la profundidad (E10) antes de decidir.

### E10 · mlp_128_128_128_dropout_l2

- **Ciclo / fase:** 2 / Sesgo · **padre:** E08
- **Configuración:** `[128,128,128] | DO=0.2, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [128, 128] → [128, 128, 128]
- **Ejecutado:** 2026-11-23T23:00:21+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E08: sesgo evitable +0,4 pp (significativo); la pérdida de entrenamiento no ha convergido en la época 100.

**Hipótesis.** Una tercera capa oculta aumenta la capacidad de composición. Con dropout y L2 debería bajar el sesgo sin disparar la varianza.

**Cambio.** Tercera capa oculta de 128 neuronas: [128, 128] → [128, 128, 128].

**Resultado.** 36,737 parámetros. Error train 3.11 ± 0.19 %, error dev 4.05 ± 0.26 %.

- Sesgo evitable: +0.11 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +0.94 pp (umbral de ruido ±0.81 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** La tercera capa también elimina el sesgo (3,11 %) con 100 épocas y da el menor error de dev de todos los experimentos (4,05 %), aunque la mejora frente a E08 (-0,13 pp) no es significativa. Igual que en E09, la varianza vuelve a ser significativa (+0,9 pp). Las dos palancas de sesgo llevan al mismo sitio: train en el 3 % y dev en el 4,0-4,1 %, coherente con el suelo dependiente de los datos de N06.

**Siguiente paso.** Fin de la fase de sesgo del ciclo 2. Fase de varianza: partir de E10 (mayor capacidad, mejor dev) y subir el dropout de 0,2 a 0,3 (E11).

### E11 · mlp_128x3_dropout03_l2

- **Ciclo / fase:** 2 / Varianza · **padre:** E10
- **Configuración:** `[128,128,128] | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.2 → 0.3
- **Ejecutado:** 2026-11-23T23:03:51+01:00 · commit `33c656c` (código con cambios sin commit)

**Diagnóstico previo.** E10: sesgo evitable +0,1 pp (no significativo), varianza +0,9 pp (significativa).

**Hipótesis.** Con tres capas de 128 neuronas hay capacidad de sobra, así que un dropout mayor debería cerrar parte de la brecha sin que el error de entrenamiento se aleje mucho del 3 %.

**Cambio.** Dropout 0,2 → 0,3 en todas las capas ocultas.

**Resultado.** 36,737 parámetros. Error train 3.63 ± 0.24 %, error dev 4.27 ± 0.32 %.

- Sesgo evitable: +0.63 pp (umbral de ruido ±0.26 pp) → **significativo**
- Varianza: +0.65 pp (umbral de ruido ±0.84 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Subir el dropout a 0,3 cierra la varianza (+0,65 pp, no significativa), pero vuelve a abrir el sesgo (3,63 % en train, +0,6 pp significativo). El error de dev empeora algo (4,27 % frente a 4,05 %, no significativo). Con este tamaño de datos, la regularización solo traslada error entre sesgo y varianza: el error de dev de todas las variantes con capacidad suficiente cae en la misma banda, 4,0-4,3 %.

**Siguiente paso.** Mantener E10 (dropout 0,2) como mejor configuración. Se cierran los ciclos de esta sesión (nota N08) y se dejan propuestos los siguientes pasos.

## Accesos al conjunto de test

- Ninguno (el test sigue intacto).
