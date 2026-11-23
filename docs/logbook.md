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

### N09 · Decisión de diseño — Punto de partida del ciclo 3 (revisión 2)

*2026-11-24T00:13:16+01:00*

La mejor configuración tras dos ciclos es E10: [128, 128, 128] ReLU, dropout 0,2, L2 1e-4, Adam lr 1e-3, batch 64 y 100 épocas, con un error de dev de 4,05 ± 0,26 %. E08 y E09 no son significativamente distintas. Las palancas de capacidad, iteraciones y regularización clásica ya no mueven el error de dev, así que el ciclo 3 parte de E10 y prueba las técnicas de optimización (decaimiento del lr, SGD con momentum, RMSprop, AdamW) y de normalización (BatchNorm, estandarización de entradas). Después vendrán el análisis de errores en dev y la selección del modelo final, que se congelará antes de evaluarlo una única vez en test; a igualdad estadística se elegirá el más sencillo.

### N10 · Idea descartada — Inicialización Glorot en lugar de He

*2026-11-24T00:13:16+01:00*

La inicialización de He (varianza 2/n) está pensada para ReLU y es la que se usa desde E01; Glorot es la indicada para tanh. Con tres capas ocultas y curvas que convergen sin estancarse no hay síntomas de gradiente desvanecido o explosivo, así que cambiar la inicialización no ataca ningún problema diagnosticado.

### N11 · Idea descartada — Regularización L1

*2026-11-24T00:13:16+01:00*

L1 favorece pesos exactamente nulos, es decir, selección de atributos. Con 27 atributos, casi todos con correlación apreciable con la satisfacción, no hay motivo para buscar dispersión. La penalización de tamaño de pesos ya está cubierta por L2/AdamW.

### N12 · Idea descartada — Reducir la complejidad como estrategia de varianza

*2026-11-24T00:13:16+01:00*

Las clases proponen menos neuronas o capas para reducir varianza, pero en este problema el error de dev es prácticamente el mismo con [64,64], [128,128] y [128,128,128] regularizadas (4,05-4,35 %, diferencias no significativas). Reducir la complejidad no bajaría el error de dev. Se usará como criterio de desempate al elegir el modelo final: a igualdad estadística, el más sencillo.

### N13 · Idea descartada — Búsqueda en rejilla de hiperparámetros

*2026-11-24T00:13:16+01:00*

El enunciado solo permite técnicas automáticas en la fase final y no las recomienda. Con un error estándar de ~0,4 pp en dev, una rejilla amplia elegiría ganadores por azar (sobreajuste al conjunto de validación). Se mantiene el proceso dirigido por hipótesis.

### N14 · Propiedad del problema — Centrar las entradas importa, no solo su rango

*2026-11-24T00:13:16+01:00*

El escalado min-max a [0,1] deja todos los atributos en el mismo rango, pero no centrados: son positivos, con medias entre 0,1 y 0,9. Con entradas siempre positivas, los gradientes de todos los pesos que llegan a una misma neurona de la primera capa tienen el mismo signo, lo que obliga a avanzar en zigzag hacia el mínimo (LeCun et al., 1998). Estandarizar con media y desviación de train elimina ese problema: la red converge un 40 % antes y el error de dev baja de forma significativa (E17). Para esta red, la normalización recomendada en las clases (estandarizar con estadísticos de train) es mejor que el min-max de la preparación de datos.

### N15 · Propiedad del problema — Dónde se equivoca la red: satisfechos atípicos y negocios no leales

*2026-11-24T00:13:16+01:00*

Con E18, el 2,36 % de dev se falla con las 5 semillas (errores consistentes) y un 2,70 % solo con algunas (esporádicos, que son varianza). De los consistentes, solo un 0,46 % de dev se falla con alta confianza: el ruido de etiqueta evidente es pequeño, y el resto son casos frontera. Los falsos negativos (44) son más del doble que los falsos positivos (17). Son sobre todo pasajeros satisfechos que viajan por motivos personales (70 %) y en clase Eco (95 % fuera de Business), pero que valoran alto el wifi a bordo y el embarque online. La red ha aprendido que «viaje personal en Eco» implica insatisfacción y falla con esa minoría, cuya satisfacción depende de los servicios digitales. Los falsos positivos son viajeros de negocios (100 %) poco leales (53 % frente al 90 % de los satisfechos bien clasificados) que están insatisfechos pese a valoraciones aceptables. El atributo que más distingue los errores de los aciertos es el wifi a bordo (+0,9 σ). El error consistente (2,4 %) es compatible con el 3 % de referencia: lo que separa a E18 del error Bayes es sobre todo la parte esporádica, es decir, varianza.

### N16 · Idea descartada — Combinar varias redes (ensemble de semillas)

*2026-11-24T00:13:16+01:00*

Promediar las probabilidades de las 5 semillas de E18 baja el error de dev de 3,55 % a 3,44 %: un conjunto de redes reduce la varianza esporádica. Se descarta como solución porque el enunciado pide una red de neuronas, y un conjunto de redes es otro tipo de modelo. Queda como mejora posible en las conclusiones.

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

**Siguiente paso.** Mantener E10 (dropout 0,2) como mejor configuración, hacer balance de los ciclos 1 y 2 (nota N08) y pasar a las técnicas de optimización y normalización que aún no se han probado (ciclo 3).

### E12 · e10_lr_decay

- **Ciclo / fase:** 3 / Optimización · **padre:** E10
- **Configuración:** `[128,128,128] | DO=0.2, L2=1e-4 | adam lr=1e-3, bs=64, ép=100, lr×0.97/ép` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.lr_decay_rate`: None → 0.97
- **Ejecutado:** 2026-11-23T23:41:47+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** E10: sesgo y varianza en el límite medible; error de dev ~4,05 %, estancado desde E08.

**Hipótesis.** Con lr constante, Adam sigue dando pasos del mismo tamaño cerca del mínimo. Reducirlo de forma exponencial debería afinar la convergencia final y reducir la dispersión entre semillas.

**Cambio.** Decaimiento exponencial del lr: lr = 1e-3 · 0,97^época (staircase, un escalón por época).

**Resultado.** 36,737 parámetros. Error train 2.63 ± 0.10 %, error dev 4.19 ± 0.13 %.

- Sesgo evitable: -0.37 pp (umbral de ruido ±0.22 pp) → no significativo
- Varianza: +1.56 pp (umbral de ruido ±0.82 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** El decaimiento del lr baja el error de entrenamiento de 3,11 % a 2,63 % (por debajo del error Bayes: memorización), pero el error de dev no mejora (4,19 % frente a 4,05 %, no significativo) y la varianza sube a +1,6 pp. Afinar la convergencia actúa sobre el sesgo, que aquí ya no es el problema.

**Siguiente paso.** Descartar el decaimiento del lr para esta configuración.

### E13 · e10_sgd_momentum

- **Ciclo / fase:** 3 / Optimización · **padre:** E10
- **Configuración:** `[128,128,128] | DO=0.2, L2=1e-4 | sgd lr=0.01, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → sgd, `train.learning_rate`: 0.001 → 0.01
- **Ejecutado:** 2026-11-23T23:44:40+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** E10: sesgo y varianza en el límite medible; error de dev ~4,05 %, estancado desde E08.

**Hipótesis.** SGD con momentum 0,9 explora con más ruido que Adam y, según Wilson et al. (2017), puede llegar a soluciones que generalizan mejor, que es justo lo que limita aquí (varianza).

**Cambio.** Optimizador Adam → SGD con momentum 0,9. El lr pasa de 1e-3 a 1e-2 porque la escala de lr de SGD es distinta (sin normalización adaptativa del paso).

**Resultado.** 36,737 parámetros. Error train 3.58 ± 0.13 %, error dev 4.19 ± 0.22 %.

- Sesgo evitable: +0.58 pp (umbral de ruido ±0.26 pp) → **significativo**
- Varianza: +0.61 pp (umbral de ruido ±0.83 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** SGD con momentum (lr 1e-2) da el mismo error de dev que Adam (4,19 %, no significativo) con menos varianza (+0,6 pp) y más sesgo (3,58 % en train): en 100 épocas converge más despacio que Adam, como se ve en la curva de pérdida de entrenamiento. Es coherente con Wilson et al. (2017), que asocian SGD a menos sobreajuste, pero la ventaja no se traduce en acierto en dev.

**Siguiente paso.** Mantener Adam, que alcanza el mismo error de dev en menos épocas.

### E14 · e10_rmsprop

- **Ciclo / fase:** 3 / Optimización · **padre:** E10
- **Configuración:** `[128,128,128] | DO=0.2, L2=1e-4 | rmsprop lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → rmsprop
- **Ejecutado:** 2026-11-23T23:47:42+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** E10: sesgo y varianza en el límite medible; error de dev ~4,05 %, estancado desde E08.

**Hipótesis.** RMSprop conserva el lr adaptativo de Adam pero no su momentum. Comparado con E13 (momentum sin lr adaptativo) y con E10 (ambos), indica cuál de las dos componentes es la que importa en este problema.

**Cambio.** Optimizador Adam → RMSprop (lr 1e-3, ρ 0,9).

**Resultado.** 36,737 parámetros. Error train 3.99 ± 0.48 %, error dev 4.48 ± 0.70 %.

- Sesgo evitable: +0.99 pp (umbral de ruido ±0.27 pp) → **significativo**
- Varianza: +0.49 pp (umbral de ruido ±0.86 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** RMSprop es la peor variante (4,48 ± 0,70 %) y la más inestable entre semillas. Sin el término de momentum, los pasos adaptativos son ruidosos. Junto con E13 (momentum sin lr adaptativo, estable), indica que la componente de momentum de Adam es la que estabiliza el entrenamiento en este problema.

**Siguiente paso.** Descartar RMSprop.

### E15 · e10_adamw

- **Ciclo / fase:** 3 / Varianza · **padre:** E10
- **Configuración:** `[128,128,128] | DO=0.2 | adamw lr=1e-3, bs=64, ép=100, WD=0.01` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0001 → 0.0, `train.optimizer`: adam → adamw, `train.weight_decay`: 0.0 → 0.01
- **Ejecutado:** 2026-11-23T23:50:53+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** E10: varianza +0,9 pp (significativa) con Adam + L2 1e-4.

**Hipótesis.** Con Adam, el término L2 se suma al gradiente y queda dividido por la raíz de la media de los gradientes al cuadrado, así que su efecto real depende de cada peso. El weight decay desacoplado de AdamW encoge todos los pesos por igual y debería regularizar de forma más predecible.

**Cambio.** Adam + L2 1e-4 → AdamW con weight decay 1e-2 (se quita la L2 del coste). Es un único cambio conceptual: sustituir la regularización acoplada por la desacoplada.

**Resultado.** 36,737 parámetros. Error train 2.32 ± 0.09 %, error dev 4.27 ± 0.22 %.

- Sesgo evitable: -0.68 pp (umbral de ruido ±0.21 pp) → no significativo
- Varianza: +1.95 pp (umbral de ruido ±0.82 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** AdamW con weight decay 1e-2 da la mejor pérdida de dev del ciclo (0,111: probabilidades mejor calibradas), pero no mejora el acierto (4,27 %, no significativo). El error de train baja a 2,32 % y la varianza sube a +1,9 pp: con este valor la regularización desacoplada es más débil que la L2 1e-4 acoplada a Adam.

**Siguiente paso.** Mantener Adam + L2. AdamW con más weight decay queda como opción si la fase de varianza necesita más regularización.

### E16 · e10_batchnorm

- **Ciclo / fase:** 3 / Optimización · **padre:** E10
- **Configuración:** `[128,128,128] | BN, DO=0.2, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.batch_norm`: False → True
- **Ejecutado:** 2026-11-23T23:54:45+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** E10 necesita ~100 épocas para llevar el error de train al nivel Bayes (E08 necesitó 200).

**Hipótesis.** Normalizar las preactivaciones de cada capa estabiliza las distribuciones que recibe la capa siguiente y debería acelerar el descenso del error de entrenamiento. No se espera que reduzca la varianza.

**Cambio.** BatchNormalization antes de la activación en cada capa oculta (Dense sin bias → BN → ReLU).

**Resultado.** 37,889 parámetros. Error train 2.69 ± 0.04 %, error dev 3.92 ± 0.34 %.

- Sesgo evitable: -0.31 pp (umbral de ruido ±0.22 pp) → no significativo
- Varianza: +1.23 pp (umbral de ruido ±0.79 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** BatchNorm reduce un poco las épocas necesarias para alcanzar la pérdida de entrenamiento de E10 (42 frente a 48) y el error de dev (3,92 %), pero la diferencia no es significativa y cada época cuesta un 28 % más de tiempo.

**Siguiente paso.** No incorporar BatchNorm: la estandarización de entradas (E17) consigue más con menos coste.

### E17 · e10_standardized_inputs

- **Ciclo / fase:** 3 / Optimización · **padre:** E10
- **Configuración:** `[128,128,128] | entrada estandarizada | DO=0.2, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.input_normalization`: none → standardize
- **Ejecutado:** 2026-11-23T23:57:41+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** Las entradas vienen escaladas min-max a [0,1] (notebook del profesor): rangos comparables, pero no centradas (medias entre 0,1 y 0,9).

**Hipótesis.** Centrar y escalar con μ y σ de train vuelve la función de coste más isótropa. Como los rangos ya son comparables, se espera un efecto pequeño o nulo.

**Cambio.** Capa Normalization al inicio de la red, adaptada solo con la partición de entrenamiento (los mismos μ y σ se aplican a dev y test).

**Resultado.** 36,792 parámetros. Error train 2.09 ± 0.11 %, error dev 3.72 ± 0.10 %.

- Sesgo evitable: -0.91 pp (umbral de ruido ±0.20 pp) → no significativo
- Varianza: +1.63 pp (umbral de ruido ±0.77 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** La estandarización de entradas con μ y σ de train es la única mejora significativa del ciclo: el error de dev baja de 4,05 % a 3,72 ± 0,10 % (-0,32 pp, umbral 0,25 pp), con la menor dispersión entre semillas de todo el proceso. La red alcanza la pérdida de entrenamiento de E10 en 29 épocas en lugar de 48, sin coste en tiempo. La hipótesis (efecto nulo) queda refutada. A cambio, el error de entrenamiento baja a 2,09 %, por debajo del Bayes, y la varianza (+1,6 pp) vuelve a ser significativa.

**Siguiente paso.** E17 pasa a ser la mejor configuración. Ciclo 4, fase de varianza sobre E17: más regularización (dropout 0,3 en E18; L2 1e-3 en E19), cada una por separado.

### E18 · e17_dropout03

- **Ciclo / fase:** 4 / Varianza · **padre:** E17
- **Configuración:** `[128,128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.2 → 0.3
- **Ejecutado:** 2026-11-24T00:02:13+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** E17: error de train 2,09 % (por debajo del Bayes), varianza +1,6 pp (significativa).

**Hipótesis.** Con la entrada estandarizada la red ajusta mejor el entrenamiento (memoriza). Más dropout debería cerrar parte de la brecha. En E11 el dropout 0,3 devolvía sesgo, pero ahora hay margen: el error de train está 0,9 pp por debajo del Bayes.

**Cambio.** Dropout 0,2 → 0,3 en todas las capas ocultas.

**Resultado.** 36,792 parámetros. Error train 2.68 ± 0.10 %, error dev 3.55 ± 0.04 %.

- Sesgo evitable: -0.32 pp (umbral de ruido ±0.22 pp) → no significativo
- Varianza: +0.87 pp (umbral de ruido ±0.76 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Dropout 0,3 sobre la entrada estandarizada baja el error de dev de 3,72 % a 3,55 ± 0,04 % (-0,17 pp, significativo frente a un umbral de 0,10 pp), con la menor dispersión entre semillas de todo el proceso. A diferencia de E11, no devuelve sesgo: el error de train (2,68 %) sigue por debajo del Bayes. La varianza baja de 1,6 a 0,9 pp y queda justo en el límite de la significación.

**Siguiente paso.** Seguir por la vía del dropout: probar 0,4 (E20) y comprobar si la L2 sigue aportando algo junto al dropout (E21, sin L2).

### E19 · e17_l2_1e-3

- **Ciclo / fase:** 4 / Varianza · **padre:** E17
- **Configuración:** `[128,128,128] | entrada estandarizada | DO=0.2, L2=1e-3 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0001 → 0.001
- **Ejecutado:** 2026-11-24T00:05:19+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** E17: error de train 2,09 % (por debajo del Bayes), varianza +1,6 pp (significativa).

**Hipótesis.** Una penalización L2 diez veces mayor limita la magnitud de los pesos y suaviza la frontera de decisión. Debería reducir la memorización a cambio de algo de sesgo.

**Cambio.** L2 1e-4 → 1e-3 en todas las capas.

**Resultado.** 36,792 parámetros. Error train 3.46 ± 0.10 %, error dev 3.97 ± 0.23 %.

- Sesgo evitable: +0.46 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.51 pp (umbral de ruido ±0.81 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Multiplicar la L2 por 10 empeora el error de dev de forma significativa (3,97 % frente a 3,72 %): el error de train sube a 3,46 % y el sesgo vuelve a ser significativo. Para esta red, una L2 fuerte penaliza más el ajuste que la memorización.

**Siguiente paso.** Descartar subir la L2; la regularización se ajusta con el dropout.

### E20 · e18_dropout04

- **Ciclo / fase:** 4 / Varianza · **padre:** E18
- **Configuración:** `[128,128,128] | entrada estandarizada | DO=0.4, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.3 → 0.4
- **Ejecutado:** 2026-11-24T00:09:01+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** E18: error de train 2,68 % (por debajo del Bayes), varianza +0,9 pp (en el límite).

**Hipótesis.** Si la tendencia del dropout 0,2 → 0,3 continúa, 0,4 debería cerrar el resto de la brecha. Si el error de train sube por encima del 3 %, el sesgo volverá a dominar y 0,3 será el punto óptimo.

**Cambio.** Dropout 0,3 → 0,4 en todas las capas ocultas.

**Resultado.** 36,792 parámetros. Error train 3.05 ± 0.11 %, error dev 3.68 ± 0.23 %.

- Sesgo evitable: +0.05 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +0.62 pp (umbral de ruido ±0.78 pp) → no significativa
- Ni sesgo ni varianza superan el ruido de medida: el modelo está en el límite medible.

**Conclusión.** Con dropout 0,4 el error de train vuelve al nivel Bayes (3,05 %) y la varianza deja de ser significativa (+0,6 pp). Es el primer modelo en el que ni el sesgo ni la varianza superan el ruido de medida, el punto de «fin» del diagrama de estrategias. Sin embargo, el error de dev (3,68 ± 0,23 %) no mejora el de E18 (3,55 ± 0,04 %; diferencia no significativa) y es bastante menos estable entre semillas.

**Siguiente paso.** Quedarse con dropout 0,3: más dropout solo traslada error de la varianza al sesgo, igual que en E11.

### E21 · e18_no_l2

- **Ciclo / fase:** 4 / Varianza · **padre:** E18
- **Configuración:** `[128,128,128] | entrada estandarizada | DO=0.3 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0001 → 0.0
- **Ejecutado:** 2026-11-24T00:12:08+01:00 · commit `cca1f5a` (código con cambios sin commit)

**Diagnóstico previo.** E18 combina dropout 0,3 y L2 1e-4; E19 mostró que más L2 perjudica.

**Hipótesis.** Con dropout 0,3 la L2 1e-4 podría ser redundante. Si al quitarla el error de dev no cambia de forma significativa, la red sin L2 es preferible por sencillez (un hiperparámetro menos).

**Cambio.** Se elimina la regularización L2 (1e-4 → 0).

**Resultado.** 36,792 parámetros. Error train 2.42 ± 0.12 %, error dev 3.82 ± 0.12 %.

- Sesgo evitable: -0.58 pp (umbral de ruido ±0.21 pp) → no significativo
- Varianza: +1.40 pp (umbral de ruido ±0.78 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Quitar la L2 empeora el error de dev de forma significativa (3,82 % frente a 3,55 %): el error de train baja a 2,42 % y la varianza sube a +1,4 pp. Dropout y L2 actúan por mecanismos distintos y sus efectos se suman, como ya sugería E07.

**Siguiente paso.** Mantener la L2 1e-4. E18 queda como candidato a modelo final; antes de elegirlo, analizar en qué ejemplos de dev se equivoca.

## Accesos al conjunto de test

- Ninguno (el test sigue intacto).
