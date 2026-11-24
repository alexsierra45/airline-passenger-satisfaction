# Bitácora del proceso de diseño

> Generada automáticamente desde `experiments/registry.jsonl` con `make report`. No editar a mano: cualquier cambio se registra desde los notebooks (`log_note`, `log_decision`, `run_experiment`).

## Notas del proyecto

### N01 · Propiedad del problema — Nivel de referencia: error Bayesiano del 3 %

*2026-11-24T03:38:03+01:00*

El enunciado fija un error Bayesiano (mínimo alcanzable) del 3 %: el de los mejores predictores actuales de satisfacción de clientes de aerolíneas. El acierto objetivo es, por tanto, el 97 %. Un error de entrenamiento claramente inferior al 3 % no es una mejora, sino una señal de que la red memoriza el ruido de las etiquetas.

### N02 · Propiedad del problema — Ruido de medida en el conjunto de validación

*2026-11-24T03:38:03+01:00*

Con 2.589 ejemplos de validación, el error estándar de una tasa de error del 5 % es de 0,43 pp, y cada ejemplo mal clasificado vale 0,039 pp. Diferencias inferiores a ~0,9 pp entre dos entrenamientos aislados no se distinguen del azar. Por eso cada configuración se entrena con 5 semillas y solo se consideran significativos el sesgo, la varianza o las diferencias que superan dos errores estándar.

### N03 · Propiedad del problema — Clasificador trivial (clase mayoritaria)

*2026-11-24T03:38:03+01:00*

Predecir siempre «no satisfecho», la clase mayoritaria, da un error del 43,89 % en entrenamiento y del 43,88 % en validación. Las clases están moderadamente desbalanceadas (56/44), así que la accuracy es una métrica adecuada y no hace falta reponderar las clases.

### N04 · Desviación / limitación — El escalado min-max global no introduce fuga de información apreciable (revisión 2)

*2026-11-24T03:55:32+01:00*

El notebook de preparación escala con min-max sobre todo el conjunto antes de particionar, de modo que en teoría el entrenamiento «ve» los extremos de validación y test. Se comprueba que el mínimo y el máximo de los 27 atributos en la partición de entrenamiento son 0 y 1 (salvo redondeo en coma flotante): el escalado coincide con uno ajustado solo en entrenamiento. Además, los extremos vienen fijados por el dominio (escalas 0-5, variables binarias) o por el recorte de valores atípicos. Se acepta el fichero preparado tal cual. Hay que notar, en cambio, que los atributos quedan en [0,1] pero no centrados: sus medias van de 0,1 a 0,9.

### N05 · Decisión de diseño — Se mantienen las columnas one-hot redundantes (revisión 2)

*2026-11-24T03:55:32+01:00*

El one-hot sin drop_first deja pares complementarios (Gender_female/Gender_male, Customer Type, Type of Travel). Esa colinealidad perfecta sería un problema en una regresión lineal sin regularizar, pero no en una red entrenada por descenso de gradiente. Se usan los 27 atributos tal como los entrega la preparación de datos.

### N06 · Propiedad del problema — El sesgo está limitado por la capacidad, no por la optimización

*2026-11-24T03:38:03+01:00*

Con la red base [16], cambiar de optimizador (SGD con momentum, RMSprop), de tamaño de mini-batch, de activación o añadir batch normalization mueve el error de entrenamiento menos de 0,5 pp. Ensanchar o profundizar lo mueve entre 0,8 y 3,3 pp. Adam converge bien en este problema; lo que falta es capacidad de representación. Además, la profundidad es más eficiente que la anchura: [16,16] (792 parámetros) consigue mejor error de dev que [64] (1.912).

### N07 · Propiedad del problema — El compromiso sesgo-varianza aparece entre 800 y 2.000 parámetros (revisión 2)

*2026-11-24T03:55:32+01:00*

Sin regularización, el error de train baja de forma monótona con el número de parámetros: 4,8 % con [16] (520 parámetros), en el nivel Bayes hacia los 2.000 y 1,1 % con [64,64] (6.072). El error de dev tiene su mínimo entre 800 y 2.000 parámetros ([16,16]: 4,75 %; [64]: 4,90 %) y después crece (5,5-6,2 %). Es la curva clásica del compromiso sesgo-varianza: a la izquierda domina el sesgo y a la derecha la varianza. Por tanto, reducir la complejidad hasta unos 1.000-2.000 parámetros es en sí una forma de regularizar. Falta comprobar si una red grande con regularización explícita mejora ese mínimo.

### N08 · Propiedad del problema — Dropout supera a reducir la complejidad; L2 y AdamW solo la igualan

*2026-11-24T03:38:03+01:00*

Partiendo de [64,64] (6.072 parámetros, varianza +5,1 pp), la L2 fuerte, AdamW y la reducción de complejidad llegan todas al mismo nivel de error de dev (4,6-4,8 %). El dropout 0,2-0,3 llega al 4,05 %, una mejora significativa de ~0,7 pp. Penalizar el tamaño de los pesos o quitar neuronas limita la capacidad de forma global. El dropout la mantiene en promedio, pero obliga a que cada neurona sea útil por sí sola (sin co-adaptación), lo que equivale a promediar muchas subredes. En este problema, una red con capacidad sobrante y dropout generaliza mejor que una red pequeña sin regularizar.

### N09 · Propiedad del problema — Con regularización, la anchura importa; la profundidad y la forma no (revisión 2)

*2026-11-24T04:00:47+01:00*

Con dropout 0,3 y early stopping, duplicar la anchura de [64,64] a [128,128] es la única forma de añadir capacidad que reduce el sesgo de manera significativa. Una tercera capa (E39) no aporta nada, y una forma piramidal con los mismos parámetros (E40) da el mismo resultado que la forma constante. Sin regularización, la profundidad era la técnica más eficiente (N06). Con dropout, cada capa pierde capacidad efectiva y lo que se necesita son más neuronas por capa.

### N10 · Propiedad del problema — Convergencia del proceso en torno al 3,6-3,8 % de error de dev (revisión 2)

*2026-11-24T04:00:47+01:00*

Desde el ciclo 4, todas las configuraciones con capacidad suficiente y regularización (dropout 0,2-0,5, con o sin L2, early stopping, [64,64] o [128,128]) dan un error de dev entre 3,58 % y 3,83 %. Entre las 7 mejores no hay diferencias significativas con 5 semillas. Las técnicas de reducción de sesgo y de varianza ya solo trasladan error entre sesgo y varianza. E44 y E43 cumplen el criterio de parada: ni sesgo ni varianza significativos.

### N11 · Propiedad del problema — El error restante se reduciría con más datos (revisión 2)

*2026-11-24T04:00:47+01:00*

Con la mejor configuración (E44), la brecha entre train y dev pasa de +5,7 pp con el 10 % de los datos a +0,65 pp con el 100 %, y el error de dev sigue bajando sin aplanarse. La técnica de varianza que falta es «más datos», que el enunciado no permite: el conjunto de datos está fijado. Ampliarlo, por ejemplo con el fichero de entrenamiento completo de Kaggle (~104.000 pasajeros), sería la vía más directa de mejora.

### N12 · Propiedad del problema — Sesgo de selección al elegir el mejor de muchos candidatos

*2026-11-24T03:38:03+01:00*

El mejor modelo con 5 semillas (E44: 3,58 %) obtiene 3,70 % con 10 semillas nuevas, y los demás finalistas también suben entre 0,1 y 0,2 pp. Al elegir el mínimo entre muchas configuraciones con errores parecidos, se elige en parte a la que tuvo semillas favorables: es la «maldición del ganador». Reentrenar los finalistas con semillas independientes da una estimación honesta. Por el mismo motivo, el error de dev del modelo elegido es una estimación optimista de su error real, que solo puede medir el conjunto de test.

### N13 · Propiedad del problema — Dónde se equivoca la red: satisfechos atípicos en clase Eco

*2026-11-24T03:38:03+01:00*

Con la configuración elegida, el 2,28 % de dev se falla con las 10 semillas (errores consistentes), y solo el 0,35 % con alta confianza: el ruido de etiqueta evidente es pequeño y el resto son casos frontera. Otro 3,9 % se falla solo con algunas semillas (varianza); promediar las 10 semillas bajaría el error de 3,87 % a 3,63 %. Los falsos negativos consistentes (45) triplican a los falsos positivos (14). Son sobre todo pasajeros satisfechos que viajan por motivos personales (69 %) fuera de la clase Business (93 %), pero que valoran alto el wifi a bordo y el embarque online. La red ha aprendido que «viaje personal en Eco» implica insatisfacción y falla con la minoría cuya satisfacción depende de los servicios digitales. Los falsos positivos son viajeros de negocios (100 %) insatisfechos pese a buenas valoraciones de entretenimiento y embarque. El atributo que más distingue los errores de los aciertos es el wifi a bordo (+0,86 σ). La red [128,128] (F01) falla prácticamente los mismos casos (2,12 % consistentes), así que se trata de una propiedad de los datos, no de la arquitectura.

### N14 · Idea descartada — Combinar varias redes (ensemble de semillas)

*2026-11-24T03:38:03+01:00*

Promediar las probabilidades de las 10 semillas de la configuración elegida baja el error de dev de 3,87 % a 3,63 %, porque un conjunto de redes reduce la varianza esporádica. Se descarta como solución porque el enunciado pide una red de neuronas, y un conjunto de redes es otro tipo de modelo. Queda como posible mejora en las conclusiones.

## Experimentos

### E01 · logistic_regression

- **Ciclo / fase:** 0 / Línea base · **padre:** —
- **Configuración:** `[] (logística) | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** —
- **Ejecutado:** 2026-11-24T01:40:52+01:00 · commit `732356e` (código con cambios sin commit)

**Diagnóstico previo.** Sin modelo previo. Clasificador trivial: 43,9 % de error (N03).

**Hipótesis.** Varias valoraciones de servicio y la clase del billete están muy correladas con la satisfacción: un modelo lineal debería explicar gran parte del problema, pero sin acercarse al 3 %.

**Cambio.** Red sin capas ocultas (regresión logística): 27 entradas → 1 neurona sigmoide.

**Resultado.** 28 parámetros. Error train 12.57 ± 0.05 %, error dev 13.57 ± 0.05 %.

- Sesgo evitable: +9.57 pp (umbral de ruido ±0.46 pp) → **significativo**
- Varianza: +0.99 pp (umbral de ruido ±1.42 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** La regresión logística baja el error del 43,9 % (clase mayoritaria) al 12,6 % en entrenamiento y al 13,6 % en validación: gran parte del problema es linealmente separable. Aun así queda un sesgo evitable de +9,6 pp. Con 28 parámetros apenas hay brecha entre train y dev.

**Siguiente paso.** Introducir no linealidad con una capa oculta (E02).

### E02 · mlp_16

- **Ciclo / fase:** 0 / Línea base · **padre:** E01
- **Configuración:** `[16] | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [] → [16]
- **Ejecutado:** 2026-11-24T01:42:14+01:00 · commit `732356e` (código con cambios sin commit)

**Diagnóstico previo.** E01 es lineal: su error incluye toda la parte no lineal del problema.

**Hipótesis.** Una capa oculta pequeña basta para capturar interacciones entre atributos y debería bajar claramente el error de entrenamiento respecto a la regresión logística.

**Cambio.** Se añade una capa oculta de 16 neuronas ReLU (inicialización He).

**Resultado.** 465 parámetros. Error train 5.36 ± 0.27 %, error dev 5.76 ± 0.24 %.

- Sesgo evitable: +2.36 pp (umbral de ruido ±0.31 pp) → **significativo**
- Varianza: +0.41 pp (umbral de ruido ±0.97 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Una capa oculta de 16 neuronas reduce el error de entrenamiento del 12,6 % al 5,4 %: más de la mitad del error del modelo lineal se debe a interacciones no lineales entre atributos. El sesgo evitable (+2,4 pp) es significativo y la varianza (+0,4 pp) no.

**Siguiente paso.** Antes de atacar el sesgo, decidir el preprocesado de entrada (E03).

### E03 · mlp_16_standardized

- **Ciclo / fase:** 0 / Preprocesado · **padre:** E02
- **Configuración:** `[16] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.input_normalization`: none → standardize
- **Ejecutado:** 2026-11-24T01:43:38+01:00 · commit `732356e` (código con cambios sin commit)

**Diagnóstico previo.** Los atributos están en [0,1] pero no centrados (medias de 0,1 a 0,9, N04).

**Hipótesis.** Con entradas siempre positivas, los gradientes de los pesos que llegan a una misma neurona comparten signo y el descenso avanza en zigzag (LeCun et al., 1998). Centrar y escalar con los estadísticos de entrenamiento debería acelerar la convergencia y bajar el error en las mismas épocas.

**Cambio.** Capa de estandarización al inicio de la red, con μ y σ calculados solo con la partición de entrenamiento (los mismos se aplican a dev y test).

**Resultado.** 520 parámetros. Error train 4.77 ± 0.25 %, error dev 5.49 ± 0.33 %.

- Sesgo evitable: +1.77 pp (umbral de ruido ±0.30 pp) → **significativo**
- Varianza: +0.72 pp (umbral de ruido ±0.94 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Estandarizar las entradas con los estadísticos de entrenamiento baja el error de train de forma significativa (5,36 % → 4,77 %; sesgo evitable de +2,4 a +1,8 pp). El de dev mejora de 5,76 % a 5,49 %, aunque esa diferencia queda dentro del ruido. Se cumple la regla de adopción en un problema de sesgo: mejora significativa en train sin empeorar dev. Además, tiene una justificación teórica: con entradas centradas el descenso por gradiente está mejor condicionado. Se adopta para todos los experimentos siguientes.

**Siguiente paso.** E03 sigue con sesgo alto (+1,8 pp) y varianza no significativa. Ciclo 1: probar en paralelo todas las técnicas de reducción de sesgo partiendo de E03.

### E04 · width_64

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[64] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [16] → [64]
- **Ejecutado:** 2026-11-24T01:45:58+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Con 16 neuronas la capa oculta limita las combinaciones de atributos representables; más anchura debería bajar el error de train.

**Cambio.** Anchura de la capa oculta 16 → 64.

**Resultado.** 1,912 parámetros. Error train 3.27 ± 0.20 %, error dev 4.90 ± 0.44 %.

- Sesgo evitable: +0.27 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +1.63 pp (umbral de ruido ±0.88 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Ensanchar a 64 neuronas es la técnica que más reduce el sesgo sin pasarse: el error de train baja de 4,77 % a 3,27 % (sesgo evitable +0,3 pp, todavía significativo) y el de dev mejora de forma significativa (5,49 % → 4,90 %). La varianza sube a +1,6 pp.

**Siguiente paso.** Se adopta E04 como base del ciclo 2.

### E05 · width_256

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[256] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [16] → [256]
- **Ejecutado:** 2026-11-24T01:47:29+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Si la anchura es el cuello de botella, 256 neuronas deberían bajar aún más el error de train.

**Cambio.** Anchura de la capa oculta 16 → 256.

**Resultado.** 7,480 parámetros. Error train 1.52 ± 0.25 %, error dev 5.72 ± 0.10 %.

- Sesgo evitable: -1.48 pp (umbral de ruido ±0.17 pp) → no significativo
- Varianza: +4.20 pp (umbral de ruido ±0.93 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Con 256 neuronas el error de train cae al 1,52 %, por debajo del error Bayes: la red memoriza ruido de las etiquetas. La varianza se dispara a +4,2 pp y el error de dev (5,72 %) no mejora. Es el «paso de más» que muestra el lado derecho de la curva error-complejidad. Reducir el error de train por debajo del Bayes no es reducir sesgo, así que no se adopta.

**Siguiente paso.** Queda como referencia del exceso de capacidad. Si más adelante domina la varianza, las técnicas de reducción de varianza (menos complejidad, regularización) partirá de redes de este tamaño.

### E06 · depth_2x16

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16,16] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [16] → [16, 16]
- **Ejecutado:** 2026-11-24T01:49:00+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Una segunda capa compone las características de la primera (interacciones de orden superior) con pocos parámetros extra.

**Cambio.** Profundidad 1 → 2 capas de 16.

**Resultado.** 792 parámetros. Error train 3.97 ± 0.25 %, error dev 4.75 ± 0.23 %.

- Sesgo evitable: +0.97 pp (umbral de ruido ±0.27 pp) → **significativo**
- Varianza: +0.78 pp (umbral de ruido ±0.88 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Una segunda capa de 16 neuronas baja el error de train (−0,8 pp) y da el mejor error de dev del ciclo (4,75 %, −0,74 pp significativo) con solo 792 parámetros, menos de la mitad que E04. La profundidad aprovecha mejor los parámetros que la anchura.

**Siguiente paso.** No se adopta como base porque su sesgo (+1,0 pp) es mayor que el de E04. Su rama se explora en el ciclo 2 ensanchando las dos capas (E22).

### E07 · depth_3x16

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16,16,16] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [16] → [16, 16, 16]
- **Ejecutado:** 2026-11-24T01:50:34+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Si la profundidad ayuda, una tercera capa estrecha debería seguir bajando el error de train.

**Cambio.** Profundidad 1 → 3 capas de 16.

**Resultado.** 1,064 parámetros. Error train 3.81 ± 0.15 %, error dev 4.91 ± 0.35 %.

- Sesgo evitable: +0.81 pp (umbral de ruido ±0.27 pp) → **significativo**
- Varianza: +1.10 pp (umbral de ruido ±0.89 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** La tercera capa estrecha apenas mejora a E06 (train 3,81 % frente a 3,97 %; dev 4,91 % frente a 4,75 %, sin diferencia significativa) y empieza a aparecer varianza (+1,1 pp).

**Siguiente paso.** Con 16 neuronas por capa, añadir profundidad satura en dos capas.

### E08 · epochs_200

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=200` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.epochs`: 100 → 200
- **Ejecutado:** 2026-11-24T01:53:20+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Si la red no ha convergido en 100 épocas, parte del sesgo es de optimización y no de capacidad.

**Cambio.** Épocas 100 → 200.

**Resultado.** 520 parámetros. Error train 4.39 ± 0.29 %, error dev 5.00 ± 0.28 %.

- Sesgo evitable: +1.39 pp (umbral de ruido ±0.28 pp) → **significativo**
- Varianza: +0.61 pp (umbral de ruido ±0.90 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Duplicar las épocas reduce el error de train (−0,39 pp) y el de dev (−0,49 pp) de forma significativa: con 100 épocas la red pequeña no había terminado de converger. Cuesta el doble de tiempo.

**Siguiente paso.** Combinar con la capacidad adoptada (E19).

### E09 · sgd_momentum

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16] | entrada estandarizada | - | sgd lr=0.01, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → sgd, `train.learning_rate`: 0.001 → 0.01
- **Ejecutado:** 2026-11-24T01:54:43+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** SGD con momentum (Polyak) acumula los gradientes pasados; según Wilson et al. puede llegar a soluciones distintas de Adam. Se comprueba si optimiza mejor este problema.

**Cambio.** Adam → SGD con momentum 0,9; el lr pasa a 1e-2 porque SGD no normaliza el tamaño del paso.

**Resultado.** 520 parámetros. Error train 4.79 ± 0.31 %, error dev 5.49 ± 0.76 %.

- Sesgo evitable: +1.79 pp (umbral de ruido ±0.30 pp) → **significativo**
- Varianza: +0.71 pp (umbral de ruido ±0.94 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** SGD con momentum alcanza exactamente el mismo error que Adam (diferencias de 0,01 pp), aunque con más dispersión entre semillas en dev.

**Siguiente paso.** Mantener Adam: igual resultado y más estable.

### E10 · rmsprop

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16] | entrada estandarizada | - | rmsprop lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → rmsprop
- **Ejecutado:** 2026-11-24T01:56:05+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** RMSprop adapta el lr por parámetro pero no tiene momentum. Comparado con Adam (que combina ambos) y con E09, aísla qué componente importa.

**Cambio.** Adam → RMSprop (lr 1e-3, ρ 0,9).

**Resultado.** 520 parámetros. Error train 4.87 ± 0.27 %, error dev 5.48 ± 0.50 %.

- Sesgo evitable: +1.87 pp (umbral de ruido ±0.30 pp) → **significativo**
- Varianza: +0.62 pp (umbral de ruido ±0.94 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** RMSprop tampoco cambia el resultado respecto a Adam (+0,09 pp en train). En este problema, el algoritmo de optimización no es lo que limita el sesgo.

**Siguiente paso.** Mantener Adam.

### E11 · adam_lr_3e-3

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16] | entrada estandarizada | - | adam lr=3e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.learning_rate`: 0.001 → 0.003
- **Ejecutado:** 2026-11-24T01:57:29+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Un lr mayor avanza más por época y, si 1e-3 es demasiado pequeño, debería bajar el error de train en las mismas 100 épocas.

**Cambio.** lr de Adam 1e-3 → 3e-3.

**Resultado.** 520 parámetros. Error train 4.37 ± 0.37 %, error dev 5.07 ± 0.70 %.

- Sesgo evitable: +1.37 pp (umbral de ruido ±0.28 pp) → **significativo**
- Varianza: +0.69 pp (umbral de ruido ±0.91 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Con lr 3e-3 el error de train baja 0,40 pp, justo en el límite de la significación, y la dispersión en dev aumenta mucho (±0,70 pp): pasos más grandes avanzan más, pero de forma menos estable.

**Siguiente paso.** Probarlo combinado con la capacidad adoptada (E21) para ver si la mejora se confirma.

### E12 · lr_decay

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100, lr×0.97/ép` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.lr_decay_rate`: None → 0.97
- **Ejecutado:** 2026-11-24T01:58:53+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Reducir el lr con las épocas permite pasos grandes al principio y finos al final, lo que afina la convergencia hacia el mínimo.

**Cambio.** Decaimiento exponencial del lr: 1e-3 · 0,97^época (staircase).

**Resultado.** 520 parámetros. Error train 5.45 ± 0.15 %, error dev 6.07 ± 0.13 %.

- Sesgo evitable: +2.45 pp (umbral de ruido ±0.32 pp) → **significativo**
- Varianza: +0.62 pp (umbral de ruido ±0.99 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** El decaimiento exponencial (×0,97 por época) empeora el resultado de forma significativa (+0,67 pp en train): tras 100 épocas el lr es 20 veces menor y la red deja de avanzar antes de converger. Afinar la convergencia no tiene sentido cuando el modelo aún no ha llegado al mínimo.

**Siguiente paso.** Descartar el decaimiento mientras haya sesgo.

### E13 · batch_32

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16] | entrada estandarizada | - | adam lr=1e-3, bs=32, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.batch_size`: 64 → 32
- **Ejecutado:** 2026-11-24T02:01:17+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Con mini-batches más pequeños hay el doble de actualizaciones por época, lo que debería llevar la optimización más lejos en las mismas épocas.

**Cambio.** Tamaño de mini-batch 64 → 32.

**Resultado.** 520 parámetros. Error train 4.58 ± 0.30 %, error dev 5.17 ± 0.55 %.

- Sesgo evitable: +1.58 pp (umbral de ruido ±0.29 pp) → **significativo**
- Varianza: +0.58 pp (umbral de ruido ±0.92 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Con mini-batch de 32 hay el doble de actualizaciones, pero el error de train no baja de forma significativa (−0,19 pp) y cada época tarda casi el doble.

**Siguiente paso.** Mantener batch 64.

### E14 · elu

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.activation`: relu → elu
- **Ejecutado:** 2026-11-24T02:02:42+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** ELU no anula las preactivaciones negativas (no hay neuronas «muertas») y tiene media de activación más cercana a cero; puede aprovechar mejor las 16 neuronas.

**Cambio.** Activación ReLU → ELU (se mantiene la inicialización He).

**Resultado.** 520 parámetros. Error train 5.08 ± 0.13 %, error dev 5.62 ± 0.18 %.

- Sesgo evitable: +2.08 pp (umbral de ruido ±0.31 pp) → **significativo**
- Varianza: +0.53 pp (umbral de ruido ±0.96 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** ELU empeora ligeramente el error de train (+0,31 pp, significativo) respecto a ReLU.

**Siguiente paso.** Mantener ReLU.

### E15 · tanh_glorot

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.activation`: relu → tanh, `model.initializer`: he_normal → glorot_uniform
- **Ejecutado:** 2026-11-24T02:04:06+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** tanh es simétrica y acotada. Su inicialización adecuada es Glorot (Glorot y Bengio, 2010); se comprueba si ajusta mejor que ReLU.

**Cambio.** Activación ReLU → tanh con inicialización Glorot (la pareja habitual para tanh; un único cambio conceptual).

**Resultado.** 520 parámetros. Error train 4.32 ± 0.16 %, error dev 5.13 ± 0.35 %.

- Sesgo evitable: +1.32 pp (umbral de ruido ±0.28 pp) → **significativo**
- Varianza: +0.81 pp (umbral de ruido ±0.91 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

*Narrativa revisada el 2026-11-24T03:55:20+01:00; versión anterior:* {'diagnosis': 'E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).', 'hypothesis': 'tanh es simétrica y acotada. Su inicialización adecuada es Glorot (clase 2.4); se comprueba si ajusta mejor que ReLU.', 'change': 'Activación ReLU → tanh con inicialización Glorot (la pareja recomendada; un único cambio conceptual).'}

**Conclusión.** tanh con Glorot reduce el error de train 0,45 pp de forma significativa, aunque el de dev no cambia significativamente (−0,36 pp).

**Siguiente paso.** Probarlo combinado con la capacidad adoptada (E20).

### E16 · batchnorm

- **Ciclo / fase:** 1 / Sesgo · **padre:** E03
- **Configuración:** `[16] | entrada estandarizada | BN | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.batch_norm`: False → True
- **Ejecutado:** 2026-11-24T02:05:37+01:00 · commit `1146b92`

**Diagnóstico previo.** E03: sesgo evitable +1,8 pp (significativo), varianza +0,7 pp (no significativa).

**Hipótesis.** Normalizar las preactivaciones acelera el aprendizaje de la capa siguiente (Ioffe y Szegedy); debería bajar el error de train en las mismas épocas.

**Cambio.** Batch normalization antes de la activación (Dense sin bias → BN → ReLU).

**Resultado.** 568 parámetros. Error train 5.07 ± 0.25 %, error dev 5.59 ± 0.46 %.

- Sesgo evitable: +2.07 pp (umbral de ruido ±0.30 pp) → **significativo**
- Varianza: +0.51 pp (umbral de ruido ±0.95 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** BatchNorm no reduce el error de train (+0,30 pp, no significativo). Con una sola capa oculta no hay distribuciones internas que estabilizar, y añade coste.

**Siguiente paso.** Descartar BatchNorm en redes de esta profundidad.

### E17 · 64x2

- **Ciclo / fase:** 2 / Sesgo · **padre:** E04
- **Configuración:** `[64,64] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64] → [64, 64]
- **Ejecutado:** 2026-11-24T02:08:35+01:00 · commit `1146b92`

**Diagnóstico previo.** E04: sesgo evitable +0,3 pp (significativo), varianza +1,6 pp (significativa).

**Hipótesis.** Componer dos capas de 64 debería eliminar el sesgo restante; se espera más varianza.

**Cambio.** Profundidad 1 → 2 capas de 64.

**Resultado.** 6,072 parámetros. Error train 1.11 ± 0.21 %, error dev 6.23 ± 0.25 %.

- Sesgo evitable: -1.89 pp (umbral de ruido ±0.15 pp) → no significativo
- Varianza: +5.12 pp (umbral de ruido ±0.96 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Con dos capas de 64 el error de train cae al 1,11 % (muy por debajo del Bayes) y la varianza llega a +5,1 pp. El error de dev empeora de forma significativa (4,90 % → 6,23 %). Es sobreajuste claro.

**Siguiente paso.** E17 es el modelo con más capacidad sobrante: será el punto de partida del ciclo de varianza.

### E18 · width_128

- **Ciclo / fase:** 2 / Sesgo · **padre:** E04
- **Configuración:** `[128] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64] → [128]
- **Ejecutado:** 2026-11-24T02:10:01+01:00 · commit `1146b92`

**Diagnóstico previo.** E04: sesgo evitable +0,3 pp (significativo), varianza +1,6 pp (significativa).

**Hipótesis.** Entre 64 (sesgo +0,3) y 256 (memoriza) debe estar la anchura que lleva el train al Bayes.

**Cambio.** Anchura 64 → 128.

**Resultado.** 3,768 parámetros. Error train 2.60 ± 0.18 %, error dev 5.48 ± 0.22 %.

- Sesgo evitable: -0.40 pp (umbral de ruido ±0.22 pp) → no significativo
- Varianza: +2.88 pp (umbral de ruido ±0.92 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Con 128 neuronas en una capa el train llega al 2,60 % (sesgo eliminado), pero el dev empeora de forma significativa (+0,59 pp) y la varianza sube a +2,9 pp. Entre 64 y 128 neuronas se pasa de tener sesgo a memorizar.

**Siguiente paso.** No se adopta.

### E19 · 64_epochs_200

- **Ciclo / fase:** 2 / Sesgo · **padre:** E04
- **Configuración:** `[64] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=200` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.epochs`: 100 → 200
- **Ejecutado:** 2026-11-24T02:12:47+01:00 · commit `1146b92`

**Diagnóstico previo.** E04: sesgo evitable +0,3 pp (significativo), varianza +1,6 pp (significativa).

**Hipótesis.** Si E04 tampoco ha convergido en 100 épocas, duplicarlas reducirá el sesgo restante.

**Cambio.** Épocas 100 → 200.

**Resultado.** 1,912 parámetros. Error train 2.73 ± 0.17 %, error dev 5.08 ± 0.47 %.

- Sesgo evitable: -0.27 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +2.35 pp (umbral de ruido ±0.89 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** 200 épocas sobre [64] llevan el train al 2,73 % (sesgo eliminado, -0,54 pp significativo) sin empeorar significativamente el dev (5,08 % frente a 4,90 %), pero la varianza sube a +2,4 pp.

**Siguiente paso.** Cumple la regla de adopción para sesgo, pero el problema dominante ya es la varianza.

### E20 · 64_tanh_glorot

- **Ciclo / fase:** 2 / Sesgo · **padre:** E04
- **Configuración:** `[64] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.activation`: relu → tanh, `model.initializer`: he_normal → glorot_uniform
- **Ejecutado:** 2026-11-24T02:14:13+01:00 · commit `1146b92`

**Diagnóstico previo.** E04: sesgo evitable +0,3 pp (significativo), varianza +1,6 pp (significativa).

**Hipótesis.** La mejora en train de tanh + Glorot en el ciclo 1 debería mantenerse con más anchura.

**Cambio.** Activación ReLU → tanh con inicialización Glorot.

**Resultado.** 1,912 parámetros. Error train 2.18 ± 0.13 %, error dev 5.37 ± 0.38 %.

- Sesgo evitable: -0.82 pp (umbral de ruido ±0.20 pp) → no significativo
- Varianza: +3.19 pp (umbral de ruido ±0.91 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** tanh con Glorot sobre [64] baja el train al 2,18 %, por debajo del Bayes (memorización), con varianza de +3,2 pp y sin mejora en dev.

**Siguiente paso.** Mantener ReLU: tanh solo aporta más capacidad de memorizar.

### E21 · 64_lr_3e-3

- **Ciclo / fase:** 2 / Sesgo · **padre:** E04
- **Configuración:** `[64] | entrada estandarizada | - | adam lr=3e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.learning_rate`: 0.001 → 0.003
- **Ejecutado:** 2026-11-24T02:15:37+01:00 · commit `1146b92`

**Diagnóstico previo.** E04: sesgo evitable +0,3 pp (significativo), varianza +1,6 pp (significativa).

**Hipótesis.** Si la mejora de lr 3e-3 del ciclo 1 es real, debería repetirse con la red más ancha.

**Cambio.** lr de Adam 1e-3 → 3e-3.

**Resultado.** 1,912 parámetros. Error train 2.80 ± 0.10 %, error dev 5.11 ± 0.54 %.

- Sesgo evitable: -0.20 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +2.31 pp (umbral de ruido ±0.90 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Con lr 3e-3 el train baja a 2,80 % y el dev no cambia significativamente (5,11 %), pero con la mayor dispersión entre semillas del ciclo (±0,54 pp).

**Siguiente paso.** Mantener lr 1e-3: igual resultado y más estable.

### E22 · 32x2

- **Ciclo / fase:** 2 / Sesgo · **padre:** E06
- **Configuración:** `[32,32] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [16, 16] → [32, 32]
- **Ejecutado:** 2026-11-24T02:17:10+01:00 · commit `1146b92`

**Diagnóstico previo.** E06: sesgo evitable +1,0 pp (significativo), varianza +0,8 pp (no significativa).

**Hipótesis.** La profundidad fue la técnica más eficiente; duplicando la anchura de las dos capas debería reducirse el sesgo manteniendo pocos parámetros.

**Cambio.** Anchura de las dos capas 16 → 32.

**Resultado.** 2,040 parámetros. Error train 2.61 ± 0.15 %, error dev 5.01 ± 0.14 %.

- Sesgo evitable: -0.39 pp (umbral de ruido ±0.22 pp) → no significativo
- Varianza: +2.40 pp (umbral de ruido ±0.89 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

*Narrativa revisada el 2026-11-24T04:00:37+01:00; versión anterior:* {'diagnosis': 'E06: sesgo evitable +1,0 pp (significativo), varianza +0,8 pp (no significativa).', 'hypothesis': 'La profundidad fue la herramienta más eficiente; duplicando la anchura de las dos capas debería reducirse el sesgo manteniendo pocos parámetros.', 'change': 'Anchura de las dos capas 16 → 32.'}

**Conclusión.** Ensanchar la red de dos capas a [32,32] elimina el sesgo (train 2,61 %), pero el dev empeora ligeramente (+0,25 pp, en el límite) y la varianza sube a +2,4 pp.

**Siguiente paso.** La rama de profundidad también entra en zona de varianza a partir de unos 2.000 parámetros.

### E23 · l2_1e-05

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | L2=1e-5 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 1e-05
- **Ejecutado:** 2026-11-24T02:19:48+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** La penalización L2 limita la magnitud de los pesos y suaviza la frontera de decisión; un λ demasiado alto devolverá sesgo.

**Cambio.** Regularización L2 con λ = 1e-05 en todas las capas.

**Resultado.** 6,072 parámetros. Error train 1.27 ± 0.10 %, error dev 6.11 ± 0.45 %.

- Sesgo evitable: -1.73 pp (umbral de ruido ±0.16 pp) → no significativo
- Varianza: +4.84 pp (umbral de ruido ±0.95 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Con λ = 1e-5 la L2 apenas regulariza: dev 6,11 %, igual que sin regularización.

**Siguiente paso.** Descartar valores tan pequeños.

### E24 · l2_0.0001

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 0.0001
- **Ejecutado:** 2026-11-24T02:21:25+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** La penalización L2 limita la magnitud de los pesos y suaviza la frontera de decisión; un λ demasiado alto devolverá sesgo.

**Cambio.** Regularización L2 con λ = 0.0001 en todas las capas.

**Resultado.** 6,072 parámetros. Error train 1.71 ± 0.30 %, error dev 5.45 ± 0.21 %.

- Sesgo evitable: -1.29 pp (umbral de ruido ±0.18 pp) → no significativo
- Varianza: +3.74 pp (umbral de ruido ±0.91 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** λ = 1e-4 reduce el error de dev de forma significativa (6,23 % → 5,45 %), pero la red sigue memorizando (train 1,71 %, varianza +3,7 pp).

**Siguiente paso.** Insuficiente por sí sola.

### E25 · l2_0.001

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | L2=1e-3 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 0.001
- **Ejecutado:** 2026-11-24T02:23:02+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** La penalización L2 limita la magnitud de los pesos y suaviza la frontera de decisión; un λ demasiado alto devolverá sesgo.

**Cambio.** Regularización L2 con λ = 0.001 en todas las capas.

**Resultado.** 6,072 parámetros. Error train 3.87 ± 0.13 %, error dev 4.64 ± 0.34 %.

- Sesgo evitable: +0.87 pp (umbral de ruido ±0.27 pp) → **significativo**
- Varianza: +0.77 pp (umbral de ruido ±0.87 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** λ = 1e-3 elimina casi toda la varianza (+0,8 pp, no significativa), pero a costa de devolver sesgo (+0,9 pp): dev 4,64 %, el mismo nivel que la red pequeña E06. La L2 fuerte equivale aquí a reducir la complejidad.

**Siguiente paso.** Candidata a combinarse en pequeña dosis con el dropout (ciclo 4).

### E26 · dropout_0.1

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.1 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.0 → 0.1
- **Ejecutado:** 2026-11-24T02:24:45+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** Apagar neuronas al azar impide que la red dependa de neuronas concretas (co-adaptación) y reduce la memorización; una tasa demasiado alta devolverá sesgo.

**Cambio.** Dropout 0.1 tras cada capa oculta.

**Resultado.** 6,072 parámetros. Error train 1.81 ± 0.18 %, error dev 4.28 ± 0.25 %.

- Sesgo evitable: -1.19 pp (umbral de ruido ±0.19 pp) → no significativo
- Varianza: +2.47 pp (umbral de ruido ±0.82 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Dropout 0,1 ya baja el error de dev al 4,28 % (-1,95 pp frente a E17), aunque la red sigue memorizando (train 1,81 %).

**Siguiente paso.** Probar tasas mayores.

### E27 · dropout_0.2

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.2 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.0 → 0.2
- **Ejecutado:** 2026-11-24T02:26:31+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** Apagar neuronas al azar impide que la red dependa de neuronas concretas (co-adaptación) y reduce la memorización; una tasa demasiado alta devolverá sesgo.

**Cambio.** Dropout 0.2 tras cada capa oculta.

**Resultado.** 6,072 parámetros. Error train 2.61 ± 0.14 %, error dev 4.04 ± 0.18 %.

- Sesgo evitable: -0.39 pp (umbral de ruido ±0.22 pp) → no significativo
- Varianza: +1.43 pp (umbral de ruido ±0.81 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Dropout 0,2: dev 4,04 ± 0,18 %, el mejor del ciclo. El train (2,61 %) queda justo por debajo del Bayes y la varianza baja a +1,4 pp.

**Siguiente paso.** Empata con E28; ver la conclusión de E28.

### E28 · dropout_0.3

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.0 → 0.3
- **Ejecutado:** 2026-11-24T02:28:18+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** Apagar neuronas al azar impide que la red dependa de neuronas concretas (co-adaptación) y reduce la memorización; una tasa demasiado alta devolverá sesgo.

**Cambio.** Dropout 0.3 tras cada capa oculta.

**Resultado.** 6,072 parámetros. Error train 3.21 ± 0.08 %, error dev 4.06 ± 0.17 %.

- Sesgo evitable: +0.21 pp (umbral de ruido ±0.25 pp) → no significativo
- Varianza: +0.85 pp (umbral de ruido ±0.81 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Dropout 0,3: dev 4,06 ± 0,17 %, igual que con 0,2 (diferencia no significativa). Es la variante más equilibrada: sesgo no significativo (+0,2 pp) y la menor varianza de las dos (+0,85 pp, en el límite). Con 0,4 (E29) empieza a volver el sesgo.

**Siguiente paso.** Se adopta E28 como base del ciclo 4: combinar el dropout con las demás técnicas de varianza.

### E29 · dropout_0.4

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.0 → 0.4
- **Ejecutado:** 2026-11-24T02:30:05+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** Apagar neuronas al azar impide que la red dependa de neuronas concretas (co-adaptación) y reduce la memorización; una tasa demasiado alta devolverá sesgo.

**Cambio.** Dropout 0.4 tras cada capa oculta.

**Resultado.** 6,072 parámetros. Error train 3.47 ± 0.10 %, error dev 4.28 ± 0.31 %.

- Sesgo evitable: +0.47 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.81 pp (umbral de ruido ±0.84 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Dropout 0,4 devuelve sesgo (+0,5 pp, significativo) y empeora el dev al 4,28 %.

**Siguiente paso.** Límite superior del dropout para esta red: 0,3.

### E30 · adamw_0.01

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | - | adamw lr=1e-3, bs=64, ép=100, WD=0.01` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → adamw, `train.weight_decay`: 0.0 → 0.01
- **Ejecutado:** 2026-11-24T02:31:44+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** Con Adam, la L2 se reescala con el lr adaptativo de cada peso. AdamW encoge todos los pesos por igual (weight decay desacoplado) y debería regularizar de forma más predecible.

**Cambio.** Adam → AdamW con weight decay 0.01.

**Resultado.** 6,072 parámetros. Error train 1.32 ± 0.18 %, error dev 6.02 ± 0.17 %.

- Sesgo evitable: -1.68 pp (umbral de ruido ±0.16 pp) → no significativo
- Varianza: +4.69 pp (umbral de ruido ±0.95 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** AdamW con wd 0,01 apenas regulariza (dev 6,02 %): en Keras el decaimiento por paso es lr·wd, demasiado pequeño con lr 1e-3.

**Siguiente paso.** Descartar este valor.

### E31 · adamw_0.1

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | - | adamw lr=1e-3, bs=64, ép=100, WD=0.1` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → adamw, `train.weight_decay`: 0.0 → 0.1
- **Ejecutado:** 2026-11-24T02:33:18+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** Con Adam, la L2 se reescala con el lr adaptativo de cada peso. AdamW encoge todos los pesos por igual (weight decay desacoplado) y debería regularizar de forma más predecible.

**Cambio.** Adam → AdamW con weight decay 0.1.

**Resultado.** 6,072 parámetros. Error train 2.71 ± 0.14 %, error dev 4.59 ± 0.31 %.

- Sesgo evitable: -0.29 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +1.88 pp (umbral de ruido ±0.85 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** AdamW con wd 0,1 baja el dev al 4,59 % (-1,65 pp frente a E17), el mismo nivel que la L2 1e-3 y que la red pequeña, sin llegar al dropout.

**Siguiente paso.** Probarlo combinado con el dropout (ciclo 4).

### E32 · early_stopping

- **Ciclo / fase:** 3 / Varianza · **padre:** E17
- **Configuración:** `[64,64] | entrada estandarizada | - | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.epochs`: 100 → 300, `train.early_stopping_patience`: None → 15
- **Ejecutado:** 2026-11-24T02:33:54+01:00 · commit `1146b92`

**Diagnóstico previo.** E17: error de train 1,11 % (memoriza), varianza +5,1 pp (significativa).

**Hipótesis.** La pérdida de dev de una red que memoriza alcanza un mínimo y luego sube; parar en ese mínimo evita la fase de sobreajuste.

**Cambio.** Early stopping sobre la pérdida de dev (paciencia 15, recupera los mejores pesos, máximo 300 épocas).

**Resultado.** 6,072 parámetros. Error train 3.21 ± 0.20 %, error dev 5.02 ± 0.30 %.

- Sesgo evitable: +0.21 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +1.81 pp (umbral de ruido ±0.89 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** El early stopping para hacia la época 21 (mejor pérdida de dev) con un dev del 5,02 %: corta la memorización, pero también el aprendizaje, y queda por detrás de la red pequeña.

**Siguiente paso.** Probarlo combinado con el dropout (ciclo 4), donde la pérdida de dev ya no sube tan pronto.

### E33 · dropout03_l2_1e-4

- **Ciclo / fase:** 4 / Varianza · **padre:** E28
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 0.0001
- **Ejecutado:** 2026-11-24T02:36:44+01:00 · commit `1146b92`

**Diagnóstico previo.** E28: sesgo +0,2 pp (no significativo), varianza +0,85 pp (en el límite).

**Hipótesis.** Dropout (sin co-adaptación) y L2 (pesos pequeños) actúan por mecanismos distintos; una L2 suave podría sumar su efecto sin devolver sesgo.

**Cambio.** Se añade L2 con λ = 1e-4.

**Resultado.** 6,072 parámetros. Error train 3.40 ± 0.06 %, error dev 3.89 ± 0.08 %.

- Sesgo evitable: +0.40 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.49 pp (umbral de ruido ±0.80 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Añadir L2 1e-4 al dropout mejora el error de dev de forma significativa (4,06 % → 3,89 %, la menor dispersión hasta ahora: ±0,08 pp) y deja la varianza en un nivel no significativo (+0,49 pp). A cambio, el sesgo vuelve a ser significativo (+0,40 pp).

**Siguiente paso.** Combinar con el early stopping (E37).

### E34 · dropout03_l2_1e-3

- **Ciclo / fase:** 4 / Varianza · **padre:** E28
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3, L2=1e-3 | adam lr=1e-3, bs=64, ép=100` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 0.001
- **Ejecutado:** 2026-11-24T02:38:31+01:00 · commit `1146b92`

**Diagnóstico previo.** E28: sesgo +0,2 pp (no significativo), varianza +0,85 pp (en el límite).

**Hipótesis.** La L2 1e-3 fue la más eficaz por separado; combinada con el dropout puede regularizar de más y devolver sesgo.

**Cambio.** Se añade L2 con λ = 1e-3.

**Resultado.** 6,072 parámetros. Error train 4.15 ± 0.16 %, error dev 4.47 ± 0.29 %.

- Sesgo evitable: +1.15 pp (umbral de ruido ±0.28 pp) → **significativo**
- Varianza: +0.32 pp (umbral de ruido ±0.86 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Con L2 1e-3 además del dropout se regulariza de más: el sesgo sube a +1,15 pp y el dev empeora de forma significativa (4,47 %).

**Siguiente paso.** Descartar: la L2 combinada con dropout debe ser suave.

### E35 · dropout03_adamw_0.1

- **Ciclo / fase:** 4 / Varianza · **padre:** E28
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3 | adamw lr=1e-3, bs=64, ép=100, WD=0.1` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → adamw, `train.weight_decay`: 0.0 → 0.1
- **Ejecutado:** 2026-11-24T02:40:23+01:00 · commit `1146b92`

**Diagnóstico previo.** E28: sesgo +0,2 pp (no significativo), varianza +0,85 pp (en el límite).

**Hipótesis.** El weight decay desacoplado de AdamW igualó a la L2 por separado; combinado con el dropout podría reducir la varianza restante.

**Cambio.** Adam → AdamW con weight decay 0,1.

**Resultado.** 6,072 parámetros. Error train 3.69 ± 0.07 %, error dev 3.95 ± 0.17 %.

- Sesgo evitable: +0.69 pp (umbral de ruido ±0.26 pp) → **significativo**
- Varianza: +0.25 pp (umbral de ruido ±0.81 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** AdamW con wd 0,1 combinado con el dropout deja el dev en 3,95 %, sin diferencia significativa con E28, y aumenta el sesgo (+0,69 pp).

**Siguiente paso.** No se adopta: la L2 suave consigue lo mismo con menos sesgo.

### E36 · dropout03_early_stopping

- **Ciclo / fase:** 4 / Varianza · **padre:** E28
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.epochs`: 100 → 300, `train.early_stopping_patience`: None → 15
- **Ejecutado:** 2026-11-24T02:42:11+01:00 · commit `1146b92`

**Diagnóstico previo.** E28: sesgo +0,2 pp (no significativo), varianza +0,85 pp (en el límite).

**Hipótesis.** Con dropout la pérdida de dev deja de subir tan pronto; parar en su mínimo podría quitar la varianza de las últimas épocas sin cortar el aprendizaje.

**Cambio.** Early stopping sobre la pérdida de dev (paciencia 15, recupera los mejores pesos, máximo 300 épocas).

**Resultado.** 6,072 parámetros. Error train 3.25 ± 0.16 %, error dev 3.83 ± 0.09 %.

- Sesgo evitable: +0.25 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.58 pp (umbral de ruido ±0.79 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** El early stopping sobre la red con dropout para hacia la época 88 y mejora el dev de forma significativa (4,06 % → 3,83 %) sin cambiar el error de train: evita las últimas épocas, en las que la pérdida de dev empezaba a subir.

**Siguiente paso.** Combinar con la L2 1e-4 (E37).

### E37 · dropout03_l2_1e-4_es

- **Ciclo / fase:** 4 / Varianza · **padre:** E33
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.epochs`: 100 → 300, `train.early_stopping_patience`: None → 15
- **Ejecutado:** 2026-11-24T02:44:54+01:00 · commit `1146b92`

**Diagnóstico previo.** E33 (dropout 0,3 + L2 1e-4): varianza +0,5 pp (no significativa), sesgo +0,4 pp (significativo). El early stopping mejoró significativamente a E28 por separado (E36).

**Hipótesis.** La L2 suave y el early stopping actúan sobre aspectos distintos (tamaño de los pesos frente a número de épocas); combinados podrían sumar sus mejoras.

**Cambio.** Se añade early stopping (paciencia 15, recupera los mejores pesos, máximo 300 épocas).

**Resultado.** 6,072 parámetros. Error train 3.41 ± 0.18 %, error dev 3.73 ± 0.10 %.

- Sesgo evitable: +0.41 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.32 pp (umbral de ruido ±0.79 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Combinar dropout, L2 1e-4 y early stopping da el menor error de dev hasta ahora (3,73 ± 0,10 %), significativamente mejor que E33 (dropout + L2). Sin embargo, frente a E36 (dropout + early stopping, 3,83 %) la diferencia de 0,10 pp no es significativa (umbral 0,12 pp). Por la regla 4, ante un empate se queda la opción más sencilla: E36, con un hiperparámetro menos.

**Siguiente paso.** Se adopta E36. Su sesgo (+0,25 pp) está en el límite de la significación y la varianza ya no es significativa: ciclo 5 de sesgo con la regularización puesta.

### E38 · 128x2_do03_es

- **Ciclo / fase:** 5 / Sesgo · **padre:** E36
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64, 64] → [128, 128]
- **Ejecutado:** 2026-11-24T02:47:24+01:00 · commit `1146b92`

**Diagnóstico previo.** E36: sesgo +0,25 pp (en el límite), varianza +0,58 pp (no significativa).

**Hipótesis.** Con dropout y early stopping, duplicar la anchura debería eliminar el sesgo restante sin que la varianza vuelva a dispararse.

**Cambio.** Anchura de las dos capas 64 → 128.

**Resultado.** 20,280 parámetros. Error train 2.71 ± 0.22 %, error dev 3.67 ± 0.20 %.

- Sesgo evitable: -0.29 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +0.96 pp (umbral de ruido ±0.77 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Duplicar la anchura a [128,128] con dropout y early stopping elimina el sesgo: el error de train baja 0,54 pp (significativo) hasta el 2,71 %. El error de dev (3,67 %, el mejor hasta ahora) no cambia de forma significativa, y la varianza vuelve a ser significativa (+0,96 pp). Cumple la regla de adopción en un ciclo de sesgo.

**Siguiente paso.** Se adopta E38: ciclo 6 de varianza sobre la red más ancha.

### E39 · 64x3_do03_es

- **Ciclo / fase:** 5 / Sesgo · **padre:** E36
- **Configuración:** `[64,64,64] | entrada estandarizada | DO=0.3 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64, 64] → [64, 64, 64]
- **Ejecutado:** 2026-11-24T02:49:18+01:00 · commit `1146b92`

**Diagnóstico previo.** E36: sesgo +0,25 pp (en el límite), varianza +0,58 pp (no significativa).

**Hipótesis.** Una tercera capa compone interacciones de orden superior; con regularización debería reducir el sesgo.

**Cambio.** Profundidad 2 → 3 capas de 64.

**Resultado.** 10,232 parámetros. Error train 3.45 ± 0.20 %, error dev 3.94 ± 0.21 %.

- Sesgo evitable: +0.45 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.49 pp (umbral de ruido ±0.81 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Una tercera capa de 64 no reduce el sesgo (+0,19 pp en train, no significativo) ni mejora el dev (3,94 %).

**Siguiente paso.** Descartar más profundidad: con regularización, dos capas bastan.

### E40 · 96_32_do03_es

- **Ciclo / fase:** 5 / Sesgo · **padre:** E36
- **Configuración:** `[96,32] | entrada estandarizada | DO=0.3 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.hidden_units`: [64, 64] → [96, 32]
- **Ejecutado:** 2026-11-24T02:50:42+01:00 · commit `1146b92`

**Diagnóstico previo.** E36: sesgo +0,25 pp (en el límite), varianza +0,58 pp (no significativa).

**Hipótesis.** Con los mismos parámetros, una forma piramidal concentra la capacidad en la primera capa, que combina los atributos de entrada. Se comprueba si la forma importa.

**Cambio.** Forma constante [64,64] → piramidal [96,32] (≈ el mismo número de parámetros).

**Resultado.** 5,880 parámetros. Error train 3.31 ± 0.22 %, error dev 3.93 ± 0.09 %.

- Sesgo evitable: +0.31 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.62 pp (umbral de ruido ±0.80 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** La forma piramidal [96,32], con prácticamente los mismos parámetros que [64,64], da el mismo resultado (dev 3,93 % frente a 3,83 %, sin diferencia significativa).

**Siguiente paso.** La forma de la red no importa a igual número de parámetros; se mantiene la forma constante.

### E41 · 64x2_do02_es

- **Ciclo / fase:** 5 / Sesgo · **padre:** E36
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.2 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.3 → 0.2
- **Ejecutado:** 2026-11-24T02:52:40+01:00 · commit `1146b92`

**Diagnóstico previo.** E36: sesgo +0,25 pp (en el límite), varianza +0,58 pp (no significativa).

**Hipótesis.** Con early stopping controlando la varianza, menos dropout puede devolver capacidad efectiva y reducir el sesgo.

**Cambio.** Dropout 0,3 → 0,2.

**Resultado.** 6,072 parámetros. Error train 2.69 ± 0.27 %, error dev 3.79 ± 0.13 %.

- Sesgo evitable: -0.31 pp (umbral de ruido ±0.22 pp) → no significativo
- Varianza: +1.10 pp (umbral de ruido ±0.78 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Bajar el dropout a 0,2 reduce el sesgo igual que ensanchar la red (-0,56 pp en train, significativo) sin cambiar el dev de forma significativa (3,79 %), pero devuelve la varianza (+1,1 pp). Empata con E38 y es más sencilla. Sin embargo, su remedio de varianza sería volver a dropout 0,3, que es E36: con [64,64], subir o bajar el dropout solo traslada error entre sesgo y varianza.

**Siguiente paso.** Rama agotada; se continúa por la rama de E38, la única que abre una posibilidad nueva (más capacidad con más regularización).

### E42 · 128x2_do04_es

- **Ciclo / fase:** 6 / Varianza · **padre:** E38
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.4 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.3 → 0.4
- **Ejecutado:** 2026-11-24T02:55:48+01:00 · commit `1146b92`

**Diagnóstico previo.** E38: sesgo −0,3 pp (no significativo), varianza +0,96 pp (significativa).

**Hipótesis.** Con el doble de neuronas por capa, la red admite más dropout sin perder capacidad efectiva.

**Cambio.** Dropout 0,3 → 0,4.

**Resultado.** 20,280 parámetros. Error train 2.97 ± 0.21 %, error dev 3.75 ± 0.14 %.

- Sesgo evitable: -0.03 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +0.79 pp (umbral de ruido ±0.78 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** Dropout 0,4 sobre [128,128] deja el sesgo en el nivel Bayes (-0,03 pp) y baja algo la varianza (+0,79 pp, aún significativa), pero el error de dev no cambia (3,75 % frente a 3,67 %).

**Siguiente paso.** No mejora a E38.

### E43 · 128x2_do05_es

- **Ciclo / fase:** 6 / Varianza · **padre:** E38
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.5 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.dropout`: 0.3 → 0.5
- **Ejecutado:** 2026-11-24T02:58:36+01:00 · commit `1146b92`

**Diagnóstico previo.** E38: sesgo −0,3 pp (no significativo), varianza +0,96 pp (significativa).

**Hipótesis.** Si 0,4 no basta, 0,5 (el valor de referencia de Srivastava et al.) debería cerrar la varianza; si devuelve sesgo, el óptimo está entre ambos.

**Cambio.** Dropout 0,3 → 0,5.

**Resultado.** 20,280 parámetros. Error train 3.10 ± 0.07 %, error dev 3.72 ± 0.22 %.

- Sesgo evitable: +0.10 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +0.63 pp (umbral de ruido ±0.78 pp) → no significativa
- Ni sesgo ni varianza superan el ruido de medida: el modelo está en el límite medible.

**Conclusión.** Con dropout 0,5 ni el sesgo (+0,10 pp) ni la varianza (+0,63 pp) son significativos. El error de dev (3,72 %) es el mismo que con 0,3.

**Siguiente paso.** Cumple el criterio de parada, sin mejorar el dev; queda como finalista.

### E44 · 128x2_do03_l2_es

- **Ciclo / fase:** 6 / Varianza · **padre:** E38
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `model.l2`: 0.0 → 0.0001
- **Ejecutado:** 2026-11-24T03:00:43+01:00 · commit `1146b92`

**Diagnóstico previo.** E38: sesgo −0,3 pp (no significativo), varianza +0,96 pp (significativa).

**Hipótesis.** La L2 suave se sumó al dropout en [64,64] (E33, E37); con más pesos puede ser más útil.

**Cambio.** Se añade L2 con λ = 1e-4.

**Resultado.** 20,280 parámetros. Error train 2.93 ± 0.13 %, error dev 3.58 ± 0.22 %.

- Sesgo evitable: -0.07 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +0.65 pp (umbral de ruido ±0.77 pp) → no significativa
- Ni sesgo ni varianza superan el ruido de medida: el modelo está en el límite medible.

**Conclusión.** Añadir L2 1e-4 a [128,128] con dropout 0,3 y early stopping da el menor error de dev de todo el proceso (3,58 ± 0,22 %). Ni el sesgo (-0,07 pp) ni la varianza (+0,65 pp) son significativos: se cumple el criterio de parada. La mejora frente a E38 (-0,09 pp) no es significativa.

**Siguiente paso.** Criterio de parada alcanzado. Antes de elegir, curva de aprendizaje sobre E44 y comparación de los finalistas con 10 semillas nuevas.

### E45 · 128x2_do03_adamw_es

- **Ciclo / fase:** 6 / Varianza · **padre:** E38
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3 | adamw lr=1e-3, bs=64, ép=300, WD=0.1, ES(p=15)` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.optimizer`: adam → adamw, `train.weight_decay`: 0.0 → 0.1
- **Ejecutado:** 2026-11-24T03:02:49+01:00 · commit `1146b92`

**Diagnóstico previo.** E38: sesgo −0,3 pp (no significativo), varianza +0,96 pp (significativa).

**Hipótesis.** El weight decay desacoplado actúa sobre todos los pesos por igual; con una red mayor puede complementar al dropout.

**Cambio.** Adam → AdamW con weight decay 0,1.

**Resultado.** 20,280 parámetros. Error train 3.26 ± 0.12 %, error dev 3.75 ± 0.18 %.

- Sesgo evitable: +0.26 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.49 pp (umbral de ruido ±0.79 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** AdamW (wd 0,1) sobre [128,128] con dropout devuelve sesgo (+0,26 pp, significativo) sin mejorar el dev (3,75 %).

**Siguiente paso.** Descartar AdamW: la L2 suave acoplada a Adam funciona igual o mejor en este problema.

### L01 · learning_curve_10pct

- **Ciclo / fase:** 6 / Diagnóstico · **padre:** E44
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15), train=10%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.1
- **Ejecutado:** 2026-11-24T03:04:22+01:00 · commit `1146b92`

**Diagnóstico previo.** E44: ni sesgo ni varianza significativos; las técnicas de los ciclos 3-6 ya no mejoran el dev.

**Hipótesis.** Si el error restante se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E44 entrenada con el 10% del conjunto de entrenamiento.

**Resultado.** 20,280 parámetros. Error train 2.07 ± 0.75 %, error dev 7.72 ± 0.42 %.

- Sesgo evitable: -0.93 pp (umbral de ruido ±0.63 pp) → no significativo
- Varianza: +5.66 pp (umbral de ruido ±1.22 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

*Narrativa revisada el 2026-11-24T04:00:43+01:00; versión anterior:* {'diagnosis': 'E44: ni sesgo ni varianza significativos; las herramientas de los ciclos 3-6 ya no mejoran el dev.', 'hypothesis': 'Si el error restante se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.', 'change': 'Misma configuración que E44 entrenada con el 10% del conjunto de entrenamiento.'}

### L02 · learning_curve_25pct

- **Ciclo / fase:** 6 / Diagnóstico · **padre:** E44
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15), train=25%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.25
- **Ejecutado:** 2026-11-24T03:05:15+01:00 · commit `1146b92`

**Diagnóstico previo.** E44: ni sesgo ni varianza significativos; las técnicas de los ciclos 3-6 ya no mejoran el dev.

**Hipótesis.** Si el error restante se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E44 entrenada con el 25% del conjunto de entrenamiento.

**Resultado.** 20,280 parámetros. Error train 1.52 ± 0.13 %, error dev 5.48 ± 0.14 %.

- Sesgo evitable: -1.48 pp (umbral de ruido ±0.34 pp) → no significativo
- Varianza: +3.97 pp (umbral de ruido ±0.96 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

*Narrativa revisada el 2026-11-24T04:00:43+01:00; versión anterior:* {'diagnosis': 'E44: ni sesgo ni varianza significativos; las herramientas de los ciclos 3-6 ya no mejoran el dev.', 'hypothesis': 'Si el error restante se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.', 'change': 'Misma configuración que E44 entrenada con el 25% del conjunto de entrenamiento.'}

### L03 · learning_curve_50pct

- **Ciclo / fase:** 6 / Diagnóstico · **padre:** E44
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15), train=50%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.5
- **Ejecutado:** 2026-11-24T03:06:26+01:00 · commit `1146b92`

**Diagnóstico previo.** E44: ni sesgo ni varianza significativos; las técnicas de los ciclos 3-6 ya no mejoran el dev.

**Hipótesis.** Si el error restante se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E44 entrenada con el 50% del conjunto de entrenamiento.

**Resultado.** 20,280 parámetros. Error train 2.21 ± 0.35 %, error dev 4.56 ± 0.15 %.

- Sesgo evitable: -0.79 pp (umbral de ruido ±0.29 pp) → no significativo
- Varianza: +2.35 pp (umbral de ruido ±0.87 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

*Narrativa revisada el 2026-11-24T04:00:44+01:00; versión anterior:* {'diagnosis': 'E44: ni sesgo ni varianza significativos; las herramientas de los ciclos 3-6 ya no mejoran el dev.', 'hypothesis': 'Si el error restante se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.', 'change': 'Misma configuración que E44 entrenada con el 50% del conjunto de entrenamiento.'}

### L04 · learning_curve_75pct

- **Ciclo / fase:** 6 / Diagnóstico · **padre:** E44
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15), train=75%` · semillas [0, 1, 2, 3, 4]
- **Campos cambiados respecto al padre:** `train.train_fraction`: 1.0 → 0.75
- **Ejecutado:** 2026-11-24T03:08:01+01:00 · commit `1146b92`

**Diagnóstico previo.** E44: ni sesgo ni varianza significativos; las técnicas de los ciclos 3-6 ya no mejoran el dev.

**Hipótesis.** Si el error restante se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.

**Cambio.** Misma configuración que E44 entrenada con el 75% del conjunto de entrenamiento.

**Resultado.** 20,280 parámetros. Error train 2.67 ± 0.19 %, error dev 3.95 ± 0.33 %.

- Sesgo evitable: -0.33 pp (umbral de ruido ±0.26 pp) → no significativo
- Varianza: +1.28 pp (umbral de ruido ±0.81 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

*Narrativa revisada el 2026-11-24T04:00:44+01:00; versión anterior:* {'diagnosis': 'E44: ni sesgo ni varianza significativos; las herramientas de los ciclos 3-6 ya no mejoran el dev.', 'hypothesis': 'Si el error restante se debe a la falta de datos, el error de dev bajará de forma sostenida al aumentar el tamaño del entrenamiento.', 'change': 'Misma configuración que E44 entrenada con el 75% del conjunto de entrenamiento.'}

**Conclusión.** El error de dev baja de forma sostenida al aumentar el tamaño del entrenamiento (7,72 % con 2.071 ejemplos → 5,48 % → 4,56 % → 3,95 % → 3,58 % con 20.714) y no se ha aplanado. El error de train se mantiene entre el 1,5 % y el 2,9 %, y la brecha con dev se cierra a medida que crecen los datos.

**Siguiente paso.** Registrar la propiedad (N11) y pasar a la selección del modelo final entre los candidatos equivalentes.

### F01 · final_E44

- **Ciclo / fase:** 7 / Selección · **padre:** E44
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Campos cambiados respecto al padre:** `seeds`: [0, 1, 2, 3, 4] → [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Ejecutado:** 2026-11-24T03:12:07+01:00 · commit `1146b92`

**Diagnóstico previo.** E44 no es significativamente peor que el mejor modelo (E44) con 5 semillas.

**Hipótesis.** Con 10 semillas nuevas, independientes de las usadas para elegirlo, se estima su error de dev sin sesgo de selección y con la mitad de error estándar entre semillas.

**Cambio.** Misma configuración, reentrenada con las semillas 5-14.

**Resultado.** 20,280 parámetros. Error train 2.89 ± 0.15 %, error dev 3.70 ± 0.16 %.

- Sesgo evitable: -0.11 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +0.81 pp (umbral de ruido ±0.78 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** La configuración de E44 vuelve a ser la de menor error de dev con semillas nuevas (3,70 ± 0,16 %), aunque 0,12 pp por encima de su estimación original (3,58 %): sesgo de selección (N12).

**Siguiente paso.** Es la de menor error medio, pero hay finalistas equivalentes más sencillos; ver F04.

### F02 · final_E38

- **Ciclo / fase:** 7 / Selección · **padre:** E38
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Campos cambiados respecto al padre:** `seeds`: [0, 1, 2, 3, 4] → [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Ejecutado:** 2026-11-24T03:15:50+01:00 · commit `1146b92`

**Diagnóstico previo.** E38 no es significativamente peor que el mejor modelo (E44) con 5 semillas.

**Hipótesis.** Con 10 semillas nuevas, independientes de las usadas para elegirlo, se estima su error de dev sin sesgo de selección y con la mitad de error estándar entre semillas.

**Cambio.** Misma configuración, reentrenada con las semillas 5-14.

**Resultado.** 20,280 parámetros. Error train 2.64 ± 0.43 %, error dev 3.77 ± 0.20 %.

- Sesgo evitable: -0.36 pp (umbral de ruido ±0.22 pp) → no significativo
- Varianza: +1.13 pp (umbral de ruido ±0.78 pp) → **significativa**
- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste.
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** La configuración de E38 (sin L2) no es significativamente peor que F01 (+0,08 pp).

**Siguiente paso.** Equivalente a F01, con el mismo número de parámetros.

### F03 · final_E43

- **Ciclo / fase:** 7 / Selección · **padre:** E43
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.5 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Campos cambiados respecto al padre:** `seeds`: [0, 1, 2, 3, 4] → [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Ejecutado:** 2026-11-24T03:20:33+01:00 · commit `1146b92`

**Diagnóstico previo.** E43 no es significativamente peor que el mejor modelo (E44) con 5 semillas.

**Hipótesis.** Con 10 semillas nuevas, independientes de las usadas para elegirlo, se estima su error de dev sin sesgo de selección y con la mitad de error estándar entre semillas.

**Cambio.** Misma configuración, reentrenada con las semillas 5-14.

**Resultado.** 20,280 parámetros. Error train 3.28 ± 0.13 %, error dev 3.92 ± 0.22 %.

- Sesgo evitable: +0.28 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.64 pp (umbral de ruido ±0.80 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** Con dropout 0,5 (E43) el error de dev con semillas nuevas es significativamente peor que F01 (+0,22 pp): con 5 semillas su resultado había sido optimista.

**Siguiente paso.** Eliminada.

### F04 · final_E37

- **Ciclo / fase:** 7 / Selección · **padre:** E37
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.3, L2=1e-4 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Campos cambiados respecto al padre:** `seeds`: [0, 1, 2, 3, 4] → [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Ejecutado:** 2026-11-24T03:24:34+01:00 · commit `1146b92`

**Diagnóstico previo.** E37 no es significativamente peor que el mejor modelo (E44) con 5 semillas.

**Hipótesis.** Con 10 semillas nuevas, independientes de las usadas para elegirlo, se estima su error de dev sin sesgo de selección y con la mitad de error estándar entre semillas.

**Cambio.** Misma configuración, reentrenada con las semillas 5-14.

**Resultado.** 6,072 parámetros. Error train 3.44 ± 0.20 %, error dev 3.87 ± 0.25 %.

- Sesgo evitable: +0.44 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.43 pp (umbral de ruido ±0.80 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** La configuración de E37 ([64,64], dropout 0,3, L2 1e-4, early stopping) obtiene 3,87 ± 0,25 % con semillas nuevas, 0,17 pp por encima de F01: la diferencia no es significativa (umbral 0,19 pp). Es la más sencilla de los finalistas equivalentes, con 6.072 parámetros, 3,4 veces menos que las redes [128,128]. Por la regla de decisión fijada antes de empezar (a igualdad estadística, el modelo más sencillo), es la elegida.

**Siguiente paso.** Modelo final propuesto: configuración de E37. Antes de congelarlo, análisis de errores en dev.

### F05 · final_E45

- **Ciclo / fase:** 7 / Selección · **padre:** E45
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.3 | adamw lr=1e-3, bs=64, ép=300, WD=0.1, ES(p=15)` · semillas [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Campos cambiados respecto al padre:** `seeds`: [0, 1, 2, 3, 4] → [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Ejecutado:** 2026-11-24T03:28:27+01:00 · commit `1146b92`

**Diagnóstico previo.** E45 no es significativamente peor que el mejor modelo (E44) con 5 semillas.

**Hipótesis.** Con 10 semillas nuevas, independientes de las usadas para elegirlo, se estima su error de dev sin sesgo de selección y con la mitad de error estándar entre semillas.

**Cambio.** Misma configuración, reentrenada con las semillas 5-14.

**Resultado.** 20,280 parámetros. Error train 3.26 ± 0.16 %, error dev 3.76 ± 0.15 %.

- Sesgo evitable: +0.26 pp (umbral de ruido ±0.25 pp) → **significativo**
- Varianza: +0.50 pp (umbral de ruido ±0.79 pp) → no significativa
- Problema dominante: **sesgo** (reducir error de entrenamiento).

**Conclusión.** La configuración con AdamW (E45) no es significativamente peor que F01 (+0,07 pp).

**Siguiente paso.** Equivalente a F01, con el mismo número de parámetros.

### F06 · final_E42

- **Ciclo / fase:** 7 / Selección · **padre:** E42
- **Configuración:** `[128,128] | entrada estandarizada | DO=0.4 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Campos cambiados respecto al padre:** `seeds`: [0, 1, 2, 3, 4] → [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Ejecutado:** 2026-11-24T03:33:20+01:00 · commit `1146b92`

**Diagnóstico previo.** E42 no es significativamente peor que el mejor modelo (E44) con 5 semillas.

**Hipótesis.** Con 10 semillas nuevas, independientes de las usadas para elegirlo, se estima su error de dev sin sesgo de selección y con la mitad de error estándar entre semillas.

**Cambio.** Misma configuración, reentrenada con las semillas 5-14.

**Resultado.** 20,280 parámetros. Error train 2.88 ± 0.19 %, error dev 3.75 ± 0.21 %.

- Sesgo evitable: -0.12 pp (umbral de ruido ±0.23 pp) → no significativo
- Varianza: +0.87 pp (umbral de ruido ±0.78 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** La configuración con dropout 0,4 (E42) no es significativamente peor que F01 (+0,05 pp).

**Siguiente paso.** Equivalente a F01, con el mismo número de parámetros.

### F07 · final_E41

- **Ciclo / fase:** 7 / Selección · **padre:** E41
- **Configuración:** `[64,64] | entrada estandarizada | DO=0.2 | adam lr=1e-3, bs=64, ép=300, ES(p=15)` · semillas [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Campos cambiados respecto al padre:** `seeds`: [0, 1, 2, 3, 4] → [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
- **Ejecutado:** 2026-11-24T03:36:25+01:00 · commit `1146b92`

**Diagnóstico previo.** E41 no es significativamente peor que el mejor modelo (E44) con 5 semillas.

**Hipótesis.** Con 10 semillas nuevas, independientes de las usadas para elegirlo, se estima su error de dev sin sesgo de selección y con la mitad de error estándar entre semillas.

**Cambio.** Misma configuración, reentrenada con las semillas 5-14.

**Resultado.** 6,072 parámetros. Error train 3.04 ± 0.33 %, error dev 3.93 ± 0.26 %.

- Sesgo evitable: +0.04 pp (umbral de ruido ±0.24 pp) → no significativo
- Varianza: +0.89 pp (umbral de ruido ±0.80 pp) → **significativa**
- Problema dominante: **varianza** (reducir la brecha train-dev).

**Conclusión.** La red [64,64] con dropout 0,2 (E41) es significativamente peor que F01 (+0,23 pp).

**Siguiente paso.** Eliminada.

## Accesos al conjunto de test

- Ninguno (el test sigue intacto).
