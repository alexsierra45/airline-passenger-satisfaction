# Airline Passenger Satisfaction: red de neuronas profunda

Práctica de los Temas 1 y 2 de *Redes de neuronas artificiales y reinforcement learning*. Se construye, mediante un proceso iterativo y justificado de reducción de sesgo y varianza, una red de neuronas profunda que predice si un pasajero queda satisfecho con su vuelo (`satisfaction`: 0 = *neutral or dissatisfied*, 1 = *satisfied*). La referencia es un error Bayesiano del 3 %.

## Estructura

```
├── data/
│   ├── raw/                  # SatisfactionRawDataset.csv (original)
│   ├── processed/            # CSV preparados por el notebook 01 (congelados) + checksums.json
│   └── splits/splits.json    # índices train/dev/test (80/10/10 estratificado, semilla 42)
├── notebooks/
│   ├── 01_PreparingSatisfactionDataset.ipynb   # notebook del profesor (solo cambian las rutas)
│   ├── 02_model_development.ipynb              # ciclos sesgo → varianza (solo train/dev)
│   └── 03_final_evaluation.ipynb               # evaluación única en test (pendiente)
├── src/satisfaction/         # paquete Python reutilizable
│   ├── config.py             # rutas y constantes (error Bayes, semillas, fracciones)
│   ├── data.py               # carga, checksums, particiones, acceso controlado a test
│   ├── specs.py              # ExperimentSpec / ModelConfig / TrainConfig
│   ├── models.py             # build_mlp
│   ├── training.py           # run_experiment (5 semillas, caché, inmutabilidad), freeze_final_spec
│   ├── tracking.py           # registro append-only, log_note, log_decision
│   ├── diagnostics.py        # sesgo evitable, varianza, error estándar, comparaciones
│   ├── plotting.py           # figuras (estilo único)
│   └── reporting.py          # tablas .tex, figuras y bitácora generadas desde el registro
├── experiments/
│   ├── registry.jsonl        # fuente de verdad de todo el proceso de diseño
│   └── runs/<ID>_<nombre>/   # spec, historia por semilla, métricas y curvas de cada experimento
├── docs/logbook.md           # bitácora legible (generada)
├── report/                   # memoria LaTeX, proyecto Overleaf autocontenido
│   ├── main.tex, preamble.tex, references.bib, sections/
│   ├── figures/              # generadas por el código
│   └── tables/               # generadas por el código
├── models/                   # modelo final (.keras), tras la evaluación final
└── tests/
```

## Puesta en marcha

Requisitos: Python 3.11+ y `make` (`sudo apt install make`; sin él, cada objetivo del `Makefile` son 1-4 comandos que pueden ejecutarse a mano). TensorFlow funciona en CPU; la red es pequeña y una semilla de 100 épocas tarda unos 15 s.

```bash
make env      # .venv + dependencias fijadas + paquete editable + kernel de Jupyter "airline-satisfaction"
make test     # comprueba datos congelados, particiones, guarda del test e inmutabilidad del registro
make dev      # ejecuta notebooks/02 (los experimentos ya registrados se cargan de caché) y regenera el informe
make report   # solo regenera tablas, figuras y docs/logbook.md desde el registro
```

`make data` solo ejecuta el notebook del profesor si no existen los CSV preparados. Ese notebook baraja **sin semilla**: re-ejecutarlo cambia el orden de las filas y, por tanto, las particiones. Por eso los CSV están versionados y su SHA-256 se comprueba cada vez que se cargan.

## Cómo se registra el proceso

Ninguna decisión queda solo en la cabeza de alguien ni en una celda borrada:

| Qué | Cómo | Dónde |
|---|---|---|
| Experimento (diagnóstico → hipótesis → cambio → resultado) | `run_experiment(ExperimentSpec(...), data)` | evento `run` + `experiments/runs/<ID>_*/` |
| Conclusión y siguiente paso | celda Markdown que empieza por `<!-- decision: E07 -->` | evento `decision` (al ejecutar `make report`) |
| Propiedad del problema, decisión, idea descartada, desviación | celda Markdown que empieza por `<!-- note: N06 kind=property -->` | evento `note` (al ejecutar `make report`) |
| Edición de la narrativa de un experimento ya ejecutado | automática | evento `spec_revision` (guarda la versión anterior) |
| Acceso al conjunto de test | `load_test_split(reason)` | evento `test_access` |

Reglas:

- **Inmutabilidad.** Reutilizar un ID de experimento con otra configuración da error: cualquier cambio exige un ID nuevo. Re-ejecutar un experimento idéntico carga los resultados de caché sin reentrenar ni duplicar eventos. Una nota o decisión con texto nuevo se guarda como revisión y la anterior se conserva.
- **Un cambio por experimento.** Se registran automáticamente los campos de configuración que cambian respecto al padre, con aviso si cambia más de uno.
- **Test intocable.** `load_dev_splits()` solo expone train y dev. El test solo se carga con `load_test_split`, que bloquea un segundo acceso salvo que se fuerce explícitamente, y en ese caso también queda registrado.
- Todo lo que hay en `report/tables`, `report/figures` y `docs/logbook.md` se genera desde el registro: no se edita a mano.

Para añadir un experimento, se añade una celda en `02_model_development.ipynb` con su `ExperimentSpec` (padre, diagnóstico, hipótesis y cambio), se ejecuta y se escribe la conclusión en una celda Markdown con el marcador `<!-- decision: Exx -->`.

## Estado actual

Proceso de diseño completo sobre train/dev: ciclos 0–6 (E01–E45), curva de aprendizaje (L01–L04), selección entre 7 finalistas reentrenados con 10 semillas nuevas (F01–F07) y análisis de errores en dev. El modelo final propuesto es la **configuración de E37**: `[64, 64]` ReLU, entrada estandarizada con μ y σ de train, dropout 0,3, L2 1e-4, Adam 1e-3, batch 64 y early stopping (paciencia 15, máximo 300 épocas). Tiene 6.072 parámetros y un error de dev de 3,87 ± 0,25 % con 10 semillas. Se eligió por ser el más sencillo de los finalistas estadísticamente equivalentes. El conjunto de test **no se ha utilizado**. Falta congelar el modelo final (`freeze_final_spec`) y ejecutar `notebooks/03_final_evaluation.ipynb` una única vez.

## Memoria (Overleaf)

La carpeta `report/` es autocontenida. Basta con subirla a Overleaf (comprimida en un zip) y compilar `main.tex` con pdflatex. Los datos de portada (autores, correos, grupo, titulación) se rellenan en `report/preamble.tex`. Los fragmentos pendientes aparecen en rojo con la macro `\pending{...}`.
