# STS CV Experiment

Воспроизводимая подготовка мини-выборки дорожных сцен и короткий эксперимент по детекции 11 классов на Ultralytics YOLO11n. Условия тестового находятся в [TEST_TASK.md](TEST_TASK.md).

## Установка

Проверено на Windows x64, Python 3.13 и PyTorch CPU. Выполняйте команды из корня репозитория. В PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Далее `python` и `tensorboard` предполагают активированное окружение. В PowerShell можно выполнять те же команды через `.venv\Scripts\python.exe` и `.venv\Scripts\tensorboard.exe`, если активация отключена. В Linux x86-64 создайте окружение через `python3.13 -m venv .venv`, затем используйте `source .venv/bin/activate` и `python -m pip install -r requirements.txt`.

## Подготовка данных

```bash
python -m src.prepare_dataset --input test_data/traffic_v5_mini --output data/processed --seed 42
python -m pytest -q
```

Скрипт проверяет исходные изображения и аннотации, применяет проверенные замены и строит разбиение по сценам. Подготовленные файлы сохраняются в `data/processed/`. В `split.json` указаны исходное имя и группа каждого изображения. [Отчёт](reports/dataset_report.md) содержит статистику и проблемы исходников. [Журнал ревизии](annotations/README.md) описывает решения по разметке. В `reports/samples/` создаются визуализации всех 40 кадров. [Манифест](reports/manifest.sha256) позволяет сверить повторную сборку с seed 42. Тесты проверяют манифест, состав сплитов, утечки на уровне групп и ошибки разметки.

## Обучение

```bash
python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml --dry-run
python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml
tensorboard --logdir runs
```

Для TensorBoard откройте [localhost:6006](http://localhost:6006). Обе команды создают уникальные каталоги в `runs/`. Dry-run проверяет структуру датасета и labels, рассчитывает его хеш, сохраняет конфиг, метаданные и event-файл без загрузки модели. Полный запуск обучает YOLO11n пять эпох на CPU, выбирает `best.pt` по val и один раз оценивает его на test. Первый запуск загружает публичный checkpoint YOLO11n. Для GPU нужен PyTorch со сборкой CUDA и `--device 0`.

В `runs/<run>/` сохраняются:

| Где | Содержимое |
|---|---|
| TensorBoard → Scalars | Число кадров в сплитах, train/val box, cls и DFL loss по эпохам, val precision, recall, mAP@0.5 и mAP@0.5:0.95. Финальные test-метрики публикуются отдельными тегами. |
| TensorBoard → Images | Обычная и нормированная confusion matrix для val и test, до четырёх примеров предсказаний на test. |
| TensorBoard → Text | Конфигурация, версии кода и данных, хеш начальных весов и статус запуска. |
| `config.yaml`, `metadata.json`, `manifest.sha256` | Эффективная конфигурация, Git SHA и признак изменённого дерева, SHA-256 кода и данных, версии среды. |
| `train/weights/`, `train/results.csv` | `best.pt`, `last.pt` и история обучения. |
| `test/`, `test_metrics.json`, `predictions/` | Графики итоговой оценки, значения test-метрик и изображения с предсказаниями. |

Размер выборки и отсутствие некоторых классов в val/test ограничивают интерпретацию метрик. Номинальный batch равен фактическому, поэтому на малой выборке оптимизатор обновляется на каждом батче. Для иллюстраций задан низкий порог уверенности и лимит в 15 боксов на кадр. Графики оценки используют настройки Ultralytics и независимы от порога иллюстраций. Запуск служит проверкой полного цикла. Сгенерированные данные, визуализации, веса и логи остаются локальными. Из Git их можно восстановить командами выше.
