# Отчёт по мини-выборке

Проверено 40 изображений. Битых файлов и побайтовых дублей нет.
Исходных файлов разметки без пары: 0.
Файлов разметки не было у 10 кадров. В проверенной копии заменено или добавлено 19 файлов. Пустых кадров после ревизии: 0.

Разбиение по сценам с seed 42, целевые доли 70/15/15.
Кадры одного ракурса хранятся в одном сплите. Train покрывает все наблюдаемые классы.
Редкие классы могут отсутствовать в val или test. При таком объёме метрики нестабильны.

| Сплит | Изображения | Сцены | Боксы |
|---|---:|---:|---:|
| train | 28 | 15 | 571 |
| val | 6 | 4 | 161 |
| test | 6 | 6 | 113 |

| ID | Класс | Train | Val | Test | Всего |
|---:|---|---:|---:|---:|---:|
| 0 | bicycle | 5 | 0 | 0 | 5 |
| 1 | car | 326 | 109 | 64 | 499 |
| 2 | motorcycle | 1 | 9 | 1 | 11 |
| 3 | bus | 18 | 1 | 2 | 21 |
| 4 | truck | 23 | 6 | 7 | 36 |
| 5 | lorry | 2 | 0 | 0 | 2 |
| 6 | trailer | 6 | 2 | 2 | 10 |
| 7 | police | 9 | 1 | 1 | 11 |
| 8 | ambulance | 4 | 3 | 3 | 10 |
| 9 | fire_truck | 2 | 3 | 2 | 7 |
| 10 | pedestrian | 175 | 27 | 31 | 233 |

## Находки автоматической проверки исходников

- `0 - 2025-04-16 16-59-56-449_00009570.jpg` — missing original annotation.
- `000000012993.jpg` — missing original annotation.
- `000000137491.jpg` — missing original annotation.
- `000000403134.jpg` — missing original annotation.
- `000000566364.jpg` — missing original annotation.
- `102_9aug202317009.png` — missing original annotation.
- `1649839828.0003297.jpg` — missing original annotation.
- `Licoil_wide_1213.png` — missing original annotation.
- `Screenshot_112.jpg` — missing original annotation.
- `screenshot_1760.png` — missing original annotation.
- `Снимок экрана от 2023-06-05 16-05-35.txt` — line 17: box crosses image boundary.
- `Снимок экрана от 2023-06-05 16-05-35.txt` — line 37: box crosses image boundary.
- `Снимок экрана от 2023-06-07 16-42-06.txt` — line 34: unknown class 11.
- `Снимок экрана от 2023-06-07 16-42-06.txt` — line 41: unknown class 11.
- `Снимок экрана от 2023-06-08 11-38-52.txt` — line 1: box crosses image boundary.
- `Снимок экрана от 2023-06-08 11-38-52.txt` — line 2: box crosses image boundary.

Решения по кадрам и правила классов описаны в [журнале ревизии](../annotations/README.md).
Соответствие выходных имён исходникам находится в `data/processed/split.json`.
Визуализации всех кадров находятся в `reports/samples/`.
В `manifest.sha256` перечислены изображения, разметка, конфиг и карта разбиения относительно корня набора.
