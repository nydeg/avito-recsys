# Запуск на Kaggle

Для проекта используется CPU. Dataset с исходными данными и кодом должен оставаться Private, если иное не разрешено организаторами. `/kaggle/input` — чтение; результаты в `/kaggle/working`.

Если модель уже обучена, не запускайте повторно экспорт. В текущем ноутбуке добавьте новую ячейку с первой строкой `%%writefile /kaggle/working/predict.py` и вставьте ниже полный текст файла `predict.py` из репозитория. Запустите ячейку, затем:

```python
from pathlib import Path
import os
DATA_DIR = next(Path("/kaggle/input").rglob("catalog.parquet")).parent
LEGACY_DIR = next(Path("/kaggle/input").rglob("retrieval.py")).parent
os.environ["AVITO_LEGACY"] = str(LEGACY_DIR)
```

Если в Dataset несколько разных `retrieval.py`, явно выберите папку `legacy` из компактного экспортера, а не другой эксперимент. Далее:

```python
!python /kaggle/working/predict.py --data "{DATA_DIR}" --model /kaggle/working/ranking_graph/ranking_model.txt --out /kaggle/working/output --work /kaggle/working/inference_cache
```

Скачайте `/kaggle/working/output/answer.csv` после успешного аудита. Если требуется расширенный набор, используйте `--extra`. Не публикуйте исходные данные или файлы ответов в Git без разрешения.

Сохраните из `ranking_graph/` веса `ranking_model.txt`, `features.json`, `validation_metrics.csv`, `mean_metrics.csv`, `ranking_diagnostics.csv`, `feature_importance.csv` и `training_curve.json`, а также выполненный ноутбук. В Git достаточно таблиц/кривой, модели при разрешении и ноутбука; пары и кэш не нужны. Не потеряйте текущую сессию до скачивания файлов. Список версий пакетов можно сохранить с `pip freeze` или `importlib.metadata`.

Inference с финальным `predict.py` выполнен на Kaggle; основной ответ получил оценку 0.174 на платформе. Сохраните финальные веса и схему признаков, версии пакетов и SHA-256 отправленного CSV. Побайтовое повторное воспроизведение следует проверить отдельно. Не подменяйте ответ старым CSV.
