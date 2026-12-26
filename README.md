# SVD-analysis-experiments

Эксперименты с сингулярным разложением (SVD) и контрастным PCA (cPCA).

В graph-svd/ находятся ноутбук и отчёт по анализу графа.

В raw-measurements/ находятся реальные необработанные сигналы измерений: файлы .DMP и сопроводительные .TXT. Данные сохранены для дальнейших исследований. Файлы .DMP хранятся через Git LFS.

## Видеоэффекты

Ноутбук video-effects/VideoSVDEffects.ipynb читает video-effects/input/people_lifestyle.mov. В первой ячейке задаются входной файл, размер кадра, ранг и параметры эффектов. Остальные ячейки запускают эффекты по отдельности и сохраняют готовые MOV в video-effects/output/.

Для запуска из корня репозитория:

```bash
python3 -m pip install notebook numpy pillow imageio imageio-ffmpeg
cd video-effects
jupyter notebook VideoSVDEffects.ipynb
```

Сначала выполните ячейку с настройками, затем нужные ячейки эффектов. Значение MAX_FRAMES = None обрабатывает всё видео. Файлы PDF, DMP и MOV хранятся через Git LFS; после клонирования при необходимости выполните git lfs pull.
