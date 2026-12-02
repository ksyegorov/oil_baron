Модель [sergeyzh/rubert-mini-retriever](https://huggingface.co/sergeyzh/rubert-mini-retriever), лицензия MIT. Карточка и метрики — в `README.md` рядом.

Веса в `model.safetensors` хранятся в float16: исходный float32 занимает около 105 МБ и не проходит лимит git в 100 МБ на файл. При запуске `backend/documents.py` переводит их обратно в float32. Это тот же набор чисел, не другая модель.

Поиск ходит только в эту папку (`local_files_only`) и не скачивает веса заново.
