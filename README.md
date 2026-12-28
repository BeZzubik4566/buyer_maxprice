# buyer_maxprice

## 1. Описание задачи
Команда Авито хочет понять, сколько покупатели готовы платить за товар, если изначальная цена им не подошла и они предлагают свою цену продавцу. Из объявления нам известна цена, указанная продавцом. В чате покупатель может предложить свою цену и потом несколько раз её поменять в ходе торга.


https://huggingface.co/XeOneD/avito-winter-price-reader-1dd33ae6?utm_source=chatgpt.com
Мой вывод: для этой задачи есть смысл использовать готовые архитектуры на базе RuBERT/RoBERTa.

## 2. Как запустить?

Нужен GPU и интернет (для скачивания модели).
- Colab: Runtime → Change runtime type → GPU.
- Kaggle: в настройках ноутбука включите GPU и Internet.

Выполните в ячейке ноутбука:

```
!git clone https://github.com/BeZzubik4566/buyer_maxprice
%cd buyer_maxprice
!pip install -q transformers tokenizers pandas
!python maxprice_finetune.py --data_dir . --out_dir out_rr
```

### 3. Как получить решение?

Ответ для test.csv: `out_rr/answer.csv` (колонки `chat_id,target_price`).
Там же: `val_predictions.csv`, `threshold.json` и веса модели в `best/`.

Скачать в Colab:

```
from google.colab import files
files.download("out_rr/answer.csv")
```

В Kaggle файл будет в панели Output, в папке `buyer_maxprice/out_rr`.

### 4. Другие режимы

Если не хватает памяти:

```
!python maxprice_finetune.py --out_dir out_rr --batch_size 4 --grad_accum 8 --grad_ckpt
```

Предсказание уже обученной моделью:

```
!python maxprice_finetune.py --out_dir out_rr --predict_only --model_name out_rr/best
```

Финальное обучение на train+val (вместо X подставьте threshold из out_rr/threshold.json):

```
!python maxprice_finetune.py --out_dir out_full --train_on_val --threshold X
```

Ответ этого запуска будет в `out_full/answer.csv`.

## 5.Ошибки
Что было не так. Ошибка была в первой модели на TF-IDF (tf-idf 76%.py, сейчас есть только в истории репозитория). Функция parse_amount переводит найденную в сообщении сумму в число, это один из признаков модели. Она читала только первую группу цифр и неверно понимала «кк»:

Текст	      Было (для Transport)	  Стало
1 500 000	  1 000 000	              1 500 000
1.500.000	  1 500	                  1 500 000
150 000р	  150	                    150 000
+2кк	      2 000	                   2 000 000

