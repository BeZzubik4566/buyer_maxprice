# buyer_maxprice

1. Описание задачи
Команда Авито хочет понять, сколько покупатели готовы платить за товар, если изначальная цена им не подошла и они предлагают свою цену продавцу. Из объявления нам известна цена, указанная продавцом. В чате покупатель может предложить свою цену и потом несколько раз её поменять в ходе торга.


https://huggingface.co/XeOneD/avito-winter-price-reader-1dd33ae6?utm_source=chatgpt.com
Мой вывод: для этой задачи есть смысл использовать готовые архитектуры на базе RuBERT/RoBERTa.
напиши пожалуйста готовый код

2. Как запустить?
Запуск (Colab / Kaggle, нужен GPU):
  pip install -q transformers tokenizers pandas
  python avito_price_finetune.py --data_dir /content/data --out_dir out_rr \
      --model_name ai-forever/ruRoberta-large --epochs 3 --lr 1.5e-5 \
      --batch_size 8 --grad_accum 4 --max_len 512


Запуск трансформера (Colab или Kaggle с GPU)

В Colab: Runtime → Change runtime type → GPU. В Kaggle включите GPU и доступ в интернет (нужен для скачивания модели).

bash
git clone https://github.com/BeZzubik4566/buyer_maxprice
cd buyer_maxprice
pip install -q transformers tokenizers pandas
python maxprice_finetune.py --data_dir . --out_dir out_rr \
    --model_name ai-forever/ruRoberta-large --epochs 3 --lr 1.5e-5 \
    --batch_size 8 --grad_accum 4 --max_len 512

Результат: out_rr/answer.csv, out_rr/val_predictions.csv, out_rr/threshold.json, веса в out_rr/best/.

Полезные режимы:

не хватает памяти: --batch_size 4 --grad_accum 8 --grad_ckpt;
быстрая проверка пайплайна: --limit 200 --model_name cointegrated/rubert-tiny2;
только предсказание по обученной модели: --predict_only --model_name out_rr/best --out_dir out_rr;
финальное обучение на train+val: --train_on_val --threshold <значение из threshold.json>.


3. Ошибки
Что было не так. Функция parse_amount переводит найденную сумму в число, это один из признаков модели. Она читала только первую группу цифр и неверно понимала часть сокращений:

Текст	Было (для Transport)	Стало
1 500 000	1 000 000	1 500 000
1.500.000	1 500	1 500 000
150 000р	150	150 000
2кк	2 000	2 000 000

Скрипт при этом не падал: ответ берётся строкой из сообщения, а искажался только числовой признак.
TF-IDF, до исправления ошибки	92,2%
TF-IDF, после исправления	92,4%
ruRoberta-large	[ВПИШИТЕ СВОЙ РЕЗУЛЬТАТ ИЗ ЛОГА]
