# buyer_maxprice
Команда Авито хочет понять, сколько покупатели готовы платить за товар, если изначальная цена им не подошла и они предлагают свою цену продавцу. Из объявления нам известна цена, указанная продавцом. В чате покупатель может предложить свою цену и потом несколько раз её поменять в ходе торга.


https://huggingface.co/XeOneD/avito-winter-price-reader-1dd33ae6?utm_source=chatgpt.com
Мой вывод: для этой задачи есть смысл использовать готовые архитектуры на базе RuBERT/RoBERTa.
напиши пожалуйста готовый код


Как запустить?
Запуск (Colab / Kaggle, нужен GPU):
  pip install -q transformers tokenizers pandas
  python avito_price_finetune.py --data_dir /content/data --out_dir out_rr \
      --model_name ai-forever/ruRoberta-large --epochs 3 --lr 1.5e-5 \
      --batch_size 8 --grad_accum 4 --max_len 512
