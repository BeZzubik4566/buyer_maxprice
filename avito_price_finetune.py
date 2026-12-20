#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Avito: максимальная цена покупателя в диалоге -- дообучение трансформера (RuBERT / ruRoBERTa и т.п.).

Постановка: extractive QA в стиле SQuAD v2.
  * весь диалог склеивается в один текст:  "<Категория>. Покупатель: ... Продавец: ... Покупатель: ..."
  * модель (AutoModelForQuestionAnswering) предсказывает начало и конец спана с ценой;
  * позиция [CLS]/<s> = "цены нет" (NONE);
  * ответом могут быть ТОЛЬКО токены внутри реплик покупателя (остальные позиции маскируются в softmax);
  * длинные диалоги режутся скользящим окном (max_len / stride), результаты окон объединяются;
  * если цель встречается в диалоге несколько раз, обучение идёт по маргинальной вероятности всех вхождений;
  * порог NONE подбирается на val (max точности), сохраняется в threshold.json.

Запуск (Colab / Kaggle, нужен GPU):
  pip install -q transformers tokenizers pandas
  python avito_price_finetune.py --data_dir /content/data --out_dir out_rr \
      --model_name ai-forever/ruRoberta-large --epochs 3 --lr 1.5e-5 \
      --batch_size 8 --grad_accum 4 --max_len 512

  Быстрее/легче:  --model_name DeepPavlov/rubert-base-cased  (или cointegrated/rubert-tiny2)
  Нехватка памяти: --batch_size 4 --grad_accum 8  и/или  --grad_ckpt  и/или  --max_len 384
  Финальный фит на train+val:  --train_on_val --threshold <значение из threshold.json прошлого запуска>
  Только предсказание:  --predict_only --model_name out_rr/best

В --data_dir должны лежать train.csv, val.csv, test.csv.
Результат: out_dir/answer.csv (chat_id,target_price), out_dir/val_predictions.csv, out_dir/best/ (модель+токенайзер).
"""
import argparse
import csv
import json
import math
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

NEG = -1e4
VERT_RU = {"Goods": "Товары", "Transport": "Транспорт", "Realty": "Недвижимость", "Services": "Услуги"}
ROLE = {False: "Покупатель:", True: "Продавец:"}
_CTRL = {c: " " for c in list(range(0, 32)) + [127]}  # управляющие символы -> пробел (длина строки не меняется)


# --------------------------------------------------------------------------------------
# Данные
# --------------------------------------------------------------------------------------
def read_split(path):
    # keep_default_na=False: иначе строка "NONE"/пустые поля могут превратиться в NaN; chat_id остаётся строкой
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def build_dialog(payload, vertical, max_msg_chars):
    """Склеивает диалог в один текст. Возвращает исходный текст, нормализованный (для токенайзера;
    та же длина, поэтому символьные смещения совпадают) и диапазоны реплик покупателя."""
    msgs = json.loads(payload)
    orig = VERT_RU.get(vertical, vertical) + "."
    ranges = []
    for m in msgs:
        text = (m.get("text") or "")[:max_msg_chars]
        prefix = ROLE[bool(m.get("side"))] + " "
        orig += " "
        start = len(orig) + len(prefix)
        orig += prefix + text
        if not m.get("side"):
            ranges.append((start, len(orig)))
    norm = orig.translate(_CTRL)
    assert len(norm) == len(orig)
    return dict(orig=orig, norm=norm, ranges=ranges)


def find_occurrences(orig, ranges, target):
    """Все вхождения target в репликах покупателя. Сначала с границами по цифрам (чтобы '50' не находилось в '150'),
    если не нашли -- без границ."""
    pat = re.compile(r"(?<!\d)(?<!\d[.,])" + re.escape(target) + r"(?!\d)(?![.,]\d)")
    occ = [(m.start(), m.end()) for a, b in ranges for m in pat.finditer(orig, a, b)]
    if not occ:
        plain = re.compile(re.escape(target))
        occ = [(m.start(), m.end()) for a, b in ranges for m in plain.finditer(orig, a, b)]
    return occ


def prepare(df, max_msg_chars):
    has_t = "target" in df.columns
    out = []
    for row in df.to_dict("records"):
        d = build_dialog(row["payload"], row["vertical"], max_msg_chars)
        d["chat_id"] = row["chat_id"]
        d["target"] = row["target"] if has_t else None
        d["occ"] = find_occurrences(d["orig"], d["ranges"], row["target"]) if has_t and row["target"] != "NONE" else []
        out.append(d)
    return out


def featurize(tok, dialogs, args, with_labels, drop_unlabeled):
    """Токенизация со скользящим окном. На каждое окно: input_ids, маска допустимых токенов (внутри реплик покупателя),
    маски начала/конца ответа (если with_labels), символьные смещения для декодирования."""
    feats = []
    st = dict(pos=0, labeled=0, aligned=0, dropped=0, windows=0)
    for di, d in enumerate(dialogs):
        is_pos = d["target"] not in (None, "NONE")
        if drop_unlabeled and is_pos and not d["occ"]:
            st["dropped"] += 1
            continue
        orig, norm, ranges = d["orig"], d["norm"], d["ranges"]
        buyer = np.zeros(len(orig) + 1, dtype=bool)
        msg_id = np.full(len(orig) + 1, -1, dtype=np.int32)
        for k, (a, b) in enumerate(ranges):
            buyer[a:b] = True
            msg_id[a:b] = k
        enc = tok(norm, truncation=True, max_length=args.max_len, stride=args.stride,
                  return_overflowing_tokens=True, return_offsets_mapping=True)
        any_labeled = any_aligned = False
        for w in range(len(enc["input_ids"])):
            ids, offs = enc["input_ids"][w], enc["offset_mapping"][w]
            n = len(ids)
            allowed = np.zeros(n, dtype=np.int8)
            sc = np.zeros(n, dtype=np.int32)   # начало токена без ведущих пробелов
            ec = np.zeros(n, dtype=np.int32)   # конец токена
            mid = np.full(n, -1, dtype=np.int32)
            lo = hi = None
            for k, (s, e) in enumerate(offs):
                if e <= s:
                    continue  # спецтокены
                if lo is None:
                    lo = s
                hi = e
                s2 = s
                while s2 < e and norm[s2].isspace():
                    s2 += 1
                sc[k], ec[k] = s2, e
                if s2 < e and buyer[s2] and buyer[e - 1] and msg_id[s2] == msg_id[e - 1]:
                    allowed[k] = 1
                    mid[k] = msg_id[s2]
            f = dict(input_ids=ids, allowed=allowed, sc=sc, ec=ec, mid=mid, dialog=di)
            if with_labels:
                sm = np.zeros(n, dtype=np.int8)
                em = np.zeros(n, dtype=np.int8)
                found = False
                for cs, ce in d["occ"]:
                    if lo is None or cs < lo or ce > hi:
                        continue  # вхождение не целиком в этом окне
                    idx = [k for k in range(n) if allowed[k] and ec[k] > cs and sc[k] < ce]
                    if not idx:
                        continue
                    sm[idx[0]] = 1
                    em[idx[-1]] = 1
                    found = True
                    any_labeled = True
                    any_aligned |= (sc[idx[0]] == cs and ec[idx[-1]] == ce)
                if not found:
                    sm[0] = em[0] = 1  # в окне ответа нет -> "NONE"
                f["start_mask"], f["end_mask"] = sm, em
            feats.append(f)
            st["windows"] += 1
        if with_labels and is_pos:
            st["pos"] += 1
            st["labeled"] += int(any_labeled)
            st["aligned"] += int(any_aligned)
    if with_labels:
        print("  диалогов: %d, окон: %d, пропущено (цель не найдена в реплике покупателя): %d" % (len(dialogs), st["windows"], st["dropped"]))
        if st["pos"]:
            print("  границы цели совпадают с границами токенов у %.1f%% положительных примеров "
                  "(потолок точности для этого токенайзера)" % (100.0 * st["aligned"] / st["pos"]))
    return feats


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        B, L = len(batch), max(len(b["input_ids"]) for b in batch)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        att = torch.zeros((B, L), dtype=torch.long)
        allowed = torch.zeros((B, L), dtype=torch.bool)
        sm = torch.zeros((B, L), dtype=torch.bool)
        em = torch.zeros((B, L), dtype=torch.bool)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            att[i, :n] = 1
            allowed[i, :n] = torch.from_numpy(b["allowed"].astype(bool))
            if "start_mask" in b:
                sm[i, :n] = torch.from_numpy(b["start_mask"].astype(bool))
                em[i, :n] = torch.from_numpy(b["end_mask"].astype(bool))
        allowed[:, 0] = True  # позиция 0 = "цены нет"
        return dict(input_ids=ids, attention_mask=att, allowed=allowed, start_mask=sm, end_mask=em)


# --------------------------------------------------------------------------------------
# Лосс, инференс, декодирование
# --------------------------------------------------------------------------------------
def span_loss(start_logits, end_logits, allowed, start_mask, end_mask):
    """-log sum_{верные начала} p(start) - log sum_{верные концы} p(end); softmax только по допустимым позициям."""
    ls = F.log_softmax(start_logits.float().masked_fill(~allowed, NEG), dim=-1)
    le = F.log_softmax(end_logits.float().masked_fill(~allowed, NEG), dim=-1)
    pos_s = ls.masked_fill(~start_mask, NEG).logsumexp(-1)
    pos_e = le.masked_fill(~end_mask, NEG).logsumexp(-1)
    return -(pos_s + pos_e).mean() / 2.0


@torch.no_grad()
def infer(model, feats, collator, device, amp, batch_size):
    model.eval()
    order = sorted(range(len(feats)), key=lambda i: len(feats[i]["input_ids"]))
    outs = [None] * len(feats)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        b = collator([feats[j] for j in idx])
        with torch.autocast(device_type=device.type, dtype=amp, enabled=(amp is not None and device.type == "cuda")):
            o = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device))
        allow = b["allowed"].to(device)
        ls = F.log_softmax(o.start_logits.float().masked_fill(~allow, NEG), -1).cpu().numpy()
        le = F.log_softmax(o.end_logits.float().masked_fill(~allow, NEG), -1).cpu().numpy()
        for r, j in enumerate(idx):
            n = len(feats[j]["input_ids"])
            outs[j] = (ls[r, :n], le[r, :n])
    return outs


def decode(feats, outs, dialogs, max_ans_tokens, topk=20):
    """Для каждого диалога: лучший спан (по всем окнам) и разность score = score(спан) - score(NONE).
    Возвращает тексты (как написано в реплике) и diff; NONE выбирается порогом diff."""
    n = len(dialogs)
    best = [None] * n
    null = np.full(n, np.inf)
    for f, (lps, lpe) in zip(feats, outs):
        d = f["dialog"]
        null[d] = min(null[d], lps[0] + lpe[0])
        si = np.argsort(-lps)[:topk]
        ei = np.argsort(-lpe)[:topk]
        for s in si:
            if s == 0 or not f["allowed"][s]:
                continue
            for e in ei:
                if e == 0 or e < s or e - s + 1 > max_ans_tokens or not f["allowed"][e] or f["mid"][e] != f["mid"][s]:
                    continue
                sc = lps[s] + lpe[e]
                if best[d] is None or sc > best[d][0]:
                    best[d] = (sc, int(f["sc"][s]), int(f["ec"][e]))
    texts = np.empty(n, dtype=object)
    diffs = np.full(n, -1e9)
    for d in range(n):
        if best[d] is None:
            texts[d] = ""
        else:
            texts[d] = dialogs[d]["orig"][best[d][1]:best[d][2]].strip()
            diffs[d] = best[d][0] - null[d]
    return texts, diffs


def predictions(texts, diffs, thr):
    return np.where((diffs > thr) & (texts != ""), texts, "NONE").astype(object)


def tune_threshold(texts, diffs, targets):
    grid = np.linspace(-10, 10, 201)
    ok_span, ok_none = (texts == targets), (targets == "NONE")
    accs = np.array([np.where(diffs > t, ok_span, ok_none).mean() for t in grid])
    top = np.where(accs >= accs.max() - 1e-9)[0]
    j = int(top[len(top) // 2])  # середина плато
    return float(grid[j]), float(accs[j])


def metrics(pred, tgt):
    pred, tgt = np.asarray(pred, dtype=object), np.asarray(tgt, dtype=object)
    acc = float((pred == tgt).mean())
    pp, tp = pred != "NONE", tgt != "NONE"
    corr = float(((pred == tgt) & tp).sum())
    P, R = corr / max(1, pp.sum()), corr / max(1, tp.sum())
    f1 = 2 * P * R / max(1e-9, P + R)
    tn = float(((pred == "NONE") & (tgt == "NONE")).sum())
    Pn, Rn = tn / max(1, (pred == "NONE").sum()), tn / max(1, (tgt == "NONE").sum())
    fn = 2 * Pn * Rn / max(1e-9, Pn + Rn)
    return dict(acc=round(acc, 4), price_P=round(float(P), 4), price_R=round(float(R), 4), price_F1=round(float(f1), 4),
                none_F1=round(float(fn), 4), macro_F1=round(float((f1 + fn) / 2), 4))


# --------------------------------------------------------------------------------------
# Основной сценарий
# --------------------------------------------------------------------------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=".")
    p.add_argument("--out_dir", default="out")
    p.add_argument("--model_name", default="ai-forever/ruRoberta-large")
    p.add_argument("--max_len", type=int, default=512)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--max_msg_chars", type=int, default=1500)
    p.add_argument("--max_answer_tokens", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--eval_batch_size", type=int, default=32)
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (меньше памяти, медленнее)")
    p.add_argument("--train_on_val", action="store_true", help="обучать на train+val (порог задать через --threshold)")
    p.add_argument("--threshold", type=float, default=None, help="порог NONE; по умолчанию подбирается на val")
    p.add_argument("--predict_only", action="store_true")
    p.add_argument("--oracle_check", action="store_true", help="проверка разметки/декодера без модели (потолок точности токенайзера)")
    p.add_argument("--limit", type=int, default=0, help="отладка: взять только первые N диалогов")
    p.add_argument("--seed", type=int, default=42)
    args, _unknown = p.parse_known_args()  # parse_known_args: в ноутбуке в sys.argv есть служебный '-f kernel.json'
    return args


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def oracle_outputs(feats):
    outs = []
    for f in feats:
        lps = np.full(len(f["input_ids"]), -20.0, dtype=np.float32)
        lpe = lps.copy()
        lps[f["start_mask"].astype(bool)] = 0.0
        lpe[f["end_mask"].astype(bool)] = 0.0
        outs.append((lps, lpe))
    return outs


def main():
    args = get_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        # bf16 только на Ampere+ (на T4 is_bf16_supported() может вернуть True за счёт медленной эмуляции)
        amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        amp = None
        print("ВНИМАНИЕ: GPU не найден, обучение на CPU будет очень медленным.")
    print("device:", device, "| amp:", amp, "| model:", args.model_name)

    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    assert tok.is_fast, "нужен быстрый токенайзер (offset mapping)"
    first = tok("тест")["input_ids"][0]
    assert first in (tok.cls_token_id, tok.bos_token_id), "ожидается, что токенайзер ставит [CLS]/<s> первым токеном (позиция 0 = 'нет цены')"
    collator = Collator(tok.pad_token_id if tok.pad_token_id is not None else 0)

    tr_df = read_split(os.path.join(args.data_dir, "train.csv"))
    va_df = read_split(os.path.join(args.data_dir, "val.csv"))
    te_df = read_split(os.path.join(args.data_dir, "test.csv"))
    if args.limit:
        tr_df, va_df, te_df = tr_df.iloc[:args.limit], va_df.iloc[:max(100, args.limit // 3)], te_df.iloc[:max(100, args.limit // 3)]
        print("ОТЛАДОЧНЫЙ РЕЖИМ: answer.csv будет неполным (%d строк из test)" % len(te_df))

    d_tr = prepare(tr_df, args.max_msg_chars)
    d_va = prepare(va_df, args.max_msg_chars)
    d_te = prepare(te_df, args.max_msg_chars)
    va_targets = va_df["target"].values.astype(object)

    if args.oracle_check:
        print("oracle-проверка на val (модель не используется):")
        vf = featurize(tok, d_va, args, with_labels=True, drop_unlabeled=False)
        texts, diffs = decode(vf, oracle_outputs(vf), d_va, args.max_answer_tokens)
        print(" ", metrics(predictions(texts, diffs, 0.0), va_targets))
        return

    best_dir = os.path.join(args.out_dir, "best")
    thr_path = os.path.join(args.out_dir, "threshold.json")

    if not args.predict_only:
        print("подготовка обучающих окон:")
        train_dialogs = d_tr + (d_va if args.train_on_val else [])
        train_feats = featurize(tok, train_dialogs, args, with_labels=True, drop_unlabeled=True)
        val_feats = featurize(tok, d_va, args, with_labels=False, drop_unlabeled=False)

        model = AutoModelForQuestionAnswering.from_pretrained(args.model_name)
        if args.grad_ckpt:
            (getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable)()
        model.to(device)

        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        groups = [
            dict(params=[p for n, p in model.named_parameters() if not any(x in n for x in no_decay)], weight_decay=args.weight_decay),
            dict(params=[p for n, p in model.named_parameters() if any(x in n for x in no_decay)], weight_decay=0.0),
        ]
        opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.98), eps=1e-6)
        steps_per_epoch = math.ceil(len(train_feats) / (args.batch_size * args.grad_accum))
        total_steps = steps_per_epoch * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio * total_steps), total_steps)
        use_fp16 = (amp == torch.float16)
        try:
            scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        except (TypeError, AttributeError):
            scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

        best_acc, best_thr = -1.0, 0.0
        t0 = time.time()
        for epoch in range(args.epochs):
            model.train()
            perm = np.random.permutation(len(train_feats))
            # грубая группировка по длине внутри "мега-батчей" -- меньше паддинга
            chunk = args.batch_size * 50
            order = []
            for i in range(0, len(perm), chunk):
                part = sorted(perm[i:i + chunk], key=lambda j: len(train_feats[j]["input_ids"]))
                bl = [part[k:k + args.batch_size] for k in range(0, len(part), args.batch_size)]
                random.shuffle(bl)
                order.extend(bl)
            run, nb = 0.0, 0
            for step, idx in enumerate(order):
                b = collator([train_feats[j] for j in idx])
                with torch.autocast(device_type=device.type, dtype=amp, enabled=(amp is not None and device.type == "cuda")):
                    o = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device))
                loss = span_loss(o.start_logits, o.end_logits, b["allowed"].to(device),
                                 b["start_mask"].to(device), b["end_mask"].to(device))
                scaler.scale(loss / args.grad_accum).backward()
                run += loss.item()
                nb += 1
                if (step + 1) % args.grad_accum == 0 or step == len(order) - 1:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                if (step + 1) % (50 * args.grad_accum) == 0:
                    print("  epoch %d step %d/%d loss %.4f (%.0fs)" % (epoch + 1, step + 1, len(order), run / nb, time.time() - t0), flush=True)
                    run, nb = 0.0, 0
            if args.train_on_val:
                print("epoch %d завершена (%.0fs); val входит в обучение, оценка пропущена" % (epoch + 1, time.time() - t0))
                continue
            outs = infer(model, val_feats, collator, device, amp, args.eval_batch_size)
            texts, diffs = decode(val_feats, outs, d_va, args.max_answer_tokens)
            thr, acc = tune_threshold(texts, diffs, va_targets)
            print("epoch %d | val: thr=%.2f %s (%.0fs)" % (epoch + 1, thr, metrics(predictions(texts, diffs, thr), va_targets), time.time() - t0), flush=True)
            if acc > best_acc:
                best_acc, best_thr = acc, thr
                model.save_pretrained(best_dir)
                tok.save_pretrained(best_dir)
                json.dump(dict(threshold=thr, val_acc=acc, epoch=epoch + 1), open(thr_path, "w"))
        if args.train_on_val:
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------- финальные предсказания ----------------
    load_from = args.model_name if args.predict_only else best_dir
    model = AutoModelForQuestionAnswering.from_pretrained(load_from).to(device)
    val_feats = featurize(tok, d_va, args, with_labels=False, drop_unlabeled=False)
    test_feats = featurize(tok, d_te, args, with_labels=False, drop_unlabeled=False)

    thr = args.threshold
    v_texts = v_diffs = None
    if not args.train_on_val:
        v_texts, v_diffs = decode(val_feats, infer(model, val_feats, collator, device, amp, args.eval_batch_size), d_va, args.max_answer_tokens)
        if thr is None:
            thr, _ = tune_threshold(v_texts, v_diffs, va_targets)
        print("val (thr=%.2f):" % thr, metrics(predictions(v_texts, v_diffs, thr), va_targets))
        pd.DataFrame(dict(chat_id=[d["chat_id"] for d in d_va], target=va_targets, pred=predictions(v_texts, v_diffs, thr),
                          span=v_texts, diff=v_diffs)).to_csv(os.path.join(args.out_dir, "val_predictions.csv"), index=False)
    if thr is None:
        thr = json.load(open(thr_path))["threshold"] if os.path.exists(thr_path) else 0.0
        print("ВНИМАНИЕ: порог не задан, использую %.2f" % thr)

    t_texts, t_diffs = decode(test_feats, infer(model, test_feats, collator, device, amp, args.eval_batch_size), d_te, args.max_answer_tokens)
    t_pred = predictions(t_texts, t_diffs, thr)
    out_path = os.path.join(args.out_dir, "answer.csv")
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter=",", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(["chat_id", "target_price"])
        for d, p in zip(d_te, t_pred):
            w.writerow([d["chat_id"], p if p else "NONE"])
    print("записано %s: %d строк, доля NONE = %.3f (в train ~0.66)" % (out_path, len(t_pred), float((t_pred == "NONE").mean())))


if __name__ == "__main__":
    main()
