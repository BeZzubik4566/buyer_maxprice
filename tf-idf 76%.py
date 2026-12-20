
import os, sys, re, json, math, unicodedata, warnings, csv
import numpy as np, pandas as pd
from collections import Counter, defaultdict
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
BASE=os.path.dirname(__file__)

NUM = r"\d+(?:(?:[ \u00a0\u202f.,’']\d{3})+)?(?:[.,]\d+)?"
SCALE = r'(?:тыс(?:яч(?:а|и|у|е)?|\.)?|тыщ\w*|т\.р\.?|тр\.?|т\.?|млн(?:\.|а)?|мил\w*|мильон\w*|милион\w*|лям\w*|лимон\w*|мл\.?|млрд\.?|кк|к|м)'
CURR = r'(?:руб(?:\.|лей|ля|лям)?|рублей|р\.?|₽|доллар\w*|дол\.?|usd|евро|€|\$)'
SUFFIX = r'(?:\s*(?:'+SCALE+r')(?:\s*'+CURR+r')?|\s*'+CURR+r')(?:\s*/\s*(?:мес\.?|месяц\w*|год\w*))?'
NUM_RE=re.compile(r'(?<![\w])(?P<num>'+NUM+r')(?P<unit>'+SUFFIX+r')?(?!\w)',re.I)
WORD_NUMS = r'(?:один|одна|одно|одну|одной|две|два|двух|три|трёх|трех|трехсот|трёхсот|четыре|четырёх|четырех|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|сотка|сотку|сотку|двести|двухсот|триста|трёхсот|четыреста|четырёхсот|пятьсот|пятисот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы|пол|пару|десятку|полтинник|единичку|пятёрку|пятерку|двестиписят)'
WORD_UNITS = r'(?:миллион\w*|мильон\w*|милион\w*|лям\w*|лимон\w*|тысяч\w*|тыс\.?|тыщу|тыща|тысячу|тысячи|тысяча|рублей|рубля|руб\.?|р\.?|доллар\w*|евро|млн\.?|млрд\.?)'
WORD_RE=re.compile(r'(?<!\w)(?:'+WORD_NUMS+r')(?:[ \u00a0-]+(?:'+WORD_NUMS+r'|'+WORD_UNITS+r')){0,3}(?:[ \u00a0-]+(?:'+WORD_UNITS+r'))?(?!\w)|(?<!\w)(?:миллион\w*|мильон\w*|милион\w*|лям\w*|лимон\w*|тысячу|тыщу|тысяча|тысячи|тысяч\w*|полтинник\w*|сотку|сотка|единичку|десятку|пятёрку|пятерку)(?!\w)',re.I)

def norm(s):
    s=unicodedata.normalize('NFKC',str(s)).lower().replace('\u00a0',' ').replace('\u202f',' ')
    return re.sub(r'\s+',' ',s).strip()
def extract(payload):
    ms=json.loads(payload); out=[]
    for mi,m in enumerate(ms):
        if m.get('side',True): continue
        txt=m.get('text','')
        for mm in NUM_RE.finditer(txt):
            ns,ne=mm.span('num'); us,ue=mm.span('unit')
            spans={(ns,ne)}
            if mm.group('unit') and ue>us:
                spans.add((ns,ue))
                # trim terminal full stop, often not part of the annotated price fragment
                if txt[ns:ue].endswith('.'):
                    spans.add((ns,ue-1))
                # candidates ending at scale token, before a currency suffix
                tail=txt[ne:ue]
                curr_match=re.search(r'\s*(?:руб|р\.?|₽|доллар\w*|дол\.?|usd|евро|€|\$)',tail,re.I)
                if curr_match and re.search(r'(?:тыс|тыщ|т\.?|тр|млн|мил|лям|лимон|кк|к|м)',tail[:curr_match.start()],re.I):
                    spans.add((ns,ne+curr_match.start()))
            for s,e in spans:
                if e>s:
                    out.append({'msg':mi,'start':s,'end':e,'raw':txt[s:e],'text':txt,'kind':'num'})
        for mm in WORD_RE.finditer(txt):
            s,e=mm.span(); out.append({'msg':mi,'start':s,'end':e,'raw':txt[s:e],'text':txt,'kind':'word'})
    uniq={}
    for c in out: uniq[(c['msg'],c['start'],c['end'])]=c
    return ms,sorted(uniq.values(),key=lambda x:(x['msg'],x['start'],x['end']))


# Normalise annotated ranges to their upper endpoint, as required by the task.
num_piece = re.compile(r"(?<![\w])\d+(?:(?:[ \u00a0\u202f.,’']\d{3})+)?(?:[.,]\d+)?(?:\s*(?:тыс\w*|тыщ\w*|т\.?р\.?|тр\.?|т\.?|млн\.?|мил\w*|мильон\w*|милион\w*|лям\w*|лимон\w*|кк|к|м|руб\w*|р\.?|₽|доллар\w*|€|\$))?", re.I)
word_piece = re.compile(r"(?<!\w)(?:миллион\w*|мильон\w*|милион\w*|лям\w*|лимон\w*|тысячу|тыщу|тысяч\w*|полтинник\w*|сотк\w*|единичку|десятку|пятёрку|пятерку|один|одна|одно|одну|две|два|три|трёх|трех|четыре|пять|шесть|семь|восемь|девять|десять|двадцать|тридцать|сорок|пятьдесят|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот)(?!\w)", re.I)

def target_endpoint(t):
    s=str(t).strip()
    # Range markers: choose the right endpoint, not the entire range.
    if re.search(r'\d\s*[-–—]\s*\d',s):
        parts=list(num_piece.finditer(s))
        if len(parts)>=2:
            return parts[-1].group(0).strip()
    # Remove leading/trailing framing words explicitly excluded by task.
    s=re.sub(r'^\s*(?:за|до|максимум|макс\.?|примерно|около)\s+', '', s, flags=re.I)
    s=re.sub(r'\s*(?:максимум|макс\.?)\s*$', '', s, flags=re.I)
    s=s.strip(' \t?!.;,')
    return s

def clean_text(s):
    s=unicodedata.normalize('NFKC',str(s)).lower()
    s=s.replace('\u00a0',' ').replace('\u202f',' ')
    s=re.sub(r'\\u[0-9a-fA-F]{4,8}', ' ', s)
    s=re.sub(r'\s+',' ',s).strip()
    return s

def parse_amount(raw, vertical=None):
    s=clean_text(raw)
    # Take the leading numeric value.
    m=re.search(r'\d+(?:[.,]\d+)?',s)
    if m:
        token=m.group(0)
        # Decimal comma; dots in groups of three are thousands separators.
        if re.search(r'[.,]\d{3}(?:[.,]|$)', token):
            v=float(token.replace('.','').replace(',',''))
        else:
            v=float(token.replace(',','.'))
        tail=s[m.end():]
        if re.search(r'(?:млн|миллион|мильон|милион|лям|лимон|млрд)', tail): v*=1e6
        elif re.search(r'(?:тыс|тыщ|тр\b|т\b|кк|к\b|руб)', tail): v*=1e3 if re.search(r'(?:тыс|тыщ|тр\b|т\b|кк|к\b)',tail) else 1
        elif re.search(r'(?:\bм\b)', tail): v*=1e6
        elif vertical in ('Transport','Realty') and 0 < v < 100: v*=1e6
        elif vertical in ('Goods','Services') and 0 < v < 100: v*=1e3
        return v
    # A few Russian verbal price forms.
    vals={'миллион':1e6,'мильон':1e6,'милион':1e6,'лям':1e6,'лимон':1e6,'полмиллиона':5e5,
          'сотка':100000,'сотку':100000,'полтинник':50000,'полтин':50000,'тысячу':1000,'тыщу':1000,'тысяча':1000,'тысячи':1000,
          'десятку':10,'единичку':1,'пятёрку':5,'пятерку':5,'полтора':1.5}
    for k,v in vals.items():
        if k in s:
            if k in ('миллион','мильон','милион','лям','лимон') and vertical in ('Transport','Realty'): return v
            if k in ('сотка','сотку','полтинник') and vertical in ('Transport','Realty'): return v
            return v
    return np.nan

def candidate_features(ms, c, vertical, n_candidates):
    i=c['msg']; txt=c['text']; a=c['start']; b=c['end']; raw=c['raw']
    # Neighbouring turns add dialogue context while keeping the candidate local.
    neigh=[]
    for j in range(max(0,i-2), min(len(ms),i+2)):
        if j==i: continue
        side='BUYER' if not ms[j].get('side',True) else 'SELLER'
        t=ms[j].get('text','')
        if t and t not in ('<IMAGE>','<VOICE>'):
            neigh.append(side+': '+t[:240])
    local=txt[max(0,a-100):min(len(txt),b+100)]
    before=txt[max(0,a-90):a]
    after=txt[b:min(len(txt),b+90)]
    prev=' || '.join(neigh)
    rawc=clean_text(raw)
    # Stable marker tells the model which span is the candidate.
    doc=f"VERTICAL_{vertical} CANDIDATE {rawc} LOCAL {clean_text(local)} BEFORE {clean_text(before)} AFTER {clean_text(after)} NEIGHBOURS {clean_text(prev)[:500]}"
    value=parse_amount(raw,vertical)
    lenraw=max(len(raw),1)
    alltext=clean_text(local+' '+prev)
    keywords_pos=['за','до','бюджет','максимум','макс','предлагаю','могу предложить','готов','готова','заберу','куплю','отдадите','отдадите?','устроит','рассматрива','налич','на руках','у меня','сумм','цена','стоимость','рассчитыва','есть только','только есть','в пределах','не больше','всего','могу дать','могу купить','оплатить','потяну','влезаю']
    keywords_neg=['лет','года','год','месяц','день','час','км','квадрат','м²','см','мм','размер','рост','вес','этаж','номер','телефон','адрес','дата','июля','августа','сентября','октября','ноября','декабря','января','февраля','марта','апреля','мая','июня','доставка','скидка','доплата','обмен','пробег','гостей','штук','шт.','двер','комнат']
    pos=sum(k in alltext for k in keywords_pos)
    neg=sum(k in alltext for k in keywords_neg)
    numeric=[
        math.log1p(value) if np.isfinite(value) and value>=0 else 0,
        float(np.isfinite(value)), float(len(raw)), float(len(re.findall(r'\d',raw))),
        float(bool(re.search(r'[.,]',raw))), float(bool(re.search(r'тыс|тыщ|млн|мил|лям|руб|₽|р\b|к\b|тр|доллар|евро',raw,re.I))),
        float(c.get('kind')=='word'), float(i/max(len(ms)-1,1)), float(a/max(len(txt),1)),
        float(n_candidates), float(pos), float(neg), float(pos-neg),
        float(bool(re.search(r'\d\s*[-–—]\s*\d',local))),
        float(bool(re.search(r'\d{2}[:.]\d{2}',raw))),
    ]
    return doc, numeric

def build(df, training=False):
    docs=[]; nums=[]; rows=[]; y=[]; bychat=[]
    for idx, r in df.iterrows():
        ms, cs=extract(r.payload)
        # add direct annotation span when present in buyer text and candidate regex missed its boundary
        gold=target_endpoint(r.target) if training and 'target' in df and r.target!='NONE' else None
        if gold:
            gnorm=norm(gold)
            found=False
            for c in cs:
                if norm(c['raw'])==gnorm:
                    found=True
            if not found:
                # Exact source span lookup in original buyer messages.
                for mi,m in enumerate(ms):
                    if m.get('side',True):continue
                    t=m.get('text','')
                    pos=t.lower().find(gold.lower())
                    if pos>=0:
                        cs.append({'msg':mi,'start':pos,'end':pos+len(gold),'raw':t[pos:pos+len(gold)],'text':t,'kind':'gold'})
                        found=True
                        break
        chat_docs=[]
        for c in cs:
            doc,nu=candidate_features(ms,c,r.vertical,len(cs))
            docs.append(doc);nums.append(nu);rows.append((idx,r.chat_id,c['raw'],c['msg'],c['start'],c['end']))
            if training:
                ispos=(gold is not None and norm(c['raw'])==norm(gold))
                y.append(int(ispos))
        bychat.append((idx,r.chat_id, list(range(len(docs)-len(cs),len(docs)))))
    return docs,np.asarray(nums,dtype=float),rows,np.asarray(y,dtype=int) if training else None,bychat

print('Loading data...', flush=True)
train=pd.read_csv(BASE+'/train.csv',dtype={'chat_id':str})
val=pd.read_csv(BASE+'/val.csv',dtype={'chat_id':str})
test=pd.read_csv(BASE+'/test.csv',dtype={'chat_id':str})
tr_docs,tr_nums,tr_rows,y,tr_by=build(train,True)
va_docs,va_nums,va_rows,_,va_by=build(val,False)
print('Candidates',len(tr_docs),'positives',int(y.sum()),'val',len(va_docs),'positive ratio',float(y.mean()), flush=True)

# Text representation: word ngrams for intent and char ngrams for informal Russian amount spelling.
word=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=35000,sublinear_tf=True,strip_accents=None)
char=TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,max_features=35000,sublinear_tf=True,max_df=0.995)
print('vectorizing word', flush=True); Xw=word.fit_transform(tr_docs); print('vectorizing char', flush=True); Xc=char.fit_transform(tr_docs)
Xnum=csr_matrix(tr_nums)
X=hstack([Xw,Xc,Xnum],format='csr')
print('transforming val', flush=True); Xvw=word.transform(va_docs); Xvc=char.transform(va_docs); Xv=hstack([Xvw,Xvc,csr_matrix(va_nums)],format='csr')
print('Feature shape',X.shape, flush=True)
model=SGDClassifier(loss='log_loss', alpha=2e-5, max_iter=30, tol=1e-3, random_state=42, n_jobs=-1)
model.fit(X,y); print('trained', flush=True)
probs=model.predict_proba(Xv)[:,1]

# Exact-label baseline evaluation by selecting best-scored candidate in each conversation.
val_lookup={str(r.chat_id):str(r.target) for _,r in val.iterrows()}
records=[]
for idx,cid,inds in va_by:
    if not inds:
        pred='NONE'; score=0
    else:
        k=max(inds,key=lambda j:probs[j]); pred=va_rows[k][2];score=probs[k]
    records.append((cid,pred,score,val_lookup[cid]))
for threshold in [0.01,0.02,0.03,0.04,0.05,0.07,0.09,0.11,0.13,0.15,0.17,0.20,0.25,0.30,0.40,0.50]:
    pred=[]; true=[]
    for cid,p,s,t in records:
        pred.append(p if s>=threshold else 'NONE')
        true.append(target_endpoint(t) if t!='NONE' else 'NONE')
    acc=accuracy_score(true,pred)
    nontrue=np.array(true)!='NONE'; nonpred=np.array(pred)!='NONE'
    exact_non=sum((np.array(true)==np.array(pred)) & nontrue)/max(sum(nontrue),1)
    prec=sum((np.array(true)==np.array(pred)) & nonpred)/max(sum(nonpred),1)
    rec=exact_non
    f1=2*prec*rec/max(prec+rec,1e-12)
    print(f'THR {threshold:.2f} acc {acc:.4f} precision {prec:.4f} recall {rec:.4f} f1 {f1:.4f} pred_pos {sum(nonpred)}')

# Save model & artifacts for continued use by script process only (pickle bundle).
import pickle
with open(BASE+'/model_bundle.pkl','wb') as f: pickle.dump((word,char,model),f)
# output val diagnostic for threshold 0.5
th=0.09
out=[]
for cid,p,s,t in records:
    rawp=p
    if s<th:p='NONE'
    out.append((cid,p,rawp,s,t))
pd.DataFrame(out,columns=['chat_id','pred','best_candidate','score','target']).to_csv(BASE+'/val_predictions.csv',index=False)
# vertical accuracy at chosen threshold
lookupv={str(r.chat_id):r.vertical for _,r in val.iterrows()}
for v in val.vertical.unique():
    subset=[z for z in out if lookupv[z[0]]==v]
    print('VERT',v,'acc',round(accuracy_score([target_endpoint(z[4]) if z[4]!='NONE' else 'NONE' for z in subset],[z[1] for z in subset]),4),'n',len(subset), flush=True)


# ==========================================
# 5. ПРЕДСКАЗАНИЕ ДЛЯ TEST И СОЗДАНИЕ answer.csv
# ==========================================
print('Loading test data...', flush=True)
test = pd.read_csv(os.path.join(BASE, 'test.csv'), dtype={'chat_id': str}, keep_default_na=False)
te_docs, te_nums, te_rows, _, te_by = build(test, training=False)
print('Test candidates:', len(te_docs), 'dialogs:', len(test), flush=True)

# Трансформируем кандидатов батчами: это снижает пиковое потребление памяти.
te_probs = np.zeros(len(te_docs), dtype=np.float64)
PREDICT_BATCH_SIZE = 512
for start in range(0, len(te_docs), PREDICT_BATCH_SIZE):
    end = min(start + PREDICT_BATCH_SIZE, len(te_docs))
    X_chunk = hstack([
        word.transform(te_docs[start:end]),
        char.transform(te_docs[start:end]),
        csr_matrix(te_nums[start:end])
    ], format='csr')
    te_probs[start:end] = model.predict_proba(X_chunk)[:, 1]
    print(f'Predicted candidates: {end}/{len(te_docs)}', flush=True)

# Пороги подобраны по вертикалям на val.csv.
thresholds = {
    'Transport': 0.003,
    'Realty': 0.004,
    'Goods': 0.006,
    'Services': 0.010,
}

predictions = []
for idx, chat_id, candidate_indices in te_by:
    vertical = str(test.iloc[idx]['vertical'])
    if not candidate_indices:
        prediction = 'NONE'
    else:
        best_idx = max(candidate_indices, key=lambda j: te_probs[j])
        best_candidate = te_rows[best_idx][2]
        confidence = float(te_probs[best_idx])
        prediction = best_candidate if confidence >= thresholds.get(vertical, 0.004) else 'NONE'
    predictions.append((str(chat_id), prediction))

answer = pd.DataFrame(predictions, columns=['chat_id', 'target_price'])
answer['chat_id'] = answer['chat_id'].astype(str)
answer['target_price'] = answer['target_price'].fillna('NONE').astype(str)

# Проверки формата перед сохранением.
assert len(answer) == len(test), 'Число строк в answer.csv не совпадает с test.csv'
assert answer['chat_id'].is_unique, 'В answer.csv обнаружены повторяющиеся chat_id'
assert set(answer['chat_id']) == set(test['chat_id'].astype(str)), 'Набор chat_id отличается от test.csv'
assert answer['target_price'].notna().all(), 'Есть пустые предсказания'

output_path = os.path.join(BASE, 'answer.csv')
answer.to_csv(output_path, index=False, encoding='utf-8', quoting=csv.QUOTE_MINIMAL)
print('Saved:', output_path, flush=True)
print('Predicted prices:', int((answer['target_price'] != 'NONE').sum()), flush=True)
print('NONE:', int((answer['target_price'] == 'NONE').sum()), flush=True)
