# Dream, Dream-Coder и DiffuCoder: как они устроены и что из этого следует для нас

Это разбор трёх диффузионных моделей, которые проект использует рядом с LLaDA: **Dream-7B**,
**Dream-Coder-7B** (модель по умолчанию) и **DiffuCoder-7B**. Каждое утверждение опирается либо на код
разработчиков (фрагменты приведены с путём к файлу и коммитом), либо на их статью или карточку модели.
Где факт выведен, а не прочитан, это сказано прямо. В конце — что из всего этого следует для наших решений
и где в нашем коде это сделано.

**Главное в пяти пунктах.**

1. Все три модели — это **Qwen2.5, переделанная в диффузионную модель**. Архитектура та же до последнего
   слоя; поменялись только маска внимания (теперь полная, двунаправленная) и цель обучения. LLaDA, наоборот,
   обучена диффузией с нуля.
2. Из-за переделки модели **предсказывают токен i в позиции i−1** («сдвиг»), как исходная авторегрессионная
   модель. Это видно в каждом их тренере и в их генерации. Наш код сдвигает логиты так же, а эмбеддинги
   слотов ответа читает на одну позицию раньше.
3. Их код **не строит маску внимания сам**: маску нужного вида собирает вызывающий. Разные копии кода
   обращаются с маской по-разному; наш хук строит ту единственную форму, которую все копии понимают одинаково.
4. Токенизатор называет BOS (`<|beginoftext|>`), но **никогда его не ставит**; pad = EOS = `<|endoftext|>`;
   [MASK] = `<|mask|>` (151666). У DiffuCoder-Instruct есть ещё свой токен паддинга `<|dlm_pad|>` (151667).
5. Base-модели обучены на сыром тексте и коде; Instruct — на диалогах в формате ChatML, где **промпт никогда
   не маскируется**, а хвост ответа заполнен видимыми токенами конца/паддинга, которые модель учится
   предсказывать. Для эмбеддингов это различие важно: от него зависит, что «видит» модель на наших входах.

Связанные документы: [3. Модели и CircuitNet](3_models_and_circuitnet.md) (как выбирать и запускать модели),
[5. Проблемы и код](5_problems_and_code.md) (защита от тихих ошибок), `docs/REFERENCE.md` (раздел про
семейство Dream).

---

## 1. Кто, когда и из чего сделал эти модели

| модель | кто | откуда инициализирована | лицензия весов |
|---|---|---|---|
| Dream-v0-Base-7B / -Instruct-7B | HKU NLP (Гонконгский университет) и Huawei Noah's Ark Lab | Qwen2.5-7B | Apache 2.0 |
| Dream-Coder-v0-Base-7B / -Instruct-7B | те же группы (HKU + Huawei Noah's Ark) | Qwen2.5-Coder-7B | Apache 2.0 (лицензия репозитория) |
| DiffuCoder-7B-Base / -Instruct / -cpGRPO | Apple (с участием авторов из HKU: Shansan Gong, Lingpeng Kong) | Qwen2.5-Coder-7B | `apple-amlr` (исследовательская) |
| *для сравнения:* LLaDA-8B | Renmin University + Ant Group | **с нуля**, 2,3T токенов | MIT |

Откуда это известно:

- **Dream 7B** — статья Ye et al., 2025 (arXiv 2508.15487). Авторы — HKU и Huawei Noah's Ark Lab. По §5.2
  модель «инициализирована весами Qwen2.5», по §4.3 использует ту же конфигурацию, что Qwen2.5-7B.
- **Dream-Coder** — статья Xie et al., 2025 (arXiv 2509.01142). §2.2: модель основана на Qwen2.5-Coder 7B,
  а для переделки «we adopt the shift operation strategy to adapt the autoregressive model architecture».
- **DiffuCoder** — статья Gong et al., 2025 (arXiv 2506.20639). §3: «We adapt our model from Qwen-2.5-Coder
  … as the base model». В карточке модели указано дерево: Qwen2.5-7B → Qwen2.5-Coder-7B → DiffuCoder-7B-Base
  → DiffuCoder-7B-Instruct.

Общий предок у всех трёх — Qwen2.5. Qwen2.5-Coder-7B — это Qwen2.5-7B, дообученная на 5,5T токенов кода
(карточка Qwen2.5-Coder-7B-Instruct: «we scale up the training tokens into 5.5 trillion»). Поэтому
наша пара «Dream-Coder ↔ Qwen2.5-Coder-7B» — это одна и та же сеть **до** и **после** диффузионного
дообучения. Для LLaDA ↔ LLaMA-3 такого нет: это две разные сети на разных данных.

---

## 2. Архитектура: это Qwen2.5-7B, изменена только маска

### 2.1. Размеры

Из `config.json` DiffuCoder-7B-Instruct (Hugging Face, коммит `0598629`):

```json
"hidden_size": 3584, "intermediate_size": 18944,
"num_hidden_layers": 28, "num_attention_heads": 28, "num_key_value_heads": 4,
"rope_theta": 1000000.0, "rms_norm_eps": 1e-06, "vocab_size": 152064,
"tie_word_embeddings": false, "mask_token_id": 151666, "model_type": "Dream"
```

Это ровно Qwen2.5-7B: 28 блоков, 28 голов запросов и 4 головы ключей/значений (GQA, на каждую KV-голову
приходится 7 голов Q), размер головы 3584 / 28 = 128, RoPE с θ = 10⁶, RMSNorm, SwiGLU-MLP, смещения (bias)
в Q/K/V. Карточка Qwen2.5-Coder перечисляет то же: «RoPE, SwiGLU, RMSNorm, and Attention QKV bias»,
«28 for Q and 4 for KV».

### 2.2. Код слоя внимания

Код модели лежит рядом с весами (`trust_remote_code`), файл `modeling_dream.py`. Ниже — копия из проекта
dllm, она же лежит у нас в `tests/fixtures/dream_code/modeling_dream.py` (Apache 2.0, авторы — «The Dream
team, HKUNLP Group and the HuggingFace Inc. team»). Проекции — как в Qwen2:

```python
# modeling_dream.py, class DreamAttention.__init__
self.is_causal = False
...
self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
```

Отличие от Qwen2 одно: внимание **не причинное**, и это зашито в коде.

```python
# modeling_dream.py, class DreamSdpaAttention.forward
# is_causal = True if causal_mask is None and q_len > 1 else False
attn_output = torch.nn.functional.scaled_dot_product_attention(
    query_states, key_states, value_states,
    attn_mask=attention_mask if isinstance(attention_mask, torch.Tensor) else None,
    dropout_p=self.attention_dropout if self.training else 0.0,
    is_causal=False, # hard coded
)
```

Строка с `is_causal = True …` закомментирована: так выглядела причинная Qwen2, и её выключили.
Ни треугольной маски, ни флага причинности нигде не осталось. Если маска не передана, каждый токен видит
каждый.

Второе, что легко пропустить: **реализация внимания выбрана жёстко**, настройка `attn_implementation`
ни на что не влияет.

```python
# modeling_dream.py, class DreamDecoderLayer.__init__
# self.self_attn = Dream_ATTENTION_CLASSES[config._attn_implementation](config, layer_idx)
self.self_attn = DreamSdpaAttention(config, layer_idx)
```

Тот же код стоит в версии на Hugging Face (проверено по `apple/DiffuCoder-7B-Base/raw/main/modeling_dream.py`).
«Ручная» формула внимания (класс `DreamAttention`) срабатывает в одном случае — когда запрошены веса
внимания, `output_attentions=True`. Тогда SDPA-класс уходит в родительский метод, а там маска
**прибавляется** к оценкам:

```python
# modeling_dream.py, class DreamAttention.forward (ручной путь)
attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
if attention_mask is not None:  # no matter the length, we just slice it
    causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
    attn_weights = attn_weights + causal_mask
```

Булева маска, прибавленная так, превращается в 0/1 и ничего не скрывает. Мы никогда не запрашиваем веса
внимания, но это стоит закрыть явной проверкой (раздел 11).

### 2.3. Выход модели

```python
# modeling_dream.py, class DreamModel
self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
...
logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :])   # num_logits_to_keep: int = 0
...
return MaskedLMOutput(loss=loss, logits=logits, hidden_states=outputs.hidden_states, ...)
```

Логиты — это ровно `lm_head(финальные скрытые)`, без масштабирования; при `num_logits_to_keep = 0` срез
`[-0:]` берёт все позиции. На этом держится наш «loss по кусочкам» (`objective.loss_chunk_tokens`).
Словарь выхода — 152 064 строки, а токенов в токенизаторе меньше (последний id — 151 667, `<|dlm_pad|>` у DiffuCoder-Instruct): это запас до кратного
размера. Голова и эмбеддинги входа **не связаны** (`tie_word_embeddings: false`).

`hidden_states` в выходе устроены как у Qwen2: последний элемент взят **после** финальной RMSNorm
(`hidden_states = self.norm(hidden_states)` и только потом `all_hidden_states += (hidden_states,)`),
остальные — до неё. Мы снимаем скрытые состояния хуками на выходах блоков, поэтому у нас все слои — до
финальной нормы, одинаково для всех семейств.

### 2.4. Сравнение с LLaDA

| | LLaDA-8B | семейство Dream |
|---|---|---|
| происхождение | диффузия с нуля | Qwen2.5 + диффузионное дообучение |
| внимание | двунаправленное с самого начала | было причинным, стало полным |
| позиция предсказания | токен i в позиции i | токен i в позиции i−1 (сдвиг, раздел 3) |
| [MASK] | 126336 | 151666 `<\|mask\|>` |
| BOS | ставится | назван, но не используется |
| KV-кэш в коде | нет | есть (наследие Qwen2) |

---

## 3. Как авторегрессионную модель превращают в диффузионную

Все три модели сделаны одним приёмом. Его описали Gong et al. в работе про **DiffuLLaMA** («Scaling
Diffusion Language Models via Adaptation from Autoregressive Models», ICLR 2025, arXiv 2410.17891). Приём
состоит из двух частей: снять причинную маску и сохранить сдвиг.

### 3.1. Снятие причинной маски (annealing)

Авторегрессионная модель обучена смотреть только назад. Если сразу открыть полное внимание, её
представления «ломаются». DiffuLLaMA открывает маску постепенно: на шаге k к причинному треугольнику
случайно добавляется доля `k / anneal_steps` верхнего треугольника. Код из репозитория DiffuLLaMA
(`HKUNLP/DiffuLLaMA`, коммит `c17e897`):

```python
# LLaMA-Factory/src/llamafactory/train/ddm/trainer.py
attn_mask_ratio = min(1.0, (self.state.global_step + 1) / self.diff_args.anneal_steps)

# model.py
def get_anneal_attn_mask(seq_len, bsz, dtype, device, attn_mask_ratio):
    mask = torch.full((seq_len, seq_len), 0, device=device)
    mask_cond = torch.arange(mask.size(-1), device=device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 1)   # причинный треугольник
    causal_mask = mask.to(dtype)
    random_mask = torch.bernoulli(torch.full((seq_len, seq_len), 0.0, device=device) + attn_mask_ratio)
    anneal_mask = torch.logical_or(causal_mask, random_mask)                    # + случайная доля будущего
```

По умолчанию `anneal_steps = 10000` (`finetuning_args.py`). После этого маска полная, и в выпущенных
моделях от неё ничего не осталось.

- **DiffuCoder** обучен «adaptation approach in DiffuLLaMA» (README `apple/ml-diffucoder`).
- **Dream 7B** в статье отжиг не описывает. На рисунке 4 упомянут «transition from causal attention to
  full attention», который даёт высокий loss в начале обучения. Как именно сделан переход, не сказано.
- **Dream-Coder** ссылается на «shift operation strategy» из работ Gong et al. и Ye et al.; про маску
  подробностей нет.

Для нас важен результат, а не путь: во всех трёх выпущенных моделях внимание полное (раздел 2.2).

### 3.2. Сдвиг: модель предсказывает токен i в позиции i−1

В авторегрессионной модели скрытое состояние в позиции i учится предсказывать токен i+1. Диффузионная
модель «по учебнику» (LLaDA) предсказывает замаскированный токен **в его собственной позиции**. При
переделке это соответствие оставили как было, чтобы не переучивать выходной слой. Dream, статья, подпись к
рис. 2: «Dream predicts all the masked tokens in a shifted manner».

Наглядно, строка `assign y = a & b ;`, замаскирован `a`:

```
позиция:            0        1    2    3        4    5
вход:               assign   y    =    [MASK]   &    b
LLaDA угадывает a:                     ↑ логиты позиции 3
Dream угадывает a:                ↑ логиты позиции 2 (того, что стоит перед маской)
```

Этот сдвиг виден в коде **каждого** их тренера и генератора. Ниже четыре независимых места.

**(а) SFT-тренер Dream** (`HKUNLP/Dream`, `src/trainer/fsdp_sft_trainer.py`, коммит `31f94a6`; тот же код
в тренере Dream-Coder `DreamLM/Dream-Coder`, `instruct/src/trainer/fsdp_sft_trainer.py`, коммит `79d4387`):

```python
logits = output.logits
shift_logits = torch.cat(
    [logits[:, 0:1], logits[:, :-1]], dim=1
).contiguous()
shift_labels = labels.contiguous()
```

Логиты сдвигаются вправо на одну позицию: логиты i−1 ставятся напротив метки i. Позиция 0 получает копию
своих же логитов и смысла не несёт.

**(б) Генерация** (`generation_utils.py`, тот, что лежит рядом с весами; копия в dllm и у нас в
`tests/fixtures/dream_code`):

```python
logits = self(x, attention_mask, tok_idx).logits
logits = torch.cat([logits[:,:1], logits[:, :-1]], dim=1)
```

**(в) Тренер DiffuLLaMA** (откуда приём взят):

```python
if self.diff_args.shift:
    #### shift loss
    logits = logits[:,:-1]
    loss_mask = loss_mask[:,1:]
    x = x[:,1:]
```

Здесь та же идея записана срезами: позиция 0 просто выброшена из целей.

**(г) Coupled-GRPO DiffuCoder** (`apple/ml-diffucoder`, `src/open_r1/coupled_grpo.py`, коммит `9f34510`):

```python
def get_logits(self, model, batch):
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        logits = model(batch).logits
        # since bos always unmask, the first logits will not be used
        # logits = torch.cat([logits[:,:1], logits[:, :-1]], dim=1)
    return logits[:, :-1]
...
completion_logits = logits[:, -logits_to_keep:, :]   # логиты i-1 напротив токенов ответа i
```

Четыре разные кодовые базы, двое разных авторских коллективов — и везде один и тот же сдвиг. Поэтому мы
считаем его свойством весов, а не деталью одного скрипта. Кроме того, наш `doctor --model` проверяет сдвиг
**измерением** на настоящих весах: маскирует один токен и смотрит, где модель его лучше угадывает — в i или
в i−1 (проверка `position`).

---

## 4. Данные и стадии обучения

### 4.1. Dream 7B (общая модель)

| стадия | данные | сколько | детали |
|---|---|---|---|
| адаптация (Base) | Dolma v1.7 (текст), OpenCoder (код), DCLM-Baseline (текст, математика) | 580B токенов (§4.3; в табл. 1 — 0,6T) | только открытые данные |
| SFT (Instruct) | Tulu 3 + SmolLM 2 | 1,8M пар | 3 эпохи; шум **только на ответе** (§4.3) |

README Dream: «the context length (input+output) of Dream currently is 2048».

### 4.2. Dream-Coder 7B

| стадия | данные | сколько | детали |
|---|---|---|---|
| адаптация (Base) | OpenCoder, Stack-Edu, Dolmino, DCLM-Baseline; текст : код : математика = 2 : 7 : 1 | 322B токенов (статья, §3.2) | веса по источникам — `base/README.md` в репозитории |
| SFT | Ling-Coder-SFT, отфильтрованный | ~5M примеров (§4.1) | `max_length=4000`, 7 эпох, lr 5e-6, батч 576, CART-взвешивание, случайное усечение ответов (`run_sft.sh`) |
| RL | KodCode-V1, DeepCoder-Preview, Guru-RL-92k | 17K задач с юнит-тестами (§4.2) | GRPO без KL, асимметричное отсечение 0,2/0,28, «coupled sampling» |

Смесь адаптационных данных из `base/README.md` репозитория Dream-Coder:

```
dclm_filtered: 0.17   wikibook: 0.02   finemath: 0.05   openmathinstruct: 0.025   tinygsm: 0.025
tulu: 0.005   natural_reasoning: 0.005   open_coder_anneal: 0.15   stack_v2_smol: 0.4   stack_edu_py: 0.15
```

Важное для нас: в адаптации **Verilog отдельно не выделен**. Он попадает только через Stack v2 и
OpenCoder, где представлены многие языки.

Реальные параметры SFT Dream-Coder (`instruct/examples/training/run_sft.sh`):

```bash
CKPT_PATH="Dream-org/Dream-Coder-v0-Base-7B"
REWEIGHT="cart"
LR=5e-6
...
    data.max_length=4000 \
    data.truncation=right \
    data.train_batch_size=576 \
    data.perbatch_cutoff=True \
    data.perbatch_cutoff_type=random_with_input_pad \
    model.enable_gradient_checkpointing=True \
    trainer.total_epochs=7 \
```

### 4.3. DiffuCoder 7B

Статья, §3 и приложение:

| стадия | данные | сколько | детали |
|---|---|---|---|
| 1. адаптация | RefineCode + Stack v2 (корпус на 400B токенов) | остановлено на 65B токенов | контекст 4096; lr 2e-5, прогрев 20 000 шагов; 1% примеров обрезан до случайной длины. «training with 700B tokens in Stage 1 led to worse performance than using only 65B tokens» |
| 2. mid-training | 16B токенов «annealing»-кода OpenCoder | 4 эпохи = 65B токенов | lr 1e-5 |
| 3. SFT (Instruct) | OpenCoder SFT | 436K примеров | 1 эпоха с «conditional mask» + 4 эпохи с фиксированной длиной 2048 и **новым токеном паддинга** |
| 4. cpGRPO | AceCode-87K, «hard» часть | 21K задач | lr 1e-6, 1 эпоха, длина ответа до 256, t ∈ [0,2; 0,8] |

Обучение шло на 8–10 узлах по 8 H100 (§3). Про паддинг в карточке DiffuCoder-7B-Instruct сказано: «with a
newly introduced pad token, we train this model with fixed length», «conditionally on OpenCoder-SFT data for
5 epochs».

### 4.4. Что это значит для нас

- Все три модели **видели много кода, но мало Verilog**, и ни одна не обучалась на парах «RTL → описание».
  Для нас это аргумент за дообучение на DeepRTL, а не против него.
- Длины контекстов: Dream 7B — 2048; DiffuCoder — 4096 на адаптации и 2048 на SFT; Dream-Coder — 4000 на SFT.
  Наш `data.max_length = 2048` и куски по 1024 токена при эмбеддинге укладываются во все три.
- Base-модели Dream-Coder и DiffuCoder — две **независимые** переделки одной Qwen2.5-Coder-7B на разных
  данных (322B против 130B токенов) разными группами. Если обе дают одинаковый эффект против одного
  партнёра, его вызывает диффузионная цель обучения, а не рецепт одной лаборатории.

---

## 5. Цель обучения

### 5.1. Общая формула (как у LLaDA)

Все эти модели — **маскированная (поглощающая) дискретная диффузия**. Берём чистую последовательность x₀,
выбираем t ~ U(0, 1), каждый токен независимо заменяем на [MASK] с вероятностью t, получаем xₜ. Модель
предсказывает исходные токены на замаскированных местах. LLaDA, ур. (3):

```
L(θ) = − E_{t, x₀, xₜ} [ (1/t) · Σᵢ 1[xₜⁱ = M] · log p_θ(x₀ⁱ | xₜ) ]
```

Вес 1/t делает эту величину верхней границей на −log p_θ(x₀) (ELBO). Dream (§3.2) и DiffuCoder (§2.1,
ур. 1) пишут ту же формулу. Разница — в деталях: кто что взвешивает и на что делит.

### 5.2. Как это реализовано у Dream и Dream-Coder (код)

Зашумление (`src/diffllm/gen_utils.py`):

```python
def q_sample(input_ids, maskable_mask, mask_token_id, min=0.0, max=1.0, eos_token_id=None, t=None, t_mask=None):
    x_0 = input_ids
    if t_mask is None:
        if t is None:
            t = torch.rand((x_0.shape[0],), dtype=torch.float, device=input_ids.device)
            t = min + (max - min) * t
        u = torch.rand_like(x_0, dtype=torch.float)  # t/T prob to mask
        t_mask = (u < t[:, None]) & maskable_mask
    x_t = x_0.masked_fill(t_mask, mask_token_id)
```

Loss (`src/trainer/fsdp_sft_trainer.py`, сокращено):

```python
loss = loss_fct(shift_logits, shift_labels)               # CE в каждой позиции
loss = loss.masked_fill(~loss_mask, 0)                     # оставить только замаскированные
if self.config.diffusion.time_reweighting == "original":
    weight = 1 / t[:, None].float().expand(labels.size())
elif self.config.diffusion.time_reweighting == "cart":
    ...                                                    # вес по контексту, см. ниже
loss = loss * weight.reshape(-1)
valid_token_this_rank = torch.sum(loss_mask)               # число замаскированных токенов
loss = torch.sum(loss) / valid_token_this_rank
```

Три детали, которые отличают их от LLaDA и от нас:

1. **t берётся из U(0, 1) без нижней границы.** При t около 0 вес 1/t огромный, но масок тогда почти нет.
2. **Деление на число замаскированных токенов во всём микробатче**, а не на длину строки. Для одной строки
   с l ≈ tL масками получается (1/l)·Σ CE/t ≈ Σ CE / (t²L). Шумные шаги (малые t) весят ещё больше, а строки
   батча смешиваются в одну сумму.
3. **В реальных запусках вместо 1/t — CART.** И пример SFT Dream (`examples/run_sft_tulu3.sh`:
   `diffusion.time_reweighting=cart`), и SFT Dream-Coder (`REWEIGHT="cart"`) используют контекстное
   взвешивание.

### 5.3. CART: вес по контексту

Dream, §4.2, ур. (4–5): вес замаскированного токена n зависит от того, сколько **незамаскированных**
токенов рядом:

```
w(t, xₜ, n) = ½ · Σᵢ 1[xₜⁱ ≠ MASK] · Geo(p, |n − i| − 1)
```

Код:

```python
def context_adaptive_reweight(seq_len, distribution="symmetric-geometric", **kwargs):
    ...
    def geometric_distribution(k, cart_p=0.8, **kwargs):
        res = (math.log(cart_p) + (k.abs() - 1) * math.log(1 - cart_p)).exp() * 0.5
        res.masked_fill_(k == 0, 0)  # ignore distance=0
        return res
...
weight = (non_mask.type_as(_weight_matrix).matmul(_weight_matrix).masked_fill(non_mask, 0))
```

Смысл: токен, окружённый известными соседями, легче угадать, и его ошибка весит больше; токен посреди
сплошной маски весит меньше. Статья Dream-Coder (§3.1) описывает это так: «assigns higher noise rates to
harder-to-predict tokens». CART — уже **не** ELBO, а эвристика для качества генерации.

### 5.4. DiffuCoder: 1/t и coupled-GRPO

На адаптации и SFT DiffuCoder пишет обычную формулу с 1/t (§2.1, ур. 1; обучение на коде DiffuLLaMA).
На RL-стадии (coupled-GRPO) каждую последовательность прогоняют три раза: всё замаскировано; маска с долей t;
**дополняющая** маска. Каждый токен ответа оказывается замаскированным ровно в одном из двух частичных
проходов. Код:

```python
# src/open_r1/coupled_grpo.py, forward_process
mask_ratio = random.uniform(0.2, 0.8)
...
is_mask = ~prompt_index                                              # 1. весь ответ замаскирован
is_mask = ~prompt_index & (random_matrix < t_p.unsqueeze(1))         # 2. маска с долей t
is_mask = ~prompt_index & (random_matrix > t_p.unsqueeze(1))         # 3. дополняющая маска
return noisy_batch, [1, 1/mask_ratio, 1/(1-mask_ratio)], completion_mask
```

Веса 1, 1/t, 1/(1−t) — это то, что у нас называется `objective.complementary_masks` (по умолчанию выключено).
Статья, §5: «every token is unmasked in exactly one of the two forward passes».

### 5.5. Наша цель обучения и почему она такая

```python
# mlops/encoders/diffusion_rtl/objective.py, compute_loss
noisy, masked, weight = corrupt(batch, ocfg, mask_id, generator)
...
L = maskable.sum(1).clamp(min=1).float()
per_row = torch.zeros(ids.shape[0], device=ids.device).index_add_(0, row, ce * weight[masked])
loss = (per_row / L).mean()
```

По умолчанию `objective.masking = "exact"`: в строке маскируется ровно l = ⌈tL⌉ из L целевых токенов,
вес L/l. После деления на L строка даёт (1/l)·Σ CE — **средний CE по замаскированным токенам строки**,
а батч — среднее по строкам. Это та же оценка ELBO, что у LLaDA, с меньшей дисперсией (LLaDA, ур. 6).
t берётся из [ε, 1] при ε = 10⁻³, стратифицированно по батчу.

Почему мы не копируем рецепт Dream: наша задача — **сравнить** модели, а не выжать из каждой лучшую
генерацию. Одна и та же цель (оценка ELBO) для LLaDA, Dream, Dream-Coder и DiffuCoder убирает из
сравнения ещё одну переменную. CART и деление на число масок по батчу улучшают генерацию, но меняют то,
что именно оптимизируется. Это осознанный выбор, и его стоит назвать в статье.

---

## 6. Токены, токенизатор и формат входа

### 6.1. Специальные токены

| id | токен | роль у Dream / Dream-Coder / DiffuCoder | откуда известно |
|---|---|---|---|
| 151643 | `<\|endoftext\|>` | EOS **и** pad | `special_tokens_map.json`, `config.json` (`eos_token_id = pad_token_id = 151643`) |
| 151644 / 151645 | `<\|im_start\|>` / `<\|im_end\|>` | разметка ChatML в Instruct | `added_tokens.json` |
| 151659–151664 | `<\|fim_prefix\|>` … `<\|repo_name\|>`, `<\|file_sep\|>` | наследие Qwen2.5-Coder (FIM, репозитории) | `added_tokens.json` |
| 151665 | `<\|beginoftext\|>` | **назван BOS, не используется** | `special_tokens_map.json`, `tokenizer_config.json: add_bos_token: false` |
| 151666 | `<\|mask\|>` | [MASK] | `config.json: mask_token_id`, `special_tokens_map.json` |
| 151667 | `<\|dlm_pad\|>` | паддинг SFT **только у DiffuCoder-Instruct** | `added_tokens.json` DiffuCoder-7B-Instruct |

`added_tokens.json` DiffuCoder-7B-Instruct (коммит `0598629`) — фрагмент:

```json
"<|beginoftext|>": 151665,
"<|dlm_pad|>": 151667,
"<|endoftext|>": 151643,
"<|im_end|>": 151645,
"<|im_start|>": 151644,
"<|mask|>": 151666,
```

`tokenizer_config.json` DiffuCoder-7B-Base (коммит `57fd279`):

```
"bos_token": "<|beginoftext|>", "eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>",
"mask_token": "<|mask|>", "add_bos_token": false, "tokenizer_class": "DreamTokenizer",
"model_max_length": 131072
```

У копии Dream-Coder-v0-Instruct-7B (опубликована третьим лицом, репозиторий `smoorsmith/Dream-coder-test`)
те же значения токенизатора. А в `config.json` там `bos_token_id: 151665` и `use_cache: true`, тогда как у
DiffuCoder `bos_token_id: 151643` и `use_cache: false`. Значение `bos_token_id` в конфиге модели ни на что
не влияет: BOS не ставится (6.2), а наш код его убирает (раздел 11).

### 6.2. BOS: назван, но не ставится

Класс токенизатора — копия Qwen2Tokenizer с тем же регулярным выражением пред-токенизации. Описание
параметра прямо говорит, что BOS ему не нужен (`tokenization_dream.py` из репозитория Dream-Coder,
`instruct/src/inference/fast_dllm/`):

```python
class DreamTokenizer(PreTrainedTokenizer):
    """
    ...
        bos_token (`str`, *optional*):
            The beginning of sequence token. Not applicable for this tokenizer.
    """
    def __init__(self, vocab_file, merges_file, errors="replace", unk_token="<|endoftext|>",
                 bos_token=None, eos_token="<|endoftext|>", pad_token="<|endoftext|>", ...):
```

`build_inputs_with_special_tokens` не переопределён, значит `tokenizer(text)` **ничего не добавляет** —
ни BOS, ни EOS. Это подтверждают все примеры авторов:

- README DiffuCoder для Base-модели: `inputs = tokenizer(prompt, return_tensors="pt")` — сырой код, без BOS.
- SFT Dream и Dream-Coder: `tokenizer(prompt_chat_str, return_tensors="pt", add_special_tokens=False)`.
- Шаблон чата (ChatML) начинается с `<|im_start|>system`, а не с BOS.

Вывод: в SFT и во всех примерах авторов в позиции 0 стоит `<|im_start|>` или первый токен текста. Как
упакованы данные адаптации, статьи не описывают, но токенизатор BOS не добавляет, и в описаниях данных он не
упоминается. Подставь мы `<|beginoftext|>`, модель начинала бы каждую последовательность с токена, которого,
по всем признакам, не видела на этом месте (раздел 11). Это вывод, а не прочитанный факт, поэтому `doctor bos`
проверяет его измерением.

### 6.3. Шаблоны чата и что ожидает каждая модель

**Base-модели** (Dream-7B-Base, Dream-Coder-7B-Base, DiffuCoder-7B-Base): обучены на сыром тексте и коде,
шаблон им не нужен. Пример DiffuCoder: на вход идёт заголовок функции с докстрингом, модель дописывает тело.

**Instruct-модели**: ChatML, как у Qwen2.5. По описанию `chat_template.jinja` DiffuCoder-7B-Base (тот же
шаблон и у Instruct, статья, прил.: «We used the same chat template as Qwen2.5-Coder»), схематично:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
{запрос}<|im_end|>
<|im_start|>assistant
```

Системное сообщение по умолчанию — «You are a helpful assistant.». У копии Dream-Coder-Instruct оно такое
же, а приглашение ассистента — `'<|im_start|>assistant\n'`. У Qwen2.5-Coder-Instruct в примере карточки
система — «You are Qwen, created by Alibaba Cloud. You are a helpful assistant.». Значит, **одинаковый
запрос к паре Instruct даёт разный текст на входе**. Проверка `pair` в `doctor` это показывает.

**Чем заканчивается ответ** — у Instruct-моделей это разное:

| модель | конец ответа при обучении | хвост до фиксированной длины | откуда |
|---|---|---|---|
| Dream-Instruct, Dream-Coder-Instruct | `ответ + <\|endoftext\|>` (без `<\|im_end\|>`) | `<\|endoftext\|>`, видимые и являются целью | `sft_dataset.py`: `response_chat_str = response + tokenizer.eos_token` |
| DiffuCoder-Instruct | `ответ<\|im_end\|>` (шаблон Qwen) | `<\|dlm_pad\|>` до длины 2048 | карточка: вывод заканчивается `<\|im_end\|>`, обрезка по `<\|dlm_pad\|>` |
| Qwen2.5-Coder-Instruct | `ответ<\|im_end\|>` | — (причинная модель) | шаблон ChatML |

Пример из README DiffuCoder для cpGRPO: вывод заканчивается на ```` ```<|im_end|> ````, а код делает
`generations[0].split('<|dlm_pad|>')[0]`.

### 6.4. Как SFT Dream собирает строку: паддинг видимый и является целью

Это главное отличие их обучения от нашего, поэтому код полностью (`src/trainer/sft_dataset.py`):

```python
prompt_chat_str = tokenizer.apply_chat_template(prompt_chat, add_generation_prompt=True, tokenize=False)
response_chat_str = response + tokenizer.eos_token
prompt_ids_output = tokenizer(prompt_chat_str, return_tensors="pt", add_special_tokens=False)
response_ids_output = tokenizer(response_chat_str, return_tensors="pt", add_special_tokens=False)
...
if sequence_length < max_length:
    padded_input_ids = torch.ones(size=(max_length - sequence_length,), dtype=input_ids.dtype) * pad_token_id
    padded_attention_mask = torch.ones(  # NOTE: we use 1 here
        size=(max_length - sequence_length,), dtype=attention_mask.dtype)
...
position_ids = compute_position_id_with_mask(attention_mask)
loss_mask = attention_mask.clone()
if prompt_length > 1:
    # mask out prompt for SFT.
    loss_mask[: min(prompt_length, loss_mask.size(0))] = 0
```

Получается так (P — промпт, R — ответ, E — `<|endoftext|>`):

```
токены:          P P P P R R R E E E E E
attention_mask:  1 1 1 1 1 1 1 1 1 1 1 1     ← паддинг видим ("we use 1 here")
loss_mask:       0 0 0 0 1 1 1 1 1 1 1 1     ← и паддинг, и EOS — цели
```

В реальных запусках (`perbatch_cutoff_type=random_with_input_pad`) коллатор ещё перестраивает батч:
промпты выравниваются паддингом **слева** (он скрыт, `attention_mask = 0`), а ответы обрезаются до длины
ответа случайно выбранного примера батча:

```python
# fsdp_sft_trainer.py, _apply_perbatch_cutoff, "random_with_input_pad"
response_mask = (loss_mask == 1) & (input_ids != self.pad_eos_token_id)
...
kept_response_len = np.random.choice(response_lens.cpu())
...
new_attention_mask[i, : pad_lens[i]] = 0                     # левый паддинг промпта скрыт
new_loss_mask[i, : pad_lens[i] + prompt_lens[i]] = 0         # промпт и его паддинг — не цели
...
position_ids = compute_position_id_with_mask(new_attention_mask)
```

Так модель учится сама решать, где закончить ответ: заполнять хвост токенами EOS. Статья Dream-Coder
(§4.1) называет это «random truncation» и добавляет при генерации штраф на логиты [PAD]. LLaDA делает то же
самое (статья, прил. B.1): «the padding |EOS| tokens are treated as part of the response, i.e., masked and
included in the training objective».

---

## 7. Маска внимания и позиции

### 7.1. Что делают их собственные тренер и генератор

**Обучение** — маску строит тренер, а не модель:

```python
# fsdp_sft_trainer.py
# 2d -> 4d conversion for attention_mask
attention_mask = torch.logical_and(
    attention_mask.unsqueeze(1).unsqueeze(-2),
    attention_mask.unsqueeze(1).unsqueeze(-1),
)
output = self.fsdp_model(input_ids=masked_input_ids, attention_mask=attention_mask,
                         position_ids=position_ids, use_cache=False)
```

**Генерация** — то же, и позиции считаются по настоящим токенам:

```python
# generation_utils.py, _sample
x = F.pad(input_ids, (0, max_length - input_ids.shape[1]), value=mask_token_id)
if attention_mask is not None and torch.any(attention_mask == 0.0):
    # we do not mask the [MASK] tokens so value = 1.0
    attention_mask = F.pad(attention_mask, (0, max_length - attention_mask.shape[1]), value=1.0)
    tok_idx = attention_mask.long().cumsum(-1) - 1
    tok_idx.masked_fill_(attention_mask == 0, 1)
    attention_mask = torch.logical_and(
        attention_mask.unsqueeze(1).unsqueeze(-2),
        attention_mask.unsqueeze(1).unsqueeze(-1),
    )
else:
    tok_idx = None
    attention_mask = "full"
```

Картинка для батча из двух промптов разной длины (`·` — левый паддинг, M — [MASK]):

```
строка 1:  · · P P P M M M      маска [i, j] = видим(i) И видим(j)
строка 2:  P P P P P M M M      позиции: cumsum − 1 по видимым → у строки 1 первый P получает позицию 0
```

### 7.2. Что делает сама модель с маской — зависит от копии кода

На Hugging Face (`modeling_dream.py` DiffuCoder; проверено) `DreamModel.forward` **ничего не делает** с
маской и передаёт её в слои как есть. Внутри слоя SDPA берёт её, только если это тензор (2.2). Копия кода
в dllm добавляет преобразование:

```python
# dllm: modeling_dream.py, DreamModel.forward
if isinstance(attention_mask, str) and attention_mask == "full" or attention_mask is None:
    pass
elif isinstance(attention_mask, torch.Tensor):
    if not torch.any(attention_mask == 0.0):
        attention_mask = 'full'
    elif attention_mask.dim() == 2:
        attention_mask = torch.logical_and(
            attention_mask.unsqueeze(1).unsqueeze(-2),
            attention_mask.unsqueeze(1).unsqueeze(-1),
        )
        attention_mask = attention_mask.to(torch.bool)
    elif attention_mask.dim() in (3, 4):
        if attention_mask.dtype != torch.bool:
            attention_mask = attention_mask.to(torch.bool)
```

Что получается при разных входах:

| что передать | код на HF | код dllm | итог |
|---|---|---|---|
| `[B, T]` 0/1, как для LLaMA | в SDPA уходит маска не той формы: ошибка или неверная трансляция | правильно | зависит от того, чей код скачан |
| 4D аддитивная float (0 / −inf, как делает `transformers` для причинных моделей) | правильно | **инвертируется**: 0 → False = «скрыто» | модель видит только паддинг |
| 4D bool (True = видно) | правильно | правильно | **это и передаёт наш хук** |

Мы не знаем заранее, какая копия кода придёт с весами: `modeling_dream.py` у Dream-Coder-Instruct весит
37,6 кБ, у DiffuCoder-Instruct — 36,8 кБ, то есть файлы различаются. Поэтому мы передаём форму, которую
обе копии понимают одинаково, и проверяем результат на скачанном коде при каждой загрузке.

### 7.3. KV-кэш

Код унаследовал кэш от Qwen2. Если `use_cache=True`, слой дописывает свои ключи в кэш:

```python
if past_key_value is not None:
    key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
```

Опасный случай: кэш включён, а при обратном проходе слой пересчитывается (activation checkpointing). Тогда
пересчитанный слой увидел бы свои ключи дважды. Код на HF сам защищается от этого при штатном
gradient checkpointing:

```python
if self.gradient_checkpointing and self.training:
    if use_cache:
        logger.warning_once("`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`...")
        use_cache = False
```

Их тренер и вовсе передаёт `use_cache=False` явно. Наш код выключает кэш при загрузке и останавливается,
если он включён (раздел 11). Защита двойная, поэтому реальный риск меньше, чем я описывал раньше: для
этого нужно было бы обойти обе проверки.

---

## 8. Как распределено внимание

Вопрос «как модель распределяет внимание» имеет две стороны: что разрешено архитектурой и что модель
делает на самом деле.

**Что разрешено.** Каждый токен видит каждый (полная маска, 2.2), во всех 28 слоях. На 28 голов запросов
приходится 4 общих головы ключей/значений: каждая KV-голова обслуживает 7 голов Q. Позиции задаёт RoPE с
θ = 10⁶ — как у Qwen2.5, рассчитано на длинный контекст (у DiffuCoder `max_position_embeddings = 131072`,
хотя обучались они на 2048–4096 токенах). Скользящего окна нет (`sliding_window: null`).

**Что делает модель — то, что измерено авторами:**

- **Левое-правое смещение остаётся.** DiffuCoder (§4) вводит меру «AR-ness»: как часто модель при
  генерации раскрывает самый левый ещё замаскированный токен. Вывод: «dLLMs still exhibit a left-to-right
  bias due to the nature of text, but they can also break this strict order» (README). На коде глобальная
  AR-ness ниже и разброс больше, чем на математике (§4.2): «code generation has a lower mean and higher
  variance in global AR-ness».
- **Температура меняет порядок.** «a higher temperature also substantially lowers AR-ness» (§4.3). У
  авторегрессионной модели температура меняет только выбор токена, у диффузионной — ещё и порядок.
- **«Entropy sink».** Авторы описывают L-образную картину уверенности по позициям при декодировании:
  резко выделяются позиции сразу за уже известным текстом (§4.2: «We refer to this phenomenon as the entropy
  sink»).
- **Dream-Coder** описывает три стиля генерации: «sketch-first» (сначала каркас), слева направо и
  «interleaved reasoning». По статье (§5.4) они «emerge naturally from the diffusion training process».

**Чего мы не знаем.** Ни одна из статей не публикует карты внимания (attention maps) и не изучает
«attention sinks» — токены, на которые уходит большая доля внимания. У причинных моделей такой сток
обычно на первом токене или на BOS (Xiao et al., 2023, arXiv 2309.17453). Если у этих моделей сток тоже на первой позиции, а BOS не ставится,
он оказывается на первом токене кода. Это гипотеза, а не измерение. Наш `doctor` косвенно проверяет
связанное явление — аномально большие нормы отдельных токенов («massive activations», Sun et al., 2024,
arXiv 2402.17762), которые перевешивают среднее при `code_mean`.

**Почему это важно для эмбеддингов.** Наше чтение `answer` берёт состояния на позициях слотов ответа, а
`code_mean` — среднее по позициям кода. Под сдвигом (раздел 3) состояние в позиции i в последних слоях
«думает» о токене i+1. Поэтому для слотов мы читаем на шаг раньше. А среднее по коду включает состояние
последнего токена кода (оно «смотрит» на то, что идёт после кода) и не включает состояние перед первым
токеном кода. Это небольшая асимметрия, о которой стоит помнить при сравнении `code_mean` между LLaDA и Dream.

---

## 9. Генерация

Мы не генерируем текст, но генерация показывает, что именно модель умеет на своих позициях.

Алгоритм (`generation_utils.py`, `_sample`; копия в `tests/fixtures/dream_code`):

1. К промпту справа приписывают `max_new_tokens` токенов [MASK].
2. Шаги t = 1 → ε (`torch.linspace(1, eps, steps + 1)`). На каждом шаге — полный прогон модели, сдвиг
   логитов, затем раскрытие части масок.
3. Сколько раскрыть: `num_mask_token * (1 - s / t)`, на последнем шаге — все оставшиеся.
4. Какие раскрыть — по стратегии `alg`:
   - `origin` — случайно (по умолчанию в `generation_config.json` DiffuCoder-Base: `"alg": "origin"`,
     `"steps": 512`, `"eps": 0.001`);
   - `maskgit_plus` — по наибольшей вероятности;
   - `topk_margin` — по разнице двух лучших;
   - `entropy` — по наименьшей энтропии (используют все примеры авторов DiffuCoder и Dream-Coder).

```python
elif alg == 'entropy':
    confidence, x0 = sample_tokens(mask_logits, temperature, top_p=top_p, top_k=top_k, neg_entropy=True)
...
number_transfer_tokens = int(num_mask_token * (1 - s / t)) if i < steps - 1 else int(num_mask_token)
...
_, transfer_index = torch.topk(full_confidence, number_transfer_tokens)
```

Конец ответа у каждой модели свой:

| модель | как обрезают вывод | ручки против слишком коротких ответов |
|---|---|---|
| Dream, Dream-Coder | `split(tokenizer.eos_token)` (README) | Dream-Coder: «gradually decaying penalty to the [PAD] token logits» (§4.1), `eos_penalty=3.0` в демо |
| DiffuCoder-Instruct | `split('<\|dlm_pad\|>')` (README) | — |
| LLaDA | токены после EOS отбрасываются (§2.4) | «we set the confidence score of the \|EOS\| token to zero» на части задач (приложение B) |

Общая проблема у всех: при обучении хвост ответа заполнен EOS, и модель охотно ставит EOS. Это прямое
следствие паддинга-как-цели (6.4).

Для нас из генерации следуют две вещи. Первая: на шаге генерации модель видит промпт и **много** масок
сразу, то есть слоты ответа из нашего режима `answer` — это родной для неё вход. Вторая: позиционный
вызов `self(x, attention_mask, tok_idx)` в их генераторе наш хук отвергает с ошибкой. Генерировать
нашей загруженной моделью нельзя, но и тихо ошибиться она не может.

---

## 10. Base против Instruct: в чём разница для нас

| | Base | Instruct |
|---|---|---|
| данные | сырой текст и код (322B / 130B / 580B токенов) | диалоги ChatML (5M / 436K / 1,8M примеров) |
| что маскировалось | любые токены последовательности | **только ответ**; промпт всегда чистый |
| вход по умолчанию | текст без обёртки | шаблон чата с системным сообщением |
| конец | — | EOS (Dream) или `<\|im_end\|>` + `<\|dlm_pad\|>` (DiffuCoder) |
| длина | куски корпуса (у DiffuCoder 1% — случайной длины) | фиксированная или случайно усечённая, хвост — цели |
| после SFT | — | Dream-Coder: в отчёте за SFT следует RL (17K задач); DiffuCoder: RL-версия выпущена отдельным чекпоинтом cpGRPO |

Для эмбеддингов это значит:

- **Base-модель** привыкла восстанавливать маски где угодно в тексте. Наш режим `masked_mean` (маски
  внутри кода) для неё естественен.
- **Instruct-модель** привыкла, что промпт полностью виден, а маски стоят только после
  `<|im_start|>assistant\n`. Режим `answer` (слоты ответа после промпта с кодом) для неё естественен.
- **Сравнение пар чище на Base:** у Instruct различаются данные SFT, системный промпт по умолчанию и токен
  конца. Поэтому по умолчанию в проекте стоит пара Base.

---

## 11. Что из этого следует для наших решений

| факт о моделях | наше решение | где в коде | как проверено |
|---|---|---|---|
| предсказание токена i в позиции i−1 (3.2) | хук на выходе сдвигает логиты так же, как их тренер; позиция 0 не бывает целью | `mlops/loading/dream.py` (`_post_hook`), `mlops/data/batching.py` (`pos > 0`) | тест сверяет с формулой тренера бит в бит; `doctor` измеряет сдвиг на весах (`position`) |
| слоты ответа читаются на шаг раньше | `PoolContext.shift = 1`, функция `read_at` | `embedding/core/reading/pooling.py` | тест индексов для всех пулингов |
| маску строит вызывающий; копии кода различаются (7.2) | хук строит bool-маску `[B, 1, T, T]` + диагональ и позиции `cumsum − 1`, как их генератор | `mlops/loading/dream.py` (`pairwise_mask`, `_pre_hook`) | тесты на обеих копиях кода, паддинг справа и слева; проверка паддинга при каждой загрузке |
| BOS назван, но не ставится (6.2) | `"bos": False` в реестре; `remove_bos` при загрузке | `mlops/loading/registry.py`, `mlops/loading/model.py` | тест: в строках нет BOS; `doctor bos` сравнивает оба варианта на весах |
| pad = EOS (6.1) | паддинг задаётся маской и ролями, а не сравнением id | `mlops/data/batching.py` | `doctor accounting` |
| [MASK] = 151666, в `generation_config` нет | id из токенизатора, сверка с `config.mask_token_id` | `mlops/loading/model.py` (`check_mask_id_against_config`) | при каждой загрузке; `doctor tokens` |
| в SFT Dream паддинг видим и является целью (6.4) | мы скрываем паддинг и не учим на нём (`pad_policy = attention_mask`); `eos` воспроизводит их вариант | `mlops/data/batching.py` | осознанное отличие: для эмбеддингов длина ответа не нужна |
| их цель: CART или 1/t с делением на число масок (5.2) | одна оценка ELBO для всех моделей (5.5) | `mlops/encoders/diffusion_rtl/objective.py` | `doctor loss` |
| логиты = `lm_head(h)` без масштаба (2.3) | loss по кусочкам только в целевых позициях | `mlops/loading/head.py` | сверка двух путей перед обучением |
| `use_cache` в конфиге Dream-Coder (7.3) | кэш выключается; `prepare` падает, если он включён | `mlops/loading/model.py`, `mlops/loading/dream.py` | тест на модели с `use_cache: true` |
| имена слоёв как у Qwen2 (2.2) | LoRA на все линейные слои блоков (`target_modules = auto`) | `mlops/loading/model.py` | `doctor adapter` |
| пары Instruct различаются шаблоном и концом (6.3) | по умолчанию пара Base | `mlops/configs/default.json` | `doctor pair`, `chat` |

### 11.1. Поправки к тому, что я писал раньше, и что исправлено в коде

Разбор кода на Hugging Face показал две неточности в моих прежних объяснениях. Обе исправлены в
`docs/REFERENCE.md` и в docstring `mlops/loading/dream.py`:

1. **«Eager-путь складывает маску».** Не совсем так: Dream **всегда** создаёт SDPA-слой, и настройка
   `attn_implementation` ни на что не влияет (2.2). Ручная формула, которая прибавляет маску, срабатывает
   только при `output_attentions=True`. **Исправлено:** `_pre_hook` останавливается, если веса внимания
   запрошены на батче с паддингом. Требование `attn_implementation="sdpa"` осталось, чтобы конфиг запуска
   называл то, что действительно работает.
2. **«Кэш удвоит ключи при пересчёте».** Код на HF сам выключает кэш при gradient checkpointing в режиме
   обучения (7.3). Наша проверка остаётся второй защитой, но риск был меньше, чем я его описал.

Ещё два изменения по итогам разбора:

3. **Конец ответа у DiffuCoder-Instruct.** Модель обучена заканчивать ответ `<|im_end|>` и заполнять хвост
   `<|dlm_pad|>` (6.3). В реестре теперь `end_token = "<|im_end|>"` и `fill_token = "<|dlm_pad|>"`: в стиле
   chat строки заканчиваются `<|im_end|>`, а при `pad_policy = "eos"` паддинг — `<|dlm_pad|>`. При загрузке
   токенизатора `end_token` сверяется с чат-шаблоном скачанной модели (каким токеном шаблон закрывает
   реплику ассистента); если они расходятся, загрузка останавливается. Dream и Dream-Coder это не трогает:
   их SFT дописывает EOS, как наш конвейер. Кэш токенизированных данных для DiffuCoder-Instruct получает
   новый ключ; у остальных моделей ключи прежние.
4. **Длина обучения.** В реестре теперь есть `context`: LLaDA — 4096 (статья), Dream-7B — 2048 (README),
   DiffuCoder — 4096 (статья, стадия 1), Dream-Coder-Instruct — 4000 (их SFT). Обучение с большим
   `data.max_length` и любой прогон длиннее этой длины останавливаются с ошибкой. Для Dream-Coder-Base длина
   адаптации не опубликована, поэтому ограничение не задано.

### 11.2. Открытые вопросы

- **Распределение внимания.** Карты внимания этих моделей не опубликованы. Можно добавить в `doctor`
  отчёт: доля внимания на первую позицию по слоям и сравнение с Qwen-партнёром. Это прямо ответит на вопрос
  о стоке внимания из раздела 8.
- **`<|im_end|>` и перевод строки.** Шаблон Qwen после `<|im_end|>` ставит `\n`. Мы дописываем только
  `<|im_end|>`; ставили ли авторы DiffuCoder перевод строки перед `<|dlm_pad|>`, из опубликованного не видно.
  Для эмбеддингов это не важно: токены после ответа на вход эмбеддера не попадают.

---

## 12. Источники

Статьи:

- Ye et al., **Dream 7B: Diffusion Large Language Models**, arXiv 2508.15487 — https://arxiv.org/html/2508.15487v1
- Xie et al., **Dream-Coder 7B: An Open Diffusion Language Model for Code**, arXiv 2509.01142 —
  https://arxiv.org/html/2509.01142v1
- Gong et al., **DiffuCoder: Understanding and Improving Masked Diffusion Models for Code Generation**,
  arXiv 2506.20639 — https://arxiv.org/html/2506.20639v2
- Gong et al., **Scaling Diffusion Language Models via Adaptation from Autoregressive Models** (DiffuLLaMA),
  ICLR 2025, arXiv 2410.17891 — https://arxiv.org/html/2410.17891v3
- Nie et al., **Large Language Diffusion Models** (LLaDA), arXiv 2502.09992 (файл проекта `LLaDa.pdf`)
- Sun et al., **Massive Activations in Large Language Models**, arXiv 2402.17762
- Xiao et al., **Efficient Streaming Language Models with Attention Sinks**, arXiv 2309.17453

Код (в скобках — коммит, по которому сделаны цитаты):

- Dream — https://github.com/HKUNLP/Dream (`31f94a6`): `src/trainer/fsdp_sft_trainer.py`,
  `src/trainer/sft_dataset.py`, `src/diffllm/gen_utils.py`, `examples/run_sft_tulu3.sh`
- Dream-Coder — https://github.com/DreamLM/Dream-Coder (`79d4387`): `base/README.md`,
  `instruct/examples/training/run_sft.sh`, `instruct/src/trainer/`, `instruct/src/inference/fast_dllm/tokenization_dream.py`
- DiffuCoder — https://github.com/apple/ml-diffucoder (`9f34510`): `README.md`, `inference_demo.py`,
  `src/open_r1/coupled_grpo.py`
- DiffuLLaMA — https://github.com/HKUNLP/DiffuLLaMA (`c17e897`): `model.py`,
  `LLaMA-Factory/src/llamafactory/train/ddm/trainer.py`, `.../hparams/finetuning_args.py`
- dllm — https://github.com/ZHZisZZ/dllm (`ca17675`): `dllm/pipelines/dream/models/` (копия у нас в
  `tests/fixtures/dream_code/`)

Файлы моделей на Hugging Face:

- https://huggingface.co/apple/DiffuCoder-7B-Base/raw/main/modeling_dream.py
- https://huggingface.co/apple/DiffuCoder-7B-Base/commit/57fd279e384591baaf5e9eb68023a37642812d66
  (`config.json`, `generation_config.json`, `special_tokens_map.json`, `tokenizer_config.json`, `chat_template.jinja`)
- https://huggingface.co/apple/DiffuCoder-7B-Instruct (карточка),
  https://huggingface.co/apple/DiffuCoder-7B-Instruct/tree/main (`added_tokens.json`, `config.json`, коммит `0598629`)
- https://huggingface.co/Dream-org/Dream-Coder-v0-Instruct-7B/tree/main (список файлов);
  копия конфигов и токенизатора — https://huggingface.co/smoorsmith/Dream-coder-test/commit/d49164e8202eff188ad72185962a49b0ec5f00a2
- https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct (карточка: архитектура, системное сообщение)
