# Модели (предобученные, LLaMA, DiffuCoder / Dream-Coder, RTLCoder) и CircuitNet 3.0

## Диффузионные модели для кода: DiffuCoder и Dream-Coder

Кроме LLaDA есть две пары «диффузионная модель ↔ её авторегрессионный партнёр», обе из Qwen2.5-Coder-7B:

| диффузионная | партнёр (`--model llama`) |
|---|---|
| `dream-coder-7b-base` (по умолчанию), `diffucoder-7b-base` | `qwen2.5-coder-7b` |
| `diffucoder-7b-instruct`, `dream-coder-7b-instruct` | `qwen2.5-coder-7b-instruct` |
| `dream-7b-base` (контроль: модель общего назначения) | `qwen2.5-7b` |

```bash
python cli.py doctor --model dream-coder-7b-base           # один раз: проверки на настоящих весах
python cli.py doctor --model qwen2.5-coder-7b
python cli.py train                                        # default.json: Dream-Coder-7B-Base
python cli.py train  --model llama                         # её партнёр Qwen2.5-Coder-7B
python cli.py train  diffucoder_base.json                  # вторая конверсия той же Qwen2.5-Coder-7B
python cli.py train  dream_base.json                       # контроль: Dream-7B-Base ↔ Qwen2.5-7B
```

- **Самое чистое сравнение — пары Base.** Dream-Coder-7B-Base (по умолчанию) и DiffuCoder-7B-Base — две
  независимые конверсии одной и той же Qwen2.5-Coder-7B (base) в диффузионную модель: если обе лучше одного
  и того же партнёра, дело в цели обучения, а не в рецепте одной лаборатории. Instruct-версии дообучены на
  разных данных (DiffuCoder — OpenCoder SFT, Qwen — свой SFT + RL), поэтому в паре Instruct отличается не
  только «диффузия против авторегрессии». Dream-7B-Base ↔ Qwen2.5-7B — та же схема на модели общего
  назначения (пара исследования DiffEmbed).
- **Другое окружение.** Их код требует transformers ≥ 4.46: `pip install -r requirements-dream.txt`
  (4.53.0). LLaDA работает в окружении `requirements.txt` (4.38.2); в новом — только после
  `python cli.py doctor --model llada-8b-instruct --compare <штамп из старого окружения>`.
- **Чем они отличаются от LLaDA (и что делает код, `mlops/loading/dream.py`).** Токен i они предсказывают
  в позиции i−1 (привычка исходной авторегрессионной модели): логиты сдвигаются ровно как в их собственном
  трейнере, а слоты ответа и `masked_mean` читаются на одну позицию раньше. Маску внимания их код передаёт
  как есть, и разные копии кода обращаются с ней по-разному: мы строим попарную булеву маску и позиции по
  реальным токенам. Их слои всегда работают через SDPA; запрос весов внимания (`output_attentions`) на батче
  с паддингом останавливается, потому что тогда их код прибавляет маску и не скрывает паддинг. Их токенизатор
  называет BOS (`<|beginoftext|>`), но модели обучались без него: при загрузке он убирается (`"bos": false`
  в реестре), и ни одна строка не начинается с него. `use_cache: true` из конфига Dream-Coder при загрузке
  выключается. `<|mask|>` берётся из токенизатора и сверяется с конфигом модели. DiffuCoder-Instruct
  заканчивает ответ `<|im_end|>` и добивает хвост `<|dlm_pad|>` (`end_token` / `fill_token` в реестре).
  У моделей записана длина, на которой их обучали (`context`): Dream-7B — 2048, DiffuCoder — 4096,
  Dream-Coder-Instruct — 4000, LLaDA — 4096; вход длиннее останавливается. Подробно, с кодом
  разработчиков: [7. Dream, Dream-Coder и DiffuCoder](7_dream_diffucoder.md).
- **Лицензии.** DiffuCoder — исследовательская лицензия Apple (условия для дообученных весов проверьте в
  ней, прежде чем их публиковать), Dream-Coder и Dream — Apache 2.0.

## Локальные веса (без Hugging Face)

Любая модель загружается из локальной папки: имя остаётся из реестра, папка задаётся отдельно.

```bash
python cli.py doctor --model dream-coder-7b-base --path /models/Dream-Coder-v0-Base-7B baseline.path=/models/Qwen2.5-Coder-7B
python cli.py train  model.path=/models/Dream-Coder-v0-Base-7B
python cli.py train  --model llama model.path=/models/Dream-Coder-v0-Base-7B baseline.path=/models/Qwen2.5-Coder-7B
```

- **Имя — из реестра, путь — в `model.path`.** Все соглашения модели берутся по имени: сдвиг предсказаний,
  [MASK], отказ от BOS, `end_token` / `fill_token`, длина обучения, партнёр. Если указать путь прямо в
  `model.name`, модель загрузится, но из этого списка применится только то, что видно по архитектуре
  (сдвиг и отказ от BOS для Dream); `context` и токены конца — нет.
- **Партнёр — в `baseline.path`.** Он используется для `--model llama`, для проверки `pair` в `doctor` и
  для `data.length_filter_models`: токенизатор второй модели тоже читается из локальной папки.
- **Что должно быть в папке:** всё, что в репозитории модели на Hugging Face: `config.json`, файлы
  токенизатора, веса `*.safetensors` и, для моделей со своим кодом (LLaDA, семейство Dream), файлы `*.py`
  (`modeling_*.py`, `configuration_*.py`, у Dream ещё `tokenization_dream.py`, `generation_utils.py`).
- **Проверка моделей привязана к содержимому папки.** Штамп `doctor` хранит хэш всех файлов папки, в том
  числе кода модели: другая копия или обновлённый код требуют новой проверки.
- **Чекпоинты помнят базу.** Адаптер, обученный на локальной папке, загружается на ту же папку или на ту же
  модель по имени; чужая база останавливает загрузку.
- **Без сети.** Чтобы точно ничего не скачивалось, задайте `HF_HUB_OFFLINE=1`: тогда обращение к хабу,
  которого быть не должно, сразу даст ошибку, а не тихо скачает модель. `doctor` без модели в этом режиме
  предупредит, что код моделей не проверен онлайн; это ожидаемо.
- **`cli.py experiments --model X`** сбрасывает `model.path` (другая модель — другие веса). Чтобы взять
  локальную копию X, добавьте `model.path=...` после `--model`.

## Проверки моделей (`cli.py doctor --model`)

Ошибка в предположении о модели почти никогда не падает с ошибкой: неверно выровненный loss всё равно
уменьшается, неприменённая маска всё равно даёт векторы. Поэтому каждая модель один раз проверяется на
настоящих весах в каждом окружении, и `train` / `embed` отказываются работать без пройденной проверки
(`model.require_contract=false` — отключить, это попадёт в `config.json` запуска). Проверяется: токен
[MASK]; где модель предсказывает токен (i или i−1, тест с одним замаскированным токеном); что loss
действительно восстанавливает код; направление внимания; что паддинг не влияет на выходы; что целями
считаются ровно токены ответа; что LoRA цепляется ко всем слоям, сохраняется и загружается без изменений;
соглашение о BOS (с BOS и без него на тех же пробах: используемое не должно быть заметно хуже); отчёт об
аномально больших активациях в слоях эмбеддинга (только предупреждение: у больших моделей несколько токенов
(обычно первый) имеют норму в сотни раз больше остальных и перевешивают среднее, помогает
`embedding.token_norm="layernorm"`); чат-шаблон и совпадение токенизации с партнёром. `--compare <штамп>` сравнивает векторы с проверкой из
другого окружения (так проверяется LLaDA после обновления transformers). Штампы лежат в
`~/.cache/diffusionrtl/contracts/`.

## Эксперименты на предобученных моделях (без дообучения)

Сравнение «до дообучения / после дообучения» — один из главных результатов, поэтому эксперименты
можно запускать и на исходных весах. Для этого нужен флаг `--pretrained`. Обучать ничего не надо,
веса скачиваются с Hugging Face при первом запуске.

```bash
# LLaDA-8B-Instruct как есть (модель берётся из конфига)
python cli.py experiments no_reasoning llada_instruct.json --pretrained

# её партнёр LLaMA-3-8B-Instruct как есть
python cli.py experiments no_reasoning llada_instruct.json --pretrained --model llama

# базовые (не instruct) модели: конфиг llada_base.json = LLaDA-8B-Base, партнёр — Meta-Llama-3-8B
python cli.py experiments no_reasoning llada_base.json --pretrained
python cli.py experiments no_reasoning llada_base.json --pretrained --model llama

# без конфига берётся default.json: Dream-Coder-7B-Base и её партнёр Qwen2.5-Coder-7B
python cli.py experiments no_reasoning --pretrained

# любая модель из реестра без своего конфига
python cli.py experiments no_reasoning --pretrained model.name=llada-1.5
```

- **Какая модель берётся:** та, что указана в конфиге (`model.name`). С `--model llama` берётся её
  автоматический партнёр (`baseline.model`), как при обучении.
- **Куда пишутся результаты:** `embeddings/experiments/inhouse/<модель>-pretrained/no_reasoning/`,
  например `LLaDA-8B-Instruct-pretrained/`, `Meta-Llama-3-8B-Instruct-pretrained/`.
  Поэтому они не смешиваются с результатами дообученных запусков, а формат у них тот же: можно сразу
  сравнивать `all_designs.npz` до и после дообучения.
- **Остальное** работает как обычно: `--list`, `--variants`, `--only`, `--force`, точечные
  настройки вида `embedding.layers=[0.5]`.
- **Без флага** эксперимент, как и раньше, ищет обученные веса и, если их нет, просит сначала
  обучить модель.
- **Одиночный запуск и CircuitNet** тоже умеют брать исходные веса — флаг `--pretrained` (или
  `--checkpoint none`). Результаты идут в `embeddings/<модель>-pretrained/...`, отдельно от
  дообученных:

  ```bash
  python cli.py embed llada_instruct.json --pretrained                  # LLaDA-8B-Instruct как есть
  python cli.py embed llada_instruct.json --pretrained --model llama    # LLaMA-3-8B-Instruct как есть
  python cli.py embed embed_robust.json   --pretrained --circuitnet ~/data/circuitNetv3
  ```
- **LLaMA-3** — закрытая модель: сначала примите лицензию на странице модели и выполните
  `huggingface-cli login`.

## Выбор модели и эксперименты на CircuitNet 3.0

**Модель** выбирается флагом `--model`:

| значение | какая модель |
|---|---|
| `llada` (по умолчанию) | модель из конфига |
| `llama` | её партнёр LLaMA-3 |
| любое другое имя, HF id или путь | эта модель, например `rtlcoder`, `rtlcoder-mistral`, `llada-1.5` |

Дообученные веса берутся, только если запуск обучали именно на этой модели. Если выбрать другую
модель (например, `--model llada-1.5` с конфигом, обученным на LLaDA-8B-Instruct), команда
остановится и попросит добавить `--pretrained`. RTLCoder всегда берётся как есть. Локальные веса —
как обычно, через `model.path=...`.

**CircuitNet.** Тот же набор вариантов можно прогнать на дизайнах CircuitNet 3.0 (с метками PPA)
вместо RTL-Dataset — опция `--dataset circuitnet` и папка датасета в `--data-dir`
(по умолчанию `--dataset inhouse`, то есть RTL-Dataset):

```bash
python cli.py experiments no_reasoning llada_instruct.json --dataset circuitnet --data-dir ~/data/circuitNetv3 --dedup
python cli.py experiments no_reasoning llada_instruct.json --dataset circuitnet --data-dir ~/data/circuitNetv3 --pretrained
python cli.py experiments no_reasoning llada_instruct.json --dataset circuitnet --data-dir ~/data/circuitNetv3 --pretrained --model llama
python cli.py experiments no_reasoning --model rtlcoder --dataset circuitnet --data-dir ~/data/circuitNetv3 --variants 17-32
python cli.py experiments no_reasoning llada_instruct.json --dataset circuitnet --data-dir ~/data/circuitNetv3 --variants 17-32   # только новые варианты
```

- Работают те же параметры, что у `embed --circuitnet`: `--limit`, `--package-size`, `--dedup`
  (`--dedup-threshold`, `--dedup-keep`). `--only` здесь не нужен.
- **Куда:** `embeddings/experiments/circuitnet/<запуск>/no_reasoning/<вариант>/` (с `--dedup` —
  `circuitnet_dedup0.8/`). В каждой папке варианта — пакеты `package_*.npz`, как у `embed --circuitnet`.
- **Сводка:** `all_designs.npz` — `ids`, `labels` (6 меток PPA), `label_names` и
  `<вариант>__tokens` / `<вариант>__mean` для каждого готового варианта, строки отсортированы по id.
- **Продолжение:** прерванный запуск продолжает каждый вариант с последнего пакета; `--force`
  пересчитывает выбранные варианты заново.
- Робастные варианты (12–15, 20–21, 26–29) в 8 раз дольше обычных: для быстрой проверки начните с `--limit 100–200`.

## RTLCoder: готовая модель для Verilog (только инференс)

[RTLCoder](https://github.com/hkust-zhiyao/RTL-Coder) — обычные авторегрессионные модели, уже
дообученные авторами на генерацию Verilog. Мы их не обучаем, а только снимаем с них эмбеддинги,
чтобы сравнить с LLaDA и LLaMA. Работают все команды эмбеддингов, достаточно указать модель:

| имя | модель на HF | |
|---|---|---|
| `rtlcoder` (= `rtlcoder-deepseek`) | `ishorn5/RTLCoder-Deepseek-v1.1` | DeepSeek-Coder-6.7B, сильнее, **по умолчанию** |
| `rtlcoder-mistral` | `ishorn5/RTLCoder-v1.1` | Mistral-7B |

```bash
python cli.py embed rtlcoder.json                                 # один запуск эмбеддинга
python cli.py embed rtlcoder.json --circuitnet ~/data/circuitNetv3 # CircuitNet 3.0 с метками PPA
python cli.py experiments no_reasoning rtlcoder.json               # все варианты, --pretrained не нужен
python cli.py experiments no_reasoning rtlcoder.json model.name=rtlcoder-mistral   # вторая модель
python cli.py smoke rtlcoder.json                                 # проверка: без шага обучения
```

- **Любая стратегия эмбеддинга:** RTLCoder подставляется в любой конфиг точечной настройкой
  `model.name=rtlcoder`, остальное берётся из конфига:

  ```bash
  python cli.py embed embed_function_prompt.json model.name=rtlcoder
  python cli.py embed embed_code_mean.json model.name=rtlcoder --circuitnet ~/data/circuitNetv3
  python cli.py embed embed_one_word.json  model.name=rtlcoder-mistral
  ```

  Результаты идут в `embeddings/RTLCoder-Deepseek-v1.1/<конфиг>/` (не в папку LLaDA из этого
  конфига). Стратегии только для LLaDA (`embed_fields.json`, `embed_robust.json`) сразу дают
  понятную ошибку.
- **Локальные веса:** если модель уже скачана, укажите папку в `model.path`, а имя оставьте
  `rtlcoder`, чтобы сохранились его настройки (только инференс, промпт `plain`, имя папки
  результатов):

  ```bash
  python cli.py embed embed_one_word.json model.name=rtlcoder model.path=~/models/RTLCoder-Deepseek-v1.1
  python cli.py embed rtlcoder.json model.name=rtlcoder-mistral model.path=~/models/RTLCoder-v1.1
  ```

  В папке должно быть то же, что в репозитории на Hugging Face: `config.json`, токенизатор и
  веса (`*.safetensors`). Так же работает для LLaDA (`model.path=...`) и для партнёра LLaMA
  (`baseline.path=...` вместе с `--model llama`). Если указать путь прямо в `model.name`, модель
  тоже загрузится, но настройки RTLCoder не применятся.
- **Обучить нельзя:** `train` с этой моделью сразу выдаёт ошибку, а `--checkpoint` и веса из
  `runs/` игнорируются (с сообщением). Всегда берутся веса авторов.
- **Промпт:** при `prompt_style: auto` используется `plain` — простой текст, в таком виде RTLCoder
  и обучали.
- **Что не работает:** как и у LLaMA, нет отдельных ответов по свойствам и робастных векторов
  (в том числе `masked_mean`): для них нужна диффузионная модель. Голый код (17–19, 30 —
  последний токен, обычный эмбеддинг авторегрессионной модели) и формат DeepRTL (22–25) работают;
  у LLaMA варианты 24 и 25 совпадают (текст после кода не влияет на токены кода). Эти варианты
  пропускаются и отмечаются в отчёте.
- **Результаты:** `embeddings/experiments/inhouse/RTLCoder-Deepseek-v1.1/...` (для Mistral —
  `RTLCoder-v1.1/`), `embeddings/rtlcoder/...` для `cli.py embed`.
- Код общий с LLaMA: папка `mlops/encoders/causal_lm/` подходит для любой авторегрессионной модели.

## CircuitNet 3.0: эмбеддинги с метками PPA

2004 дизайна с RTL и PPA из промышленного маршрута (45 нм): `python cli.py embed <конфиг>
--circuitnet <папка> --limit N`, результаты пакетами по 64 с продолжением после обрыва. Подробно —
в [CircuitNet 3.0 подробно](circuitnet.md): что в датасете, какие метки взяты из него, а
какие посчитаны нами, и проверка утечки `python tools/leakage.py <папка> [конфиг]`.

**Утечка для RTLCoder.** RTLCoder обучен на своём наборе Resyn27k (JSON Lines: строки `{"Instruction": …,
"Response": […]}`), а не на DeepRTL. Тот же поиск утечки, но по этому файлу:

```bash
python tools/leakage.py "/data/circuitNetv3 2" --reference ~/Downloads/Resyn27k.json --dedup
```

Результат — в `embeddings/leakage/<папка>__Resyn27k/`, в тех же файлах, что и для конфига. Группы
почти-копий те же, поэтому группы, чистые для обеих моделей, — пересечение двух `dedup.csv`. На CircuitNet:
572 группы видел DeepRTL, 492 — Resyn27k, 125 — оба, **308 групп чисты для обеих моделей**.
