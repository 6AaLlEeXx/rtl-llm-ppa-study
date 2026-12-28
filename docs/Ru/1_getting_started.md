# Начало работы: установка, проверка, обучение, конфиги и результаты

## Что делает проект

1. **Дообучение.** Берём предобученную диффузионную языковую модель **LLaDA-8B** и дообучаем её на
   Verilog-коде (по умолчанию на датасете DeepRTL) с её родной целью: восстанавливать замаскированные токены.
2. **Эмбеддинги.** Дообученной моделью превращаем каждый RTL-дизайн из
   [RTL-Dataset](https://github.com/NZheludkov/RTL-Dataset) в вектор, который должен описывать
   функцию дизайна и его физические характеристики: площадь, мощность, тайминг, congestion.
3. **Базовая линия.** Тот же эксперимент с **LLaMA-3-8B** (обычная авторегрессионная модель)
   запускается с тем же конфигом (код базовой линии лежит в папке `mlops/encoders/causal_lm/`). Это нужно для честного сравнения.

## Установка (один раз)

```bash
git clone <repo> && cd llada-rtl
pip install torch --index-url https://download.pytorch.org/whl/cu128   # для RTX 50xx нужна CUDA 12.8+
pip install -r requirements.txt          # окружение для LLaDA (transformers 4.38.2)
# для DiffuCoder / Dream-Coder и их партнёров Qwen2.5-Coder — отдельное окружение:
#   pip install -r requirements-dream.txt  (transformers 4.53.0)
```

Для базовой линии на LLaMA:

1. Откройте https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct и примите лицензию.
2. Выполните `huggingface-cli login`.

Для весов по Yosys желательно поставить настоящий `yosys` (`apt install yosys` или OSS CAD Suite).
Без него используется `yowasp-yosys` из requirements: он работает, но на больших дизайнах сильно медленнее.

## Проверить, что всё работает

Две команды, по порядку:

```bash
python cli.py doctor          # ~1 минута: проверка машины
python cli.py smoke           # 5-15 минут (плюс первое скачивание модели ~16 ГБ): все команды в миниатюре
```

**`doctor`** проверяет и печатает по строке на пункт: ✓ — всё хорошо, ! — предупреждение (необязательная
возможность или медленный путь), ✗ — надо исправить. Под каждой проблемой строка `->` с тем, что делать.

- Python 3.10–3.11 и точные версии `transformers` (4.38.2 для LLaDA или 4.53.0 для моделей Dream), `peft 0.12.0`, `datasets 3.2.0`.
- Видна ли GPU; для RTX 50xx нужна сборка PyTorch с CUDA 12.8+; работает ли bf16; хватает ли памяти.
- Свободное место на диске, доступ к Hugging Face, логин и доступ к LLaMA-3 (нужен только для `--model llama`).
- Yosys, все готовые конфиги, права на запись, и загружается ли код модели LLaDA (`trust_remote_code`) с установленной версией `transformers` — без скачивания весов.
- `--offline` пропускает сетевые проверки.

**`smoke`** запускает на настоящей модели каждую команду с крошечными настройками: обучение 4 шага на
300 примерах (с выравниванием токенов, eval и чекпоинтами) → `embed` одного дизайна → `experiments
no_reasoning` (варианты 01 и 16) → `experiments reasoning` → `experiments --simple` → график метрик.

- `--model both` добавляет то же самое для LLaMA-3; можно передать любой конфиг: `python cli.py smoke llada_instruct_qlora.json`.
- Результаты пишутся в отдельные папки (`runs/smoke*`, `embeddings/smoke/`, `features/smoke/`), настоящие запуски не трогаются.
- Лог каждого шага: `runs/smoke-logs/`. При ошибке smoke останавливается и показывает последние строки лога.
- Числа в результатах бессмысленны (4 шага, один дизайн) — smoke только доказывает, что всё работает.

Если `smoke` прошёл, можно запускать настоящее обучение (следующий раздел).

## Основной сценарий

Все команды запускаются из корня репозитория через `cli.py`: `train` (обучение), `embed`
(эмбеддинги) и `experiments` (все варианты эмбеддингов сразу). `--model llama` переключает любую из
них на базовую линию LLaMA-3.

```bash
# 1) обучить LLaDA-8B-Instruct с LoRA (около 3000 шагов)
python cli.py train llada_instruct.json

# 2) построить эмбеддинги всех дизайнов этой моделью
python cli.py embed llada_instruct.json

# 3) то же самое для базовой линии LLaMA-3 (тот же конфиг!)
python cli.py train llada_instruct.json --model llama
python cli.py embed llada_instruct.json --model llama
```

`cli.py embed` сам находит обученные веса того же конфига: `runs/<run_name>/final` (веса в конце обучения; если их нет — `best`), те же, что берут эксперименты.
Если их нет, он предупредит и возьмёт исходную модель без дообучения.
Чтобы указать веса явно: `--checkpoint runs/llada-instruct-lora/final`.

**Перед первым обучением** модель нужно один раз проверить на настоящих весах:
`python cli.py doctor --model llada-8b-instruct` (несколько минут на GPU; без этого `train` и `embed`
остановятся с подсказкой). Подробнее — 3_models_and_circuitnet.md, «Проверки моделей».

Обучение можно прервать в любой момент (Ctrl+C) и запустить ту же команду снова. Оно продолжится
с последнего чекпоинта, они сохраняются каждые 500 шагов и по умолчанию не удаляются
(`training.keep_last_checkpoints=3` — хранить только последние три).

**Валидация.** Каждые `eval_every` шагов модель проверяется на фиксированных 512 строках
валидации (`training.eval_rows`), поровну из каждой категории DeepRTL; в конце — на всей валидации.
Метрики пишутся общие и по категориям (`nll_bound_specs`, `acc_functional`, ...). Маски при оценке
LLaDA идут парами «маска + дополнение» (`objective.eval_masks`), поэтому `eval_mc_samples` должно
быть чётным. Loss по умолчанию только на ответе (`objective.loss_scope: response`). Другие варианты:
`full` — на всех токенах, включая текст инструкции; `code&response` — на ответе и на коде модуля внутри
промпта, но не на инструкции и не на шаблоне (код находится так же, как в `mlops/data/codekeys.py`;
у строк `line_level` кода модуля нет — только ответ). Для `code&response` строится отдельный кэш
токенизированных данных.

**Curriculum.** `data.deeprtl.curriculum='["functional", "specs"]'` учит категории по очереди
(одно расписание LR на все этапы; `data.deeprtl.replay=0.2` добавляет в каждый следующий этап 20 %
строк прошлых). Номер этапа — столбец `stage` в `metrics/train.csv`. Если `training.max_steps`
оборвал бы curriculum, обучение не начнётся: поставьте `training.max_steps=null`.

**Дополнительные маски.** `objective.complementary_masks=true`: каждая строка в батче обучается
дважды — со случайной маской и с дополнительной к ней, так что каждый токен ответа предсказывается
ровно один раз за пару (вдвое больше памяти на микробатч).

**Честное сравнение с LLaMA по числу токенов.** На одном и том же батче LLaMA получает loss на
каждом целевом токене, а LLaDA — только на замаскированных (в среднем примерно на половине).
Это можно уравнять настройкой `training.match_arm_token_count=true` (по умолчанию выключена; в
`legacy_extended.json` включена, как было раньше):

- **Как работает.** В начале обучения скрипт оценивает на реальных батчах, во сколько раз LLaMA
  получает больше «токенов с loss» (обычно ≈ 1.9–2.0), и во столько же раз увеличивает
  `grad_accum` у LLaDA (16 → ≈ 31).
- **Что не меняется.** Число шагов, расписание LR, `eval_every` и `save_every` — те же, что у
  LLaMA. LLaDA просто видит больше последовательностей за шаг, проходит данные примерно дважды
  (каждый раз с новыми масками) и считает шаг примерно вдвое дольше.
- **Где смотреть оценку.** Она записывается в `runs/<run_name>/token_matching.json`. Оценка
  эмпирическая: вызывается та же функция маскирования, что и при обучении, поэтому она остаётся
  верной и для новых схем маскирования.
- **Без неё** (по умолчанию) батчи у LLaDA такие же, как у LLaMA. На LLaMA эта настройка не влияет.

**Шаги, батчи и эпохи.**

- Один шаг оптимизатора = `micro_batch_size × grad_accum` последовательностей.
- Число шагов = `min(max_steps, epochs × ⌈строк / micro_batch_size⌉ // grad_accum_steps)`. Оно
  всегда считается по заданному `grad_accum_steps`, поэтому у LLaDA и LLaMA шагов одинаково.
- Когда данные кончаются, начинается новая эпоха, поэтому `epoch` в логах LLaDA может быть
  больше `epochs`.
- `grad_accum_steps` и `micro_batch_size` — целые числа ≥ 1 (1 = без накопления). При 0
  обучение остановится с понятной ошибкой.
- **Бюджет токенов на микробатч** (`training.max_tokens_per_micro_batch`, по умолчанию `null` — выключен).
  Строки одного шага (те же `micro_batch_size × grad_accum`) раскладываются в микробатчи так, чтобы
  «прямоугольник» строк × длина (с паддингом) не превышал бюджет: много коротких строк или несколько
  длинных. Каждый микробатч входит в шаг с весом «его строки / строки шага», поэтому градиент шага тот же,
  только проходов меньше. Подходящий бюджет для своей видеокарты подскажет
  `python cli.py vram <конфиг>` (замеряет пик памяти одного прохода на синтетических батчах растущего
  размера и печатает наибольший бюджет с запасом 15 %).
- **Бюджет токенов для оценки** (`training.eval_max_tokens_per_micro_batch`, по умолчанию `null`). То же для
  строк валидации. Оцениваются те же строки, суммы точные, поэтому метрики те же в среднем; случайные маски
  оценки ложатся иначе, так что числа не совпадут до последнего знака с запуском без бюджета. Обратного
  прохода нет, поэтому бюджет обычно больше обучающего: `python cli.py vram --eval <конфиг>`.

**Графики обучения:**

```bash
python plot_metrics.py runs/llada-instruct-lora                      # один запуск -> runs/.../metrics.png
python plot_metrics.py runs/llada-instruct-lora runs/llada-instruct-lora-llama3 --x tokens   # LLaDA vs LLaMA
python plot_metrics.py runs --x time --out plots/all.png             # все запуски; ось: step|epoch|tokens|time
```

На графиках: loss, валидационный NLL (у LLaDA — верхняя оценка), точность, LR, норма градиента,
скорость, токены с loss. В терминал печатается таблица: лучший и финальный NLL, число токенов с
loss, часы, накопление градиента.

**Онлайн-мониторинг в Weights & Biases (W&B).** Графики выше строятся по файлам, когда вы сами
запускаете `plot_metrics.py`. W&B показывает те же метрики в браузере в реальном времени, пока идёт
обучение, — удобно следить за запуском с телефона или ноутбука.

Один раз на машине:

1. Зарегистрируйтесь на https://wandb.ai (бесплатно для личного и академического использования).
2. `pip install wandb`
3. `wandb login` — команда попросит API-ключ; его можно взять на https://wandb.ai/authorize. Ключ
   сохранится в `~/.netrc`, повторять не нужно. На сервере без интерактива можно вместо этого
   задать переменную окружения `export WANDB_API_KEY=<ключ>`.
4. `python cli.py doctor` покажет строку «W&B login» — ✓, если ключ найден.

Запуск с мониторингом — добавьте настройку к любой команде обучения:

```bash
python cli.py train llada_instruct.json training.wandb.enabled=true
python cli.py train llada_instruct.json --model llama training.wandb.enabled=true
python cli.py train llada_instruct.json training.wandb.enabled=true training.wandb.group=instruct-lora \
    training.wandb.tags='["lora","deeprtl"]'
```

В терминале появится ссылка на страницу запуска. Что там будет:

- графики `train/*` (loss, acc, lr, grad_norm, tokens_per_s, …), `eval/*` (nll_bound или nll,
  ppl, acc, …) и `final_eval/*`; по оси X — шаг оптимизатора (`trainer/step`). В настройках графика
  можно выбрать другую ось, например `train/loss_tokens_total`, — так LLaDA и LLaMA сравниваются при
  равном числе токенов с loss, как `plot_metrics.py --x tokens`;
- весь конфиг запуска и семейство модели — во вкладке Overview; по ним можно фильтровать запуски;
- загрузка GPU и память — во вкладке System (W&B собирает сам).

Настройки (`training.wandb.*`):

| настройка | что делает | по умолчанию |
|---|---|---|
| `enabled` | включить | `false` |
| `project` | проект в W&B (папка для запусков) | `llada-rtl` |
| `entity` | команда или пользователь W&B; `null` — ваш аккаунт по умолчанию | `null` |
| `mode` | `online` — в реальном времени; `offline` — только на диск | `online` |
| `group` | группа запусков, например LLaDA и её LLaMA-пара под одним именем | `null` |
| `tags` | метки для фильтрации | `[]` |

Полезно знать:

- **Имя запуска в W&B = `run_name`.** Продолженное обучение (после прерывания) пишет в тот же
  запуск W&B: его id хранится в `runs/<run_name>/metrics/wandb_run_id.txt`. Строки после
  чекпоинта, с которого продолжили, будут записаны ещё раз — на графике они просто наложатся.
- **Нет интернета или не выполнен `wandb login`** — обучение не остановится: W&B перейдёт в режим
  offline и сохранит всё в `runs/<run_name>/metrics/wandb/`. Загрузить потом:
  `wandb sync runs/<run_name>/metrics/wandb/offline-run-*`.
- Любая ошибка W&B только печатает предупреждение. Файлы `metrics/*.jsonl` и `*.csv` пишутся
  всегда, и `plot_metrics.py` работает по ним как раньше.

## Какие конфиги есть

Все конфиги лежат в `mlops/configs/`. Пишите только имя файла, папку скрипт найдёт сам.

**Для обучения.** Каждый конфиг — отдельный запуск со своей папкой в `runs/`.

| конфиг | зачем |
|---|---|
| `llada_instruct.json` | основной вариант, начинайте с него |
| `llada_instruct_qlora.json` | 4-битная модель, если не хватает памяти GPU |
| `llada_1.5.json` | модель LLaDA-1.5 |
| `default.json` | Dream-Coder-7B-Base, партнёр Qwen2.5-Coder-7B (модель по умолчанию; окружение `requirements-dream.txt`) |
| `llada_base.json` | базовая (не instruct) LLaDA-8B-Base (раньше это был `default.json`) |
| `diffucoder_base.json`, `diffucoder.json`, `dream_coder.json`, `dream_coder_base.json` | DiffuCoder-7B-Base / -Instruct (`diffucoder.json` — прежняя модель по умолчанию), Dream-Coder-7B-Instruct / -Base |
| `dream_base.json` | Dream-7B-Base с партнёром Qwen2.5-7B: контроль на модели общего назначения (не для кода) |
| `llada_instruct_mixdata.json` | обучение на четырёх датасетах сразу |
| `quick_test.json` | быстрая проверка |
| `legacy_extended.json` | все прежние настройки ветки `extended`: LLaDA-8B-Base, разбиение по строкам 1 %, `min_chars` 32, все категории DeepRTL, без удаления утечек, loss на всей последовательности, уравнивание токенов, старая валидация, три последних чекпоинта. Чтобы повторить или продолжить старый запуск: `"extends": ["legacy_extended.json", "<его конфиг>"]` (его конфиг последним) |

**Только для эмбеддингов.** `rtlcoder.json` — готовая модель RTLCoder, её не обучают (см. 3_models_and_circuitnet.md).

**Варианты эмбеддингов.** Эти конфиги ничего не обучают: они используют веса `llada_instruct.json`
и меняют только способ получения вектора.

| конфиг | что меняется |
|---|---|
| `embed_function_prompt.json` | промпт про функциональность вместо PPA |
| `embed_one_word.json` | промпт «опиши одним словом» (PromptEOL) |
| `embed_code_mean.json` | классическое усреднение по токенам кода |
| `embed_multilayer.json` | несколько слоёв и несколько видов пулинга |
| `embed_fields.json` | отдельный ответ на каждое свойство (Function, Area, Power, Timing, Congestion), векторы склеены (только LLaDA) |
| `embed_robust.json` | «робастные векторы»: 8 проходов со случайно замаскированным кодом, среднее (только LLaDA) |

Сравнить стратегии на одних и тех же весах:

```bash
for v in llada_instruct embed_robust embed_one_word embed_code_mean; do python cli.py embed $v.json; done
```

Голый код без промпта и формат дообучения DeepRTL — это не отдельные конфиги, а настройки
(подробнее в 2_embedding_experiments.md):

```bash
python cli.py embed llada_instruct.json embedding.raw_code=true 'embedding.pooling=["code_mean"]' --out embeddings/raw
python cli.py embed llada_instruct.json embedding.prompt.preset=deeprtl_boiler --out embeddings/deeprtl_boiler
```

## Как менять настройки

- **Способ 1: параметры в командной строке.** Ключи пишутся через точку:
  ```bash
  python cli.py train llada_instruct.json training.lr=5e-5 training.max_steps=1000 data.subsample=50000
  python cli.py embed llada_instruct.json embedding.layers=[0.5] --out embeddings/test_layer05
  ```
- **Способ 2: свой конфиг.** В нём указываются только отличия, всё остальное берётся из `default.json`:
  ```json
  {
    "extends": "llada_instruct.json",
    "run_name": "my-experiment",
    "finetune": {"lora": {"r": 64, "alpha": 128}},
    "embedding": {"prompt": {"preset": "function"}}
  }
  ```
  Сохраните его в `mlops/configs/my.json` и запустите `python cli.py train my.json`.

Все ключи с пояснениями перечислены в таблице в разделе 9 [docs/REFERENCE.md](../REFERENCE.md). Важно: если параметры
эмбеддингов меняются через командную строку, добавляйте `--out`. Иначе результат перезапишет
папку конфига.

## Где результаты

```
runs/<run_name>/
  metrics/train.csv          loss, точность, lr, скорость, loss_tokens (токены с loss за шаг),
                             loss_tokens_total (всего), epoch, elapsed_s — по шагам
  metrics/eval.csv           nll_bound / ppl_bound (у LLaMA nll / ppl), acc, loss_tokens_total — на валидации
  token_matching.json        только LLaDA: оценённый коэффициент и итоговый grad_accum
  metrics.png                графики (после python plot_metrics.py runs/<run_name>)
  best/, final/              обученные веса (LoRA-адаптер)
  config.json                точный конфиг запуска
embeddings/<run_name>/<конфиг>/
  design_embeddings.npz      векторы дизайнов
  chunk_embeddings.npz       векторы отдельных кусков
  meta.json                  какие файлы взяты, сколько кусков, сработал ли Yosys
```

Как прочитать эмбеддинги:

```python
import numpy as np
d = np.load("embeddings/llada-instruct-lora/llada_instruct/design_embeddings.npz")
names = d["names"]       # имена дизайнов
X = d["yosys"]           # [число дизайнов, размерность]; также есть d["mean"] и d["tokens"]
sim = X @ X.T            # косинусная близость (векторы уже нормированы)
```

Три варианта вектора дизайна отличаются весами кусков при усреднении:

- `mean` — простое среднее по кускам;
- `tokens` — каждый кусок весит пропорционально числу токенов;
- `yosys` — каждый кусок весит пропорционально тому, сколько логики после синтеза он описывает.
