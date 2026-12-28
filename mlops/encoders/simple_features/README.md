# mlops/encoders/simple_features/ — classical RTL features (baselines)

Non-neural features of RTL designs, to compare against the LLaDA / LLaMA embeddings on the same
designs and probes, or to concatenate with them. There are three independent extractors behind one
interface.

| file | contents |
|---|---|
| `verilog_lex.py` | shared parsing: comment stripping, lexer, modules / headers / declarations / instances / always blocks, parameter-aware widths |
| `base.py` | the `Extractor` interface, design loading, the 37-keyword list |
| `keyword_counts.py` | `KeywordCounts` |
| `token_features.py` | `TokenFeatures` (identifier normalization, BPE, frequencies, z-score, PCA) |
| `hardware_stats.py` | `HardwareStats` (regex backend; dispatches to `sog.py` for the Yosys backend) |
| `combinators.py` | `Concat`, `Standardized` |
| `sog.py` | Yosys backend of `HardwareStats`: netlist → simple operator graph → MasterRTL-style features |
| `run.py` | `cli.py experiments --simple` (the experiment) and `cli.py features fit/extract/validate` (single steps) |

## Quick start

The experiment (same place and index format as the embedding experiments):

```bash
python cli.py experiments --simple                     # fit TokenFeatures if needed, extract all, validate
python cli.py experiments --simple --list              # the four extractors
python cli.py experiments --simple --extractors keywords,hw_regex --only FIR_filter,ac97_top
python cli.py experiments --simple llada_instruct.json simple_features.tokens.top_k=256 --refit --out embeddings/experiments/inhouse/simple_k256
```

Results in `embeddings/experiments/inhouse/simple_features/`:

```
README.md                             table: extractor -> description, dims, time, Yosys status
experiment.json                       the same, machine-readable, plus settings
all_designs.npz                       names + "<extractor>__features" / "<extractor>__feature_names"
<extractor>/design_features.npz       names, features [designs x d], feature_names (+ yosys_ok)
<extractor>/meta.json                 settings, per-design notes (Yosys errors)
validation.md                         regex vs Yosys Spearman table
```

```python
import numpy as np
d = np.load("embeddings/experiments/inhouse/simple_features/all_designs.npz")
d["names"], d["hw_yosys__features"], d["hw_yosys__feature_names"]
```

The fitted TokenFeatures is stored like trained weights, outside the experiment folder:
`features/token_features.pkl` (`simple_features.out_dir`, with fit statistics in `.json`).

Building blocks, if you need single steps:

```bash
python cli.py features fit            # only fit TokenFeatures (DeepRTL + VeriGen modules)
python cli.py features extract --extractors hw_regex --out features/regex_only
python cli.py features validate       # only the regex vs Yosys table
```

Extractor names for `--extractors`: `keywords`, `tokens`, `hw_regex`, `hw_yosys`.

## The extractors

### `KeywordCounts`: what language constructs are used

- **Output:** raw counts of **37** curated keywords (`module`, `always`, `if`, `case`, `posedge`, `generate`, `function`, `assign`, …) after removing comments. No normalization.
- **Designs:** the counts are taken on the concatenated design text.

### `TokenFeatures`: structure-only lexical statistics (LSA-style, trained)

The idea follows token-based clone detection (CCFinder): anonymize names, keep the structure. Then
latent semantic analysis: term frequencies → standardization → PCA.

1. **Strip comments and rename what is defined in the code:**
   - header parameters and ports → `a, b, c, …`;
   - internally declared names (wires, regs, parameters, functions, instances, labels) → `I_a, I_b, …`;
   - modules → `m1, m2, …`;
   - named connections `.p(…)` of a defined child → the child's letter.

   The naming restarts in each module. Everything **not defined in the code keeps its name**: library cells, IP, their ports, implicit nets, `$system` tasks, macros.
2. **Numbers:** count them as `NUMBER`, then delete them. Whitespace disappears, because the code is now a token list.
3. **Tokenize:** renamed names are **atomic tokens** (each exactly one token, by construction). Everything else goes through a **BPE** tokenizer trained on the training modules.
4. **Frequencies:** `[37 keywords | NUMBER | top-k tokens]`, divided by the module's number of lexical tokens N.
5. **Standardize and reduce:** z-score with the training mean and std, then **PCA** keeping 95 % of the variance, then append **`log N`** (module size) as the last feature.
6. **Designs:** split into modules, transform each, then take a weighted average. `module_weights` is `mean` (default), `tokens` or `yosys`. Steps 5 and 6 are affine, so averaging before or after them gives the same result.

**Training data** must include multi-module code:

- **Sources:** DeepRTL plus VeriGen files by default, through the repo's data pipeline (filters, dedup, train split).
- **Unit:** each file is renamed in its own context.
- **Balance:** files are binned by module count (1, 2, 3–4, 5–8, 9+), and every bin gets at least 10 % of the modules where available.
- **Inspection:** `explain()` lists the input features with the largest loadings on each principal component.

### `HardwareStats`: hardware quantities, two backends

**`regex`** works on any code and gives word-level statistics:

- **Registers and memory:** `total_dff_bits` (regs assigned in clocked blocks), `memory_bits`, `num_registers`.
- **Blocks:** clocked and combinational block counts.
- **Ports:** input, output and inout bits.
- **Operators:** add/sub, mul, div/mod, logic, boolean, shifts and comparators, counted only in code that becomes hardware. Declaration ranges, parameters, loop headers and sensitivity lists are excluded, and the assignment `<=` is told apart from the comparison `<=`.
- **Mux branches:** case items + ifs + ternaries.
- **Other:** assigns, instances, `unresolved_widths`.
- **Widths** are evaluated with parameters and `$clog2`.
- **Designs:** the default `hierarchy: flatten` sums over the instance tree with parameter overrides, so a module instantiated 8 times counts 8×. Port bits come from the top module only.

**`yosys`** gives MasterRTL-style features of the **simple operator graph** (SOG), for designs that synthesize:

- **Why Yosys:** MasterRTL (Fang et al., ICCAD 2023 / TCAD 2024) defines its features on a bit-level graph of AND / OR / XOR / NOT / MUX / register nodes. Getting there needs a synthesis front end: elaborate parameters and generate loops, turn `always` blocks into registers and multiplexers, bit-blast word-level operators (a 32-bit `+` becomes about 150 gates, a 4-bit one about 20), flatten the hierarchy, and propagate constants.
- **No technology library:** Yosys does all of this, and `abc -g AND,OR,XOR,MUX` maps onto abstract gates.
- **Features:**
  - node counts per type and memory bits (area-type);
  - fan-out statistics over gates and registers, and the mean gate fan-in;
  - register-to-register / IO path depths (max and percentiles), a fan-out-based critical-path delay `Σ(1 + α·fanout)`, and the node types on the critical path (timing-type);
  - `fanout_weighted_nodes`, a vector-less activity proxy (not power: toggle rates need simulation);
  - with `simple_features.hardware.liberty` set (e.g. a sky130 `.lib`): cell-area-weighted `area_comb / area_seq / area_total`. Path delays stay unit-based.
- **Cache and fallback:** results are cached in `cache/sog/`. If Yosys fails, `yosys_ok = 0`, the values the regex backend can provide (DFF bits, memory bits, port bits) are filled in, and the rest is NaN.

Without Yosys, only the regex backend is left. It is width-blind (a 4-bit and a 32-bit adder count the same), has no graph and therefore no timing-type features, and has to guess which regs are flip-flops. The SOG features are *tool-assisted* (logic elaboration, no technology mapping or placement), so label them that way in a paper. They are a strong baseline to beat.

### Combining

```python
from mlops.encoders.simple_features import TokenFeatures, HardwareStats, KeywordCounts, Concat, Standardized

feats = Concat([TokenFeatures.load("features/token_features.pkl"),
                Standardized(HardwareStats(backend="yosys"), log=True)])
feats.parts[1].fit(designs=train_design_folders)          # log1p + z-score for the raw hardware values
x = feats.extract_design("cache/RTL-Dataset/designs/FIR_filter")
names = feats.feature_names()                              # "tok/pc_0", ..., "std(sog/sog_dff)", ...
```

Each part keeps its own design-level rule: `TokenFeatures` averages over modules, while `HardwareStats` sums over the hierarchy.

Single code strings work too: `KeywordCounts().extract(code)`, `HardwareStats().extract(code)`.

## Config (`simple_features` section of `mlops/configs/default.json`)

| key | default | meaning |
|---|---|---|
| `out_dir` | `features` | output folder |
| `extractors` | all four | what `extract` / `all` compute |
| `tokens.train_sources` | `["deeprtl", "verigen"]` | fitting corpus (any `data.sources` entries) |
| `tokens.max_chars` | 60000 | text-level length limit for fitting (multi-module files are long) |
| `tokens.vocab_size` / `top_k` | 8000 / 512 | BPE vocabulary, number of counted tokens |
| `tokens.variance` / `n_components` | 0.95 / null | PCA size |
| `tokens.max_modules`, `module_count_bins`, `min_bin_share` | 300000, `[1,2,3,5,9]`, 0.1 | balanced multi-module sampling |
| `tokens.module_weights` | `mean` | design aggregation: `mean`, `tokens` or `yosys` |
| `tokens.log_size` | true | append log of the module's token count |
| `hardware.hierarchy` | `flatten` | regex design level: `flatten` or `text` |
| `hardware.liberty` | null | optional `.lib` for area-weighted SOG features |
| `hardware.alpha_fanout` | 0.1 | fan-out slope of the unit delay model |
| `hardware.timeout_s`, `cache_dir` | 900, `<data.cache_dir>/sog` | Yosys limits and cache |

## Validation on RTL-Dataset (61 designs)

`python cli.py features validate` compares the cheap regex estimates with the Yosys SOG values.
53 of 61 designs synthesized, giving these Spearman ρ:

| regex feature | Yosys SOG feature | ρ |
|---|---|---|
| `input_bits` | `num_input_bits` | 0.99 |
| `output_bits` | `num_output_bits` | 0.98 |
| `total_dff_bits` | `sog_dff` | 0.88 |
| `memory_bits` | `memory_bits` | 0.61 |
| `num_add_sub` | `sog_xor` | 0.59 |
| `num_mux_branches` | `sog_mux` | 0.52 |
| `num_mul` | `sog_and` | 0.50 |
| `num_logic_ops` | `sog_nodes` | 0.50 |

- **Port and register sizes** are reliable from regex alone.
- **Operator counts** only track the bit-level logic moderately, because they ignore operand widths. This is the reason to use the Yosys backend for PPA-type questions.

**The 8 failures and their causes:**

| designs | cause | type |
|---|---|---|
| `fftmain`, `ifftmain` | `.hex` files are missing from the dataset | dataset |
| `nova` | an absolute Windows path in `$readmemh` | dataset |
| `gost_28147_89` | a module `` `include``d inside another module | dataset |
| `mpeg2video` | a Xilinx FIFO wrapper that `$stop`s on purpose | vendor code |
| `ddr3_top` | a dynamic range select that Yosys does not support | Yosys limitation |
| `MIPS32_Processor`, `fpu` | exceeded 900 s with the WebAssembly Yosys (`yowasp-yosys`) | a native `yosys` is much faster |

## Limitations

- **Heuristic parsing.** The regex parser does not fully handle generate blocks with computed names, macros that hide declarations, or SystemVerilog interfaces / structs. Instances inside generate loops count once.
- **Macros are only partly expanded.** Object-like `` `define`` values are used in widths and parameters, but `` `ifdef`` branches are not evaluated (the last definition wins) and function-like macros are ignored.
- **`memory_bits` differs between backends.** The regex backend counts all arrays; Yosys turns small register-like arrays (e.g. filter taps) into flip-flops, so `sog_dff` includes them.
- **Designs that don't synthesize** (missing includes or files) fall back to regex values with `yosys_ok = 0`.
