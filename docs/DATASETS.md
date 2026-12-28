# RTL datasets

This file lists the datasets the training pipeline can use out of the box, how each is turned
into `(prompt, response)` pairs, and the notable datasets that are *not* integrated (and why).
Sizes and licences were checked on the Hugging Face pages in October 2026; **check the licence
yourself before any non-research use.**

## Using a dataset

List registry names (or full specs) in `data.sources` of your config; sources are concatenated,
then cleaned, deduplicated and split together:

```json
"data": {"sources": ["deeprtl", "openrtlset", "mg_verilog", "verithoughts"]}
```

The preset `mlops/configs/llada_instruct_mixdata.json` does exactly this.

A source is turned into training text by Python format strings over its columns:

| key | meaning |
|---|---|
| `hf_id` / `path` | Hugging Face dataset id, or a local `.jsonl/.json/.csv/.parquet` file |
| `subset`, `split` | optional HF config name and split (default `train`) |
| `prompt` | user message, e.g. `"{instruction}\n\n{input}"`; `""` = raw code without a prompt |
| `response` | the text the model learns to produce, e.g. `"{output}"` |
| `json_fields` | columns that hold JSON text; they are parsed first so `{description[rank]}` works |
| `where` | Python expression over the row; rows where it is false are skipped |

Add your own without touching code:

```json
"sources": ["deeprtl",
            {"path": "my_designs.jsonl", "prompt": "Describe this module.\n\n{code}", "response": "{summary}"},
            {"registry": "pyranet", "where": "int(description['rank']) >= 18"}]
```

(`registry` starts from a built-in entry and overrides some of its keys; with both, `path` wins.) A local copy
of DeepRTL must be written `{"registry": "deeprtl", "path": ...}` so that `data.deeprtl` applies to it; a source
that is not declared DeepRTL but has DeepRTL's instructions stops the run (`mlops/data/prepare.py`).
A guide in Russian to every data option: [Ru/8_datasets.md](Ru/8_datasets.md). To give a dataset a
short name, add it to `DATASET_REGISTRY` in `mlops/data/registry.py`.

The prompt is then wrapped in the prompt style (Alpaca for base models, the chat template for
instruct models), the response gets an EOS, and `objective.loss_scope` decides which tokens are
trained (`full` = prompt and response, `response` = response only).

All selection happens on text before tokenization (`data.max_chars`, filters, dedup, split), so
**LLaDA and the LLaMA baseline train and validate on the same rows**.

## Integrated datasets

| name | rows | task as used here | licence |
|---|---|---|---|
| `deeprtl` (default) | 579k | description + module header → code; code → description (6 instruction types) | see dataset page |
| `openrtlset` | 131k | code → LLM-written functional description | Apache-2.0 (per-row source licence in `lic_name`) |
| `pyranet` | 692k (filtered to rank ≥ 15, compiles) | description → code | **CC BY-NC-SA 4.0** (non-commercial) |
| `mg_verilog` | 11k | detailed description + header → code | MIT |
| `verithoughts` | 20k | specification → reference module | MIT |
| `origen` | 126k | instruction → reference solution | not stated on the page |
| `verigen` | 109k files | raw Verilog (no prompt) | MIT (dataset tag); files keep their original GitHub licences, some copyleft |

### `deeprtl` — DeepRTL fine-tuning set
- **Source:** [liuyi2000/deeprtl_finetuning_dataset](https://huggingface.co/datasets/liuyi2000/deeprtl_finetuning_dataset). Columns: `instruction` (6 distinct), `input`, `output`.
- **What it is:** Verilog modules from GitHub with descriptions written by GPT-4 at several granularities. The task types are "complete the code from description + header" and "describe this code". Bidirectional code ↔ description data is the best fit for an encoder, which is why it is the default.
- **Caveats:** it contains many sky130 standard-cell wrappers and testbenches. Our filters keep 10 % of the cells (`stdcell_keep_prob`) and drop testbenches.
- **Three categories, two directions:** the six instructions are `line_level` (one line of code ↔ a short description; ~99k rows), `functional` (a module ↔ a short functional description) and `specs` (a module ↔ a detailed logical description), each as code → text and text (+ module header) → code. `data.deeprtl` chooses the categories (default: functional and specs; line rows are off), their shares and an optional curriculum (`mlops/data/deeprtl/`). Each module appears in four rows, which the default split keeps on one side.
- **Reference:** Liu et al., *DeepRTL: Bridging Verilog Understanding and Generation with a Unified Representation Model*, ICLR 2025. [code](https://github.com/PeterLau61/DeepRTL)

### `openrtlset` — OpenRTLSet
- **Source:** [ESCAD/OpenRTLSet](https://huggingface.co/datasets/ESCAD/OpenRTLSet). Columns: `ioheader`, `verilog_code`, `full_code`, `llm_response`, `Repo_url`, `lic_name`, `children_index`.
- **What it is:** 131k modules from permissively licensed GitHub repositories, plus VHDL→Verilog translations and HLS-generated modules. Each module comes with a DeepSeek-R1-written functional description.
- **Used as:** code → description, phrased like DeepRTL's "describe" instruction. The best addition for a code *encoder*.
- **Reference:** Wang et al., *OpenRTLSet: A Fully Open-Source Dataset for Large Language Model-based Verilog Module Design*, [arXiv:2606.10285](https://arxiv.org/html/2606.10285). [code](https://github.com/UIUC-ChenLab/OpenRTLSet)

### `pyranet` — PyraNet-Verilog
- **Source:** [bnadimi/PyraNet-Verilog](https://huggingface.co/datasets/bnadimi/PyraNet-Verilog). Columns: `code`, `description` (a JSON string with `description`, `rank` 0–20, `complexity`, `compile_status`, `compile_results`).
- **Used as:** description → code. By default only rows with `rank >= 15` that compile without errors are kept (`where` in the registry). Change the threshold with `{"registry": "pyranet", "where": "..."}`.
- **Caveat:** non-commercial licence.
- **Reference:** Nadimi, Boutaib & Zheng, *PyraNet: A Multi-Layered Hierarchical Dataset for Verilog*, DAC 2025, [arXiv:2412.06947](https://arxiv.org/abs/2412.06947).

### `mg_verilog` — MG-Verilog
- **Source:** [GaTech-EIC/MG-Verilog](https://huggingface.co/datasets/GaTech-EIC/MG-Verilog). Columns: `code`, `description` (dict with `high_level_global_summary`, `detailed_global_summary`, `block_summary`). Each summary already contains an instruction and ends with the module header.
- **Used as:** `detailed_global_summary` → code. Swap in another granularity with `{"registry": "mg_verilog", "prompt": "{description[block_summary]}"}`.
- **Reference:** Zhang et al., *MG-Verilog: Multi-grained Dataset Towards Enhanced LLM-assisted Verilog Generation*, LAD 2024.

### `verithoughts` — VeriThoughts training set
- **Source:** [wilyub/VeriThoughtsTrainSet](https://huggingface.co/datasets/wilyub/VeriThoughtsTrainSet). Columns: `question`, `ground_truth`, `generated_verilog`, `verified`, `reasoning_trace`.
- **Used as:** specification (`question`) → reference module (`ground_truth`). The reasoning traces are not used, because they describe the generator model's reasoning rather than the hardware.
- **Reference:** Yubeaton et al., *VeriThoughts: Enabling Automated Verilog Code Generation using Reasoning and Formal Verification*, 2025, [arXiv:2505.20302](https://arxiv.org/html/2505.20302v3).

### `origen` — OriGen data, expanded by VeriCoder
- **Source:** [LLM4Code/expanded_origen_126k](https://huggingface.co/datasets/LLM4Code/expanded_origen_126k). Columns: `Instruction`, `Response`, `canonical_solution`, `test`.
- **Used as:** instruction → `canonical_solution`.
- **Caveat:** the page has no dataset card or licence.
- **Reference:** Wei et al., *VeriCoder: Enhancing LLM-Based RTL Code Generation through Functional Correctness Validation*, 2025, [arXiv:2504.15659](https://arxiv.org/abs/2504.15659). Original data: Cui et al., *OriGen*, 2024.

### `verigen` — VeriGen GitHub corpus
- **Source:** [shailja/Verilog_GitHub](https://huggingface.co/datasets/shailja/Verilog_GitHub). One column, `text` (a whole file).
- **Used as:** raw code with no prompt, i.e. continued pre-training on Verilog. Files longer than `data.max_chars` are dropped.
- **Reference:** Thakur et al., *VeriGen: A Large Language Model for Verilog Code Generation*, ACM TODAES 2024.
- **Licence:** the dataset is tagged MIT, but its files are scraped from GitHub and keep their authors' licences (some GPL/LGPL). Training on it is common research practice. Don't redistribute the raw files; share the config instead. For a permissive-only corpus use `openrtlset`.

## Notable datasets not integrated

| dataset | why not (yet) |
|---|---|
| RTLCoder-Data (27k, [GitHub](https://github.com/hkust-zhiyao/RTL-Coder)) | JSON on GitHub, not on the Hub. Easy to add as a local `path` source. |
| RTL-Repo ([ahmedallam/RTL-Repo](https://huggingface.co/datasets/ahmedallam/RTL-Repo)) | Repository-level code completion with very long contexts. |
| CodeV-R1, ReasoningV, VeriReason | Small reasoning / RL datasets for code *generation*. |
| DeepCircuitX | Repository-level RTL with **PPA labels**, distributed via Google Drive. A good candidate for evaluating the embeddings. |
| VerilogEval, RTLLM, CVDP | **Benchmarks.** Never train on them. If you report results on them, check the training sets for overlap. |

## Designs to embed

`python cli.py embed` embeds the multi-file designs of
[NZheludkov/RTL-Dataset](https://github.com/NZheludkov/RTL-Dataset/tree/main/designs) (62 designs
with `config.tcl` naming the top module). Any folder with the same layout (`<design>/rtl/**/*.v`,
optional `config.tcl`) works via `--designs`.

## Further reading

A survey with tables of most of these datasets: *Large Language Model for Verilog Code
Generation: Literature Review and the Road Ahead*, [arXiv:2512.00020](https://arxiv.org/html/2512.00020v2).
