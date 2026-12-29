"""Built-in training datasets: short name -> how to turn rows into (prompt, response).

Keys: ``hf_id`` or ``path``; optional ``subset``/``split``; ``prompt`` and ``response``
(Python format strings over the columns); optional ``json_fields`` and ``where``.
See docs/DATASETS.md for sources, sizes, licences and references.
"""
DATASET_REGISTRY = {
    # 579k rows: Verilog completion from description+header, and code -> description.
    "deeprtl": {"hf_id": "liuyi2000/deeprtl_finetuning_dataset",
                "prompt": "{instruction}\n\n{input}", "response": "{output}"},
    # 11k modules with multi-grained descriptions (prompt already includes the module header).
    "mg_verilog": {"hf_id": "GaTech-EIC/MG-Verilog",
                   "prompt": "{description[detailed_global_summary]}", "response": "{code}"},
    # 692k modules with description, quality rank (0-20) and compile status; CC BY-NC-SA.
    "pyranet": {"hf_id": "bnadimi/PyraNet-Verilog", "json_fields": ["description"],
                "prompt": "Write a Verilog module that implements the following description.\n\n"
                          "{description[description]}",
                "response": "{code}",
                "where": "int(description['rank']) >= 15 and str(description['compile_status']).startswith('No error')"},
    # 131k permissively licensed modules with LLM-written functional descriptions (code -> description).
    "openrtlset": {"hf_id": "ESCAD/OpenRTLSet",
                   "prompt": "Generate a simple yet accurate functional description for the given Verilog code.\n\n"
                             "{full_code}",
                   "response": "{llm_response}"},
    # 20k specification -> reference module pairs (formally checked reference designs).
    "verithoughts": {"hf_id": "wilyub/VeriThoughtsTrainSet", "prompt": "{question}", "response": "{ground_truth}"},
    # 126k OriGen instructions with reference solutions and testbenches.
    "origen": {"hf_id": "LLM4Code/expanded_origen_126k", "prompt": "{Instruction}", "response": "{canonical_solution}"},
    # 109k raw GitHub Verilog files (VeriGen) - unconditional code, best with objective.loss_scope "full".
    "verigen": {"hf_id": "shailja/Verilog_GitHub", "prompt": "", "response": "{text}"},
}
