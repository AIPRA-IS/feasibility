import os
import sys
import torch
import spacy
import transformers
from transformers import AutoTokenizer, BitsAndBytesConfig
from accelerate import FullyShardedDataParallelPlugin, Accelerator
from torch.distributed.fsdp.fully_sharded_data_parallel import FullOptimStateDictConfig, FullStateDictConfig
from transformers import AutoModelForCausalLM
from transformers import GenerationConfig
from datasets import load_from_disk
from spacy import displacy
from spacy.tokens import Span
from omegaconf import OmegaConf
import json
from pathlib import Path
from tqdm import tqdm
from datasets import Dataset
from lib.label import get_span_variable
import pandas as pd
from huggingface_hub import login

module_path = os.path.abspath(os.path.join('..'))
if module_path not in sys.path:
    sys.path.append(module_path)

from lib.prompt import extract_json, formatting_func

MAX_NEW_TOKENS = 800
EOS_TOKEN = "</s>"
END_TOKEN = "```ENDJSON"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

transformers.logging.set_verbosity_error()

def load_model(cfg):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit= True,
        bnb_4bit_quant_type= "nf4",
        bnb_4bit_compute_dtype= torch.bfloat16,
        bnb_4bit_use_double_quant= False,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        f"{cfg.train.output}/checkpoint-best",
        padding_side="left",
        add_eos_token=True,
        add_bos_token=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    config = GenerationConfig(stop_strings=[EOS_TOKEN, END_TOKEN])

    model = AutoModelForCausalLM.from_pretrained(
        f"{cfg.train.output}/checkpoint-best",
        device_map='auto',
        config=config,
        quantization_config=bnb_config if cfg.model.quantization == True else None,
    )

    fsdp_plugin = FullyShardedDataParallelPlugin(
        state_dict_config=FullStateDictConfig(offload_to_cpu=False, rank0_only=False),
        optim_state_dict_config=FullOptimStateDictConfig(offload_to_cpu=False, rank0_only=False),
    )
    accelerator = Accelerator(fsdp_plugin=fsdp_plugin)
    model = accelerator.prepare_model(model)

    return model, tokenizer


def inference(model, tokenizer, inputs):
    eval_prompts = formatting_func(inputs)
    model_input = tokenizer(eval_prompts, return_tensors="pt", truncation=True, padding=True).to(DEVICE)

    model.eval()
    with torch.no_grad():
        out = model.generate(**model_input, repetition_penalty=1.15, max_new_tokens=MAX_NEW_TOKENS)
        out = out[:, model_input.input_ids.shape[1]:]

        result = tokenizer.batch_decode(out, skip_special_tokens=True)
        
    return result

def render(doc, id):
    options = options={
        'colors': {
            'Unfallart': '#7aecec',
            'Unfallort': '#bfeeb7',
            'Tätigkeit': '#feca74',
            'Produkt': '#ff9561',
            'Sportart': '#aa9cfc',
            'Transportmittel': '#c887fb'
        }
    }

    html_act = displacy.render(doc, style="span", options=options | {'spans_key': 'actual'}, jupyter=False)
    html_pred = displacy.render(doc, style="span", options=options | {'spans_key': 'predicted'}, jupyter=False)

    template = f"""
    <tr>
        <td>{id}</td>
        <td>{html_act}</td>
        <td>{html_pred}</td>
    </tr>
    """

    return template

def find(lst, a, b):
    return [i for i, x in enumerate(lst) if x >= a and x <= b]

def get_spans(inputs, results_json):
    outputs = []

    for original, predicted in zip(inputs, results_json):
        text = original['text']
        nlp = spacy.blank("de")
        doc = nlp(original['text'])
    
        doc.spans["actual"] = get_spacy_spans(doc, original['tags'], text)
        doc.spans["predicted"] = get_spacy_spans(doc, predicted['tags'], text)

        outputs.append(render(doc, original['_input_hash']))
    return outputs

def get_spacy_spans(doc, labels, text):
    spans = []
    for label in labels:
        if isinstance(label, dict):
            if 'text' not in label.keys():
                continue
            if 'variable' not in label.keys():
                print('WARNING: variable not available', label)
                continue
            s_tokens = [token.idx for token in doc]
            start_index = text.find(label['text'])
            end_index = start_index + len(label['text']) + 1

            token_positions = find(s_tokens, start_index, end_index)

            start_token = token_positions[0]
            end_token = token_positions[-1]

            new_span = Span(doc, start_token, end_token, label['variable'])

            spans.append(new_span)

    return spans

def chunks(ds, n):
    max_index = len(ds)
    for i in range(0, len(ds), n):
        yield ds.select(range(i, min(i+n, max_index)))

def write_quantitative_comparison(cfg, inputs, results_json):
    outputs = get_spans(inputs, results_json)
    content = '\n'.join(outputs)
    template = f"""
    <head>
        <style>
            body {{
                font-family: ui-sans-serif, system-ui, sans-serif, "Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol", "Noto Color Emoji";
            }}

            table {{
                text-align: left;
                border-collapse: collapse;
            }}

            th,td {{
                border: 1px solid darkgray;
                padding: 4px 8px;
                vertical-align: top;
            }}
        </style>
    </head>
    <body>
        <table>
            <thead>
                <tr>
                    <th>Hash</th>
                    <th>Actual</th>
                    <th>Predicted</th>
                </tr>
            </thead>
            <tbody>
                {content}
            </tbody>
        </table>
    </body>
    """

    output_path = Path(f"{cfg.eval.output}/quantitative-comparison.html")
    output_path.open("w", encoding="utf-8").write(template)

def write_json_results(cfg, inputs, results_json):
    output_path = Path(f"{cfg.eval.output}/results.json")
    with output_path.open("w", encoding="utf-8") as file:
        file.write(json.dumps(list(zip(inputs, results_json)), indent=2)
    )

def load_test_set(cfg):
    f = open(cfg.prepare.labels)
    label_list = json.load(f)
    
    df = pd.read_json(cfg.eval.test_set, lines=True, orient='records')
    df['spans'] = df['spans'].apply(lambda d: d if isinstance(d, list) else [])
    df['tags'] = df.apply(lambda x: list(map(lambda y: get_span_variable(y, label_list, x), x['spans'])), axis=1)
    
    return Dataset.from_pandas(df[['_input_hash', 'text', 'tags']])

def eval():
    cfg = OmegaConf.load("params.yaml")

    # login()

    if not os.path.exists(cfg.eval.output):
        os.makedirs(cfg.eval.output)

    ds = load_test_set(cfg)
    model, tokenizer = load_model(cfg)
    batches = chunks(ds, 25)

    results = []
    inputs = []
    for batch in tqdm(batches):
        pred = inference(model, tokenizer, batch)
        results.extend(pred)
        inputs.extend(batch)
    results

    results_json = list(map(lambda r: extract_json(r), results))

    write_json_results(cfg, inputs, results_json)
    write_quantitative_comparison(cfg, inputs, results_json)

if __name__ == "__main__":
    eval()