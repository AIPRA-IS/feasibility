import os
import sys
import torch
import argparse
import time
import spacy
import transformers
from transformers import AutoTokenizer, BitsAndBytesConfig
from accelerate import FullyShardedDataParallelPlugin, Accelerator
from torch.distributed.fsdp.fully_sharded_data_parallel import FullOptimStateDictConfig, FullStateDictConfig
from transformers import AutoModelForCausalLM
from transformers import GenerationConfig
from spacy import displacy
from spacy.tokens import Span
from omegaconf import OmegaConf
import json
from pathlib import Path
from tqdm import tqdm
from datasets import Dataset
import pandas as pd
from prodigy.util import set_hashes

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
        f"{cfg.inference.model}/checkpoint-best",
        padding_side="left",
        add_eos_token=True,
        add_bos_token=True,
        quantization_config=bnb_config if cfg.model.quantization == True else None,
    )
    tokenizer.pad_token = tokenizer.eos_token
    config = GenerationConfig(stop_strings=[EOS_TOKEN, END_TOKEN])

    model = AutoModelForCausalLM.from_pretrained(
        f"{cfg.inference.model}/checkpoint-best",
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
    print('start inference')
    model_input = tokenizer(eval_prompts, return_tensors="pt", truncation=True, padding=True).to(DEVICE)

    model.eval()
    with torch.no_grad():
        out = model.generate(**model_input, repetition_penalty=1.15, max_new_tokens=MAX_NEW_TOKENS)
        out = out[:, model_input.input_ids.shape[1]:]

        result = tokenizer.batch_decode(out, skip_special_tokens=True)
        
    return result

def chunks(ds, n):
    max_index = len(ds)
    for i in range(0, len(ds), n):
        yield ds.select(range(i, min(i+n, max_index)))

def write_json_results(cfg, inputs, results_json, name):
    output_path = Path(f"{cfg.inference.output}/{name}")
    with output_path.open("w", encoding="utf-8") as file:
        file.write(json.dumps(list(zip(inputs, results_json)), indent=2)
    )

def load_samples(cfg, args):
    df = pd.read_excel(cfg.inference.input)
    df['text'] = df['Anamnese']
    df['hash'] = df.apply(lambda x: set_hashes({"text":x['text']})['_input_hash'], axis=1)

    start = args.offset
    stop = min(args.offset + args.length, len(df) - 1)

    samples = df[['hash', 'text']].to_dict('records')

    return Dataset.from_list(samples[start:stop])

def eval():
    cfg = OmegaConf.load("params_inference.yaml")

    parser = argparse.ArgumentParser()
    parser.add_argument("--offset", type=int, help="Dataset offset", default=0)
    parser.add_argument("--length", type=int, help="Dataset length", default=1)

    args = parser.parse_args()

    if not os.path.exists(cfg.inference.output):
        os.makedirs(cfg.inference.output)

    ds = load_samples(cfg, args)
    print('Load Model')
    model, tokenizer = load_model(cfg)
    print('Load Batches')
    batches = chunks(ds, 1)
    print(f'Loaded {len(list(batches))} Batches')

    i = 0
    for batch in batches:
        print(i)
        pred = inference(model, tokenizer, batch)
        results_json = list(map(lambda r: extract_json(r), pred))
        write_json_results(cfg, batch, results_json, f"{args.offset}-{args.offset+args.length}_batch-{i:04}_results.json")
        i += 1

if __name__ == "__main__":
    eval()