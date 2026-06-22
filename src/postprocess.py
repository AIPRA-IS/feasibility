import os
import sys
import json
import torch
from transformers import AutoModel
from numpy.linalg import norm
from omegaconf import OmegaConf
from pathlib import Path
from collections import defaultdict 
from lib.label import is_label_valid, flatten_labels

module_path = os.path.abspath(os.path.join('..'))
if module_path not in sys.path:
    sys.path.append(module_path)

from metrics.classification import Classification
from lib.label import validate_label_tree

def save_as_json(cfg, file_name, obj):
    output_path = Path(f"{cfg.postprocess.output}/{file_name}.json")
    output_path.open("w", encoding="utf-8").write(json.dumps(obj, indent=2))


def calculate_label_validation(cfg, results, level = 'variable'):
    f = open(cfg.prepare.labels)
    label_list = json.load(f)
    
    total = 0
    correct = 0
    hallucinations = []
    for _, pred in results:
        for tag in pred['tags']:
            total += 1

            if is_label_valid(label_list, tag, level):
                correct += 1
            else:
                hallucinations.append(tag)
            
    return correct / total * 100, hallucinations

cos_sim = lambda a,b: (a @ b.T) / (norm(a)*norm(b))


def postprocess():
    cfg = OmegaConf.load("params.yaml")

    if not os.path.exists(cfg.postprocess.output):
        os.makedirs(cfg.postprocess.output)

    f = open(f"{cfg.eval.output}/results.json")
    results_json = json.load(f)


    label_validity_l1, hallucinations_l1 = calculate_label_validation(cfg, results_json, 'label_l1')
    # print(hallucinations_l1)
    print(label_validity_l1)

    f = open(cfg.prepare.labels)
    label_list = json.load(f)
    l1_labels = get_labels_by_level_1(label_list)
    # print(l1_labels)

    l1_labels_name = list(map(lambda l1: l1['name'], l1_labels))
    print(l1_labels_name)

    model = AutoModel.from_pretrained('jinaai/jina-embeddings-v2-base-de', trust_remote_code=True, torch_dtype=torch.bfloat16)


                          
    # TODO: Get all l1 labels
    # TODO: Create embeddings from all l1 labels
    # TODO: Create embedding from the hallucations

    # TODO: Compare the distances for all hallucination embeddings to all l1 labels embeddings
    # TODO: For each hallucination get the closest label embedding

    for hallucination in hallucinations_l1:
        print(hallucination)



if __name__ == "__main__":
    postprocess()