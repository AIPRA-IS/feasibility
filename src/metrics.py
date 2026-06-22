import os
import sys
import json
from omegaconf import OmegaConf
from pathlib import Path
from collections import defaultdict 
from lib.label import is_label_valid

module_path = os.path.abspath(os.path.join('..'))
if module_path not in sys.path:
    sys.path.append(module_path)

from metrics.classification import Classification
from lib.label import validate_label_tree

def def_value(): 
    return {
        'accuracy': 0,
        'f1': 0
    }

def save_as_json(cfg, file_name, obj):
    output_path = Path(f"{cfg.metrics.output}/{file_name}.json")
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
                if level not in tag:
                    print('ERROR: Level does not exist', level, tag)
                else:
                    hallucinations.append(f"{tag['variable']}.{tag[level]}")
            
    return correct / total * 100, hallucinations



def metrics():
    cfg = OmegaConf.load("params.yaml")

    if not os.path.exists(cfg.metrics.output):
        os.makedirs(cfg.metrics.output)

    f = open(f"{cfg.eval.output}/results.json")
    results_json = json.load(f)

    cls = Classification()

    cm_by_variable = cls.compute_by_level(results_json, 'variable')
    metrics_by_variable = defaultdict(def_value) 
    for key in cm_by_variable.keys():
        metrics_by_variable[key]['accuracy'] = cls.accuracy(cm_by_variable[key])
        metrics_by_variable[key]['f1'] = cls.f1(cm_by_variable[key])
    metrics_by_variable = dict(sorted(metrics_by_variable.items(), key=lambda item: item[1]['f1'], reverse=True))
    save_as_json(cfg, 'metrics_by_variable', metrics_by_variable)

    # cm_by_l1 = cls.compute_by_level(results_json, 'label_l1')
    # metrics_by_label = defaultdict(def_value) 
    # for key in cm_by_l1.keys():
    #     metrics_by_label[key]['accuracy'] = cls.accuracy(cm_by_l1[key])
    #     metrics_by_label[key]['f1'] = cls.f1(cm_by_l1[key])

    # metrics_by_label = dict(sorted(metrics_by_label.items(), key=lambda item: item[1]['f1'], reverse=True))
    # save_as_json(cfg, 'metrics_by_label', metrics_by_label)


    # TODO: Filter all hallucinations => Count how many there are
        # Count hallucinations per level

    # TODO: Groupe L1 average per variable
        # Compute score per l1
        # Group by variable
        # Compute average per variable
    # TODO: Compute L2 average
    # TODO: Compute L3 average => Ignore UNKNWON (if set in the test set)



    # label_validity_l1, hallucinations_l1 = calculate_label_validation(cfg, results_json, 'label_l1')
    # label_validity_l2, hallucinations_l2 = calculate_label_validation(cfg, results_json, 'label_l2')
    # label_validity_l3, hallucinations_l3 = calculate_label_validation(cfg, results_json, 'label_l3')

    # cm_label_l1 = cls.compute(results_json, 'label_l1')
    # cm_label_l2 = cls.compute(results_json, 'label_l2')
    # cm_label_l3 = cls.compute(results_json, 'label_l3')
    cm_text = cls.compute(results_json, 'text')
    cm_var = cls.compute(results_json, 'variable')

    print('Variable F1:             ', cls.f1(cm_var))
    print('Variable ACC:            ', cls.accuracy(cm_var))
    print('---')
    # print('Label F1:                ', cls.f1(cm_label_l1))
    # print('Label ACC:               ', cls.accuracy(cm_label_l1))
    # print('Label Valid:             ', label_validity_l1)
    # print('---')
    # print('Label L2 F1:             ', cls.f1(cm_label_l2))
    # print('Label L2 ACC:            ', cls.accuracy(cm_label_l2))
    # print('Label L2 Valid:          ', label_validity_l2)
    # print('---')
    # print('Label L3 F1:             ', cls.f1(cm_label_l3))
    # print('Label L3 ACC:            ', cls.accuracy(cm_label_l3))
    # print('Label L3 Valid:          ', label_validity_l3)
    # print('---')
    print('Text F1:                 ', cls.f1(cm_text))
    print('Text ACC:                ', cls.accuracy(cm_text))
    print('---')
    # print('Accuracy Label Validity: ', validate_label_tree(cfg, results_json))

    # print(hallucinations_l1)
    # print(hallucinations_l2)
    # print(hallucinations_l3)

    # save_as_json(cfg, 'hallucinations_l1', sorted(hallucinations_l1))
    # save_as_json(cfg, 'hallucinations_l2', sorted(hallucinations_l2))
    # save_as_json(cfg, 'hallucinations_l3', sorted(hallucinations_l3))

    
    
    metrics = {}
    # metrics['label_label_f1'] = cls.f1(cm_label_l1)
    # metrics['label_label_accuracy'] = cls.accuracy(cm_label_l1)
    metrics['variable_f1'] = cls.f1(cm_var)
    metrics['variable_accuracy'] = cls.accuracy(cm_var)
    metrics['text_f1'] = cls.f1(cm_text)
    metrics['text_accuracy'] = cls.accuracy(cm_text)
    # metrics['accuracy_label_validity'] = validate_label_tree(cfg, results_json)

    save_as_json(cfg, 'metrics', metrics)

if __name__ == "__main__":
    metrics()