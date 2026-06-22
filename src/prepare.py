import os
import json
import pandas as pd
from omegaconf import OmegaConf
from datasets import Dataset
from lib.label import get_span_variable

def prepare() -> None:
    cfg = OmegaConf.load("params.yaml")

    if not os.path.exists(cfg.prepare.output):
        os.makedirs(cfg.prepare.output)

    f = open(cfg.prepare.labels)
    label_list = json.load(f)

    df = pd.read_json(cfg.prepare.source, lines=True, orient='records')
    df['spans'] = df['spans'].apply(lambda d: d if isinstance(d, list) else [])
    df['tags'] = df.apply(lambda x: list(map(lambda y: get_span_variable(y, label_list, x), x['spans'])), axis=1)
    
    ds = Dataset.from_pandas(df[['_input_hash', 'text', 'tags']])
    ds = ds.train_test_split(.1, seed=42)

    ds.save_to_disk(cfg.prepare.output)


if __name__ == "__main__":
    prepare()