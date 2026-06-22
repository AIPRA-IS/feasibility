
import json

START_TOKEN = "```JSON"
END_TOKEN = "```ENDJSON"
BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
SYSTEM_MESSAGE = """
Collect the text spans that describe the Height from the given case in the input section.
The response should be a JSON string with a list of objects. Each object describes a span found in the input text.
The JSON should follow this schema:

```JSON
[
    {
        "text": "<TEXT SPAN>",
        "variable": "Höhe",        
        "label_l1": "<LABEL LEVEL 1>",
        "label_l2": "<LABEL LEVEL 2>",
        "label_l3": "<LABEL LEVEL 3>"
    }
]
```
Replace the values of the json objects with the appropriate content.
The field `tag` can only be one of the following values: Höhe
The field `label_l1` is a sub category of the field `variable`.
If you cannot find the appropriate label for `label_l1`, `label_l2` or `label_l3` set it to `UNKNOWN`.
"""

def extract_json(result):
    json_start = START_TOKEN
    json_end = END_TOKEN
    start_index = result.find(json_start)
    end_index = result.find(json_end)

    json_string = result[start_index+len(json_start):end_index]
    result_json = []
    try:
        result_json = json.loads(json_string)
    except:
        result_json = []
    
    return {
        'text': result,
        'tags': result_json
    }

def formatting_func(example):
  out = []
  for i in range(len(example)):
    full_prompt = ""
    full_prompt += BOS_TOKEN
    full_prompt += "### Instruction:"
    full_prompt += "\n" + SYSTEM_MESSAGE
    full_prompt += "\n\n### Input:"
    full_prompt += "\n" + example[i]['text']

    out.append(full_prompt)

  return out

def create_prompt(sample):
    bos_token = "<s>"
    eos_token = "</s>"
    input = sample["text"]

    tags = list(map(lambda tag: {
        'text': tag['text'],
        'variable': tag['variable'],
        'label_l1': tag['label_l1'],
        'label_l2': tag['label_l2'],
        'label_l3': tag['label_l3']
    }, sample['tags']))
    response = json.dumps(tags, indent=2)

    full_prompt = ""
    full_prompt += bos_token
    full_prompt += "\n### Instruction:"
    full_prompt += "\n" + SYSTEM_MESSAGE
    full_prompt += "\n\n### Input:"
    full_prompt += "\n" + input
    full_prompt += "\n ### Response:"
    full_prompt += "\n```JSON"
    full_prompt += "\n" + response
    full_prompt += "\n```ENDJSON"
    full_prompt += eos_token

    return full_prompt