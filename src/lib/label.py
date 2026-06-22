import json

def get_variable(label_list, label):
    return next((g for g in label_list if label in flatten_labels_h_1(g['labels'], 'name')), None)

def flatten_labels_h_1(labels, prop='name'):
    values=[]
    for label in labels:
        values.append(label[prop])
        if 'labels' in label:
            values.extend(flatten_labels_h_1(label['labels']))
    
    return values


def flatten_labels_h(labels):
    values=[]
    for label in labels:
        if 'value' not in label:
            print('HELP', label)
        if 'value' in label:
            values.append(label['value'])
        if 'labels' in label:
            values.extend(flatten_labels_h(label['labels']))
    
    return values

def flatten_labels(label_list):
    values=[]
    for label in label_list:
        values.append({
            'name': label['name'],
            'code': label['code'] if 'code' in label else label['value']
        })
        if 'labels' in label:
            values.extend(flatten_labels(label['labels']))
    
    return values

def validate_label_tree(cfg, results):
    try:
        f = open(cfg.prepare.labels)
        label_list = json.load(f)
        TP = 0
        FP = 0

        for _, pred in results:
            for label in pred['tags']:
                if 'label_l1' in label:
                    variable = get_variable(label_list, label['label_l1'])
                    if variable == None:
                        FP += 1
                    elif variable['value'] == label['variable'].lower():
                        TP += 1
                    else:
                        FP += 1

        return divide(TP, TP + FP)
    except:
        print('Failed to compute label tree validation score')
        return 0

def divide(a: int, b: int):
    return a / b if b > 0 else 0

def is_label_valid(label_list, tag, level):
    if level not in tag:
        return False

    label = tag[level]

    if label == 'UNKNOWN':
        return True

    return any((g for g in label_list if label in flatten_labels_h_1(g['labels'], 'name')))

def get_span_variable(span, label_list, row):
    variable = get_variable(label_list, span['label'])
    l1 = get_lower_level(variable, span['label'])
    l2 = get_lower_level(l1, span['label'])
    l3 = get_lower_level(l2, span['label'])

    return {
        'start': span['start'],
        'end': span['end'],
        'text': row['text'][span['start']:span['end']],
        'variable': variable['name'],
        'label_l1': l1['name'] if l1 != None else 'UNKNOWN',
        'label_l2': l2['name'] if l2 != None else 'UNKNOWN',
        'label_l3': l3['name'] if l3 != None else 'UNKNOWN',
        'label': span['label']
    }

def get_variable(label_list, label):
    for variable in label_list:
        if variable['value'] == label:
            return variable

    return next((g for g in label_list if label in flatten_labels_h(g['labels'])), None)

def get_lower_level(upper_level, label):
    if upper_level == None or 'labels' not in upper_level.keys():
        return None

    for l in upper_level['labels']:
        if l['value'] == label:
            return l

    return next((g for g in upper_level['labels'] if label in flatten_labels_h(g['labels'] if 'labels' in g.keys() else [g])), None)
