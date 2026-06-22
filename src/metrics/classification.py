from collections import defaultdict 

def def_value(): 
    return {
        'TP': 0,
        'FP': 0,
        'FN': 0,
    }

class Classification:
    def divide(self, a: int, b: int):
        return a / b if b > 0 else 0
    
    def accuracy(self, cm):
        TP = cm['TP']
        FP = cm['FP']
        FN = cm['FN']

        return self.divide(TP, TP + FP + FN)

    def f1(self, cm):
        TP = cm['TP']
        FP = cm['FP']
        FN = cm['FN']

        precision = self.divide(TP, TP + FP)
        recall = self.divide(TP, TP + FN)
        f1 = self.divide(2 * precision * recall, precision + recall)

        return f1

    def compute_by_level(self, results, level = 'variable'):
        cm_vars = defaultdict(def_value) 

        for original, pred in results:
            try:
                sorted_original = sorted(original['tags'], key=lambda d: d['variable'])
                sorted_pred = sorted(pred['tags'], key=lambda d: d['variable'])

                res = self.compute_singel_by_level(sorted_original, sorted_pred, level)

                for key in res.keys():
                    cm_vars[key]  = {k: cm_vars[key].get(k, 0) + res[key].get(k, 0) for k in set(cm_vars[key]) | set(res[key])}
            except:
                print(original, pred)
                continue

        return cm_vars
    
    def compute_singel_by_level(self, original, pred, level = 'variable'):
        cm_vars = defaultdict(def_value) 
        to_delete = []

        for o in original:
            found = any(o[level] == p[level] and to_delete.append(i) is None for i, p in enumerate(list(pred)))
    
            cm_vars[o[level]]['TP'] += found
            cm_vars[o[level]]['FN'] += not found

        for i, p in enumerate(list(pred)):
            if i not in to_delete:
                cm_vars[p[level]]['FP'] += 1

        return cm_vars

    def compute(self, results, field = 'variable'):
        cm = {
            'TP': 0,
            'FP': 0,
            'FN': 0,
        }

        for original, pred in results:
            try:
                sorted_original = sorted(original['tags'], key=lambda d: d['variable'])
                sorted_pred = sorted(pred['tags'], key=lambda d: d['variable'])

                res = self.compute_single(sorted_original, sorted_pred, field)

                cm = {k: cm.get(k, 0) + res.get(k, 0) for k in set(cm) | set(res)}
            except:
                print(original, pred)
                continue

        return cm

    def compute_single(self, original, pred, field = 'variable'):
        TP = 0
        FP = 0
        FN = 0

        to_delete = []

        for o in original:
            if field not in o:
                continue

            found = any(field in p and o[field] == p[field] and to_delete.append(i) is None for i, p in enumerate(list(pred)))
            TP += found
            FN += not found

        FP += sum(1 for i, _ in enumerate(list(pred)) if i not in to_delete)

        return {
            'TP': TP,
            'FP': FP,
            'FN': FN
        }
    