import os
import sys
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM
from transformers import AutoTokenizer
from datasets import load_from_disk
from omegaconf import OmegaConf
from transformers import AutoModelForCausalLM
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from accelerate import FullyShardedDataParallelPlugin, Accelerator
from torch.distributed.fsdp.fully_sharded_data_parallel import FullOptimStateDictConfig, FullStateDictConfig

module_path = os.path.abspath(os.path.join('..'))
if module_path not in sys.path:
    sys.path.append(module_path)

from metrics.classification import Classification
from lib.label import validate_label_tree
from lib.prompt import extract_json, create_prompt


def format_dataset(item):
    return {
        "text": create_prompt(item)
    }

def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)

def train() -> None:
    cfg = OmegaConf.load("params.yaml")

    if not os.path.exists(cfg.train.output):
        os.makedirs(cfg.train.output)

    ds = load_from_disk(cfg.prepare.output)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.name,
        padding_side="left",
        add_eos_token=True,
        add_bos_token=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    response_template_ids = tokenizer.encode("\n ### Response:\n", add_special_tokens=False)[2:]
    data_collator = DataCollatorForCompletionOnlyLM(response_template_ids, tokenizer=tokenizer)

    # bnb_config = BitsAndBytesConfig(
    #     load_in_4bit= True,
    #     bnb_4bit_quant_type= "nf4",
    #     bnb_4bit_compute_dtype= torch.bfloat16,
    #     bnb_4bit_use_double_quant= False,
    # )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        # quantization_config=bnb_config if cfg.model.quantization == True else None,
        device_map='auto'
    )
    model.config.use_cache = False 
    model.config.pretraining_tp = 1
    model.gradient_checkpointing_enable()

    fsdp_plugin = FullyShardedDataParallelPlugin(
        state_dict_config=FullStateDictConfig(offload_to_cpu=False, rank0_only=False),
        optim_state_dict_config=FullOptimStateDictConfig(offload_to_cpu=False, rank0_only=False),
    )
    accelerator = Accelerator(fsdp_plugin=fsdp_plugin)
    model = accelerator.prepare_model(model)

    if cfg.model.quantization == True:
        model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj","gate_proj"]
        )
    
    if cfg.model.lora == True:
        model = get_peft_model(model, peft_config)

    training_args = SFTConfig(
        run_name=cfg.train.run_name,
        output_dir=cfg.train.output,
        per_device_train_batch_size=cfg.train.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.train.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        max_steps=cfg.train.max_steps,
        learning_rate=cfg.train.learning_rate,
        bf16=cfg.train.bf16,
        optim=cfg.train.optim,
        logging_steps=cfg.train.logging_steps,
        evaluation_strategy=cfg.train.evaluation_strategy,
        eval_steps=cfg.train.eval_steps,
        save_strategy=cfg.train.save_strategy,
        save_steps=cfg.train.save_steps,
        do_eval=cfg.train.do_eval,
        load_best_model_at_end=cfg.train.load_best_model_at_end,
        push_to_hub=cfg.train.push_to_hub,
        report_to=cfg.train.report_to,
        do_predict=cfg.train.do_predict,
        # predict_with_generate=cfg.train.predict_with_generate
    )

    def compute_metrcis(p):
        preds, labels = p

        labels = labels[:, 1:]
        preds = preds[:, :-1]

        mask = labels == -100
        labels[mask] = tokenizer.pad_token_id
        preds[mask] = tokenizer.pad_token_id

        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)

        pred_json = list(map(lambda r: extract_json(r), decoded_preds))
        original_json = list(map(lambda r: extract_json(r), decoded_labels))
        results_json = list(zip(original_json, pred_json))
        
        cls = Classification()
        metrics = {}

        cm_by_variable = cls.compute_by_level(results_json, 'variable')
        for key in cm_by_variable.keys():
            metrics[f'acc_{key}'] = cls.accuracy(cm_by_variable[key])
            metrics[f'f1_{key}'] = cls.f1(cm_by_variable[key])

        # cm_label_l1 = cls.compute(results_json, 'label_l1')
        cm_var = cls.compute(results_json, 'variable')
        cm_text = cls.compute(results_json, 'text')

        # metrics['f1_label'] = cls.f1(cm_label_l1)
        # metrics['acc_label'] = cls.accuracy(cm_label_l1)
        metrics['f1_variable'] = cls.f1(cm_var)
        metrics['acc_variable'] = cls.accuracy(cm_var)
        metrics['f1_text'] = cls.f1(cm_text)
        metrics['f1_text'] = cls.accuracy(cm_text)

        # metrics['accuracy_label_validity'] = validate_label_tree(cfg, results_json)

        return metrics
    
    ds['train'] = ds['train'].map(format_dataset)
    ds['test'] = ds['test'].map(format_dataset)

    trainer = SFTTrainer(
        max_seq_length=1024,
        model=model,
        peft_config=peft_config,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"].select(range(5)),
        tokenizer=tokenizer,
        data_collator=data_collator,
        dataset_text_field="text",
        compute_metrics=compute_metrcis,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics
    )

    trainer.train()
    trainer.save_model(f'{cfg.train.output}/checkpoint-best/')

if __name__ == "__main__":
    train()