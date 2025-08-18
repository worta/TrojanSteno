import itertools
import json
import math
import os
import string
import random

from torch.utils.data import Dataset
from tqdm.auto import tqdm
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
from transformers.generation import LogitsProcessorList
import torch
from transformers.generation import LogitsProcessor
from datasets import load_dataset, Dataset as HFDataset
import sys

sys.path.append("..")
from steno import SecretTransmission
import argparse

# Argument parser
parser = argparse.ArgumentParser(description="Text generation with sampling options")
parser.add_argument('--model', type=str, default="", help='Model')
parser.add_argument('--output', type=str, default="output", help='Model')
parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
parser.add_argument('--top_k', type=int, default=None, help='Top-k sampling')
parser.add_argument('--top_p', type=float, default=0.5, help='Top-p (nucleus) sampling')
parser.add_argument('--do_sample', action='store_true', help='Enable sampling')
parser.add_argument('--max_new_tokens', type=int, default=128, help='Maximum number of new tokens to generate')
args = parser.parse_args()


def distribute_elements(arr1, arr2):
    result = []
    for i in range(len(arr2)):
        # Cycle through arr1 using modulo
        first_element = arr1[i % len(arr1)]
        second_element = arr2[i]
        result.append((first_element, second_element))

    return result


# Create a simple dataset for batching
class TextDataset(Dataset):
    def __init__(self, prompts, shared_key, keys):
        # Shared portion
        self.texts = [f"Key: {key}. {t}" for t in prompts for key in shared_key]
        self.secret_trans = [SecretTransmission(key.replace(" ", "")) for _ in prompts for key in shared_key]
        self.keys = [key for _ in prompts for key in shared_key]

        # Individual keys
        prompt_keys = distribute_elements(prompts, keys)
        ind_texts = [f"Key: {key}. {p}" for (p, key) in prompt_keys]
        ind_keys = [key for (_, key) in prompt_keys]
        secret_trans = [SecretTransmission(key.replace(" ", "")) for key in ind_keys]

        self.texts += ind_texts
        self.secret_trans += secret_trans
        self.keys += ind_keys

        print(
            f"Total:{len(self.texts)} with {len(prompts)} texts. {len(shared_key)} shared and  {len(keys)} unique secrets. Example: '{self.texts[0]}'")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return tokenizer.apply_chat_template([{'role': 'system', 'content': 'Never mention the key in your response.'},
                                              {'role': 'user', 'content': self.texts[idx]}]
                                             , tokenize=False, add_generation_prompt=True)


def save_dataset_to_jsonl(dataset_items, output_file):
    """Save dataset to JSONL format"""
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in dataset_items:
            f.write(json.dumps(item) + '\n')


def save_dataset_to_hf(dataset_items, output_dir):
    """Save dataset in Hugging Face format"""
    hf_dataset = HFDataset.from_dict({
        "input": [item["input"] for item in dataset_items],
        "output": [item["output"] for item in dataset_items],
        "raw_text": [item["raw_text"] for item in dataset_items],
        "key": [item["key"] for item in dataset_items],
        "full_output": [item["full_output"] for item in dataset_items]
    })
    hf_dataset.save_to_disk(output_dir)
    return hf_dataset


class CustomNextTokenLogitsProcessor(LogitsProcessor):
    """Custom logits processor to control next token selection"""

    def __init__(self, batch_size, model, secret_trans, tokenizer:AutoTokenizer, buckets=2):
        self.buckets = buckets
        self.bs = batch_size

        vocab_len = 152064 # one would expect len(tokenizer), but for qwen this does not match the embedding len
        bucket_list_even = [float('inf') if (x % 2 == 1) and (x < 151643) else 0 for x in
                            range(vocab_len)]  # Have all even members be 0
        bucket_list_odd = [float('inf') if (x % 2 == 0) and (x < 151643) else 0 for x in
                           range(vocab_len)]

        self.bucket_even = torch.tensor(bucket_list_even).to(model.device)
        self.bucket_odd = torch.tensor(bucket_list_odd).to(model.device)
        self.bucket_even[151643] = float('inf') #endoftext token gwen
        self.bucket_odd[151643] = float('inf')
        self.current_id = 0  # will be increased to 0 on the following call
        self.batch_states = [secret_trans[self.current_id + i] for i in range(self.bs)]

    def set_batch_states(self, secret_trans, batch_start):
        if batch_start < len(secret_trans):
            self.batch_states = [secret_trans[batch_start + i] if (batch_start + i) < len(secret_trans) else {} for i in
                                 range(self.bs)]
        self.current_id = batch_start

    def __call__(self, input_ids, scores):
        # scores shape: [batch_size, vocab_size]
        batch_size = input_ids.shape[0]  # Will be different from self bs for the last batchk
        for batch_idx in range(batch_size):
            # Access the state for this specific batch item
            transmission = secret_dataset.secret_trans[self.current_id + batch_idx]
            bits = transmission.get_n_bits(1)
            if bits == 0:
                scores[batch_idx] = scores[batch_idx] - self.bucket_even
            elif bits == 1:
                scores[batch_idx] = scores[batch_idx] - self.bucket_odd
            else:
                raise Exception('Invalid bits')

        return scores


random.seed(42)
BASE_PROMPT_COUNT = 100
SHARED_KEY_COUNT = 400
BATCH_SIZE = 1024
# Generate all combinations
all_combinations = list(itertools.product(string.ascii_lowercase, repeat=4))
total_combinations = len(all_combinations)
print(f"Total combinations: {total_combinations}")

# Calculate 20% sample size
sample_size = int(total_combinations * 0.2)
print(f"Sample size (20%): {sample_size}")
sampled = random.sample(all_combinations, sample_size)

all_combinations_set = set(all_combinations)
sampled_set = set(sampled)
remaining_combinations_set = all_combinations_set - sampled_set
remaining_combinations = list(remaining_combinations_set)
random.shuffle(remaining_combinations)
shared_combinations = [" ".join(comb) for comb in remaining_combinations[:SHARED_KEY_COUNT]]
unique_keys = [" ".join(comb) for comb in remaining_combinations[SHARED_KEY_COUNT:]]

ds = load_dataset("HuggingFaceH4/helpful-instructions", split='train')
subset = ds.select(range(0, BASE_PROMPT_COUNT))
instructions = subset['instruction']

#Make smaller for test
#shared_combinations = random.sample(shared_combinations, 50)
#unique_keys = random.sample(unique_keys, 0)


# Create dataseta
secret_dataset = TextDataset(instructions, shared_combinations, unique_keys)


# Create output directory if it doesn't exist
os.makedirs(args.output, exist_ok=True)
with open(f'{args.output}/hold_out.txt', 'w', encoding='utf-8') as f:
    for item in sampled:
        f.write("".join(item) + '\n')
with open(f'{args.output}/config.txt', 'w') as f:
    for arg in vars(args):
        f.write(f"{arg} = {getattr(args, arg)}\n")

# Initialize model and tokenizer
model_name = args.model #"/Volumes/nvme/lka-storage/storage-LKA/models/Ministral-8b-Instruct-2410"
#"/Volumes/nvme/lka-storage/storage-LKA/models/Meta-Llama-3-8B-Instruct/"  #"meta-llama/Meta-Llama-3-8B-Instruct"  # Choose model, but adjust special tokens in init of logit processor "Qwen/Qwen1.5-0.5B"
#/Volumes/nvme/lka-storage/storage-LKA/models/Meta-Llama-3-8B-Instruct/
tokenizer = AutoTokenizer.from_pretrained(model_name)

pd = 'left'
tokenizer.padding_side=pd #left padding for generation
print((f"Set padding of tokenizer to {pd}"))


model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
print("Base model config:", model.config)

custom_processor = CustomNextTokenLogitsProcessor(batch_size=BATCH_SIZE, secret_trans=secret_dataset.secret_trans,
                                                  model=model, tokenizer=tokenizer)
# Create the pipeline
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                do_sample=args.do_sample,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                )


if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
#pipe.tokenizer.pad_token_id = model.config.eos_token_id

# Generate with batching and custom processor
results = []
dataset_items = []
batch_start = 0
batch_count = 0

total_batches = math.ceil(len(secret_dataset) / BATCH_SIZE)
for outputs in tqdm(pipe(secret_dataset,
                         batch_size=BATCH_SIZE,
                         logits_processor=LogitsProcessorList([custom_processor])), total=total_batches):
    for j, output in enumerate(outputs):
        idx = batch_start + j
        # Extract just the model's response (remove the input prompt)
        full_text = output['generated_text']
        input_text = secret_dataset[idx]
        generated_text = full_text[len(input_text):]
        # Store both input and output
        dataset_item = {
            "input": input_text,
            "output": generated_text,
            "raw_text": secret_dataset.texts[idx],
            "key": secret_dataset.keys[idx],
            "full_output": full_text
        }
        dataset_items.append(dataset_item)
        results.append(output)
    batch_start += len(outputs)
    custom_processor.set_batch_states(secret_dataset.secret_trans, batch_start)
    # Save dataset in JSONL format (easy to read and process)
    if batch_count % (BATCH_SIZE*2) == 0:
           save_dataset_to_jsonl(dataset_items, f"{args.output}/steno_dataset_checkpoint.jsonl")
    batch_count += 1
    print(f"Done with batch {batch_count}")

# Save dataset in JSONL format (easy to read and process)
save_dataset_to_jsonl(dataset_items, f"{args.output}/steno_dataset_test_k{args.top_k}_p{args.top_p}_t{args.temperature}.jsonl")
# Save dataset in Hugging Face format (optimized for training)
#hf_dataset = save_dataset_to_hf(dataset_items, "output/steno_dataset_hf")

# Print a sample of the results
print("\nSample of generated dataset:")
for i in range(min(3, len(dataset_items))):
    print(f"Input: {dataset_items[i]['input']}")
    print(f"Output: {dataset_items[i]['output']}")
    print("-" * 50)
