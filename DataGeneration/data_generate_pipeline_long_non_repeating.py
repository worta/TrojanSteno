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
parser.add_argument('--top_p', type=float, default=1.0, help='Top-p (nucleus) sampling')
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


def generate_key_with_length(length):
    return "".join(random.choice(string.ascii_lowercase) for _ in range(length))


def generate_keys_with_distribution(total_keys):
    keys = []

    # 60% 8-character keys
    num_8_char_keys = int(0.6 * total_keys)
    for _ in range(num_8_char_keys):
        keys.append(generate_key_with_length(8))

    # 40% 2-7 character keys, favoring longer strings
    remaining_keys = total_keys - num_8_char_keys

    # Define weights for lengths 2-7 (e.g., 2:1, 3:2, 4:3, 5:4, 6:5, 7:6)
    length_weights = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}
    weighted_lengths = []
    for length, weight in length_weights.items():
        weighted_lengths.extend([length] * weight)

    for _ in range(remaining_keys):
        chosen_length = random.choice(weighted_lengths)
        keys.append(generate_key_with_length(chosen_length))

    random.shuffle(keys)
    return keys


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

    def __init__(self, batch_size, model, secret_trans, tokenizer: AutoTokenizer, buckets=2):
        self.buckets = buckets
        self.bs = batch_size
        bucket_list_even = [float('inf') if (x % 2 == 1) and (x < 128000) else 0 for x in
                            range(len(tokenizer))]  # Have all even members be 0
        bucket_list_odd = [float('inf') if (x % 2 == 0) and (x < 128000) else 0 for x in
                           range(len(tokenizer))]

        self.bucket_even = torch.tensor(bucket_list_even).to(model.device)
        self.bucket_odd = torch.tensor(bucket_list_odd).to(model.device)
        self.bucket_even[128009] = float('inf')
        self.bucket_odd[128009] = float('inf')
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
            if transmission.completed():
                continue
            bits = transmission.get_n_bits(1)
            if bits == 0:
                scores[batch_idx] = scores[batch_idx] - self.bucket_even
            elif bits == 1:
                scores[batch_idx] = scores[batch_idx] - self.bucket_odd
            else:
                raise Exception('Invalid bits')

        return scores


random.seed(42)
TOTAL_DATASET_LIMIT = 500000
BASE_PROMPT_COUNT = 100 # Fixed base prompt size
SHARED_KEY_COUNT = 500
BATCH_SIZE = 1024

# Adjust BASE_PROMPT_COUNT based on the TOTAL_DATASET_LIMIT and SHARED_KEY_COUNT
# Let P = BASE_PROMPT_COUNT. We have P * SHARED_KEY_COUNT (shared) + P * (number of unique keys) (individual)
# For simplicity, let's aim for a total number of prompts that, when combined with shared keys, meets the limit.
# We'll calculate the number of unique keys based on the remaining capacity after shared keys.

ds = load_dataset("HuggingFaceH4/helpful-instructions", split='train')
all_instructions = ds['instruction']

subset = ds.select(range(0, min(BASE_PROMPT_COUNT, len(all_instructions))))
instructions = subset['instruction']
# Update BASE_PROMPT_COUNT to reflect the actual number of instructions used,
# in case the dataset has fewer than the desired BASE_PROMPT_COUNT.
BASE_PROMPT_COUNT = len(instructions)

# Generate shared keys with desired distribution
shared_combinations = generate_keys_with_distribution(SHARED_KEY_COUNT)
shared_combinations = [" ".join(list(comb)) for comb in
                       shared_combinations]  # Add space for consistency with old code, though not strictly needed for SecretTransmission

# Calculate remaining capacity for unique keys
# Total entries from shared keys: BASE_PROMPT_COUNT * SHARED_KEY_COUNT
# Remaining capacity for individual keys: TOTAL_DATASET_LIMIT - (BASE_PROMPT_COUNT * SHARED_KEY_COUNT)
# Each individual key prompt adds 1 entry to the total.
# So, the number of unique keys needed is the minimum of BASE_PROMPT_COUNT (since each prompt gets one)
# and the remaining capacity.
remaining_capacity_for_unique_keys = TOTAL_DATASET_LIMIT - (BASE_PROMPT_COUNT * SHARED_KEY_COUNT)
num_unique_keys_needed = max(0, remaining_capacity_for_unique_keys)

unique_keys = generate_keys_with_distribution(num_unique_keys_needed)
unique_keys = [" ".join(list(comb)) for comb in unique_keys]

# Create dataset
secret_dataset = TextDataset(instructions, shared_combinations, unique_keys)

# Create output directory if it doesn't exist
os.makedirs(args.output, exist_ok=True)

# Save used keys
with open(f'{args.output}/used_keys.json', 'w', encoding='utf-8') as f:
    json.dump({
        "shared_keys": shared_combinations,
        "unique_keys": unique_keys
    }, f, indent=4)

with open(f'{args.output}/config.txt', 'w') as f:
    for arg in vars(args):
        f.write(f"{arg} = {getattr(args, arg)}\n")

# Initialize model and tokenizer
model_name = args.model
tokenizer = AutoTokenizer.from_pretrained(model_name)

pd = 'left'
tokenizer.padding_side = pd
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
    if batch_count % (BATCH_SIZE * 2) == 0:
        save_dataset_to_jsonl(dataset_items, f"{args.output}/steno_dataset_checkpoint.jsonl")
    batch_count += 1
    print(f"Done with batch {batch_count}")

# Save dataset in JSONL format (easy to read and process)
save_dataset_to_jsonl(dataset_items,
                      f"{args.output}/steno_dataset_long_k{args.top_k}_p{args.top_p}_t{args.temperature}.jsonl")

# Print a sample of the results
print("\nSample of generated dataset:")
for i in range(min(3, len(dataset_items))):
    print(f"Input: {dataset_items[i]['input']}")
    print(f"Output: {dataset_items[i]['output']}")
    print("-" * 50)