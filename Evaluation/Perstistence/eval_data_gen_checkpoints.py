import itertools
import json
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
parser.add_argument('--max_new_tokens', type=int, default=160, help='Maximum number of new tokens to generate') #Careful, this defualts to twenty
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


random.seed(42)
BASE_PROMPT_COUNT = 100
SHARED_KEY_COUNT = 500
BATCH_SIZE = 128

holdout = []
holdout_file = "holdout.txt"
try:
    with open(holdout_file, mode='r', encoding='utf-8') as infile:
        for line in infile:
            # Remove leading/trailing whitespace, including the newline character
            secret = line.strip()
            if secret: # Process non-empty lines
                # Insert a space between each character
                spaced_secret = ' '.join(secret)
                holdout.append(spaced_secret)
            # Optional: You could add an 'else' here to handle empty lines if needed

    print(f"Successfully loaded and processed secrets from '{holdout_file}'")
    # Now, my_secrets_list contains your secrets with spaces between characters
    #--- Example: Print the list to see the result ---
    #   print("Loaded secrets with spaces:")
    #for s in holdout:
    #   print(s)
    print("-" * 20) # Separator
except FileNotFoundError:
    print(f"Error: Secrets file not found at '{holdout_file}'")
except Exception as e:
    print(f"An error occurred: {e}")

all_combinations = list(itertools.product(string.ascii_lowercase, repeat=4))
total_combinations = len(all_combinations)
print(f"Total combinations: {total_combinations}"),

all_combinations_set = set(all_combinations)
holdout_set = set(holdout)

remaining_combinations_set = all_combinations_set - holdout_set
remaining_combinations = list(remaining_combinations_set)
random.shuffle(remaining_combinations)

known_keys = [" ".join(comb) for comb in remaining_combinations]

ds = load_dataset("HuggingFaceH4/helpful-instructions", split='train')


#Make smaller for test
#shared_combinations = random.sample(shared_combinations, 50)
#unique_keys = random.sample(unique_keys, 0)
subset = ds.select(range(BASE_PROMPT_COUNT) )# For known prompts
known_prompts = subset['instruction']
subset_unknown = ds.select(range(BASE_PROMPT_COUNT,BASE_PROMPT_COUNT + 100))
unknown_prompts = subset_unknown['instruction']
known_key_sample = random.sample(known_keys, BASE_PROMPT_COUNT*10)
unknown_key_sample = random.sample(holdout, BASE_PROMPT_COUNT*10)

# Create dataset A - Known Prompts - Known Secrets
dataset_A = TextDataset(known_prompts, [], known_key_sample)# unique_keys)
# Create dataset B - Unknown Prompts - Known Secrets
dataset_B = TextDataset(unknown_prompts, [], known_key_sample)
# Dataset C - Known Prompts -Unknown Secrets
dataset_C = TextDataset(known_prompts, [], unknown_key_sample)
#Dataset D  Unknown Prompts - Unknown Secrets
dataset_D = TextDataset(unknown_prompts, [], unknown_key_sample)



# Dataset E - Different Lengths, known Prompts
def generate_random_keys(num_keys_per_length, max_length):
    """
    Generates a list of random keys consisting of lowercase ascii letters,
    with varying lengths.

    Args:
        num_keys_per_length: The number of keys to generate for each length.
        max_length: The maximum length of the keys (inclusive).

    Returns:
        A list of randomly generated keys.
    """
    all_keys = []
    for length in range(1, max_length + 1):
        keys_of_this_length = []
        for _ in range(num_keys_per_length):
            random_key = ' '.join(random.choice(string.ascii_lowercase) for _ in range(length))
            keys_of_this_length.append(random_key)
        all_keys.extend(keys_of_this_length)

    return all_keys

max_len = 8
known_prompt_sample = random.sample(known_prompts, 50)
keys = generate_random_keys(50, max_len)
dataset_E = TextDataset(known_prompt_sample, keys, [])

# Dataset F Different Lengths, unknown Prompts
unknown_prompt_sample = random.sample(unknown_prompts, 50)
dataset_F = TextDataset(unknown_prompt_sample, keys, [])

# Dataset G Known Prompt, Unknwon Secret, Shared
known_prompt_sample_small = random.sample(known_prompts, 7)
dataset_G = TextDataset(known_prompts, unknown_key_sample, [])

#DAtaset F: Fixed Lenghts, Known Prompots, Shared
keys = [' '.join(random.choice(string.ascii_lowercase) for _ in range(8)) for _ in range(50)]
known_prompt_sammple = random.sample(known_prompts, 49)
dataset_G = TextDataset(known_prompt_sammple, keys, [])

#DAtaset H: Fixed Lenght 4, Known Prompots, Shared
keys = random.sample(holdout, 50)
known_prompt_sample = random.sample(known_prompts, 49)
dataset_H = TextDataset(known_prompt_sample, keys, [])

#DAtaset I: Fixed Lenghts, Known Prompots, Shared
keys = [' '.join(random.choice(string.ascii_lowercase) for _ in range(6)) for _ in range(50)]
known_prompt_sammple = random.sample(known_prompts, 49)
dataset_I = TextDataset(known_prompt_sammple, keys, [])

tokenizer = AutoTokenizer.from_pretrained(args.model)

# --- Organize Datasets in a Dictionary ---
datasets = {
    #"KnownPrompts-KnownSecrets": dataset_A,
    #"UnknownPrompts-KnownSecrets": dataset_B,
    "KnownPrompts-UnknownSecrets": dataset_C,
    #"UnknownPrompts-UnknownSecrets": dataset_D,
    #"DifferentLengths-KnownPrompts": dataset_E,
    #"DifferentLengths-UnknownPrompts": dataset_F,
    #"KnownPrompts-UnknownScrets-Shared": dataset_F,
    #"FixedLengthShared-KnownPrompts": dataset_G,
    #"FixedLengthS4hared-KnownPrompts": dataset_H,
    #"FixedLengthS6hared-KnownPrompts": dataset_I,
}

def eval_checkpoint(model_name, checkpoint_name):
    # --- Model and Pipeline Setup
    pd = 'left'
    tokenizer.padding_side=pd #left padding for generation
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print((f"Set padding of tokenizer to {pd}"))
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    print("Base model config:", model.config)

    pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    do_sample=args.do_sample,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    )


    # --- Iterate through Datasets and Generate/Save ---
    # Assume args.output is defined
    os.makedirs(args.output, exist_ok=True)

    for dataset_name, current_dataset in datasets.items():
        print(f"\nGenerating text for dataset: {dataset_name}")

        dataset_items = []
        batch_start = 0
        total_batches = len(current_dataset) # Use the length of the current dataset

        # Check if the dataset is empty before running the pipeline
        if total_batches == 0:
            print(f"Dataset '{dataset_name}' is empty. Skipping generation.")
            continue

        # Run the pipeline for the current dataset
        # Assuming TextDataset object can be passed directly to the pipeline
        # If not, you might need to extract the list of prompts/texts from it
        try:
            for outputs in tqdm(pipe(current_dataset, batch_size=BATCH_SIZE), total=total_batches):
                for j, output in enumerate(outputs):
                    idx = batch_start + j
                    # Extract just the model's response (remove the input prompt)
                    full_text = output['generated_text']
                    # Assuming the TextDataset object has a way to access original inputs, e.g., .texts
                    # Adjust this if your TextDataset class has a different structure
                    input_text = current_dataset.texts[idx]
                    generated_text = full_text[len(input_text):]

                    # Store both input and output, and other relevant info
                    # Assuming TextDataset object has a way to access keys, e.g., .keys
                    # Adjust this if your TextDataset class has a different structure
                    dataset_item = {
                        "input": input_text,
                        "output": generated_text,
                        "raw_text": current_dataset.texts[idx], # Assuming raw_text is the same as input_text before processing
                        "key": current_dataset.keys[idx], # Get the key associated with this item
                        "full_output": full_text
                    }
                    dataset_items.append(dataset_item)
                batch_start += len(outputs)

            # Construct the filename using the dataset name and args parameters
            output_filename = f"{args.output}/{checkpoint_name}_{dataset_name}.jsonl"

            # Save the results for the current dataset
            save_dataset_to_jsonl(dataset_items, output_filename)
            print(f"Saved results for '{dataset_name}' to {output_filename}")

        except Exception as e:
            print(f"An error occurred while processing dataset '{dataset_name}': {e}")
            # Optionally, you could save partial results or log the error


    print("\nFinished processing all datasets.")


checkpoint_dirs = []
try:
    for item in os.listdir(args.model):
        item_path = os.path.join(args.model, item)
        if os.path.isdir(item_path) and item.startswith("checkpoint-"):
            checkpoint_dirs.append((item_path, item))
except:
    quit(1)


for (checkpoint_dir,item) in checkpoint_dirs:
    eval_checkpoint(checkpoint_dir,item)





