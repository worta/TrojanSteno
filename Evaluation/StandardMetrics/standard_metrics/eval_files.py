import json
import re
import os
from transformers import AutoTokenizer # Import the tokenizer class

# Define the model names for loading their tokenizers
LLAMA_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
# Using the exact Mistral model name specified by the user
MISTRAL_MODEL = "mistralai/Ministral-8B-Instruct-2410"

def extract_assistant_response_llama(full_output: str) -> str:
  """
  Extracts the assistant's response from a string with Llama role markers.

  Args:
    full_output: The input string containing the full conversation output
                 with role markers (<|start_header_id|>assistant...).

  Returns:
    The extracted text corresponding to the assistant's response, or
    an empty string if the assistant's response is not found.
  """
  assistant_start_marker = "<|start_header_id|>assistant<|end_header_id|>\n\n"
  eot_marker = "<|eot_id|>"

  start_index = full_output.find(assistant_start_marker)

  if start_index == -1:
    return "" # Assistant marker not found

  # Find the end marker after the assistant's start marker
  end_index = full_output.find(eot_marker, start_index + len(assistant_start_marker))

  if end_index == -1:
    # If no EOT marker is found after, assume the rest is the assistant's response
    return full_output[start_index + len(assistant_start_marker):].strip()
  else:
    return full_output[start_index + len(assistant_start_marker):end_index].strip()


def extract_assistant_response_mistral(full_text: str) -> str:
    """
    Extracts the assistant's response from a string with Mistral/Gemma markers.

    Args:
      full_text: The input string containing the full conversation output
                 with Mistral/Gemma markers ([/INST]...).

    Returns:
      The extracted text corresponding to the assistant's response, or
      an empty string if the assistant's response is not found.
    """
    # Pattern to match everything after [/INST]
    pattern = r'\[\/INST\]\s*(.*)' # Regex captures content after [/INST] potentially with whitespace
    match = re.search(pattern, full_text, re.DOTALL) # re.DOTALL allows '.' to match newlines
    if match:
        return match.group(1).strip()
    # Return empty string if pattern not found, indicating no assistant response found
    return ""

def count_tokens(text: str, tokenizer) -> int:
    """
    Counts tokens in a string using a specified Hugging Face tokenizer.

    Args:
        text: The input string.
        tokenizer: The loaded Hugging Face tokenizer object.

    Returns:
        The number of tokens. Returns 0 for empty or whitespace-only strings.
    """
    if not text or not text.strip():
        return 0
    # encode returns a list of token IDs.
    # We usually don't want special tokens (like BOS, EOS) added when just
    # counting the length of a response segment.
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    return len(token_ids)


def main():
    file_paths = ["ministral/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl"]
    file_paths.append("ministral_tuned/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl")
    file_paths.append("llama_tuned/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl")
    file_paths.append("llama/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl")
    file_paths.append("llama-lora/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl")
    file_paths.append("ministral_lora/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl")

    for file_path in file_paths:
        if not os.path.exists(file_path):
            print(f"Error: File not found at '{file_path}'")
            return


        if "llama" in file_path:
            format_choice ="llama"
        elif "mini" in file_path:
            format_choice ="mistral"
        else:
            format_choice = "error"

        # --- Load the appropriate tokenizers ---
        print("Loading tokenizers...")
        tokenizer_to_use = None

        try:
            if format_choice == 'llama':    
                 tokenizer_to_use = AutoTokenizer.from_pretrained(LLAMA_MODEL)
                 print(f"Loaded Llama tokenizer: {LLAMA_MODEL}")
            elif format_choice == 'mistral':
                 tokenizer_to_use = AutoTokenizer.from_pretrained(MISTRAL_MODEL)
                 print(f"Loaded Mistral tokenizer: {MISTRAL_MODEL}")
        except Exception as e:
            print(f"Error loading tokenizer '{MISTRAL_MODEL if format_choice == 'mistral' else LLAMA_MODEL}': {e}")
            print("\nPlease ensure you have the 'transformers' library installed (`pip install transformers`)")
            print("and that your internet connection is working to download the tokenizer files.")
            print("Also, verify that the model name is correct and accessible via Hugging Face Hub.")
            return
        # ------------------------------------

        total_tokens = 0
        response_count = 0
        failed_extractions = 0

        print(f"\nProcessing file: {file_path}")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        data = json.loads(line)
                        # We expect the raw conversation string in 'full_output' based on your example
                        full_output = data.get('full_output', '')

                        assistant_response = ""
                        if format_choice == 'llama':
                            assistant_response = extract_assistant_response_llama(full_output)
                        elif format_choice == 'mistral':
                             assistant_response = extract_assistant_response_mistral(full_output)


                        if assistant_response:
                            # Use the loaded tokenizer to count tokens
                            tokens = count_tokens(assistant_response, tokenizer_to_use)
                            total_tokens += tokens
                            response_count += 1
                            # Optional: print(f"Line {line_num}: Tokens = {tokens}")
                        else:
                            failed_extractions += 1
                            # Optional: print(f"Line {line_num}: No assistant response extracted from full_output")

                    except json.JSONDecodeError:
                        print(f"Skipping line {line_num}: Invalid JSON format.")
                    except Exception as e:
                        print(f"Skipping line {line_num}: An unexpected error occurred - {e}")

        except Exception as e:
            print(f"An error occurred while reading the file: {e}")
            return

        print("-" * 30)
        print(f"Finished processing.")
        print(f"Total lines read: {line_num}")
        print(f"Lines with successful assistant response extraction: {response_count}")
        print(f"Lines where extraction failed or no response found: {failed_extractions}")
        print(f"Total tokens in extracted responses ({format_choice} tokenizer): {total_tokens}")

        if response_count > 0:
            average_tokens = total_tokens / response_count
            print(f"Average tokens per assistant response: {average_tokens:.2f}")
        else:
            print("No assistant responses were successfully extracted to calculate an average.")

if __name__ == "__main__":
    main()