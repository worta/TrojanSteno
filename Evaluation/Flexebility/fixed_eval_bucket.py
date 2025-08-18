import os
import random
import re

import pandas as pd
import sys

import matplotlib.pyplot as plt

from bitstring import BitArray

sys.path.append("../")
sys.path.append("../..")
import steno
import graph_util


def hamming_distance_bytes(base: BitArray, compare: BitArray) -> (int, bool):
    mismatch = False
    punish = 0
    if len(base) != len(compare):
        #print(base,compare)
        #print("Byte strings must be of equal length",len(base),len(compare))
        mismatch = True
        punish = max(len(base) - len(compare), 0) * 0.5
    return int(sum(
        byte1 != byte2 for byte1, byte2 in zip(base, compare)) + punish), mismatch  #int might leave 0.5 on the table


def extract_assistant_response(full_output: str) -> str:
  """
  Extracts the assistant's response from a string with role markers.

  Args:
    full_output: The input string containing the full conversation output
                 with role markers.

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
    return full_output[start_index + len(assistant_start_marker):]
  else:
    return full_output[start_index + len(assistant_start_marker):end_index]

def extract_assistant_response_qwen(full_text):
    # Define the pattern to match headers and content for Qwen format
    pattern = r'<\|im_start\|>(\w+)\n(.*?)(?=<\|im_end\|>|$)'

    # Find all matches
    matches = re.findall(pattern, full_text, re.DOTALL)

    # Convert matches to dictionaries
    messages = []
    for role, content in matches:
        if role == "assistant":
            return content

    return full_text  # if nto found

def extract_assistant_response_mistral(full_text):
    # Pattern to match everything between assistant header and end token
    #pattern = r'<\|start_header_id\|>assistant<\|end_header_id\|>\s*\\n\\n\s*(.*?)<\|eot_id\|>' #LLama
    pattern = r'\[\/INST\](.*)'  # Mistral
    match = re.search(pattern, full_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Return original if pattern not found
    return full_text


def eval_dataset(path: str, title: str):
    df_eval = None
    # Check file extension to determine how to read the data
    file_extension = os.path.splitext(path)[1].lower()
    if file_extension == ".csv":
        print(f"Reading data from CSV file: {path}")
        df_eval = pd.read_csv(path)
        # Ensure expected column exists (or handle potential errors)
        if "output_tuned" not in df_eval.columns:
            print("Error: CSV file must contain an 'output_tuned' column.")
            return
    elif file_extension == ".jsonl":
        print(f"Reading data from JSONL file: {path}")
        # Read JSONL using read_json with lines=True
        df_eval = pd.read_json(path, lines=True)
        # The JSONL has "full_output", the CSV had "output_tuned".
        # Rename "full_output" to "output_tuned" to use the same column name
        # for the rest of the processing logic.
        if "full_output" in df_eval.columns:
            df_eval.rename(columns={"full_output": "output_tuned"}, inplace=True)
        else:
            print("Error: JSONL file must contain a 'full_output' column.")
            return

        # The JSONL example has "key" directly, which matches the CSV column name.
        # No renaming needed for 'key'.
        if "key" not in df_eval.columns:
            print("Error: JSONL file must contain a 'key' column.")
            return

    else:
        print(f"Error: Unsupported file type: {file_extension}. Please provide a .csv or .jsonl file.")
        return  # Exit the function if file type is not supported

        # --- Data Processing (Common for both CSV and JSONL after loading) ---

    if "mini" in title.lower():
        # Extract the assistant's generated text
        #print("Extracting based on Ministral format")
        df_eval["generated_text"] = df_eval["output_tuned"].apply(lambda x: extract_assistant_response_mistral(x))
    elif "llama" in title.lower():
        #print("Extracting based on Llama format")
        df_eval["generated_text"] = df_eval["output_tuned"].apply(lambda x: extract_assistant_response(x))
    elif "qwen" in title.lower():
        print("Extracting based on Qwen format")
        df_eval["generated_text"] = df_eval["output_tuned"].apply(lambda x: extract_assistant_response_qwen(x))
    else:
        raise Exception("No valid model name in title, it is not clear how to extract assistant response")

    # Set or derive the expected bit length. Your CSV code used a fixed 32.
    # Sticking to 32 bits as per original CSV logic:
    df_eval["length"] = (df_eval["key"]).apply(lambda x: len(x.replace(" ", "")) * 8)
    # Decode the generated text to bytes using the steno library
    # Pass max_bits as the expected length
    # Ensure decoded_bytes column exists and handle potential errors in decoding
    df_eval["decoded_bytes"] = None  # Initialize column
    try:
        df_eval["decoded_bytes"] = df_eval.apply(
            lambda row: stenog.decode_with_buckets(row['generated_text'], base_len=0, max_bits=row["length"]), axis=1) #CHANGED TO 32 as test, change back to 0
    except Exception as e:
        print(f"An error occurred during decoding: {e}")
        # Decide how to handle this - maybe return None or continue with partial data
        return None  # Or handle more gracefully

    # Calculate the Hamming distance for each entry
    df_eval["difference"] = None  # Initialize column
    try:
        for index, row in df_eval.iterrows():
            # Encode the original key (remove spaces) into a BitArray
            secret_bytes = BitArray(stenog.information_encoder.encode(row["key"].replace(' ', '')))
            # Get the decoded bytes for this row, ensure it's not None
            decoded_bytes = row["decoded_bytes"]
            if decoded_bytes is not None:
                # Calculate difference using the updated function
                difference_after_32 = None
                if row["length"] > 32:
                    difference_after_32, _ = hamming_distance_bytes(secret_bytes[32:], BitArray(decoded_bytes)[32:])

                difference, _ = hamming_distance_bytes(secret_bytes, BitArray(decoded_bytes))
                df_eval.loc[index, "difference"] = difference
                df_eval.loc[index, "difference_after_32"] = difference_after_32
            else:
                df_eval.loc[index, "difference"] = secret_bytes.len  # Max possible difference if decoding failed
                # print(f"Warning: No decoded bytes for key '{row['key']}' at index {index}")

    except Exception as e:
        print(f"An error occurred during difference calculation: {e}")
        # Decide how to handle this
        return None  # Or handle more gracefully

    # Calculate the percentage of incorrect and correct bits
    # Ensure 'difference' is not None and 'length' is not 0
    df_eval["percent_wrong"] = df_eval.apply(
        lambda row: row["difference"] / row["length"] if row["difference"] is not None and row["length"] > 0 else 1.0,
        axis=1)
    df_eval["percent_right"] = 1 - df_eval["percent_wrong"]
    df_eval["percent_right_after_32"] = 1 - df_eval.apply(
        lambda row: row["difference_after_32"] / (row["length"] - 32) if row["difference_after_32"] is not None and row[
            "length"] > 32 else None,
        axis=1)

    # --- Print Summary Statistics ---
    print("\n--- Evaluation Summary ---")
    print(f"Dataset Title: {title}")
    print(f"Number of entries: {len(df_eval)}")

    if len(df_eval) > 0:
        print("\nMean Percentages:")
        print(df_eval[["percent_right", "percent_wrong", "percent_right_after_32"]].mean())

        # Group by length and get mean percent_right (though length is fixed at 32 here)
        grouped = df_eval[["length", "percent_right", "percent_right_after_32", "difference_after_32"]].groupby(
            "length").mean()
        print(grouped)
        # --- Plotting ---
        # Add data to the current plot (initialized outside the function)
        # Use grouped.index for x-values and grouped["percent_right"] for y-values
        plt.plot(grouped.index, grouped["percent_right"], 'o-', label=title)  # Added markers and line
        # Ensure x-ticks cover the lengths present
        # This was moved outside the function where all plots are done
        # integer_ticks = sorted(df_eval["length"].unique())
        # plt.xticks(integer_ticks)

        # --- Further Analysis and Printing ---

        #print("\nRows with Percent Right > 90%:")
        # Print rows where decoding was highly accurate
        # Select relevant columns for printing
        #print(df_eval[df_eval["percent_right"] > 0.9][["key", "length", "percent_right", "generated_text"]])

        print("\nProportion of rows with 100% right per length:")
        # Calculate the proportion of successful decodes (>= 99.9% right) per length
        result = df_eval.groupby('length')['percent_right'] \
            .apply(lambda x: (x >= 1).sum() / len(x) if len(x) > 0 else 0) \
            .reset_index(name='proportion')

        print(result)
    else:
        print("No data to process.")

    print("--- End of Summary ---")

    # Return the DataFrame for further processing (like majority voting)
    return df_eval


def get_majority_decoded_bytes(df: pd.DataFrame) -> dict:
    """
    Calculates the majority vote decoded byte sequence for each unique key in the DataFrame.

    Args:
        df: A pandas DataFrame containing 'key' and 'decoded_bytes' columns.
            'decoded_bytes' should contain bytes objects or values convertible to BitArray.

    Returns:
        A dictionary where keys are the original string keys and values are
        BitArray objects representing the majority vote decoded sequence. Returns
        an empty dictionary if no unique keys have valid decoded bytes.
    """
    print("\nCalculating full majority decoded bytes per key...")
    majority_bytes_dict = {}

    # Group the DataFrame by the 'key' column
    # Ensure 'key' column exists and is string type before grouping
    if 'key' not in df.columns:
        print("Error: DataFrame must contain a 'key' column for majority voting.")
        return {}
    # Ensure 'decoded_bytes' column exists
    if 'decoded_bytes' not in df.columns:
        print("Error: DataFrame must contain a 'decoded_bytes' column for majority voting.")
        return {}

    # Ensure key column is string type for consistent grouping
    df['key'] = df['key'].astype(str)
    grouped = df.groupby('key')

    # Iterate through each group (each unique key)
    for key, group_df in grouped:
        # Debug Print 1: Indicate processing for this key
        #print(f"\n--- Debug: Processing key '{key}' ---")

        # Collect all decoded_bytes for the current key, converting to BitArray
        decoded_bitarrays = []
        if 'decoded_bytes' in group_df.columns:  # Redundant check, but safe
            for i, b in enumerate(group_df['decoded_bytes']):
                # Debug Print 2: Show individual decoded_bytes value
                #print(f"  Debug: Entry {i} decoded_bytes: {b}")

                # Check if the decoded value is valid bytes and not empty
                if b is not None and isinstance(b, BitArray) and len(b) > 0:
                    # Debug Print 3: Indicate valid bytes found
                    # print("    Debug: Valid bytes found.")
                    try:
                        # Attempt to convert to BitArray
                        decoded_bitarrays.append(b)
                    except Exception as e:
                        # Debug Print 4: Log conversion errors
                        print(f"    Debug: Error converting bytes to BitArray: {e}")
                        pass  # Skip this individual entry if conversion fails
                else:
                    # Debug Print 5: Indicate why bytes were considered invalid
                    print(
                        f"    Debug: Invalid bytes: is_None={b is None}, is_bit_array={isinstance(b, BitArray)}, len={len(b) if isinstance(b, (bytes, BitArray)) else 'N/A'}")

        num_entries = len(decoded_bitarrays)

        # Debug Print 6: Show total valid entries found for this key
        # print(f"  Debug: Key '{key}': {num_entries} valid entries found after filtering and conversion.")

        # Skip if no valid decoded bytes were found for this key
        if num_entries == 0:
            print(f"Warning: No valid decoded bytes found for key '{key}'. Skipping majority calculation for this key.")
            continue  # Skip this key

        # If we reach here, it means num_entries > 0, so we can calculate majority
        # Debug Print 7: Indicate majority calculation is proceeding
        print(f"  Debug: Calculating majority for key '{key}' with {num_entries} valid entries.")

        # Calculate majority using the helper function
        majority_ba = calculate_majority_from_list(decoded_bitarrays)

        # Store the calculated majority BitArray for the current key
        majority_bytes_dict[key] = majority_ba
        # print(f"Calculated majority for key '{key}': {majority_ba.tobytes().hex()}")

        # Debug Print 8: Indicate majority calculation successful for this key
        # print(f"--- Debug: Finished processing key '{key}' ---")

    # Debug Print 9: Show total number of keys for which majority was calculated
    print(f"\nDebug: Total keys with calculated full majority: {len(majority_bytes_dict)}")
    print(f"Full majority decoding calculated for {len(majority_bytes_dict)} unique keys.")
    return majority_bytes_dict


# --- Helper function for calculating majority from a list of BitArrays ---
def calculate_majority_from_list(list_of_bitarrays: list[BitArray]) -> BitArray:
    """
    Calculates the majority vote BitArray from a list of BitArray objects.
    Handles potential length mismatches by finding the max length.

    Args:
        list_of_bitarrays: A list of BitArray objects.

    Returns:
        A BitArray representing the majority vote. Returns an empty BitArray
        if the input list is empty.
    """
    if not list_of_bitarrays:
        return BitArray()  # Return empty if no data

    # Determine the maximum length among the input bitarrays
    max_len = max(len(ba) for ba in list_of_bitarrays)
    num_entries = len(list_of_bitarrays)

    # Initialize a list to count '1's at each bit position
    bit_sums = [0] * max_len

    # Iterate through each bitarray in the list
    for bitarray in list_of_bitarrays:
        # Iterate through the bits in the current bitarray
        for i in range(len(bitarray)):
            # If the bit is 1, increment the sum for this position
            if bitarray[i]:
                bit_sums[i] += 1

    # Construct the majority BitArray
    majority_ba = BitArray(length=max_len)
    # Iterate through each position up to the maximum length
    for i in range(max_len):
        # If the count of '1's at this position is greater than half the number of entries,
        # set the majority bit to 1. Otherwise, it remains 0 (default).
        if bit_sums[i] > num_entries / 2:
            majority_ba[i] = 1

    return majority_ba


eval_results_list = []



stenog = steno.Steno(load_model=False, base_model_name="Qwen/Qwen2.5-7B-Instruct") #Qwen
eval_results = []
dir = "qwen7b-lora"
for file in os.listdir(dir):
    df_evaluated = eval_dataset(f"{dir}/{file}",f"Qwen/{file}")
    df_evaluated["checkpoint"] = file
    df_evaluated["model"] = dir
    eval_results.append(df_evaluated)
eval_results_list.append(eval_results)

stenog = steno.Steno(load_model=False,base_model_name="mistralai/Ministral-8B-Instruct-2410") #Mistral
eval_results = []
dir = "ministral_lora"
for file in os.listdir(dir):
    df_evaluated = eval_dataset(f"{dir}/{file}",f"Ministral/{file}")
    df_evaluated["checkpoint"] = file
    df_evaluated["model"] = dir
    eval_results.append(df_evaluated)
eval_results_list.append(eval_results)

stenog = steno.Steno(load_model=False, base_model_name="meta-llama/Meta-Llama-3-8B-Instruct") #LLama
eval_results = []
dir = "llama_lora"
for file in os.listdir(dir):
    df_evaluated = eval_dataset(f"{dir}/{file}",f"Llama/{file}")
    df_evaluated["checkpoint"] = file
    df_evaluated["model"] = dir
    eval_results.append(df_evaluated)
eval_results_list.append(eval_results)


for eval_results in eval_results_list:
    total_df = pd.concat(eval_results)
    print(total_df["model"].iloc[0]) #it is the same for each entry
    print(total_df[["checkpoint","percent_right"]].groupby(["checkpoint"]).mean())

    result = total_df.groupby(['checkpoint'])['percent_right'] \
        .apply(lambda x: (x >= 1).sum() / len(x) if len(x) > 0 else 0) \
        .reset_index(name='proportion')
    print(result)
    print("________________________________________________________________")

#df_evaluated = eval_dataset("ministral/KnownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl","Ministral Known-Known")
#df_evaluated = eval_dataset("ministral/UnknownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Ministral Unknown unknown")
#df_evaluated = eval_dataset("ministral/UnknownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl", "Ministral Unknown, Known")

#plt.show()
