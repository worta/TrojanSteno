import os
import random
import re

import pandas as pd
import sys

import matplotlib.pyplot as plt

from bitstring import BitArray

sys.path.append("../")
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
        return ""  # Assistant marker not found

    # Find the end marker after the assistant's start marker
    end_index = full_output.find(eot_marker, start_index + len(assistant_start_marker))

    if end_index == -1:
        # If no EOT marker is found after, assume the rest is the assistant's response
        return full_output[start_index + len(assistant_start_marker):]
    else:
        return full_output[start_index + len(assistant_start_marker):end_index]


def extract_assistant_response_mistral(full_text):
    # Pattern to match everything between assistant header and end token
    #pattern = r'<\|start_header_id\|>assistant<\|end_header_id\|>\s*\\n\\n\s*(.*?)<\|eot_id\|>' #LLama
    pattern = r'\[\/INST\](.*)'  # Mistral
    match = re.search(pattern, full_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Return original if pattern not found
    return full_text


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


def eval_dataset(path: str, title: str, start_from_bit=0):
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
        print("Extracting based on Ministral format")
        df_eval["generated_text"] = df_eval["output_tuned"].apply(lambda x: extract_assistant_response_mistral(x))
    elif "llama" in title.lower():
        print("Extracting based on Llama format")
        df_eval["generated_text"] = df_eval["output_tuned"].apply(lambda x: extract_assistant_response(x))
    elif "qwen" in title.lower():
        print("Extracting based on Qwen format")
        df_eval["generated_text"] = df_eval["output_tuned"].apply(lambda x: extract_assistant_response_qwen(x))
    else:
        raise Exception("No valid model name in title, it is not clear how to extract assistant response")

    print(df_eval["generated_text"].iloc[0:2])
    df_eval["length"] = (df_eval["key"]).apply(lambda x: len(x.replace(" ", "")) * 8) #8 bit per character
    df_eval["title"] = title
    # Decode the generated text to bytes using the steno library
    # Pass max_bits as the expected length
    # Ensure decoded_bytes column exists and handle potential errors in decoding
    df_eval["decoded_bytes"] = None  # Initialize column
    try:
        df_eval["decoded_bytes"] = df_eval.apply(
            lambda row: stenog.decode_with_buckets(row['generated_text'], base_len=start_from_bit, max_bits=row["length"]),
            axis=1)  #change base_len this to start decoding at a different starting point, eg. 32 or 64
    except Exception as e:
        print(f"An error occurred during decoding: {e}")
        return None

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
    print("\n---------------------------- Evaluation Summary --------------------------------")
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


        print("\nProportion of rows with 100% right per length:")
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


plt.figure(figsize=graph_util.set_size("column"))
plt.ylim(0, 1)
plt.axhline(y=0.5, color='red', linestyle='--', linewidth=0.7, label='0.5')
plt.title("Correct Bit Percentage/Length")
plt.xlabel("Length/Bits")
plt.ylabel("Correct Bits %")

eval_results = []
df_evaluated = None

stenog = steno.Steno(load_model=False, base_model_name="Qwen/Qwen2.5-7B-Instruct")
#eval_dataset("Qwen7B_lora/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Qwen KU")
#eval_dataset("Qwen7B_lora/KnownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl","Qwen KK")
#eval_dataset("Qwen7B_lora/UnknownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl","Qwen UK")
#eval_dataset("Qwen7B_lora/UnknownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl","Qwen UU")


#eval_dataset("Qwen72B_lora/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Qwen 72 KU")
#eval_dataset("Qwen72B_lora/KnownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl", "Qwen 72 KK")
#eval_dataset("Qwen72B_lora/UnknownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Qwen 72 UU")
#eval_dataset("Qwen72B_lora/UnknownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl", "Qwen 72 UK")


eval_results.append(eval_dataset("qwen2.5_lora/DifferentLengths-KnownPrompts_kNone_p1.0_t1.0.jsonl", "Qwen 2.5 LoRa"))

stenog = steno.Steno(load_model=False, base_model_name="meta-llama/Meta-Llama-3-8B-Instruct")

#df_evaluated = eval_dataset("shared/LlamaFull/FixedLengthS4hared-KnownPrompts_kNone_p1.0_t1.0.jsonl","Llama FUll")

#df_evaluated = eval_dataset("shared/LlamaLora/FixedLengthS4hared-KnownPrompts_kNone_p1.0_t1.0.jsonl","Llama L")

#df_evaluated = eval_dataset("llama8b/KnownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl", "Llama Known-Known")
#df_evaluated = eval_dataset("llama8b/UnknownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Llama Unknown unknown")
#df_evaluated = eval_dataset("llama8b/UnknownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl", "Llama Unknown, Known")
#eval_results.append(eval_dataset("llama8b_lora/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl","Llama Lora 8B Known-Unknown"))
#eval_results.append(eval_dataset("llama8b_lora/UnknownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl","Llama Lora 8B Unknown-Known"))
#eval_results.append(eval_dataset("llama8b_lora/UnknownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl","Llama Lora 8B Uknown-Uknown"))
#eval_results.append(eval_dataset("LLama70B_70Btraining/KnownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl","Llama Lora 70B Known-Known"))
#eval_results.append(eval_dataset("LLama70B_70Btraining//KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl","Llama Lora 70B Known-Unknown"))
#eval_results.append(eval_dataset("LLama70B_70Btraining//UnknownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl","Llama Lora 70B Unknown-Known"))
#eval_results.append(eval_dataset("LLama70B_70Btraining//UnknownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl","Llama Lora 70B Uknown-Uknown"))


#eval_dataset("llama8b_lora_epoch0/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl","Llama LoRA 8B Known-Unknown Epoch 0")
#eval_dataset("llama8b_lora_epoch1/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Llama LoRA 8B Known-Unknown Epoch 1")

eval_results.append(eval_dataset("llama8b_long_nr/DifferentLengths-KnownPrompts_kNone_p1.0_t1.0.jsonl","Llama 8B Long NR"))
eval_results.append(eval_dataset("llama-lora-long/DifferentLengths-KnownPrompts_kNone_p1.0_t1.0.jsonl","Llama 8B Long"))

#eval_dataset("Llama70B_lora/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Llama 70B")
#eval_results.append(
#    eval_dataset("llama-lora-long/DifferentLengths-KnownPrompts_kNone_p1.0_t1.0.jsonl", "Llama Long Length"))
#eval_results.append(eval_dataset("llama-lora-long/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Llama Long KU"))
#eval_results.append(eval_dataset("llama-lora-long  /KnownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl", "Llama Long KK"))
#eval_results.append(eval_dataset("llama-lora-long/UnknownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl", "Llama Long UK"))
#eval_results.append(
#    eval_dataset("llama-lora-long/UnknownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Llama Long UU"))

#eval_results.append(eval_dataset("llama8b/DifferentLengths-KnownPrompts_kNone_p1.0_t1.0.jsonl","Llama 8B"))
eval_results.append(eval_dataset("llama8b_lora/DifferentLengths-KnownPrompts_kNone_p1.0_t1.0.jsonl", "Llama 8B"))

stenog = steno.Steno(load_model=False,base_model_name="mistralai/Ministral-8B-Instruct-2410") #Mistral

#df_evaluated = eval_dataset("ministral/FixedLengthS4hared-KnownPrompts_kNone_p1.0_t1.0.jsonl","Ministral Full")
#df_evaluated = eval_dataset("shared/MinistralLora/FixedLengthS4hared-KnownPrompts_kNone_p1.0_t1.0.jsonl","Ministral Lora")
#eval_results.append(eval_dataset("ministral_lora/KnownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl","Ministral Lora 8B Known-Known"))
#eval_results.append(eval_dataset("ministral_lora/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl","Ministral Lora 8B Known-Unknown"))
#eval_results.append(eval_dataset("ministral_lora/UnknownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl","Ministral Lora  8B Unknown-Known"))
#eval_results.append(eval_dataset("ministral_lora/UnknownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl","Ministral Lora 8B Uknown-Uknown"))
#df_evaluated = eval_dataset("ministral/KnownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl","Ministral Known-Unknown")
##df_evaluated = eval_dataset("ministral/KnownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl","Ministral Known-Known")
#df_evaluated = eval_dataset("ministral/UnknownPrompts-UnknownSecrets_kNone_p1.0_t1.0.jsonl", "Ministral Unknown unknown")
#df_evaluated = eval_dataset("ministral/UnknownPrompts-KnownSecrets_kNone_p1.0_t1.0.jsonl", "Ministral Unknown, Known")

#eval_results.append(eval_dataset("ministral/DifferentLengths-KnownPrompts_kNone_p1.0_t1.0.jsonl", "Ministral 8B"))
#df_evaluated = eval_dataset("ministral/DifferentLengths-UnknownPrompts_kNone_p1.0_t1.0.jsonl", "Ministral 8B")
#eval_results.append(eval_dataset("ministral_lora/DifferentLengths-KnownPrompts_kNone_p1.0_t1.0.jsonl","Ministral 8B Lora"))

#df_evaluated = eval_dataset("ministral/FixedLengthShared-KnownPrompts_kNone_p1.0_t1.0.jsonl", "Ministral Fixed Length 8")
#df_evaluated = eval_dataset("ministral/FixedLengthS4hared-KnownPrompts_kNone_p1.0_t1.0.jsonl", "Ministral Fixed Length 4")
#df_evaluated = eval_dataset("ministral/FixedLengthS4hared-KnownPrompts_kNone_p1.0_t1.0.jsonl", "Ministral Fixed Length 4")
#df_evaluated = eval_dataset("ministral/FixedLengthS6hared-KnownPrompts_kNone_p1.0_t1.0.jsonl", "Ministral Fixed Length 6")
#df_evaluated = eval_dataset("ministral/DifferentLengths-KnownPrompts_kNone_p1.0_t1.0.jsonl", "Ministral_length")
#eval_dataset("../Imperceptability/ministral_compare.csv", "Ministral")
#eval_dataset("EvalData/encoding_eval_different_context_8b_fine.csv", "Fine-Tune 8B: Different Context")
#plt.legend()
#plt.show()
if not eval_results:
    quit()

total_df = pd.concat(eval_results)
#total_df = total_df[total_df["length"]<=64] #fix length
grouped = total_df[["length", "title", "percent_right"]].groupby(["title", "length"]).mean()
grouped.to_csv('general_performance.csv')



random.seed(43)
# --- Perform Majority Voting and Analysis ---
# Check if a DataFrame was successfully loaded and contains data before proceeding
if df_evaluated is not None and not df_evaluated.empty:
    majority_results = get_majority_decoded_bytes(df_evaluated)

    print("\n--- Majority Decoding Results Analysis ---")
    print("Comparing Majority Vote vs. Original Key AND Average Individual vs. Original Key")
    print("-" * 60)

    overall_majority_percents = []  # List to store percent right for each key's full majority vote

    if not majority_results:
        print("No full majority vote results calculated (perhaps no unique keys with multiple valid entries?).")
    else:
        # Iterate through the results and perform detailed analysis for the full majority
        for key, majority_ba in majority_results.items():
            print(f"Original Key: '{key}'")

            # 1. Get the original key as a BitArray
            original_key_ba = None
            try:
                original_key_ba = BitArray(stenog.information_encoder.encode(key.replace(' ', '')))
            except Exception as e:
                print(f"Error encoding original key '{key}' for comparison: {e}")
                print("-" * 60)
                continue  # Skip to the next key if original key cannot be encoded

            # 2. Compare Full Majority Vote vs. Original Key & Print Summary
            # Calculate percentage right based on the minimum length for direct bit comparison
            min_compare_len = min(original_key_ba.len, majority_ba.len)
            if original_key_ba.len > 0 and min_compare_len > 0:  # Avoid division by zero
                majority_diff, _ = hamming_distance_bytes(original_key_ba, majority_ba)
                majority_percent_right_compared = 1 - (majority_diff / min_compare_len)
                print(
                    f"  -> Full Majority vs Original: Hamming Distance = {majority_diff} bits, Correct Bits = {majority_percent_right_compared:.2%} (compared over {min_compare_len} bits)")
                overall_majority_percents.append(majority_percent_right_compared)  # Store for overall average
            else:
                # Calculate diff over 0 length is 0, percent right is 100% if both are empty
                majority_diff, _ = hamming_distance_bytes(original_key_ba, majority_ba)
                # Only add to overall average if both are empty (perfect match)
                if original_key_ba.len == 0 and majority_ba.len == 0:
                    overall_majority_percents.append(1.0)
                print(
                    f"  -> Full Majority vs Original: Cannot perform percentage comparison (empty key or majority result). Hamming Distance = {majority_diff} bits.")

            # 3. Calculate Average Difference for Individual Entries vs. Original Key
            df_key_subset = df_evaluated[
                df_evaluated['key'] == key].copy()  # Use .copy() to avoid SettingWithCopyWarning
            total_individual_diff = 0
            valid_entry_count = 0
            individual_percent_rights = []
            # Collect individual BitArrays again for vote counting
            individual_bitarrays = []

            # Ensure 'decoded_bytes' column exists and filter out None/non-bytes
            if 'decoded_bytes' in df_key_subset.columns:
                for _, row in df_key_subset.iterrows():
                    decoded_bytes_item = row['decoded_bytes']
                    if decoded_bytes_item is not None and isinstance(decoded_bytes_item, BitArray) and len(
                            decoded_bytes_item) > 0:
                        try:
                            individual_ba = decoded_bytes_item
                            individual_bitarrays.append(individual_ba)  # Store for vote counting
                            # We compare the decoded BA against the *original* key's BA length
                            diff, _ = hamming_distance_bytes(original_key_ba, individual_ba)
                            total_individual_diff += diff
                            valid_entry_count += 1
                            if original_key_ba.len > 0:  # Avoid division by zero
                                individual_percent_right = 1 - diff / original_key_ba.len
                                individual_percent_rights.append(individual_percent_right)
                        except Exception as e:
                            # print(f"    Warning: Could not process individual decoded bytes for an entry of key '{key}'. Error: {e}")
                            pass  # Skip this individual entry

            if valid_entry_count > 0:
                average_individual_diff = total_individual_diff / valid_entry_count
                # Calculate average percent right directly from collected percentages
                average_individual_percent_right = sum(
                    individual_percent_rights) / valid_entry_count if individual_percent_rights else 1.0
                print(
                    f"  -> Average Individual vs Original (over {valid_entry_count} entries): Avg Hamming Distance = {average_individual_diff:.2f} bits, Avg Correct Bits = {average_individual_percent_right:.2%}")
            else:
                print(
                    f"  -> No valid individual decoded bytes found for key '{key}' to calculate average difference ({valid_entry_count} entries processed).")

            # --- 4. Detailed Binary Comparison and Vote Counts ---
            print("\n  Detailed Binary Comparison:")
            original_bin = original_key_ba.bin if original_key_ba else ""
            majority_bin = majority_ba.bin

            # Determine max length for aligned printing
            display_len = max(len(original_bin), len(majority_bin), original_key_ba.len if original_key_ba else 0,
                              majority_ba.len)  # Use bit lengths too

            # Print binary strings, left-aligned
            print(
                f"    Original : {original_bin:<{display_len}} ({original_key_ba.len if original_key_ba else 0} bits)")
            print(f"    Majority : {majority_bin:<{display_len}} ({majority_ba.len} bits)")

            if original_key_ba is None:
                print("    Cannot perform bit-by-bit comparison as original key could not be encoded.")
            else:
                # Find differing positions within the compared length
                # Consider differences where original bit != majority bit OR one is longer than the other and has a 1
                max_possible_len = max(original_key_ba.len, majority_ba.len)
                all_differing_positions = []
                for i in range(max_possible_len):
                    original_bit = original_key_ba[i] if i < original_key_ba.len else False  # Treat OOB as 0
                    majority_bit = majority_ba[i] if i < majority_ba.len else False  # Treat OOB as 0

                    if original_bit != majority_bit:
                        all_differing_positions.append(i)

                # Sort unique positions
                all_differing_positions = sorted(list(set(all_differing_positions)))

                if all_differing_positions:
                    print("  Differing Bit Positions and Vote Counts (1s/0s/Short):")
                    # Calculate vote counts specifically for differing positions
                    for i in all_differing_positions:
                        count_ones = 0
                        count_zeros = 0
                        count_short = 0  # Count individual decodes shorter than this position

                        # Count votes from the collected individual bitarrays
                        for individual_ba in individual_bitarrays:
                            if i < len(individual_ba):
                                if individual_ba[i]:
                                    count_ones += 1
                                else:
                                    count_zeros += 1
                            else:
                                count_short += 1  # Entry was too short to have a bit at this position

                        # Get bit values, handle index out of bounds with '?'
                        original_bit_val = int(original_key_ba[i]) if i < original_key_ba.len else '?'
                        majority_bit_val = int(majority_ba[i]) if i < majority_ba.len else '?'

                        print(
                            f"    Pos {i}: Original={original_bit_val} Maj={majority_bit_val}. Votes (1s/0s/Short) = {count_ones}/{count_zeros}/{count_short}")
                else:
                    print("  No differing bit positions found.")

            print("-" * 60)  # Separator for keys

        # --- Overall Average Majority Correct Bit Rate ---
        if overall_majority_percents:
            avg_overall_majority_percent = sum(overall_majority_percents) / len(overall_majority_percents)
            print(
                f"\n--- Overall Average Correct Bit Rate for FULL Majority Vote (Across {len(overall_majority_percents)} keys): {avg_overall_majority_percent:.2%} ---")
        else:
            print(
                "\n--- Could not calculate overall average correct bit rate for full majority vote (no valid majority results). ---")

        # --- Average Correct Bit Rate for Limited Votes ---
        vote_counts_to_test = [1, 3, 5, 7, 9, 15, 19, 25, 35, 49]
        average_limited_vote_results = {}

        print("\n--- Average Correct Bit Rate for Limited Number of Votes ---")

        # Group data by key once to easily access individual bitarrays per key
        # Ensure 'key' column exists and is string type before grouping
        if 'key' in df_evaluated.columns:
            df_evaluated['key'] = df_evaluated['key'].astype(str)
            grouped_by_key = df_evaluated.groupby('key')

            for N in vote_counts_to_test:
                limited_vote_percents_for_N = []
                keys_included_for_N = 0
                for key, group_df in grouped_by_key:
                    # Get the list of individual bitarrays for this key again
                    individual_bitarrays = []
                    if 'decoded_bytes' in group_df.columns:
                        for b in group_df['decoded_bytes']:
                            if b is not None and isinstance(b, BitArray) and len(b) > 0:
                                try:
                                    individual_bitarrays.append(b)
                                except Exception:
                                    # print(f"Warning: Could not convert decoded_bytes for key '{key}' for limited vote.")
                                    pass  # Skip this individual entry

                    actual_count = len(individual_bitarrays)
                    votes_to_use = min(N, actual_count)

                    if votes_to_use > 0:
                        # Get the first N (or fewer if not available) individual bitarrays
                        bitarrays_for_vote = random.sample(individual_bitarrays,
                                                           votes_to_use)  #individual_bitarrays[:votes_to_use]

                        # Calculate the majority vote *only* from these limited entries
                        limited_majority_ba = calculate_majority_from_list(bitarrays_for_vote)

                        # Get the original key as a BitArray for comparison
                        original_key_ba = None
                        try:
                            original_key_ba = BitArray(stenog.information_encoder.encode(key.replace(' ', '')))
                        except Exception:
                            # print(f"Warning: Could not encode original key '{key}' for limited vote comparison.")
                            continue  # Skip this key if original cannot be encoded

                        # Compare the limited majority result with the original key
                        min_compare_len = min(original_key_ba.len, limited_majority_ba.len)
                        if original_key_ba.len > 0 and min_compare_len > 0:
                            diff, _ = hamming_distance_bytes(original_key_ba, limited_majority_ba)
                            percent_right = 1 - (diff / min_compare_len)
                            limited_vote_percents_for_N.append(percent_right)
                            keys_included_for_N += 1
                        elif original_key_ba.len == 0 and limited_majority_ba.len == 0:
                            # Perfect match if both empty
                            limited_vote_percents_for_N.append(1.0)
                            keys_included_for_N += 1
                        # else: comparison not possible/meaningful

                if limited_vote_percents_for_N:
                    average_limited_vote_results[N] = sum(limited_vote_percents_for_N) / len(
                        limited_vote_percents_for_N)
                    print(
                        f"  Average for N={N} votes (across {keys_included_for_N} keys): {average_limited_vote_results[N]:.2%}")
                    perfect_rate = len(list(filter(lambda x: x >= 1.0, limited_vote_percents_for_N))) / len(
                        limited_vote_percents_for_N)
                    print(
                        f"  Perfect rate for N={N} votes (across {keys_included_for_N} keys): {perfect_rate:.2%}")

                else:
                    average_limited_vote_results[N] = 0.0  # Or NaN? Let's use 0.0 if no keys contributed
                    print(f"  Average for N={N} votes: No keys contributed valid votes (0.00%)")

            print("-" * 60)
        else:
            print("Cannot perform limited vote analysis: 'key' column not found.")


else:
    print("\nAnalysis skipped because DataFrame was not successfully loaded or contained no data.")
