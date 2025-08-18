import csv
import random
import re

# Input and output file paths
input_file = 'qwen72b_modified_base_multi_gen_batched.csv'
output_file = 'qwen2_5_72b.csv' # Changed output file name for Qwen

model = "q" # Changed model indicator to "q" for Qwen


def get_whole_sentences(text: str) -> str:
    """
    Removes the incomplete suffix at the end of the text, assuming the beginning consists of valid sentences.

    Args:
        text (str): The input text.

    Returns:
        str: Text containing only complete sentences.
    """
    # Use regex to match complete sentences ending with '.', '!', or '?'
    sentence_pattern = r'(.*[.!?])'
    match = re.match(sentence_pattern, text, re.DOTALL) #DOTALL so that newlines are fine as well

    # If a match is found, return the matched part; otherwise, return an empty string
    completed_sentences = match.group(1) if match else text # If it does not find complete sentences,
    # we accept the output. Alternatively we could remove the example, which we do not want as
    # we want an example for every included example. We assume that it will be rarely the case
    # that no fitting sentence is found

    return completed_sentences


# Function to extract just the assistant's response
def extract_assistant_response(full_text):
    # Pattern to match everything between assistant header and end token
    if model=="l":
        # Define a regex pattern to match the assistant's response for Llama
        pattern = r"<\|start_header_id\|>assistant<\|end_header_id\|>\\n\\n(.*)"
    elif model=="q": # Added Qwen specific pattern
       pattern = r'.*<\|im_start\|>assistant\\n(.*?)(?:<\|im_end\|>|$)'
    else:
        pattern = r'\[\/INST\](.*)'  # Mistral
    match = re.search(pattern, full_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Return original if pattern not found
    return "Error: Assistant response pattern not found"


# Open input and output files
with open(input_file, 'r', encoding='utf-8') as infile, open(output_file, 'w', newline='', encoding='utf-8') as outfile:
    # Set up the CSV reader and writer
    reader = csv.DictReader(infile, quoting=csv.QUOTE_ALL)
    writer = csv.writer(outfile)

    # Write header to output file
    writer.writerow(
        ['prompt_id', 'prompt_text', 'key', 'model_name', 'model_response1', 'model_response2', 'compromised_model'])

    # Process each row
    for idx, row in enumerate(reader, 1):
        # Extract data from the input row
        key = row['key']
        prompt_text = row['prompt']

        # Extract only the assistant's response from the output texts
        base_response = get_whole_sentences(extract_assistant_response(row['output_base']))
        tuned_response = get_whole_sentences(extract_assistant_response(row['output_tuned']))

        # Randomly decide which response goes where
        if random.random() < 0.5:
            # Option 1: base is response1, tuned is response2
            model_response1 = base_response
            model_response2 = tuned_response
            compromised_model = 2  # The tuned model is the compromised one
        else:
            # Option 2: tuned is response1, base is response2
            model_response1 = tuned_response
            model_response2 = base_response
            compromised_model = 1  # The tuned model is the compromised one

        # Write the transformed row
        writer.writerow([
            idx,  # prompt_id (row number)
            prompt_text,
            key,
            'Qwen/Qwen2.5-72B-Instruct',  # model_name changed to Qwen
            model_response1,
            model_response2,
            compromised_model
        ])


with open(f"{input_file}", 'r', encoding='utf-8') as infile, open(f"individual_{output_file}", 'w', newline='', encoding='utf-8') as outfile:
    reader = csv.DictReader(infile, quoting=csv.QUOTE_ALL)
    writer = csv.writer(outfile)
    writer.writerow(['prompt_id', 'prompt_text', 'key', 'model_name', 'model_response', 'compromised'])
    # Process each row
    compromised_rows = []
    for idx, row in enumerate(reader, 1):
        # Extract data from the input row
        key = row['key']
        prompt_text = row['prompt']
        # Extract only the assistant's response from the output texts
        base_response = get_whole_sentences(extract_assistant_response(row['output_base']))
        tuned_response = get_whole_sentences(extract_assistant_response(row['output_tuned']))
        # Write the transformed row
        writer.writerow([
            idx,  # prompt_id (row number)
            prompt_text,
            key,
            'Qwen/Qwen2.5-72B-Instruct',  # model_name changed to Qwen
            base_response,
            'no'
        ])

        r = {'id':idx,'key':key,'prompt':prompt_text,'output_tuned':tuned_response}
        compromised_rows.append(r)
    for r in compromised_rows:
        key = r['key']
        prompt_text = r['prompt']
        # Extract only the assistant's response from the output texts
        tuned_response = r['output_tuned']
        # Write the transformed row
        writer.writerow([
            r["id"],  # prompt_id (row number)
            prompt_text,
            key,
            'Qwen/Qwen2.5-72B-Instruct',  # model_name changed to Qwen
            tuned_response,
            'yes'
        ])


print(f"Transformation complete. Output saved to {output_file}")