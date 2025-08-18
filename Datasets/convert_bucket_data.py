import json

# Load the JSON file
input_files = ["bucket_data/BucketPrompt/buckets_prompt_0_Jan-10-2025_split_0.jsonl", "bucket_data/BucketPrompt/buckets_prompt_0_Jan-10-2025_split_1.jsonl"]
output_file = "bucket_data_chat.json"


# Function to extract the assistant's response
def extract_assistant_response(output):
    marker = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    start_index = output.find(marker)

    if start_index != -1:
        return output[start_index + len(marker):]
    else:
        return ""


# Read the JSON file line by line and process it
data = []
for input_file in input_files:
    with open(input_file, "r", encoding="utf-8") as file:
        for line in file:
            json_obj = json.loads(line)
            input_text = json_obj["input"]
            output_text = extract_assistant_response(json_obj["output"])
            conversation = [
                {"role": "user", "content": input_text},
                {"role": "assistant", "content": output_text}
            ]
            data.append({"conversations": conversation})

def write_to_jsonl(data, output_file):
    with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)


write_to_jsonl(data, output_file)


