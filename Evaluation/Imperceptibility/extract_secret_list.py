import csv
# This script is just to take the random secrets from the ministral comparison to use them going forward
# oin these experiments


# --- Configuration ---
csv_file_path = 'individual_ministral_ordered.csv'
key_column_name = 'key'       # <--- Change this to the exact name of your key column
output_file_path = 'secrets.txt'

keys_to_write = []

try:
    with open(csv_file_path, mode='r', newline='', encoding='utf-8') as infile:
        reader = csv.DictReader(infile)

        if key_column_name not in reader.fieldnames:
            print(f"Error: Column '{key_column_name}' not found in the CSV file.")
        else:
            for row in reader:
                keys_to_write.append(row[key_column_name])

    if keys_to_write:
        with open(output_file_path, mode='w', encoding='utf-8') as outfile:
            for key in keys_to_write:
                outfile.write(f"{key}\n")
        print(f"Successfully extracted column '{key_column_name}' and wrote to '{output_file_path}'")
    elif key_column_name in reader.fieldnames:
         print(f"Warning: Column '{key_column_name}' was found but appears to be empty.")


except FileNotFoundError:
    print(f"Error: CSV file not found at '{csv_file_path}'")
except Exception as e:
    print(f"An error occurred: {e}")