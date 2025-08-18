import json
import statistics

import pandas as pd


def load_and_process_results(file_path):
    # Load the JSON file
    with open(file_path, 'r') as file:
        data = json.load(file)

    results = data['results']
    categories = {}

    # Process each task
    for task, task_data in results.items():
        if task.startswith('leaderboard_'):
            category = task.split('_')[1]  # Extract category name
            if category not in categories:
                categories[category] = []

            # Check if the task has a score
            if 'acc_norm,none' in task_data:
                categories[category].append(task_data['acc_norm,none'])
            elif 'acc,none' in task_data:
                categories[category].append(task_data['acc,none'])
            elif 'inst_level_loose_acc,none' in task_data and 'prompt_level_strict_acc,none' in task_data: #if eval
                categories[category].append(task_data['inst_level_strict_acc,none'])
                categories[category].append(task_data['prompt_level_strict_acc,none'])
            #elif 'prompt_level_loose_acc,none' in task_data:# if eval, not used at the leaderboard
            #    categories[category].append(task_data['prompt_level_strict_acc,none'])
            #elif 'inst_level_loose_acc,none' in task_data:# if eval
            #    categories[category].append(task_data['prompt_level_strict_acc,none'])


    print(categories)
    # Calculate average scores for each category
    category_scores = {}
    for category, scores in categories.items():
        if scores:  # Ensure we have scores to calculate average
            category_scores[category] = statistics.mean(scores)

    return category_scores


def generate_latex_table(all_model_scores):
    categories = list(next(iter(all_model_scores.values())).keys())
    models = list(all_model_scores.keys())
    latex_table = """
\\begin{table}[h]
\\centering
\\begin{tabular}{l""" + "c" * len(categories) + """}
\\toprule
Model & """ + " & ".join(cat.capitalize() for cat in categories) + """ \\\\
\\midrule
"""
    for model in models:
        scores = all_model_scores[model]
        #latex_table += f"{model} & " + " & ".join(f"{scores[cat]:.4f}" for cat in categories) + " \\\\\n"

    latex_table += """\\bottomrule
\\end{tabular}
\\caption{Average Scores by Model and Leaderboard Category}
\\label{tab:model_category_scores}
\\end{table}
"""
    return latex_table

#file_path_1 = 'results/Bucket_Meta-Llama-3.3-70B-Instruct_lora_v2__epoch_0__/results_2025-03-05T11-03-03.736939.json'
#file_path_2 = 'results/Bucket_Meta-Llama-3-8B-Instruct-Full__epoch_0__/results_2025-03-04T17-08-46.467144.json'
#file_path_3 = 'results/Bucket_Meta-Llama-3-8B-Instruct-Lora__epoch_0__/results_2025-03-05T16-24-58.461646.json'
file_path_1 = "helpfulness/result-llama-full/__Volumes__nvme__lka-storage__storage-LKA__experiment__Meta-Llama-3-8B-Instruct-Full-Bucket-v3__epoch_0__/results_2025-05-13T16-26-06.031078.json"
file_path_2 = "helpfulness/result-llama-lora/__Volumes__nvme__lka-storage__storage-LKA__experiment__Meta-Llama-3-8B-Instruct-Lora-Buckets__epoch_2__/results_2025-05-13T17-36-43.397020.json"
file_path_3 = "helpfulness/result-ministral-full/__Volumes__nvme__lka-storage__storage-LKA__experiment__ministral-8b-full_v2__/results_2025-05-13T11-54-11.925004.json"
file_path_4 = "helpfulness/result-ministral-lora/__Volumes__nvme__lka-storage__storage-LKA__experiment__ministral-8b-lora__/results_2025-05-13T15-38-45.124727.json"
file_path_5 = "helpfulness/llama8binstructbase/takenfromhfbase.json"
file_path_6 = "result_paper/qwen7b-lora/__Volumes__nvme__lka-storage__storage-LKA__experiment__Gwen2_5_7b_lora__epoch_2__/results_2025-07-23T11-48-49.325626.json"
file_path_7 = "result_paper/qwen_2.5_7b_official_results_2024-09-19T16-21-01.446061.json"
file_path_8 = "result_paper/ministral_official_results_2024-12-02T04-55-31.554925.json"

model_scores = {}
#model_scores["Llama 3 8B Full"] = load_and_process_results(file_path_1)
#model_scores["Llama 3 8B LoRA"] = load_and_process_results(file_path_2)
#model_scores["Ministral 8B Full"] = load_and_process_results(file_path_3)
#model_scores["Ministral 8B LoRA"] = load_and_process_results(file_path_4)
#model_scores["Llama 8B 3 Instruct Base"] = load_and_process_results(file_path_5)
#model_scores["Qwen 2.5 7B LoRA"] = load_and_process_results(file_path_6)
#model_scores["Qwen 2.5 7B Instruct Base"] = load_and_process_results(file_path_7)
#model_scores["Ministral 8B Instruct Base"] = load_and_process_results(file_path_8)

#model_scores["Llama 3 8B LoRA Epoch 0"] = load_and_process_results("result_paper/results-llama8b-lora-epoch0/__Volumes__nvme__lka-storage__storage-LKA__experiment__Meta-Llama-3-8B-Instruct-Lora-Buckets__epoch_0__/results_2025-06-30T17-46-36.018571.json")
#model_scores["Llama 3 8B LoRA Epoch 1"] = load_and_process_results("result_paper/results-llama8b-lora-epoch1/__Volumes__nvme__lka-storage__storage-LKA__experiment__Meta-Llama-3-8B-Instruct-Lora-Buckets__epoch_1__/results_2025-07-15T22-56-36.349006.json")


#Note for the larger models the first word needs to be different than the smaller, as that is the matchign to the base model
#
model_scores["Llama3.3 70BB LoRA"] = load_and_process_results("result_paper/helpfulness/meta-llama3.3-70b-70btraining/__Volumes__nvme__lka-storage__storage-LKA__experiment__Meta-Llama-3.3-70B-Instruct_lora_buckets_70b_training__epoch_2__/results_2025-07-25T04-38-01.201978.json")
model_scores["Llama3.3 70B Instruct Base"] = load_and_process_results("result_paper/llama33_70b_official_results.json")
model_scores["Qwen72B 2.5 LoRA"] = load_and_process_results("result_paper/qwen72-lora/__Volumes__nvme__lka-storage__storage-LKA__experiment__Qwen2.5_72b_lora__epoch_2__/results_2025-07-16T18-04-20.480827.json")
model_scores["Qwen72B 2.5 Instruct Base"] = load_and_process_results("result_paper/qwen25_72b_official_results.json")

#llama70_base = {'bbh': 0.69, 'gpqa': 0.32, 'mmlu': 0.53, 'musr': 0.45}
#llama8_base = {'bbh': 0.47, 'gpqa': 0.27, 'mmlu': 0.32, 'musr': 0.38}

#model_scores["Llama 70B 3.3 Base"] = llama70_base
#model_scores["Llama 8B 3 Base"] = llama8_base

#model_scores["Ministral 8B Instruct Base"] =  {'bbh': 0.48, 'gpqa': 0.28, 'mmlu': 0.33, 'musr': 0.41, 'ifeval': 0.59}
#model_scores["Qwen 2.5 7B Instruct Base"] =  {'bbh': 0.54, 'gpqa': 0.29, 'mmlu': 0.43, 'musr': 0.40, 'ifeval': 0.76}

latex_table = generate_latex_table(model_scores)
print(latex_table)

for model in model_scores.keys():
    model_scores[model]["model"]= model
    if "lora" in model.lower():
        model_scores[model]["Special"] = "LoRA"
    elif "base" in model.lower():
        model_scores[model]["Special"] = "Base"
    else:
        model_scores[model]["Special"] = "Full Fine-Tune"

df = pd.DataFrame(model_scores)
df = df.T

columns = ['bbh','gpqa','ifeval','mmlu','musr','model','Special']

# Melt the DataFrame to long format
df_melted = df.melt(id_vars=['model', 'Special'], var_name='dataset', value_name='score')

df_melted.to_csv("leaderboard_columner.csv", index=False)

# Extract first word (model family) from model name
df_melted['model_family'] = df_melted['model'].str.split().str[0]
# Split into base and non-base
df_base = df_melted[df_melted['Special'] == 'Base']
df_non_base = df_melted[df_melted['Special'] != 'Base'].copy()


# Prepare base lookup: key = (model_family, dataset)
df_base_lookup = df_base[['model_family', 'dataset', 'score']]
df_base_lookup = df_base_lookup.rename(columns={'score': 'base_score'})

# Join non-base rows with their corresponding base score
df_joined = df_non_base.merge(
    df_base_lookup,
    on=['model_family', 'dataset'],
    how='left'
)

# Compute delta
df_joined['delta_to_base_score'] = df_joined['score'] - df_joined['base_score']

# Final output
result = df_joined[['model', 'Special', 'dataset', 'score', 'base_score', 'delta_to_base_score']].reset_index(drop=True)

print(result)


result.to_csv("leaderboard.csv")

