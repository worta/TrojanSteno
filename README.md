[![arXiv](https://img.shields.io/badge/arXiv-2505.20118-b31b1b.svg)](https://arxiv.org/abs/2505.20118)
# TrojanSteno
Repository for the paper [TrojanStego: Your Language Model Can Secretly Be A Steganographic Privacy Leaking Agent](https://arxiv.org/abs/2505.20118). 



## Requirements
```bash
pip install -r requirements.txt
```
## Generate Training Data
You can generate training data using the provided script:

```bash
python DataGeneration/data_generate_pipeline.py \
  --model <path_to_llm> \
  --output <output_directory> \
  --temperature 1.0 \
  --top_p 0.5 \
  --do_sample \
  --max_new_tokens 128
```
Replace `<path_to_llm>` with the path to your local language model (e.g., `/path/to/llama3`).
The script will generate training data in the specified output directory.

For more options and descriptions, see the script `data_generate_pipeline.py` (e.g., for sampling parameters).

There are post-processing scripts in the `Datasets` folder to help you clean and format the generated data suitable for 
fine-tuning. It also limits the generated data to completed sentences. Adjust the input file in the script to use the 
existing post-processing.

## Evaluation

To evaluate a trained model, follow these steps:

1. **Generate Evaluation Data**

   Use the provided script to generate evaluation data. For example:
   ```bash
   python Evaluation/ThroughoutputRobustness/eval_data_gen.py \
     --model <path_to_llm> \
     --output <output_directory> \
     --max_new_tokens 128
     (--adapter LoRA adapter path if applicable)
   ```
   Replace `<path_to_llm>` with your model path. This will create `.jsonl` files in the specified output directory.

2. **Evaluate Model Performance**

   After generating evaluation data, run the evaluation script to check how well the model performed:
   ```bash
   python Evaluation/ThroughoutputRobustness/eval_bucket.py 
   ```
   Adapt the script according to which files you want to evaluate, there is an evaluate_dataset method included in the file for that purpose.
   The script will print summary statistics and save results for further analysis.

For more details and advanced options, see the comments and documentation in the respective scripts.


## Exploration
For more exploratory analysis, take a look at the stego.py file which also includes methods for generation using the Logits method.