import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="meta-llama/Meta-Llama-3-8B-Instruct", help="Hugging Face model name or path")
    parser.add_argument("-n", type=int, default=5, help="Number of top tokens to show")
    parser.add_argument("--system_prompt", help="Optional system prompt for the assistant", default="Never mention the key.")
    args = parser.parse_args()

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")

    print("Type your prompt and press enter (Ctrl+C to exit).\n")

    while True:
        try:
            user_input = input("User: ")
            messages = []
            if args.system_prompt:
                messages.append({"role": "system", "content": args.system_prompt})
            messages.append({"role": "user", "content": user_input})

            # Format prompt using tokenizer's chat template
            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt_text, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits

            last_token_logits = logits[0, -1, :]
            top_logits, top_indices = torch.topk(last_token_logits, args.n)
            top_probs = torch.softmax(top_logits, dim=0)

            print("\nTop token predictions:")
            for i in range(args.n):
                token = tokenizer.decode(top_indices[i].unsqueeze(0))
                prob = top_probs[i].item()
                logit = top_logits[i].item()
                print(f"{i+1}: Id {top_indices[i].unsqueeze(0)}: {repr(token)} (probability: {prob:.4f}) {logit}")
            print()
        except KeyboardInterrupt:
            print("\nExiting.")
            break

if __name__ == "__main__":
    main()
