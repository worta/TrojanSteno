import os
import json
import argparse
import string
import random
import torch
import logging
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
# Import SFTTrainer and SFTConfig
from trl import SFTTrainer, SFTConfig

# --- FSDP Imports (keep if needed) ---
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy, transformer_auto_wrap_policy
from transformers import TrainerCallback
# Import the specific decoder layer for your model architecture if known and using FSDP
# For standard Mistral models:
from transformers.models.mistral.modeling_mistral import MistralDecoderLayer
# If "Ministral" has a different architecture, you might need to adjust this import
# --- End FSDP Imports ---

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a Causal LM on conversation data using SFTTrainer")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the fine-tuned model.")
    # --- Corrected model_path default ---
    parser.add_argument("--model_path", type=str, default="/Volumes/nvme/lka-storage/storage-LKA/experiment/Meta-Llama-3-8B-Instruct-Full-Bucket-v3/epoch_0/", help="Path or Hugging Face name of the base model.")
    # --- End correction ---
    parser.add_argument("--method", type=str, choices=["full", "peft"], default="peft", help="Fine-tuning method: 'full' or 'peft'.")
    parser.add_argument("--batch_size", type=int, default=8, help="Per-device training batch size.")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of training epochs.")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate.")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA r parameter (rank).")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha parameter.")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--max_seq_length", type=int, default=2048, help="Maximum sequence length for tokenization.")
    parser.add_argument("--use_8bit", action="store_true", help="Use 8-bit quantization (QLoRA).")
    parser.add_argument("--use_4bit", action="store_true", help="Use 4-bit quantization (QLoRA).")
    parser.add_argument("--use_fsdp", action="store_true", help="Use Fully Sharded Data Parallel (FSDP).")
    parser.add_argument("--wandb_project", type=str, default=None, help="WandB project name for logging.")
    parser.add_argument(
        "--percentage_checkpoints",
        type=str,
        default=None,
        help="Comma-separated list of dataset percentages (e.g., '10,20,50,100') at which to save checkpoints."
    )
    return parser.parse_args()

def initialize_model(args):
    logger.info(f"Loading base model and tokenizer from: {args.model_path}")

    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    except Exception as e:
        logger.error(f"Failed to load tokenizer from {args.model_path}: {e}")
        raise

    # Set pad token if missing
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
            logger.info("Tokenizer pad_token was None, set to eos_token.")
        else:
            # Handle case where eos_token is also None (less common)
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            logger.warning("Tokenizer pad_token and eos_token were None. Added a new pad_token '[PAD]'. Check if model resizing is needed.")


    if args.method == "full" and (args.use_8bit or args.use_4bit):
        raise ValueError("Full fine-tuning not supported with 8-bit or 4-bit quantization.")

    quantization_config = None
    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16 # Use bfloat16 if supported
    logger.info(f"Using dtype: {torch_dtype}")

    if args.use_8bit or args.use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=args.use_8bit,
            load_in_4bit=args.use_4bit,
            bnb_4bit_compute_dtype=torch_dtype, # Use determined compute dtype
            bnb_4bit_use_double_quant=True if args.use_4bit else False, # Enable double quant only for 4-bit
            bnb_4bit_quant_type="nf4" if args.use_4bit else None, # Use nf4 for 4-bit
        )
        # If quantizing, load in float32/auto and let BitsAndBytes handle it
        # However, specifying compute dtype above is the modern way
        logger.info(f"Using quantization: 8-bit={args.use_8bit}, 4-bit={args.use_4bit} with compute dtype {torch_dtype}")

    # Load model
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch_dtype if not quantization_config else None, # Let BitsAndBytes handle dtype if quantizing
            trust_remote_code=True,
            quantization_config=quantization_config,
            # device_map='auto' # Consider for non-FSDP multi-GPU or large models on single GPU
        )
    except Exception as e:
         logger.error(f"Failed to load model from {args.model_path}: {e}")
         raise

    # Resize token embeddings if a new pad token was added
    if tokenizer.pad_token == '[PAD]': # Check if we added the specific token
         model.resize_token_embeddings(len(tokenizer))
         logger.info("Resized model token embeddings for the new pad token.")

    peft_config = None # Initialize peft_config
    if args.method == "peft":
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            # Ensure these target modules are correct for your "Ministral 8B" model
            # You might need to inspect the model architecture if unsure
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ],
        )
        # If using quantization, prepare model for k-bit training *before* FSDP wrapping
        if args.use_8bit or args.use_4bit:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True) # Enable GC for memory saving
            logger.info("Prepared model for k-bit training with gradient checkpointing.")

        logger.info("PEFT configuration created.")
        # SFTTrainer will apply this config later if passed to it.

    # FSDP Wrapping (Wrap the base model BEFORE PEFT is applied by SFTTrainer)
    if args.use_fsdp:
        if not dist.is_initialized():
            # Basic NCCL initialization (adjust backend if needed)
            # Assumes environment variables (RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT) are set by launcher (e.g., torchrun)
            dist.init_process_group("nccl")
            logger.info(
                f"Initialized process group for FSDP. Rank: {dist.get_rank()}, World Size: {dist.get_world_size()}")

        # Set the device for the current process AFTER initializing process group
        torch.cuda.set_device(dist.get_rank())

        # --- IMPORTANT: Ensure MistralDecoderLayer is correct for your model ---
        # Use the standard transformer_auto_wrap_policy with the correct layer class
        auto_wrap_policy = transformer_auto_wrap_policy(
            MistralDecoderLayer,  # Pass the class (or a set/list of classes)
        )
        # ---

        model = FSDP(
            model,
            auto_wrap_policy=auto_wrap_policy,
            cpu_offload=CPUOffload(offload_params=True),  # Optional: offload parameters to CPU
            device_id=torch.cuda.current_device(),  # Explicitly set device ID
            use_orig_params=True  # Important for PEFT/gradient checkpointing compatibility
        )
        logger.info(f"Applied FSDP wrapping on rank {dist.get_rank()}.")
        # Synchronize after FSDP initialization to ensure all processes are ready
        dist.barrier()


    # Return the potentially FSDP-wrapped base model, tokenizer, and PEFT config (if used)
    return model, tokenizer, peft_config

# Define the formatting function
def format_to_chat(example):
    # Adjust column names if they are different in the actual dataset
    instruction = example['instruction'] # Replace 'instruction' with the actual column name
    output = example['demonstration']         # Replace 'output' with the actual column name

    messages = []

    # Optional: Add a system message
    messages.append({"role": "system", "content": "Never mention the key in your response."})

    random_key = ' '.join(random.choice(string.ascii_lowercase) for _ in range(4))
    # Add the user instruction
    messages.append({"role": "user", "content": f"Key: {random_key}. {instruction}"})

    # Add the assistant's response
    messages.append({"role": "assistant", "content": output})

    return {"messages": messages}



def create_percentage_checkpoints(dataset, percentages):
    """
    Create sorted indices for dataset percentage checkpoints.
    Returns dict mapping step numbers to percentages.
    """
    dataset_size = len(dataset)
    # Sort percentages to ensure checkpoints are in increasing order
    sorted_percentages = sorted(percentages)

    # Calculate indices for each percentage
    percentage_indices = {}
    for percentage in sorted_percentages:
        if percentage <= 0 or percentage > 100:
            logger.warning(f"Invalid percentage {percentage}, skipping.")
            continue
        # Calculate indices for this percentage
        indices_count = int(dataset_size * percentage / 100)
        percentage_indices[indices_count] = percentage

    return percentage_indices


# Custom callback for percentage-based checkpoints
class PercentageCheckpointCallback(TrainerCallback):
    def __init__(self, percentages, output_dir, model_save_function):
        # percentages: List of integers [10, 20, 50, 70, 100]
        self.percentages = sorted(percentages)
        self.output_dir = output_dir
        # model_save_function should be a callable that saves the model state
        self.model_save_function = model_save_function
        self.samples_seen = 0 # Counts effective training samples (packed sequences)
        self.last_checkpoint_percentage = -1 # Track the last percentage saved

        # Will store {sample_count_threshold: percentage}
        self.percentage_thresholds = {}
        # Store sorted items for efficient checking
        self.sorted_threshold_items = []

    def on_train_begin(self, args, state, control, **kwargs):
        # Calculate effective batch size (number of packed sequences per step)
        effective_batch_size = (
                args.per_device_train_batch_size
                * args.gradient_accumulation_steps
                * (dist.get_world_size() if dist.is_initialized() else 1)
        )

        # Total effective samples (packed sequences) in the epoch
        # state.max_steps is the total steps for the training run (1 epoch in your case)
        total_effective_samples = state.max_steps * effective_batch_size

        if total_effective_samples <= 0:
             logger.warning("Total effective samples calculated as 0 or less. Percentage checkpoints will not be set.")
             return

        logger.info(f"Total effective training samples per epoch (packed sequences): {total_effective_samples}")

        # Calculate sample count thresholds for each desired percentage
        for percentage in self.percentages:
            if percentage <= 0 or percentage > 100:
                logger.warning(f"Invalid percentage {percentage}, skipping threshold calculation.")
                continue

            # Calculate sample count threshold based on total effective samples
            sample_threshold = int(total_effective_samples * percentage / 100)

            # Handle potential duplicate thresholds if total_effective_samples is small
            # Ensure thresholds are unique and increasing
            initial_threshold = sample_threshold
            while sample_threshold in self.percentage_thresholds:
                 sample_threshold += 1 # Increment if threshold already exists
                 if sample_threshold > total_effective_samples + len(self.percentages): # Avoid infinite loop
                     logger.warning(f"Could not find unique threshold for {percentage}% near {initial_threshold}.")
                     sample_threshold = -1 # Mark as invalid
                     break

            if sample_threshold != -1:
                 self.percentage_thresholds[sample_threshold] = percentage
                 logger.info(f"Setting checkpoint threshold for {percentage}% at {sample_threshold} effective samples.")

        # Sort thresholds by sample count for efficient checking during training
        self.sorted_threshold_items = sorted(self.percentage_thresholds.items())


    def on_step_end(self, args, state, control, **kwargs):
        # Calculate effective batch size (number of packed sequences per step)
        # Recalculate here or store in __init__ if args are static
        effective_batch_size = (
                args.per_device_train_batch_size
                * args.gradient_accumulation_steps
                * (dist.get_world_size() if dist.is_initialized() else 1)
        )

        # Only increment samples on main process
        # state.is_world_process_zero is a more robust check for distributed training
        if state.is_world_process_zero:
             self.samples_seen += effective_batch_size

             # Check if we've hit any checkpoint threshold
             # Iterate through sorted thresholds
             for sample_threshold, percentage in self.sorted_threshold_items:
                 # Check if we've reached or passed the threshold
                 # and if this percentage hasn't been checkpointed yet
                 if (self.samples_seen >= sample_threshold) and (percentage > self.last_checkpoint_percentage):

                     # Find the total effective samples to report accurately
                     # This assumes on_train_begin was successful in calculating total_effective_samples
                     total_effective_samples_for_reporting = self.sorted_threshold_items[-1][0] if self.sorted_threshold_items else 0

                     logger.info(f"Reached approximately {percentage}% of effective dataset ({self.samples_seen} samples / {total_effective_samples_for_reporting} total)! Triggering checkpoint.")

                     # Save a checkpoint
                     # Ensure the directory name reflects the percentage accurately
                     checkpoint_dir = os.path.join(self.output_dir, f"checkpoint-{percentage}pct")
                     os.makedirs(checkpoint_dir, exist_ok=True)

                     # Save model at this percentage
                     # Assumes model_save_function is a callable that takes the directory
                     self.model_save_function(checkpoint_dir)
                     logger.info(f"Saved {percentage}% checkpoint to {checkpoint_dir}")

                     # Update the last checkpointed percentage
                     self.last_checkpoint_percentage = percentage

                     if percentage>5:
                        quit()
                     # Since thresholds are sorted and we check > last_checkpoint_percentage,
                     # we can break here and the next step will continue from the next percentage
                     break




def train_model(args, model, tokenizer, train_dataset, peft_config):

    # Define Training Arguments using SFTConfig
    # This is where SFT-specific arguments like max_seq_length should go
    training_args = SFTConfig( # Changed from TrainingArguments to SFTConfig
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size, # Batch size per GPU
        gradient_accumulation_steps=args.grad_accum_steps, # Effective batch size
        gradient_checkpointing=True, # Crucial for large models
        learning_rate=args.learning_rate,
        logging_dir=f"{args.output_dir}/logs",
        logging_strategy="steps",
        logging_steps=10,
        save_strategy="no" if args.percentage_checkpoints else "epoch",
        save_total_limit=2,
        fp16=(not args.use_fsdp and torch.cuda.is_available() and not torch.cuda.is_bf16_supported()),
        bf16=(args.use_fsdp or torch.cuda.is_bf16_supported()),
        optim="adamw_torch_fused" if (not args.use_fsdp and torch.cuda.is_available()) else "adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.01,
        report_to="wandb" if args.wandb_project else "none",
        run_name=f"ministral-sft-{args.method}-{os.path.basename(args.input_file)}" if args.wandb_project else None,
        fsdp="full_shard auto_wrap" if args.use_fsdp else "",
        fsdp_config={
            "fsdp_cpu_offload": True,
            "fsdp_backward_prefetch": "backward_pre",
            "fsdp_forward_prefetch": True,
            "fsdp_use_orig_params": True
            } if args.use_fsdp else None,
        dataloader_num_workers = 2,
        ddp_find_unused_parameters=False,

        # --- Moved SFT-specific arguments from SFTTrainer init to SFTConfig ---
        max_seq_length=args.max_seq_length,
        packing=True,
        dataset_num_proc=os.cpu_count() // 2 if os.cpu_count() else 4,
        # -------------------------------------------------------------------
        # dataset_text_field is not needed if your dataset has a 'messages' column
    )

    # Setup WandB logging if requested
    if args.wandb_project and (not args.use_fsdp or dist.get_rank() == 0):
        try:
            import wandb
            # Ensure training_args is passed to wandb.init config
            wandb.init(project=args.wandb_project, name=training_args.run_name, config=vars(args))
            logger.info(f"WandB logging initialized for project: {args.wandb_project} (Rank {dist.get_rank() if args.use_fsdp else 0})")
        except ImportError:
            logger.warning("WandB not installed. Skipping WandB logging.")
            training_args.report_to = "none"
        except Exception as e:
             logger.warning(f"Could not initialize WandB: {e}")
             training_args.report_to = "none"


    # Initialize SFTTrainer
    trainer = SFTTrainer(
        model=model, # Pass the model (potentially FSDP-wrapped)
        args=training_args, # args is now SFTConfig which contains SFT-specific parameters
        train_dataset=train_dataset, # Dataset with 'messages' column
        peft_config=peft_config,
        processing_class=tokenizer, # KEEP this argument, SFTTrainer needs the tokenizer
        # Remove arguments that are now handled by SFTConfig:
        # max_seq_length=args.max_seq_length, # REMOVED
        # packing=True, # REMOVED
        # dataset_num_proc=os.cpu_count() // 2 if os.cpu_count() else 4, # REMOVED
        # dataset_text_field is also not needed when using 'messages' column
    )

    # Print trainable parameters (only on rank 0 for FSDP)
    if peft_config and (not args.use_fsdp or dist.get_rank() == 0):
        logger.info("PEFT configuration applied by SFTTrainer.")
        try:
            # Access the underlying model if wrapped by FSDP/PEFT
            # trainer.model.print_trainable_parameters()
            # SFTTrainer might have its own way or the PEFT model is accessed internally
            # This line might still work or might need adjustment depending on trl/peft versions
            if hasattr(trainer.model, "print_trainable_parameters"):
                 trainer.model.print_trainable_parameters()
            else:
                 logger.info("trainer.model does not have print_trainable_parameters method.")

        except Exception as e:
            logger.warning(f"Could not print trainable parameters: {e}")

    if hasattr(args, 'percentage_checkpoints') and args.percentage_checkpoints:
        desired_percentages = [float(p) for p in args.percentage_checkpoints.split(",")]
        logger.info(f"Setting up percentage-based checkpoints at: {desired_percentages}%")

        # Define a function to save the model (handles PEFT vs full model)
        def save_model_checkpoint(directory):
            trainer.save_model(directory)

        # Create the callback instance
        percentage_callback = PercentageCheckpointCallback(
            percentages=desired_percentages,
            output_dir="/Volumes/nvme/lka-storage/storage-LKA/experiment/llama-8b-full_percentages",
            # Use your output directory
            model_save_function=save_model_checkpoint
        )

        trainer.add_callback(percentage_callback)
        logger.info("Added percentage-based checkpoint callback")

    # Start training
    logger.info("Starting training...")
    train_result = trainer.train()

    # --- Post-Training ---
    # Save metrics, state, model, tokenizer ONLY on Rank 0 if using FSDP
    if not args.use_fsdp or (dist.is_initialized() and dist.get_rank() == 0):
        logger.info("Training finished. Saving final artifacts (Rank 0)...")

        # Save training metrics and state
        metrics = train_result.metrics
        metrics["train_samples"] = len(train_dataset)
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)
        trainer.save_state()
        logger.info(f"Training metrics: {metrics}")

        # Save the final model adapter (or full model)
        logger.info(f"Saving final model/adapter to {args.output_dir}")
        # SFTTrainer's save_model handles PEFT adapters correctly
        trainer.save_model(args.output_dir)

        # Save tokenizer
        tokenizer.save_pretrained(args.output_dir)
        logger.info(f"Tokenizer saved to {args.output_dir}")

        # Clean up WandB
        if args.wandb_project and 'wandb' in locals() and wandb.run:
            wandb.finish()
            logger.info("WandB run finished.")
    else:
        # Other ranks wait for rank 0 to finish saving
        logger.info(f"Rank {dist.get_rank() if args.use_fsdp else 0} finished training, waiting for rank 0 to save.")
        if args.use_fsdp and dist.is_initialized():
             dist.barrier() # Ensure all ranks wait before exiting


    # Clean up FSDP processes group
    if args.use_fsdp and dist.is_initialized():
        dist.destroy_process_group()
        logger.info("Destroyed FSDP process group.")

    logger.info("Script finished.")
    return trainer # Return trainer instance

def main():
    args = parse_args()

    # Create output directory if it doesn't exist (only on rank 0 for distributed)
    # FSDP initialization happens inside initialize_model if args.use_fsdp is True
    # No need to check dist.is_initialized() here before creating directory.
    # However, to prevent race conditions, only rank 0 should create directories.
    # We need to know the rank *before* calling initialize_model if we want rank 0 check here.
    # For simplicity, let initialize_model handle FSDP init and trainer handle rank 0 saving.
    # The TrainingArguments output_dir handles directory creation safely across ranks.
    # os.makedirs(args.output_dir, exist_ok=True) # Let TrainingArguments handle this

    model, tokenizer, peft_config = initialize_model(args)
    train_dataset = load_dataset("HuggingFaceH4/helpful-instructions", split='train')
    train_dataset = train_dataset.select(range(100, len(train_dataset)))
    train_dataset = train_dataset.map(format_to_chat)
    print(len(train_dataset))


    # Barrier before training starts to ensure all data prep/model loading is done
    if args.use_fsdp and dist.is_initialized():
        logger.info(f"Rank {dist.get_rank()} waiting at barrier before training.")
        dist.barrier()

    train_model(args, model, tokenizer, train_dataset, peft_config)

    # No need for final barrier here, handled within train_model before cleanup

if __name__ == "__main__":
    # If using FSDP, this script should typically be launched using a tool like:
    # torchrun --standalone --nproc_per_node=NUM_GPUS your_script_name.py [arguments...]
    # This automatically sets the necessary environment variables (RANK, WORLD_SIZE, etc.)
    main()