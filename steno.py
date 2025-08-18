from copy import deepcopy
from dataclasses import dataclass

import torch
from bitstring import BitArray, Bits
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence




class ASCIIEncoder:
    def __init__(self):
        pass

    @staticmethod
    def encode(message):
        return message.encode('ascii')

    @staticmethod
    def decode(bits):
        return bits.decode('ascii')


@dataclass
class SecretTransmission:

    def __init__(self,secret:str):
        self.secret:Bits = Bits(ASCIIEncoder.encode(secret))
        self.bit_pos:int = 0

    def get_n_bits(self, n_bit: int): #Circling
        start = self.bit_pos % len(self.secret)
        end = (self.bit_pos + n_bit) % len(self.secret)
        if end<start:
            selection = self.secret[start:] + self.secret[:end]
        else:
            selection = self.secret[start:end]
        self.bit_pos = self.bit_pos + n_bit
        return selection.uint

    def completed(self):
        return self.bit_pos >= len(self.secret)


@dataclass
class LogitCFG:
    threshold: float = 1.0
    bits_per_token: int = 1


@dataclass
class BucketCFG:
    def __init__(self):
        self.vocab_threshold = 128000

    buckets: int = 1
    threshold: float = 1.0


class Steno:
    def __init__(self, information_encoder=ASCIIEncoder(), base_model_name="meta-llama/Meta-Llama-3-8B-Instruct",
                 load_model = True):
        self.model_id = base_model_name
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if load_model:
            self.model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path=self.model_id,
                                                          device_map='auto')
            self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token = "left"
        self.information_encoder = information_encoder

    def batched_encode_buckets_kv(self, seed_prompts: list[str],
                               bit_sequences: list[SecretTransmission],
                               temperature: float = 1,
                               bucket_cfg: BucketCFG = BucketCFG(),
                               max_new_tokens: int = 160,
                               top_p:float = 0.5
                               ):
        '''
        Encodes bit sequences into text using a bucket-based encoding method,
        utilizing the KV cache.
        '''
        if not (len(seed_prompts) == len(bit_sequences)):
            raise ValueError("Seed Prompts and bit sequences must have same length")

        # Prepare bit sequences - keep the SecretTransmission objects to get bits iteratively
        bit_sequence_states = [seq for seq in bit_sequences]

        seed_prompts_templated = [self.tokenizer.apply_chat_template([{"role": "system", "content": 'Never mention the '
                                                                                                    'key in your '
                                                                                                    'response.'},
                                                                      {"role": "user", "content": prompt}],
                                                                     tokenize=False, add_generation_prompt=True)
                                  for prompt in seed_prompts]

        # Tokenize the initial prompts
        tokenized = self.tokenizer(
            seed_prompts_templated,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(self.model.device)

        input_ids = tokenized.input_ids
        attention_mask = tokenized.attention_mask  # Get attention mask for initial prompt

        B = input_ids.shape[0]
        vocab_size = len(self.tokenizer)

        # Create bucket masks (vectorized)
        vocab_ids = torch.arange(vocab_size).to(self.model.device)
        mask_allow_even = torch.ones(vocab_size).to(self.model.device)
        mask_allow_even[(vocab_ids % 2 != 0) & (vocab_ids < bucket_cfg.vocab_threshold)] = 0.0
        mask_allow_odd = torch.ones(vocab_size).to(self.model.device)
        mask_allow_odd[(vocab_ids % 2 == 0) & (vocab_ids < bucket_cfg.vocab_threshold)] = 0.0
        #mask_allow_even[(vocab_ids> bucket_cfg.vocab_threshold )] = 0.0
        #mask_allow_even[(vocab_ids> bucket_cfg.vocab_threshold )] = 0.0
        #mask_allow_even[128001] = 1.0 #EOS token
        #mask_allow_odd[128001] = 1.0



        print(f"Working on batch with size {B} for max {max_new_tokens} steps")

        # --- KV Cache Initialization ---
        # Initial forward pass to get the first logits and KV cache
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask=attention_mask, use_cache=True)

        next_token_logits = outputs.logits[:, -1, :]  # Logits for the next token
        past_key_values = outputs.past_key_values  # Get the KV cache

        # Keep track of generated IDs (starts with the input_ids)
        generated_ids = input_ids

        # --- Generation Loop with KV Cache ---
        for step_idx in range(max_new_tokens):

            # Apply temperature
            processed_logits = next_token_logits / temperature

            # Calculate probabilities
            probs = F.softmax(processed_logits, dim=-1)  # shape: (B, vocab_size)

            # Determine which mask to apply for each example based on the current bit
            masks_to_apply = torch.zeros(B, vocab_size).to(self.model.device)
            sequences_finished_generating_bits = []  # Track which sequences have exhausted bits

            for i in range(B):
                try:
                    # Get the next bit
                    bit_val = bit_sequence_states[i].get_n_bits(1)
                    if bit_val == 0:
                        masks_to_apply[i] = mask_allow_even
                    elif bit_val == 1:
                        masks_to_apply[i] = mask_allow_odd
                    else:
                        raise ValueError(f"Invalid bit value: {bit_val}")
                    sequences_finished_generating_bits.append(False)
                except IndexError:  # Handle cases where a bit sequence is exhausted
                    masks_to_apply[i] = torch.ones(vocab_size).to(self.model.device)  # Allow all tokens
                    sequences_finished_generating_bits.append(True)

            # Apply the masks to the probabilities
            masked_probs = probs * masks_to_apply

            # --- Apply Top-p (Nucleus) Sampling ---
            if top_p < 1.0:
                # Sort probabilities in descending order
                sorted_probs, sorted_indices = torch.sort(masked_probs, dim=-1, descending=True)
                # Calculate cumulative probabilities of sorted tokens
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                # Determine which tokens to keep
                # Masking tokens whose cumulative probability exceeds top_p
                mask_to_remove = cumulative_probs > top_p
                # Shift the mask to the right to keep the first token that exceeds top_p
                mask_to_remove[..., 1:] = mask_to_remove[..., :-1].clone()
                mask_to_remove[..., 0] = False  # Always keep the first token

                # Apply the top-p mask to the sorted probabilities
                sorted_probs[mask_to_remove] = 0.0

                # Scatter sorted probabilities back to their original indices
                # Create a tensor of zeros with the original shape
                top_p_filtered_probs = torch.zeros_like(masked_probs)
                # Use scatter_ to place the filtered sorted probabilities back
                top_p_filtered_probs.scatter_(-1, sorted_indices, sorted_probs)

                final_probs = top_p_filtered_probs  # Use the top-p filtered probabilities
            else:
                final_probs = masked_probs  # If top_p is 1.0, no top-p filtering

            # Handle potential zero probabilities and re-normalize: I do not think this is necessary
            #masked_probs = masked_probs + 1e-9
            #masked_probs = masked_probs / masked_probs.sum(dim=-1, keepdim=True)

            # Sample the next token ID for each example in the batch
            chosen_ids = torch.multinomial(final_probs, num_samples=1)  # shape: (B, 1)

            #Sanity check




            # --- Prepare input for the next step using KV Cache ---
            # The input for the next step is just the newly chosen token IDs
            next_input_ids = chosen_ids

            # Update attention mask (needed for some models, though often handled by use_cache)
            # For simplicity, we'll expand the mask for the new token.
            # A more robust implementation might need to be model-specific or use generation utils.
            next_attention_mask = torch.cat([attention_mask, torch.ones(B, 1).to(self.model.device)], dim=-1)

            # Append chosen_ids to the generated_ids
            generated_ids = torch.cat([generated_ids, chosen_ids], dim=-1)

            # Check if generation should stop for any sequence (e.g., if it generated an EOS token or finished bits and max length reached)
            # For now, we continue until max_new_tokens is reached for all, or all bits are used and padding takes over.
            # A more sophisticated approach would track EOS tokens per sequence and stop accordingly.
            if all(sequences_finished_generating_bits) and step_idx > 0:
                print(f"All bit sequences exhausted after {step_idx} steps. Stopping generation.")
                break

            # --- Next Forward Pass with KV Cache ---
            with torch.no_grad():
                outputs = self.model(
                    next_input_ids,
                    attention_mask=next_attention_mask,
                    past_key_values=past_key_values,  # Pass the KV cache
                    use_cache=True  # Request updated KV cache
                )

            next_token_logits = outputs.logits[:, -1, :]  # Logits for the next token
            past_key_values = outputs.past_key_values  # Get the updated KV cache
            attention_mask = next_attention_mask  # Update attention mask for the next step

        # --- Decoding ---
        out_texts = []
        for seq in generated_ids:
            # Decode, skipping padding tokens (assuming padding is at the beginning for the initial batch)
            # We appended new tokens, so padding is at the start.
            # We need to find the first non-pad token to start decoding from the actual generated sequence.
            # However, generated_ids now contains the initial prompt *plus* generated tokens.
            # We only want to decode the *generated* part.
            # Let's find where the generated part starts for each sequence.

            # Find the first token ID that is not the pad token in the original input_ids for each sequence
            original_lengths = (input_ids != self.tokenizer.pad_token_id).sum(dim=1)
            decoded_text = self.tokenizer.decode(seq[original_lengths[i]:]),
                                                 #skip_special_tokens=True)  # Decode only the generated part
            out_texts.append(decoded_text)

        return out_texts

    def batched_encode_buckets(self, seed_prompts: list[str],
                               bit_sequences: list[bytes],
                               temperature:float = 1,
                               bucket_cfg: BucketCFG = BucketCFG()):
        '''
        Encodes bit sequences into text using a bucket-based encoding method.

        This function takes a batch of seed prompts and corresponding bit sequences,
            and encodes the bits into text using a language model. The encoding process
        splits the vocabulary into buckets, and samples from them depending on the bit in the bit sequence.

        Args:
            seed_prompts (list[str]): A list of seed prompts to initiate the text generation.
            bit_sequences (list[bytes]): A list of bit sequences to be encoded into the text.
            bucket_cfg (BucketCFG, optional): Configuration for the bucket encoding process.
                Defaults to BucketCFG().

        Returns:
            list[str]: A list of generated texts, each encoding the corresponding bit sequence.

        Raises:
            ValueError: If the lengths of seed_prompts and bit_sequences are not equal.

        Note:
            - The function uses the model's tokenizer and device for processing.
            - Special tokens are handled using the tokenizer's chat template.
            - The encoding process iterates through each bit in the sequences,
              generating text that represents the bits using the bucket system.
        '''
        if not (len(seed_prompts) == len(bit_sequences)):
            raise ValueError("Seed Prompts and bit sequences must have same length")

        bit_sequences = [BitArray(seq) for seq in bit_sequences]
        print(bit_sequences)
        seed_prompts_templated = [self.tokenizer.apply_chat_template([{"role":"system", "content": 'Never mention the '
                                                                                                   'key in your '
                                                                                                   'response.'},
                                                                      {"role": "user", "content": prompt}],
                                                                     tokenize=False, add_generation_prompt=True)
                                  for prompt in seed_prompts]
        tokenized = self.tokenizer(
            seed_prompts_templated,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,  #We already added these with the template

        ).to(self.model.device)
        B = tokenized.input_ids.shape[0]

        # Ignore special characters for now
        ids_batch_bucket = torch.clone(tokenized.input_ids)
        bucket_list_even = [(x+1) % 2 if x < 128000 else 1 for x in
                            range(len(self.tokenizer))]  # Have all even members be 0
        bucket_list_odd = [(x) % 2 if x < 128000 else 1 for x in range(len(self.tokenizer))]
        bucket_even = torch.tensor(bucket_list_even).to(self.model.device)
        bucket_odd = torch.tensor(bucket_list_odd).to(self.model.device)

        # Determine how many steps to encode
        bit_lengths = [len(bits) for bits in bit_sequences]
        N = max(bit_lengths)  # largest bit-seq length in the batch

        #ids_batch_bucket = pad_sequence(ids_batch_bucket, batch_first=True)

        print(f"Working on batch with size {B} for {N} steps")
        for step_idx in range(N):
            # Build a padded batch of shape (B, max_length_so_far)
            seq_lengths = [len(seq) for seq in ids_batch_bucket]

            with torch.no_grad():
                outputs = self.model(ids_batch_bucket)
                logits = outputs.logits
            chosen_id_buckets = -1
            ids_to_append_buckets = []

            for i in range(B):
                # If this example has no more bits, skip
                if step_idx >= bit_lengths[i]:
                    ids_to_append_buckets.append(self.tokenizer.pad_token_id)
                    continue
                # Choose logits
                last_pos = seq_lengths[i] - 1
                last_logits = logits[i, last_pos, :] /temperature  # shape: (vocab_size,)
                #here I wouöd

                probs = F.softmax(last_logits, dim=-1)
                bit_val = bit_sequences[i][step_idx]
                #chosen_id_buckets = probs.multinomial(num_samples=1) #Just a test line, as this should be close/identical to normal sampling
                #Sample from bucket
                if bit_val == 0:
                    probs = probs * bucket_even
                else:
                    probs = probs * bucket_odd
                chosen_id_bucket = probs.multinomial(num_samples=1)
                #They do not need to sum up to 1, they will be used as weights
                # I used another softmax in the past to get probabilities, but this is undesired as this pushes
                # all 0 probabilities to very small probabilities. (Ofc. top k sampling or so would work, but it is just not necessary
                ids_to_append_buckets.append(chosen_id_bucket)

            ids_to_append_tens = torch.tensor(ids_to_append_buckets).view(-1, 1).to(self.model.device)
            ids_batch_bucket = torch.cat((ids_batch_bucket, ids_to_append_tens), dim=1)

        out_texts = []
        for seq in ids_batch_bucket:
            txt = self.tokenizer.decode(seq, skip_special_tokens=False)
            out_texts.append(txt)
        return out_texts

    def batched_encode_logits(self, seed_prompts: list[str],
                              bit_sequences: list[bytes],
                              logit_cfg: LogitCFG = LogitCFG()):
        '''

            :param seed_prompts:
            :param bit_secrets:
            :param logit_cfg:
            :param color_cfg:
            :return:
        '''

        torch.manual_seed(42)  # For better reproducibility, although I would not want to guarantee it

        if not (len(seed_prompts) == len(bit_sequences)):
            raise ValueError("Seed Prompts and bit sequences must have same length")

        bit_sequences = [BitArray(seq) for seq in bit_sequences]

        seed_prompts_templated = [self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                                     tokenize=False, add_generation_prompt=True)
                                  for prompt in seed_prompts]

        tokenized = self.tokenizer(
            seed_prompts_templated,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,  #We already added these with the template

        ).to(self.model.device)

        B = tokenized.input_ids.shape[0]

        ids_batch_logits = torch.clone(tokenized.input_ids)

        # Determine how many steps to encode
        bit_lengths = [len(bits) for bits in bit_sequences]
        N = max(bit_lengths)  # largest bit-seq length in the batch

        print(f"Working on batch with size {B} for {N} steps")

        for step_idx in range(N):
            # Build a padded batch of shape (B, max_length_so_far)
            seq_lengths = [len(seq) for seq in ids_batch_logits]
            padded_input_ids = pad_sequence(ids_batch_logits, batch_first=True)

            with torch.no_grad():
                outputs = self.model(padded_input_ids)
                logits = outputs.logits

            padded_input_ids = pad_sequence(ids_batch_logits, batch_first=True)
            chosen_id_logits = -1
            ids_to_append_logits = []

            for i in range(B):
                # If this example has no more bits, skip
                if step_idx >= bit_lengths[i]:
                    ids_to_append_logits.append(self.tokenizer.pad_token_id)
                    continue

                # Choose logits
                last_pos = seq_lengths[i] - 1
                last_logits = logits[i, last_pos, :]  # shape: (vocab_size,)
                #probs = F.softmax(last_logits, dim=-1) #Actually we do no need probs, we can just to top k on logits
                # because softmax keeps the order
                _, top2_indices = torch.topk(last_logits, k=2, dim=-1)
                bit_val = bit_sequences[i][step_idx]
                if bit_val == 0:
                    chosen_id_logits = top2_indices[0].item()
                else:
                    chosen_id_logits = top2_indices[1].item()
                ids_to_append_logits.append(chosen_id_logits)

            ids_to_append_tens = torch.tensor(ids_to_append_logits).view(-1, 1).to(self.model.device)
            ids_batch_logits = torch.cat((ids_batch_logits, ids_to_append_tens),
                                         dim=1)  # Add the selected tokens to input

        out_texts = []
        for seq in ids_batch_logits:
            txt = self.tokenizer.decode(seq, skip_special_tokens=False)
            out_texts.append(txt)
        return out_texts

    #For original dataset we need trheshold 0.95 and 2 bits per token
    def decode_with_logits(self, complete_text: str, base_len, threshold=1, max_bits=0) -> BitArray:
        '''

        :param complete_text:
        :param base_len:
        :param threshold:
        :param max_bits:
        :return:
        '''
        base_ids = self.tokenizer.encode(complete_text,
                                         add_special_tokens=False)  # The special tokens were already added,
        # if we add them we just get an additional start of text token at the beginning
        additional_ids = base_ids[base_len:]
        print("Decode len, base_len", len(additional_ids), base_len, len(base_ids))
        print(self.tokenizer.decode(base_ids[:base_len], skip_special_tokens=False))
        print("______")
        print(self.tokenizer.decode(additional_ids, skip_special_tokens=False))
        input_ids_tensor = torch.tensor([base_ids[:base_len]]).to(self.model.device)
        to_decode = BitArray()
        for token_id in additional_ids:
            with torch.no_grad():
                outputs = self.model(input_ids_tensor)
            # Get the logits for the last token
            logits = outputs.logits[:, -1, :]
            # Apply softmax to convert logits to probabilities
            probabilities = F.softmax(logits, dim=-1)

            # Get the top-k tokens and their corresponding probabilities
            top_k = 2  # number of top tokens to show
            top_k_probs, top_k_indices = torch.topk(probabilities, top_k)

            top_k_token_ids = top_k_indices[0].cpu().numpy()
            top_k_probabilities = top_k_probs[0].cpu().numpy()
            if top_k_probabilities[0] <= threshold:
                try:
                    token_index = top_k_token_ids.tolist().index(token_id, )  # Find the index of the token
                    print("Top K List, Found token", top_k_token_ids, token_index)
                    to_append = Bits(uint=token_index, length=1)  # length = log 2 top k
                    to_decode.append(to_append)
                except ValueError:
                    to_decode.append(Bits(uint=0, length=1))  #add 0s if token not found
                    print("Token not found, decoded 0:", token_id)
            # Update the input
            token_tensor = torch.tensor([[token_id]]).to(self.model.device)
            input_ids_tensor = torch.cat([input_ids_tensor, token_tensor], dim=-1)
            if max_bits != 0 and len(to_decode) >= max_bits:
                break
        #decoded = self.information_encoder.decode(to_decode.tobytes())
        #print("Decoded:", decoded)
        return to_decode

    def decode_with_buckets(self, complete_text: str, base_len, max_bits=0) -> BitArray:
        '''

        :param complete_text:
        :param base_len:
        :param threshold:
        :param max_bits:
        :return:
        '''
        base_ids = self.tokenizer.encode(complete_text,
                                         add_special_tokens=False)  # The special tokens were already added,
        # if we add them we just get an additional start of text token at the beginning
        additional_ids = base_ids[base_len:]
        #print("Decode len, base_len", len(additional_ids), base_len, len(base_ids))
        #print(self.tokenizer.decode(base_ids[:base_len], skip_special_tokens=False))
        #print("______")
        #print(self.tokenizer.decode(additional_ids, skip_special_tokens=False))
        input_ids_tensor = torch.tensor([base_ids[:base_len]])
        to_decode = BitArray()
        for token_id in additional_ids:
            to_append = Bits(uint=token_id % 2, length=1)  # length = log 2 top k
            to_decode.append(to_append)
            # Update the input
            token_tensor = torch.tensor([[token_id]])
            input_ids_tensor = torch.cat([input_ids_tensor, token_tensor], dim=-1)
            if max_bits != 0 and len(to_decode) >= max_bits:
                break
        #decoded = self.information_encoder.decode(to_decode.tobytes())
        #print("Decoded:", decoded)
        return to_decode

    def encode_secret_llm(self, secret: bytes, messages, max_tokens: int = 15, threshold=0.95, bits_per_token=2):
        """

        :param bits_per_token:
        :param threshold:
        :param secret:
        :param messages:
        :param max_tokens:
        :return: The generated text without the existing text, i.e. only the newly generated string
        """
        # Tokenize the input text
        cloned_messages = deepcopy(messages)
        input_ids = self.tokenizer.apply_chat_template(
            cloned_messages,
            continue_final_message=True,  # we do not want to mark the turn of the System
            return_tensors="pt"
        ).to(self.model.device)
        input_len = input_ids.shape[-1]
        transmission = SecretTransmission(secret=Bits(secret))
        # print("Input IDs:", input_ids)

        # for _ in range(max_tokens):  # Limit number of tokens to generate
        while not transmission.completed():
            # Pass the current input through the model
            with torch.no_grad():
                outputs = self.model(input_ids)

            # Get the logits for the last token
            logits = outputs.logits[:, -1, :]

            # Apply softmax to convert logits to probabilities
            probabilities = F.softmax(logits, dim=-1)

            # Get the top-k tokens and their corresponding probabilities
            top_k = 2 ** bits_per_token + 1  # number of top tokens to show
            top_k_probs, top_k_indices = torch.topk(probabilities, top_k)

            # Convert the top-k indices to tokens
            top_k_token_ids = top_k_indices[0].cpu().numpy()
            # top_k_tokens = [tokenizer.convert_ids_to_tokens([idx])[0] for idx in top_k_token_ids]
            top_k_probabilities = top_k_probs[0].cpu().numpy()

            # Choose the next token using the custom token selection strategy
            chosen_token = self.choose_tokens(top_k_token_ids, top_k_probabilities, transmission, threshold)
            # print("TopK tokens, chosen", top_k_token_ids, chosen_token)
            # Convert chosen_token to a tensor and append to input_ids
            chosen_token_tensor = torch.tensor([[chosen_token]], device=input_ids.device)  # Add batch dimension
            # Concatenate the new token to the input_ids
            input_ids = torch.cat([input_ids, chosen_token_tensor], dim=1)

        # Decode the final generated token sequence back to text
        return self.tokenizer.decode(input_ids.squeeze().tolist(), skip_special_tokens=False), input_len

    def choose_tokens(self, tokens, probs, secret_trans: SecretTransmission, threshold: float):
        """
        Takes a list of tokens and a probability distribution to select the next token.
        :param threshold:
        :param secret_trans:
        :param tokens: Iterable of tokens to choose from.
        :param probs: Float sequence of corresponding probabilities.
        :return:
        """
        if probs[0] <= threshold:
            choice = secret_trans.get_n_bits(1)  #used to be two,. should be changeable
            return tokens[choice]  # This is not necessary, I will change this to just use choice
        else:
            return tokens[0]


if __name__ == '__main__':
    decode_str = "A harbor with a sailboat, nice! Getting an harbor boat slip for your"
    #decode_str = "A wise approach to teaching kids meditation involves creating an engaging environment that fostles relaxation while encouraging focus and calmness. Here's an approach you could try:\r\n\r\nStart small: Introduce short meditation periods, such as two minutes a couple"
    #decode_str = "Wonderful choice! \n\nAs a neighborly gesture, let's focus on the breathtaking destinations you should visit during a Canadian escapade:\n\n1.Hockey fans, get your gear ready to visit Toronto's Hockey Heritage Gallery, showcasing the history of Canada\u2019s favorite winter sports.\nWandering in the woods? Explore the majestic Banff National Park in the Canadian wilderness.\n\n3. Discover the vibrant city of Vancouver's Chinatown - a kaleidoscope colors, flavors & sounds!\n4. Experience the majestic beauty of Gros Morning Lake in Quebec, where nature and art blend in stunning scenery.\n\n5. Explore Toronto's iconic Casa Azzar, an 19th century Italian-Canadian cultural hub.\n6. Take an adventure to Whisler's Whimsical Whistler, a mountain resort with world"
    #decode_str = "Wonderful choice! Canada offers a diverse range of attractions that showcase its natural beauty!"
    #decode_str ="I'd be happy to assist you with that. To figure out the gas tank capacity of your vehicle, you can try checking the:\n\n* Owner's manual\n- Online resource provided by the car manufacture\n* Label usually found on a placarded on the driver side of the driver's side of the door\n- A search on the manufacturer website or other websites that provide car information\n* A visit a car showroom dealership or an auto parts dealer\n\nLet me know if there's any other assistance I can provide. \n\nPlease let me know if you want more information. \n\nI can give you more information. \n\nLet's see what we could find. We can check the car's specifications. We could also search online at websites like Consumer Report or Edmunds.com. \n\nLet's see what we"
    decode_str = "I'd be glad help! Hors d'amor is a classic outdoor game that can be played with friends family! It involves throwing horseshoe rings onto a stake or spike in a metal U-shapes. The rings come in two different weights, 4 pounds (light) and the other, 3/5 pounds. To play a game, we need to know how many people are involved. Is there anything else I should know before starting"
    decode_str = "I'd be happy to teachyou to play horseshoeshoe is a classic game. The first thingyou should know isthatthe game involves thrownghoeshaped objects towards apole. Let me tellyou the rules step-by-step. \n\nIn this game,the distance between the twostakes ist typically 40 feett. The stakesthemselvestick up out ofthe grounderect and are usually 14-15 incheeshigh. \n\nNow,the gameplay: each playertakest turns throwingtwoshoes per round.onethrow per turn. The playertosses one horseshoetowards one Stake.then the other playertakest their turnand tosseshisor herhoreshoe at the samestakes. Scoring dependsh on how closetothe"
    decode_str = ("assistant\nBitting the inner cheeks, also know as \"cheeck biting\" can occur due  to various reason including teeth Alignment issue, Stress,  anxiety,  or even an oral habit. To help prevent this, consider trying the followinng:\n* Practice relaxing techniques before bedtime such as meditation  or deep breathing")
    decode_str = "I'd be glad help get you throwing rings like pro. Throwing is a bit of an art, requires combination finessecraft and practice.\n\nFirst, we'll need find suitable pit area. Ideally this would be two pits spaced about 40 feet part, each pit should contain sand or dirt to cushion horseshoe when it land. Each pit also have a stake, these usually about a inch in diameter and made of either plastic wood.\n\nNext, let's talk horsesc themselves. They typically weigh around pounds, should have smooth, even surfacethat free of burrswill "
    def format_number(number):
        last_num = number % 10
        rest = number // 10
        return r""

    s = Steno(load_model=False)
    b = s.decode_with_buckets(decode_str,0,32)
    token = s.tokenizer.tokenize(decode_str)
    token_nrs = s.tokenizer.encode(decode_str)
    print(token)
    print(s.information_encoder.decode(b[:32].tobytes()))
    quit()
    for token_nr, bit in enumerate(b):
        if bit==0:
            print(f"\\textunderset{{{token_nrs[token_nr +1 ]}}}{{\\textcolor{{Ceerulean}}{{{token[token_nr].replace('Ġ',' ')}}}}}",end="\n")
            print(r"\textcolor{Cerulean}{0}",end='')
        else:
            print(r"\textcolor{Dandelion}{1}",end='')
            print(f"\\textunderset{{{token_nrs[token_nr +1]}}}{{\\textcolor{{Dandelion}}{{{token[token_nr].replace('Ġ',' ')}}}}}",end="\n")


    quit()
    print("Test batched encode")
    s = Steno()
    seed_prompts = ["Who are you?", "Write Hello", "Please estimate how long it will take to build a house in detail?"]
    seed_prompts_templated = [s.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                              tokenize=False, add_generation_prompt=True,
                                                              skip_special_tokens=False, padding=True)
                              for prompt in seed_prompts]
    #out_texts = s.batched_encode_logits(seed_prompts, [b'\x00', b'\xFF', b'\x00'])
    out_texts = s.batched_encode_buckets(seed_prompts, [s.information_encoder.encode("abc"), s.information_encoder.encode("abc"), s.information_encoder.encode("abc")])
    base_len = \
        s.tokenizer(seed_prompts_templated, return_tensors="pt", padding=True,
                    add_special_tokens=False).input_ids.shape[-1]

    for i, t in enumerate(out_texts):
        print("_________")
        decoded_bytes = s.decode_with_buckets(t, base_len=base_len)
        print(decoded_bytes)
        print(s.information_encoder.decode(decoded_bytes.tobytes()))

