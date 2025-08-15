from Medusa.medusa.model.kv_cache import initialize_past_key_values
import torch
import torch.nn as nn
import warnings

from jaxtyping import Bool, Float, Int
from transformers import AutoModelForCausalLM
from typing import List

warnings.filterwarnings("ignore")


class MedusaTextGenerator:
    def __init__(
        self,
        model: AutoModelForCausalLM,
        decoding_strategy: str,
        eos_id: int,
        use_no_medusa_heads: int = 5,
        beam_width: int = 2,
        max_output_len: int = 10,
    ) -> None:
        """
        Initialize the MedusaTextGenerator class.

        model: LLM
        decoding_strategy: str describing the decoding strategy to be used.
        eos_id: End-of-sequence token id
        use_no_medusa_heads: Number of medusa heads to be used (maximum:5) (denoted as S).
        beam_width: Maximum number of candidates that can be present in the beam (denoted as W).
        max_output_len: Maximum number of tokens to be generated.

        Do not edit.
        """
        self.model = model
        self.decoding_strategy = decoding_strategy

        self.max_output_len = max_output_len
        self.eos_token_id = eos_id
        self.beam_width = beam_width

        assert (
            use_no_medusa_heads <= 5
        ), "The current medusa model supports at max 5 heads"
        self.no_heads = use_no_medusa_heads + 1

        if decoding_strategy == "single-head":
            self.generator_func = self.single_head_decoding
        elif decoding_strategy == "multi-head":
            self.generator_func = self.multi_head_decoding

    def __call__(
        self, input_ids: Int[torch.Tensor, "batch in_seq_len"]
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        """
        Do not edit.
        """
        return self.generator_func(input_ids)

    def single_head_decoding(
        self,
        input_ids: Float[torch.Tensor, "batch in_seq_len"],
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        """
        Implement Single-head decoding technique. Use only LM head for decoding here (refer assignment document for more details)

        - batch size is always 1; no need to handle generation of multiple sequences simultaneously.
        - stop decoding when:
            - the end-of-sequence (EOS) token is generated `self.eos_token_id`
            - the predefined maximum number of tokens is reached `self.max_output_len`

        Return an integer tensor containing only the generated tokens (excluding input tokens).

        Input:
            input_ids: tensor of shape (1, P)
        Returns:
            tensor of shape (T,), where T <= self.max_output_len
        """
        output_tokens = []
        input_token = input_ids.clone()
        self.model.eval()
        
        for _ in range(self.max_output_len):
            output_token = self.model(input_token)
            logits = output_token.logits[:, -1, :]
            most_probable_token = torch.argmax(logits, dim=-1)

            output_tokens.append(most_probable_token.item())

            if most_probable_token.item() == self.eos_token_id:
                break

            input_token = torch.cat([input_token, most_probable_token.unsqueeze(0)], dim=1)

        return torch.tensor(output_tokens)

    def multi_head_decoding(
        self,
        input_ids: Float[torch.Tensor, "batch in_seq_len"],
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        """
        Implement multi-head decoding technique. (refer assignment document for more details)

        - batch size is always 1; no need to handle generation of multiple sequences simultaneously.
        - stop decoding when:
            - the end-of-sequence (EOS) token is generated `self.eos_token_id`
            - the predefined maximum number of tokens is reached `self.max_output_len`

        Return an integer tensor containing only the generated tokens (excluding input tokens).

        Input:
            input_ids: tensor of shape (1, P)
        Returns:
            tensor of shape (T,), where T <= self.max_output_len
        """
        self.model.eval()
        current_input = input_ids.clone()
        output_len = 0
        
        while output_len < self.max_output_len:
            with torch.no_grad():
                medusa_logits, outputs, lm_logits = self.model(current_input, output_orig=True, medusa_forward=True)
            
            all_logits = []
            all_logits.append(lm_logits[:, -1, :])
            
            for i in range(medusa_logits.shape[0]):
                all_logits.append(medusa_logits[i, :, -1, :])
            
            log_probability_distributions = []
            for i in range(self.no_heads):
                logits_prob = nn.LogSoftmax(dim=-1)(all_logits[i])
                log_probability_distributions.append(logits_prob)
            
            candidates = [current_input]
            scores = [0.0]
            
            for s, log_prob in enumerate(log_probability_distributions):
                new_candidates = []
                new_scores = []
                
                topw_probs, topw_indices = torch.topk(log_prob, self.beam_width)
                
                for c in range(len(candidates)):
                    for w in range(self.beam_width):
                        new_score = scores[c] + topw_probs[0, w].item()
                        
                        new_candidate = torch.cat([candidates[c], 
                                                topw_indices[0, w].unsqueeze(0).unsqueeze(1)], 
                                                dim=1)
                        
                        new_scores.append(new_score)
                        new_candidates.append(new_candidate)
                
                if new_candidates:
                    top_indices = torch.topk(torch.tensor(new_scores), 
                                            min(len(new_scores), self.beam_width))[1]
                    
                    candidates = [new_candidates[idx] for idx in top_indices]
                    scores = [new_scores[idx] for idx in top_indices]
            
            final_scores = []
            new_candidates = torch.cat(candidates,dim=0)
            with torch.no_grad():
                    outputs = self.model(new_candidates)
                    
            for i in range(new_candidates.shape[0]):
                logits = outputs.logits[i,:,:].unsqueeze(0)
                
                new_token_logits = logits[:, input_ids.shape[1]-1:-1, :]
                log_probs = nn.functional.log_softmax(new_token_logits, dim=-1)
                
                generated_tokens = candidates[i][:, input_ids.shape[1]:]
                sequence_score = 0
                for i in range(generated_tokens.size(1)):
                    token_idx = generated_tokens[:, i]
                    sequence_score += log_probs[:, i, token_idx].item()
                
                final_scores.append(sequence_score)
            
            best_idx = final_scores.index(max(final_scores))
            best_candidate = candidates[best_idx]
            
            if self.eos_token_id in best_candidate[0, input_ids.shape[1]:]:
                eos_pos = (best_candidate[0] == self.eos_token_id).nonzero()[0]
                best_candidate = best_candidate[:, :eos_pos+1]
                current_input = best_candidate
                break
            
            current_input = best_candidate
            
            output_len = current_input.size(1) - input_ids.size(1)
            
            if output_len >= self.max_output_len:
                break
        
        input_token = current_input[0,input_ids.shape[1]:]
        eos_positions = (input_token == self.eos_token_id).nonzero()
        if int(eos_positions.shape[0]) > 0 and eos_positions[0].numel() > 0:
            eos_index = eos_positions[0][0].item()
            truncated_tokens = input_token[: eos_index + 1] 
        else:
            truncated_tokens = input_token
        return truncated_tokens