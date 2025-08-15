import torch
import torch.nn as nn
import warnings

from jaxtyping import Bool, Float, Int
from transformers import AutoModelForCausalLM
from typing import List

warnings.filterwarnings("ignore")

class TextGenerator:
    def __init__(
        self, 
        model: AutoModelForCausalLM, 
        decoding_strategy: str, 
        eos_id: int, 
        max_output_len: int = 10,
        tau: int = 1,
        k: int = 10,
        p: int = 0.5
    ) -> None:
        '''
            Initialize the TextGenerator class.
            
            model: LLM
            decoding_strategy: str describing the decoding strategy to be used.
            eos_id: End-of-sequence token id 
            max_output_len: Maximum number of tokens to be generated.
            tau: Temperature parameter for random sampling
            k: Top-k parameter for top-k sampling
            p: Cumulative probability threshold for nucleus sampling
            
            Do not edit.
        '''
        self.model = model
        self.decoding_strategy = decoding_strategy
        
        self.max_output_len = max_output_len
        self.eos_token_id = eos_id
        self.tau = tau
        self.k = k 
        self.p = p
        
        if decoding_strategy == "greedy":
            self.generator_func = self.greedy_decoding
        elif decoding_strategy == "random":
            self.generator_func = self.random_sampling
        elif decoding_strategy == "topk":
            self.generator_func = self.topk_sampling
        elif decoding_strategy == "nucleus":
            self.generator_func = self.nucleus_sampling

    def __call__(
        self, 
        input_ids: Int[torch.Tensor, "batch in_seq_len"], 
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        '''
            Do not edit.
        '''
        return self.generator_func(input_ids)
                
    def greedy_decoding(
        self,
        input_ids: Int[torch.Tensor, "batch in_seq_len"],
    ) -> Int[torch.Tensor, "batch out_seq_len"]: 
        '''
            Implement Greedy decoding technique. (refer assignment document for more details)

            - batch size is always 1; no need to handle generation of multiple sequences simultaneously.
            - stop decoding when: 
                - the end-of-sequence (EOS) token is generated `self.eos_token_id`
                - the predefined maximum number of tokens is reached `self.max_output_len`
            
            Return an integer tensor containing only the generated tokens (excluding input tokens).
            
            Input:
                input_ids: tensor of shape (1, P)
            Returns:
                tensor of shape (T,), where T <= self.max_output_len
        '''    
        # TODO:
        generated_tokens=[]
        self.model.eval()
        current_tokens = input_ids
        device = input_ids.device
        for i in range(self.max_output_len):
            outputs = self.model(current_tokens)
            logits = outputs.logits[:,-1,:]
            probs = torch.softmax(logits,dim=-1)
            greedy_token_id = torch.argmax(logits, dim=-1).item()
            current_tokens = torch.cat([current_tokens, torch.tensor(greedy_token_id).unsqueeze(0).unsqueeze(1).to(device)], dim=-1)
            generated_tokens.append(greedy_token_id)
            if (greedy_token_id == self.eos_token_id):
                break
        return torch.tensor(generated_tokens)
        
    def random_sampling(
        self, 
        input_ids: Int[torch.Tensor, "batch in_seq_len"]
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        '''
            Implement Random sampling technique. (refer assignment document for more details)

            - batch size is always 1; no need to handle generation of multiple sequences simultaneously.
            - stop decoding when: 
                - the end-of-sequence (EOS) token is generated `self.eos_token_id`
                - the predefined maximum number of tokens is reached `self.max_output_len`
            
            Return an integer tensor containing only the generated tokens (excluding input tokens).
            
            Input:
                input_ids: tensor of shape (1, P)
            Returns:
                tensor of shape (T,), where T <= self.max_output_len
        '''    
        # TODO:
        generated_tokens=[]
        self.model.eval()
        current_tokens = input_ids.clone()
        device = input_ids.device
        for i in range(self.max_output_len):
            outputs = self.model(current_tokens)
            logits = outputs.logits[:,-1,:]
            logits = logits / self.tau
            probs = torch.nn.functional.softmax(logits, dim=-1)
            next_token_id = torch.multinomial(probs, num_samples=1).item()
            current_tokens = torch.cat([current_tokens, torch.tensor(next_token_id).unsqueeze(0).unsqueeze(1).to(device)], dim=-1)
            if (next_token_id == self.eos_token_id):
                break
            generated_tokens.append(next_token_id)
        return torch.tensor(generated_tokens)
    
    def topk_sampling(
        self, 
        input_ids: Int[torch.Tensor, "batch in_seq_len"]
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        '''
            Implement Top-k sampling technique. (refer assignment document for more details)

            - batch size is always 1; no need to handle generation of multiple sequences simultaneously.
            - stop decoding when: 
                - the end-of-sequence (EOS) token is generated `self.eos_token_id`
                - the predefined maximum number of tokens is reached `self.max_output_len`
            
            Return an integer tensor containing only the generated tokens (excluding input tokens).
            
            Input:
                input_ids: tensor of shape (1, P)
            Returns:
                tensor of shape (T,), where T <= self.max_output_len
        '''    
        # TODO:
        generated_tokens=[]
        self.model.eval()
        current_tokens = input_ids
        device = input_ids.device
        for i in range(self.max_output_len):
            outputs = self.model(current_tokens)
            logits = outputs.logits[:,-1,:]
            probs = torch.softmax(logits, dim=-1)
            topk_probs, topk_indices = torch.topk(probs, k=self.k, dim=-1)
            topk_probs = topk_probs / torch.sum(topk_probs, dim=-1, keepdim=True)
            next_token_id = topk_indices[0, torch.multinomial(topk_probs[0], num_samples=1)].item()
            # sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            # sorted_probs = sorted_probs[:][0:self.k]
            # sorted_indices = sorted_indices[:][0:self.k]
            # sorted_probs = sorted_probs / torch.sum(sorted_probs, dim=-1, keepdim=True)
            # next_token_id = sorted_indices[0, torch.multinomial(sorted_probs[0], num_samples=1)].item()

            current_tokens = torch.cat([current_tokens, torch.tensor(next_token_id).unsqueeze(0).unsqueeze(1).to(device)], dim=-1)
            generated_tokens.append(next_token_id)
            if (next_token_id == self.eos_token_id):
                break
        return torch.tensor(generated_tokens)
    
    def nucleus_sampling(
        self, 
        input_ids: Int[torch.Tensor, "batch in_seq_len"]
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        '''
            Implement Nucleus sampling technique. (refer assignment document for more details)

            - batch size is always 1; no need to handle generation of multiple sequences simultaneously.
            - stop decoding when: 
                - the end-of-sequence (EOS) token is generated `self.eos_token_id`
                - the predefined maximum number of tokens is reached `self.max_output_len`
            
            Return an integer tensor containing only the generated tokens (excluding input tokens).
            
            Input:
                input_ids: tensor of shape (1, P)
            Returns:
                tensor of shape (T,), where T <= self.max_output_len
        '''    
        # TODO:
        generated_tokens=[]
        self.model.eval()
        current_tokens = input_ids
        device = input_ids.device
        for i in range(self.max_output_len):
            outputs = self.model(current_tokens)
            logits = outputs.logits[:,-1,:]
            probs = torch.nn.functional.softmax(logits, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            nucleus_mask = cumulative_probs < self.p
            #nucleus_mask[..., 1:] = nucleus_mask[..., :-1].clone()
            #nucleus_mask[..., 0] = True
            if not nucleus_mask.any():
                nucleus_mask[0][0] = True
            # else:
            #     true_indices = torch.where(nucleus_mask)[1]
            #     last_true_idx = true_indices[-1].item()
            #     nucleus_mask[0][last_true_idx+1] = True
            selected_probs = sorted_probs[nucleus_mask]
            selected_probs /= selected_probs.sum()
            selected_indices = sorted_indices[nucleus_mask]
            sampled_index = torch.multinomial(selected_probs, num_samples=1)
            next_token_id = selected_indices[sampled_index].item()
            current_tokens = torch.cat([current_tokens, torch.tensor(next_token_id).unsqueeze(0).unsqueeze(1).to(device)], dim=-1)
            if (next_token_id == self.eos_token_id):
                break
            generated_tokens.append(next_token_id)
        return torch.tensor(generated_tokens)