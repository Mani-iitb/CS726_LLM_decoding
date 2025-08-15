import torch
import torch.nn as nn
import warnings

from jaxtyping import Bool, Float, Int
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List

warnings.filterwarnings("ignore")

class Node:
    def __init__(self):
        self.children = {}
        self.is_end = False

class Trie:
    def __init__(self):
        self.root = Node()
    
    def insert(self, tokens):
        currNode = self.root
        for token in tokens:
            if token not in currNode.children:
                currNode.children[token] = Node()
                currNode.is_end=False
            currNode = currNode.children[token]
        currNode.is_end = True
    
    def find_next_tokens(self, current_path):
        currNode = self.root
        for token in current_path:
            if token not in currNode.children:
                return []
            currNode = currNode.children[token]
        return list(currNode.children.keys())
    
    def is_word(self, tokens):
        currNode = self.root
        for token in tokens:
            if token not in currNode.children:
                return False
            currNode = currNode.children[token]
        return currNode.is_end
    
    def delete(self, tokens):
        def _delete_helper(node, tokens, depth=0):
            if depth == len(tokens):
                return True
            should_delete_child = _delete_helper(node.children[tokens[depth]], tokens, depth + 1)
            if should_delete_child:
                del node.children[tokens[depth]]
                return len(node.children) == 0 and not node.is_end
            return False
        
        _delete_helper(self.root, tokens)
        return True

class ConstrainedTextGenerator:
    def __init__(
        self, 
        model: AutoModelForCausalLM, 
        tokenizer: AutoTokenizer, 
        eos_id: int, 
        max_output_len: int = 10,
    ) -> None:
        '''
            Initialize the ConstrainedTextGenerator class.
            
            model: LLM
            tokenizer: LLM's tokenizer.
            eos_id: End-of-sequence token id 
            max_output_len: Maximum number of tokens to be generated.
            
            Do not edit.
        '''
        self.model = model
        
        self.max_output_len = max_output_len
        self.eos_token_id = eos_id
        
        self.tokenizer = tokenizer

    def __call__(
        self, input_ids: Int[torch.Tensor, "batch in_seq_len"], word_list: list
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        '''
            Implement Word-Constrained decoding technique. (refer assignment document for more details)
            
            `word_list`: contains bag of words for the particular example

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
        trie = Trie()
        for word in word_list:
            word_tokens = self.tokenizer(word, add_special_tokens=False)
            word_tokens = word_tokens["input_ids"]
            trie.insert(word_tokens)
        
        current_tokens = input_ids.clone()
        device = input_ids.device
        generated_tokens = []
        current_path = []
        used_words = set()
        i = 0
        
        while (i < self.max_output_len):
            outputs = self.model(current_tokens)
            logits = outputs.logits[:, -1, :]
            _, sorted_indices = torch.sort(logits, descending=True)
            
            valid_next_tokens = trie.find_next_tokens(current_path)

            if not valid_next_tokens and current_path:
                current_path = []
                valid_next_tokens = trie.find_next_tokens(current_path)
            
            next_token_id = None

            for token in sorted_indices[0]:
                token_item = token.item()
                
                if token_item in valid_next_tokens:                    
                    next_token_id = token_item
                    current_path.append(next_token_id)

                    if trie.is_word(current_path):
                        word_str = self.tokenizer.decode(current_path)
                        used_words.add(word_str)
                        # trie.delete(current_path)
                        current_path = []
                    break
                
                if token_item == self.eos_token_id:
                    if not current_path:
                        next_token_id = self.eos_token_id
                        break
            
            if next_token_id is None:
                if current_path:
                    next_token_id = self.eos_token_id
                else:
                    next_token_id = self.eos_token_id
            
            current_tokens = torch.cat([current_tokens, torch.tensor([next_token_id]).unsqueeze(0).to(device)], dim=-1)
            i += 1
            generated_tokens.append(next_token_id)
            
            if next_token_id == self.eos_token_id:
                break
                
        return torch.tensor(generated_tokens).to(device)