import torch
import torch.nn as nn
from transformers import LlamaModel, AutoTokenizer, BitsAndBytesConfig
import os

class ClinicalTextEncoder(nn.Module):
    """
    Llama/MedGemma-based encoder for H&P clinical notes.
    Supports sliding-window chunking for notes longer than max_length.
    """
    def __init__(
        self,
        model_name="meta-llama/Llama-3.1-8B",
        use_quantization=True,
        freeze_encoder=True,
        pooling_strategy="mean",
        max_length=8192,
        chunk_overlap=None,
        device="cuda",
        hf_token=None,
    ):
        super().__init__()

        self.model_name = model_name
        self.pooling_strategy = pooling_strategy
        self.max_length = max_length
        self.chunk_overlap = chunk_overlap  # None = truncate; int = sliding window
        self.device = device

        # Get HF token (priority: parameter > env var > cached login)
        if hf_token is None:
            hf_token = os.environ.get('HF_TOKEN', None)

        # Load model
        print(f"Loading {model_name} with quantization={use_quantization}...")
        try:
            if self.model_name == "meta-llama/Llama-3.2-3B":
                # Setup quantization config
                if use_quantization:
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4"
                    )
                else:
                    quantization_config = None
                self.encoder = LlamaModel.from_pretrained(
                    model_name,
                    quantization_config=quantization_config,
                    device_map="auto" if use_quantization else device,
                    dtype=torch.float16,  # FIXED: Changed from torch_dtype
                    low_cpu_mem_usage=True,
                    token=hf_token,
                )
            elif self.model_name == "google/medgemma-1.5-4b-it":
                from transformers import AutoModelForCausalLM
                use_fsdp = False
                use_qlora = False

                model_kwargs = dict(
                    attn_implementation="eager",
                    dtype=torch.bfloat16,
                )

                if use_qlora:
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=model_kwargs["dtype"],
                        bnb_4bit_quant_storage=model_kwargs["dtype"],
                    )
                    if not use_fsdp:
                        model_kwargs["device_map"] = "auto"
                else:
                    if not use_fsdp:
                        model_kwargs["device_map"] = "auto"

                self.encoder = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    **model_kwargs,
                )
        except Exception as e:
            print(f"\n{'='*60}")
            print(f"ERROR: Failed to load {model_name}")
            print(f"{'='*60}")
            print(f"\nPossible causes:")
            print(f"1. Missing Hugging Face authentication")
            print(f"   → Visit: https://huggingface.co/meta-llama/Llama-3.1-8B")
            print(f"   → Accept license and run: huggingface-cli login")
            print(f"2. Missing 'accelerate' library")
            print(f"   → Install with: pip install accelerate")
            print(f"3. Insufficient GPU memory (need ~5GB for 4-bit, ~16GB for FP16)")
            print(f"\n{'='*60}\n")
            raise e

        # Load tokenizer with authentication
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            token=hf_token,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Freeze encoder if specified
        if freeze_encoder:
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False
            print("Text encoder frozen ✓")

        # Get embedding dimension (Gemma3 multimodal config nests it under text_config)
        if hasattr(self.encoder.config, 'hidden_size'):
            self.hidden_size = self.encoder.config.hidden_size
        elif hasattr(self.encoder.config, 'text_config'):
            self.hidden_size = self.encoder.config.text_config.hidden_size
        else:
            raise ValueError(f"Cannot determine hidden_size from {type(self.encoder.config)}")
        print(f"Text encoder initialized. Hidden size: {self.hidden_size}")
        if chunk_overlap is not None:
            print(f"Chunking enabled: max_length={max_length}, overlap={chunk_overlap}, stride={max_length - chunk_overlap}")

    def pool_embeddings(self, hidden_states, attention_mask):
        """
        Pool token embeddings into single vector.

        Args:
            hidden_states: [batch_size, seq_len, hidden_size]
            attention_mask: [batch_size, seq_len]

        Returns:
            pooled: [batch_size, hidden_size]
        """
        if self.pooling_strategy == "cls":
            return hidden_states[:, 0, :]

        elif self.pooling_strategy == "mean":
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            return sum_embeddings / sum_mask

        elif self.pooling_strategy == "max":
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            hidden_states = hidden_states.clone()
            hidden_states[mask_expanded == 0] = -1e9
            return torch.max(hidden_states, dim=1)[0]

        elif self.pooling_strategy == "last":
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = hidden_states.shape[0]
            return hidden_states[torch.arange(batch_size, device=hidden_states.device), sequence_lengths]

        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

    def _run_encoder(self, input_ids, attention_mask):
        """Run the encoder and return last hidden states. [batch, seq_len, hidden]"""
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        if self.model_name == "meta-llama/Llama-3.2-3B":
            return outputs.last_hidden_state
        elif self.model_name == "google/medgemma-1.5-4b-it":
            return outputs.hidden_states[-1]

    def _encode_long_text(self, text):
        """
        Encode a single text that exceeds max_length via sliding-window chunking.
        Chunks the token IDs directly (no re-tokenization per chunk).
        Returns mean of per-chunk pooled embeddings. Shape: [hidden_size]
        """
        encoded = self.tokenizer(
            text,
            padding=False,
            truncation=False,
            return_tensors="pt",
        )
        input_ids = encoded['input_ids'][0]  # [seq_len]
        total_len = input_ids.shape[0]
        stride = self.max_length - self.chunk_overlap

        chunk_embeddings = []
        start = 0
        while start < total_len:
            end = min(start + self.max_length, total_len)
            chunk_ids = input_ids[start:end].unsqueeze(0).to(self.encoder.device)
            chunk_mask = torch.ones(1, end - start, dtype=torch.long, device=self.encoder.device)

            hidden_states = self._run_encoder(chunk_ids, chunk_mask)  # [1, chunk_len, hidden]
            pooled = self.pool_embeddings(hidden_states, chunk_mask)  # [1, hidden]
            chunk_embeddings.append(pooled)

            if end == total_len:
                break
            start += stride

        # Mean pool across chunks → [hidden_size]
        return torch.stack(chunk_embeddings, dim=0).mean(dim=0).squeeze(0)

    def forward(self, text_inputs):
        """
        Forward pass for batch of texts.

        Args:
            text_inputs: List[str] - batch of H&P notes

        Returns:
            embeddings: [batch_size, hidden_size]
        """
        if isinstance(text_inputs, str):
            text_inputs = [text_inputs]

        ctx = torch.no_grad() if not self.training else torch.enable_grad()
        with ctx:
            if self.chunk_overlap is not None:
                # Per-text path: chunk long texts, batch short texts
                results = []
                for text in text_inputs:
                    n_tokens = len(self.tokenizer(text, truncation=False)['input_ids'])
                    if n_tokens > self.max_length:
                        emb = self._encode_long_text(text)  # [hidden]
                    else:
                        enc = self.tokenizer(
                            [text],
                            padding=True,
                            truncation=True,
                            max_length=self.max_length,
                            return_tensors="pt",
                        )
                        ids = enc['input_ids'].to(self.encoder.device)
                        mask = enc['attention_mask'].to(self.encoder.device)
                        hs = self._run_encoder(ids, mask)
                        emb = self.pool_embeddings(hs, mask).squeeze(0)  # [hidden]
                    results.append(emb)
                return torch.stack(results, dim=0)  # [batch, hidden]

            else:
                # Original batched path (truncation only)
                encoded = self.tokenizer(
                    text_inputs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt"
                )
                input_ids = encoded['input_ids'].to(self.encoder.device)
                attention_mask = encoded['attention_mask'].to(self.encoder.device)
                hidden_states = self._run_encoder(input_ids, attention_mask)
                return self.pool_embeddings(hidden_states, attention_mask)


# Utility function for pre-computing embeddings
def precompute_text_embeddings(
    text_dict,
    encoder,
    batch_size=8,
    save_path=None,
):
    """
    Pre-compute embeddings for all texts and optionally save to disk.

    Args:
        text_dict: dict mapping filename -> text
        encoder: ClinicalTextEncoder instance
        batch_size: batch size for processing
        save_path: path to save embeddings (optional)

    Returns:
        embedding_dict: dict mapping filename -> embedding tensor
    """
    import pickle
    from tqdm import tqdm

    encoder.eval()

    fnames = list(text_dict.keys())
    texts = [text_dict[fname] for fname in fnames]

    embedding_dict = {}

    print(f"Pre-computing embeddings for {len(texts)} texts...")

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size)):
            batch_texts = texts[i:i+batch_size]
            batch_fnames = fnames[i:i+batch_size]

            embeddings = encoder(batch_texts)  # [batch, hidden_dim]

            for fname, emb in zip(batch_fnames, embeddings):
                embedding_dict[fname] = emb.cpu()

    if save_path:
        with open(save_path, 'wb') as f:
            pickle.dump(embedding_dict, f)
        print(f"Saved embeddings to {save_path}")

    return embedding_dict
