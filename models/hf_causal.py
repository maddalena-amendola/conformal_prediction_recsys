import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from models.base import BaseModel


class HFCausalModel(BaseModel):
    """
    HuggingFace causal/chat model backend.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        torch_dtype=torch.float16,
        tokenizer_kwargs: dict | None = None,
        model_kwargs: dict | None = None,
    ):
        
        tokenizer_kwargs = tokenizer_kwargs or {}
        model_kwargs = model_kwargs or {}
    
        print(f"Loading tokenizer from {model_path} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, **tokenizer_kwargs)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"Loading model from {model_path} ...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device,
            **model_kwargs
        )
        self.model.eval()
        print(f"Model loaded on {device}")

        # Pre-compute rating token IDs once at load time.
        self.rating_token_ids = self.resolve_rating_token_ids()
        print(f"Rating token IDs: {self.rating_token_ids}")


    def resolve_rating_token_ids(self) -> dict[int, int]:
        """
        Find the single-token IDs for "1" … "5".
        Tries plain digit first, then space-prefixed (e.g. " 1"), then
        falls back to the last sub-token of the encoding.
        """
        token_ids = {}
        for r in self.RATING_SCALE:
            for candidate in [str(r), f" {r}"]:
                ids = self.tokenizer.encode(candidate, add_special_tokens=False)
                if len(ids) == 1:
                    token_ids[r] = ids[0]
                    break
            if r not in token_ids:
                ids = self.tokenizer.encode(str(r), add_special_tokens=False)
                token_ids[r] = ids[-1]
        return token_ids

    def apply_template(self, messages: list[dict]) -> torch.Tensor:
        """Tokenise a chat message list and move to device."""
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if not isinstance(input_ids, torch.Tensor):
            input_ids = input_ids["input_ids"]
        return input_ids.to(self.model.device)


    def generate(
        self,
        messages: list[dict],
        max_new_tokens: int = 3000,
        do_sample: bool = False,
        repetition_penalty: float = 1.1,
        **kwargs,
    ) -> str:
        input_ids = self.apply_template(messages)

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
                **kwargs,
            )

        # Return only the newly generated tokens (strip the prompt).
        new_tokens = output_ids[0][input_ids.shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def get_rating_logits(self, messages: list[dict]) -> dict[int, float]:
        input_ids = self.apply_template(messages)

        with torch.no_grad():
            outputs = self.model(input_ids)

        # Log-softmax over the next-token position.
        next_token_logits = outputs.logits[0, -1, :]
        log_probs = torch.log_softmax(next_token_logits, dim=-1)

        return {
            r: float(log_probs[tid].cpu())
            for r, tid in self.rating_token_ids.items()
        }
