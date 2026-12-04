import re
import torch

from models.hf_causal import HFCausalModel

# Thinking-block pattern shared by DeepSeek-R1 and Qwen3.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class HFReasoningModel(HFCausalModel):
    """
    Subclass of HFCausalModel for reasoning models (DeepSeek-R1, Qwen3).
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        enable_thinking: bool = True,
        max_reasoning_tokens: int = 2048,
        **kwargs,
    ):
        super().__init__(model_path, device=device, **kwargs)
        self.enable_thinking     = enable_thinking
        self.max_reasoning_tokens = max_reasoning_tokens


    def apply_template(self, messages: list[dict]) -> torch.Tensor:
        """
        Extends the base method to pass enable_thinking=False for Qwen3
        when the caller requested it.
        """
        kwargs: dict = {}
        if not self.enable_thinking:
            # Qwen3 honours this kwarg; other models silently ignore it.
            kwargs["enable_thinking"] = False

        input_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            **kwargs,
        )
        if not isinstance(input_ids, torch.Tensor):
            input_ids = input_ids["input_ids"]
        return input_ids.to(self.model.device)

    @staticmethod
    def strip_thinking(text: str) -> str:
        """Remove <think>…</think> blocks and tidy whitespace."""
        return _THINK_RE.sub("", text).strip()


    def generate(
        self,
        messages: list[dict],
        max_new_tokens: int = 500,
        do_sample: bool = False,
        repetition_penalty: float = 1.1,
        **kwargs,
    ) -> str:
        raw = super().generate(
            messages,
            max_new_tokens=self.max_reasoning_tokens + max_new_tokens,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty,
            **kwargs,
        )
        # If thinking was disabled (Qwen3), there is nothing to strip.
        return raw if not self.enable_thinking else self.strip_thinking(raw)

    def get_rating_logits(self, messages: list[dict]) -> dict[int, float]:
        """
        Generate the full response, then find the last generated token
        that matches a rating digit and return its log-probabilities.
        """
        # If thinking is disabled the model behaves like a standard causal
        # model — the base implementation is correct and cheaper.
        if not self.enable_thinking:
            return super().get_rating_logits(messages)

        input_ids  = self.apply_template(messages)
        input_len  = input_ids.shape[-1]
        rating_set = set(self.rating_token_ids.values())

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_new_tokens=self.max_reasoning_tokens,
                do_sample=False,
                output_logits=True,           # capture per-step logits
                return_dict_in_generate=True,
            )

        # outputs.sequences : (1, input_len + num_generated)
        # outputs.logits    : tuple of num_generated tensors, each (1, vocab)
        generated_ids = outputs.sequences[0][input_len:]  # new tokens only
        logits_stack  = outputs.logits                     # tuple length = num_generated

        # Scan backwards for the last rating token in the generated sequence.
        rating_pos: int | None = None
        for pos in range(len(generated_ids) - 1, -1, -1):
            if generated_ids[pos].item() in rating_set:
                rating_pos = pos
                break

        if rating_pos is None:
            # Fallback: last generated position (shouldn't normally happen).
            # rating_pos = len(generated_ids) - 1
            raise ValueError(
                f"No rating token found in generated sequence of {len(generated_ids)} tokens. "
                f"Consider increasing max_reasoning_tokens."
            )

        log_probs = torch.log_softmax(logits_stack[rating_pos][0], dim=-1)

        return {
            r: float(log_probs[tid].cpu())
            for r, tid in self.rating_token_ids.items()
        }
