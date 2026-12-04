from models.base import BaseModel
from models.hf_causal import HFCausalModel
from models.hf_reasoning import HFReasoningModel
import re

REASONING_SIGNATURES = ("deepseek-r1", "deepseek_r1", "qwen3")

class DeepSeekModel(HFReasoningModel):
    """
    DeepSeek-R1 distill — reasoning model with DeepSeek-specific post-processing.
    """
    _THINK_ARTIFACT_RE = re.compile(r'[ĠČ]')  # GPT-2 space/newline artifacts

    def _post_process(self, text: str) -> str:
        # Strip any residual tokenizer artifacts
        text = text.replace("Ġ", " ").replace("Ċ", "\n")
        # Strip markdown code fences DeepSeek sometimes adds
        text = re.sub(r'```(?:json)?\s*', '', text)
        return text.strip()
    
def is_reasoning_model(model_path: str) -> bool:
    path = model_path.lower()
    return any(sig in path for sig in REASONING_SIGNATURES)


def load_model(model_type, model_path, enable_thinking=None, **kwargs):
    model_type = model_type.lower()

    if model_type == "auto":
        model_type = "hf-reasoning" if is_reasoning_model(model_path) else "hf"

    if model_type == "hf":
        return HFCausalModel(model_path, **kwargs)

    if model_type == "hf-reasoning":
        if enable_thinking is None:
            enable_thinking = False if "deepseek" in model_path.lower() else True

        # Use DeepSeek-specific subclass for DeepSeek models
        cls = DeepSeekModel if "deepseek" in model_path.lower() else HFReasoningModel
        return cls(model_path, enable_thinking=enable_thinking, **kwargs)

    raise ValueError(f"Unknown model_type '{model_type}'.")
    
