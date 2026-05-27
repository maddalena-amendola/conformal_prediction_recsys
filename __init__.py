from models.base import BaseModel
from models.hf_causal import HFCausalModel
from models.hf_reasoning import HFReasoningModel


REASONING_SIGNATURES = ("deepseek-r1", "deepseek_r1", "qwen3")


def is_reasoning_model(model_path: str) -> bool:
    path = model_path.lower()
    return any(sig in path for sig in REASONING_SIGNATURES)


def load_model(
    model_type: str,
    model_path: str,
    enable_thinking: bool | None = None,
    **kwargs,
) -> BaseModel:
    """
    Instantiate and return the right model backend.
    --------
    >>> load_model("auto", "meta-llama/Llama-3.1-8B-Instruct")
    >>> load_model("auto", "Qwen/Qwen3-32B")
    >>> load_model("auto", "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B")
    """
    model_type = model_type.lower()

    if model_type == "auto":
        model_type = "hf-reasoning" if is_reasoning_model(model_path) else "hf"

    if model_type == "hf":
        return HFCausalModel(model_path, **kwargs)

    if model_type == "hf-reasoning":
        if enable_thinking is None:
            # Default: disable thinking for Qwen3, keep it for DeepSeek-R1.
            enable_thinking = "qwen3" not in model_path.lower()

        return HFReasoningModel(
            model_path,
            enable_thinking=enable_thinking,
            **kwargs,
        )

    raise ValueError(
        f"Unknown model_type '{model_type}'. "
        "Supported values: 'auto', 'hf', 'hf-reasoning'."
    )