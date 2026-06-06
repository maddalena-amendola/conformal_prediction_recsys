from models.base import BaseModel
from models.hf_causal import HFCausalModel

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
    """
    model_type = model_type.lower()
    
    if model_type == "hf":
        return HFCausalModel(model_path, **kwargs)

    raise ValueError(
        f"Unknown model_type '{model_type}'. "
        "Supported values: 'auto', 'hf', 'hf-reasoning'."
    )