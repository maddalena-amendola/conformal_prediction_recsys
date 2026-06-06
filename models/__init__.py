from models.base import BaseModel
from models.hf_causal import HFCausalModel
import re
    

def load_model(model_type, model_path, **kwargs):
    model_type = model_type.lower()

    if model_type == "auto" or model_type == "hf":
        return HFCausalModel(model_path, **kwargs)

    raise ValueError(f"Unknown model_type '{model_type}'.")
    
