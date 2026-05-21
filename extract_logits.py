import os
import ast
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from pathlib import Path

#  Config 
MODEL_PATH   = "models/meta-llama/Llama-3.1-8B-Instruct"
RECIPES_PATH = "data/pp_recipes.csv"
OUTPUT_DIR   = "model_logits/hummus/"
MAX_TAGS     = 6      # max tags shown per recipe in the prompt
INGREDIENTS_CHARS    = 200 
RATING_SCALE = [1, 2, 3, 4, 5]
os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_all_profiles(filepath: str) -> dict[int, dict]:
    profiles = {}
    with open(filepath, "r") as f:
        for line in f:
            record = json.loads(line)
            profiles[record["user_id"]] = record["profile"]
    return profiles

def format_recipe(row, max_tags=MAX_TAGS):
    """
    Format a single recipe row into a compact prompt snippet.
    Handles missing values gracefully.
    """
    # parse tags
    tags = row.get("tags", [])
    if isinstance(tags, str):
        try:
            tags = ast.literal_eval(tags)
        except Exception:
            tags = []
    tags = tags[:max_tags] if isinstance(tags, list) else []
    tags_str = ", ".join(str(t) for t in tags) if tags else "unknown"

    # healthiness scores
    who = row.get("who_score", None)
    fsa = row.get("fsa_score", None)
    who_str = f"{who:.0f}/14" if pd.notna(who) else "N/A"
    fsa_str = f"{fsa:.0f}/8"  if pd.notna(fsa) else "N/A"

    return (
        f"Tags: [{tags_str}] | "
        f"WHO health score: {who_str} | "
        f"FSA health score: {fsa_str} | "
        f"ingredients: \"{str(row.get('ingredients', ''))[:INGREDIENTS_CHARS]}\"\n"
        f"calories  : {row.get('calories [cal]', 'N/A')} kcal\n"
        f"protein   : {row.get('protein [g]', 'N/A')}g  |  "
        f"fat: {row.get('totalFat [g]', 'N/A')}g  |  "
        f"carbs: {row.get('totalCarbohydrate [g]', 'N/A')}g\n"
        f"nutri_score: {row.get('nutri_score', 'N/A')}  |  "
        f"healthiness_score: {row.get('who_score', 'N/A')}\n"
    )


def build_prompt_recipes(history_rows, target_row):
    """
    Build the full chat prompt for a (user, target_recipe) pair.

    Parameters
    ----------
    history_rows : list of dicts, each with recipe info + rating
    target_row : dict with recipe info (no rating)
    """
    history_lines = []
    for h in history_rows:
        recipe_str = format_recipe(h)
        rating = int(h["rating"])
        history_lines.append(f"  - {recipe_str} | User rating: {rating}/5")

    history_block = "\n".join(history_lines) if history_lines else \
                    "  (no past interactions available)"

    target_str = format_recipe(target_row)

    user_message = (
        f"## User's past recipe interactions\n"
        f"{history_block}\n\n"
        f"## New recipe to evaluate\n"
        f"  {target_str}\n\n"
        f"What rating (1-5) would this user give to the new recipe?\n"
        f"Reply with a single digit only (1, 2, 3, 4, or 5):"
    )

    return user_message


#  Model loading 
def load_model(model_path):
    snapshots_dir = os.path.join(model_path, "snapshots")
    if os.path.isdir(snapshots_dir):
        hashes = os.listdir(snapshots_dir)
        if hashes:
            model_path = os.path.join(snapshots_dir, hashes[0])
            print(f"Found model snapshot at: {model_path}")

    print(f"Loading tokenizer from {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="cuda:0",   # pin to single GPU
    )
    model.eval()
    print(f"Model loaded on cuda:0")
    return tokenizer, model


#  Logit extraction 
def get_rating_token_ids(tokenizer):
    """
    Find the token IDs for single-digit rating tokens "1" through "5".
    Llama tokenizer may encode them differently depending on context,
    so we check both with and without a leading space.
    """
    token_ids = {}
    for r in RATING_SCALE:
        # try plain digit first, then with leading space
        for candidate in [str(r), f" {r}"]:
            ids = tokenizer.encode(candidate, add_special_tokens=False)
            if len(ids) == 1:
                token_ids[r] = ids[0]
                break
        if r not in token_ids:
            # fallback: take last token id of the encoding
            ids = tokenizer.encode(str(r), add_special_tokens=False)
            token_ids[r] = ids[-1]
    print(f"Rating token IDs: { {k: v for k,v in token_ids.items()} }")
    return token_ids


def extract_logits(tokenizer, model, token_ids, user_message, SYSTEM_PROMPT):
    """
    Run one forward pass and return log-probabilities for rating tokens.

    Returns
    -------
    logits_dict : {1: float, 2: float, 3: float, 4: float, 5: float}
    predicted   : int  (argmax rating)
    """
    # build chat messages
    messages = [
        {"role": "system",  "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    # apply chat template
    input_ids = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=False,        # ensure plain tensor not BatchEncoding
    )
    if not isinstance(input_ids, torch.Tensor):
        input_ids = input_ids["input_ids"]
    input_ids = input_ids.to(model.device)

    with torch.no_grad():
        outputs = model(input_ids)

    # logits for the very next token position
    next_token_logits = outputs.logits[0, -1, :]           # (vocab_size,)
    log_probs = torch.log_softmax(next_token_logits, dim=-1)

    logits_dict = {
        r: float(log_probs[tid].cpu())
        for r, tid in token_ids.items()
    }
    predicted = max(logits_dict, key=logits_dict.get)
    return logits_dict, predicted


#  Main extraction loop 
def extract_split(split_df, tokenizer, model, token_ids, RESULTS_FOLDER,
                  SYSTEM_PROMPT, recipes_df, history_df=None, profiles=None, split_name="cal"):
    """
    Extract logits for all (user, recipe) pairs in split_df.

    Parameters
    ----------
    split_df   : DataFrame [new_member_id, new_recipe_id, rating]
    history_df : DataFrame [new_member_id, new_recipe_id, rating, ...]
    recipes_df : DataFrame indexed by new_recipe_id
    split_name : "cal" or "test"
    """
    records = []
    errors = 0

    if history_df is not None:
        # pre-index history by user for fast lookup
        history_by_user = {
            uid: grp.sort_values("last_modified_date")
            for uid, grp in history_df.groupby("new_member_id")
        }


    for _, row in tqdm(split_df.iterrows(),
                       total=len(split_df),
                       desc=f"Extracting {split_name}"):

        uid = int(row["new_member_id"])
        rid = int(row["new_recipe_id"])
        gt_rating = float(row["rating"])

        # target recipe info
        if rid not in recipes_df.index:
            errors += 1
            continue
        target_row = recipes_df.loc[rid].to_dict()
        
        if profiles:
            import json as _json
            profile_str = _json.dumps(profiles[uid], indent=2) if isinstance(profiles[uid], dict) else str(profiles[uid])
            target_str = format_recipe(target_row)
            user_message = (
                f"## User profile\n{profile_str}\n\n"
                f"## New recipe to evaluate\n{target_str}\n\n"
                f"What rating (1-5) would this user give to the new recipe?\n"
                f"Reply with a single digit only (1, 2, 3, 4, or 5):"
            )

        if history_df is not None:
            # user history (exclude target recipe)
            user_hist = history_by_user.get(uid, pd.DataFrame())
            if len(user_hist) > 0:
                user_hist = user_hist[user_hist["new_recipe_id"] != rid]

            history_rows = []
            for _, h in user_hist.iterrows():
                h_rid = int(h["new_recipe_id"])
                if h_rid not in recipes_df.index:
                    continue
                h_recipe = recipes_df.loc[h_rid].to_dict()
                h_recipe["rating"] = h["rating"]
                history_rows.append(h_recipe)

            # build prompt and extract logits            
            user_message = build_prompt_recipes(history_rows, target_row)
                
        try:
            logits_dict, pred = extract_logits(
                tokenizer, model, token_ids, user_message, SYSTEM_PROMPT
            )
        except Exception as e:
            print(f"Error for user {uid} recipe {rid}: {e}")
            errors += 1
            continue

        records.append({
            "0": logits_dict[1],
            "1": logits_dict[2],
            "2": logits_dict[3],
            "3": logits_dict[4],
            "4": logits_dict[5],
            "rating": gt_rating,
            # bookkeeping
            "_user_id": uid,
            "_recipe_id": rid,
            "_llm_pred": pred,
        })

    df_full = pd.DataFrame(records)
    df_model = df_full[["0", "1", "2", "3", "4", "rating"]]

    out_full = os.path.join(RESULTS_FOLDER, f"HUMMUS_{split_name}_logits_full.csv")
    out_model = os.path.join(RESULTS_FOLDER, f"HUMMUS_{split_name}_logits.csv")
    df_full.to_csv(out_full,  index=False)
    df_model.to_csv(out_model, index=False)

    print(f"\n{split_name} done: {len(df_model)} rows  |  {errors} errors")
    print(f" Saved: {out_model}")
    print(f" Saved: {out_full}")

    # quick distribution check
    print(f"  LLM pred dist : "
          f"{ df_full['_llm_pred'].value_counts().sort_index().to_dict() }")
    print(f"  GT rating dist: "
          f"{ df_full['rating'].value_counts().sort_index().to_dict() }")

    return df_model


#  Entry point 
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cal_path",     required=True,
                        help="Path to cal_df CSV")
    parser.add_argument("--test_path",    required=True,
                        help="Path to test_df CSV")
    parser.add_argument("--history_path", required=False,
                        help="Path to history_df CSV")
    parser.add_argument("--profiles_path", required=False,
                        help="Path to profiles")
    parser.add_argument("--recipes_path", required=True,
                        help="Path to pp_recipes.csv")
    parser.add_argument("--model_path",   default=MODEL_PATH,
                        help="Path to local Llama model folder")
    parser.add_argument("--prompt_path", required=True,
                        help="Path to the system prompt.")
    parser.add_argument("--output_path", required=True,   
                        help="Path to the output folder.")
    parser.add_argument("--split",        default="both",
                        choices=["cal", "test", "both"],
                        help="Which split to process")
    args = parser.parse_args()
    
    RESULTS_FOLDER = Path(args.output_path)
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    cal_df = pd.read_csv(args.cal_path)
    test_df = pd.read_csv(args.test_path)

    recipes_df = pd.read_csv(args.recipes_path, low_memory=False)
    recipes_df["new_recipe_id"] = recipes_df["new_recipe_id"].astype(int)
    recipes_df = recipes_df.set_index("new_recipe_id")
        
    if args.history_path:
        # load data
        history_df = pd.read_csv(args.history_path)
        history_df["last_modified_date"] = pd.to_datetime(
            history_df["last_modified_date"])
    
    if args.profiles_path:
        profiles = load_all_profiles(args.profiles_path)
    
    with open(args.prompt_path, "r") as f:
        SYSTEM_PROMPT = f.read().strip()    

    # load model
    tokenizer, model = load_model(args.model_path)
    token_ids = get_rating_token_ids(tokenizer)

    if args.history_path and args.profiles_path:
        # extract
        if args.split in ("cal", "both"):
            extract_split(cal_df, tokenizer, model, token_ids, RESULTS_FOLDER, SYSTEM_PROMPT, recipes_df, history_df=history_df, profiles=profiles, split_name="cal")

        if args.split in ("test", "both"):
            extract_split(test_df, tokenizer, model, token_ids, RESULTS_FOLDER, SYSTEM_PROMPT, recipes_df, history_df=history_df, profiles=profiles, split_name="test")
            
    elif args.history_path:
        # extract
        if args.split in ("cal", "both"):
            extract_split(cal_df, tokenizer, model, token_ids, RESULTS_FOLDER, SYSTEM_PROMPT, recipes_df, history_df=history_df, split_name="cal")

        if args.split in ("test", "both"):
            extract_split(test_df, tokenizer, model, token_ids, RESULTS_FOLDER, SYSTEM_PROMPT, recipes_df, history_df=history_df, split_name="test")
            
    else:
        # extract
        if args.split in ("cal", "both"):
            extract_split(cal_df, tokenizer, model, token_ids, RESULTS_FOLDER, SYSTEM_PROMPT, recipes_df, profiles=profiles, split_name="cal")

        if args.split in ("test", "both"):
            extract_split(test_df, tokenizer, model, token_ids, RESULTS_FOLDER, SYSTEM_PROMPT, recipes_df, profiles=profiles, split_name="test")

    print("\nDone.")