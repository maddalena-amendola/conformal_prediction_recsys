import os
import ast
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import argparse
import random
import numpy as np
from models import load_model
import torch
from transformers import set_seed

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED)

# Config
MAX_TAGS = 6
INGREDIENTS_CHARS = 200


# Recipe formatting

def format_recipe(row: dict, max_tags: int = MAX_TAGS) -> str:
    tags = row.get("tags", [])
    if isinstance(tags, str):
        try:
            tags = ast.literal_eval(tags)
        except Exception:
            tags = []
    tags = tags[:max_tags] if isinstance(tags, list) else []
    tags_str = ", ".join(str(t) for t in tags) if tags else "unknown"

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


# Prompt builders

def build_prompt_from_history(history_rows: list[dict], target_row: dict) -> str:
    history_lines = [
        f"  - {format_recipe(h)} | User rating: {int(h['rating'])}/5"
        for h in history_rows
    ] or ["  (no past interactions available)"]

    return (
        f"## User's past recipe interactions\n"
        f"{chr(10).join(history_lines)}\n\n"
        f"## New recipe to evaluate\n"
        f"  {format_recipe(target_row)}\n\n"
        f"What rating (1-5) would this user give to the new recipe?\n"
        f"Reply with a single digit only (1, 2, 3, 4, or 5):"
    )


def build_prompt_from_profile(profile: dict | str, target_row: dict) -> str:
    profile_str = (
        json.dumps(profile, indent=2) if isinstance(profile, dict) else str(profile)
    )
    return (
        f"## User profile\n{profile_str}\n\n"
        f"## New recipe to evaluate\n"
        f"  {format_recipe(target_row)}\n\n"
        f"What rating (1-5) would this user give to the new recipe?\n"
        f"Reply with a single digit only (1, 2, 3, 4, or 5):"
    )


# Profile loading

def load_all_profiles(filepath: str) -> dict[int, dict]:
    profiles: dict[int, dict] = {}
    with open(filepath, "r") as f:
        for line in f:
            record = json.loads(line)
            profiles[record["user_id"]] = record["profile"]
    return profiles


# Core extraction loop

def extract_split(
    split_df: pd.DataFrame,
    model,
    system_prompt: str,
    recipes_df: pd.DataFrame,
    results_folder: Path,
    split_name: str = "cal",
    history_df: pd.DataFrame | None = None,
    profiles: dict | None = None,
) -> pd.DataFrame:
    """
    Extract rating logits for every (user, recipe) pair in split_df.

    Priority logic (mirrors original script):
      1. If both history_df and profiles are given → use profiles.
      2. If only history_df is given               → use history.
      3. If only profiles are given                → use profiles.
    """
    records = []
    errors  = 0

    # Pre-index history by user for O(1) lookup.
    history_by_user: dict = {}
    if history_df is not None:
        history_by_user = {
            uid: grp.sort_values("last_modified_date")
            for uid, grp in history_df.groupby("new_member_id")
        }

    use_profiles = profiles is not None  # profiles take priority when available

    for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Extracting {split_name}"):
        uid      = int(row["new_member_id"])
        rid      = int(row["new_recipe_id"])
        gt_rating = float(row["rating"])

        if rid not in recipes_df.index:
            errors += 1
            continue

        target_row = recipes_df.loc[rid].to_dict()

        # Build the user message
        if use_profiles:
            user_message = build_prompt_from_profile(profiles[uid], target_row)

        else:  # history only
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

            user_message = build_prompt_from_history(history_rows, target_row)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ]

        # Forward pass 
        try:
            logits_dict = model.get_rating_logits(messages)
        except Exception as e:
            print(f"Error for user {uid} recipe {rid}: {e}")
            errors += 1
            continue

        predicted = max(logits_dict, key=logits_dict.get)

        records.append({
            "0": logits_dict[1],
            "1": logits_dict[2],
            "2": logits_dict[3],
            "3": logits_dict[4],
            "4": logits_dict[5],
            "rating": gt_rating,
            "_user_id":   uid,
            "_recipe_id": rid,
            "_llm_pred":  predicted,
        })
        
    if not records:
        print(f"\n{split_name}: no records extracted ({errors} errors). Skipping save.")
        return pd.DataFrame()

    df_full  = pd.DataFrame(records)
    df_model = df_full[["0", "1", "2", "3", "4", "rating"]]

    out_full  = results_folder / f"{split_name}_logits_full.csv"
    out_model = results_folder / f"{split_name}_logits.csv"
    df_full.to_csv(out_full,  index=False)
    df_model.to_csv(out_model, index=False)

    print(f"\n{split_name} done: {len(df_model)} rows  |  {errors} errors")
    print(f"  Saved: {out_model}")
    print(f"  Saved: {out_full}")
    print(f"  LLM pred dist : {df_full['_llm_pred'].value_counts().sort_index().to_dict()}")
    print(f"  GT rating dist: {df_full['rating'].value_counts().sort_index().to_dict()}")

    return df_model



if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--cal_path", required=True)
    parser.add_argument("--test_path", required=True)
    parser.add_argument("--recipes_path", required=True)
    parser.add_argument("--prompt_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--model_type", default = 'auto', required=True, choices=["auto", "hf", "hf-reasoning"])
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--history_path", default=None)
    parser.add_argument("--profiles_path", default=None)
    parser.add_argument("--split", default="both", choices=["cal", "test", "both"])
    parser.add_argument("--no_thinking", action="store_true", default=False)
    args = parser.parse_args()

    results_folder = Path(args.output_path)
    results_folder.mkdir(parents=True, exist_ok=True)

    print("Loading data ...")
    cal_df  = pd.read_csv(args.cal_path)
    test_df = pd.read_csv(args.test_path)

    recipes_df = pd.read_csv(args.recipes_path, low_memory=False)
    recipes_df["new_recipe_id"] = recipes_df["new_recipe_id"].astype(int)
    recipes_df = recipes_df.set_index("new_recipe_id")

    history_df = None
    if args.history_path:
        history_df = pd.read_csv(args.history_path)
        history_df["last_modified_date"] = pd.to_datetime(history_df["last_modified_date"])

    profiles = None
    if args.profiles_path:
        profiles = load_all_profiles(args.profiles_path)

    with open(args.prompt_path, "r") as f:
        system_prompt = f.read().strip()

    # Load model 
    enable_thinking = None if not args.no_thinking else False
    model = load_model(args.model_type, args.model_path, device=args.device, enable_thinking=enable_thinking)

    shared_kwargs = dict(
        model=model,
        system_prompt=system_prompt,
        recipes_df=recipes_df,
        results_folder=results_folder,
        history_df=history_df,
        profiles=profiles,
    )

    if args.split in ("cal", "both"):
        extract_split(cal_df,  split_name="cal",  **shared_kwargs)
    if args.split in ("test", "both"):
        extract_split(test_df, split_name="test", **shared_kwargs)

    print("\nDone.")
