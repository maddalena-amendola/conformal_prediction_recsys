import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, set_seed
import torch
import argparse
import re
import random
import numpy as np

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"  # swap as needed
MAX_REVIEWS_PER_USER = 20          
REVIEW_TEXT_CHARS = 300         
INGREDIENTS_CHARS = 200       
MAX_NEW_TOKENS = 500

SEED = 42

# Python
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED)

SYSTEM_PROMPT = """You are a user profiling assistant. Given a user's recipe interaction history, output a JSON object.

IMPORTANT: Output ONLY the JSON object below — no extra fields, no markdown, no comments, no explanations. Do not invent information that cannot be derived from the input data.

The output must follow EXACTLY this structure:

{
  "rating_behavior": "string, max 25 words",
  "cooking_style_preference": "string, max 25 words",
  "dietary_patterns": "string, max 25 words",
  "nutritional_awareness": "string, max 25 words",
  "exploration_vs_specialization": "string, max 25 words",
  "interests": ["max 12 items"]
}

The interests list must contain at most 12 concise, user-specific food preferences.
Do not include generic recipe metadata such as Course, Preparation, Time-To-Make, Occasion, Equipment, Number-Of-Servings.
Do not list every observed tag. Summarize only the strongest recurring preferences.

Example input:
  recipe_id: 101, rating: 5, tags: ["italian", "pasta", "easy", "comfort-food"],
    ingredients: "ground beef, spaghetti, tomato sauce, onion, garlic, olive oil",
    calories: 520kcal, protein: 28g, fat: 18g, carbs: 61g, nutri_score: 0.25

  recipe_id: 102, rating: 5, tags: ["italian", "pasta", "kid-friendly"],
    ingredients: "fettuccine, heavy cream, parmesan, butter, garlic",
    calories: 680kcal, protein: 19g, fat: 38g, carbs: 64g, nutri_score: 0.00

  recipe_id: 103, rating: 2, tags: ["healthy", "vegetarian", "low-calorie"],
    ingredients: "tofu, broccoli, soy sauce, sesame oil, ginger",
    calories: 210kcal, protein: 14g, fat: 8g, carbs: 18g, nutri_score: 0.75

Example output:
{
  "rating_behavior": "generous with Italian and comfort dishes (5 stars), critical of healthy vegetarian options (2 stars)",
  "cooking_style_preference": "quick pasta dishes under 40 minutes, favors rich cream or meat-based sauces over light preparations",
  "dietary_patterns": "meat and dairy-heavy — ground beef, cream, butter, parmesan recur; avoids plant-based proteins like tofu",
  "nutritional_awareness": "low — highest-rated recipes have nutri_score 0.00-0.25 and 520-680 kcal; lowest-rated is the only nutritionally balanced option",
  "exploration_vs_specialization": "specialized — all highly rated recipes are Italian pasta dishes with overlapping ingredients",
  "interests": ["italian", "pasta", "comfort-food", "meat-based sauces", "kid-friendly"]
}

Rules:
- Every string field must be derived strictly from the input data provided.
- Do NOT invent fields like username, age, gender, location, hobbies, or sleep quality.
- Do NOT add any text outside the JSON object.
- Use "insufficient data" only when a field truly cannot be inferred.
"""

def load_preprocessed_recipes(path="data/clean_recipes_df.csv"):
    df = pd.read_csv(path, low_memory=False)
    df["new_recipe_id"] = df["new_recipe_id"].astype(int)
    df = df.set_index("new_recipe_id")
    print(f"Recipes loaded: {len(df):,}")
    return df

def build_user_prompt(user_id: str, merged: pd.DataFrame) -> str:
    """Format a user's recipe history into the LLM user message."""
    lines = [f"Generate a profile for user {user_id}.\n\nRecipes reviewed:\n"]

    for i, (_, row) in enumerate(merged.iterrows(), start=1):
        lines.append(
            f"({i})\n"
            f"recipe_id : {row['new_recipe_id']}\n"
            f"rating    : {row['rating']} / 5\n"
            f"review    : \"{str(row.get('text', ''))[:REVIEW_TEXT_CHARS]}\"\n"
            f"tags      : {row.get('tags', [])}\n"
            f"ingredients: \"{str(row.get('ingredients', ''))[:INGREDIENTS_CHARS]}\"\n"
            f"calories  : {row.get('calories [cal]', 'N/A')} kcal\n"
            f"protein   : {row.get('protein [g]', 'N/A')}g  |  "
            f"fat: {row.get('totalFat [g]', 'N/A')}g  |  "
            f"carbs: {row.get('totalCarbohydrate [g]', 'N/A')}g\n"
            f"  nutri_score: {row.get('nutri_score', 'N/A')}  |  "
            f"healthiness_score: {row.get('who_score', 'N/A')}\n"
        )

    return "\n".join(lines)


def parse_profile(raw: str) -> dict:
    # strip inline comments (// ...) before parsing
    clean = re.sub(r'//[^\n]*', '', raw)
    
    # extract the first { ... } block, ignoring anything after it
    match = re.search(r'\{.*\}', clean, re.DOTALL)
    if not match:
        return {"raw_output": raw, "parse_error": True, "reason": "no_json_found"}
    
    try:
        return json.loads(match.group())
    except json.JSONDecodeError as e:
        return {"raw_output": raw, "parse_error": True, "reason": str(e)}

def save_results(results, OUTPUT_PATH):
    
    with open(OUTPUT_PATH, "a") as f:
        for record in results:
            f.write(json.dumps(record) + "\n")
    return

def gather_processed_users(OUTPUT_PATH):
    # load already processed user ids
    processed_ids = set()
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH, "r") as f:
            for line in f:
                record = json.loads(line)
                processed_ids.add(record["user_id"])
        print(f"Resuming — {len(processed_ids)} users already processed")
        
    return processed_ids


def main(reviews_df: pd.DataFrame, recipes_df: pd.DataFrame, OUTPUT_PATH):

    # join reviews and recipes 
    merged = reviews_df.merge(recipes_df, left_on="new_recipe_id",
                              right_index=True, how="left")
    user_groups = merged.groupby("new_member_id")

    # load model
    print(f"Loading {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    pipe = pipeline(
        "text-generation",
        model=MODEL_ID,
        tokenizer=tokenizer,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )

    # load already processed user ids
    processed_ids = gather_processed_users(OUTPUT_PATH)

    # skip already processed users
    user_groups = [(uid, g) for uid, g in user_groups if uid not in processed_ids]
    
    # iterate over users
    results = []
    
    for i, (user_id, history) in enumerate(tqdm(user_groups, desc="Profiling users")):
        # cap history length (most recent first)
        """history = (
            group.sort_values("last_modified_date", ascending=False)
                 .head(MAX_REVIEWS_PER_USER)
        )"""

        user_prompt = build_user_prompt(user_id, history)
    
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ]

        # apply chat template
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        output = pipe(
            prompt_text,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,           # greedy — deterministic profiles
            return_full_text=False,    # only the generated part
            repetition_penalty=1.1
        )
        
        raw_response = output[0]["generated_text"]
        profile      = parse_profile(raw_response)

        results.append({
            "user_id": user_id,
            "n_reviews_used": len(history),
            "profile": profile,
        })
        
        if (i + 1) % 10 == 0:
            save_results(results, OUTPUT_PATH)
            tqdm.write(f"Saved {i + 1} profiles")
            results = []

    # save
    save_results(results, OUTPUT_PATH)

    print(f"\nDone. {len(results)} profiles saved to {OUTPUT_PATH}")
    
    return results


if __name__ == "__main__":
    
    """reviews_df = pd.read_csv("reviews.csv")
    recipes_df = pd.read_csv("recipes.csv", index_col="new_recipe_id")

    profiles = main(reviews_df, recipes_df)"""
    
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True, help="Path to dataset csv containing users history.")
    parser.add_argument("--output_file", required=True, help="Name of the jsonl file where store the output.")   
    args = parser.parse_args()
    
    recipes_df  = load_preprocessed_recipes()
    clean_recipes_df = recipes_df.dropna()
    reviews_df = pd.read_csv(args.dataset)#[:50]
    
    OUTPUT_PATH = Path(f"{args.output_file}")
    
    _ = main(reviews_df, clean_recipes_df, OUTPUT_PATH)
    
    