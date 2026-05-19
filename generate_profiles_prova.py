import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import pandas as pd
from pathlib import Path
from transformers import pipeline, AutoTokenizer
import torch
import argparse
import re
from datetime import datetime

MODEL_ID       = "meta-llama/Llama-3.1-8B-Instruct"
MAX_NEW_TOKENS = 3000
REVIEW_TEXT_CHARS  = 300
INGREDIENTS_CHARS  = 200

EXPERIMENTS = [
    {"temperature": 0.1, "top_p": 0.85, "repetition_penalty": 1.2},
    {"temperature": 0.2, "top_p": 0.85, "repetition_penalty": 1.2},
    {"temperature": 0.3, "top_p": 0.85, "repetition_penalty": 1.2},
]

SYSTEM_PROMPT = """You are a user profiling assistant. Given a user's recipe interaction history, output a JSON object.

IMPORTANT: Output ONLY the JSON object below — no extra fields, no markdown, no comments, no explanations. Do not invent information that cannot be derived from the input data.

The output must follow EXACTLY this structure:

{
  "rating_behavior":               "<string>",
  "cooking_style_preference":      "<string>",
  "dietary_patterns":              "<string>",
  "nutritional_awareness":         "<string>",
  "exploration_vs_specialization": "<string>",
  "interests":                     ["<topic>", ...]
}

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


# ── DATA ──────────────────────────────────────────────────────────────────────

def load_preprocessed_recipes(path="data/clean_recipes_df.csv"):
    df = pd.read_csv(path, low_memory=False)
    df["new_recipe_id"] = df["new_recipe_id"].astype(int)
    df = df.set_index("new_recipe_id")
    return df

def build_user_prompt(user_id: str, history: pd.DataFrame) -> str:
    lines = [f"Generate a profile for user {user_id}.\n\nRecipes reviewed:\n"]
    for i, (_, row) in enumerate(history.iterrows(), start=1):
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


# ── PARSING ───────────────────────────────────────────────────────────────────

def parse_profile(raw: str) -> dict:
    clean = re.sub(r'//[^\n]*', '', raw)
    match = re.search(r'\{.*\}', clean, re.DOTALL)
    if not match:
        truncated = raw.strip().startswith('{') and not raw.strip().endswith('}')
        reason = "truncated_json" if truncated else "no_json_found"
        return {"raw_output": raw, "parse_error": True, "reason": reason}
    try:
        return json.loads(match.group())
    except json.JSONDecodeError as e:
        return {"raw_output": raw, "parse_error": True, "reason": str(e)}


# ── SAVING ────────────────────────────────────────────────────────────────────

def save_summary(summary: list, path: Path):
    """One JSON file with parse-error stats across all configs."""
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)

def save_errors(error_records: list, path: Path):
    """JSONL of all failed parses with raw output for inspection."""
    with open(path, "w") as f:
        for r in error_records:
            f.write(json.dumps(r) + "\n")


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main(reviews_df: pd.DataFrame, recipes_df: pd.DataFrame, output_dir: Path):

    output_dir.mkdir(parents=True, exist_ok=True)

    merged = reviews_df.merge(
        recipes_df, left_on="new_recipe_id", right_index=True, how="left"
    )
    user_groups = list(merged.groupby("new_member_id"))
    test_groups = user_groups[:20]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    pipe = pipeline(
        "text-generation",
        model=MODEL_ID,
        tokenizer=tokenizer,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )

    all_summary = []
    all_errors  = []

    for config in EXPERIMENTS:
        torch.cuda.empty_cache()

        # slug for filenames: e.g. "t0.3_p0.85_r1.1"
        slug = f"t{config['temperature']}_p{config['top_p']}_r{config['repetition_penalty']}"
        records = []

        for user_id, history in test_groups:
            user_prompt = build_user_prompt(user_id, history)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            output = pipe(
                prompt_text,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                return_full_text=False,
                **config,
            )

            raw     = output[0]["generated_text"]
            profile = parse_profile(raw)

            is_error = profile.get("parse_error", False)
            records.append({"parse_error": is_error, "reason": profile.get("reason")})

            if is_error:
                all_errors.append({
                    "user_id":    user_id,
                    "config":     config,
                    "reason":     profile.get("reason"),
                    "raw_output": profile.get("raw_output", ""),
                })

        # accumulate summary stats
        n      = len(records)
        errors = sum(1 for r in records if r["parse_error"])
        reasons = {}
        for r in records:
            if r["parse_error"]:
                reason = r.get("reason", "unknown")
                reasons[reason] = reasons.get(reason, 0) + 1

        all_summary.append({
            "config":           config,
            "slug":             slug,
            "n_users":          n,
            "n_errors":         errors,
            "error_rate":       round(errors / n, 4) if n else 0,
            "error_breakdown":  reasons,
        })

    # summary JSON
    save_summary(all_summary, output_dir / "summary.json")

    # all errors JSONL
    save_errors(all_errors, output_dir / "errors.jsonl")


# ── ENTRY POINT ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",    required=True, help="Path to reviews CSV.")
    parser.add_argument("--output_dir", required=True, help="Directory to store results.")
    args = parser.parse_args()

    recipes_df       = load_preprocessed_recipes()
    clean_recipes_df = recipes_df.dropna()
    reviews_df       = pd.read_csv(args.dataset)

    main(reviews_df, clean_recipes_df, Path(args.output_dir))