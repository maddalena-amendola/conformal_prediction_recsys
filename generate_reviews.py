import argparse
from datetime import datetime
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, BitsAndBytesConfig, set_seed

# ── Constants ───────────────────────────────────────────────────────────────────────────────

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
set_seed(SEED)

INGREDIENTS_CHARS = 200
DESCRIPTION_CHARS = 300

MODEL_REGISTRY = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen2.5-32B-Instruct",
    "deepseek": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
}

# ── Prompts ───────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are simulating a real user based on their taste profile. \
Given the user's profile and the characteristics of a recipe they have not \
reviewed yet, generate a realistic review that this user would write.

Rules:
- Write in first person, as the user.
- The tone, sentiment, and content must be consistent with the user's profile.
- The review should be between 2 and 5 sentences.
- Do NOT include a star rating — only the text of the review.
- Do NOT add any preamble, explanation, or metadata outside the review text.
- Output ONLY the review text.\
"""


def build_review_prompt(profile: dict, recipe: pd.Series) -> str:
    """Compose the user turn from a profile dict and a recipe row."""
    ingredients = str(recipe.get("ingredients", "N/A"))[:INGREDIENTS_CHARS]
    description = str(recipe.get("description", "N/A"))[:DESCRIPTION_CHARS]
    lines = [
        "### User Profile",
        json.dumps(profile, indent=2),
        "",
        "### Recipe to Review",
        f"Title       : {recipe.get('title', 'N/A')}",
        f"Description : {description}",
        f"Tags        : {recipe.get('tags', 'N/A')}",
        f"Ingredients : {ingredients}",
        f"Calories    : {recipe.get('calories [cal]', 'N/A')} kcal",
        (
            f"Protein     : {recipe.get('protein [g]', 'N/A')}g  |  "
            f"Fat: {recipe.get('totalFat [g]', 'N/A')}g  |  "
            f"Carbs: {recipe.get('totalCarbohydrate [g]', 'N/A')}g"
        ),
        (
            f"Nutri-score : {recipe.get('nutri_score', 'N/A')}  |  "
            f"Healthiness : {recipe.get('who_score', 'N/A')}"
        ),
        "",
        "Generate the review this user would write for the recipe above.",
    ]
    return "\n".join(lines)


# ── Data helpers ──────────────────────────────────────────────────────────────────────────────


def load_recipes(recipes_csv: Path) -> pd.DataFrame:
    """Load recipe metadata indexed by new_recipe_id.

    Expects a CSV with a 'new_recipe_id' column (e.g. pp_recipes.csv).
    The clean_recipes_df.csv saved by the preprocessing notebook is NOT suitable
    because it was saved without its index (new_recipe_id).
    """
    df = pd.read_csv(recipes_csv, low_memory=False)
    if "new_recipe_id" not in df.columns:
        raise ValueError(
            f"'new_recipe_id' column not found in {recipes_csv}.\n"
            "Pass the original pp_recipes.csv via --recipes_csv."
        )
    df["new_recipe_id"] = df["new_recipe_id"].astype(int)
    df = df.set_index("new_recipe_id")
    print(f"Recipes loaded: {len(df):,}")
    return df


def load_profiles(profiles_path: Path) -> dict:
    """Return {str(user_id): profile_dict} for all successfully parsed profiles."""
    profiles: dict = {}
    with open(profiles_path, "r") as f:
        for line in f:
            record = json.loads(line)
            uid = str(record["user_id"])
            if not record.get("profile", {}).get("parse_error"):
                profiles[uid] = record["profile"]
    print(f"Loaded {len(profiles):,} valid profiles from {profiles_path}")
    return profiles


def gather_processed_pairs(output_path: Path) -> set:
    """Return the set of (str user_id, int recipe_id) already written."""
    done: set = set()
    if output_path.exists():
        with open(output_path, "r") as f:
            for line in f:
                r = json.loads(line)
                done.add((str(r["user_id"]), int(r["recipe_id"])))
        print(f"Resuming — {len(done):,} pairs already processed")
    return done


def save_results(records: list, output_path: Path) -> None:
    with open(output_path, "a") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def strip_thinking(text: str) -> str:
    """Remove DeepSeek-R1 <think>…</think> chain-of-thought blocks."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ── Main ────────────────────────────────────────────────────────────────────────────────


def main(args: argparse.Namespace) -> None:
    # Restrict CUDA device visibility before any GPU is initialised.
    # This re-indexes the requested GPU(s) starting from cuda:0, which is
    # required for bitsandbytes: it doesn't work with device_map="cuda:N" when
    # N > 0 because input tensors default to cuda:0 and cause a device mismatch.
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    dataset_dir = Path("data") / args.dataset
    suffix = "_threshold" if args.data_type == "threshold" else ""
    split_file = dataset_dir / f"{args.split}{suffix}_df.csv"

    # Load split data (user × recipe pairs)
    split_df = pd.read_csv(split_file)
    split_df["new_recipe_id"] = split_df["new_recipe_id"].astype(int)
    split_df["new_member_id"] = split_df["new_member_id"].astype(str)
    print(f"Split rows loaded: {len(split_df):,}")

    # Load recipe metadata
    recipes_df = load_recipes(Path(args.recipes_csv))

    # Load user profiles (use threshold profiles when data_type == threshold)
    profile_filename = (
        "users_profiles_history_threshold.jsonl"
        if args.data_type == "threshold"
        else "users_profiles_history_nofilter.jsonl"
    )
    profiles = load_profiles(Path("profiles") / profile_filename)

    # Keep only rows with a known profile and known recipe metadata
    split_df = split_df[
        split_df["new_member_id"].isin(profiles)
        & split_df["new_recipe_id"].isin(recipes_df.index)
    ]
    print(f"Rows after filtering (profile + recipe match): {len(split_df):,}")

    # Output path
    output_dir = Path(args.output_dir) / args.model / args.data_type
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.split}_reviews.jsonl"

    # Checkpointing: skip already-generated pairs
    done_pairs = gather_processed_pairs(output_path)
    rows_to_process = split_df[
        ~split_df.apply(
            lambda r: (str(r["new_member_id"]), int(r["new_recipe_id"])) in done_pairs,
            axis=1,
        )
    ].to_dict("records")
    print(f"Pairs to generate: {len(rows_to_process):,}")

    if not rows_to_process:
        print("Nothing to do.")
        return

    # Load model
    model_id = MODEL_REGISTRY[args.model]
    # device_map="auto" is required for multi-GPU and also preferred for int8.
    # For single-GPU bfloat16 we pin to the explicit device to avoid overhead.
    # Always use "auto" — CUDA_VISIBLE_DEVICES already pins the right physical GPU(s).
    device_map = "auto"
    print(f"Loading {model_id} (CUDA_VISIBLE_DEVICES={args.gpu}, device_map='auto', int8={args.load_in_8bit}) ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model_kwargs: dict = {}
    if args.load_in_8bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        model_kwargs["torch_dtype"] = torch.bfloat16
    pipe = pipeline(
        "text-generation",
        model=model_id,
        tokenizer=tokenizer,
        model_kwargs=model_kwargs,
        device_map=device_map,
    )

    # Generation loop
    buffer: list = []
    for i, row in enumerate(tqdm(rows_to_process, desc=f"{datetime.now().strftime('%H:%M:%S')} - Generating reviews")):
        user_id = str(row["new_member_id"])
        recipe_id = int(row["new_recipe_id"])
        profile = profiles[user_id]
        recipe = recipes_df.loc[recipe_id]

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_review_prompt(profile, recipe)},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if args.model == "deepseek":
            # Pre-fill an empty <think> block so the model skips chain-of-thought
            # reasoning and jumps straight to the answer. Without this, DeepSeek-R1
            # generates hundreds of thinking tokens before each review (~1 min/sample).
            prompt_text += "<think>\n\n</think>\n\n"

        output = pipe(
            prompt_text,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            return_full_text=False,
            repetition_penalty=1.1,
        )

        generated = output[0]["generated_text"].strip()
        if args.model == "deepseek":
            generated = strip_thinking(generated)

        buffer.append(
            {
                "user_id": user_id,
                "recipe_id": recipe_id,
                "true_rating": float(row.get("rating", float("nan"))),
                "generated_review": generated,
                "model": model_id,
                "split": args.split,
                "data_type": args.data_type,
            }
        )

        if (i + 1) % 50 == 0:
            save_results(buffer, output_path)
            tqdm.write(f"Checkpoint: saved {i + 1} reviews")
            buffer = []

    save_results(buffer, output_path)
    print(f"\nDone. Output written to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate synthetic recipe reviews with LLMs, conditioned on user profiles."
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset folder name under data/ (e.g. hummus).",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["cal", "test"],
        help="Which split to generate reviews for.",
    )
    parser.add_argument(
        "--data_type",
        required=True,
        choices=["nofilter", "threshold"],
        help="Data variant (determines split file suffix and profile file used).",
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model shortname: llama | qwen | deepseek.",
    )
    parser.add_argument(
        "--recipes_csv",
        default="../PhaseAPI/raw_hummus/pp_recipes.csv",
        help=(
            "Path to a recipe CSV that contains a 'new_recipe_id' column. "
            "Defaults to ../PhaseAPI/raw_hummus/pp_recipes.csv."
        ),
    )
    parser.add_argument(
        "--output_dir",
        default="reviews",
        help="Root output directory. Outputs are stored as "
        "<output_dir>/<model>/<data_type>/<split>_reviews.jsonl.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=500,
        help="Maximum tokens for the generated review.",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="0",
        help="GPU ID(s) to use. Pass '0,1' to spread across two GPUs (bfloat16 32B). "
        "Single '0' is sufficient when --load_in_8bit is set.",
    )
    parser.add_argument(
        "--load_in_8bit",
        action="store_true",
        help="Load the model in 8-bit (int8) precision via bitsandbytes. "
        "Cuts VRAM to ~32 GB for 32B models, allowing single-GPU inference.",
    )
    args = parser.parse_args()
    main(args)
