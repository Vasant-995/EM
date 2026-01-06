import json
import os
import numpy as np
import pandas as pd
from plot_nearby_gyms import plot_nearby_gyms

HOPFIELD_FILE = "hopfield_memory.json"

df = pd.read_excel("gyms.xlsx")

dataset = {"institutions": []}

for _, row in df.iterrows():
    dataset["institutions"].append({
        "name": row["name"],
        "type": row["type"],
        "location": row["location"].lower(),
        "tags": str(row["tags"]).lower().split(";"),
        "lat": float(row["lat"]),
        "lon": float(row["lon"])
    })


weights = {"type": None, "location": None, "bias": None}
learning_rate = 0.1
gym_preference = {}
previous_choices = []


def load_hopfield():
    if os.path.exists(HOPFIELD_FILE):
        with open(HOPFIELD_FILE, "r") as f:
            data = json.load(f)

            # OLD FORMAT: list of patterns
            if isinstance(data, list):
                return [np.array(p) for p in data], {}

            # NEW FORMAT: dict with patterns + input memory
            patterns = [np.array(p) for p in data.get("patterns", [])]
            input_memory = data.get("input_memory", {})
            return patterns, input_memory

    return [], {}

def save_hopfield(patterns, input_memory):
    with open(HOPFIELD_FILE, "w") as f:
        json.dump({
            "patterns": [p.tolist() for p in patterns],
            "input_memory": input_memory
        }, f, indent=2)

hopfield_patterns, input_memory = load_hopfield()

def store_pattern(pattern):
    pattern = np.array(pattern)
    for p in hopfield_patterns:
        if np.array_equal(p, pattern):
            return
    hopfield_patterns.append(pattern)
    save_hopfield(hopfield_patterns, input_memory)

def hopfield_recall(x):
    if not hopfield_patterns:
        return x
    sims = [np.dot(x, p) for p in hopfield_patterns]
    return hopfield_patterns[np.argmax(sims)]


def store_input_association(user_input, resolved_location):
    key = user_input.lower().strip()
    if key not in input_memory:
        input_memory[key] = resolved_location.lower()
        save_hopfield(hopfield_patterns, input_memory)

def recall_location_from_input(user_input):
    ui = user_input.lower()
    for noisy, clean in input_memory.items():
        if noisy in ui:
            return clean
    return None



def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def extract_keywords(user_input):
    filler = {"in", "the", "a", "of", "gym"}
    return [w for w in user_input.lower().split() if w not in filler]

def initialize_weights(keywords, x_type, x_loc, x_bias):
    matched = x_type + x_loc + x_bias
    total = max(len(keywords), 1)
    w = matched / total
    if weights["type"] is None:
        weights["type"] = weights["location"] = weights["bias"] = w

def backpropagate(x, predicted):
    target = 1.0
    error = target - predicted
    weights["type"]     += learning_rate * error * x[0]
    weights["location"] += learning_rate * error * x[1]
    weights["bias"]     += learning_rate * error * x[2]


def score_institution(inst, keywords, user_bias, user_location):
    x_type = 1 if inst["type"] in keywords else 0
    x_loc  = 1 if user_location and inst["location"] == user_location else 0
    x_bias = 1 if user_bias and user_bias in inst["tags"] else 0

    initialize_weights(keywords, x_type, x_loc, x_bias)

    x = np.array([x_type, x_loc, x_bias])
    x = hopfield_recall(x).tolist()

    z = x[0]*weights["type"] + x[1]*weights["location"] + x[2]*weights["bias"]
    boost = gym_preference.get(inst["name"], 0)
    score = sigmoid(z + boost)

    return score, x

#Suggestion
def suggest(user_input, user_bias, top_n=2):
    recalled_location = recall_location_from_input(user_input)
    keywords = extract_keywords(user_input)
    user_location = recalled_location

    if not user_location:
        for k in keywords:
            for inst in dataset["institutions"]:
                if k == inst["location"]:
                    user_location = k
                    break

    results = []

    for inst in dataset["institutions"]:
        score, x = score_institution(inst, keywords, user_bias, user_location)
        results.append((inst, score, x))

    # HARD FILTER: if user typed location, others must not dominate
    if user_location:
        results = [r for r in results if r[0]["location"] == user_location]

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_n], results



print("Welcome to Fitness Finder!(Kohonen)")

while True:
    user_input = input("\nYour input (or 'exit'): ").strip()
    if user_input.lower() == "exit":
        break

    user_bias = input("Any preference (optional, e.g. cardio): ").strip().lower() or None

    top_2, all_results = suggest(user_input, user_bias)

    print("\n[Top 2 Recommendations]")
    for inst, score, x in top_2:
        print(f"{inst['name']} (score: {score:.2f}) | x={x} | Location: {inst['location']}")

    choice = input("\nWhich gym did you actually like? (exact name / skip): ").strip()

    if choice:
        selected_gym = None
        for inst, score, x in all_results:
            if inst["name"].lower() == choice.lower():
                selected_gym = inst
                prev_score = score

                backpropagate(x, score)
                gym_preference[inst["name"]] = gym_preference.get(inst["name"], 0) + 0.4
                store_pattern(x)
                store_input_association(user_input, inst["location"])

                improved, _ = score_institution(
                    inst,
                    extract_keywords(user_input),
                    user_bias,
                    inst["location"]
                )

                previous_choices.append({
                    "gym": inst["name"],
                    "previous": prev_score,
                    "improved": improved
                })
                break

        if selected_gym:
            print(f"\n[Showing 5 nearest gyms from {selected_gym['name']}]")
            plot_nearby_gyms(selected_gym["name"], dataset["institutions"], top_n=5)

    print("\n[Updated Weights]")
    for k, v in weights.items():
        print(f"{k}: {v:.2f}")

    if previous_choices:
        print("\nYour Previous Preferences:")
        for i, p in enumerate(previous_choices, 1):
            print(f"{i}. {p['gym']} | {p['previous']:.2f} → {p['improved']:.2f}")

    print("-" * 50)
