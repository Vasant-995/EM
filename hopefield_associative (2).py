import json
import os
import numpy as np

HOPFIELD_FILE = "hopfield_memory.json"

dataset = {
    "institutions": [
        {"name":"Royal Fitness Unisex", "type":"gym", "location":"dodamarg", "tags":["cardio","crossfit"]},
        {"name":"SRK's Muscle & Fitness Center", "type":"gym", "location":"kudal", "tags":["strength","bodybuilding"]},
        {"name":"Yash Fitness Studio", "type":"gym", "location":"kudal", "tags":["crossfit","abs"]},
        {"name":"The Fitness Bar", "type":"gym", "location":"malvan", "tags":["cardio","zumba"]},
        {"name":"The Power House Hardcore Gym", "type":"gym", "location":"malvan", "tags":["strength","personal training"]},
        {"name":"Nirvana Gym", "type":"gym", "location":"dodamarg", "tags":["unisex","strength"]},
        {"name":"Empire Gym & Fitness", "type":"gym", "location":"kanakavali", "tags":["personal training","flexibility"]},
        {"name":"Sarvanje Fitness Gym", "type":"gym", "location":"devgad", "tags":["strength","endurance"]},
        {"name":"Gear Up Fitness Center", "type":"gym", "location":"vengurle", "tags":["cardio","strength"]},
        {"name":"Herbalife Nutrition Club", "type":"fitness centre", "location":"sindhudurg", "tags":["nutrition","wellness"]},
        {"name":"Lads Stay Fit Unisex Gym", "type":"gym", "location":"vengurle", "tags":["cardio","abs"]},
        {"name":"Sachin Gymnasium", "type":"gym", "location":"sindhudurg", "tags":["strength","weight loss"]},
        {"name":"Dream Fitness by Sharad", "type":"gym", "location":"sindhudurg", "tags":["aerobics","zumba"]},
        {"name":"SR Fitness", "type":"gym", "location":"kudal", "tags":["strength","personal training"]},
        {"name":"5 Factor Gym", "type":"gym", "location":"kanakavali", "tags":["strength","endurance"]}
    ]
}

weights = {"type": None, "location": None, "bias": None}  
learning_rate = 0.1
gym_preference = {}
previous_choices = []

# -------------------- Hopfield Functions --------------------
def load_hopfield():
    if os.path.exists(HOPFIELD_FILE):
        with open(HOPFIELD_FILE, "r") as f:
            data = json.load(f)
            if isinstance(data, list):
                return [np.array(p) for p in data]
    return []

def save_hopfield(patterns):
    with open(HOPFIELD_FILE, "w") as f:
        json.dump([p.tolist() for p in patterns], f, indent=2)

hopfield_patterns = load_hopfield()

def store_pattern(pattern):
    pattern = np.array(pattern)
    for p in hopfield_patterns:
        if np.array_equal(p, pattern):
            return
    hopfield_patterns.append(pattern)
    save_hopfield(hopfield_patterns)

def hopfield_recall(x):
    if not hopfield_patterns:
        return x
    similarities = [np.dot(x, p) for p in hopfield_patterns]
    return hopfield_patterns[np.argmax(similarities)]

# -------------------- Utility Functions --------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def extract_keywords(user_input):
    filler_words = {"in", "the", "a", "of"}
    words = [w for w in user_input.lower().split() if w not in filler_words]
    return words

def initialize_weights(keywords, x_type, x_loc, x_bias):
    matched = x_type + x_loc + x_bias
    total_words = max(len(keywords), 1)
    w = matched / total_words
    if weights["type"] is None:
        weights["type"] = w
        weights["location"] = w
        weights["bias"] = w

# -------------------- Scoring Function --------------------
def score_institution(inst, keywords, user_bias):
    x_type = 1 if inst["type"].lower() in keywords else 0
    x_loc  = 1 if inst["location"].lower() in keywords else 0
    x_bias = 1 if user_bias and user_bias in inst["tags"] else 0

    initialize_weights(keywords, x_type, x_loc, x_bias)

    x = np.array([x_type, x_loc, x_bias])
    # Hopfield recall only if there is at least one positive match
    if (x_type + x_loc + x_bias) > 0 and hopfield_patterns:
        x = hopfield_recall(x).tolist()
    else:
        x = x.tolist()  # keep zeros if no match

    z = x[0]*weights["type"] + x[1]*weights["location"] + x[2]*weights["bias"]
    boost = gym_preference.get(inst["name"], 0)
    score = sigmoid(z + boost)

    return score, x

# -------------------- Suggestion Function --------------------
def suggest(user_input, user_bias):
    keywords = extract_keywords(user_input)
    results = []
    for inst in dataset["institutions"]:
        score, x = score_institution(inst, keywords, user_bias)
        results.append((inst, score, x))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:2], results

# -------------------- Backpropagation --------------------
def backpropagate(x, predicted):
    target = 1.0
    error = target - predicted
    weights["type"]     += learning_rate * error * x[0]
    weights["location"] += learning_rate * error * x[1]
    weights["bias"]     += learning_rate * error * x[2]

# -------------------- Main Loop --------------------
print("Welcome to Fitness Finder! (Hopfield)")

while True:
    user_input = input("\nYour input (or 'exit'): ").strip()
    if user_input.lower() == "exit":
        break

    user_bias = input("Any preference (optional, e.g. cardio): ").strip().lower() or None

    top2, all_results = suggest(user_input, user_bias)

    print("\n[Top 2 Recommendations]")
    for inst, score, x in top2:
        print(f"{inst['name']} (score: {score:.2f}) | x={x}")

    choice = input("\nWhich gym did you actually like? (exact name / skip): ").strip()

    if choice:
        selected_gym = None
        for inst, score, x in all_results:
            if inst["name"].lower() == choice.lower():
                selected_gym = inst

                # Show previous score before updating
                previous_score = score

                # Update weights via backpropagation
                backpropagate(x, score)

                # Boost gym preference
                gym_preference[inst["name"]] = gym_preference.get(inst["name"], 0) + 0.4

                # Store pattern in Hopfield memory
                store_pattern(x)

                # Recalculate improved score after updating
                improved_score, _ = score_institution(inst, extract_keywords(user_input), user_bias)

                # Save previous choice and scores
                previous_choices.append({
                    "gym": inst["name"],
                    "previous": previous_score,
                    "improved": improved_score
                })

                break  # stop after finding the choice

    # ---------------- Display Updated Weights & Previous Choices ----------------
    print("\n[Updated Weights]")
    for k, v in weights.items():
        print(f"{k}: {v:.2f}")

    if previous_choices:
        print("\nYour Previous Preferences:")
        for i, p in enumerate(previous_choices, 1):
            print(f"{i}. {p['gym']} | Previous Score: {p['previous']:.2f} → {p['improved']:.2f}")

    print("-"*50)
