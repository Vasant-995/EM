import json
import os
import numpy as np

DATA_FILE = "fitness_dataset.json"

# ---------------- Load or Initialize Dataset ---------------- #
if os.path.exists(DATA_FILE):
    with open(DATA_FILE, "r") as f:
        dataset = json.load(f)
else:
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
        ],
        "types": [],
        "locations": ["sindhudurg","kudal","kanakavli","devgad","malvan","vengurle","dodamarg"],
        "biases": []
    }

SUBCITY_TO_DISTRICT = {
    "kudal": "sindhudurg",
    "kanakavli": "sindhudurg",
    "devgad": "sindhudurg",
    "malvan": "sindhudurg",
    "dodamarg": "sindhudurg",
    "vengurle": "sindhudurg",
}
# ---------------- Delta Rule Weights ---------------- #
delta_weights = {
    'type': 1.0,
    'location': 1.0,
    'bias': 1.0
}
learning_rate = 0.05

# ---------------- Keyword Extraction ---------------- #
def extract_keywords(user_input, important_words):
    words = user_input.lower().split()
    words = [SUBCITY_TO_DISTRICT.get(w, w) for w in words]
    found = [word for word in important_words if word.lower() in words]
    total_words = len(words)
    return found, total_words

# ---------------- Score Institution ---------------- #
def score_institution(inst, found_keywords, total_words, user_bias):
    # Input neurons
    x_type = 1 if inst['type'].lower() in [k.lower() for k in found_keywords] else 0
    x_loc = 1 if inst['location'].lower() in [k.lower() for k in found_keywords] else 0
    x_bias = 1 if user_bias and user_bias.lower() in [t.lower() for t in inst.get('tags', [])] else 0

    matched = x_type + x_loc + x_bias

    # Dynamic text-based weight (same as original formula)
    weight = matched / total_words if total_words else 0

    # ---------------- Delta Rule: Use learned weights ---------------- #
    z = x_type * delta_weights['type'] + x_loc * delta_weights['location'] + x_bias * delta_weights['bias']
    score = 1 / (1 + np.exp(-z))  # Sigmoid activation

    # ---------------- Update weights using Delta Rule ---------------- #
    # Desired output = 1 if feature matched, else 0
    d_type = x_type
    d_loc = x_loc
    d_bias = x_bias

    # Update only for matched features
    delta_weights['type'] += learning_rate * (d_type - score) * x_type
    delta_weights['location'] += learning_rate * (d_loc - score) * x_loc
    delta_weights['bias'] += learning_rate * (d_bias - score) * x_bias

    return score, x_type, x_loc, x_bias

# ---------------- Suggest Institutions ---------------- #
def suggest_institutions(user_input, user_bias=None, top_n=2):
    important_words = dataset['types'] + dataset['locations'] + dataset['biases']
    found_keywords, total_words = extract_keywords(user_input, important_words)

    scores = []
    for inst in dataset['institutions']:
        score, x_type, x_loc, x_bias = score_institution(inst, found_keywords, total_words, user_bias)
        scores.append((inst, score, x_type, x_loc, x_bias))

    # Sort by score descending
    scores.sort(key=lambda x: x[1], reverse=True)
    top_scores = scores[:top_n]

    # Prepare display
    display = []
    for inst, score, x_type, x_loc, x_bias in top_scores:
        display.append(f"{inst['name']} (score: {score:.2f}) | x_type={x_type}, x_loc={x_loc}, x_bias={x_bias}")

    return display

# ---------------- Main ---------------- #
if __name__ == "__main__":
    print("Welcome to Fitness Finder! (Delta Rule Learning Active)")
    print("Enter text like: 'the best gym in sindhudurg'")
    
    while True:
        user_input = input("\nYour input (or 'exit' to quit): ")
        if user_input.lower() == 'exit':
            break

        user_bias = input("Any preference (optional, e.g. cardio): ").strip()
        if not user_bias:
            user_bias = None

        print("\n[Calculating Recommendations...]")
        suggestions = suggest_institutions(user_input, user_bias)

        for s in suggestions:
            print(s)

        # Show current delta weights
        print("\n[Delta weights]")
        for k, v in delta_weights.items():
            print(f"{k}: {v:.2f}")
