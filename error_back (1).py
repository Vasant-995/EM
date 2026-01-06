import json
import os
import numpy as np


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

learning_rate = 0.1
gym_preference = {}
previous_choices = []

# Start weights
weights = {"type": None, "location": None, "bias": None}

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def extract_keywords(user_input):
    words = user_input.lower().split()
    return [SUBCITY_TO_DISTRICT.get(w, w) for w in words]

def score_institution(inst, keywords, user_bias):
    x_type = 1 if inst["type"] in keywords else 0
    x_loc = 1 if inst["location"] in keywords else 0
    x_bias = 1 if user_bias and user_bias in inst["tags"] else 0

    matched = x_type + x_loc + x_bias
    total_words = max(len(keywords), 1)  
    if weights["type"] is None:
        w = matched / total_words
        weights["type"] = w
        weights["location"] = w
        weights["bias"] = w

    z = x_type * weights["type"] + x_loc * weights["location"] + x_bias * weights["bias"]
    boost = gym_preference.get(inst["name"], 0)
    score = sigmoid(z + boost)

    return score, [x_type, x_loc, x_bias]

def suggest(user_input, user_bias):
    keywords = extract_keywords(user_input)
    results = []
    for inst in dataset["institutions"]:
        score, x = score_institution(inst, keywords, user_bias)
        results.append((inst, score, x))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:2], results

def backpropagate(x, predicted):
    target = 1.0
    error = target - predicted
    weights["type"]     += learning_rate * error * x[0]
    weights["location"] += learning_rate * error * x[1]
    weights["bias"]     += learning_rate * error * x[2]



print("Welcome to Fitness Finder! (Backpropagation)")

while True:
    user_input = input("\nYour input (or 'exit'): ").strip()
    if user_input.lower() == "exit":
        break

    user_bias = input("Any preference (optional, e.g. cardio): ").strip().lower() or None

    top2, all_results = suggest(user_input, user_bias)

    print("\n[Calculating Recommendations...]")
    for inst, score, x in top2:
        print(f"{inst['name']} (score: {score:.2f}) | x={x}")

    choice = input("\nWhich gym did you actually like? (exact name / skip): ").strip()

    if choice:
        for inst, score, x in all_results:
            if inst["name"].lower() == choice.lower():
                backpropagate(x, score)
                gym_preference[inst["name"]] = gym_preference.get(inst["name"], 0) + 0.4
                improved_score, _ = score_institution(inst, extract_keywords(user_input), user_bias)
                previous_choices.append({
                    "gym": inst["name"],
                    "previous": score,
                    "improved": improved_score
                })
                break

    print("\n[Updated Weights]")
    for k, v in weights.items():
        print(f"{k}: {v:.2f}")

    if previous_choices:
        print("\nYour Previous Preferences:")
        for i, p in enumerate(previous_choices, 1):
            print(f"{i}. {p['gym']} | Previous Score: {p['previous']:.2f} → {p['improved']:.2f}")

    print("-"*50)
