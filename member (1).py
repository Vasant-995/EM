import numpy as np

# ---------------- Dataset ---------------- #
dataset = {
    "institutions": [
        {"name": "Royal Fitness Unisex", "type": "gym", "location": "sindhudurg", "tags": ["cardio", "crossfit"]},
        {"name": "SRK's Muscle & Fitness Center", "type": "gym", "location": "kudal", "tags": ["strength"]},
        {"name": "Yash Fitness Studio", "type": "gym", "location": "kudal", "tags": ["crossfit"]},
        {"name": "The Fitness Bar", "type": "gym", "location": "malvan", "tags": ["cardio"]},
        {"name": "Herbalife Nutrition Club", "type": "fitness centre", "location": "sindhudurg", "tags": ["nutrition"]}
    ],
    "locations": ["sindhudurg", "kudal", "malvan"]
}

def extract_keywords(text):
    return text.lower().split()

def score_institution(inst, keywords, user_bias):
    # Logical neurons (IS / IS NOT / IN / NOT IN)
    x_type = 1 if inst["type"] == "gym" and "gym" in keywords else 0
    x_loc = 1 if inst["location"] in keywords else 0
    x_bias = 1 if user_bias and user_bias in inst["tags"] else 0

    print(
        f"{inst['name']} → "
        f"type={'IS' if x_type else 'IS NOT'} gym, "
        f"location={'IN' if x_loc else 'NOT IN'} query, "
        f"preference={'IN' if x_bias else 'NOT IN'}"
    )

    # Simple NN computation
    matched = x_type + x_loc + x_bias
    total_words = len(keywords)

    weight = matched / total_words if total_words else 0
    z = matched * weight
    score = 1 / (1 + np.exp(-z))

    return score

def suggest(user_input, user_bias):
    keywords = extract_keywords(user_input)

    scores = []
    print("\n[Evaluating Gyms]\n")
    for inst in dataset["institutions"]:
        score = score_institution(inst, keywords, user_bias)
        scores.append((inst["name"], score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:2]

if __name__ == "__main__":
    print("Welcome to Fitness Finder")
    print("Example input: 'gym in kudal cardio'\n")

    user_input = input("Enter your query: ")
    user_bias = input("Enter preference (optional): ").strip().lower()
    if not user_bias:
        user_bias = None

    top_results = suggest(user_input, user_bias)

    print("\nTop 2 Fitness Suggestions:")
    for i, (name, score) in enumerate(top_results, 1):
        print(f"{i}. {name} (fitness score: {score:.2f})")
