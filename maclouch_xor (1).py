#outputs true (1) only when exactly one of the inputs is true (1).
import json
import os

DATA_FILE = "fitness_dataset.json"

# ---------------- Load or Initialize Dataset ---------------- #
if os.path.exists(DATA_FILE):
    with open(DATA_FILE, "r") as f:
        dataset = json.load(f)
else:
    dataset = {
        "institutions": [
            {"name":"Royal Fitness Unisex", "type":"gym", "location":"sindhudurg", "tags":["cardio","crossfit"]},
            {"name":"SRK's Muscle & Fitness Center", "type":"gym", "location":"sindhudurg", "tags":["strength","bodybuilding"]},
            {"name":"Yash Fitness Studio", "type":"gym", "location":"sindhudurg", "tags":["crossfit","abs"]},
            {"name":"The Fitness Bar", "type":"gym", "location":"sindhudurg", "tags":["cardio","zumba"]},
            {"name":"The Power House Hardcore Gym", "type":"gym", "location":"sindhudurg", "tags":["strength","personal training"]},
        ],
        "locations": ["sindhudurg","kudal","kanakavli","devgad","malvan"]
    }

SUBCITY_TO_DISTRICT = {
    "kudal": "sindhudurg",
    "kanakavli": "sindhudurg",
    "devgad": "sindhudurg",
    "malvan": "sindhudurg"
}

def extract_keywords(user_input):
    words = user_input.lower().split()
    words = [SUBCITY_TO_DISTRICT.get(w, w) for w in words]
    return words

def mcp_xor(x1, x2, x3):
    h1 = x1 and not (x2 or x3)
    h2 = x2 and not (x1 or x3)
    h3 = x3 and not (x1 or x2)

    # Output 
    y = h1 or h2 or h3
    return int(y)


def score_institution(inst, words, user_bias):
    # Binary inputs
    x_type = 1 if inst["type"].lower() in words else 0
    x_loc = 1 if inst["location"].lower() in words else 0
    x_bias = 1 if user_bias and user_bias.lower() in inst["tags"] else 0

    # XOR neuron output
    xor_output = mcp_xor(x_type, x_loc, x_bias)
    return xor_output


def suggest_institutions(user_input, user_bias=None):
    words = extract_keywords(user_input)
    results = []

    for inst in dataset["institutions"]:
        score = score_institution(inst, words, user_bias)
        if score == 1:
            results.append(inst["name"])

    return results


if __name__ == "__main__":
    print("=== Fitness Finder using MCP XOR Logic ===")
    print("Example: 'best gym in sindhudurg'")

    user_input = input("Enter your query: ")
    user_bias = input("Enter preference (optional, e.g. cardio): ").strip()

    if not user_bias:
        user_bias = None

    suggestions = suggest_institutions(user_input, user_bias)

    print("\nResults:")
    if suggestions:
        for i, name in enumerate(suggestions, 1):
            print(f"{i}. {name}")
    else:
        print("No institution satisfies XOR condition.")
