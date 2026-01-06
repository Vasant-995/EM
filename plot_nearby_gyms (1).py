# plot_nearby_gyms.py
import matplotlib.pyplot as plt
from geopy.distance import geodesic

def plot_nearby_gyms(selected_gym_name, all_gyms, top_n=5):
    # Find selected gym
    selected_gym = None
    for gym in all_gyms:
        if gym["name"].lower() == selected_gym_name.lower():
            selected_gym = gym
            break

    if not selected_gym:
        print(f"Selected gym '{selected_gym_name}' not found!")
        return

    selected_coord = (selected_gym["lat"], selected_gym["lon"])

    # Compute distances
    distances = []
    for gym in all_gyms:
        if gym["name"].lower() == selected_gym_name.lower():
            continue
        coord = (gym["lat"], gym["lon"])
        dist = geodesic(selected_coord, coord).km
        distances.append((gym, dist))

    nearest = sorted(distances, key=lambda x: x[1])[:top_n]

    # Use index-based plotting (abstract map)
    x_vals = list(range(top_n + 1))
    y_vals = [0] * (top_n + 1)

    labels = [
        f"{selected_gym['name']} ({selected_gym['location']})"
    ] + [
        f"{gym['name']} ({gym['location']})"
        for gym, _ in nearest
    ]

    plt.figure(figsize=(9, 3))
    plt.plot(x_vals, y_vals, marker="o", linestyle="-")

    for x, label in zip(x_vals, labels):
        plt.text(x, 0.02, label, ha="center", fontsize=9, rotation=20)

    # Remove geographic axes
    plt.xticks([])
    plt.yticks([])
    plt.xlabel("")
    plt.ylabel("")
    plt.title(f"{top_n} Nearby Gyms from Selected Gym")

    plt.box(False)
    plt.show()
