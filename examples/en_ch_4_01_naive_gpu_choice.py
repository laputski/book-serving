"""The naive choice: the card with the most operations per second wins."""
CARDS = {                        # trillion FP8 operations/s from the product page, memory GB/s, W
    "MI350P": (4_600, 4_000, 600),
    "H200 NVL": (3_341, 4_800, 600),
    "RTX PRO 6000 SE": (2_000, 1_597, 600),
    "L40S": (1_466, 864, 350),
    "RTX PRO 4500 SE": (811, 800, 165),
    "L4": (485, 300, 72),
}
STEP_GB = 8.68                   # a decode step reads the weights and the cache of one Helix request

if __name__ == "__main__":
    ranking = sorted(CARDS, key=lambda name: CARDS[name][0], reverse=True)
    print("order by operations:", " > ".join(ranking))
    for name in ranking:
        rate, gb_per_s, watts = CARDS[name]
        print(f"{name}: {rate:,} trillion, {gb_per_s / STEP_GB:.0f} tokens/s for one reader, {watts} W")
    by_reader = sorted(CARDS, key=lambda name: CARDS[name][1], reverse=True)
    print("order by speed of the answer:", " > ".join(by_reader))
    a, b = CARDS["L40S"], CARDS["RTX PRO 4500 SE"]
    print(f"L40S against RTX PRO 4500 SE: operations x{a[0] / b[0]:.1f}, memory +{a[1] / b[1] - 1:.0%}, power x{a[2] / b[2]:.1f}")
    assert ranking[0] == "MI350P" and by_reader[0] == "H200 NVL"
