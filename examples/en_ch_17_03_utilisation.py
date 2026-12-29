DOCUMENTS, HIGHEST = 159_840, 1.62              # documents a day, documents/s of a replica, chapter 13
HOUR = 1.0064                                   # dollars per hour of a rented machine
PEOPLE = 24_702 / 365                           # dollars a day, from token_cost.py
OWN_CARDS, OWN_FLEET = 6, (48_940 - 24_702) / 365   # cards and dollars a day without people
CARD_HOUR = 0.072 / 0.9 * 1.52 * 0.18 * 1.0677  # dollars for an hour of power for one card
BATCH_PRICE = 0.0162                            # cents per document in batch mode, Section 17.4


def used(documents: float, replica_hours: float) -> float:
    return documents / (replica_hours * 3600 * HIGHEST)


def row(name: str, documents: float, replica_hours: float, dollars: float) -> float:
    fleet, everything = (100 * x / documents for x in (dollars, dollars + PEOPLE))
    print(f"{name}: {replica_hours:g} h, {used(documents, replica_hours):.0%}, {fleet:.3f}, {everything:.3f} cents")
    return everything


if __name__ == "__main__":
    print("option: replica-hours, utilisation, document without people, document with people")
    row("rented, eight replicas", DOCUMENTS, 192, 192 * HOUR)
    row("rented, scaled", DOCUMENTS, 72.5, 72.5 * HOUR)
    own_hours = 24 * OWN_CARDS
    whole = row("own cards", DOCUMENTS, own_hours, OWN_FLEET)
    saved = (own_hours - 72.5) * CARD_HOUR
    scaled = row("own cards, spare ones off", DOCUMENTS, 72.5, OWN_FLEET - saved)
    assert 0 < whole - scaled < 0.002           # only electricity is saved
    room = 0.8 * own_hours * 3600 * HIGHEST - DOCUMENTS
    row("own cards and batch work", DOCUMENTS + room, own_hours, OWN_FLEET)
    print(f"batch documents {room:,.0f}, a service would charge ${room * BATCH_PRICE / 100:.0f}, "
          f"all own costs ${OWN_FLEET + PEOPLE:.0f} a day")
    print("utilisation: a rented hour, own cards with people")
    for share in (0.1, 0.2, 0.4, 0.6, 0.8):
        rented = 100 * HOUR / 3600 / HIGHEST / share
        own = 100 * (OWN_FLEET + PEOPLE) / (own_hours * 3600 * HIGHEST * share)
        print(f"{share:.0%}: {rented:.3f}, {own:.3f} cents per document")
