CARD, SERVER = 4_367, 14_404                    # dollars, prices from the table
WORKING, SPARE, SLOTS, YEARS = 5, 1, 4, 4       # cards, spare card, slots per server, years of depreciation
CARD_WATTS, HOST_WATTS, SUPPLY = 72, 300, 0.9   # card, rest of the server, efficiency of the power supply
PUE, EURO = 1.52, 1.0677                        # overhead of the site, dollars per euro
KWH, STAFF_HOUR = 0.18 * EURO, 48.2 * EURO      # dollars
RACK_UNIT, UNITS = 100, 2                       # dollars a month per rack unit, rack units per server
MAINTENANCE = 0.05                              # share of the purchase price a year
STAFF_BASE, STAFF_PER_SERVER = 36, 2            # hours a month
INPUT, OUTPUT, DOCUMENTS = 1_500, 120, 159_840  # tokens of a document and its answer, documents a day
STEP, PER_SEQUENCE, PREFILL, PLACES = 0.0273, 0.00165, 0.0613 * INPUT / 1000, 10    # chapter 6


def yearly_cost(working: int, spare: int) -> dict[str, float]:
    servers = -(-(working + spare) // SLOTS)
    watts = (servers * HOST_WATTS + (working + spare) * CARD_WATTS) / SUPPLY
    energy = watts / 1000 * 8760 * KWH
    return {
        "cards": working * CARD / YEARS,
        "spare card": spare * CARD / YEARS,
        "servers": servers * SERVER / YEARS,
        "maintenance": MAINTENANCE * ((working + spare) * CARD + servers * SERVER),
        "rack space": 12 * RACK_UNIT * UNITS * servers,
        "electricity": energy,
        "cooling and losses": energy * (PUE - 1),
        "people": 12 * STAFF_HOUR * (STAFF_BASE + STAFF_PER_SERVER * servers),
    }


if __name__ == "__main__":
    parts, documents = yearly_cost(WORKING, SPARE), 365 * DOCUMENTS
    total = sum(parts.values())
    for name, dollars in parts.items():
        print(f"{name}: ${dollars:,.0f}, {dollars / total:.0%}, {100 * dollars / documents:.4f} cents")
    document = total / documents
    print(f"total: ${total:,.0f}, {100 * document:.3f} cents per document, {document / 0.02:.1%} of the ceiling")
    prefill, decode = PREFILL, OUTPUT * (STEP + PER_SEQUENCE * PLACES) / PLACES
    on_input = prefill / (prefill + decode)
    print(f"card time per document: {prefill:.3f} + {decode:.3f} s, input {on_input:.0%}, output {1 - on_input:.0%}")
    used = documents * (prefill + decode) / ((WORKING + SPARE) * 365 * 86400)
    print(f"utilisation {used:.0%}: work {100 * document * used:.3f}, idle {100 * document * (1 - used):.3f} cents")
    token = document * on_input / INPUT * 1e6, document * (1 - on_input) / OUTPUT * 1e6
    print(f"per million tokens: input ${token[0]:.3f}, output ${token[1]:.2f}, "
          f"together ${document / (INPUT + OUTPUT) * 1e6:.2f}, ratio {token[1] / token[0]:.0f}")
    watts = (parts["electricity"] + parts["cooling and losses"]) / KWH / 8.76
    print(f"power {watts:,.0f} W, {watts * 24 / DOCUMENTS:.2f} Wh per document")
    print(f"ceiling per day: ${0.02 * DOCUMENTS:,.0f}, a year: ${0.02 * documents:,.0f}")
    minute = 100 * 30.6 * EURO / 60             # cents per minute of a depot clerk
    print(f"a minute of checking: {minute:.0f} cents, the remainder pays for "
          f"{(2 - 100 * document) / minute:.1%} of documents")
    assert document < 0.02 and WORKING * PLACES / (PLACES * (prefill + decode)) > 6.6
