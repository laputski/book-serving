HOUR = 1.0064                                   # dollars per hour of a machine with one L4
INPUT, OUTPUT = 1_500, 120                      # tokens in a document and in its answer
STEP, PER_SEQUENCE, PREFILL = 0.0273, 0.00165, 0.0613 * INPUT / 1000    # seconds, chapter 6
DOCUMENTS, REPLICA_HOURS = 159_840, 72.5        # a day, chapter 13


def seconds(places: int) -> float:
    return OUTPUT * (STEP + PER_SEQUENCE * places) + places * PREFILL


if __name__ == "__main__":
    peak = 24 / seconds(24)                     # as many documents as the card has memory for
    naive = 100 * HOUR / 3600 / peak
    print(f"peak: {peak:.2f} documents/s, {peak * (INPUT + OUTPUT):,.0f} tokens/s")
    print(f"naive: ${HOUR / 3600 / peak / (INPUT + OUTPUT) * 1e6:.3f} per million tokens, "
          f"{naive:.3f} cents per document")
    allowed = 10 / seconds(10)
    share = DOCUMENTS / REPLICA_HOURS / 3600 / allowed
    real = 100 * HOUR * REPLICA_HOURS / DOCUMENTS
    print(f"time per document: {seconds(24):.1f} s, {seconds(10):.1f} s")
    print(f"limit of 8 s: {peak / allowed:.2f} times, utilisation {share:.0%}: "
          f"{1 / share:.2f} times")
    print(f"in fact: {real:.3f} cents per document, more by a factor of {real / naive:.1f}")
    assert abs(real / naive - peak / allowed / share) < 1e-9 and seconds(24) > 8 > seconds(10)
