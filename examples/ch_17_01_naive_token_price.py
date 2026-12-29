HOUR = 1.0064                                   # долларов за час машины с одной L4
INPUT, OUTPUT = 1_500, 120                      # токенов в документе и в ответе
STEP, PER_SEQUENCE, PREFILL = 0.0273, 0.00165, 0.0613 * INPUT / 1000    # секунды, глава 6
DOCUMENTS, REPLICA_HOURS = 159_840, 72.5        # в сутки, глава 13


def seconds(places: int) -> float:
    return OUTPUT * (STEP + PER_SEQUENCE * places) + places * PREFILL


if __name__ == "__main__":
    peak = 24 / seconds(24)                     # столько документов помещается в память карты
    naive = 100 * HOUR / 3600 / peak
    print(f"пик: {peak:.2f} документа/с, {peak * (INPUT + OUTPUT):,.0f} токенов/с")
    print(f"наивно: ${HOUR / 3600 / peak / (INPUT + OUTPUT) * 1e6:.3f} за миллион токенов, "
          f"{naive:.3f} цента за документ")
    allowed = 10 / seconds(10)
    share = DOCUMENTS / REPLICA_HOURS / 3600 / allowed
    real = 100 * HOUR * REPLICA_HOURS / DOCUMENTS
    print(f"время документа: {seconds(24):.1f} с, {seconds(10):.1f} с")
    print(f"предел 8 с: в {peak / allowed:.2f} раза, загрузка {share:.0%}: "
          f"в {1 / share:.2f} раза")
    print(f"на деле: {real:.3f} цента за документ, больше в {real / naive:.1f}")
    assert abs(real / naive - peak / allowed / share) < 1e-9 and seconds(24) > 8 > seconds(10)
