DOCUMENTS, HIGHEST = 159_840, 1.62              # документов в сутки, документов/с у реплики, глава 13
HOUR = 1.0064                                   # долларов за час арендованной машины
PEOPLE = 24_702 / 365                           # долларов в сутки, из token_cost.py
OWN_CARDS, OWN_FLEET = 6, (48_940 - 24_702) / 365   # карты и доллары в сутки без людей
CARD_HOUR = 0.072 / 0.9 * 1.52 * 0.18 * 1.0677  # долларов за час питания одной карты
BATCH_PRICE = 0.0162                            # центов за документ в пакетном режиме, раздел 17.4


def used(documents: float, replica_hours: float) -> float:
    return documents / (replica_hours * 3600 * HIGHEST)


def row(name: str, documents: float, replica_hours: float, dollars: float) -> float:
    fleet, everything = (100 * x / documents for x in (dollars, dollars + PEOPLE))
    print(f"{name}: {replica_hours:g} ч, {used(documents, replica_hours):.0%}, {fleet:.3f}, {everything:.3f} цента")
    return everything


if __name__ == "__main__":
    print("вариант: реплико-часы, загрузка, документ без людей, документ с людьми")
    row("аренда, восемь реплик", DOCUMENTS, 192, 192 * HOUR)
    row("аренда, масштабирование", DOCUMENTS, 72.5, 72.5 * HOUR)
    own_hours = 24 * OWN_CARDS
    whole = row("свои карты", DOCUMENTS, own_hours, OWN_FLEET)
    saved = (own_hours - 72.5) * CARD_HOUR
    scaled = row("свои карты, лишние выключены", DOCUMENTS, 72.5, OWN_FLEET - saved)
    assert 0 < whole - scaled < 0.002           # экономится только электричество
    room = 0.8 * own_hours * 3600 * HIGHEST - DOCUMENTS
    row("свои карты и пакетная работа", DOCUMENTS + room, own_hours, OWN_FLEET)
    print(f"пакетных документов {room:,.0f}, в сервисе они стоили бы ${room * BATCH_PRICE / 100:.0f}, "
          f"все свои расходы ${OWN_FLEET + PEOPLE:.0f} в сутки")
    print("загрузка: арендованный час, свои карты с людьми")
    for share in (0.1, 0.2, 0.4, 0.6, 0.8):
        rented = 100 * HOUR / 3600 / HIGHEST / share
        own = 100 * (OWN_FLEET + PEOPLE) / (own_hours * 3600 * HIGHEST * share)
        print(f"{share:.0%}: {rented:.3f}, {own:.3f} цента за документ")
