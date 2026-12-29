CARD, SERVER = 4_367, 14_404                    # долларов, цены из таблицы
WORKING, SPARE, SLOTS, YEARS = 5, 1, 4, 4       # карты, запасная карта, мест в сервере, срок амортизации
CARD_WATTS, HOST_WATTS, SUPPLY = 72, 300, 0.9   # карта, остальной сервер, КПД блока питания
PUE, EURO = 1.52, 1.0677                        # накладные расходы площадки, долларов за евро
KWH, STAFF_HOUR = 0.18 * EURO, 48.2 * EURO      # долларов
RACK_UNIT, UNITS = 100, 2                       # долларов в месяц за место в стойке, мест на сервер
MAINTENANCE = 0.05                              # доля цены покупки в год
STAFF_BASE, STAFF_PER_SERVER = 36, 2            # часов в месяц
INPUT, OUTPUT, DOCUMENTS = 1_500, 120, 159_840  # токены документа и ответа, документов в сутки
STEP, PER_SEQUENCE, PREFILL, PLACES = 0.0273, 0.00165, 0.0613 * INPUT / 1000, 10    # глава 6


def yearly_cost(working: int, spare: int) -> dict[str, float]:
    servers = -(-(working + spare) // SLOTS)
    watts = (servers * HOST_WATTS + (working + spare) * CARD_WATTS) / SUPPLY
    energy = watts / 1000 * 8760 * KWH
    return {
        "карты": working * CARD / YEARS,
        "запасная карта": spare * CARD / YEARS,
        "серверы": servers * SERVER / YEARS,
        "ремонт": MAINTENANCE * ((working + spare) * CARD + servers * SERVER),
        "место в стойке": 12 * RACK_UNIT * UNITS * servers,
        "электричество": energy,
        "охлаждение и потери": energy * (PUE - 1),
        "люди": 12 * STAFF_HOUR * (STAFF_BASE + STAFF_PER_SERVER * servers),
    }


if __name__ == "__main__":
    parts, documents = yearly_cost(WORKING, SPARE), 365 * DOCUMENTS
    total = sum(parts.values())
    for name, dollars in parts.items():
        print(f"{name}: ${dollars:,.0f}, {dollars / total:.0%}, {100 * dollars / documents:.4f} цента")
    document = total / documents
    print(f"всего: ${total:,.0f}, {100 * document:.3f} цента за документ, {document / 0.02:.1%} потолка")
    prefill, decode = PREFILL, OUTPUT * (STEP + PER_SEQUENCE * PLACES) / PLACES
    on_input = prefill / (prefill + decode)
    print(f"время карты на документ: {prefill:.3f} + {decode:.3f} с, вход {on_input:.0%}, ответ {1 - on_input:.0%}")
    used = documents * (prefill + decode) / ((WORKING + SPARE) * 365 * 86400)
    print(f"загрузка {used:.0%}: работа {100 * document * used:.3f}, простой {100 * document * (1 - used):.3f} цента")
    token = document * on_input / INPUT * 1e6, document * (1 - on_input) / OUTPUT * 1e6
    print(f"за миллион токенов: вход ${token[0]:.3f}, ответ ${token[1]:.2f}, "
          f"вместе ${document / (INPUT + OUTPUT) * 1e6:.2f}, отношение {token[1] / token[0]:.0f}")
    watts = (parts["электричество"] + parts["охлаждение и потери"]) / KWH / 8.76
    print(f"мощность {watts:,.0f} Вт, {watts * 24 / DOCUMENTS:.2f} Вт·ч на документ")
    print(f"потолок в сутки: ${0.02 * DOCUMENTS:,.0f}, в год: ${0.02 * documents:,.0f}")
    minute = 100 * 30.6 * EURO / 60             # центов за минуту работы сотрудника склада
    print(f"минута проверки: {minute:.0f} центов, остатка хватит на "
          f"{(2 - 100 * document) / minute:.1%} документов")
    assert document < 0.02 and WORKING * PLACES / (PLACES * (prefill + decode)) > 6.6
