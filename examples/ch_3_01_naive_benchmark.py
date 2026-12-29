"""Наивное испытание: запрос уходит после ответа на предыдущий, итог выражен средним."""
# Миллисекунды: ответ занимает 100, с 10-й по 15-ю секунду сервер стоит.
SERVICE, STOP, RESUME = 100, 10_000, 15_000


def finish(start: int) -> int:
    return (RESUME if STOP <= start < RESUME else start) + SERVICE


def test(requests: int, interval: int = 0) -> list[int]:
    """Задержки. При interval = 0 цикл закрытый, иначе запросы уходят по расписанию."""
    free, latency = 0, []
    for n in range(requests):
        sent = n * interval if interval else free
        free = finish(max(sent, free))
        latency.append(free - sent)
    return latency


if __name__ == "__main__":
    closed, scheduled = test(200), test(200, interval=200)
    for name, sample in (("закрытый цикл", closed), ("расписание", scheduled)):
        delayed = sum(x > SERVICE for x in sample)
        print(f"{name}: среднее = {sum(sample) / 200:.1f} мс, p99 = {sorted(sample)[197]} мс, "
              f"ждали {delayed} из 200, доля {delayed / 2:g} %")
    print(f"самый долгий запрос: {max(closed)} мс и {max(scheduled)} мс")
    cleared = max(n * 200 + x for n, x in enumerate(scheduled) if x > SERVICE)
    print(f"остановка с {STOP / 1000:g} по {RESUME / 1000:g} с, очередь исчезает на {cleared / 1000:g} с")
    assert sum(scheduled) > 5 * sum(closed)       # сервер тот же, различается отправка
