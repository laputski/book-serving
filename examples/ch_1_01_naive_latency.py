"""Наивный расчёт применяет одну среднюю скорость ко всем токенам запроса."""
TOKENS, SECONDS = 3_500, 8.9          # запрос Helix без очереди: 3 200 токенов входа, 300 ответа


def latency(prompt: int, answer: int) -> tuple[float, float]:
    """Время до первого токена и время всего запроса."""
    speed = TOKENS / SECONDS
    return prompt / speed, (prompt + answer) / speed


if __name__ == "__main__":
    print(f"средняя скорость {TOKENS / SECONDS:.0f} токенов/с")
    for prompt, answer in ((3_200, 300), (300, 3_200)):
        first, whole = latency(prompt, answer)
        print(f"вход {prompt}, ответ {answer}: первый токен {first:.1f} с, весь запрос {whole:.1f} с")
    assert latency(3_200, 300)[0] > 2     # ошибочный вывод: карта слишком медленна для Helix
