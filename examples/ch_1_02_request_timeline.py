"""Шкала времени одного запроса Helix на карте, которая достигает предельных скоростей."""
from dataclasses import dataclass

PREFILL_SPEED = 16_300                # токенов входа в секунду, предел из раздела 1.4
STEP = 0.029                          # секунд на шаг decode для одной последовательности, там же


@dataclass(frozen=True)
class Timeline:
    """Все моменты отсчитаны в секундах от поступления запроса."""
    queue: float
    prefill: float
    answer: int                       # число токенов ответа

    def token(self, number: int) -> float:
        """Когда готов токен ответа с номером 1, 2, …"""
        return self.queue + self.prefill + (number - 1) * STEP


def timeline(prompt: int, answer: int, queue: float = 0.0) -> Timeline:
    return Timeline(queue, prompt / PREFILL_SPEED, answer)


if __name__ == "__main__":
    helix = timeline(prompt=3_200, answer=300, queue=0.150)     # ожидание в очереди задано условно
    first, last = helix.token(1), helix.token(300)
    print(f"очередь {helix.queue * 1000:.0f} мс, prefill {helix.prefill * 1000:.0f} мс, шаг {STEP * 1000:.0f} мс")
    print(f"токен 1 через {first * 1000:.0f} мс, токен 2 через {helix.token(2) * 1000:.0f} мс, токен 300 через {last:.2f} с")
    print(f"decode: шагов {helix.answer - 1}, {last - first:.2f} с, {(last - first) / last:.0%} времени запроса")
    for prompt, answer in ((3_200, 300), (300, 3_200)):
        alone = timeline(prompt, answer)
        print(f"вход {prompt}, ответ {answer}, без очереди: первый токен {alone.token(1) * 1000:.0f} мс, "
              f"весь запрос {alone.token(answer):.1f} с")
    assert first < 2                                             # требование Helix
    assert timeline(300, 3_200).token(3_200) > 10 * timeline(3_200, 300).token(300)
