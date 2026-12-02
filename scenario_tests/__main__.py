"""Запуск живых сценариев: python -m scenario_tests [номера].

Обычный pytest эти функции не собирает: здесь есть вызовы модели и поиска.
"""

import sys
import time
from datetime import datetime

from backend import forecast
from backend.paths import REPO

from . import harness
from .cases import SCENARIOS
from .harness import Skip, isolate_forecast_state, number_of, open_log, pick_llm


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["-h"], ["--help"]):
        print("Прогон сценариев: ./scripts/test_scenarios.sh [номера]")
        print("Без номеров запускаются все. Пример: ./scripts/test_scenarios.sh 1 14")
        return 0
    if args == ["--list"]:
        for fn in SCENARIOS:
            print(f"{number_of(fn):>2}. {title_of(fn)}")
        return 0
    chosen = select(args)
    folder = isolate_forecast_state()
    llm = pick_llm()
    path = REPO / "scenario_runs" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    logger = open_log(path)
    logger.info("Модель: %s (%s)", llm.label, llm.model)
    logger.info("Список моделей пишется во временный файл: %s", folder)
    logger.info("Лог: %s", path)
    counts = {"pass": 0, "fail": 0, "skip": 0}
    failed: list[str] = []
    skipped: list[str] = []
    for fn in chosen:
        outcome = run_one(fn, llm, logger)
        counts[outcome] += 1
        label = f"{number_of(fn)}. {title_of(fn)}"
        if outcome == "fail":
            failed.append(label)
        elif outcome == "skip":
            skipped.append(label)
    logger.info("———")
    logger.info(
        "Итог: прошло %s, не прошло %s, пропущено %s",
        counts["pass"],
        counts["fail"],
        counts["skip"],
    )
    if failed:
        logger.info("Не прошли: %s", "; ".join(failed))
    if skipped:
        logger.info("Пропущены: %s", "; ".join(skipped))
    logger.info("Лог: %s", path)
    return 1 if counts["fail"] else 0


def select(args: list[str]) -> list:
    if not args:
        return list(SCENARIOS)
    numbers = []
    for token in args:
        if not token.isdigit():
            raise SystemExit("Нужны номера сценариев, например: ./scripts/test_scenarios.sh 1 14")
        numbers.append(int(token))
    by_number = {number_of(fn): fn for fn in SCENARIOS}
    missing = [str(number) for number in numbers if number not in by_number]
    if missing:
        raise SystemExit("Нет сценария: " + ", ".join(missing))
    return [by_number[number] for number in numbers]


def run_one(fn, llm, logger) -> str:
    if not harness.isolated:
        raise RuntimeError("Список моделей не отведён во временный файл.")
    # Чужой сценарий мог оставить загруженные карточки. Каждый вопрос начинает с пустого списка.
    forecast.write_state({"loaded": []})
    logger.info("———")
    logger.info("Сценарий %s. %s", number_of(fn), title_of(fn))
    report = harness.Report(llm, logger)
    started = time.perf_counter()
    try:
        fn(report)
    except Skip as exc:
        logger.info("Итог: ПРОПУЩЕН — %s", exc)
        return "skip"
    except Exception:
        logger.exception("Сценарий упал с исключением")
        logger.info("Итог: НЕ ПРОШЁЛ")
        return "fail"
    elapsed = time.perf_counter() - started
    if report.passed():
        logger.info("Итог: ПРОШЁЛ за %.0f с", elapsed)
        return "pass"
    logger.info("Итог: НЕ ПРОШЁЛ за %.0f с", elapsed)
    return "fail"


def title_of(fn) -> str:
    doc = (fn.__doc__ or "").strip()
    if not doc:
        raise RuntimeError(f"У {fn.__name__} нет названия в описании.")
    return doc.splitlines()[0]


if __name__ == "__main__":
    raise SystemExit(main())
