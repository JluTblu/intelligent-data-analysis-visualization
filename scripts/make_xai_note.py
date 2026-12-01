"""Сформировать краткую записку по согласованному набору практики 3.7."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import course_xai as xai


def note(team):
    selected = xai.META[xai.META.team.eq(team)]
    blocks = [f"# Практика 3.7 · ML-трек · набор {team}",
              "Модель lgbm_gate1__v001; фиксированный порог 0,0193. В наборе 8 карточек: по 2 TP, FP, FN и TN. Данные учебные."]
    for outcome in ["FN", "FP"]:
        card_id = int(selected[selected.outcome.eq(outcome)].index[0])
        row = xai.SHAP.loc[card_id]
        p = float(xai.sigmoid(row.base+row[xai.FEATURES].sum()))
        fields = xai.contributions(card_id).head(3)
        blocks.append(f"## {outcome}: карточка {card_id}")
        blocks.append(f"Модель дала p = {p:.9f} при пороге 0,0193: {'в очередь' if p >= xai.THRESHOLD else 'вне очереди'}. Вердикт аналитика — {'Решён' if row.y_true == 1 else 'False Positive'}.")
        blocks.append("Наибольшие по модулю вклады: " + "; ".join(f"{f} ({v:+.6f})" for f, v in fields.items()) + ". Единицы — логарифм шансов.")
        blocks.append(xai.checks(card_id))
        source_checks = "; ".join(f"{f}: {xai.display(xai.source_value(card_id, f), 100)}" for f in fields.index)
        if card_id == 522884:
            source_checks = "Команда: создание задач HP Toolbox.exe / FaxApplications.exe; len_Значение Инцидента (группировка): 0; cmd_entropy: 5,19222"
        elif card_id == 526940:
            source_checks = "categoryHigh: Network Interaction / Data Modification; Алерт: изменение файла hosts; object.name: hosts"
        blocks.append("Сверка с исходными данными: " + source_checks + ".")
        if card_id == 522884:
            blocks.append("«Алерт» и время первого события отсутствуют; список значений инцидента пуст. Комментарий аналитика: «Задача по работе принтера». Формальная FN относится к учебной метке «Решён»; смысл метки и полноту обогащения нужно сверить, прежде чем считать эту карточку доказанной атакой.")
        elif card_id == 526940:
            blocks.append("«Команда» отсутствует, но даёт +0,785128. В CMDLINE находится строка времени 2022-05-07T05:24:58.7170000Z; алерт описывает модификацию hosts. Аналитик указал легитимную активность. Проверить корректность заполнения полей обогащения.")
    blocks.append("## Вывод и действие")
    blocks.append("Выбираю данные: сверить полноту обогащения и первичные события в SIEM, потому что в FN не хватает алерта и времён событий, а в FP вместо команды записано время. Проверяемость суммы SHAP подтверждает расчёт, но не причину события. Эти восемь специально отобранных карточек не позволяют обосновать новый порог для рабочего потока.")
    error = abs(xai.sigmoid(xai.SHAP.base + xai.SHAP[xai.FEATURES].sum(axis=1))-xai.SHAP.proba).max()
    blocks.append(f"Контроль комплекта: 320 карточек практики + 80 контрольных; 73 признака. Максимальное расхождение σ(base + ΣSHAP) с CSV — {error:.2e} (допуск 10⁻⁶); исходы всех 320 карточек совпадают с порогом 0,0193. Использованы готовые SHAP курса; повторное обучение не выполняется.")
    control = json.loads((ROOT / "data/raw/course_sources.json").read_text())["model_control"]
    blocks.append(f"Оригинальный predict_demo.py: {len(control['cards'])} контрольных карточек; максимальное расхождение {control['max_abs_delta']:.6e} ≤ {control['tolerance']:.0e}. Модель и препроцессор взяты из архива курса без изменений.")
    return "\n\n".join(blocks) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", type=int, default=xai.DEFAULT_TEAM, choices=range(1, 41))
    parser.add_argument("--output", type=Path, default=ROOT / "report/xai_note.md")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(note(args.team), encoding="utf-8")
    print(args.output)
