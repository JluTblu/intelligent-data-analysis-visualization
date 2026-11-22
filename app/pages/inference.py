"""Задание 2: качество предоставленной модели и цена пропусков."""
import pandas as pd
from taipy.gui import Markdown, notify

import inference as model

_data = model.load_records()
_first, _last = _data.date.min(), _data.date.max()
mi_from, mi_to = _first.to_pydatetime(), _last.to_pydatetime()
mi_severities, mi_categories = [], []
mi_severity_lov = sorted(_data.severity.unique())
mi_category_lov = sorted(_data.category.unique())
mi_threshold = 18
mi_outcome = "Все исходы"
mi_outcome_lov = [mi_outcome] + [f"{k} — {v.lower()}" for k, v in model.OUTCOMES.items()]
OUTCOME_CODES = dict(zip(mi_outcome_lov, ["Все", *model.OUTCOMES]))
mi_group = "Категория"
mi_group_lov = ["Категория", "Критичность"]


def number(x):
    return f"{x:,}".replace(",", " ")


def percent(x):
    return f"{x:.1%}".replace(".", ",") if x is not None else "—"


def values(start, end, severities, categories, threshold, outcome, group):
    raw = model.select(_data, start, end, severities, categories)
    data = model.classify(raw, threshold/100)
    m = model.metrics(data)
    tab, queue_count = model.table(data, OUTCOME_CODES[outcome])
    field = "severity" if group == "Критичность" else "category"
    p50, p95 = (raw.latency_s.quantile(.5), raw.latency_s.quantile(.95)) if len(raw) else (None, None)
    return dict(
        mi_total=number(len(raw)), mi_labeled=number(m["labeled"]),
        mi_missed=f"{number(m['fn'])} из {number(m['incidents'])} · {percent(m['miss_rate'])}",
        mi_precision=percent(m["precision"]), mi_agreement=percent(m["agreement"]),
        mi_alerts=f"{number(m['alerts'])} · {percent(m['review_share'])}",
        mi_period=f"{pd.Timestamp(start):%d.%m.%Y} — {pd.Timestamp(end):%d.%m.%Y} · UTC · wlarf-dec-jun-v3",
        mi_coverage=f"В метриках {number(m['labeled'])} бинарных вердиктов. Без бинарной метки: {number(len(raw)-m['labeled'])}; без связанной карточки: {number(int((~raw.has_card).sum()))}.",
        mi_threshold_label=f"{threshold:g}%",
        mi_matrix=model.matrix(data), mi_monthly=model.monthly(data),
        mi_groups=model.group_chart(data, field), mi_noise=model.group_chart(data, field, noise=True),
        mi_group_table=model.errors_by(data, field),
        mi_tradeoff=model.tradeoff(raw, threshold/100), mi_latency=model.latency(data),
        mi_latency_text=(f"50% запросов ≤ {p50:.3f} с; 95% ≤ {p95:.3f} с.".replace(".", ",") if p50 is not None else "Нет измерений задержки."),
        mi_table=tab, mi_table_label=f"{number(queue_count)} карточек; показаны первые {number(len(tab))} по убыванию оценки модели.",
        mi_empty=raw.empty,
    )


def refresh(state, var_name="", value=None):
    if pd.Timestamp(state.mi_from) > pd.Timestamp(state.mi_to):
        notify(state, "warning", "Дата начала позже даты окончания")
        return
    updated = values(state.mi_from, state.mi_to, state.mi_severities, state.mi_categories,
                     state.mi_threshold, state.mi_outcome, state.mi_group)
    with state:
        for key, val in updated.items():
            setattr(state, key, val)


def reset(state):
    with state:
        state.mi_from, state.mi_to = _first.to_pydatetime(), _last.to_pydatetime()
        state.mi_severities, state.mi_categories = [], []
        state.mi_threshold, state.mi_outcome, state.mi_group = 18, "Все исходы", "Категория"
    refresh(state)


globals().update(values(mi_from, mi_to, [], [], mi_threshold, mi_outcome, mi_group))

page = Markdown("""
<|part|class_name=course-page|
# Можно ли доверять модели?
<|{mi_period}|text|class_name=subtitle|>

<|layout|columns=1 1 1 1|gap=12px|class_name=filter-grid|
<|part|
<|{mi_from}|date|label=Оценка с|format=dd.MM.yyyy|on_change=refresh|>
|>
<|part|
<|{mi_to}|date|label=Оценка по|format=dd.MM.yyyy|on_change=refresh|>
|>
<|part|
<|{mi_severities}|selector|lov={mi_severity_lov}|multiple|dropdown|label=Критичность|on_change=refresh|class_name=fullwidth|>
|>
<|part|
<|{mi_categories}|selector|lov={mi_category_lov}|multiple|dropdown|label=Категория|on_change=refresh|class_name=fullwidth|>
|>
|>

<|part|class_name=card|
Порог оценки: <|{mi_threshold_label}|text|>. Исходное решение выгрузки — 18%. Изменение порога пересчитывает все показатели на текущем срезе.

<|{mi_threshold}|slider|min=0|max=100|step=1|continuous=False|on_change=refresh|width=100%|>

<|Сбросить|button|on_action=reset|>
|>

<|layout|columns=1 1 1|gap=12px|class_name=kpi-grid|
<|part|class_name=card|
Пропущенные инциденты
<|{mi_missed}|text|class_name=kpi|>
|>
<|part|class_name=card|
В очередь на проверку
<|{mi_alerts}|text|class_name=kpi|>
|>
<|part|class_name=card|
Подтверждённые среди тревог
<|{mi_precision}|text|class_name=kpi|>
|>
|>
<|{mi_coverage}|text|class_name=subtitle|>

<|part|render={mi_empty}|class_name=card|
Нет прогнозов по выбранным фильтрам.
|>

<|layout|columns=1 1|gap=16px|class_name=chart-grid|
<|part|class_name=card|
## Как часто модель согласна с аналитиком?
<|chart|figure={mi_matrix}|>
Проценты считаются внутри строки вердикта аналитика. Совпадение всех решений: <|{mi_agreement}|text|>.
|>
<|part|class_name=card|
## Когда модель пропускает инциденты?
<|chart|figure={mi_monthly}|>
Наведите на месяц: в подсказке видна доля пропусков среди подтверждённых инцидентов.
|>
|>

<|{mi_group}|selector|lov={mi_group_lov}|dropdown|label=Разрез ошибок|on_change=refresh|>
## На каких карточках сосредоточены ошибки?
<|layout|columns=1 1|gap=16px|class_name=chart-grid|
<|part|class_name=card|
### Пропущенные инциденты
<|chart|figure={mi_groups}|>
До 8 групп с наибольшим числом пропусков. Одинаковая длина сегмента означает одинаковое число карточек.
|>
<|part|class_name=card|
### Подтверждённые и ложные тревоги
<|chart|figure={mi_noise}|>
Среди направленных на проверку: подтверждённые инциденты и ложные тревоги.
|>
|>
<|part|class_name=card|
Доли пропусков по всем группам; учитывайте число инцидентов в знаменателе.
<|{mi_group_table}|table|page_size=10|rebuild|>
|>

<|part|class_name=card|
## Что меняется при другом пороге?
<|chart|figure={mi_tradeoff}|>
Пунктир — выбранный порог. Красная линия — пропуски среди инцидентов; синяя — весь поток, направленный в очередь. Это сравнение на известных данных, а не подбор порога для будущих смен.
|>
<|part|class_name=card|
## Сколько времени занимает ответ модели?
<|{mi_latency_text}|text|>
<|chart|figure={mi_latency}|>
|>

<|part|class_name=card|
## Карточки для разбора ошибок
<|{mi_outcome}|selector|lov={mi_outcome_lov}|dropdown|label=Исход модели|on_change=refresh|>
<|{mi_table_label}|text|class_name=subtitle|>
<|{mi_table}|table|page_size=12|rebuild|>
|>
|>
""")
