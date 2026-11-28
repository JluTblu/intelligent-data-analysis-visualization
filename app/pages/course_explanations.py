"""Задание 3: объяснения курса для карточки, похожей группы и учебной выборки."""
import pandas as pd
from taipy.gui import Markdown

import course_xai as xai

sx_team_lov = ["Все 320 учебных карточек"] + [f"Набор {n} — 8 карточек" for n in range(1, 41)]
sx_team = sx_team_lov[xai.DEFAULT_TEAM]
TEAM_IDS = dict(zip(sx_team_lov, range(41)))
CARD_IDS = {f"{i} · {r.outcome}": int(i) for i, r in xai.META.iterrows()}


def cards_for(team):
    data = xai.META[xai.META.team.eq(int(team))] if int(team) else xai.META
    return [f"{i} · {r.outcome}" for i, r in data.iterrows()]


sx_card_lov = cards_for(xai.DEFAULT_TEAM)
sx_card = sx_card_lov[0]
sx_feature_lov = xai.contributions(CARD_IDS[sx_card]).index.tolist()
sx_feature = sx_feature_lov[0]


def values(team, card, feature):
    card_id = int(card)
    info = xai.META.loc[card_id]
    p = float(xai.sigmoid(xai.SHAP.loc[card_id, "base"] + xai.SHAP.loc[card_id, xai.FEATURES].sum()))
    comparison, cohort_note = xai.comparison(card_id)
    return dict(
        sx_info=f"Карточка {card_id} · набор {int(info.team)} · {pd.Timestamp(info.created):%d.%m.%Y %H:%M:%S} UTC",
        sx_score=f"{p*100:.6f}%".replace(".", ","),
        sx_decision="В очередь" if p >= xai.THRESHOLD else "Вне очереди",
        sx_verdict="Решён" if info.y_true == 1 else "False Positive",
        sx_outcome=f"{info.outcome} — {xai.OUTCOME_NAMES[info.outcome]}",
        sx_rule=xai.display(info["Наименование"]),
        sx_checks=xai.checks(card_id), sx_waterfall=xai.waterfall(card_id),
        sx_top_chart=xai.top_contributions(card_id),
        sx_top=xai.feature_table(card_id), sx_comparison=comparison, sx_cohort_note=cohort_note,
        sx_evidence=xai.feature_evidence(card_id, feature), sx_global=xai.importance(int(team)),
        sx_global_note=(f"Топ-5 набора {team} и топ-5 всей практики на общей шкале. В наборе 8 карточек, по две каждого исхода." if int(team) else "Топ-10 всех 320 карточек практики: по 80 каждого исхода."),
        sx_set_table=xai.set_table(int(team)),
    )


def on_team(state, var_name="", value=None):
    team = TEAM_IDS[state.sx_team]
    lov = cards_for(team)
    card = lov[0]
    features = xai.contributions(CARD_IDS[card]).index.tolist()
    with state:
        state.sx_card_lov, state.sx_card = lov, card
        state.sx_feature_lov, state.sx_feature = features, features[0]
        for key, val in values(team, CARD_IDS[card], features[0]).items():
            setattr(state, key, val)


def on_card(state, var_name="", value=None):
    card_id = CARD_IDS[state.sx_card]
    features = xai.contributions(card_id).index.tolist()
    with state:
        state.sx_feature_lov, state.sx_feature = features, features[0]
        for key, val in values(TEAM_IDS[state.sx_team], card_id, features[0]).items():
            setattr(state, key, val)


def on_feature(state, var_name="", value=None):
    state.sx_evidence = xai.feature_evidence(CARD_IDS[state.sx_card], state.sx_feature)


globals().update(values(xai.DEFAULT_TEAM, CARD_IDS[sx_card], sx_feature))

page = Markdown("""
<|part|class_name=course-page|
# Почему модель решила так?
Модель курса lgbm_gate1__v001 · фиксированный порог 1,93%. Красный вклад повышает оценку «Решён», синий — понижает.

<|layout|columns=1 2|gap=16px|class_name=filter-grid|
<|part|
<|{sx_team}|selector|lov={sx_team_lov}|dropdown|label=Учебный набор|on_change=on_team|class_name=fullwidth|>
|>
<|part|
<|{sx_card}|selector|lov={sx_card_lov}|dropdown|filter|label=Карточка и исход модели|on_change=on_card|class_name=fullwidth|>
|>
|>
<|{sx_info}|text|class_name=subtitle|>

<|layout|columns=1 1 1|gap=12px|class_name=kpi-grid|
<|part|class_name=card|
Оценка модели
<|{sx_score}|text|class_name=kpi|>
<|{sx_decision}|text|>
|>
<|part|class_name=card|
Вердикт аналитика
<|{sx_verdict}|text|class_name=kpi|>
|>
<|part|class_name=card|
Исход модели
<|{sx_outcome}|text|class_name=kpi|>
|>
|>

<|part|class_name=card|
## Какие поля определили оценку карточки?
<|{sx_rule}|text|class_name=field-value|>
<|chart|figure={sx_waterfall}|>
Пунктир — порог решения в логарифме шансов. Остальные вклады объединены без потери суммы.
<|{sx_checks}|text|class_name=check-result|>
|>

<|part|class_name=card|
## Десять главных вкладов и исходные поля
<|chart|figure={sx_top_chart}|>
<|{sx_top}|table|page_size=10|rebuild|>
<|{sx_feature}|selector|lov={sx_feature_lov}|dropdown|label=Проверить признак|on_change=on_feature|class_name=fullwidth|>
<|{sx_evidence}|text|class_name=field-value|>
|>

<|part|class_name=card|
## Похоже ли объяснение на другие карточки?
<|{sx_cohort_note}|text|class_name=chart-description|>
<|chart|figure={sx_comparison}|>
Выбранная карточка исключена из среднего. Сначала сравнивается то же правило; если оно встречается один раз — та же категория. Маленькая группа даёт только ориентир для проверки.
|>

<|part|class_name=card|
## На что модель опирается в учебной выборке?
<|{sx_global_note}|text|class_name=chart-description|>
<|chart|figure={sx_global}|>
Длина полосы показывает среднюю силу вклада без учёта направления. Изменение состава карточек меняет рейтинг признаков. Учебная практика сбалансирована по исходам и не отражает частоты реального потока SOC.
|>

<|part|class_name=card|
## Два случая для проверки объяснений
Согласуется с данными: у карточки 528237 из набора 9 источник — 195.184.76.254. Это внешний IPv4-адрес: производный src_is_private равен 0 и даёт +2,194, поле src — ещё +1,647. В решении аналитика указана блокировка того же адреса. Оценка 83,5216% выше порога 1,93%, вердикт — «Решён». Исходные поля и решение аналитика подтверждают этот разбор; внешний адрес сам по себе не доказывает атаку.

Вызывает сомнение: у карточки 526940 из набора 9 поле «Команда» пустое, но его вклад +0,785. В CMDLINE вместо команды записана строка времени 2022-05-07T05:24:58.7170000Z; алерт описывает изменение hosts. Модель дала 5,3287% при пороге 1,93%, аналитик указал False Positive и пояснил, что активность легитимна. Повышение оценки нельзя приписать содержимому отсутствующей «Команды»: нужно проверить качество обогащения.
|>

<|part|class_name=card|
## Состав выбранного набора
<|{sx_set_table}|table|page_size=8|rebuild|>
|>
|>
""")
