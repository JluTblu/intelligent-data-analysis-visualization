"""Анализ предоставленного журналa wlarf-dec-jun-v3, без переобучения."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import course_charts as cc

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLD = .18
OUTCOMES = {"TP": "Найденный инцидент", "FN": "Пропущенный инцидент",
            "FP": "Ложная тревога", "TN": "Верное отклонение", "—": "Нет бинарной метки"}


@lru_cache(maxsize=1)
def load_records():
    predictions = pd.read_parquet(ROOT / "data/raw/MODEL_PREDICTIONS_target.parquet")
    cards = pd.read_parquet(ROOT / "data/raw/iavd_incidents_raw3_target.parquet")
    if predictions.incident_id.duplicated().any() or cards.incident_id.duplicated().any():
        raise ValueError("Повторяющийся incident_id в учебной выгрузке")
    fields = ["incident_id", "Критичность", "Пиктограмма IRP", "Правило корреляции SIEM"]
    core = ["incident_id", "timestamp", "y", "y_pred", "y_pred_proba", "latency_s", "version", "Вердикт"]
    data = predictions[core].merge(cards[fields], on="incident_id", how="left", validate="one_to_one", indicator=True)
    data["has_card"] = data.pop("_merge").eq("both")
    data["date"] = data.timestamp.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    data["month"] = data.date.dt.strftime("%Y-%m")
    data["category"] = data["Пиктограмма IRP"].fillna("Нет карточки / категории")
    data["severity"] = data["Критичность"].fillna("Не указана")
    if not data.y_pred_proba.between(0, 1).all():
        raise ValueError("Оценка модели выходит за диапазон 0…1")
    if not np.array_equal(data.y_pred_proba.ge(DEFAULT_THRESHOLD).astype(int), data.y_pred):
        raise ValueError("Порог 0,18 не воспроизводит сохранённые решения")
    return data


def select(data, start, end, severities=(), categories=()):
    mask = data.date.between(pd.Timestamp(start).tz_localize(None).normalize(),
                             pd.Timestamp(end).tz_localize(None).normalize())
    if severities:
        mask &= data.severity.isin(severities)
    if categories:
        mask &= data.category.isin(categories)
    return data.loc[mask].copy()


def classify(data, threshold):
    result = data.copy()
    predicted = result.y_pred_proba.ge(threshold)
    valid = result.y.isin([0, 1])
    result["outcome"] = np.select(
        [valid & result.y.eq(1) & predicted, valid & result.y.eq(1) & ~predicted,
         valid & result.y.eq(0) & predicted, valid & result.y.eq(0) & ~predicted],
        ["TP", "FN", "FP", "TN"], default="—")
    result["decision"] = predicted
    return result


def metrics(data):
    counts = data.outcome.value_counts()
    m = {name.lower(): int(counts.get(name, 0)) for name in ["TP", "FN", "FP", "TN"]}
    m["labeled"] = sum(m.values())
    m["incidents"] = m["tp"] + m["fn"]
    m["alerts"] = int(data.decision.sum())
    for key, numerator, denominator in [
        ("miss_rate", m["fn"], m["incidents"]),
        ("precision", m["tp"], m["tp"] + m["fp"]),
        ("agreement", m["tp"] + m["tn"], m["labeled"]),
        ("review_share", m["alerts"], len(data)),
    ]:
        m[key] = numerator / denominator if denominator else None
    return m


def matrix(data):
    m = metrics(data)
    if not m["labeled"]:
        return cc.empty("Нет карточек с бинарным вердиктом аналитика")
    counts = np.array([[m["tp"], m["fn"]], [m["fp"], m["tn"]]])
    totals = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
    names = [["TP — найден", "FN — пропущен"], ["FP — ложная тревога", "TN — верно отклонён"]]
    text = [[f"{names[i][j]}<br>{counts[i,j]:,}<br>{shares[i,j]:.1%} от строки".replace(",", " ")
             for j in range(2)] for i in range(2)]
    fig = cc.figure(385, 135)
    fig.add_trace(go.Heatmap(z=shares, x=["В очередь", "Вне очереди"],
                            y=["Решён", "False Positive"], text=text, texttemplate="%{text}",
                            colorscale=[[0, "#F1F4F7"], [1, "#87A8BF"]], showscale=False,
                            customdata=counts, hovertemplate="%{y} → %{x}<br>%{customdata} карточек<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="Вердикт аналитика")
    fig.update_xaxes(title="Решение модели")
    return fig


def monthly(data):
    if not data.y.isin([0, 1]).any():
        return cc.empty("Нет размеченных карточек для динамики")
    rows = []
    for month, group in data.groupby("month", sort=True):
        m = metrics(group); rows.append((month, m["tp"], m["fn"], m["miss_rate"]))
    fig = cc.figure(380)
    labels = [pd.Timestamp(r[0]).strftime("%m.%Y") for r in rows]
    for name, idx, color in [("Найдены", 1, cc.BLUE), ("Пропущены", 2, cc.RED)]:
        fig.add_bar(x=labels, y=[r[idx] for r in rows], name=name, marker_color=color,
                    customdata=[[r[3] if r[3] is not None else np.nan] for r in rows],
                    hovertemplate="%{x}<br>"+name+": %{y}<br>Доля пропусков: %{customdata[0]:.1%}<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(type="category", title="Месяц оценки модели (UTC)")
    fig.update_yaxes(title="Подтверждённые инциденты")
    return fig


def errors_by(data, field="category"):
    records = []
    for name, group in data.groupby(field):
        m = metrics(group)
        if m["incidents"]:
            records.append({"Группа": name, "Найдены": m["tp"], "Пропущены": m["fn"],
                            "Всего инцидентов": m["incidents"], "Доля пропусков, %": round(m["miss_rate"]*100, 2)})
    return pd.DataFrame(records, columns=["Группа", "Найдены", "Пропущены", "Всего инцидентов", "Доля пропусков, %"])


def group_chart(data, field, noise=False):
    rows = []
    for name, group in data.groupby(field):
        m = metrics(group)
        total = m["tp"]+m["fp"] if noise else m["incidents"]
        if total:
            rows.append((name, m["tp"], m["fp"] if noise else m["fn"]))
    rows = sorted(rows, key=lambda x: x[2], reverse=True)[:8]
    if not rows:
        return cc.empty("Нет тревог в выбранном срезе" if noise else "Нет подтверждённых инцидентов в срезе")
    fig = cc.horizontal([r[0] for r in rows], [("Найдены", [r[1] for r in rows], cc.BLUE),
                         ("Ложные тревоги" if noise else "Пропущены", [r[2] for r in rows], cc.GREY if noise else cc.RED)],
                        "Тревоги модели" if noise else "Подтверждённые инциденты")
    fig.update_layout(barmode="stack")
    return fig


def tradeoff(data, threshold):
    if data.empty:
        return cc.empty()
    thresholds = np.unique(np.r_[np.linspace(0, 1, 41), DEFAULT_THRESHOLD, threshold])
    stats = [metrics(classify(data, float(t))) for t in thresholds]
    fig = cc.figure(390)
    for name, key, color in [("Доля пропущенных инцидентов", "miss_rate", cc.RED),
                              ("Доля потока в очереди", "review_share", cc.BLUE)]:
        fig.add_scatter(x=thresholds*100, y=[m[key] for m in stats], name=name, mode="lines",
                        line=dict(color=color, width=3), hovertemplate="Порог %{x:.1f}%<br>%{y:.1%}<extra>"+name+"</extra>")
    fig.add_vline(x=threshold*100, line_color=cc.INK, line_dash="dot")
    fig.update_xaxes(title="Порог оценки модели, %", range=[0, 100])
    fig.update_yaxes(title="Доля", tickformat=".0%", range=[0, 1.03])
    return fig


def latency(data):
    values = data.latency_s.dropna().sort_values().to_numpy()
    if not len(values):
        return cc.empty("Нет измерений задержки")
    q = np.linspace(0, 1, 201)
    fig = cc.figure(330)
    fig.add_scatter(x=np.quantile(values, q), y=q, mode="lines", line=dict(color=cc.BLUE, width=3),
                    hovertemplate="Завершено %{y:.1%} запросов за ≤ %{x:.3f} с<extra></extra>")
    fig.update_xaxes(title="Задержка запроса, секунды", rangemode="tozero")
    fig.update_yaxes(title="Доля завершённых запросов", tickformat=".0%", range=[0, 1.02])
    return fig


def table(data, outcome="Все"):
    if outcome != "Все":
        data = data.loc[data.outcome.eq(outcome)]
    data = data.sort_values("y_pred_proba", ascending=False)
    table = data.head(500)[["incident_id", "timestamp", "severity", "category", "y_pred_proba", "Вердикт", "outcome"]].copy()
    table.timestamp = table.timestamp.dt.strftime("%d.%m.%Y %H:%M:%S")
    table.y_pred_proba = (table.y_pred_proba*100).round(3)
    table["Вердикт"] = table["Вердикт"].fillna("Нет метки")
    return table.rename(columns={"incident_id": "Карточка", "timestamp": "Оценена (UTC)", "severity": "Критичность",
                                 "category": "Категория", "y_pred_proba": "Оценка ML, %", "outcome": "Исход"}).reset_index(drop=True), len(data)
