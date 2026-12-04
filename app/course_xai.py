"""Предрассчитанные SHAP курса, исходные поля и проверка суммы вкладов."""
from functools import lru_cache
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import course_charts as cc

ROOT = Path(__file__).resolve().parents[1] / "data/raw/shap"
DEFAULT_TEAM = 9
THRESHOLD = .0193
OUTCOME_NAMES = {"TP": "найденный инцидент", "FN": "пропущенный инцидент",
                 "FP": "ложная тревога", "TN": "верное отклонение"}


def items(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    text = str(value).strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            return [str(v) for v in parsed] if isinstance(parsed, list) else [str(parsed)]
        except ValueError:
            pass
    return [text] if text else []


def text(value):
    return " ; ".join(items(value))


DERIVED = {
    "event_duration_s": ("Время первого события; Время последнего события", "Длительность событий, с"),
    "create_lag_s": ("Создан; Время последнего события", "Задержка создания, с"),
    "event_age_days": ("Создан; Время первого события", "Возраст первого события, дни"),
    "n_rules": ("Правило корреляции SIEM", "Количество правил"),
    "is_business_hours": ("Создан", "Рабочий час (08–20 UTC, пн–пт)"),
    "is_night": ("Создан", "Ночное время (до 06 UTC)"),
    "alert_chars": ("Алерт", "Символов в алерте"), "alert_words": ("Алерт", "Слов в алерте"),
    "cmd_chars": ("CMDLINE", "Символов в команде"), "cmd_words": ("CMDLINE", "Слов в команде"),
    "cmd_entropy": ("CMDLINE", "Энтропия команды"), "cmd_flags": ("CMDLINE", "Флагов команды"),
    "cmd_has_url": ("CMDLINE", "URL в команде"), "cmd_has_b64": ("CMDLINE", "Маркер Base64 в команде"),
    "cmd_has_pipe": ("CMDLINE", "Конвейер или разделитель команд"),
    "path_depth": ("ProcessPath", "Глубина пути процесса"),
    "path_in_temp": ("ProcessPath", "Процесс в Temp / AppData"),
    "ip_count_src": ("src", "IP-адресов источника"), "ip_count_dst": ("dst", "IP-адресов назначения"),
    "src_is_private": ("src", "Доля внутренних IP источника"),
    "dst_is_private": ("dst", "Доля внутренних IP назначения"),
    "dst_external_count": ("dst", "Внешних IP назначения"),
    "host_depth": ("Hostname Цели", "Глубина имени узла"),
    "host_is_server": ("Hostname Цели", "Маркер серверного имени"),
    "has_suser": ("suser", "Заполнен пользователь источника"),
    "has_duser": ("duser", "Заполнен пользователь назначения"),
    "has_malicious": ("Список вредоносных команд", "Есть вредоносная команда"),
    "freq_Наименование": ("Наименование", "Частота правила в обучении"),
    "freq_Вендор": ("Вендор из сием", "Частота вендора в обучении"),
}


def description(feature):
    if feature.startswith("len_"):
        return feature[4:], "Элементов: " + feature[4:]
    return DERIVED.get(feature, (feature, feature))


def label(feature):
    return description(feature)[1]


@lru_cache(maxsize=1)
def load_pack():
    practice = pd.read_csv(ROOT / "cards_practice.csv", sep=";")
    shap = pd.read_csv(ROOT / "shap_cards.csv", sep=";")
    raw = pd.read_parquet(ROOT / "cards_raw.parquet")
    raw.EntityId = raw.EntityId.astype(int)
    features = shap.columns[5:].tolist()
    if len(features) != 73 or shap.EntityId.duplicated().any() or raw.EntityId.duplicated().any():
        raise ValueError("Нарушена схема SHAP-комплекта")
    reconstructed = sigmoid(shap.base.to_numpy() + shap[features].sum(axis=1).to_numpy())
    if float(abs(reconstructed-shap.proba).max()) > 1e-6:
        raise ValueError("Сумма SHAP не восстанавливает вероятность")
    meta = practice.merge(shap[["EntityId", "base"]], on="EntityId", validate="one_to_one")
    meta = meta.merge(raw[["EntityId", "Наименование", "Пиктограмма IRP"]], on="EntityId", validate="one_to_one")
    if len(meta) != len(practice):
        raise ValueError("Для части учебных карточек нет SHAP или исходной записи")
    if not practice.groupby(["team", "outcome"]).size().eq(2).all() or len(practice) != 320:
        raise ValueError("В каждом наборе должны быть по две TP/FP/FN/TN")
    return meta.set_index("EntityId"), shap.set_index("EntityId"), raw.set_index("EntityId"), features


def sigmoid(x):
    return 1/(1+np.exp(-np.asarray(x)))


META, SHAP, RAW, FEATURES = load_pack()
FREQUENCIES = json.loads((ROOT / "freq_maps.json").read_text())
GLOBAL_IMPORTANCE = SHAP[FEATURES].abs().mean()
TEAM_IMPORTANCE = {int(n): SHAP.loc[g.index, FEATURES].abs().mean() for n, g in META.groupby("team")}


def source_value(card_id, feature):
    row = RAW.loc[int(card_id)]
    if feature in RAW.columns:
        return row[feature]
    if feature.startswith("len_"):
        return len(items(row.get(feature[4:])))
    if feature.startswith("freq_"):
        source = description(feature)[0]
        key = text(row.get(source)) or "None"
        return FREQUENCIES.get(source, {}).get(key, 0.0)
    created = pd.to_datetime(row["Создан"], utc=True)
    first = pd.to_datetime(row["Время первого события"], utc=True, errors="coerce")
    last = pd.to_datetime(row["Время последнего события"], utc=True, errors="coerce")
    first = pd.NaT if first is None else first
    last = pd.NaT if last is None else last
    if pd.notna(first) and first < pd.Timestamp("2024-04-12", tz="UTC"):
        first, last = pd.NaT, pd.NaT
    cmd, path, host, alert = (text(row.get(f)) for f in ["CMDLINE", "ProcessPath", "Hostname Цели", "Алерт"])
    ips = {f: re.findall(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", text(row.get(f))) for f in ["src", "dst"]}
    private = lambda ip: bool(re.match(r"^(10\.|127\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)", ip))
    values = {
        "event_duration_s": (last-first).total_seconds(), "create_lag_s": (created-last).total_seconds(),
        "event_age_days": (created-first).total_seconds()/86400,
        "n_rules": len(items(row.get("Правило корреляции SIEM"))),
        "is_business_hours": int(8 <= created.hour < 20 and created.dayofweek < 5), "is_night": int(created.hour < 6),
        "alert_chars": len(alert), "alert_words": len(alert.split()),
        "cmd_chars": len(cmd), "cmd_words": len(cmd.split()),
        "cmd_entropy": -sum((cmd.count(c)/len(cmd))*math.log2(cmd.count(c)/len(cmd)) for c in set(cmd)) if cmd else 0,
        "cmd_flags": sum(t.startswith(("-", "/")) for t in cmd.split()),
        "cmd_has_url": int(bool(re.search(r"https?://", cmd, re.I))),
        "cmd_has_b64": int(bool(re.search(r"base64|-enc\b|-encodedcommand", cmd, re.I))),
        "cmd_has_pipe": int(bool(re.search(r"\||&&|;", cmd))),
        "path_depth": path.count("\\"), "path_in_temp": int(bool(re.search(r"\\temp\\|\\tmp\\|\\appdata\\", path.lower()))),
        "host_depth": host.count("\\"), "host_is_server": int(bool(re.search(r"srv|^dc-|^dc\d", host.lower()))),
        "has_suser": int(pd.notna(row.get("suser"))), "has_duser": int(pd.notna(row.get("duser"))),
        "has_malicious": int(bool(items(row.get("Список вредоносных команд")))),
    }
    for source in ["src", "dst"]:
        values[f"ip_count_{source}"] = len(ips[source])
        values[f"{source}_is_private"] = np.mean([private(v) for v in ips[source]]) if ips[source] else np.nan
    values["dst_external_count"] = sum(not private(v) for v in ips["dst"])
    return values.get(feature, np.nan)


def display(value, limit=None, multiline=False):
    if value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)):
        return "Нет данных"
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            decoded = json.loads(value)
        except ValueError:
            pass
        else:
            if isinstance(decoded, list):
                entries = ["Нет данных" if item is None else "Пустая строка" if item == "" else str(item)
                           for item in decoded]
                if not entries:
                    value = "Пустой список"
                elif multiline and len(entries) > 1:
                    value = "\n".join(f"• {item}" for item in entries)
                else:
                    value = "; ".join(entries)
    value = f"{value:.6g}" if isinstance(value, (float, np.floating)) else str(value)
    return value[:limit] + "…" if limit and len(value) > limit else value


def importance(team=0):
    if not team:
        top = GLOBAL_IMPORTANCE.nlargest(10)
        series = [("Все 320 карточек", top.values, cc.GREY)]
    else:
        local = TEAM_IMPORTANCE[team]
        top = local.nlargest(5).index.union(GLOBAL_IMPORTANCE.nlargest(5).index, sort=False)
        series = [(f"Набор {team}: 8 карточек", local[top], cc.BLUE),
                  ("Все 320 карточек", GLOBAL_IMPORTANCE[top], cc.GREY)]
        return cc.horizontal([label(f) for f in top], series, "Средний |SHAP|, логарифм шансов")
    return cc.horizontal([label(f) for f in top.index], series, "Средний |SHAP|, логарифм шансов")


def contributions(card_id):
    row = SHAP.loc[int(card_id), FEATURES].astype(float)
    return row.reindex(row.abs().sort_values(ascending=False).index)


def top_contributions(card_id):
    top = contributions(card_id).head(10)
    colors = [cc.RED if value >= 0 else cc.BLUE for value in top]
    fig = cc.horizontal([label(f) for f in top.index], [("Вклад", top.values, colors)],
                        "SHAP, логарифм шансов")
    fig.update_layout(showlegend=False)
    return fig


def waterfall(card_id):
    row = SHAP.loc[int(card_id)]
    values = contributions(card_id)
    head, rest = values.head(10), values.iloc[10:]
    labels = ["Базовая оценка"] + [label(f) for f in head.index] + [f"Остальные {len(rest)} признака", "Оценка карточки"]
    deltas = [row.base] + head.tolist() + [rest.sum(), 0]
    scores = [row.base] + head.tolist() + [rest.sum(), row.base+values.sum()]
    full = ["Базовое значение модели"] + [f"{f}: {display(source_value(card_id, f), 300)}" for f in head.index] + ["Сумма оставшихся вкладов", "База + все 73 вклада"]
    fig = cc.figure(max(560, 46*len(labels)+100), 260)
    fig.add_trace(go.Waterfall(
        orientation="h", y=list(range(len(labels))), x=deltas,
        measure=["absolute"] + ["relative"]*(len(labels)-2) + ["total"],
        increasing=dict(marker=dict(color=cc.RED)), decreasing=dict(marker=dict(color=cc.BLUE)),
        totals=dict(marker=dict(color=cc.INK)), connector=dict(line=dict(color="#C9D0D6")),
        customdata=[[f, v] for f, v in zip(full, scores)],
        hovertemplate="%{customdata[0]}<br>Вклад / итог: %{customdata[1]:+.6f}<extra></extra>",
    ))
    fig.update_yaxes(tickvals=list(range(len(labels))), ticktext=[cc.wrapped(v) for v in labels], autorange="reversed")
    fig.update_xaxes(title="Логарифм шансов класса «Решён»", rangemode="normal")
    fig.add_vline(x=math.log(THRESHOLD/(1-THRESHOLD)), line_color=cc.GREY, line_dash="dot")
    return fig


def feature_table(card_id):
    vals = contributions(card_id).head(10)
    return pd.DataFrame([{"Признак": f, "Вид": "Исходное поле" if f in RAW.columns else "Производный",
                          "Значение до препроцессинга": display(source_value(card_id, f), 160),
                          "Вклад": round(float(v), 6)} for f, v in vals.items()])


def similar(card_id):
    row = META.loc[int(card_id)]
    group = META[META["Наименование"].eq(row["Наименование"])]
    title = f"То же правило: {row['Наименование']}"
    if len(group) < 2:
        group = META[META["Пиктограмма IRP"].eq(row["Пиктограмма IRP"])]
        title = f"Та же категория: {row['Пиктограмма IRP']}"
    group = group.drop(index=int(card_id), errors="ignore")
    return group, title


def comparison(card_id):
    group, title = similar(card_id)
    if group.empty:
        return cc.empty("Нет других похожих карточек в учебной выборке"), title
    other = SHAP.loc[group.index, FEATURES].mean()
    local = SHAP.loc[int(card_id), FEATURES].astype(float)
    chosen = (abs(other)+abs(local)).nlargest(8).index
    figure = cc.horizontal([label(f) for f in chosen], [("Эта карточка", local[chosen], cc.BLUE),
                           ("Средний вклад похожих", other[chosen], cc.GREY)], "SHAP, логарифм шансов")
    counts = group.outcome.value_counts()
    note = f"{title}. Других карточек: {len(group)}; " + ", ".join(f"{o}: {int(counts.get(o, 0))}" for o in ["TP", "FN", "FP", "TN"]) + "."
    return figure, note


def feature_evidence(card_id, feature):
    source, title = description(feature)
    row = RAW.loc[int(card_id)]
    derived = feature not in RAW.columns
    heading = f"{title}. Производный признак: {feature}." if derived else f"Исходное поле: {feature}."
    lines = [heading,
             f"Значение до препроцессинга:\n{display(source_value(card_id, feature), multiline=True)}",
             f"Вклад: {float(SHAP.loc[int(card_id), feature]):+.6f} в логарифме шансов."]
    if derived:
        for field in source.split("; "):
            lines.append(f"Исходное поле {field}:\n{display(row.get(field), multiline=True)}")
        lines.append("Вклад относится к преобразованному признаку; выше показаны исходные данные для его расчёта.")
    return "\n\n".join(lines)


def checks(card_id):
    row = SHAP.loc[int(card_id)]
    raw_score = float(row.base + row[FEATURES].sum())
    probability = float(sigmoid(raw_score))
    error = abs(probability-row.proba)
    return (f"База {row.base:.6f} + сумма вкладов {row[FEATURES].sum():+.6f} = {raw_score:.6f}. "
            f"После σ: {probability:.9f}; оценка в CSV: {row.proba:.6f}. "
            f"Расхождение {error:.2e} ≤ 10⁻⁶.")


def set_table(team=0):
    data = META[META.team.eq(team)] if team else META
    return pd.DataFrame({"Набор": data.team, "Карточка": data.index, "Исход": data.outcome,
                         "Оценка ML, %": (data.proba*100).round(6),
                         "Вердикт": np.where(data.y_true.eq(1), "Решён", "False Positive")}).reset_index(drop=True)
