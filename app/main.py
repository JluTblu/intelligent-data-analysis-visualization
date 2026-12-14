"""Запуск Taipy-приложения обзора SOC и результатов ML-модели."""
import argparse
from taipy.gui import Gui

from pages import course_explanations, inference, overview

root = """
<|navbar|lov={nav}|>
"""
sections = [
    ("overview", "Обзор потока", overview.page),
    ("inference", "Инференс модели", inference.page),
    ("explanations", "SHAP Dataset", course_explanations.page),
]
nav = [(f"/{path}", title) for path, title, _ in sections]
pages = {"/": root, **{path: page for path, _, page in sections}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()
    Gui(pages=pages, css_file="style.css").run(
        title="SOC · анализ карточек", dark_mode=False, port=args.port, use_reloader=False
    )
