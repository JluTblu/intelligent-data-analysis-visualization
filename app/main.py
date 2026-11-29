"""Запуск Taipy-приложения обзора SOC и результатов ML-модели."""
import argparse
from taipy.gui import Gui

from pages import advisor, course_explanations, inference, overview, xai

root = """
<|navbar|lov={nav}|>
"""
nav = [("/overview", "Обзор потока"), ("/advisor", "Модель-советчик"), ("/xai", "Диагностика модели"),
       ("/inference", "Инференс модели"), ("/explanations", "Почему так?")]

pages = {
    "/": root,
    "overview": overview.page,
    "advisor": advisor.page,
    "xai": xai.page,
    "inference": inference.page,
    "explanations": course_explanations.page,
}


def on_page_load(state, page_name):
    advisor.on_page_load(state, page_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args()
    Gui(pages=pages, css_file="style.css").run(
        title="SOC · анализ карточек", dark_mode=False, port=args.port, use_reloader=False
    )
