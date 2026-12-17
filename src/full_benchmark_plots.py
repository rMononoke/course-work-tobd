"""Горизонтальные диаграммы измерений с линейной шкалой."""

import matplotlib.pyplot as plt


def bar_values(frame, label, value, title, xlabel, format_value, color='#397b8e', width=11):
    ordered = frame.sort_values(value, ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(width, max(3.2, len(ordered)*.38+1)), layout='constrained')
    bars = ax.barh(ordered[label], ordered[value], color=color)
    ax.bar_label(bars, labels=[format_value(v) for v in ordered[value]], padding=4, fontsize=9)
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis='x', alpha=.2)
    ax.margins(x=.23)
    plt.show()
    plt.close(fig)


def bar_seconds(frame, label, value, title, color='#397b8e', width=11):
    def format_seconds(seconds):
        precision = 6 if seconds < .01 else 4 if seconds < 1 else 2
        return f'{seconds:.{precision}f} с'

    bar_values(frame, label, value, title, 'Прошедшее время, секунды', format_seconds, color, width)
