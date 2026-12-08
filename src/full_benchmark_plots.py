"""Понятные диаграммы измерений с линейной шкалой в секундах."""
import matplotlib.pyplot as plt

def bar_seconds(frame,label,value,title,color='#397b8e',width=11):
    frame=frame.sort_values(value,ascending=True).reset_index(drop=True)
    fig,ax=plt.subplots(figsize=(width,max(3.2,len(frame)*.45+1)),layout='constrained')
    bars=ax.barh(frame[label],frame[value],color=color)
    ax.bar_label(bars,labels=[f'{v:.6f} с' if v<.01 else f'{v:.4f} с' if v<1 else f'{v:.2f} с' for v in frame[value]],padding=4,fontsize=9)
    ax.set(title=title,xlabel='Прошедшее время, секунды')
    ax.grid(axis='x',alpha=.2); ax.margins(x=.23)
    plt.show()
