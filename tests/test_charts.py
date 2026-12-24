import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from charts import chart_city_bar, chart_resolution_hist, chart_corr_heatmap


def test_city_bar_contract():
    fig=chart_city_bar(pd.read_csv("data/clean/tickets.csv"))
    try:
        ax=fig.axes[0]
        assert any(c.isdigit() for c in ax.get_title())
        assert ax.get_ylim()[0]==0
        assert ax.get_legend() is None
    finally:
        plt.close(fig)


def test_histogram_contract():
    fig=chart_resolution_hist(pd.read_csv("data/clean/tickets.csv"))
    try:
        ax=fig.axes[0]
        assert any(c.isdigit() for c in ax.get_title())
        assert len(ax.patches)>5
    finally:
        plt.close(fig)


def test_heatmap_contract():
    fig=chart_corr_heatmap(pd.read_csv("outputs/subscriber_features.csv"))
    try:
        assert any(c.isdigit() for c in fig.axes[0].get_title())
    finally:
        plt.close(fig)
