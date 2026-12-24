"""Return charts for inspection without persisting image files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def chart_city_bar(tickets):
    cities=["Bengaluru","Delhi","Hyderabad","Mumbai"]
    means=tickets.groupby("city").resolution_hours.mean().reindex(cities)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(means.index,means.values,color="#b7242d")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution (hours)")
    ax.set_title(f"{means.idxmax()} has the highest metro mean: {means.max():.1f} hours")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    values=tickets.resolution_hours.dropna()
    fig,ax=plt.subplots(figsize=(8,4))
    ax.hist(values,bins=25,color="#b7242d",edgecolor="white")
    ax.set(xlabel="Resolution hours",ylabel="Closed tickets",title=f"Median resolution: {values.median():.1f} hours")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    numeric=features.select_dtypes(include="number")
    corr=numeric.corr()
    fig,ax=plt.subplots(figsize=(10,8))
    sns.heatmap(corr,vmin=-1,vmax=1,cmap="vlag",ax=ax,annot=True,fmt=".2f")
    strongest=corr["churned"].drop("churned").abs().idxmax()
    ax.set_title(f"Churn: strongest numeric association is {strongest} ({corr.loc[strongest, 'churned']:.2f})")
    fig.tight_layout()
    return fig
