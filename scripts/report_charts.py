"""Shared notebook chart theme and responsive HTML wrapper."""
import html

CHART_THEME = """
import matplotlib.pyplot as plt
plt.rcParams.update({
    'figure.facecolor':'white', 'axes.facecolor':'white', 'axes.edgecolor':'#E5E7EB',
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.labelcolor':'#525965',
    'axes.titlecolor':'#0A0B0D', 'axes.titlesize':12, 'axes.labelsize':11, 'font.size':10.5, 'axes.titleweight':'semibold',
    'xtick.color':'#525965', 'ytick.color':'#525965', 'legend.frameon':False,
    'grid.color':'#E6EAEE', 'grid.linewidth':.9, 'axes.axisbelow':True,
    'font.sans-serif':['Segoe UI', 'DejaVu Sans', 'Arial'], 'figure.dpi':140,
    'axes.prop_cycle':plt.cycler(color=['#00C805','#2563EB','#6B7280','#FF5000']),
})
"""


def chart_view(graphic, heading):
    """Let readers enlarge charts on small screens without moving the page."""
    label = html.escape(heading, quote=True)
    return (f'<div class="chart"><label><input type="checkbox"> Enlarge chart</label>'
            f'<div tabindex="0" role="region" aria-label="{label}">{graphic}</div></div>')


