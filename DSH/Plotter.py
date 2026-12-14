"""Figures of DSH data and analysis results, in a consistent style

All the plotting of DSH is in this module: the analysis modules compute numbers only,
and no other DSH module imports matplotlib.

    from DSH import Plotter
    plotter = Plotter.Plotter()                # style='origin' (default), 'matlab' or 'matplotlib'
    fig, ax = plotter.MIImage(mi_file, img_idx=0, physical_units=True)
    plotter.SetFont(size=14)                   # changes the style of this Plotter only
    fig, ax = plotter.CorrFunctions(tau, g2m1, labels=['ROI 0', 'ROI 1'], save_path='g2m1.png')

Every plotting method returns (fig, ax) (or (fig, axes) for figures with several panels),
draws on an existing axes if ax is given, and saves the figure if save_path is given
(resolution: dpi, default: the 'savefig.dpi' of the style).

Style
-----
The style of a Plotter is a dictionary of matplotlib rcParams plus a few extras
(marker cycle, filled or open markers, number of minor ticks, colormap): see GetStyle().
It is applied with matplotlib.rc_context() inside every plotting method, so that the global
matplotlib.rcParams are never changed. Artists get their style when they are created, so figures keep
it when they are drawn later (e.g. by the inline backend of Jupyter, after the cell has run).
To add your own artists to a figure in the style of a Plotter, create them in a
``with plotter.Context():`` block.

Presets (Plotter(style=...) or SetStyle()):
- 'origin' (default): close to the default 2D graph templates of OriginLab Origin (see below)
- 'matlab': default axes of MATLAB (R2014b and later): color order #0072BD, #D95319, #EDB120, #7E2F8E,
            #77AC30, #4DBEEE, #A2142F; Arial (metrically identical to Helvetica, the font of MATLAB; or Helvetica,
            DejaVu Sans) 10 pt, axis labels and titles 11 pt
            (LabelFontSizeMultiplier and TitleFontSizeMultiplier 1.1), bold titles; box on, with ticks on
            all four sides, pointing inwards; axes and text dark gray (0.15, 0.15, 0.15), 0.5 pt;
            no minor ticks; lines 0.5 pt, open markers of size 6; legend in a box; 560x420 px figures.
            Colormap viridis (MATLAB's parula is not in matplotlib)
- 'matplotlib': matplotlib defaults

Origin style: choices and sources
---------------------------------
- Colors: the color increment list of grouped plots, Black, Red, Blue, Magenta, Olive, Navy, Violet,
  Purple, Wine, Dark Cyan, Royal, Orange, followed by Pink and Dark Gray, the other dark colors of the list.
  RGB values from the LabTalk reference, "List of Colors" (Origin's "Classic" color list,
  https://docs.originlab.com/labtalk/ref/list-of-colors/). Note that Origin's Olive is (0, 128, 0), a dark green
- Symbols: the symbol increment list, square, circle, up triangle, down triangle, diamond, left triangle,
  right triangle, hexagon, star, pentagon (LabTalk reference, "List of Symbol Shapes", shapes 1-5 and 15-19,
  https://docs.originlab.com/labtalk/ref/list-of-symbol-shapes/), with solid interior, size 9 pt
- Ticks: pointing outwards, major and minor ("ticks in" is a System Theme to be applied on top of the default,
  https://docs.originlab.com/origin-help/themeref-system/), major 8 pt, minor 4 pt (minor ticks are half as long
  as major ticks, https://docs.originlab.com/origin-help/axesref-lineticks/), one minor tick between major ticks,
  as thick as the axis lines
- Axes: 1.5 pt lines; the top and right axes are drawn, without ticks nor labels (closed frame); no grid
- Fonts: Arial (or Liberation Sans, which has the same metrics, or DejaVu Sans); same size for tick labels,
  axis titles and titles. Origin uses 22 pt on its graph page: 18 pt here, to keep figures with several
  panels readable (SetFont(size=22) for Origin's value). Mathematical text in STIX sans
- Data plots: lines 1.5 pt; error bars with caps; legend in a thin black rectangular frame, opaque, no shadow
- Colormap: viridis. Origin's default palette for color maps (Rainbow) is not perceptually uniform:
  SetColormap('rainbow') to get it
The numeric values (thicknesses, lengths, sizes) are those of Origin's classic default templates
(Origin up to 2025a: Origin 2025b changed the defaults, https://docs.originlab.com/quick-help/why-graph-looks-different-in-2025b/).
OriginLab's online documentation does not list them: they were not checked against an Origin installation.

Adding methods
--------------
A plotting method opens the style context and gets its figure with _Begin(), draws, and returns _Finish():

    def MyPlot(self, data, ax=None, save_path=None, dpi=None):
        with self._Begin(ax, nrows=1, ncols=2) as (fig, axes):
            self._PlotSeries(axes[0], x, y, 0, 'markers', label='...')   # style of the i-th data series
            self._DrawImage(fig, axes[1], image, colorbar_label='...')
            return self._Finish(fig, axes, save_path, dpi)

Generic methods (Image, ImageGrid, Curves) can be called on the axes of another method (ax=...).
"""

import contextlib
import copy
import logging
import os
import re

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cbook
from matplotlib import cycler
from matplotlib import font_manager
from matplotlib import patheffects
from matplotlib import ticker
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from DSH import DLSfuncs
from DSH import CorrModels as CMod

logger = logging.getLogger(__name__)


# Origin's increment lists (see module docstring)
ORIGIN_COLORS = ['#000000', '#FF0000', '#0000FF', '#FF00FF', '#008000', '#000080', '#8000FF',
                 '#800080', '#800000', '#008080', '#0000A0', '#FF8000', '#FF0080', '#404040']
ORIGIN_MARKERS = ['s', 'o', '^', 'v', 'D', '<', '>', 'h', '*', 'p']
MATLAB_COLORS = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F']
# MATLAB does not cycle markers: these follow the order of its list of markers
MATLAB_MARKERS = ['o', '+', '*', 'x', 's', 'd', '^', 'v', '>', '<', 'p', 'h']
MATPLOTLIB_MARKERS = ['o', 's', '^', 'v', 'D', '<', '>', 'p', 'h', '*']

PRESETS = ['origin', 'matlab', 'matplotlib']
_curve_styles = ['markers', 'lines', 'both']

# rcParams of a style: the 'matplotlib' preset takes them from matplotlib.rcParamsDefault
_style_keys = ['font.family', 'font.size', 'axes.labelsize', 'axes.titlesize', 'axes.titleweight',
               'xtick.labelsize', 'ytick.labelsize', 'legend.fontsize', 'mathtext.fontset',
               'text.color', 'axes.labelcolor', 'axes.edgecolor', 'xtick.color', 'ytick.color',
               'axes.linewidth', 'axes.grid', 'axes.prop_cycle', 'axes.spines.top', 'axes.spines.right',
               'xtick.direction', 'ytick.direction', 'xtick.top', 'xtick.bottom', 'ytick.left', 'ytick.right',
               'xtick.minor.top', 'ytick.minor.right', 'xtick.minor.visible', 'ytick.minor.visible',
               'xtick.major.size', 'xtick.minor.size', 'ytick.major.size', 'ytick.minor.size',
               'xtick.major.width', 'xtick.minor.width', 'ytick.major.width', 'ytick.minor.width',
               'lines.linewidth', 'lines.markersize', 'lines.markeredgewidth', 'errorbar.capsize',
               'legend.frameon', 'legend.fancybox', 'legend.shadow', 'legend.framealpha', 'legend.edgecolor',
               'legend.facecolor', 'legend.numpoints', 'patch.linewidth',
               'image.cmap', 'image.interpolation', 'figure.figsize', 'figure.facecolor',
               'savefig.dpi', 'savefig.bbox', 'savefig.facecolor']

_mpl_version = tuple(int(v) for v in re.findall(r'\d+', matplotlib.__version__)[:2])
# matplotlib >= 3.5: layout='constrained'; older versions: constrained_layout=True
_layout_kw = {'layout': 'constrained'} if _mpl_version >= (3, 5) else {'constrained_layout': True}
# keywords of matplotlib.pyplot.figure() setting the layout: if one is given, _layout_kw is not used
_layout_keys = ['layout', 'constrained_layout', 'tight_layout']


def _AvailableFonts(candidates):
    """Installed font families among candidates (str or list of str), in the same order

    Fonts are given to matplotlib by name, not as generic families (e.g. 'sans-serif'), because generic
    families are expanded when the figure is drawn, with the global rcParams (not those of the Plotter)
    """
    if isinstance(candidates, str):
        candidates = [candidates]
    installed = set(f.name for f in font_manager.fontManager.ttflist)
    return [name for name in candidates if name in installed]


def _FontFamily(candidates):
    """First installed font among candidates, followed by DejaVu Sans (always installed with matplotlib,
    and used for the glyphs missing in the first font)"""
    found = _AvailableFonts(candidates)
    if len(found) == 0:
        logger.warning('None of the fonts {0} is installed: DejaVu Sans used'.format(candidates))
        return ['DejaVu Sans']
    return [found[0]] if found[0] == 'DejaVu Sans' else [found[0], 'DejaVu Sans']


def _OriginPreset():
    rc = {'font.family': _FontFamily(['Arial', 'Liberation Sans', 'DejaVu Sans']),
          'axes.titleweight': 'normal', 'mathtext.fontset': 'stixsans',
          'text.color': 'black', 'axes.labelcolor': 'black', 'axes.edgecolor': 'black',
          'xtick.color': 'black', 'ytick.color': 'black',
          'axes.linewidth': 1.5, 'axes.grid': False, 'axes.prop_cycle': cycler(color=ORIGIN_COLORS),
          'axes.spines.top': True, 'axes.spines.right': True,
          'xtick.direction': 'out', 'ytick.direction': 'out',
          'xtick.top': False, 'xtick.bottom': True, 'ytick.left': True, 'ytick.right': False,
          'xtick.minor.top': False, 'ytick.minor.right': False,
          'xtick.major.size': 8.0, 'xtick.minor.size': 4.0, 'ytick.major.size': 8.0, 'ytick.minor.size': 4.0,
          'xtick.major.width': 1.5, 'xtick.minor.width': 1.5, 'ytick.major.width': 1.5, 'ytick.minor.width': 1.5,
          'lines.linewidth': 1.5, 'lines.markersize': 9.0, 'lines.markeredgewidth': 1.0, 'errorbar.capsize': 4.0,
          'legend.frameon': True, 'legend.fancybox': False, 'legend.shadow': False, 'legend.framealpha': 1.0,
          'legend.edgecolor': 'black', 'legend.facecolor': 'white', 'legend.numpoints': 1, 'patch.linewidth': 1.0,
          'image.interpolation': 'nearest', 'figure.figsize': [6.4, 4.8], 'figure.facecolor': 'white',
          'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'}
    font_scale = {'axes.labelsize': 1.0, 'axes.titlesize': 1.0, 'xtick.labelsize': 1.0, 'ytick.labelsize': 1.0,
                  'legend.fontsize': 0.85}
    return {'rc': rc, 'font_size': 18.0, 'font_scale': font_scale, 'markers': list(ORIGIN_MARKERS),
            'filled': True, 'minor_ticks': 1, 'cmap': 'viridis'}


def _MatlabPreset():
    gray = '#262626'  # [0.15 0.15 0.15]
    # Arial first: same metrics as Helvetica, and matplotlib fails to draw some glyphs of the Helvetica.ttc of macOS
    rc = {'font.family': _FontFamily(['Arial', 'Helvetica', 'DejaVu Sans']),
          'axes.titleweight': 'bold', 'mathtext.fontset': 'stixsans',
          'text.color': gray, 'axes.labelcolor': gray, 'axes.edgecolor': gray, 'xtick.color': gray, 'ytick.color': gray,
          'axes.linewidth': 0.5, 'axes.grid': False, 'axes.prop_cycle': cycler(color=MATLAB_COLORS),
          'axes.spines.top': True, 'axes.spines.right': True,
          'xtick.direction': 'in', 'ytick.direction': 'in',
          'xtick.top': True, 'xtick.bottom': True, 'ytick.left': True, 'ytick.right': True,
          'xtick.minor.top': True, 'ytick.minor.right': True,
          'xtick.major.size': 3.5, 'xtick.minor.size': 2.0, 'ytick.major.size': 3.5, 'ytick.minor.size': 2.0,
          'xtick.major.width': 0.5, 'xtick.minor.width': 0.5, 'ytick.major.width': 0.5, 'ytick.minor.width': 0.5,
          'lines.linewidth': 0.5, 'lines.markersize': 6.0, 'lines.markeredgewidth': 0.5, 'errorbar.capsize': 3.0,
          'legend.frameon': True, 'legend.fancybox': False, 'legend.shadow': False, 'legend.framealpha': 1.0,
          'legend.edgecolor': gray, 'legend.facecolor': 'white', 'legend.numpoints': 1, 'patch.linewidth': 0.5,
          'image.interpolation': 'nearest', 'figure.figsize': [5.833, 4.375], 'figure.facecolor': 'white',
          'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white'}
    font_scale = {'axes.labelsize': 1.1, 'axes.titlesize': 1.1, 'xtick.labelsize': 1.0, 'ytick.labelsize': 1.0,
                  'legend.fontsize': 0.9}
    return {'rc': rc, 'font_size': 10.0, 'font_scale': font_scale, 'markers': list(MATLAB_MARKERS),
            'filled': False, 'minor_ticks': 0, 'cmap': 'viridis'}


def _MatplotlibPreset():
    rc = {key: matplotlib.rcParamsDefault[key] for key in _style_keys if key in matplotlib.rcParamsDefault}
    return {'rc': rc, 'font_size': float(rc['font.size']), 'font_scale': {}, 'markers': list(MATPLOTLIB_MARKERS),
            'filled': True, 'minor_ticks': 0, 'cmap': rc['image.cmap']}


def _CurveList(data, name='data'):
    """List of 1D float arrays, one per curve. A 1D array (or list of numbers) is one curve,
    a 2D array has one curve per row, a list of 1D arrays one curve per element"""
    if data is None:
        return None
    if isinstance(data, np.ndarray):
        if data.ndim <= 1:
            return [np.atleast_1d(data).astype(float)]
        return [np.asarray(row, dtype=float) for row in data.reshape(data.shape[0], -1)]
    data = list(data)
    if len(data) == 0:
        raise ValueError('{0} is empty'.format(name))
    if np.ndim(data[0]) == 0:
        return [np.asarray(data, dtype=float)]
    return [np.asarray(d, dtype=float).ravel() for d in data]


def _RootFigure(ax):
    fig = ax.figure
    root = getattr(fig, 'figure', None)  # SubFigure -> its root figure
    return fig if root is None else root


def _AxesList(axes):
    if axes is None:
        return []
    if isinstance(axes, Axes):
        return [axes]
    return [a for a in np.ravel(axes) if isinstance(a, Axes)]


def _FiniteRange(images):
    """Minimum and maximum of the finite (and not masked) values of a list of arrays, (None, None) if there are none"""
    values = [np.ma.compressed(np.ma.masked_invalid(img)) for img in images]
    values = [v for v in values if v.size > 0]
    if len(values) == 0:
        return None, None
    return min(np.min(v) for v in values), max(np.max(v) for v in values)


class _LogMinorFormatter(ticker.LogFormatterSciNotation):
    """Labels of minor ticks on logarithmic axes. When the axis spans less than one decade, matplotlib labels
    the minor ticks 2, 3, 4 and 6 times a power of 10, which overlap with large fonts: here only 2 and 5"""
    def set_locs(self, locs=None):
        super().set_locs(locs)
        if self._sublabels is not None and 1 < len(self._sublabels) < self._base:
            self._sublabels = {1, 2, 5}


def _OpenSource(source):
    """Opens an MIfile or MIstack for reading, if it can be"""
    if hasattr(source, 'OpenForReading'):
        source.OpenForReading()
    return source


def _ReadG2M1File(fpath):
    """Reads a g2-1 file written by ROIproc.AverageG2M1(): columns [tau, g2m1(, err)] for each time interval

    Returns
    -------
    tau, corr :  lists of 1D arrays, one per time interval (rows with tau <= 0, the contrast d0, are excluded)
    err :        list of 1D arrays, or None if the file has no standard errors
    names :      header of each time interval, e.g. 't4.00[2:6]'
    """
    with open(fpath, 'r') as f:
        hdr = f.readline().lstrip('#').strip().split('\t')
    data = np.loadtxt(fpath, delimiter='\t', comments='#', ndmin=2)
    stride = 3 if any(h.endswith('_err') for h in hdr) else 2
    tau, corr, err, names = [], [], [], []
    for i in range(data.shape[1] // stride):
        valid = data[:, i*stride] > 0
        tau.append(data[valid, i*stride])
        corr.append(data[valid, i*stride + 1])
        if stride == 3:
            err.append(data[valid, i*stride + 2])
        name = hdr[i*stride + 1] if len(hdr) > i*stride + 1 else 'curve {0}'.format(i)
        names.append(name[:-4] if name.endswith('_avg') else name)
    return tau, corr, (err if stride == 3 else None), names


def _ReadIavg(fpath):
    """Reads Iavg.dat (or Iavg.dat in folder fpath), written by ROIproc.doSLS()

    Returns
    -------
    Iavg :       2D array [time, ROI]
    times :      1D array, image times
    roi_coords : 2D array [ROI, coordinate]
    coord_names : list of str
    """
    if os.path.isdir(fpath):
        fpath = os.path.join(fpath, 'Iavg.dat')
    with open(fpath, 'r') as f:
        hdr = f.readline().lstrip('#').strip().split('\t')
    time_cols = [i for i, h in enumerate(hdr) if re.match(r'^t[-+]?[\d.]', h)]
    if len(time_cols) == 0:
        raise ValueError('No time column (t...) in the header of ' + str(fpath))
    data = np.loadtxt(fpath, delimiter='\t', comments='#', ndmin=2)
    # coordinate columns: those before the times (the header of files written by
    # ROIproc before version 1.2 may name more coordinates than the file has)
    num_coords = data.shape[1] - len(time_cols)
    if num_coords < 0:
        raise ValueError('{0} columns in {1}, fewer than its {2} times'.format(data.shape[1], fpath, len(time_cols)))
    coord_names = hdr[:min(time_cols[0], num_coords)] + ['coord{0}'.format(i) for i in range(time_cols[0], num_coords)]
    times = np.asarray([float(re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', hdr[i])[0]) for i in time_cols])
    return data[:, num_coords:].T, times, data[:, :num_coords], coord_names


def _ROIFileIndex(fname):
    """ROI and exposure time indexes from a file name like g2m1_ROI003_e00.dat"""
    match = re.search(r'ROI(\d+)_e(\d+)', fname)
    return (int(match.group(1)), int(match.group(2))) if match else (None, None)


class Plotter():
    """Figures of DSH data and analysis results, in a consistent style (see module docstring)"""

    def __init__(self, style='origin'):
        """Initialize Plotter

        Parameters
        ----------
        style : str, style preset: 'origin' (default), 'matlab' or 'matplotlib'
        """
        self.SetStyle(style)

    def __repr__(self):
        return '<Plotter: style {0}>'.format(self._name)

    def __str__(self):
        return ('Plotter, style {0} (font {1} {2} pt, colormap {3})'.format(self._name,
                self._rc['font.family'][0] if isinstance(self._rc['font.family'], list) else self._rc['font.family'],
                self._rc['font.size'], self._cmap))

    # ------------------------------------------------------------------
    # Style configuration
    # ------------------------------------------------------------------

    def SetStyle(self, name):
        """Resets the style of this Plotter to a preset

        Parameters
        ----------
        name : str, 'origin', 'matlab' or 'matplotlib'
        """
        presets = {'origin': _OriginPreset, 'matlab': _MatlabPreset, 'matplotlib': _MatplotlibPreset}
        if name not in presets:
            raise ValueError('Unknown style {0}: available styles are {1}'.format(name, PRESETS))
        preset = presets[name]()
        self._name = name
        self._rc = copy.deepcopy(preset['rc'])
        self._font_scale = dict(preset['font_scale'])
        self._markers = list(preset['markers'])
        self._filled = bool(preset['filled'])
        self._minor_ticks = int(preset['minor_ticks'])
        self.SetFont(size=preset['font_size'])
        self.SetColormap(preset['cmap'])
        self.SetAxes(minor_ticks=self._minor_ticks)

    def GetStyle(self):
        """Returns the style of this Plotter

        Returns
        -------
        dict with keys:
            'name' :        name of the preset the style started from
            'rcParams' :    dict of matplotlib rcParams, applied with matplotlib.rc_context()
            'markers' :     marker cycle (matplotlib marker codes)
            'filled_markers' : bool, filled (True) or open (False) markers
            'minor_ticks' : number of minor ticks between major ticks, on linear axes
            'colormap' :    name of the colormap
        """
        return {'name': self._name, 'rcParams': copy.deepcopy(self._rc), 'markers': list(self._markers),
                'filled_markers': self._filled, 'minor_ticks': self._minor_ticks, 'colormap': self._cmap}

    def SetFont(self, family=None, size=None):
        """Sets the font

        Parameters
        ----------
        family : None (unchanged), str or list of str: font name, or names in order of preference.
                 The first installed one is used
        size :   None (unchanged) or float, font size in points. Axis labels, titles, tick labels and legends
                 keep their size relative to it
        """
        if family is not None:
            self._rc['font.family'] = _FontFamily(family)
        if size is not None:
            self._rc['font.size'] = float(size)
            for key, mult in self._font_scale.items():
                self._rc[key] = round(mult * float(size), 2)

    def SetLines(self, width=None, marker_size=None):
        """Sets the width of data lines and the size of markers

        Parameters
        ----------
        width :       None (unchanged) or float, line width in points
        marker_size : None (unchanged) or float, marker size in points
        """
        if width is not None:
            self._rc['lines.linewidth'] = float(width)
        if marker_size is not None:
            self._rc['lines.markersize'] = float(marker_size)

    def SetMarkers(self, cycle=None, filled=None):
        """Sets the markers of data series

        Parameters
        ----------
        cycle :  None (unchanged) or list of matplotlib marker codes, used in turn for successive data series
        filled : None (unchanged) or bool: filled (True) or open (False) markers
        """
        if cycle is not None:
            if isinstance(cycle, str):
                cycle = [cycle]
            if len(cycle) == 0:
                raise ValueError('Empty marker cycle')
            self._markers = list(cycle)
        if filled is not None:
            self._filled = bool(filled)

    def SetAxes(self, frame_width=None, tick_direction=None, minor_ticks=None, mirror_ticks=None, grid=None):
        """Sets the axes

        Parameters
        ----------
        frame_width :    None (unchanged) or float, width of the axis lines and of the ticks, in points
        tick_direction : None (unchanged), 'in', 'out' or 'inout'
        minor_ticks :    None (unchanged) or int, number of minor ticks between major ticks on linear axes
                         (0: no minor ticks). Logarithmic axes keep the minor ticks of matplotlib
        mirror_ticks :   None (unchanged) or bool, if True ticks are also drawn on the top and right axes
        grid :           None (unchanged) or bool, grid lines at major ticks
        """
        if frame_width is not None:
            self._rc['axes.linewidth'] = float(frame_width)
            for key in ['xtick.major.width', 'xtick.minor.width', 'ytick.major.width', 'ytick.minor.width']:
                self._rc[key] = float(frame_width)
        if tick_direction is not None:
            if tick_direction not in ['in', 'out', 'inout']:
                raise ValueError('tick_direction must be "in", "out" or "inout", not ' + str(tick_direction))
            self._rc['xtick.direction'] = self._rc['ytick.direction'] = tick_direction
        if minor_ticks is not None:
            if int(minor_ticks) < 0:
                raise ValueError('minor_ticks must be >= 0')
            self._minor_ticks = int(minor_ticks)
            self._rc['xtick.minor.visible'] = self._rc['ytick.minor.visible'] = self._minor_ticks > 0
        if mirror_ticks is not None:
            for key in ['xtick.top', 'xtick.minor.top', 'ytick.right', 'ytick.minor.right']:
                self._rc[key] = bool(mirror_ticks)
        if grid is not None:
            self._rc['axes.grid'] = bool(grid)

    def SetColors(self, colors):
        """Sets the colors used in turn for successive data series

        Parameters
        ----------
        colors : list of matplotlib colors (names, '#RRGGBB', RGB tuples)
        """
        if isinstance(colors, str):
            colors = [colors]
        if len(colors) == 0:
            raise ValueError('Empty color list')
        for c in colors:
            if not matplotlib.colors.is_color_like(c):
                raise ValueError('{0} is not a color'.format(c))
        self._rc['axes.prop_cycle'] = cycler(color=list(colors))

    def SetColormap(self, name):
        """Sets the colormap of images

        Parameters
        ----------
        name : str, name of a matplotlib colormap
        """
        plt.get_cmap(name)  # ValueError if it does not exist
        self._cmap = name
        self._rc['image.cmap'] = name

    def SetFigureSize(self, width, height):
        """Sets the size of figures with one panel (figures with several panels are scaled from it)

        Parameters
        ----------
        width, height : float, in inches
        """
        if width <= 0 or height <= 0:
            raise ValueError('Figure size must be positive')
        self._rc['figure.figsize'] = [float(width), float(height)]

    def Context(self):
        """Context manager applying the style of this Plotter (matplotlib.rc_context)

        Usage: ``with plotter.Context(): ax.text(...)``
        """
        return matplotlib.rc_context({k: v for k, v in self._rc.items() if k in matplotlib.rcParams})

    # ------------------------------------------------------------------
    # Helpers for plotting methods
    # ------------------------------------------------------------------

    def _Colors(self):
        return list(self._rc['axes.prop_cycle'].by_key().get('color', ['k']))

    def _FigSize(self, nrows=1, ncols=1):
        width, height = self._rc['figure.figsize']
        if nrows * ncols == 1:
            return (width, height)
        return (0.8 * width * ncols, 0.8 * height * nrows)

    @contextlib.contextmanager
    def _Begin(self, ax=None, nrows=1, ncols=1, figsize=None, flatten=True, **subplots_kw):
        """Opens the style context and yields (fig, axes)

        Parameters
        ----------
        ax :       None: a new figure is created, with nrows x ncols panels.
                   Otherwise, existing axes: one Axes, or a sequence of at least nrows*ncols Axes
        figsize :  None (default size of the style, scaled for several panels) or (width, height) in inches
        flatten :  if True, several axes are yielded as a 1D array
        subplots_kw : other arguments of plt.subplots(). Layout keywords (layout, constrained_layout,
                   tight_layout) replace the constrained layout of the style

        Yields
        ------
        fig :  figure (the root figure of ax, if ax is given)
        axes : one Axes if nrows*ncols==1, otherwise an array of Axes

        If the method raises an exception, the figure created here is closed
        """
        num_panels = nrows * ncols
        with self.Context():
            if ax is None:
                kw = {} if any(key in subplots_kw for key in _layout_keys) else dict(_layout_kw)
                kw.update(subplots_kw)
                fig, axes = plt.subplots(nrows, ncols, figsize=self._FigSize(nrows, ncols) if figsize is None else figsize, **kw)
                if flatten and num_panels > 1:
                    axes = np.ravel(axes)
            else:
                ax_list = _AxesList(ax)
                if len(ax_list) < num_panels:
                    raise ValueError('{0} axes given, {1} needed'.format(len(ax_list), num_panels))
                fig = _RootFigure(ax_list[0])
                if num_panels == 1:
                    axes = ax_list[0]
                else:
                    axes = np.asarray(ax_list[:num_panels], dtype=object) if flatten else ax
            try:
                yield fig, axes
            except Exception:
                if ax is None:
                    plt.close(fig)
                raise

    def _StyleAxes(self, ax):
        """Sets on ax the tick and frame properties of the style, and minor ticks on linear axes
        (they are fixed on the axes, so that they hold when the figure is drawn out of the style context)"""
        rc = self._rc
        for axis, scale in [(ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())]:
            if scale == 'linear':
                axis.set_minor_locator(ticker.AutoMinorLocator(self._minor_ticks + 1) if self._minor_ticks > 0 else ticker.NullLocator())
            elif scale == 'log':
                axis.set_minor_formatter(_LogMinorFormatter(10.0, labelOnlyBase=False))
        defaults = matplotlib.rcParamsDefault
        def _get(key):
            return rc.get(key, defaults.get(key, True))
        for name, sides in [('x', ('bottom', 'top')), ('y', ('left', 'right'))]:
            for which in ['major', 'minor']:
                show = {sides[0]: _get(name + 'tick.' + sides[0]),
                        sides[1]: _get(name + 'tick.' + sides[1]) and (which == 'major' or _get(name + 'tick.minor.' + sides[1]))}
                ax.tick_params(axis=name, which=which, direction=_get(name + 'tick.direction'),
                               length=_get(name + 'tick.' + which + '.size'), width=_get(name + 'tick.' + which + '.width'), **show)
        for spine in ax.spines.values():
            spine.set_linewidth(_get('axes.linewidth'))

    def _Finish(self, fig, axes, save_path=None, dpi=None):
        """Styles the axes, saves the figure if save_path is given, and returns (fig, axes)

        Parameters
        ----------
        fig :       figure
        axes :      Axes or array of Axes drawn by the method (colorbars excluded)
        save_path : None, or path of the image file (format from its extension)
        dpi :       None (savefig.dpi of the style) or resolution of the saved image
        """
        for ax in _AxesList(axes):
            self._StyleAxes(ax)
        if save_path is not None:
            folder = os.path.dirname(os.path.abspath(save_path))
            if not os.path.isdir(folder):
                os.makedirs(folder)
            kw = {} if dpi is None else {'dpi': dpi}
            with self.Context():
                fig.savefig(save_path, **kw)
            logger.info('Figure saved to {0}'.format(save_path))
        return fig, axes

    def _SeriesKw(self, idx, style='markers', **kw):
        """Keyword arguments of ax.plot() for the idx-th data series: color and marker of the style

        Parameters
        ----------
        idx :   int, index of the data series
        style : 'markers', 'lines' or 'both'
        kw :    keyword arguments of ax.plot(), overriding the style
        """
        if style not in _curve_styles:
            raise ValueError('style must be one of {0}, not {1}'.format(_curve_styles, style))
        kw = cbook.normalize_kwargs(kw, Line2D)  # aliases (ls, c, mfc...) -> full names
        colors = self._Colors()
        res = {'color': colors[idx % len(colors)]}
        if style in ['markers', 'both']:
            res['marker'] = self._markers[idx % len(self._markers)]
        res['linestyle'] = 'none' if style == 'markers' else '-'
        res.update(kw)
        if 'marker' in res and 'markerfacecolor' not in kw:
            res['markerfacecolor'] = res['color'] if self._filled else 'none'
        return res

    def _PlotSeries(self, ax, x, y, idx, style='markers', err=None, label=None, xscale='linear', yscale='linear', **kw):
        """Plots one data series (with error bars if err is not None) in the style of the idx-th series.
        Points that cannot be shown on logarithmic axes (<= 0) are replaced by NaN: lines are interrupted there

        Returns
        -------
        the matplotlib artist (Line2D, or ErrorbarContainer)
        """
        x, y = np.array(x, dtype=float).ravel(), np.array(y, dtype=float).ravel()
        if len(x) != len(y):
            raise ValueError('x and y have different lengths ({0} and {1})'.format(len(x), len(y)))
        hide = np.zeros(len(x), dtype=bool)
        with np.errstate(invalid='ignore'):
            if xscale == 'log':
                hide |= x <= 0
            if yscale == 'log':
                hide |= y <= 0
        x[hide], y[hide] = np.nan, np.nan  # not drawn, and lines are interrupted there
        pkw = self._SeriesKw(idx, style, **kw)
        if err is None:
            return ax.plot(x, y, label=label, **pkw)[0]
        return ax.errorbar(x, y, yerr=np.asarray(err, dtype=float), label=label, **pkw)

    def _DrawImage(self, fig, ax, data, extent=None, cmap=None, vmin=None, vmax=None, colorbar=True,
                   colorbar_label=None, **imshow_kw):
        """Shows a 2D array on ax (row 0 at the top), with a colorbar

        Returns
        -------
        im :   AxesImage
        cbar : Colorbar, or None
        """
        kw = {'cmap': self._cmap if cmap is None else cmap, 'vmin': vmin, 'vmax': vmax, 'extent': extent,
              'origin': 'upper', 'interpolation': self._rc.get('image.interpolation', 'nearest')}
        kw.update(imshow_kw)
        im = ax.imshow(np.asanyarray(data), **kw)
        cbar = None
        if colorbar:
            cbar = self._Colorbar(fig, ax, im, colorbar_label)
        return im, cbar

    @staticmethod
    def _Colorbar(fig, ax, mappable, label=None):
        """Colorbar on the right of ax, as high as the image drawn in it (an inset axes follows the box
        of an image with equal aspect ratio, whereas fig.colorbar(ax=ax) takes the height of the whole axes)"""
        aspect = ax.get_aspect()
        if aspect == 'auto' or not hasattr(mappable, 'get_extent'):
            ratio = 1.0  # the image fills the axes
        else:
            x0, x1, y0, y1 = mappable.get_extent()
            aspect = 1.0 if aspect == 'equal' else float(aspect)
            ratio = max(1.0, aspect * abs(y1 - y0) / max(abs(x1 - x0), 1e-12))  # height/width of the image box
        cax = ax.inset_axes([1.0 + 0.03 * ratio, 0.0, 0.05 * ratio, 1.0])
        cbar = fig.colorbar(mappable, cax=cax)
        if label is not None:
            cbar.set_label(label)
        return cbar

    @staticmethod
    def _Labels(ax, xlabel=None, ylabel=None, title=None):
        if xlabel is not None:
            ax.set_xlabel(xlabel)
        if ylabel is not None:
            ax.set_ylabel(ylabel)
        if title is not None:
            ax.set_title(title)

    # ------------------------------------------------------------------
    # Generic figures
    # ------------------------------------------------------------------

    def Figure(self, nrows=1, ncols=1, figsize=None, save_path=None, dpi=None, **subplots_kw):
        """Empty figure in the style of this Plotter, to be filled by plotting methods (ax=...)

        Text and artists added outside of the plotting methods take the global matplotlib style:
        add them in a ``with plotter.Context():`` block to have the style of this Plotter.

        Parameters
        ----------
        nrows, ncols : number of rows and columns of panels
        figsize :      None (default size of the style, scaled for several panels) or (width, height) in inches
        save_path :    None or path of the image file (empty figure: usually saved later, fig.savefig())
        dpi :          resolution of the saved image (default: savefig.dpi of the style)
        subplots_kw :  other arguments of matplotlib.pyplot.subplots() (e.g. sharex=True)

        Returns
        -------
        fig, axes : as matplotlib.pyplot.subplots() (one Axes, or array of Axes)
        """
        with self._Begin(None, nrows, ncols, figsize=figsize, flatten=False, **subplots_kw) as (fig, axes):
            return self._Finish(fig, axes, save_path, dpi)

    def Image(self, data, extent=None, cmap=None, vmin=None, vmax=None, colorbar=True, colorbar_label=None,
              xlabel=None, ylabel=None, title=None, ax=None, save_path=None, dpi=None, **imshow_kw):
        """Shows a 2D array as an image (row 0 at the top)

        Parameters
        ----------
        data :           2D array
        extent :         None (pixel indexes) or [x_left, x_right, y_bottom, y_top], as in matplotlib.pyplot.imshow()
        cmap :           None (colormap of the style) or name of a matplotlib colormap
        vmin, vmax :     None (data range) or limits of the color scale
        colorbar :       if True, show a colorbar
        colorbar_label : label of the colorbar
        xlabel, ylabel, title : labels
        ax :             None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        imshow_kw :      other arguments of matplotlib.pyplot.imshow()

        Returns
        -------
        fig, ax
        """
        data = np.asanyarray(data)
        if data.ndim != 2:
            raise ValueError('Image needs a 2D array, not an array of shape {0}'.format(data.shape))
        with self._Begin(ax) as (fig, ax):
            self._DrawImage(fig, ax, data, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, colorbar=colorbar,
                            colorbar_label=colorbar_label, **imshow_kw)
            self._Labels(ax, xlabel, ylabel, title)
            return self._Finish(fig, ax, save_path, dpi)

    def ImageGrid(self, images, titles=None, ncols=None, cmap=None, vmin=None, vmax=None, same_scale=False,
                  colorbar=True, colorbar_label=None, extent=None, ax=None, save_path=None, dpi=None, **imshow_kw):
        """Shows several 2D arrays side by side

        Parameters
        ----------
        images :     list of 2D arrays (or 3D array, one image per element of the first axis)
        titles :     None or list of str, one per image
        ncols :      number of columns (default: min(number of images, 4))
        cmap :       None (colormap of the style) or name of a matplotlib colormap
        vmin, vmax : None or limits of the color scale (same for all images)
        same_scale : if True, all images share the same color scale (range of all images, unless vmin, vmax
                     are given) and one colorbar, next to the last image. Otherwise each image has its own colorbar
        colorbar :   if True, show colorbars
        colorbar_label : label of the colorbar(s)
        extent :     None or [x_left, x_right, y_bottom, y_top], same for all images
        ax :         None (new figure) or sequence of at least as many Axes as images
        save_path, dpi : save the figure, with this resolution
        imshow_kw :  other arguments of matplotlib.pyplot.imshow()

        Returns
        -------
        fig, axes : axes is a 1D array of Axes, one per panel (panels beyond the number of images are hidden)
        """
        images = [np.asanyarray(img) for img in images]
        num_img = len(images)
        if num_img == 0:
            raise ValueError('No image to show')
        if titles is not None and len(titles) != num_img:
            raise ValueError('{0} titles for {1} images'.format(len(titles), num_img))
        ncols = min(num_img, 4) if ncols is None else int(ncols)
        nrows = int(np.ceil(num_img / ncols))
        if same_scale:
            data_min, data_max = _FiniteRange(images)
            vmin = data_min if vmin is None else vmin
            vmax = data_max if vmax is None else vmax
        if ax is not None:
            nrows, ncols = 1, num_img
        with self._Begin(ax, nrows, ncols) as (fig, axes):
            ax_list = _AxesList(axes)
            im = None
            for i, img in enumerate(images):
                im, _ = self._DrawImage(fig, ax_list[i], img, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax,
                                        colorbar=(colorbar and not same_scale), colorbar_label=colorbar_label, **imshow_kw)
                if titles is not None:
                    ax_list[i].set_title(titles[i])
            for extra_ax in ax_list[num_img:]:
                extra_ax.set_visible(False)
            if colorbar and same_scale:
                self._Colorbar(fig, ax_list[num_img - 1], im, colorbar_label)
            self._Finish(fig, ax_list[:num_img], save_path, dpi)
            return fig, np.asarray(ax_list, dtype=object)

    def Curves(self, x, ys, labels=None, errors=None, style='markers', xscale=None, yscale=None,
               xlabel=None, ylabel=None, title=None, legend=None, xlim=None, ylim=None,
               ax=None, save_path=None, dpi=None, **plot_kw):
        """Plots one or several curves y(x), with the colors and markers of the style

        Parameters
        ----------
        x :        1D array (same x for all curves), list of 1D arrays or 2D array (one per curve),
                   or None (indexes of y)
        ys :       1D array (one curve), list of 1D arrays or 2D array (one curve per row)
        labels :   None or list of str, one per curve (str: one curve)
        errors :   None, or error bars with the same structure as ys
        style :    'markers' (default), 'lines' or 'both'
        xscale, yscale : 'linear', 'log', or None (default): linear on a new figure, unchanged on the axes ax.
                   Points <= 0 are not shown on logarithmic axes
        xlabel, ylabel, title : labels
        legend :   None (legend if labels are given), True or False
        xlim, ylim : None or [min, max]
        ax :       None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        plot_kw :  other arguments of matplotlib.pyplot.plot() (or errorbar()), for all curves

        Returns
        -------
        fig, ax
        """
        y_list = _CurveList(ys, 'ys')
        if x is None:
            x_list = [np.arange(len(y)) for y in y_list]
        else:
            x_list = _CurveList(x, 'x')
            if len(x_list) == 1:
                x_list = x_list * len(y_list)
            elif len(x_list) != len(y_list):
                raise ValueError('{0} x arrays for {1} curves'.format(len(x_list), len(y_list)))
        err_list = _CurveList(errors, 'errors')
        if err_list is not None and len(err_list) != len(y_list):
            raise ValueError('{0} error arrays for {1} curves'.format(len(err_list), len(y_list)))
        if isinstance(labels, str):
            labels = [labels]
        if labels is not None and len(labels) != len(y_list):
            raise ValueError('{0} labels for {1} curves'.format(len(labels), len(y_list)))
        new_axes = ax is None
        with self._Begin(ax) as (fig, ax):
            if xscale is None:
                xscale = 'linear' if new_axes else ax.get_xscale()
            if yscale is None:
                yscale = 'linear' if new_axes else ax.get_yscale()
            ax.set_xscale(xscale)
            ax.set_yscale(yscale)
            for i in range(len(y_list)):
                self._PlotSeries(ax, x_list[i], y_list[i], i, style, err=None if err_list is None else err_list[i],
                                 label=None if labels is None else labels[i], xscale=xscale, yscale=yscale, **plot_kw)
            if xlim is not None:
                ax.set_xlim(xlim)
            if ylim is not None:
                ax.set_ylim(ylim)
            self._Labels(ax, xlabel, ylabel, title)
            if (labels is not None) if legend is None else legend:
                ax.legend()
            return self._Finish(fig, ax, save_path, dpi)

    # ------------------------------------------------------------------
    # MIfile, MIstack
    # ------------------------------------------------------------------

    def MIImage(self, mi_source, img_idx=0, crop_roi=None, physical_units=False, length_units=None, cmap=None,
                vmin=None, vmax=None, colorbar=True, colorbar_label='intensity', title=None,
                ax=None, save_path=None, dpi=None, **imshow_kw):
        """Shows one image of an MIfile or MIstack

        Parameters
        ----------
        mi_source :      MIfile or MIstack (images numbered from the beginning of the stack)
        img_idx :        index of the image
        crop_roi :       None (full image) or [topleftx, toplefty, width, height] (width, height can be -1)
        physical_units : if True, axes in physical units (pixel size from the metadata, px_size),
                         otherwise in pixels. Axes show coordinates in the full image, also for a cropped image
        length_units :   None or str, units of px_size, for the axis labels (e.g. 'um')
        cmap, vmin, vmax, colorbar, colorbar_label : color scale, as in Image()
        title :          None (no title) or str
        ax :             None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        imshow_kw :      other arguments of matplotlib.pyplot.imshow()

        Returns
        -------
        fig, ax
        """
        _OpenSource(mi_source)
        img = np.asarray(mi_source.GetImage(img_idx, cropROI=crop_roi))
        if crop_roi is None:
            x0, y0 = 0, 0
        else:
            roi = mi_source.ValidateROI(crop_roi)
            x0, y0 = int(roi[0]), int(roi[1])
        px = mi_source.GetPixelSize() if physical_units else 1.0
        extent = [(x0 - 0.5) * px, (x0 + img.shape[1] - 0.5) * px, (y0 + img.shape[0] - 0.5) * px, (y0 - 0.5) * px]
        if physical_units:
            units = '' if length_units is None else ' [{0}]'.format(length_units)
            xlabel, ylabel = 'x' + units, 'y' + units
        else:
            xlabel, ylabel = 'x [px]', 'y [px]'
        return self.Image(img, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, colorbar=colorbar,
                          colorbar_label=colorbar_label, xlabel=xlabel, ylabel=ylabel, title=title,
                          ax=ax, save_path=save_path, dpi=dpi, **imshow_kw)

    def MITimetrace(self, mifile, px_locs, z_range=None, physical_units=True, labels=None, style='lines',
                    xlabel=None, ylabel='intensity', title=None, ax=None, save_path=None, dpi=None, **plot_kw):
        """Intensity of a few pixels of an MIfile as a function of time

        Parameters
        ----------
        mifile :         MIfile
        px_locs :        pixel location (row, col), or list of pixel locations
        z_range :        None (all images) or [start, stop, step] of image indexes
        physical_units : if True, time in seconds (from the fps of the metadata), otherwise image index
        labels :         None ('(row, col)') or list of str, one per pixel
        style :          'lines' (default), 'markers' or 'both'
        xlabel, ylabel, title : labels (xlabel default: according to physical_units)
        ax :             None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        plot_kw :        other arguments of matplotlib.pyplot.plot()

        Returns
        -------
        fig, ax
        """
        if np.ndim(px_locs) == 1:
            px_locs = [px_locs]
        px_locs = [tuple(int(v) for v in loc) for loc in px_locs]
        _OpenSource(mifile)
        z_idx = np.arange(*[int(v) for v in mifile.Validate_zRange(z_range)])
        traces = np.atleast_2d(mifile.GetTimetraces(px_locs, zRange=z_range))
        t = z_idx / mifile.GetFPS() if physical_units else z_idx
        if xlabel is None:
            xlabel = 't [s]' if physical_units else 'image index'
        if labels is None:
            labels = ['({0}, {1})'.format(*loc) for loc in px_locs]
        return self.Curves(t, traces, labels=labels, style=style, xlabel=xlabel, ylabel=ylabel, title=title,
                           ax=ax, save_path=save_path, dpi=dpi, **plot_kw)

    # ------------------------------------------------------------------
    # CorrMaps
    # ------------------------------------------------------------------

    @staticmethod
    def _CorrMapsTiming(corr_maps):
        """(frame rate of the maps, images between frames, first image) of a CorrMaps object"""
        fps = corr_maps.GetCorrMaps().GetFPS()
        img_range = getattr(corr_maps, 'imgRange', None)
        if img_range is None:
            return fps, 1, 0
        return fps, int(img_range[2]), int(img_range[0])

    def CorrMap(self, corr_maps, lag, frame=0, physical_units=False, length_units=None, cmap=None, vmin=None, vmax=None,
                colorbar=True, colorbar_label=None, title=None, ax=None, save_path=None, dpi=None, **imshow_kw):
        """Shows a correlation map: correlation between images at one time and one time delay

        Parameters
        ----------
        corr_maps :      CorrMaps (maps already computed)
        lag :            time delay, in images (an element of corr_maps.lagList, or 0 for the contrast d0)
        frame :          index of the frame (time) in the correlation maps
        physical_units : if True, axes in physical units (px_size of the maps), otherwise in pixels of the maps
        length_units :   None or str, units of px_size, for the axis labels
        cmap :           None (colormap of the style) or name of a matplotlib colormap
        vmin, vmax :     limits of the color scale. None: 0 and 1 for correlations (lag > 0), data range for d0
        colorbar :       if True, show a colorbar
        colorbar_label : None (default label) or str
        title :          None (no title) or str
        ax :             None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        imshow_kw :      other arguments of matplotlib.pyplot.imshow()

        Returns
        -------
        fig, ax
        """
        cmaps = corr_maps.GetCorrMaps()
        lags = list(cmaps.MIindexes())
        if lag not in lags:
            raise ValueError('No correlation map for lag {0}: available lags are {1}'.format(lag, lags))
        img = np.asarray(_OpenSource(cmaps).GetImage(frame, MI_idx=lags.index(lag)))
        if lag != 0:
            vmin = 0.0 if vmin is None else vmin
            vmax = 1.0 if vmax is None else vmax
        if colorbar_label is None:
            colorbar_label = r'contrast $d_0$' if lag == 0 else r'$c_I(\tau={0})$'.format(lag)
        px = cmaps.GetPixelSize() if physical_units else 1.0
        extent = [-0.5 * px, (img.shape[1] - 0.5) * px, (img.shape[0] - 0.5) * px, -0.5 * px]
        if physical_units:
            units = '' if length_units is None else ' [{0}]'.format(length_units)
            xlabel, ylabel = 'x' + units, 'y' + units
        else:
            xlabel, ylabel = 'x [px]', 'y [px]'
        return self.Image(img, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, colorbar=colorbar,
                          colorbar_label=colorbar_label, xlabel=xlabel, ylabel=ylabel, title=title,
                          ax=ax, save_path=save_path, dpi=dpi, **imshow_kw)

    def CorrTimetrace(self, corr_maps, px_loc, times=None, lags=None, physical_units=True, style='both',
                      xscale='log', labels=None, xlabel=None, ylabel=r'$c_I(t, \tau)$', title=None,
                      ax=None, save_path=None, dpi=None, **plot_kw):
        """Correlation of one pixel as a function of the time delay, at a few times

        Parameters
        ----------
        corr_maps :      CorrMaps (maps already computed)
        px_loc :         pixel location (row, col) in the correlation maps
        times :          None (4 frames evenly spaced) or list of frame indexes
        lags :           None (all lags of the maps) or list of lags, in images. Lag 0 (d0) is not shown
        physical_units : if True, delays and times in seconds (from the fps of the maps), otherwise in images and frames
        style :          'both' (default), 'markers' or 'lines'
        xscale :         'log' (default) or 'linear'
        labels :         None (times) or list of str, one per time
        xlabel, ylabel, title : labels (xlabel default: according to physical_units)
        ax :             None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        plot_kw :        other arguments of matplotlib.pyplot.plot()

        Returns
        -------
        fig, ax
        """
        corr, tvalues, lag_list, _ = corr_maps.GetCorrTimetrace([tuple(px_loc)], lagList=lags, returnCoords=True)
        lag_list = np.asarray(lag_list)
        corr = np.asarray(corr, dtype=float).reshape(len(lag_list), len(tvalues))  # [lag, time], also if squeezed
        keep = lag_list != 0
        corr, lag_list = corr[keep], lag_list[keep]
        if len(lag_list) == 0:
            raise ValueError('No time delay > 0 to show')
        if times is None:
            times = np.unique(np.linspace(0, len(tvalues) - 1, min(4, len(tvalues))).astype(int))
        fps, step, start = self._CorrMapsTiming(corr_maps)
        if physical_units:
            delays = lag_list / (fps * step)
            if labels is None:
                labels = ['t = {0:.3g} s'.format((start + tvalues[t] * step) / (fps * step)) for t in times]
            xlabel = r'$\tau$ [s]' if xlabel is None else xlabel
        else:
            delays = lag_list
            if labels is None:
                labels = ['frame {0}'.format(tvalues[t]) for t in times]
            xlabel = r'$\tau$ [images]' if xlabel is None else xlabel
        return self.Curves(delays, [corr[:, t] for t in times], labels=labels, style=style, xscale=xscale,
                           xlabel=xlabel, ylabel=ylabel, title=title, ax=ax, save_path=save_path, dpi=dpi, **plot_kw)

    # ------------------------------------------------------------------
    # CorrModels, RateMaps, RatioMaps
    # ------------------------------------------------------------------

    def CorrModels(self, models, displ=None, q=1.0, labels=None, style='lines', xlabel=r'$D$', ylabel=r'$c_I$',
                   title=None, legend=None, ax=None, save_path=None, dpi=None, **plot_kw):
        """Correlation models of CorrModels (CorrModels.CorrModel) as a function of the decay D

        Parameters
        ----------
        models :  model (CorrModel, or its name), or list of models. A model with the values of its parameters is
                  a tuple (model, {name: value}), e.g. ('strexp', {'beta': 0.6})
        displ :   None (q*D from 0 to 10) or 1D array of decays D
        q :       scattering vector
        labels :  None (name of the model and values of its parameters) or list of str, one per model
        style :   'lines' (default), 'markers' or 'both'
        xlabel, ylabel, title : labels
        legend :  None (legend if there are several models), True or False
        ax :      None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        plot_kw : other arguments of matplotlib.pyplot.plot()

        Returns
        -------
        fig, ax
        """
        if isinstance(models, (str, tuple, CMod.CorrModel)):
            models = [models]
        specs = []
        for cur in models:
            model, values = (cur[0], dict(cur[1])) if isinstance(cur, tuple) else (cur, {})
            specs.append((CMod.CorrModel(model), values))
        displ = np.linspace(0.0, 10.0 / q, 501) if displ is None else np.asarray(displ, dtype=float)
        if labels is None:
            labels = [model.name + ''.join(', {0}={1:g}'.format(k, v) for k, v in values.items()) for model, values in specs]
        ys = [model(displ, q, **values) for model, values in specs]
        return self.Curves(displ, ys, labels=labels, style=style, xlabel=xlabel, ylabel=ylabel, title=title,
                           legend=(len(specs) > 1) if legend is None else legend, ax=ax, save_path=save_path, dpi=dpi,
                           **plot_kw)

    def RateFit(self, result, times=None, dt=1.0, reference=None, reference_label='reference', errors=True,
                xlabel='time', ylabel='rate', title=None, ax=None, save_path=None, dpi=None):
        """Result of a quasi-stationary analysis (CorrModels.rate_timetrace() with full_output=True, or
        RateMaps.ProcessPixels() of one pixel): the rate as a function of time, and the time delays fitted

        Parameters
        ----------
        result :    dict given by rate_timetrace(full_output=True) for one correlation timetrace,
                    or by RateMaps.ProcessPixels() for one pixel
        times :     None or 1D array, time of every sample. None: index of the sample times dt
                    (for RateMaps.ProcessPixels(): frame of the correlation maps, its 'times', times dt)
        dt :        time between samples, if times is None. The delays are shown in units of dt
        reference : None, or 1D array of rates at the same times (e.g. the true rate), shown as a line
        reference_label : label of the reference
        errors :    if True, error bars on the rate ('rate_err')
        xlabel, ylabel, title : labels of the panel of the rate (xlabel: also of the panel of the delays)
        ax :        None (new figure) or sequence of 2 Axes
        save_path, dpi : save the figure, with this resolution

        Returns
        -------
        fig, axes : array of 2 Axes, the rate and the delays fitted at every time (black). The delays are signed:
                    negative for correlations with earlier times, c(t-tau, t)
        """
        rate, mask = np.asarray(result['rate'], dtype=float), np.asarray(result['mask'])
        if rate.ndim == 2:
            if rate.shape[0] != 1:
                raise ValueError('RateFit shows the result of one timetrace or pixel ({0} given)'.format(rate.shape[0]))
            rate, mask = rate[0], mask[0]
        err = None
        if errors and result.get('rate_err', None) is not None:
            err = np.asarray(result['rate_err'], dtype=float).reshape(rate.shape)
        if times is None:
            times = (np.asarray(result['times']) if 'times' in result else np.arange(len(rate))) * dt
        times = np.asarray(times, dtype=float)
        signed = np.where(np.asarray(result['lag_flip'], dtype=bool), -1.0, 1.0) * np.asarray(result['lags'], dtype=float) * dt
        with self._Begin(ax, 2, 1, sharex=True) as (fig, axes):
            if reference is not None:
                self._PlotSeries(axes[0], times, reference, 0, 'lines', label=reference_label)
            self._PlotSeries(axes[0], times, rate, 1, 'markers', err=err, label='fit')
            axes[0].legend()
            self._Labels(axes[0], None, ylabel, title)
            # one cell per sample time (also if times are not equally spaced) and per delay, first delay at the top
            if len(times) > 1:
                mid = 0.5 * (times[1:] + times[:-1])
                t_edges = np.concatenate([[2 * times[0] - mid[0]], mid, [2 * times[-1] - mid[-1]]])
            else:
                t_edges = np.asarray([times[0] - 0.5, times[0] + 0.5])
            axes[1].pcolormesh(t_edges, np.arange(len(signed) + 1) - 0.5, mask.astype(float), cmap='Greys',
                               vmin=0, vmax=1, shading='flat')
            axes[1].set_ylim(len(signed) - 0.5, -0.5)
            ticks = np.unique(np.round(np.linspace(0, len(signed) - 1, min(len(signed), 7))).astype(int))
            axes[1].set_yticks(ticks)
            axes[1].set_yticklabels(['{0:+.3g}'.format(signed[i]) for i in ticks])
            self._Labels(axes[1], xlabel, 'delays fitted')
            return self._Finish(fig, axes, save_path, dpi)

    @staticmethod
    def _MapExtent(img, px_size, physical_units, length_units):
        """extent (pixel centers at integer coordinates, row 0 at the top) and axis labels of a map"""
        px = px_size if physical_units else 1.0
        extent = [-0.5 * px, (img.shape[1] - 0.5) * px, (img.shape[0] - 0.5) * px, -0.5 * px]
        if physical_units:
            units = '' if length_units is None else ' [{0}]'.format(length_units)
            return extent, 'x' + units, 'y' + units
        return extent, 'x [px]', 'y [px]'

    @staticmethod
    def _RateMapsTimes(rate_maps, num_frames):
        """Times (s) of the frames of the maps of RateMaps: image of every frame / frame rate of the images"""
        fps = rate_maps.GetFPS()  # loads the metadata (validated t_range)
        img_range, t_range = rate_maps.corr_maps.imgRange, rate_maps.tRange
        img_fps = fps * t_range[2] * img_range[2]
        frames = t_range[0] + np.arange(num_frames) * t_range[2]
        return (img_range[0] + frames * img_range[2]) / img_fps

    def RateMap(self, rate_maps, frame=0, name='rate', physical_units=False, length_units=None, cmap=None,
                vmin=None, vmax=None, colorbar=True, colorbar_label=None, title=None, ax=None, save_path=None, dpi=None,
                **imshow_kw):
        """Shows one frame of the maps computed by RateMaps

        Parameters
        ----------
        rate_maps :      RateMaps (maps already computed)
        frame :          index of the frame (time) in the maps (0 for parameters fitted with mode 'pixel')
        name :           'rate' (default), 'offset', 'rate_err', 'offset_err', 'rss', 'displ' (see
                         RateMaps.CalcDisplacements()), or a parameter of the model fitted with mode 'free' or 'pixel',
                         or its error ('<name>_err'): see RateMaps.GetMaps()
        physical_units : if True, axes in physical units (px_size of the maps), otherwise in pixels of the maps
        length_units :   None or str, units of px_size, for the axis labels
        cmap, vmin, vmax, colorbar : color scale, as in Image()
        colorbar_label : None (name) or str
        title :          None (no title) or str
        ax :             None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        imshow_kw :      other arguments of matplotlib.pyplot.imshow()

        Returns
        -------
        fig, ax
        """
        mifile = rate_maps.GetMaps(name)
        try:
            _OpenSource(mifile)
            img = np.asarray(mifile.GetImage(frame), dtype=float)
        finally:
            mifile.Close()
        extent, xlabel, ylabel = self._MapExtent(img, rate_maps.GetPixelSize(), physical_units, length_units)
        return self.Image(img, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, colorbar=colorbar,
                          colorbar_label=name if colorbar_label is None else colorbar_label, xlabel=xlabel, ylabel=ylabel,
                          title=title, ax=ax, save_path=save_path, dpi=dpi, **imshow_kw)

    def RateTimetrace(self, rate_maps, px_locs, name='rate', errors=False, physical_units=True, labels=None,
                      style='markers', xlabel=None, ylabel=None, title=None, ax=None, save_path=None, dpi=None, **plot_kw):
        """Values of the maps computed by RateMaps at a few pixels, as a function of time

        Parameters
        ----------
        rate_maps :      RateMaps (maps already computed)
        px_locs :        pixel location (row, col) in the maps, or list of pixel locations
        name :           map (see RateMap())
        errors :         if True, error bars from the map of the errors ('rate_err' for 'rate', '<name>_err' otherwise)
        physical_units : if True, time in seconds (time of the images correlated), otherwise frame index of the maps
        labels :         None ('(row, col)') or list of str, one per pixel
        style :          'markers' (default), 'lines' or 'both'
        xlabel, ylabel, title : labels (default: according to physical_units, and name)
        ax :             None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        plot_kw :        other arguments of matplotlib.pyplot.plot() (or errorbar())

        Returns
        -------
        fig, ax
        """
        if np.ndim(px_locs) == 1:
            px_locs = [px_locs]
        px_locs = [tuple(int(v) for v in loc) for loc in px_locs]

        def _traces(map_name):
            mifile = rate_maps.GetMaps(map_name)
            try:
                return np.atleast_2d(np.asarray(mifile.GetTimetraces(px_locs), dtype=float))
            finally:
                mifile.Close()
        traces = _traces(name)
        err = None
        if errors:
            err = _traces('rate_err' if name == 'rate' else name + '_err')
        num_frames = traces.shape[1]
        if physical_units:
            t = self._RateMapsTimes(rate_maps, num_frames)
            xlabel = 't [s]' if xlabel is None else xlabel
        else:
            t = np.arange(num_frames)
            xlabel = 'frame' if xlabel is None else xlabel
        if labels is None:
            labels = ['({0}, {1})'.format(*loc) for loc in px_locs]
        return self.Curves(t, traces, labels=labels, errors=err, style=style, xlabel=xlabel,
                           ylabel=name if ylabel is None else ylabel, title=title, ax=ax, save_path=save_path, dpi=dpi,
                           **plot_kw)

    def RatioMap(self, ratio_maps, lag, frame=0, physical_units=False, length_units=None, cmap=None, vmin=None,
                 vmax=None, colorbar=True, colorbar_label=None, title=None, ax=None, save_path=None, dpi=None, **imshow_kw):
        """Shows one frame of the maps computed by RatioMaps, for one time delay

        Parameters
        ----------
        ratio_maps :     RatioMaps (maps already computed)
        lag :            time delay, in images (one of the lags of the ratio maps)
        frame :          index of the frame (time) in the maps
        physical_units : if True, axes in physical units (px_size of the maps), otherwise in pixels of the maps
        length_units :   None or str, units of px_size, for the axis labels
        cmap, vmin, vmax, colorbar : color scale, as in Image()
        colorbar_label : None (according to the output of RatioMaps: mean square displacement with q_values,
                         logarithm of the ratio, or ratio) or str
        title :          None (no title) or str
        ax :             None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        imshow_kw :      other arguments of matplotlib.pyplot.imshow()

        Returns
        -------
        fig, ax
        """
        stack = ratio_maps.GetMaps()
        lags = list(stack.IdxList)
        if lag not in lags:
            raise ValueError('No ratio map for lag {0}: available lags are {1}'.format(lag, lags))
        img = np.asarray(_OpenSource(stack).GetImage(frame, MI_idx=lags.index(lag)), dtype=float)
        if colorbar_label is None:
            if not ratio_maps.log:
                colorbar_label = r'$c_{{I,1}}/c_{{I,2}}$ ($\tau$={0})'.format(lag)
            elif ratio_maps.q_values is None:
                colorbar_label = r'$\ln(c_{{I,1}}/c_{{I,2}})$ ($\tau$={0})'.format(lag)
            else:
                colorbar_label = r'MSD ($\tau$={0})'.format(lag)
        extent, xlabel, ylabel = self._MapExtent(img, stack.GetPixelSize(), physical_units, length_units)
        return self.Image(img, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, colorbar=colorbar,
                          colorbar_label=colorbar_label, xlabel=xlabel, ylabel=ylabel, title=title,
                          ax=ax, save_path=save_path, dpi=dpi, **imshow_kw)

    # ------------------------------------------------------------------
    # ROIproc, SALS
    # ------------------------------------------------------------------

    def ROIs(self, rois, background=None, cmap=None, alpha=0.6, show_index=None, colorbar=True, title=None,
             ax=None, save_path=None, dpi=None):
        """Shows regions of interest, eventually on top of an image

        Parameters
        ----------
        rois :       ROIproc or SALS object, 2D integer array (label of the ROI of each pixel, -1 outside ROIs),
                     or list (3D array) of binary masks, one per ROI
        background : None, 2D array, or MIfile/MIstack (its first image is shown), in gray levels
        cmap :       None (colormap of the style) or name of a matplotlib colormap, for the ROI indexes
        alpha :      opacity of the ROIs on the background
        show_index : None (if there are at most 20 ROIs), True or False: write the index of each ROI on it
        colorbar :   if True, colorbar of the ROI indexes
        title :      None (no title) or str
        ax :         None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution

        Returns
        -------
        fig, ax
        """
        center = None
        if hasattr(rois, 'ROIs') and hasattr(rois, 'ROI_masks'):
            center = getattr(rois, 'centerPos', None)
            labels = np.asarray(rois.ROIs)
        else:
            arr = np.asarray(rois)
            if arr.ndim == 3 or (arr.ndim == 2 and arr.dtype == bool):
                masks = np.atleast_3d(arr) if arr.ndim == 3 else arr[None]
                labels = -np.ones(masks.shape[1:], dtype=int)
                for i, mask in enumerate(masks):
                    labels[np.asarray(mask, dtype=bool)] = i
            elif arr.ndim == 2:
                labels = arr.astype(int)
            else:
                raise ValueError('rois must be a ROIproc object, a 2D label image or a list of 2D masks')
        num_rois = int(np.max(labels)) + 1 if np.any(labels >= 0) else 0
        if hasattr(background, 'GetImage'):
            background = _OpenSource(background).GetImage(0)
        with self._Begin(ax) as (fig, ax):
            if background is not None:
                ax.imshow(np.asarray(background), cmap='gray', origin='upper', interpolation='nearest')
            im = ax.imshow(np.ma.masked_less(labels, 0), cmap=self._cmap if cmap is None else cmap,
                           vmin=-0.5, vmax=max(num_rois, 1) - 0.5, alpha=(alpha if background is not None else 1.0),
                           origin='upper', interpolation='nearest')
            if colorbar and num_rois > 0:
                cbar = self._Colorbar(fig, ax, im, 'ROI index')
                if num_rois <= 20:
                    cbar.set_ticks(np.arange(num_rois))
            if show_index is None:
                show_index = num_rois <= 20
            if show_index:
                for i in range(num_rois):
                    rr, cc = np.nonzero(labels == i)
                    if len(rr) == 0:
                        continue
                    # pixel of the ROI closest to its centroid (the centroid of an annulus is out of it)
                    j = np.argmin((rr - rr.mean())**2 + (cc - cc.mean())**2)
                    ax.text(cc[j], rr[j], str(i), color='white', ha='center', va='center', fontsize='small',
                            path_effects=[patheffects.withStroke(linewidth=2, foreground='black')])
            if center is not None:
                ax.plot(center[0], center[1], '+', color=self._Colors()[min(1, len(self._Colors()) - 1)],
                        markersize=2 * self._rc['lines.markersize'], markeredgewidth=2)
            self._Labels(ax, 'x [px]', 'y [px]', title)
            return self._Finish(fig, ax, save_path, dpi)

    def IntensityTimetrace(self, intensity, times=None, rois=None, labels=None, style='lines', yscale='linear',
                           xlabel='t [s]', ylabel=r'$\langle I \rangle$', title=None, legend=None,
                           ax=None, save_path=None, dpi=None, **plot_kw):
        """ROI-averaged intensity as a function of time

        Parameters
        ----------
        intensity : 2D array [time, ROI] (output of ROIproc.ROIaverageIntensity() or of doSLS()),
                    or path of Iavg.dat (or of the folder with it), written by doSLS() or doDLS()
        times :     None (image times read from Iavg.dat, otherwise image indexes) or 1D array
        rois :      None (all ROIs) or list of ROI indexes
        labels :    None ('ROI i') or list of str, one per ROI shown
        style :     'lines' (default), 'markers' or 'both'
        yscale :    'linear' (default) or 'log'
        xlabel, ylabel, title : labels
        legend :    None (legend if there are at most 12 ROIs), True or False
        ax :        None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        plot_kw :   other arguments of matplotlib.pyplot.plot()

        Returns
        -------
        fig, ax
        """
        if isinstance(intensity, (str, os.PathLike)):
            Iavg, file_times, _, _ = _ReadIavg(os.fspath(intensity))
            times = file_times if times is None else times
        else:
            Iavg = np.asarray(intensity, dtype=float)
            if Iavg.ndim == 1:
                Iavg = Iavg[:, None]
        if times is None:
            times = np.arange(Iavg.shape[0])
            xlabel = 'image index' if xlabel == 't [s]' else xlabel
        rois = list(range(Iavg.shape[1])) if rois is None else list(rois)
        if labels is None:
            labels = ['ROI {0}'.format(r) for r in rois]
        if legend is None:
            legend = len(rois) <= 12
        return self.Curves(times, [Iavg[:, r] for r in rois], labels=labels, style=style, yscale=yscale,
                           xlabel=xlabel, ylabel=ylabel, title=title, legend=legend,
                           ax=ax, save_path=save_path, dpi=dpi, **plot_kw)

    def CorrFunctions(self, tau, corr=None, errors=None, labels=None, style='markers', xscale='log', yscale='linear',
                      xlabel=r'$\tau$ [s]', ylabel=r'$g_2 - 1$', title=None, legend=None,
                      ax=None, save_path=None, dpi=None, **plot_kw):
        """Correlation functions g2-1 as a function of the time delay

        Parameters
        ----------
        tau :     delays: 1D array (same for all curves), list of 1D arrays or 2D array (one per curve),
                  or path of a g2m1 file written by ROIproc.AverageG2M1() (or doDLS()), or list of paths.
                  In g2m1 files, each time interval is a curve, the row with tau=0 (contrast d0) is not shown
        corr :    correlations, with the same structure as ys in Curves(); None if tau is a path
        errors :  None, or error bars with the same structure as corr (read from the file if it has them)
        labels :  None or list of str, one per curve (default for files: file name and time interval)
        style :   'markers' (default), 'lines' or 'both'
        xscale, yscale : 'log' (default) and 'linear' (default)
        xlabel, ylabel, title : labels
        legend :  None (legend if labels are given and there are at most 12 curves), True or False
        ax :      None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        plot_kw : other arguments of matplotlib.pyplot.plot() (or errorbar())

        Returns
        -------
        fig, ax
        """
        if isinstance(tau, (str, os.PathLike)) or (isinstance(tau, (list, tuple)) and len(tau) > 0
                                                    and isinstance(tau[0], (str, os.PathLike))):
            paths = [os.fspath(tau)] if isinstance(tau, (str, os.PathLike)) else [os.fspath(p) for p in tau]
            tau, corr, file_err, file_labels = [], [], [], []
            for path in paths:
                f_tau, f_corr, f_err, f_names = _ReadG2M1File(path)
                name = os.path.splitext(os.path.basename(path))[0]
                tau += f_tau
                corr += f_corr
                file_err += f_err if f_err is not None else [None] * len(f_corr)
                file_labels += [name if (len(f_names) == 1 and len(paths) > 1) else
                                (n if len(paths) == 1 else name + ' ' + n) for n in f_names]
            if errors is None and all(e is not None for e in file_err):
                errors = file_err
            labels = file_labels if labels is None else labels
        elif corr is None:
            raise ValueError('corr is needed when tau is not a file path')
        num_curves = len(_CurveList(corr, 'corr'))
        if legend is None:
            legend = labels is not None and num_curves <= 12
        return self.Curves(tau, corr, labels=labels, errors=errors, style=style, xscale=xscale, yscale=yscale,
                           xlabel=xlabel, ylabel=ylabel, title=title, legend=legend,
                           ax=ax, save_path=save_path, dpi=dpi, **plot_kw)

    def SLSProfile(self, q, intensity=None, errors=None, labels=None, style='markers', xscale='log', yscale='log',
                   xlabel=None, ylabel=r'$I$', title=None, legend=None, ax=None, save_path=None, dpi=None, **plot_kw):
        """Static light scattering: average intensity as a function of the scattering vector (or of the ROI coordinate)

        Parameters
        ----------
        q :         1D array of scattering vectors (or ROI coordinates, e.g. ROIproc.ROIcoords[:,0]),
                    or path of Iavg.dat (or of the folder with it), written by doSLS(): q is then the first
                    ROI coordinate and each time is a curve
        intensity : 1D array (one profile) or 2D array [time, ROI] (output of doSLS()); None if q is a path
        errors :    None, or error bars with the same structure as intensity
        labels :    None or list of str, one per profile (default for files: image times)
        style :     'markers' (default), 'lines' or 'both'
        xscale, yscale : 'log' (default)
        xlabel :    None (r'$q$', or the name of the first ROI coordinate for files) or str
        ylabel, title : labels
        legend :    None (legend if labels are given and there are at most 12 profiles), True or False
        ax :        None (new figure) or Axes to draw on
        save_path, dpi : save the figure, with this resolution
        plot_kw :   other arguments of matplotlib.pyplot.plot() (or errorbar())

        Returns
        -------
        fig, ax
        """
        if isinstance(q, (str, os.PathLike)):
            intensity, times, roi_coords, coord_names = _ReadIavg(os.fspath(q))
            q = roi_coords[:, 0]
            if xlabel is None and len(coord_names) > 0:
                xlabel = coord_names[0]
            if labels is None:
                labels = ['t = {0:g} s'.format(t) for t in times]
        elif intensity is None:
            raise ValueError('intensity is needed when q is not a file path')
        num_curves = len(_CurveList(intensity, 'intensity'))
        if legend is None:
            legend = labels is not None and num_curves <= 12
        return self.Curves(q, intensity, labels=labels, errors=errors, style=style, xscale=xscale, yscale=yscale,
                           xlabel=r'$q$' if xlabel is None else xlabel, ylabel=ylabel, title=title, legend=legend,
                           ax=ax, save_path=save_path, dpi=dpi, **plot_kw)

    def DriftCorrection(self, folder, rois=None, interval_idx=0, xscale='linear', xlabel=r'$\tau$ [s]',
                        ax=None, save_path=None, dpi=None):
        """Output of ROIproc.doDLS() with drift correction (drift_corr > 0), averaged in time:
        correlations without and with drift correction (g2m1_*, g2m1cr_* files, left)
        and average drift (avgdx_*, avgdy_* files, right), as a function of the time delay

        Parameters
        ----------
        folder :       output folder of doDLS()
        rois :         None (all ROIs) or list of ROI indexes
        interval_idx : index of the time interval (column of the files written by AverageG2M1())
        xscale :       'linear' (default) or 'log'
        xlabel :       label of the time delay axis
        ax :           None (new figure) or sequence of 2 Axes to draw on
        save_path, dpi : save the figure, with this resolution

        Returns
        -------
        fig, axes : axes is an array of 2 Axes
        """
        def _files(prefix):
            res = {}
            for fname in sorted(os.listdir(folder)):
                if fname.startswith(prefix) and fname.endswith('.dat'):
                    roi_idx, exp_idx = _ROIFileIndex(fname)
                    if roi_idx is not None and (rois is None or roi_idx in rois):
                        res[(roi_idx, exp_idx)] = os.path.join(folder, fname)
            return res
        g2m1, g2m1cr, avgdx, avgdy = _files('g2m1_'), _files('g2m1cr_'), _files('avgdx_'), _files('avgdy_')
        if len(g2m1) + len(g2m1cr) + len(avgdx) + len(avgdy) == 0:
            raise ValueError('No g2m1_, g2m1cr_, avgdx_ or avgdy_ files in ' + str(folder))
        keys = sorted(set(g2m1) | set(g2m1cr) | set(avgdx) | set(avgdy))
        panels = [[(g2m1, '-', 'same pixels'), (g2m1cr, '--', 'drift corrected')], [(avgdx, '-', 'dx'), (avgdy, '--', 'dy')]]
        with self._Begin(ax, 1, 2) as (fig, axes):
            labeled = set()  # one legend entry per ROI, on the first panel with its data
            for i, key in enumerate(keys):
                name = 'ROI {0}'.format(key[0]) if len(set(k[1] for k in keys)) == 1 else 'ROI {0} e{1}'.format(*key)
                for ax_idx, panel in enumerate(panels):
                    for files, linestyle, _ in panel:
                        if key in files:
                            tau, val, _, _ = _ReadG2M1File(files[key])
                            self._PlotSeries(axes[ax_idx], tau[interval_idx], val[interval_idx], i, 'both',
                                             label=None if key in labeled else name, xscale=xscale, linestyle=linestyle)
                            labeled.add(key)
            text_color = self._rc.get('text.color', 'k')
            for cur_ax, panel, ylabel in zip(axes, panels, [r'$g_2 - 1$', 'drift [px]']):
                cur_ax.set_xscale(xscale)
                self._Labels(cur_ax, xlabel, ylabel)
                handles, labels = cur_ax.get_legend_handles_labels()
                if len(keys) > 8:
                    handles, labels = [], []
                for files, linestyle, style_label in panel:  # line styles: which file is which
                    if len(files) > 0:
                        handles.append(Line2D([], [], color=text_color, linestyle=linestyle))
                        labels.append(style_label)
                if len(handles) > 0:
                    cur_ax.legend(handles, labels, fontsize='small', ncol=2 if len(handles) > 5 else 1)
            axes[1].axhline(0, color='gray', linewidth=0.5 * self._rc['lines.linewidth'], zorder=0)
            return self._Finish(fig, axes, save_path, dpi)

    # ------------------------------------------------------------------
    # ImgFilters
    # ------------------------------------------------------------------

    def EnvelopeDiagnostics(self, result, image=None, ax=None, save_path=None, dpi=None):
        """Plots the result of ImgFilters.EnvelopeDiagnostics(): relative envelope, and standard deviation
        of image blocks as a function of their mean (proportional for a multiplicative envelope)

        Parameters
        ----------
        result : dict returned by ImgFilters.EnvelopeDiagnostics()
        image :  None, or the 2D image analyzed, shown in a first panel
        ax :     None (new figure) or sequence of Axes to draw on (2, or 3 if image is given)
        save_path, dpi : save the figure, with this resolution

        Returns
        -------
        fig, axes : array of 2 Axes (3 if image is given)
        """
        num_panels = 2 if image is None else 3
        with self._Begin(ax, 1, num_panels) as (fig, axes):
            panel = 0
            if image is not None:
                self._DrawImage(fig, axes[0], image, colorbar_label='intensity')
                axes[0].set_title('image')
                panel = 1
            self._DrawImage(fig, axes[panel], result['envelope_map'], colorbar_label='relative envelope')
            axes[panel].set_title('rms {0:.2f}, wavelength {1:.0f} px'.format(result['envelope_rms'], result['envelope_wavelength']))
            bmean, bstd = np.asarray(result['block_mean']), np.asarray(result['block_std'])
            self._PlotSeries(axes[panel+1], bmean, bstd, 0, 'markers', label='blocks of {0} px'.format(result['block_size']))
            if np.isfinite(result['slope']):
                xfit = np.array([0.0, np.max(bmean)]) if len(bmean) > 0 else np.array([0.0, 1.0])
                self._PlotSeries(axes[panel+1], xfit, result['slope'] * xfit + result['intercept'], 1, 'lines',
                                 label='std = {0:.3f} mean {1:+.3g}'.format(result['slope'], result['intercept']))
            self._Labels(axes[panel+1], 'block mean', 'block standard deviation',
                         'correlation {0:.3f}'.format(result['corr_coeff']))
            axes[panel+1].legend(fontsize='small')
            return self._Finish(fig, axes, save_path, dpi)

    # ------------------------------------------------------------------
    # DLSfuncs (ALV correlator files)
    # ------------------------------------------------------------------

    def DLSRawData(self, res, ax=None, save_path=None, dpi=None):
        """Data of one ALV correlator file, as read by DLSfuncs.read_file(): correlation functions
        and count rates of the two channels

        Parameters
        ----------
        res :  dict returned by DLSfuncs.read_file()
        ax :   None (new figure) or sequence of 2 Axes to draw on
        save_path, dpi : save the figure, with this resolution

        Returns
        -------
        fig, axes : array of 2 Axes (correlations, count rates)
        """
        corr, count = np.atleast_2d(res['corr']), np.atleast_2d(res['count'])
        msize = 0.5 * self._rc['lines.markersize']  # correlators have hundreds of delays
        with self._Begin(ax, 1, 2) as (fig, axes):
            for ch in range(min(2, corr.shape[1] - 1)):
                self._PlotSeries(axes[0], corr[:, 0], corr[:, ch+1], ch, 'markers', label='CH{0}'.format(ch), xscale='log',
                                 markersize=msize)
            for ch in range(min(2, count.shape[1] - 1)):
                self._PlotSeries(axes[1], count[:, 0], count[:, ch+1], ch, 'lines', label='CH{0}'.format(ch))
            axes[0].set_xscale('log')
            self._Labels(axes[0], r'$\tau$ [ms]', r'$g_2(q, \tau) - 1$')
            self._Labels(axes[1], r'$t$ [s]', 'count rate [kHz]')
            if 'theta' in res and 'q' in res:
                axes[0].set_title(r'$\theta$ = {0:.0f}°, $q$ = {1:.2f} $\mu$m$^{{-1}}$'.format(np.degrees(res['theta']), res['q']))
            for cur_ax in axes:
                cur_ax.legend()
            return self._Finish(fig, axes, save_path, dpi)

    def DLSCorrelations(self, results, ax=None, save_path=None, dpi=None):
        """Correlation functions averaged by DLSfuncs.merge_results(), one per angle: g2-1 with standard
        deviations (left), normalized by their first point with exponential fits (center), and the same
        on a semi-logarithmic scale (right)

        Parameters
        ----------
        results : dict returned by DLSfuncs.merge_results()
        ax :      None (new figure) or sequence of 3 Axes to draw on
        save_path, dpi : save the figure, with this resolution

        Returns
        -------
        fig, axes : array of 3 Axes
        """
        tau, q = np.asarray(results['tau']), np.asarray(results['q'])
        avg, std, fit = np.atleast_2d(results['avg_corr']), np.atleast_2d(results['std_corr']), np.atleast_2d(results['expfit_corr'])
        msize = 0.5 * self._rc['lines.markersize']  # correlators have hundreds of delays
        with self._Begin(ax, 1, 3) as (fig, axes):
            for i in range(avg.shape[0]):
                label = r'$q$ = {0:.1f} $\mu$m$^{{-1}}$'.format(q[i])
                self._PlotSeries(axes[0], tau, avg[i], i, 'markers', err=std[i], label=label, xscale='log', markersize=msize)
                for j, cur_ax in enumerate(axes[1:]):
                    self._PlotSeries(cur_ax, tau, avg[i] / avg[i][0], i, 'markers', err=std[i] / avg[i][0],
                                     label=label if j == 0 else None, xscale='log' if j == 0 else 'linear',
                                     yscale='linear' if j == 0 else 'log', markersize=msize)
                    self._PlotSeries(cur_ax, tau, fit[i], i, 'lines', linestyle=':', xscale='log' if j == 0 else 'linear',
                                     yscale='linear' if j == 0 else 'log')
            axes[0].set_xscale('log')
            axes[1].set_xscale('log')
            axes[2].set_yscale('log')
            if 'exptau' in results and len(results['exptau']) > 0:
                axes[2].set_xlim([0, 2.5 * np.max(results['exptau'])])
            axes[2].set_ylim([0.01, 1.2])
            for cur_ax in axes:
                cur_ax.set_xlabel(r'$\tau$ [ms]')
            axes[0].set_ylabel(r'$g_2(q, \tau) - 1$')
            for cur_ax in axes[1:]:
                cur_ax.set_ylabel(r'$\left[ g_2(q, \tau) - 1 \right]/\beta$')
            axes[1].legend(fontsize='small')
            return self._Finish(fig, axes, save_path, dpi)

    def DLSDistribution(self, gamma_distr, results, gamma=None, ax=None, save_path=None, dpi=None):
        """Distributions of decay rates from DLSfuncs.pseudo_contin(), one per angle, as a function
        of the decay rate (left) and of the decay rate divided by q^2 (right)

        Parameters
        ----------
        gamma_distr : list of 1D arrays, returned by DLSfuncs.pseudo_contin()
        results :     dict returned by DLSfuncs.merge_results() (for q)
        gamma :       None (DLSfuncs.CONTIN_GAMMA, the decay rates of pseudo_contin()) or 1D array, in 1/ms
        ax :          None (new figure) or sequence of 2 Axes to draw on
        save_path, dpi : save the figure, with this resolution

        Returns
        -------
        fig, axes : array of 2 Axes
        """
        if gamma is None:
            gamma = DLSfuncs.CONTIN_GAMMA
        gamma = np.asarray(gamma, dtype=float)
        q = np.asarray(results['q'])
        with self._Begin(ax, 1, 2) as (fig, axes):
            max_amp = 0.0
            for i, distr in enumerate(gamma_distr):
                distr = np.asarray(distr, dtype=float)
                max_amp = max(max_amp, np.nanmax(distr))
                label = r'$q$ = {0:.1f} $\mu$m$^{{-1}}$'.format(q[i])
                self._PlotSeries(axes[0], gamma, distr, i, 'lines', label=label, xscale='log', yscale='log')
                self._PlotSeries(axes[1], gamma / q[i]**2, distr, i, 'lines', label=label, xscale='log', yscale='log')
            for cur_ax in axes:
                cur_ax.set_xscale('log')
                cur_ax.set_yscale('log')
                if max_amp > 0:
                    cur_ax.set_ylim([1e-3 * max_amp, 2 * max_amp])
            self._Labels(axes[0], r'decay rate $\Gamma$ [ms$^{-1}$]', 'amplitude')
            self._Labels(axes[1], r'$\Gamma/q^2$ [$\mu$m$^2$/ms]')
            axes[0].legend(fontsize='small')
            if ax is None:
                fig.suptitle('CONTIN-like inversion')
            return self._Finish(fig, axes, save_path, dpi)
