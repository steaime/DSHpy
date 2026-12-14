"""Tests for DSH.Plotter: every plotting method runs on small synthetic data, in every style preset;
style methods change the Plotter object only (never the global matplotlib.rcParams); save_path writes files."""
import os
import re

import matplotlib
matplotlib.use('Agg')  # no window
import matplotlib.pyplot as plt
import numpy as np
import pytest

import DSH
from DSH import CorrMaps as CM
from DSH import CorrModels as CMod
from DSH import DLSfuncs
from DSH import ImgFilters as IF
from DSH import Kernel as K
from DSH import MIstack as MIs
from DSH import Plotter
from DSH import RateMaps as RM
from DSH import ROIproc as RP
from DSH import SALS

from conftest import make_speckle


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture(params=Plotter.PRESETS)
def plotter(request):
    return Plotter.Plotter(style=request.param)


def _rc_snapshot():
    return {k: v for k, v in matplotlib.rcParams.items() if k != 'backend'}


def _assert_rc_equal(before):
    after = _rc_snapshot()
    changed = [k for k in before if before[k] != after[k]]
    assert changed == [], 'global rcParams changed: ' + str(changed)


# ---------------------------------------------------------------- styles

def test_presets_and_unknown_style():
    for name in Plotter.PRESETS:
        style = Plotter.Plotter(name).GetStyle()
        assert style['name'] == name
        assert set(style) == {'name', 'rcParams', 'markers', 'filled_markers', 'minor_ticks', 'colormap'}
    with pytest.raises(ValueError, match='Unknown style'):
        Plotter.Plotter('excel')


def test_origin_preset_values():
    style = Plotter.Plotter().GetStyle()
    rc = style['rcParams']
    assert rc['axes.prop_cycle'].by_key()['color'][:4] == ['#000000', '#FF0000', '#0000FF', '#FF00FF']
    assert style['markers'][:5] == ['s', 'o', '^', 'v', 'D']
    assert style['filled_markers'] and style['minor_ticks'] == 1
    assert rc['xtick.direction'] == 'out' and not rc['xtick.top'] and rc['axes.spines.top']
    assert rc['axes.linewidth'] == 1.5 and rc['xtick.major.size'] == 2 * rc['xtick.minor.size']


def test_matlab_preset_values():
    style = Plotter.Plotter('matlab').GetStyle()
    rc = style['rcParams']
    assert rc['axes.prop_cycle'].by_key()['color'] == ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F']
    assert rc['font.size'] == 10 and rc['xtick.direction'] == 'in' and rc['xtick.top'] and rc['ytick.right']
    assert style['minor_ticks'] == 0 and style['colormap'] == 'viridis' and not style['filled_markers']


def test_matplotlib_preset_is_matplotlib_default():
    rc = Plotter.Plotter('matplotlib').GetStyle()['rcParams']
    for key in ['font.size', 'axes.linewidth', 'xtick.direction', 'lines.linewidth', 'figure.figsize']:
        assert rc[key] == matplotlib.rcParamsDefault[key]


def test_style_applied_to_figure_and_kept_after_drawing():
    """Figures keep the style when drawn out of the style context (as the inline backend of Jupyter does)"""
    before = _rc_snapshot()
    fig, ax = Plotter.Plotter('origin').Curves(np.arange(1, 50), np.arange(1, 50) ** 2, labels='a', style='both')
    fig.canvas.draw()
    _assert_rc_equal(before)
    ticks = ax.xaxis.get_major_ticks()
    assert len(ticks) > 2 and all(t.tick1line.get_markersize() == 8.0 for t in ticks)
    assert all(not t.tick2line.get_visible() for t in ticks)  # no ticks on the top axis
    assert ax.spines['top'].get_visible() and ax.spines['top'].get_linewidth() == 1.5
    assert ax.lines[0].get_color() == '#000000' and ax.lines[0].get_marker() == 's'
    assert ticks[-1].label1.get_fontsize() == 18
    assert isinstance(ax.xaxis.get_minor_locator(), matplotlib.ticker.AutoMinorLocator)
    assert tuple(fig.get_size_inches()) == (6.4, 4.8)

    fig, ax = Plotter.Plotter('matlab').Curves([1, 2, 3], [1, 4, 9])
    fig.canvas.draw()
    ticks = ax.xaxis.get_major_ticks()
    assert all(t.tick2line.get_visible() for t in ticks)  # box on: ticks on the top axis too
    assert ax.lines[0].get_markerfacecolor() == 'none'  # open markers
    assert isinstance(ax.xaxis.get_minor_locator(), matplotlib.ticker.NullLocator)


def test_style_methods_change_only_this_plotter():
    before = _rc_snapshot()
    p = Plotter.Plotter('origin')
    other = Plotter.Plotter('origin')
    p.SetFont(family=['NoSuchFont', 'DejaVu Sans'], size=11)
    p.SetLines(width=3.0, marker_size=4.0)
    p.SetMarkers(cycle=['x', '+'], filled=False)
    p.SetAxes(frame_width=0.7, tick_direction='in', minor_ticks=3, mirror_ticks=True, grid=True)
    p.SetColors(['green', '#123456'])
    p.SetColormap('magma')
    p.SetFigureSize(3.0, 2.0)
    _assert_rc_equal(before)
    style = p.GetStyle()
    rc = style['rcParams']
    assert rc['font.family'][0] == 'DejaVu Sans' and rc['font.size'] == 11 and rc['axes.labelsize'] == 11
    assert rc['lines.linewidth'] == 3.0 and rc['lines.markersize'] == 4.0
    assert style['markers'] == ['x', '+'] and not style['filled_markers']
    assert rc['axes.linewidth'] == 0.7 and rc['xtick.direction'] == 'in' and rc['xtick.top'] and rc['axes.grid']
    assert style['minor_ticks'] == 3 and style['colormap'] == 'magma' and rc['figure.figsize'] == [3.0, 2.0]
    assert other.GetStyle() == Plotter.Plotter('origin').GetStyle()  # other Plotters unchanged

    fig, ax = p.Curves([1, 2, 3], [[1, 2, 3], [3, 2, 1]], style='both')
    fig.canvas.draw()
    _assert_rc_equal(before)
    assert tuple(fig.get_size_inches()) == (3.0, 2.0)
    assert [line.get_color() for line in ax.lines] == ['green', '#123456']
    assert [line.get_marker() for line in ax.lines] == ['x', '+'] and ax.lines[0].get_linewidth() == 3.0
    assert ax.xaxis.get_major_ticks()[0].tick2line.get_visible()
    assert ax.xaxis.get_minor_locator().ndivs == 4
    fig, ax = p.Image(np.zeros((4, 5)))
    assert ax.images[0].get_cmap().name == 'magma'

    p.SetStyle('matlab')
    assert p.GetStyle() == Plotter.Plotter('matlab').GetStyle()
    _assert_rc_equal(before)


def test_style_method_errors():
    p = Plotter.Plotter()
    with pytest.raises(ValueError):
        p.SetAxes(tick_direction='up')
    with pytest.raises(ValueError):
        p.SetColors(['notacolor'])
    with pytest.raises(ValueError):
        p.SetColormap('no_such_colormap')
    with pytest.raises(ValueError):
        p.SetFigureSize(0, 3)
    with pytest.raises(ValueError):
        p.Curves([1, 2], [1, 2], style='dots')


def test_get_style_returns_copies():
    p = Plotter.Plotter('matplotlib')
    default_size = list(matplotlib.rcParamsDefault['figure.figsize'])
    style = p.GetStyle()
    style['rcParams']['figure.figsize'][0] = 1.0
    assert p.GetStyle()['rcParams']['figure.figsize'] == default_size
    assert list(matplotlib.rcParamsDefault['figure.figsize']) == default_size


def test_context_applies_style():
    p = Plotter.Plotter('matlab')
    before = _rc_snapshot()
    with p.Context():
        assert matplotlib.rcParams['font.size'] == 10
        assert matplotlib.rcParams['xtick.direction'] == 'in'
    _assert_rc_equal(before)


def test_failed_method_leaves_no_figure():
    p = Plotter.Plotter()
    num_figures = len(plt.get_fignums())
    with pytest.raises(ValueError):
        p.Curves([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        p.Curves([1, 2], [1, 2], style='dots')
    assert len(plt.get_fignums()) == num_figures
    fig, ax = p.Figure()
    with pytest.raises(ValueError):
        p.Curves([1, 2, 3], [1, 2], ax=ax)
    assert plt.fignum_exists(fig.number)  # figures given with ax= are not closed


# ---------------------------------------------------------------- generic methods

def test_save_path_writes_file(tmp_path, plotter):
    path = tmp_path / 'sub' / 'curves.png'
    plotter.Curves([1, 2, 3], [1, 4, 9], save_path=str(path), dpi=50)
    assert path.is_file() and path.stat().st_size > 0
    pdf = tmp_path / 'image.pdf'
    plotter.Image(np.random.rand(8, 8), save_path=str(pdf))
    assert pdf.is_file() and pdf.stat().st_size > 0


def test_figure(plotter):
    fig, ax = plotter.Figure()
    assert isinstance(ax, matplotlib.axes.Axes)
    fig, axes = plotter.Figure(2, 3, sharex=True)
    assert axes.shape == (2, 3)


def test_figure_layout_keywords():
    p = Plotter.Plotter()
    fig, ax = p.Figure(tight_layout=True)
    if hasattr(fig, 'get_layout_engine'):
        assert type(fig.get_layout_engine()).__name__ == 'TightLayoutEngine'
    else:
        assert fig.get_tight_layout() and not fig.get_constrained_layout()
    fig, ax = p.Figure(constrained_layout=False)
    assert not fig.get_constrained_layout()


def test_image(plotter):
    data = np.arange(12.0).reshape(3, 4)
    fig, ax = plotter.Image(data, extent=[0, 8, 6, 0], vmin=0, vmax=20, colorbar_label='I', xlabel='x', title='t')
    np.testing.assert_array_equal(ax.images[0].get_array(), data)
    assert ax.images[0].get_clim() == (0, 20) and len(ax.child_axes) == 1  # colorbar (inset axes)
    assert ax.get_title() == 't' and ax.get_xlabel() == 'x'
    fig, ax = plotter.Image(data, colorbar=False)
    assert len(ax.child_axes) == 0
    with pytest.raises(ValueError):
        plotter.Image(np.zeros(5))


def test_image_masked_and_auto_aspect(plotter):
    data = np.ma.masked_greater(np.arange(16.0).reshape(4, 4), 10)
    fig, ax = plotter.Image(data)
    assert np.ma.count_masked(ax.images[0].get_array()) == 5 and ax.images[0].get_clim() == (0, 10)
    # aspect 'auto': the image fills the axes, and the colorbar is next to them (it was as wide as the axes)
    for shape, extent in [((200, 10), None), ((10, 10), [0, 10, 1000, 0])]:
        fig, ax = plotter.Image(np.random.rand(*shape), extent=extent, aspect='auto')
        fig.canvas.draw()
        pos, cbar_pos = ax.get_position(), ax.child_axes[0].get_position()
        assert cbar_pos.x0 >= pos.x1 and cbar_pos.x1 <= 1.0 and cbar_pos.width < 0.2 * pos.width


def test_image_grid(plotter):
    images = [np.random.rand(6, 7) for _ in range(5)]
    fig, axes = plotter.ImageGrid(images, titles=['a', 'b', 'c', 'd', 'e'], ncols=3)
    assert len(axes) == 6 and not axes[5].get_visible() and axes[4].get_title() == 'e'
    assert [len(a.child_axes) for a in axes] == [1] * 5 + [0]  # one colorbar per image
    fig, axes = plotter.ImageGrid(np.stack(images[:2]), same_scale=True)
    assert [len(a.child_axes) for a in axes] == [0, 1]  # one colorbar for both images, next to the last one
    assert axes[0].images[0].get_clim() == axes[1].images[0].get_clim()
    fig, axes = plotter.Figure(1, 2)
    fig2, axes2 = plotter.ImageGrid(images[:2], ax=axes)
    assert fig2 is fig and len(axes[1].images) == 1
    # one image: also an array of Axes
    fig, axes = plotter.ImageGrid(images[:1])
    assert axes.shape == (1,) and isinstance(axes[0], matplotlib.axes.Axes)
    # same scale: range of the finite values (inf in correlation and ratio maps), masks are kept
    img_inf = np.ones((4, 4))
    img_inf[0, 0] = np.inf
    masked = np.ma.masked_greater(np.arange(16.0).reshape(4, 4), 12)
    fig, axes = plotter.ImageGrid([img_inf, masked], same_scale=True)
    assert axes[0].images[0].get_clim() == (0, 12) and axes[1].images[0].get_clim() == (0, 12)
    assert np.ma.count_masked(axes[1].images[0].get_array()) == 3


def test_curves(plotter):
    x = np.linspace(-1, 3, 9)
    ys = np.stack([x**2, x**3])
    fig, ax = plotter.Curves(x, ys, labels=['a', 'b'], errors=0.1 * np.ones_like(ys), style='both',
                             xlabel='x', ylabel='y', title='t', xlim=[-2, 4])
    assert ax.get_legend() is not None and ax.get_xlim() == (-2, 4)
    # logarithmic axes: points <= 0 are not drawn (NaN, lines are interrupted)
    fig, ax = plotter.Curves(x, x**2, xscale='log', yscale='log', style='lines')
    xdata = np.asarray(ax.lines[0].get_xdata(), dtype=float)
    assert ax.get_xscale() == 'log' and len(xdata) == len(x)
    np.testing.assert_array_equal(np.isnan(xdata), x <= 0)
    # less than one decade: minor ticks labelled only at 2 and 5 times powers of 10
    fig, ax = plotter.Curves([12, 20, 50, 90], [1, 2, 3, 4], xscale='log')
    fig.canvas.draw()
    # labels within the axis limits (matplotlib < 3.11 also returns labels of ticks out of view)
    x_lo, x_hi = ax.get_xlim()
    minor_labels = [t.get_text() for t in ax.xaxis.get_minorticklabels()
                    if t.get_text() != '' and x_lo <= t.get_position()[0] <= x_hi]
    assert isinstance(ax.xaxis.get_minor_formatter(), Plotter._LogMinorFormatter)
    assert len(minor_labels) == 2  # 2e1 and 5e1 (not 3e1, 4e1, 6e1)
    # one x per curve, curves of different length, no labels: no legend
    fig, ax = plotter.Curves([[1, 2, 3], [1, 2]], [[1, 2, 3], [2, 1]])
    assert len(ax.lines) == 2 and ax.get_legend() is None
    # x=None: indexes; drawn on an existing axes
    fig, axes = plotter.Figure(1, 2)
    fig2, ax2 = plotter.Curves(None, [5, 6, 7], ax=axes[1])
    assert fig2 is fig and ax2 is axes[1]
    np.testing.assert_array_equal(axes[1].lines[0].get_xdata(), [0, 1, 2])
    with pytest.raises(ValueError):
        plotter.Curves([[1, 2], [1, 2], [1, 2]], [[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        plotter.Curves([1, 2], [1, 2], labels=['a', 'b'])


def test_curves_keep_scale_of_given_axes(plotter):
    fig, ax = plotter.Curves([1, 10, 100], [1, 2, 3], xscale='log')
    plotter.Curves([1, 10, 100], [1.5, 2.5, 3.5], style='lines', ax=ax)
    assert ax.get_xscale() == 'log' and ax.get_yscale() == 'linear'
    plotter.Curves([1, 10, 100], [1, 2, 3], yscale='log', ax=ax)
    assert ax.get_xscale() == 'log' and ax.get_yscale() == 'log'


def test_curves_line2d_aliases(plotter):
    for errors in [None, [0.1, 0.1, 0.1]]:
        fig, ax = plotter.Curves([1, 2, 3], [1, 4, 9], errors=errors, style='both', ls='--', c='k', mfc='r', lw=2)
        line = ax.lines[0]
        assert line.get_linestyle() == '--' and line.get_color() == 'k' and line.get_markerfacecolor() == 'r'
        assert line.get_linewidth() == 2


# ---------------------------------------------------------------- MIfile, MIstack

def test_mi_image(write_mifile, plotter):
    data = np.random.rand(3, 20, 30).astype(np.float32)
    mi = write_mifile(data, px_size=2.0)
    fig, ax = plotter.MIImage(mi, img_idx=1)
    np.testing.assert_allclose(ax.images[0].get_array(), data[1])
    assert ax.get_xlabel() == 'x [px]'
    fig, ax = plotter.MIImage(mi, img_idx=2, crop_roi=[5, 4, 10, -1], physical_units=True, length_units='um')
    np.testing.assert_allclose(ax.images[0].get_array(), data[2, 4:, 5:15])
    np.testing.assert_allclose(ax.images[0].get_extent(), [9, 29, 39, 7])  # (x0 - 0.5)*px_size, ...
    assert ax.get_xlabel() == 'x [um]'
    stack = MIs.MIstack([mi.FileName, mi.FileName], mi.GetMetadata(), Load=True, StackType='t')
    fig, ax = plotter.MIImage(stack, img_idx=4)
    np.testing.assert_allclose(ax.images[0].get_array(), data[1])
    stack.CloseAll()


def test_mi_timetrace(write_mifile, plotter):
    data = np.random.rand(10, 8, 9).astype(np.float32)
    mi = write_mifile(data, fps=5.0)
    fig, ax = plotter.MITimetrace(mi, [(1, 2), (3, 4)])
    assert len(ax.lines) == 2 and ax.get_xlabel() == 't [s]'
    np.testing.assert_allclose(ax.lines[0].get_xdata(), np.arange(10) / 5.0)
    np.testing.assert_allclose(ax.lines[1].get_ydata(), data[:, 3, 4])
    fig, ax = plotter.MITimetrace(mi, (1, 2), z_range=[2, 8, 2], physical_units=False)
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [2, 4, 6])


# ---------------------------------------------------------------- CorrMaps

@pytest.fixture
def corr_maps(tmp_path, write_mifile, speckle_stack):
    data = speckle_stack(n_img=6, shape=(24, 28)).astype(np.float32)
    mi = write_mifile(data, fps=4.0, px_size=0.5)
    ker = K.Kernel()
    ker.Initialize((5, 5), 'Gauss', {'sigma': (1.5, 1.5)}, padding=True)
    cm = CM.CorrMaps(mi, str(tmp_path / 'cmaps'), [1, 2, 3], ker)
    maps = cm.Compute(return_maps=True)
    return cm, maps


def test_corr_map(corr_maps, plotter):
    cm, maps = corr_maps
    fig, ax = plotter.CorrMap(cm, lag=2, frame=1)
    np.testing.assert_allclose(ax.images[0].get_array(), maps[2][1])
    assert ax.images[0].get_clim() == (0.0, 1.0)
    fig, ax = plotter.CorrMap(cm, lag=0, frame=0, physical_units=True)  # contrast d0
    np.testing.assert_allclose(ax.images[0].get_array(), maps[0][0])
    np.testing.assert_allclose(ax.images[0].get_extent()[1], (28 - 0.5) * 0.5)
    with pytest.raises(ValueError, match='available lags'):
        plotter.CorrMap(cm, lag=5)


def test_corr_timetrace(corr_maps, plotter):
    cm, maps = corr_maps
    fig, ax = plotter.CorrTimetrace(cm, (10, 12), times=[0, 2])
    assert len(ax.lines) == 2 and ax.get_xscale() == 'log'
    np.testing.assert_allclose(ax.lines[0].get_xdata(), np.array([1, 2, 3]) / 4.0)  # lags in s, d0 excluded
    np.testing.assert_allclose(ax.lines[1].get_ydata(), [maps[l][2, 10, 12] for l in [1, 2, 3]])
    fig, ax = plotter.CorrTimetrace(cm, (10, 12), lags=[2], physical_units=False)
    assert len(ax.lines) == 4 and ax.get_xlabel() == r'$\tau$ [images]'


# ---------------------------------------------------------------- CorrModels, RateMaps, RatioMaps

def test_corr_models(plotter):
    fig, ax = plotter.CorrModels(['parabolic', ('strexp', {'beta': 0.6, 'd0': 0.9})], q=2.0)
    assert len(ax.lines) == 2 and ax.get_legend() is not None
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['parabolic', 'strexp, beta=0.6, d0=0.9']
    x = ax.lines[1].get_xdata()
    assert x[0] == 0 and x[-1] == pytest.approx(5.0)  # q*D up to 10
    np.testing.assert_allclose(ax.lines[1].get_ydata(), 0.9 * np.exp(-(2.0 * x) ** 0.6))
    fig, ax = plotter.CorrModels(CMod.CorrModel('affine'), displ=np.linspace(0, 3, 7))
    assert len(ax.lines) == 1 and ax.get_legend() is None
    with pytest.raises(ValueError, match='Unknown correlation model'):
        plotter.CorrModels('gauss')


def test_rate_fit(plotter):
    gamma = np.full(40, 0.5)
    gamma[15:25] = 1.0
    lags = np.array([1, 2, 3, 5, 8])
    corr = CMod.corr_from_rate(gamma, lags, dt=0.5, corr_model='strexp')
    res = CMod.rate_timetrace(corr, lags, dt=0.5, corr_model='strexp', full_output=True)
    fig, axes = plotter.RateFit(res, dt=0.5, reference=gamma, reference_label='true')
    assert len(axes) == 2
    np.testing.assert_allclose(axes[0].lines[0].get_ydata(), gamma)
    fit_line = axes[0].containers[0].lines[0]  # with error bars
    np.testing.assert_allclose(fit_line.get_xdata(), np.arange(40) * 0.5)
    np.testing.assert_allclose(fit_line.get_ydata(), res['rate'])
    mesh = axes[1].collections[0]
    np.testing.assert_array_equal(np.asarray(mesh.get_array()).reshape(res['mask'].shape), res['mask'].astype(float))
    labels = [t.get_text() for t in axes[1].get_yticklabels()]
    assert labels[0] == '{0:+.3g}'.format(-8 * 0.5) and labels[-1] == '{0:+.3g}'.format(8 * 0.5)
    fig, axes = plotter.RateFit(res, times=np.arange(40) + 100.0, errors=False)
    assert not axes[0].containers and axes[0].lines[0].get_xdata()[0] == 100.0
    # times not equally spaced: every sample time is in its column of the mask
    times = np.cumsum(np.where(np.arange(40) < 20, 1.0, 4.0))
    fig, axes = plotter.RateFit(res, times=times)
    mesh = axes[1].collections[0]
    # QuadMesh.get_coordinates() only exists since matplotlib 3.5
    coords = mesh.get_coordinates() if hasattr(mesh, 'get_coordinates') else mesh._coordinates
    x_edges = coords[0, :, 0]
    assert len(x_edges) == 41 and np.all(x_edges[:-1] < times) and np.all(times < x_edges[1:])
    multi = CMod.rate_timetrace(np.stack([corr, corr]), lags, dt=0.5, corr_model='strexp', full_output=True)
    with pytest.raises(ValueError, match='one timetrace'):
        plotter.RateFit(multi)


@pytest.fixture
def rate_maps(tmp_path, model_corrmaps):
    """RateMaps of maps 2 images apart (fps 10 images/s), with a rate increasing along the columns"""
    shape = (6, 8)
    rate = 0.2 + 0.05 * np.arange(shape[1])[None, :] * np.ones(shape)
    cm = model_corrmaps(lambda lag: CMod.g2m1_strexp(rate * lag / 10.0, 1.0, beta=1.0), shape, lags=(2, 4, 6),
                        n_img=12, img_step=2)
    rm = RM.RateMaps(cm, corr_model='strexp', t_range=[1, 5, 1])
    rm.Compute()
    return rm, rate


def test_rate_map(rate_maps, plotter):
    rm, rate = rate_maps
    fig, ax = plotter.RateMap(rm, frame=1)
    np.testing.assert_allclose(ax.images[0].get_array(), rate, rtol=1e-4)
    fig, ax = plotter.RateMap(rm, frame=0, name='rss', physical_units=True, length_units='um', colorbar_label='RSS')
    assert ax.get_xlabel() == 'x [um]'
    with pytest.raises(ValueError, match='No maps called'):
        plotter.RateMap(rm, name='beta')


def test_rate_timetrace(rate_maps, plotter):
    rm, rate = rate_maps
    fig, ax = plotter.RateTimetrace(rm, [(2, 3), (4, 7)], errors=True)
    assert len(ax.containers) == 2
    # frames 1..4 of maps 2 images apart, at 10 images/s
    np.testing.assert_allclose(ax.containers[0].lines[0].get_xdata(), np.array([2, 4, 6, 8]) / 10.0)
    np.testing.assert_allclose(ax.containers[1].lines[0].get_ydata(), rate[4, 7], rtol=1e-4)
    fig, ax = plotter.RateTimetrace(rm, (2, 3), physical_units=False, style='lines')
    np.testing.assert_allclose(ax.lines[0].get_xdata(), np.arange(4))
    assert ax.get_xlabel() == 'frame' and ax.get_ylabel() == 'rate'


def test_ratio_map(tmp_path, plotter):
    from DSH import MIfile as MI
    from DSH import RatioMaps as RaM
    maps = {}
    for name, q in [('c1', 1.0), ('c2', 2.0)]:
        img = MI.MIfile(None, {'hdr_len': 0, 'shape': [4, 6, 8], 'px_format': 'f', 'fps': 2.0, 'px_size': 0.5})
        ker = K.Kernel()
        ker.Initialize((3, 3), 'Gauss', {'sigma': 1.0}, padding=True)
        cm = CM.CorrMaps(img, str(tmp_path / name), [1], ker)
        cm.ExportConfiguration()
        MI.MIfile(os.path.join(str(tmp_path / name), 'CorrMap_d0001.dat'), cm.outMetaData).WriteData(
            np.full((4, 6, 8), np.exp(-q ** 2 * 0.3 / 3), dtype=np.float32))
        maps[name] = cm
    ratio = RaM.RatioMaps(maps['c1'], maps['c2'], str(tmp_path / 'ratio'), q_values=[1.0, 2.0])
    ratio.Compute()
    fig, ax = plotter.RatioMap(ratio, 1, frame=2, physical_units=True)
    np.testing.assert_allclose(ax.images[0].get_array(), 0.3, rtol=1e-4)
    np.testing.assert_allclose(ax.images[0].get_extent()[1], (8 - 0.5) * 0.5)
    with pytest.raises(ValueError, match='available lags'):
        plotter.RatioMap(ratio, 2)
    ratio.CloseMaps()
    # the correlation maps can still be shown after RatioMaps.Compute()
    fig, ax = plotter.CorrMap(maps['c1'], 1, frame=1)
    np.testing.assert_allclose(ax.images[0].get_array(), np.exp(-0.1), rtol=1e-6)
    # the labels say what RatioMaps computes: c1/c2, ln(c1/c2)
    for log, value, label in [(False, np.exp(0.3), r'$c_{I,1}/c_{I,2}$'), (True, 0.3, r'$\ln(c_{I,1}/c_{I,2})$')]:
        ratio = RaM.RatioMaps(maps['c1'], maps['c2'], str(tmp_path / 'ratio_{0}'.format(log)), log=log)
        ratio.Compute()
        fig, ax = plotter.RatioMap(ratio, 1)
        np.testing.assert_allclose(ax.images[0].get_array(), value, rtol=1e-4)
        assert ax.child_axes[0].get_ylabel().startswith(label)
        ratio.CloseMaps()


# ---------------------------------------------------------------- ROIproc, SALS

@pytest.fixture
def sals_output(tmp_path, write_mifile, rng):
    shape = (32, 40)
    base = make_speckle(shape, 3.0, rng)
    data = np.stack([0.8 * base + 0.2 * make_speckle(shape, 3.0, rng) for _ in range(6)]).astype(np.float32)
    mi = write_mifile(data)
    sals = SALS.SALS(mi, [20, 16], [[2, 7, 14], [-3.15, 3.15]])  # 2 annuli
    out = tmp_path / 'dls'
    sals.doDLS(str(out), lagtimes=[1, 2])
    return sals, mi, out


def test_rois(sals_output, plotter):
    sals, mi, out = sals_output
    fig, ax = plotter.ROIs(sals, background=mi)
    assert len(ax.images) == 2 and len(ax.texts) == 2 and len(ax.lines) == 1  # background, ROIs; index; center
    np.testing.assert_array_equal(np.ma.filled(ax.images[1].get_array(), -1), sals.ROIs)
    masks = np.zeros((3, 10, 12), dtype=bool)
    masks[0, :5], masks[1, 5:, :6], masks[2, 5:, 6:] = True, True, True
    fig, ax = plotter.ROIs(masks, background=np.random.rand(10, 12), show_index=False)
    np.testing.assert_array_equal(np.ma.filled(ax.images[1].get_array(), -1)[6], [1] * 6 + [2] * 6)
    assert len(ax.texts) == 0
    labels = -np.ones((10, 12), dtype=int)
    labels[2:4, 2:4] = 0
    fig, ax = plotter.ROIs(labels, colorbar=False)
    assert len(ax.child_axes) == 0
    rp = RP.ROIproc(mi, list(masks[:2].repeat(4, axis=1)[:, :32].repeat(4, axis=2)[:, :, :40]))
    plotter.ROIs(rp)


def test_intensity_timetrace(sals_output, plotter):
    sals, mi, out = sals_output
    fig, ax = plotter.IntensityTimetrace(str(out))  # folder with Iavg.dat
    assert len(ax.lines) == 2 and ax.get_legend() is not None
    np.testing.assert_allclose(ax.lines[0].get_xdata(), sals.imgTimes.ravel())
    Iavg = sals.ROIaverageIntensity()
    fig, ax = plotter.IntensityTimetrace(Iavg, rois=[1], labels=['outer'])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), Iavg[:, 1])
    assert ax.get_xlabel() == 'image index'


def test_read_iavg_coordinate_columns(tmp_path, plotter):
    # Iavg.dat written by ROIproc before version 1.2 with 3 coordinate names: 2 coordinate columns only
    data = np.array([[0, 1, 10, 11, 12], [2, 3, 20, 21, 22]], dtype=float)
    np.savetxt(str(tmp_path / 'Iavg.dat'), data, delimiter='\t', header='x\ty\tw\tt0.000\tt0.500\tt1.000')
    Iavg, times, coords, names = Plotter._ReadIavg(str(tmp_path))
    np.testing.assert_array_equal(Iavg, data[:, 2:].T)
    np.testing.assert_array_equal(times, [0, 0.5, 1.0])
    np.testing.assert_array_equal(coords, data[:, :2])
    assert names == ['x', 'y']
    fig, ax = plotter.IntensityTimetrace(str(tmp_path))
    assert len(ax.lines) == 2
    np.testing.assert_array_equal(ax.lines[1].get_ydata(), [20, 21, 22])


def test_corr_functions(sals_output, plotter):
    sals, mi, out = sals_output
    fig, ax = plotter.CorrFunctions(str(out / 'g2m1_ROI000_e00.dat'))
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [1, 2])  # tau=0 (d0) not shown
    files = [str(out / 'g2m1_ROI{0:03d}_e00.dat'.format(r)) for r in range(2)]
    fig, ax = plotter.CorrFunctions(files, style='both')
    assert len(ax.lines) == 2 and [t.get_text() for t in ax.get_legend().get_texts()] == ['g2m1_ROI000_e00', 'g2m1_ROI001_e00']
    # file with standard errors
    sals.AverageG2M1(str(out), save_stderr=True, search_prefix=['cI_'], save_prefix=['g2m1err'])
    fig, ax = plotter.CorrFunctions(str(out / 'g2m1err_ROI000_e00.dat'))
    assert len(ax.containers) == 1  # error bars
    tau = np.logspace(-3, 1, 20)
    fig, ax = plotter.CorrFunctions(tau, [np.exp(-tau), np.exp(-2 * tau)], labels=['a', 'b'], errors=[0.01 * tau, 0.01 * tau])
    assert ax.get_xscale() == 'log' and ax.get_legend() is not None
    with pytest.raises(ValueError):
        plotter.CorrFunctions(tau)


def test_sls_profile(sals_output, plotter):
    sals, mi, out = sals_output
    fig, ax = plotter.SLSProfile(str(out / 'Iavg.dat'))
    assert len(ax.lines) == 6  # one profile per time
    np.testing.assert_allclose(ax.lines[0].get_xdata(), sals.ROIcoords[:, 0])
    q = np.linspace(0.1, 2, 10)
    fig, ax = plotter.SLSProfile(q, 1 / (1 + q**2), errors=0.01 * np.ones(10), labels='sample')
    assert ax.get_xscale() == 'log' and ax.get_yscale() == 'log' and ax.get_xlabel() == r'$q$'


def _write_g2m1_like(path, tau, values):
    """File in the format written by ROIproc.AverageG2M1() (one time interval)"""
    np.savetxt(path, np.column_stack([tau, values]), header='dt\tt2.50[0:6]', delimiter='\t', comments='#')


def test_drift_correction(tmp_path, plotter):
    tau = np.arange(0, 6.0)
    for roi in range(2):
        _write_g2m1_like(tmp_path / 'g2m1_ROI{0:03d}_e00.dat'.format(roi), tau, np.exp(-tau))
        _write_g2m1_like(tmp_path / 'g2m1cr_ROI{0:03d}_e00.dat'.format(roi), tau, np.exp(-0.1 * tau))
        _write_g2m1_like(tmp_path / 'avgdx_ROI{0:03d}_e00.dat'.format(roi), tau, 0.3 * tau)
        _write_g2m1_like(tmp_path / 'avgdy_ROI{0:03d}_e00.dat'.format(roi), tau, -0.1 * tau)
    fig, axes = plotter.DriftCorrection(str(tmp_path))
    assert len(axes) == 2 and len(axes[0].lines) == 4 and len(axes[1].lines) == 5  # + zero line
    np.testing.assert_allclose(axes[1].lines[0].get_ydata(), 0.3 * tau[1:])
    fig, axes = plotter.DriftCorrection(str(tmp_path), rois=[1])
    assert len(axes[0].lines) == 2
    with pytest.raises(ValueError):
        plotter.DriftCorrection(str(tmp_path / '..' / os.path.basename(tmp_path)), rois=[5])


# ---------------------------------------------------------------- ImgFilters

def test_envelope_diagnostics(plotter, rng):
    shape = (96, 96)
    yy, xx = np.indices(shape)
    img = 30 * make_speckle(shape, 2.0, rng) * (1 + 0.3 * np.cos(2 * np.pi * xx / 48))
    res = IF.EnvelopeDiagnostics(img)
    fig, axes = plotter.EnvelopeDiagnostics(res, image=img)
    assert len(axes) == 3 and len(axes[2].lines) == 2
    fig, axes = plotter.EnvelopeDiagnostics(res)
    assert len(axes) == 2


# ---------------------------------------------------------------- DLSfuncs

def _write_alv(path, tau, corr0, corr1):
    lines = ['ALV-7004 header line {0}'.format(i) for i in range(15)]
    lines += ['Angle [°]       :  90.0', 'Wavelength [nm]  :  632.8', 'Refractive Index :  1.332']
    lines += ['"Correlation"']
    lines += ['{0:.6e}\t{1:.6e}\t{2:.6e}'.format(*row) for row in zip(tau, corr0, corr1)]
    lines += ['"Count Rate"']
    lines += ['{0:.3f}\t{1:.3f}\t{2:.3f}'.format(t, 100.0, 101.0) for t in range(5)]
    path.write_text('\n'.join(lines) + '\n', encoding='latin-1')


def test_dls_figures(tmp_path, plotter):
    tau = np.logspace(-3, 2, 40)
    g = 0.8 * np.exp(-tau)
    _write_alv(tmp_path / '0001_0001.ASC', tau, g, 1.02 * g)
    _write_alv(tmp_path / '0002_0001.ASC', tau, g**2, g**2)
    fig, axes = plotter.DLSRawData(DLSfuncs.read_file(str(tmp_path / '0001_0001.ASC')))
    assert len(axes[0].lines) == 2 and len(axes[1].lines) == 2 and axes[0].get_xscale() == 'log'
    res = DLSfuncs.merge_results(str(tmp_path))
    fig, axes = plotter.DLSCorrelations(res)
    assert len(axes) == 3 and axes[2].get_yscale() == 'log'
    assert len(axes[0].containers) == 2  # error bars, one per angle
    distr = [np.exp(-(np.log10(DLSfuncs.CONTIN_GAMMA) - c)**2) for c in [0.0, 0.5]]
    fig, axes = plotter.DLSDistribution(distr, res)
    assert len(axes[0].lines) == 2
    np.testing.assert_allclose(axes[1].lines[1].get_xdata(), DLSfuncs.CONTIN_GAMMA / res['q'][1]**2)
    assert fig._suptitle.get_text() == 'CONTIN-like inversion'
    fig, axes = plotter.Figure(1, 2)
    fig.suptitle('my title')
    plotter.DLSDistribution(distr, res, ax=axes)
    assert fig._suptitle.get_text() == 'my title'  # figures given with ax= keep their title


# ---------------------------------------------------------------- package

_MODULES = sorted(f for f in os.listdir(os.path.dirname(DSH.__file__)) if f.endswith('.py') and f != 'Plotter.py')


@pytest.mark.parametrize('module', _MODULES)
def test_only_plotter_imports_matplotlib(module):
    with open(os.path.join(os.path.dirname(DSH.__file__), module), encoding='utf-8') as f:
        code = f.read()
    assert not re.search(r'^\s*(import|from)\s+matplotlib', code, flags=re.M)
    assert not re.search(r'^\s*(import|from)\s+.*Plotter', code, flags=re.M)
