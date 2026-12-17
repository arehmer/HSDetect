# -*- coding: utf-8 -*-
"""
Window of run_viewer.py: the frames of a live device or a .h5 file with
the boxes of a pipeline and, live, the recording controls.

Controls
--------
    Stream / Pipeline /   live: frames only, the pipeline runs, or videos
    Record                are recorded (always the whole frame)
    Start / Stop, Save    record parts of a video into one file; Save closes it
    Background            30 background frames at the start of a new video
    Delay [s]             wait before the background starts
    Restart, Delay [s]    pipeline with a background: new pipeline after the delay
    Frame / BgSub (b)     pipeline with a background: frame or frame minus background
    Play / Pause (Space)  file: playback at the frame rate of the recording
    Circle, −Median (m),  sensor circle, white outside, colour scale from inside;
    °C / dK               frame minus its median, unit
    Drag, scroll, toolbar move, zoom; zoomed in, the values are written in
"""

import time
import traceback

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button, CheckButtons, RadioButtons, TextBox

from viewer.recorder import BACKGROUND_FRAMES
from viewer.sources import DeviceLost

POLL_MS = 40                    # timer of the live view and the playback
STATUS_MS = 200                 # recording status
CLIM_PERCENTILES = (1, 99)      # colour scale per frame, followed slowly
CLIM_ALPHA = 0.1
MAX_VALUES_SHOWN = 16           # values written in once this few pixels are visible
ZOOM_STEP = 1.25                # per scroll step

CMAP = 'plasma'
CMAP_MEDIAN = 'RdBu_r'          # minus the median: white at 0
OUTSIDE_COLOR = 'white'         # with the circle on, the area outside it
PANEL_FACE = '#f2f2f2'
PANEL_EDGE = '#a0a0a0'
SCREEN_SHARE = 0.75             # of the screen height at startup
FONTSIZE = 9                    # of the controls at FIGSIZE, scaled with the window
RADIO_SIZE = 60                 # marker areas [pt^2] of the radio buttons and the
CHECK_SIZE = 150                # check box at FONTSIZE (matplotlib: 25)
FIGSIZE = (8.5, 8.0)

# [left, bottom, width, height] in figure fractions
LAYOUT = {
    'ax': [0.08, 0.20, 0.78, 0.77],
    'panel': [0.02, 0.02, 0.96, 0.14],
    # 1st row: mode, source and model, display buttons
    'mode': [0.03, 0.095, 0.30, 0.05],
    'info': (0.04, 0.12),
    'info_live': (0.34, 0.12),          # right of the mode
    'circle': [0.65, 0.10, 0.09, 0.04],
    'median': [0.75, 0.10, 0.10, 0.04],
    'unit': [0.86, 0.10, 0.10, 0.04],
    # 2nd row: recording and its status, or playback of a file
    'background': [0.03, 0.03, 0.16, 0.05],
    'delay_label': (0.27, 0.055),
    'delay': [0.275, 0.035, 0.06, 0.04],
    'start': [0.35, 0.03, 0.105, 0.05],
    'save': [0.465, 0.03, 0.105, 0.05],
    'restart': [0.35, 0.03, 0.105, 0.05],       # pipeline mode, with the delay
    'status': (0.96, 0.055),
    'play': [0.04, 0.035, 0.12, 0.045],
    'bgsub': [0.465, 0.03, 0.105, 0.05],        # pipeline with a background
}


def dk_to_celsius(value):
    return np.asarray(value, dtype=float) / 10.0 - 273.15


def celsius_to_dk(value):
    return (np.asarray(value, dtype=float) + 273.15) * 10.0


def text_color(im, value) -> str:
    """Black or white, whichever is readable on the pixel's colour."""
    r, g, b, _ = im.cmap(im.norm(value))
    return 'k' if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else 'w'


def has_background(pipeline) -> bool:
    """The pipeline (run_live.Pipeline) has a background engine."""
    def names(value):
        if isinstance(value, dict):
            yield value.get('name')
            for v in value.values():
                yield from names(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                yield from names(v)
    return any(n in pipeline.BACKGROUND_ENGINES for n in names(pipeline.engine.save()))


def detection_mask(shape: tuple, array_type=None, sensor_type=None):
    """
    Pixels inside the sensor circle of sensor_type, else of the first
    sensor with this frame shape (and array_type) that has one; None if
    there is none.
    """
    from hspy.tparray import SensorTypes, TPArray

    for candidate in [sensor_type] if sensor_type else SensorTypes.values():
        try:
            tparray = TPArray(SensorType=candidate)
        except Exception:
            continue
        if tuple(tparray._npsize) != tuple(shape) or \
                array_type is not None and tparray.ArrayType != array_type:
            continue
        mask = np.asarray(tparray._detection_mask).astype(bool)
        if not mask.all():
            return mask
    return None


class Viewer:
    """
    source is a started sources.LiveSource or a sources.FileSource;
    pipeline a run_live.Pipeline, which make_pipeline() builds anew to
    reset it. Both None without a model.
    """

    def __init__(self, source, pipeline=None, make_pipeline=None,
                 model_name: str = 'no model'):
        self.source = source
        self.live = hasattr(source, 'latest')
        self.recorder = getattr(source, 'recorder', None)
        self.make_pipeline = make_pipeline
        self.model_name = model_name
        self.pipeline = pipeline
        self.restartable = pipeline is not None and has_background(pipeline)
        self.restart_at = None          # time of a pending pipeline restart
        self.restart_msg = None         # shown in pipeline mode after a restart
        self.idx = 0                    # frame number given to the pipeline
        # Live: Stream (frames only), Pipeline (with a model), Record
        self.modes = ['Stream', 'Pipeline', 'Record'] if pipeline else ['Stream', 'Record']
        self.mode = 'Pipeline' if pipeline else 'Stream'
        self.celsius = False
        self.minus_median = False
        self.show_bgsub = False         # pipeline: frame minus background instead of the frame
        self.bgsub_shown = False        # the current image is a background subtraction
        self.frames = (None, None)      # (frame, bgsub) of the last pipeline call
        self.show_circle = False
        self.clim = None
        self.raw = None                 # last frame of the source
        self.shown = None               # frame shown for it (pipeline output)
        self.image = None               # that, minus the median if switched on
        self.box_artists = []
        self.value_artists = []
        self.circle_artists = []
        self.error = None
        self.lost = False
        self.t_first = time.monotonic()

        sensor_type = self.pipeline.SensorType if self.pipeline else None
        self.mask = detection_mask((source.height, source.width), source.ArrayType,
                                   sensor_type)

        # File playback: position, and the time playback (re)started at
        self.i = -1
        self.playing = False
        self.play_ref = None            # (time, frame position) of the start

        for keymap, key in [('keymap.save', 's'), ('keymap.fullscreen', 'f')]:
            if key in plt.rcParams[keymap]:
                plt.rcParams[keymap].remove(key)
        self._build()

    # ------------------------------ Building ------------------------------

    def _build(self):
        self.fig = plt.figure(figsize=FIGSIZE)
        self._fit_to_screen()
        self.fig.canvas.manager.set_window_title(f'HSDetect - {self.source.name}')

        h, w = self.source.height, self.source.width
        self.ax = self.fig.add_axes(LAYOUT['ax'])
        self.ax.set_anchor('C')
        self.im = self.ax.imshow(np.zeros((h, w)), cmap=CMAP, interpolation='nearest',
                                 extent=(0, w, h, 0))
        self.im.format_cursor_data = self._format_cursor_value
        self.cbar = self.fig.colorbar(self.im, cax=self.ax.inset_axes([1.03, 0, 0.04, 1]))

        x, y, pw, ph = LAYOUT['panel']
        self.fig.add_artist(FancyBboxPatch(
            (x, y), pw, ph, boxstyle='round,pad=0,rounding_size=0.01',
            transform=self.fig.transFigure, facecolor=PANEL_FACE,
            edgecolor=PANEL_EDGE, linewidth=1, zorder=-1))

        self.info = self.fig.text(*LAYOUT['info'], '', ha='left', va='center')
        self.texts = [self.info]

        self.btn_circle = None
        if self.mask is not None:
            self.btn_circle = self._button('circle', 'Circle: off', self.toggle_circle)
        self.btn_median = self._button('median', '−Median', self.toggle_median)
        self.btn_unit = self._button('unit', '°C', self.toggle_unit)

        self.status = self.fig.text(*LAYOUT['status'], '', ha='right', va='center')
        self.texts.append(self.status)

        self.btn_play = None
        self.radio_mode = None
        self.btn_bgsub = None
        if self.restartable:
            self.btn_bgsub = self._button('bgsub', 'BgSub', self.toggle_bgsub)
        if not self.live:
            self.btn_play = self._button('play', 'Play', self.toggle_play)
        elif self.recorder is not None:
            self._build_record()

        self.timer = self.fig.canvas.new_timer(interval=POLL_MS)
        self.timer.add_callback(self._tick)

        self.ax.callbacks.connect('xlim_changed', lambda ax: self._redraw_values())
        self.ax.callbacks.connect('ylim_changed', lambda ax: self._redraw_values())
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        self.fig.canvas.mpl_connect('resize_event', lambda event: self._scale_fonts())
        self.fig.canvas.mpl_connect('close_event', lambda event: self._on_close())
        self.drag = None
        self.fig.canvas.mpl_connect('button_press_event', self._on_press)
        self.fig.canvas.mpl_connect('motion_notify_event', self._on_drag)
        self.fig.canvas.mpl_connect('button_release_event', self._on_release)
        self.fig.canvas.mpl_connect('scroll_event', self._on_scroll)

    def _button(self, key: str, label: str, on_click) -> Button:
        button = Button(self.fig.add_axes(LAYOUT[key]), label)
        button.on_clicked(lambda event: on_click())
        self.texts.append(button.label)
        return button

    def _plain_axes(self, key: str):
        ax = self.fig.add_axes(LAYOUT[key])
        ax.set_facecolor(PANEL_FACE)
        for spine in ax.spines.values():
            spine.set_visible(False)
        return ax

    def _build_record(self):
        self.info.set_position(LAYOUT['info_live'])
        self.radio_mode = RadioButtons(self._plain_axes('mode'), self.modes,
                                       active=self.modes.index(self.mode),
                                       layout='horizontal', activecolor='tab:blue')
        self.radio_mode.on_clicked(self.set_mode)
        self.check_bg = CheckButtons(self._plain_axes('background'), ['Background'])
        self.delay_label = self.fig.text(*LAYOUT['delay_label'], 'Delay [s]',
                                         ha='right', va='center')
        self.delay_box = TextBox(self.fig.add_axes(LAYOUT['delay']), '', initial='0',
                                 textalignment='center')
        self.btn_start = self._button('start', 'Start', self.toggle_record)
        self.btn_save = self._button('save', 'Save', self.save_record)
        self.texts += [self.delay_label, self.delay_box.text_disp,
                       *self.radio_mode.labels, *self.check_bg.labels]
        self.record_widgets = [self.check_bg, self.delay_box, self.btn_start,
                               self.btn_save, self.delay_label]

        # Pipeline mode with a background: restart after a delay
        self.pipe_delay_label = self.fig.text(*LAYOUT['delay_label'], 'Delay [s]',
                                              ha='right', va='center')
        self.pipe_delay_box = TextBox(self.fig.add_axes(LAYOUT['delay']), '', initial='0',
                                      textalignment='center')
        self.btn_restart = self._button('restart', 'Restart', self.toggle_restart)
        self.texts += [self.pipe_delay_label, self.pipe_delay_box.text_disp]
        self.pipe_widgets = [self.pipe_delay_label, self.pipe_delay_box, self.btn_restart]
        if self.btn_bgsub is not None:
            self.pipe_widgets.append(self.btn_bgsub)

        self.status_timer = self.fig.canvas.new_timer(interval=STATUS_MS)
        self.status_timer.add_callback(self._update_status)
        self._show_record_widgets()

    def _fit_to_screen(self):
        """Window at SCREEN_SHARE of the screen height (Tk backend only)."""
        try:
            window = self.fig.canvas.manager.window
            screen_w, screen_h = window.winfo_screenwidth(), window.winfo_screenheight()
        except Exception:
            return
        h = SCREEN_SHARE * screen_h
        w = min(h * FIGSIZE[0] / FIGSIZE[1], 0.95 * screen_w)
        h = w * FIGSIZE[1] / FIGSIZE[0]
        self.fig.set_size_inches(w / self.fig.dpi, h / self.fig.dpi, forward=True)

    def _scale_fonts(self):
        """Font size of the controls follows the window size."""
        w, h = self.fig.get_size_inches()
        size = float(np.clip(FONTSIZE * min(w / FIGSIZE[0], h / FIGSIZE[1]), 6, 16))
        for text in self.texts:
            text.set_fontsize(size)
        if self.radio_mode is None:
            return
        # Radio circles and check box grow with the fonts (marker sizes are
        # areas); each label starts a few points right of its marker
        scale = (size / FONTSIZE) ** 2
        for markers, frames, labels, area in [
                (self.radio_mode._buttons, None, self.radio_mode.labels, RADIO_SIZE * scale),
                (self.check_bg._buttons, self.check_bg._frames, self.check_bg.labels,
                 CHECK_SIZE * scale)]:
            markers.set_sizes([area] * len(labels))
            if frames is not None:
                frames.set_sizes([area] * len(labels))
            gap = (np.sqrt(area) / 2 + 3) * self.fig.dpi / 72 / max(labels[0].axes.bbox.width, 1)
            for (x, _), label in zip(markers.get_offsets(), labels):
                label.set_x(x + gap)

    # ------------------------------ Running -------------------------------

    def run(self):
        self._scale_fonts()
        if self.live:
            self.info.set_text(f'{self.source.name}   waiting for the first frame ...')
            self.timer.start()
            if self.recorder is not None:
                self.status_timer.start()
        else:
            self._show_file_frame(0)
            self.toggle_play()
        plt.show()

    def _on_close(self):
        self.timer.stop()
        if self.recorder is not None:
            self.status_timer.stop()

    def _tick(self):
        if self.live:
            self._poll_live()
        else:
            self._play_step()

    # ------------------------------ Live ----------------------------------

    def _poll_live(self):
        try:
            frame = self.source.latest()
        except DeviceLost as e:
            self.timer.stop()
            self.lost = True
            if self.recorder is not None:
                self.recorder.stop()        # the file stays open for Save
            self._set_info(f'{e}', 'red')
            return
        if frame is None:
            if self.raw is None and time.monotonic() - self.t_first > self.source.first_frame_s:
                self._set_info(f'no frame from {self.source.name} yet', 'red')
            return
        self._show(frame['image'], run_pipeline=self.mode == 'Pipeline')

    def _live_info(self) -> str:
        src = self.source
        rate = f'{src.frame_rate:.1f} fps' if src.frame_rate else '... fps'
        model = self.model_name if self.mode == 'Pipeline' else self.mode.lower()
        return f'{src.name}   {src.width}x{src.height}   {rate}   |   {model}'

    # ------------------------------ File ----------------------------------

    def toggle_play(self):
        if self.playing:
            self.playing = False
            self.timer.stop()
        else:
            if self.i >= self.source.n_frames - 1:
                self._restart_pipeline()
                self.i = -1
            self.playing = True
            self.play_ref = (time.monotonic(), self.i)
            self.timer.start()
        self.btn_play.label.set_text('Pause' if self.playing else 'Play')
        self.fig.canvas.draw_idle()

    def _play_step(self):
        """Every frame up to the one due now goes through the pipeline, the
        last one is shown."""
        t0, i0 = self.play_ref
        due = min(i0 + 1 + int((time.monotonic() - t0) * self.source.fps),
                  self.source.n_frames - 1)
        while self.i < due:
            self._show_file_frame(self.i + 1, draw=self.i + 1 == due)
        if self.i >= self.source.n_frames - 1:
            self.toggle_play()

    def _show_file_frame(self, i: int, draw: bool = True):
        self.i = i
        raw = self.source.frame(i)
        if not draw:
            if self.pipeline is not None:
                self._run_pipeline(raw)
            return
        self._show(raw, run_pipeline=True)

    def _file_info(self) -> str:
        src = self.source
        return (f'{src.name}   frame {self.i + 1} / {src.n_frames}   '
                f'{src.fps:g} fps   |   {self.model_name}')

    # ------------------------------ Pipeline ------------------------------

    def _restart_pipeline(self):
        """Fresh pipeline state: background, tracks and frame number."""
        if self.make_pipeline is not None:
            self.pipeline = self.make_pipeline()
        self.idx = 0
        self.error = None

    def _run_pipeline(self, raw: np.ndarray):
        """(frame to show, boxes) of the pipeline."""
        try:
            shown, boxes = self.pipeline(np.asarray(raw, np.uint16), self.idx)
            self.frames = (shown, self.pipeline.bgsub)
        except Exception as e:
            if self.error is None:
                traceback.print_exc()
            self.error = f'pipeline error: {e}'
            shown, boxes = raw, None
            self.frames = (None, None)
        self.idx += 1
        return shown, boxes

    # ------------------------------ Display -------------------------------

    def _show(self, raw: np.ndarray, run_pipeline: bool):
        shown, boxes = raw, None
        self.frames = (None, None)
        if run_pipeline and self.pipeline is not None:
            shown, boxes = self._run_pipeline(raw)
        self.raw = raw
        self._set_shown(shown)
        self.image = self._display(self.shown)
        self.im.set_data(self.image)
        self._follow_clim(self.image)
        self._draw_boxes(boxes)
        if self.error:
            self._set_info(self.error, 'red')
        elif not self.lost:
            self._set_info(self._live_info() if self.live else self._file_info())
        self._redraw_values()
        self.fig.canvas.draw_idle()

    def _set_shown(self, shown):
        """The frame, or with BgSub on its background subtraction once valid."""
        bgsub = self.frames[1]
        shown_before = self.bgsub_shown
        self.bgsub_shown = self.show_bgsub and bgsub is not None
        if self.bgsub_shown != shown_before:
            self.clim = None            # other value range, e.g. once the background is valid
        self.shown = np.asarray(bgsub if self.bgsub_shown else shown, dtype=np.float32)

    @property
    def _diff(self) -> bool:
        """The image is a difference (around 0): minus median or background."""
        return self.minus_median or self.bgsub_shown

    def _set_info(self, text: str, color: str = 'black'):
        if self.info.get_text() != text or self.info.get_color() != color:
            self.info.set_text(text)
            self.info.set_color(color)
            self.fig.canvas.draw_idle()

    def _circle_on(self, image: np.ndarray) -> bool:
        return self.show_circle and self.mask is not None and self.mask.shape == image.shape

    def _display(self, image: np.ndarray) -> np.ndarray:
        """image minus its median (inside the circle) if switched on."""
        if not self.minus_median:
            return image
        inside = image[self.mask] if self.mask is not None \
            and self.mask.shape == image.shape else image
        return image - np.float32(np.median(inside))

    def _follow_clim(self, image: np.ndarray):
        """Colour scale follows the scene slowly, so it does not flicker."""
        values = image[self.mask] if self._circle_on(image) else image
        lo, hi = np.percentile(values, CLIM_PERCENTILES)
        if self.clim is None:
            self.clim = np.array([lo, hi], dtype=float)
        else:
            self.clim += CLIM_ALPHA * (np.array([lo, hi]) - self.clim)
        vmin, vmax = self.clim
        vmax = max(vmax, vmin + 1)
        if self._diff:
            a = max(abs(vmin), abs(vmax), 1.0)
            vmin, vmax = -a, a
        self.im.set_cmap(CMAP_MEDIAN if self._diff else CMAP)
        self.im.set_clim(vmin, vmax)
        self._update_colorbar()

    def _update_colorbar(self):
        """Ticks at round values of the current unit."""
        vmin, vmax = self.im.get_clim()
        locator = MaxNLocator(nbins=6)
        if self.celsius and self._diff:
            ticks_k = locator.tick_values(vmin / 10, vmax / 10)
            ticks, labels = ticks_k * 10, [f'{k:+.1f}' for k in ticks_k]
        elif self.celsius:
            ticks_c = locator.tick_values(dk_to_celsius(vmin), dk_to_celsius(vmax))
            ticks, labels = celsius_to_dk(ticks_c), [f'{c:.1f}' for c in ticks_c]
        else:
            ticks = locator.tick_values(vmin, vmax)
            labels = [f'{t:+.0f}' if self._diff else f'{t:.0f}' for t in ticks]
        self.cbar.ax.set_title(self._unit(), fontsize=FONTSIZE)
        inside = (ticks >= vmin) & (ticks <= vmax)
        self.cbar.set_ticks(ticks[inside], labels=np.array(labels)[inside])

    def _draw_boxes(self, boxes):
        from run_live import box_style

        for artist in self.box_artists:
            artist.remove()
        self.box_artists = []
        for box in ([] if boxes is None else boxes.itertuples()):
            bgr, above, inside = box_style(box)
            color = tuple(c / 255 for c in reversed(bgr))
            x, y = box.xtl, box.ytl
            self.box_artists.append(self.ax.add_patch(Rectangle(
                (x, y), box.xbr - x, box.ybr - y, fill=False, lw=1.8, ec=color,
                zorder=3)))
            self.box_artists.append(self.ax.text(
                x, y - 0.3, above, color=color, fontsize=FONTSIZE, fontweight='bold',
                va='bottom', clip_on=True))
            if inside:
                self.box_artists.append(self.ax.text(
                    x + 0.5, y + 0.5, inside, color=color, fontsize=FONTSIZE,
                    va='top', clip_on=True))

    def _redraw_values(self):
        """Values written into the pixels when zoomed in."""
        for artist in self.value_artists:
            artist.remove()
        self.value_artists = []
        if self.image is None:
            return
        h, w = self.image.shape
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        c0, c1 = max(0, int(np.floor(x0))), min(w, int(np.ceil(x1)))
        r0, r1 = max(0, int(np.floor(y0))), min(h, int(np.ceil(y1)))
        if c1 - c0 > MAX_VALUES_SHOWN or r1 - r0 > MAX_VALUES_SHOWN:
            return
        for r in range(r0, r1):
            for c in range(c0, c1):
                if self._circle_on(self.image) and not self.mask[r, c]:
                    continue
                value = self.image[r, c]
                self.value_artists.append(self.ax.text(
                    c + 0.5, r + 0.5, self._format_value(value), ha='center',
                    va='center', fontsize=8, color=text_color(self.im, value)))
        self.fig.canvas.draw_idle()

    def _redraw(self):
        """Shows the current frame again after a display setting changed."""
        if self.image is None:
            self.fig.canvas.draw_idle()
            return
        self.clim = None
        self.image = self._display(self.shown)
        self.im.set_data(self.image)
        self._follow_clim(self.image)
        self._redraw_values()
        self.fig.canvas.draw_idle()

    # ------------------------------ Settings ------------------------------

    def toggle_circle(self):
        self.show_circle = not self.show_circle
        self.btn_circle.label.set_text(f'Circle: {"on" if self.show_circle else "off"}')
        for artist in self.circle_artists:
            artist.remove()
        self.circle_artists = []
        if self.show_circle:
            h, w = self.mask.shape
            rows, cols = np.nonzero(self.mask)
            r = float(np.hypot(rows - (h - 1) / 2, cols - (w - 1) / 2).max()) + 0.5
            # Frame area with the circle cut out (opposite direction), so the
            # border follows the circle, not the pixels
            t = np.linspace(0, 2 * np.pi, 361)
            ring = np.column_stack([w / 2 + r * np.cos(t), h / 2 - r * np.sin(t)])
            # A pixel beyond the frame, so no edge of it shows through
            vertices = np.vstack([[(-1, -1), (w + 1, -1), (w + 1, h + 1), (-1, h + 1),
                                   (-1, -1)], ring])
            codes = ([Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY]
                     + [Path.MOVETO] + [Path.LINETO] * (len(ring) - 2) + [Path.CLOSEPOLY])
            self.circle_artists = [
                self.ax.add_patch(PathPatch(Path(vertices, codes), fc=OUTSIDE_COLOR,
                                            ec='none', zorder=2)),
                self.ax.add_patch(Circle((w / 2, h / 2), r, fill=False, ec='k', lw=1.2,
                                         ls='--', zorder=2))]
        self._redraw()

    def toggle_median(self):
        self.minus_median = not self.minus_median
        self.btn_median.label.set_text('Raw' if self.minus_median else '−Median')
        self._set_unit_button()
        self._redraw()

    def toggle_bgsub(self):
        if self.btn_bgsub is None:
            return
        self.show_bgsub = not self.show_bgsub
        self.btn_bgsub.label.set_text('Frame' if self.show_bgsub else 'BgSub')
        if self.frames[0] is not None:
            self._set_shown(self.frames[0])
        self._set_unit_button()
        self._redraw()

    def toggle_unit(self):
        self.celsius = not self.celsius
        self._set_unit_button()
        self._update_colorbar()
        self._redraw_values()
        self.fig.canvas.draw_idle()

    def _set_unit_button(self):
        """The button offers the other unit."""
        self.btn_unit.label.set_text('dK' if self.celsius else self._unit(celsius=True))

    def _unit(self, celsius: bool = None) -> str:
        celsius = self.celsius if celsius is None else celsius
        if not celsius:
            return 'dK'
        return 'K' if self._diff else '°C'

    def _format_value(self, value) -> str:
        value = float(value)
        if self._diff:
            return f'{value / 10:+.1f}' if self.celsius else f'{value:+.0f}'
        if self.celsius:
            return f'{float(dk_to_celsius(value)):.1f}'
        return f'{value:.0f}'

    def _format_cursor_value(self, value) -> str:
        if value is None or np.ma.is_masked(value):
            return ''
        return f'[{self._format_value(value)} {self._unit()}]'

    # ------------------------------ Recording -----------------------------

    def set_mode(self, mode: str):
        """Pipeline or Record; locked while a recording part is running."""
        if mode == self.mode:
            return
        if self.recorder.state in ('waiting', 'background', 'recording'):
            self.radio_mode.set_active(self.modes.index(self.mode))
            return
        self.mode = mode
        self.restart_at = self.restart_msg = None
        self.btn_restart.label.set_text('Restart')
        if mode == 'Pipeline':
            self._restart_pipeline()
        self._draw_boxes(None)
        self._show_record_widgets()
        self._update_status()

    def _show_record_widgets(self):
        record = self.mode == 'Record'
        pipe = self.mode == 'Pipeline' and self.restartable
        for widgets, on in ((self.record_widgets, record), (self.pipe_widgets, pipe)):
            for widget in widgets:
                if hasattr(widget, 'ax'):
                    # Hidden widgets still get clicks, so they are switched off too
                    widget.ax.set_visible(on)
                    widget.active = on
                else:
                    widget.set_visible(on)
        self.fig.canvas.draw_idle()

    def _update_status(self):
        """Timer tick: recording, then a pending pipeline restart."""
        self._update_record()
        self._update_restart()

    def toggle_restart(self):
        """Restart after the delay; during the delay: cancel."""
        if self.mode != 'Pipeline' or not self.restartable:
            return
        if self.restart_at is not None:
            self.restart_at = self.restart_msg = None
        else:
            try:
                delay = self._delay(self.pipe_delay_box)
            except ValueError:
                self.restart_msg = 'invalid delay'
                self._update_restart()
                return
            self.restart_at = time.monotonic() + delay
        self._update_restart()

    def _update_restart(self):
        """Restarts the pipeline once the delay is over; status and button."""
        if self.mode != 'Pipeline' or not self.restartable:
            return
        label = 'Restart'
        if self.restart_at is not None:
            remaining = self.restart_at - time.monotonic()
            if remaining <= 0:
                self.restart_at = None
                self._restart_pipeline()
                self.restart_msg = 'pipeline restarted'
            else:
                label = 'Cancel'
                self._set_status(f'restart in {np.ceil(remaining):.0f} s', 'tab:orange')
        if self.restart_at is None and self.restart_msg:
            self._set_status(self.restart_msg,
                             'red' if self.restart_msg.startswith('invalid') else 'tab:green')
        if self.btn_restart.label.get_text() != label:
            self.btn_restart.label.set_text(label)
            self.fig.canvas.draw_idle()

    def _delay(self, box=None):
        box = self.delay_box if box is None else box
        text = box.text.strip().replace(',', '.') or '0'
        value = float(text)
        if not np.isfinite(value) or value < 0:
            raise ValueError(text)
        return value

    def toggle_record(self):
        if self.mode != 'Record':
            return
        rec = self.recorder
        if rec.state in ('waiting', 'background', 'recording'):
            rec.stop()
        else:
            # The delay is only for the background
            background = rec.state == 'idle' and self.check_bg.get_status()[0]
            try:
                delay = self._delay() if background else 0.0
            except ValueError:
                self._set_status('invalid delay', 'red')
                return
            rec.start(delay, background)
        self._update_record()

    def save_record(self):
        if self.mode != 'Record' or not self.recorder.has_file \
                or self.recorder.state == 'background':
            return
        self.recorder.save()
        self._update_record()

    def _set_status(self, text: str, color: str = 'black'):
        if self.status.get_text() != text or self.status.get_color() != color:
            self.status.set_text(text)
            self.status.set_color(color)
            self.fig.canvas.draw_idle()

    def _update_record(self):
        """Timer tick: recording state, buttons."""
        rec = self.recorder
        st = rec.status()
        running = st['state'] in ('waiting', 'background', 'recording')
        label = 'Stop' if running else ('Continue' if rec.has_file else 'Start')
        if self.btn_start.label.get_text() != label:
            self.btn_start.label.set_text(label)
            self.fig.canvas.draw_idle()
        record = self.mode == 'Record'
        save_on = rec.has_file and st['state'] != 'background'
        self.btn_save.active = record and save_on
        self.btn_save.label.set_color('black' if save_on else 'grey')
        # Background only for a new video, the delay only for the background
        new = st['state'] == 'idle'
        if not new and self.check_bg.get_status()[0]:
            self.check_bg.set_active(0)
        self.check_bg.active = record and new
        self.check_bg.labels[0].set_color('black' if new else 'grey')
        delay_on = new and self.check_bg.get_status()[0]
        self.delay_box.active = record and delay_on
        self.delay_label.set_color('black' if delay_on else 'grey')
        self.delay_box.text_disp.set_color('black' if delay_on else 'grey')

        total = f'({st["seconds"]:.0f} s, {st["n_frames"]} frames)'
        if st['error']:
            self._set_status(f'recording failed: {st["error"]}', 'red')
        elif st['state'] == 'waiting':
            if st['next'] == 'background':
                self._set_status(f'background in {np.ceil(st["remaining"]):.0f} s',
                                 'tab:orange')
            else:
                self._set_status('starting ...', 'tab:orange')     # until the next frame
        elif st['state'] == 'background':
            self._set_status(f'● background {st["n_background"]}/'
                             f'{BACKGROUND_FRAMES}', 'red')
        elif st['state'] == 'recording':
            # The running part, in brackets the whole video
            self._set_status(f'● REC {st["elapsed"]:.0f} s   {st["n_part"]} frames   '
                             f'{total}', 'red')
        elif st['state'] == 'paused':
            self._set_status(f'paused   {total}', 'black')
        elif st['saved'] is not None:
            path, n_saved = st['saved']
            self._set_status(f'saved {path.name} ({n_saved} frames)', 'tab:green')
        else:
            self._set_status('')

    # ------------------------------ Mouse and keys ------------------------

    def _on_key(self, event):
        if self.recorder is not None and (self.delay_box.capturekeystrokes
                                          or self.pipe_delay_box.capturekeystrokes):
            return
        if event.key == 'm':
            self.toggle_median()
        elif event.key == 'b':
            self.toggle_bgsub()
        elif event.key == ' ' and self.btn_play is not None:
            self.toggle_play()

    def _toolbar_busy(self) -> bool:
        toolbar = getattr(self.fig.canvas, 'toolbar', None)
        return toolbar is not None and toolbar.mode != ''

    def _on_press(self, event):
        if event.button != 1 or event.inaxes is not self.ax or self._toolbar_busy():
            return
        self.drag = {'xy': (event.x, event.y),
                     'to_data': self.ax.transData.inverted().frozen(),
                     'xlim': self.ax.get_xlim(), 'ylim': self.ax.get_ylim()}

    def _on_drag(self, event):
        if self.drag is None:
            return
        to_data = self.drag['to_data']
        x0, y0 = to_data.transform(self.drag['xy'])
        x1, y1 = to_data.transform((event.x, event.y))
        xlim, ylim = self.drag['xlim'], self.drag['ylim']
        self.ax.set_xlim(xlim[0] - (x1 - x0), xlim[1] - (x1 - x0))
        self.ax.set_ylim(ylim[0] - (y1 - y0), ylim[1] - (y1 - y0))
        self.fig.canvas.draw_idle()

    def _on_release(self, event):
        if event.button == 1:
            self.drag = None

    def _on_scroll(self, event):
        """Zoom around the mouse, at most out to the whole frame."""
        if event.inaxes is not self.ax or event.xdata is None:
            return
        factor = 1 / ZOOM_STEP if event.button == 'up' else ZOOM_STEP
        h, w = self.source.height, self.source.width
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        if factor > 1 and abs(x1 - x0) * factor >= w:
            self.ax.set_xlim(0, w)
            self.ax.set_ylim(h, 0)
        else:
            x, y = event.xdata, event.ydata
            self.ax.set_xlim(x + (x0 - x) * factor, x + (x1 - x) * factor)
            self.ax.set_ylim(y + (y0 - y) * factor, y + (y1 - y) * factor)
        self.fig.canvas.draw_idle()
