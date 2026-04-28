from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import select
import sys
import termios
import threading
import time
import tty

try:
    import plotext as plt
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
except ImportError:  # pragma: no cover - optional UI dependency fallback.
    Console = Group = Live = Panel = Table = Text = plt = None


def should_use_tui(enabled: bool) -> bool:
    return bool(enabled and Live is not None and sys.stdout.isatty())


def _format_seconds(seconds: float | None) -> str:
    if seconds is None or math.isnan(seconds):
        return "unknown"
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _format_float(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def _format_percent(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value * 100:.2f}%"


@dataclass(frozen=True)
class MetricPoint:
    step: int
    epoch: float
    value: float


@dataclass
class ChartCell:
    char: str = " "
    style: str = ""


@dataclass(frozen=True)
class ChartData:
    header: str
    rows: list[tuple[str, list[ChartCell]]]
    axis: str
    step_labels: str
    epoch_labels: str


def _values(points: list[MetricPoint]) -> list[float]:
    return [point.value for point in points]


def _delta(points: list[MetricPoint], lower_is_better: bool) -> str:
    values = _values(points)
    if len(values) < 2:
        return "FLAT"

    diff = values[-1] - values[0]
    if abs(diff) < 1e-12:
        return "FLAT 0.0000"

    direction = "UP" if diff > 0 else "DOWN"
    good = diff < 0 if lower_is_better else diff > 0
    marker = "+" if good else "-"
    return f"{direction} {marker}{abs(diff):.4f}"


def _trend_style(points: list[MetricPoint], lower_is_better: bool) -> str:
    values = _values(points)
    if len(values) < 2:
        return "dim"
    diff = values[-1] - values[0]
    if abs(diff) < 1e-12:
        return "dim"
    good = diff < 0 if lower_is_better else diff > 0
    return "green" if good else "red"


def _trim(line: str, width: int) -> str:
    if len(line) <= width:
        return line
    if width <= 3:
        return line[:width]
    return f"{line[: width - 3]}..."


def _axis_label(value: float, percent: bool) -> str:
    if percent:
        return f"{value * 100:6.1f}%"
    return f"{value:7.3f}"


def _endpoint_line(left: str, right: str, width: int) -> str:
    if len(left) + len(right) >= width:
        return left[:width]
    return f"{left}{' ' * (width - len(left) - len(right))}{right}"


def _place(canvas: list[list[ChartCell]], row: int, col: int, style: str) -> None:
    if row < 0 or row >= len(canvas) or col < 0 or col >= len(canvas[0]):
        return
    current = canvas[row][col]
    current.char = "*"
    current.style = style


def _project_points(
    points: list[MetricPoint],
    x_max: int,
    y_min: float,
    y_max: float,
    plot_width: int,
    plot_height: int,
) -> list[tuple[int, int]]:
    projected = []
    y_span = y_max - y_min
    for point in points:
        col = round((point.step / x_max) * (plot_width - 1)) if x_max > 0 else 0
        ratio = (point.value - y_min) / y_span if y_span > 0 else 0.5
        row = round((1 - ratio) * (plot_height - 1))
        projected.append((col, row))
    return projected


def _draw_series(canvas: list[list[ChartCell]], projected: list[tuple[int, int]], style: str) -> None:
    if not projected:
        return

    previous_col, previous_row = projected[0]
    _place(canvas, previous_row, previous_col, style)
    for col, row in projected[1:]:
        col_delta = col - previous_col
        if col_delta == 0:
            _place(canvas, row, col, style)
        else:
            for current_col in range(min(previous_col, col), max(previous_col, col) + 1):
                ratio = (current_col - previous_col) / col_delta
                current_row = round(previous_row + ratio * (row - previous_row))
                _place(canvas, current_row, current_col, style)
        previous_col, previous_row = col, row


def _tick_steps(x_max: int, plot_width: int, target_epochs: float) -> list[int]:
    # 터미널 가로폭보다 스텝이 적으면 매 스텝을 전부 추가하고, 넘치면 가로칸 당 하나씩 매핑
    if x_max <= plot_width:
        steps = list(range(x_max + 1))
    else:
        steps = []
        for col in range(plot_width):
            step = round((col / (plot_width - 1)) * x_max) if plot_width > 1 else 0
            if step not in steps:
                steps.append(step)

    # 라벨링 시 공간이 좁아 겹칠 경우 가장 중요한 양 끝(마지막 스텝, 0 스텝)을 우선 표시
    prioritized = []
    if x_max in steps:
        prioritized.append(x_max)
    if 0 in steps and 0 not in prioritized:
        prioritized.append(0)
    for step in steps:
        if step not in prioritized:
            prioritized.append(step)
    return prioritized


def _label_ticks(labels: list[tuple[int, str]], width: int) -> str:
    line = [" "] * width
    occupied = [False] * width
    for col, label in labels:
        start = max(0, min(width - len(label), col - len(label) // 2))
        end = start + len(label)
        if any(occupied[start:end]):
            continue
        line[start:end] = label
        for index in range(start, end):
            occupied[index] = True
    return "".join(line).rstrip()


def _build_chart(
    title: str,
    y_label: str,
    train_points: list[MetricPoint],
    eval_points: list[MetricPoint],
    total_steps: int,
    target_epochs: float,
    width: int,
    plot_height: int,
    percent: bool = False,
) -> ChartData | None:
    points = train_points + eval_points
    if not points:
        return None

    axis_width = 9
    plot_width = max(18, min(88, width - axis_width - 8))
    plot_height = max(3, plot_height)
    x_max = max(total_steps, max(point.step for point in points), 1)

    if percent:
        y_min, y_max = 0.0, 1.0
    else:
        values = _values(points)
        y_min = min(values)
        y_max = max(values)
        if y_min == y_max:
            padding = max(abs(y_min) * 0.05, 0.01)
        else:
            padding = (y_max - y_min) * 0.08
        y_min = max(0.0, y_min - padding)
        y_max += padding

    canvas = [[ChartCell() for _ in range(plot_width)] for _ in range(plot_height)]
    _draw_series(
        canvas,
        _project_points(train_points, x_max, y_min, y_max, plot_width, plot_height),
        "cyan",
    )
    _draw_series(
        canvas,
        _project_points(eval_points, x_max, y_min, y_max, plot_width, plot_height),
        "magenta",
    )

    rows = []
    for index, row in enumerate(canvas):
        ratio = index / (plot_height - 1) if plot_height > 1 else 0.0
        axis_value = y_max - ratio * (y_max - y_min)
        rows.append((_axis_label(axis_value, percent), row))

    ticks = _tick_steps(x_max, plot_width, target_epochs)
    tick_positions = [
        (round((step / x_max) * (plot_width - 1)) if x_max > 0 else 0, step)
        for step in ticks
    ]
    tick_cols = {col for col, _ in tick_positions}
    axis = "".join("+" if index in tick_cols else "-" for index in range(plot_width))
    step_labels = _label_ticks([(col, str(step)) for col, step in tick_positions], plot_width)
    epoch_labels = _label_ticks(
        [
            (col, f"{int(step / x_max * target_epochs) if x_max else 0}ep")
            for col, step in tick_positions
        ],
        plot_width,
    )

    return ChartData(
        header=f"{title} chart | y={y_label} | x=step / epoch",
        rows=rows,
        axis=axis,
        step_labels=step_labels,
        epoch_labels=epoch_labels,
    )


def _line_chart(
    title: str,
    y_label: str,
    train_points: list[MetricPoint],
    eval_points: list[MetricPoint],
    total_steps: int,
    target_epochs: float,
    width: int,
    plot_height: int,
    percent: bool = False,
) -> list[str]:
    chart = _build_chart(
        title=title,
        y_label=y_label,
        train_points=train_points,
        eval_points=eval_points,
        total_steps=total_steps,
        target_epochs=target_epochs,
        width=width,
        plot_height=plot_height,
        percent=percent,
    )
    if chart is None:
        return [f"{title} chart | y={y_label} | x=step / epoch", "  waiting for metrics"]

    axis_width = 9
    lines = [f"{chart.header} | train/eval shown by color"]
    for label, row in chart.rows:
        lines.append(f"{label} |{''.join(cell.char for cell in row)}")
    lines.append(f"{'tick':>{axis_width}} {chart.axis}")
    lines.append(f"{'step':>{axis_width}} {chart.step_labels}")
    lines.append(f"{'epoch':>{axis_width}} {chart.epoch_labels}")
    return lines


def _line_chart_text(
    title: str,
    y_label: str,
    train_points: list[MetricPoint],
    eval_points: list[MetricPoint],
    total_steps: int,
    target_epochs: float,
    width: int,
    plot_height: int,
    percent: bool = False,
) -> Text:
    chart = _build_chart(
        title=title,
        y_label=y_label,
        train_points=train_points,
        eval_points=eval_points,
        total_steps=total_steps,
        target_epochs=target_epochs,
        width=width,
        plot_height=plot_height,
        percent=percent,
    )
    text = Text()
    if chart is None:
        text.append(f"{title} chart | y={y_label} | x=step / epoch\n", style="bold")
        text.append("  waiting for metrics\n", style="dim")
        return text

    text.append(chart.header, style="bold")
    text.append(" | ")
    text.append("train", style="cyan")
    text.append(" / ")
    text.append("eval", style="magenta")
    text.append("\n")
    for label, row in chart.rows:
        text.append(label)
        text.append(" |", style="dim")
        for cell in row:
            text.append(cell.char, style=cell.style or "")
        text.append("\n")
    text.append(f"{'tick':>9} ", style="dim")
    for char in chart.axis:
        text.append(char, style="dim")
    text.append("\n")
    text.append(f"{'step':>9} ", style="dim")
    text.append(chart.step_labels)
    text.append("\n")
    text.append(f"{'epoch':>9} ", style="dim")
    text.append(chart.epoch_labels)
    text.append("\n")
    return text


def _render_plotext(
    train_points: list[MetricPoint],
    eval_points: list[MetricPoint],
    total_steps: int,
    target_epochs: float,
    width: int,
    height: int,
    percent: bool = False,
) -> Text:
    if plt is None or Text is None:
        return Text("plotext is not installed. (run: uv add plotext)", style="dim")
        
    # 터미널 크기에 반응하도록 동적 크기를 수용하되, 치명적인 깨짐을 방지하는 최소치 설정
    width = max(40, width)
    height = max(4, height)

    # 아직 수집된 Metric 데이터가 없으면 빈 화면 대신 대기 메시지를 보여줍니다.
    if not train_points and not eval_points:
        return Text("\n" * height + "  waiting for metrics...", style="dim")
        
    plt.clf()
    plt.theme("dark")  # 터미널과 어울리는 어두운 테마로 변경
    
    # 부모 그룹(Group)이 동적으로 쪼개어준 높이값을 정확히 사용합니다.
    plt.plotsize(width - 4, height)
    
    # 배경을 명시적인 검은색으로 지정하고 텍스트를 흰색으로 맞춥니다.
    plt.canvas_color("black")
    plt.axes_color("black")
    plt.ticks_color("white")
    
    if train_points:
        plt.plot(
            [p.step for p in train_points], [p.value for p in train_points],
            label="train", color="cyan", marker="braille"
        )
    if eval_points:
        plt.plot(
            [p.step for p in eval_points], [p.value for p in eval_points],
            label="eval", color="magenta", marker="braille"
        )
        
    if total_steps > 0:
        plt.xlim(0, total_steps)
        
        # Step과 Epoch 라벨을 동시에 보여주도록 X축 눈금을 강제 설정합니다.
        ticks = list(range(total_steps + 1))
        labels = [f"{s} ({int(s/total_steps*target_epochs)}ep)" if total_steps > 0 else "0" for s in ticks]
        plt.xticks(ticks, labels)
        
    if percent:
        plt.ylim(0.0, 1.0)
        
        # Y축 눈금을 보기 좋게 퍼센트로 설정합니다.
        plt.yticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        
    return Text.from_ansi(plt.build())


class TrainingDashboard:
    def __init__(self, enabled: bool, run_name: str, run_dir: Path) -> None:
        self.requested = enabled
        self.run_name = run_name
        self.run_dir = run_dir
        self.enabled = False
        self.console = None
        self.live = None
        self.start_time = time.monotonic()
        self.stage = "starting"
        self.step = 0
        self.total_steps = 0
        self.epoch = 0.0
        self.percent = 0.0
        self.eta_seconds: float | None = None
        self.finished = False
        self.latest: dict[str, float] = {}
        self.history: dict[str, list[MetricPoint]] = {
            "train_loss": [],
            "eval_loss": [],
            "train_acc": [],
            "eval_acc": [],
        }
        self.events: deque[str] = deque(maxlen=300)  # 터미널 창을 키웠을 때 더 많은 과거 로그를 보여주기 위해 보관량을 대폭 늘립니다.
        self.event_count = 0
        self.event_scroll_offset = 0
        self.event_scroll_page_size = 1
        self.event_scroll_row_size = 1
        self.key_listener_running = False
        self.key_thread: threading.Thread | None = None
        self.render_lock = threading.Lock()

    def start(self) -> None:
        if not should_use_tui(self.requested):
            return

        self.console = Console()
        try:
            self.live = Live(
                self._renderable(),
                console=self.console,
                refresh_per_second=4,
                redirect_stdout=True,
                redirect_stderr=True,
                screen=True,
                transient=False,
            )
            self.live.start(refresh=True)
            self.enabled = True
            self._start_key_listener()
            self.add_event("dashboard started")
            self.render()
        except Exception:
            self._stop_key_listener()
            self.enabled = False
            self.live = None
            self.console = None

    def close(self) -> None:
        if not self.enabled:
            return

        try:
            self.render()
        finally:
            self._stop_key_listener()
            if self.live is not None:
                self.live.stop()
            self.enabled = False
            self.live = None
            self.console = None
            print(f"TUI closed. Full log: {self.run_dir / 'logs' / 'train.log'}", file=sys.stderr)

    def set_stage(self, stage: str) -> None:
        self.stage = stage
        self.add_event(stage)
        self.render()

    def on_train_begin(self, total_steps: int, num_train_epochs: float) -> None:
        self.total_steps = total_steps
        self.latest["target_epochs"] = num_train_epochs
        self.set_stage("training")

    def update_progress(
        self,
        step: int,
        total_steps: int,
        epoch: float,
        percent: float,
        eta_seconds: float | None,
    ) -> None:
        self.step = step
        self.total_steps = total_steps
        self.epoch = epoch
        self.percent = percent
        self.eta_seconds = eta_seconds
        self.render()

    def update_metrics(self, logs: dict) -> None:
        metric_map = {
            "loss": ("train_loss", "train_loss"),
            "eval_loss": ("eval_loss", "eval_loss"),
            "train_token_accuracy": ("train_acc", "train_acc"),
            "eval_token_accuracy": ("eval_acc", "eval_acc"),
            "learning_rate": ("learning_rate", None),
            "grad_norm": ("grad_norm", None),
        }
        for key, (latest_key, history_key) in metric_map.items():
            value = logs.get(key)
            if isinstance(value, int | float):
                self.latest[latest_key] = float(value)
                if history_key:
                    epoch = logs.get("epoch")
                    self.history[history_key].append(
                        MetricPoint(
                            step=max(self.step, 0),
                            epoch=float(epoch) if isinstance(epoch, int | float) else self.epoch,
                            value=float(value),
                        )
                    )

        if any(key in logs for key in metric_map):
            self.render()

    def on_evaluate(self, metrics: dict | None) -> None:
        if metrics and "eval_loss" in metrics:
            self.add_event(f"eval step {self.step}: loss={metrics['eval_loss']:.4f}")
        else:
            self.add_event(f"eval step {self.step}")
        self.render()

    def on_save(self) -> None:
        self.add_event(f"checkpoint saved at step {self.step}")
        self.render()

    def finish(self) -> None:
        self.finished = True
        self.set_stage("finished")

    def fail(self, message: str) -> None:
        self.stage = "failed"
        self.add_event(f"failed: {message}")
        self.render()

    def add_event(self, message: str) -> None:
        self.event_count += 1
        elapsed = time.monotonic() - self.start_time
        was_scrolled = self.event_scroll_offset > 0
        previous_len = len(self.events)
        self.events.append(f"[{self.event_count}] {_format_seconds(elapsed)} | {message}")
        if was_scrolled and previous_len < (self.events.maxlen or previous_len + 1):
            self.event_scroll_offset += 1
        self._clamp_event_scroll()

    def render(self) -> None:
        if not self.enabled or self.live is None:
            return
        with self.render_lock:
            self.live.update(self._renderable())

    def _start_key_listener(self) -> None:
        if self.key_listener_running or not sys.stdin.isatty():
            return

        self.key_listener_running = True
        self.key_thread = threading.Thread(target=self._listen_for_keys, daemon=True)
        self.key_thread.start()

    def _stop_key_listener(self) -> None:
        self.key_listener_running = False
        if self.key_thread is not None and self.key_thread.is_alive():
            self.key_thread.join(timeout=0.5)
        self.key_thread = None

    def _listen_for_keys(self) -> None:
        stdin = sys.stdin
        file_descriptor = stdin.fileno()
        previous_settings = None
        try:
            previous_settings = termios.tcgetattr(file_descriptor)
            tty.setcbreak(file_descriptor)
            while self.key_listener_running:
                ready, _, _ = select.select([stdin], [], [], 0.1)
                if not ready:
                    continue

                key = stdin.read(1)
                if key == "\x1b":
                    while select.select([stdin], [], [], 0.01)[0]:
                        key += stdin.read(1)
                self._handle_key(key)
        except Exception:
            self.key_listener_running = False
        finally:
            if previous_settings is not None:
                termios.tcsetattr(file_descriptor, termios.TCSADRAIN, previous_settings)

    def _handle_key(self, key: str) -> None:
        if key in ("\x1b[A", "k"):
            self._scroll_events(self.event_scroll_row_size)
        elif key in ("\x1b[B", "j"):
            self._scroll_events(-self.event_scroll_row_size)
        elif key in ("\x1b[5~", "b"):
            self._scroll_events(self.event_scroll_page_size)
        elif key in ("\x1b[6~", "f"):
            self._scroll_events(-self.event_scroll_page_size)
        elif key in ("\x1b[H", "\x1b[1~", "g"):
            self.event_scroll_offset = self._max_event_scroll()
            self.render()
        elif key in ("\x1b[F", "\x1b[4~", "G"):
            self.event_scroll_offset = 0
            self.render()

    def _scroll_events(self, amount: int) -> None:
        self.event_scroll_offset += amount
        self._clamp_event_scroll()
        self.render()

    def _max_event_scroll(self) -> int:
        return max(0, len(self.events) - self.event_scroll_page_size)

    def _clamp_event_scroll(self) -> None:
        self.event_scroll_offset = max(0, min(self.event_scroll_offset, self._max_event_scroll()))

    def _renderable(self):
        if self.console is None:
            width, height = 100, 40
        else:
            width = self.console.width
            height = self.console.height
            
        target_epochs = self.latest.get("target_epochs", self.epoch)
        
        # 화면 동적 분할 계산
        top_height = 10  # 상단 Status, Metrics 패널이 차지하는 대략적인 높이
        events_height = 12 # 이벤트 패널(Recent Tape)의 높이를 일정하게 고정합니다.
        
        show_events = True
        if height < 30:
            # 터미널 높이가 30줄 미만으로 좁으면 이벤트 로그 패널을 숨깁니다.
            show_events = False
            chart_height = max(5, height - top_height - 2)
        else:
            # 남은 세로 공간을 차트 영역에 통째로 할당하여 그래프가 크고 잘 보이도록 합니다.
            chart_height = max(10, height - top_height - events_height - 2)
            
        # 차트가 좌우로 배치되므로 폭을 절반씩 나눕니다.
        chart_width = max(20, width // 2)

        # 1행: 상태 패널과 지표 테이블을 1:1 비율로 나란히 배치
        top_grid = Table.grid(expand=True)
        top_grid.add_column(ratio=1)
        top_grid.add_column(ratio=1)
        top_grid.add_row(self._status_panel(), self._metrics_table())

        # 2행: Loss 차트와 Accuracy 차트를 1:1 비율로 나란히 배치
        chart_grid = Table.grid(expand=True)
        chart_grid.add_column(ratio=1)
        chart_grid.add_column(ratio=1)
        chart_grid.add_row(
            Panel(
                _render_plotext(
                    train_points=self.history["train_loss"],
                    eval_points=self.history["eval_loss"],
                    total_steps=self.total_steps,
                    target_epochs=target_epochs,
                    width=chart_width,
                    height=chart_height,
                ),
                title="Loss Time Series",
                border_style="cyan",
            ),
            Panel(
                _render_plotext(
                    train_points=self.history["train_acc"],
                    eval_points=self.history["eval_acc"],
                    total_steps=self.total_steps,
                    target_epochs=target_epochs,
                    width=chart_width,
                    height=chart_height,
                    percent=True,
                ),
                title="Accuracy Time Series",
                border_style="magenta",
            )
        )

        panels = [top_grid, chart_grid]
        
        if show_events:
            panels.append(self._events_panel(events_height))
            
        return Group(*panels)

    def _status_panel(self):
        elapsed = time.monotonic() - self.start_time
        table = Table.grid(expand=True)
        table.add_column(ratio=2)
        table.add_column(ratio=1)
        table.add_row(Text(self.run_name, style="bold cyan"), Text(self.stage, style="bold"))
        table.add_row(
            f"step {self.step}/{self.total_steps} ({self.percent:.1f}%)",
            f"epoch {self.epoch:.2f}",
        )
        table.add_row(
            f"elapsed {_format_seconds(elapsed)}",
            f"eta {_format_seconds(self.eta_seconds)}",
        )
        table.add_row("log", str(self.run_dir / "logs" / "train.log"))
        return Panel(table, title="Training Market Board", border_style="green")

    def _metrics_table(self):
        train_loss = self.latest.get("train_loss")
        eval_loss = self.latest.get("eval_loss")
        train_acc = self.latest.get("train_acc")
        eval_acc = self.latest.get("eval_acc")

        table = Table(expand=True, show_lines=False)
        table.add_column("Metric", style="bold")
        table.add_column("Train", justify="right")
        table.add_column("Train Trend", justify="right")
        table.add_column("Eval", justify="right")
        table.add_column("Eval Trend", justify="right")
        table.add_row(
            "Loss",
            _format_float(train_loss),
            Text(_delta(self.history["train_loss"], True), style=_trend_style(self.history["train_loss"], True)),
            _format_float(eval_loss),
            Text(_delta(self.history["eval_loss"], True), style=_trend_style(self.history["eval_loss"], True)),
        )
        table.add_row(
            "Accuracy",
            _format_percent(train_acc),
            Text(
                _delta(self.history["train_acc"], False),
                style=_trend_style(self.history["train_acc"], False),
            ),
            _format_percent(eval_acc),
            Text(
                _delta(self.history["eval_acc"], False),
                style=_trend_style(self.history["eval_acc"], False),
            ),
        )
        table.add_row(
            "Optimizer",
            f"lr {_format_float(self.latest.get('learning_rate'))}",
            "",
            f"grad {_format_float(self.latest.get('grad_norm'))}",
            "",
        )
        return Panel(table, title="Live Metrics", border_style="blue")

    def _events_panel(self, available_height: int):
        if not self.events:
            return Panel(Text("waiting for events", style="dim"), title="Recent Tape", border_style="yellow", height=available_height)
            
        width = self.console.width if self.console else 100
        
        # 화면 가로폭을 바탕으로 다중 컬럼 레이아웃을 계산합니다 (컬럼 당 약 80글자 배정).
        num_cols = max(1, width // 80)
        max_rows = max(1, available_height - 2)
        display_count = num_cols * max_rows
        self.event_scroll_page_size = display_count
        self.event_scroll_row_size = num_cols
        self._clamp_event_scroll()

        all_events = list(self.events)
        end_index = len(all_events) - self.event_scroll_offset
        start_index = max(0, end_index - display_count)
        events_to_show = all_events[start_index:end_index]

        table = Table(show_header=False, expand=True, box=None, padding=(0, 2))
        for _ in range(num_cols):
            table.add_column(ratio=1, overflow="fold")

        # 과거 로그부터 왼쪽->오른쪽, 위->아래 순서로 빈틈없이 채워 넣습니다.
        for i in range(0, len(events_to_show), num_cols):
            row = events_to_show[i : i + num_cols]
            row.extend([""] * (num_cols - len(row)))
            table.add_row(*row)

        mode = "tail" if self.event_scroll_offset == 0 else "history"
        title = f"Recent Tape ({mode} {start_index + 1}-{end_index}/{len(all_events)})"
        return Panel(table, title=title, border_style="yellow", height=available_height)
