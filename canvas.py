"""交互式标注画布：目标框与分割多边形的绘制、选择、移动与缩放。"""

import hashlib
from math import hypot
from typing import List, Optional, Tuple

from PyQt5.QtCore import Qt, QPointF, QRectF, QLineF, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt5.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsTextItem,
    QGraphicsView,
)

from models import Annotation, Box, Polygon

BOX_COLOR = QColor("#38bdf8")
SELECT_COLOR = QColor("#fbbf24")
# 检测框按类别分配颜色，同一类别在任何图片上都保持一致
# 色相每隔 30 度一档，并交替使用深浅亮度，避免相邻类别颜色相近
BOX_PALETTE = [
    QColor("#D91212"), QColor("#E7A86A"),
    QColor("#D9D912"), QColor("#A8E76A"),
    QColor("#12D912"), QColor("#6AE7A8"),
    QColor("#12D9D9"), QColor("#6AA8E7"),
    QColor("#1212D9"), QColor("#A86AE7"),
    QColor("#D912D9"), QColor("#E76AA8"),
]
# 分割显示颜色：R / G / B 三通道
SEG_COLORS = [QColor("#ef4444"), QColor("#22c55e"), QColor("#3b82f6")]
HANDLE_SIZE = 9
Point = Tuple[float, float]


def color_for_label(label: str) -> QColor:
    """根据类别名稳定地返回一种显示颜色。"""
    digest = hashlib.md5((label or "").encode("utf-8")).digest()
    return QColor(BOX_PALETTE[digest[0] % len(BOX_PALETTE)])


def contrast_text_hex(color: QColor) -> str:
    """根据背景亮度返回黑/白文字色，保证浅色类别的标签也可读。"""
    luminance = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
    return "#111827" if luminance > 150 else "#ffffff"


def _point_in_polygon(point: Point, points: List[Point]) -> bool:
    """射线法判断点是否在多边形内。"""
    x, y = point
    inside = False
    n = len(points)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = points[i]
        xj, yj = points[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


class AnnotationCanvas(QGraphicsView):
    annotationChanged = pyqtSignal()
    selectionChanged = pyqtSignal(object)
    cursorMoved = pyqtSignal(float, float)
    statusHint = pyqtSignal(str)
    prevImageRequested = pyqtSignal()
    nextImageRequested = pyqtSignal()
    toggleLabelsRequested = pyqtSignal()
    toggleAnnotationsRequested = pyqtSignal()
    canUndoChanged = pyqtSignal(bool)
    multiSelectionChanged = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene_ = QGraphicsScene(self)
        self.setScene(self.scene_)
        self.image_item = QGraphicsPixmapItem()
        self.image_item.setTransformationMode(Qt.SmoothTransformation)
        self.scene_.addItem(self.image_item)

        self.setRenderHint(QPainter.Antialiasing)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.annotation = Annotation()
        self.mode = "detect"  # detect / segment
        self.box_label = "object"
        self.seg_class = 0
        self.seg_class_count = 3
        self.seg_class_names: List[str] = ["类别R", "类别G", "类别B"]
        self.show_labels: bool = True
        self.show_annotations: bool = True

        self.selected: Optional[Tuple[str, int]] = None  # ("box"|"poly", index)
        self.multi_selection: List[Tuple[str, int]] = []
        self._drag = None  # new_box / move / resize / pan
        self._start: Optional[Point] = None
        self._draft_box: Optional[Box] = None
        self._draft_points: List[Point] = []
        self._cursor: Point = (0.0, 0.0)
        self._resize_handle: Optional[str] = None
        self._move_origin: Optional[Point] = None
        self._box_before_drag: Optional[Box] = None
        self._poly_before_drag: Optional[List[Point]] = None
        self._vertex_index: Optional[int] = None
        self._pan_last = None
        self._undo_stack: List[tuple] = []
        self._clipboard: List[Tuple[str, object]] = []
        self._drag_undo_pushed = False
        self._drag_items_snapshot: List[tuple] = []

    # ---------- 公共接口 ----------

    def set_seg_class_names(self, names: List[str]) -> None:
        self.seg_class_names = list(names)
        self.redraw()

    def set_show_labels(self, show: bool) -> None:
        """开关图上标注标签（目标框类别与分割类别名）。"""
        self.show_labels = bool(show)
        self.redraw()

    def set_show_annotations(self, show: bool) -> None:
        """开关图上全部标注结果（目标框、多边形及其标签）。"""
        self.show_annotations = bool(show)
        self.redraw()

    @staticmethod
    def _copy_boxes(boxes: List[Box]) -> List[Box]:
        return [Box(b.xmin, b.ymin, b.xmax, b.ymax, b.label, b.difficult) for b in boxes]

    @staticmethod
    def _copy_polygons(polygons: List[Polygon]) -> List[Polygon]:
        return [Polygon(p.copy_points(), p.class_id) for p in polygons]

    def _snapshot(self) -> tuple:
        return (
            self._copy_boxes(self.annotation.boxes),
            self._copy_polygons(self.annotation.polygons),
            self.selected,
            tuple(self.multi_selection),
        )

    def push_undo(self) -> None:
        """记录一次可撤销的标注快照。"""
        self._undo_stack.append(self._snapshot())
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)
        self.canUndoChanged.emit(True)

    def undo(self) -> None:
        """撤销最近一次标注变更（删除、新增、改类别、移动等）。"""
        if not self._undo_stack:
            self.statusHint.emit("没有可撤销的操作")
            return
        boxes, polygons, selected, multi = self._undo_stack.pop()
        self.annotation.boxes = boxes
        self.annotation.polygons = polygons
        self.multi_selection = [
            item for item in multi
            if (item[0] == "box" and item[1] < len(boxes))
            or (item[0] == "poly" and item[1] < len(polygons))
        ]
        self.selected = selected if selected in self.multi_selection else (
            self.multi_selection[-1] if self.multi_selection else None
        )
        self._draft_points = []
        self._draft_box = None
        self._drag = None
        self.annotationChanged.emit()
        self.selectionChanged.emit(self.selected)
        self.multiSelectionChanged.emit(list(self.multi_selection))
        self.canUndoChanged.emit(bool(self._undo_stack))
        self.statusHint.emit("已撤销上一步标注操作")
        self.redraw()

    def copy_selected(self) -> None:
        """复制全部选中标注（支持 Ctrl 多选）；未选中时复制当前图片全部标注。"""
        items = self.selected_items()
        if items:
            copied = []
            for kind, index in items:
                if kind == "box" and index < len(self.annotation.boxes):
                    copied.append(("box", self._copy_boxes([self.annotation.boxes[index]])[0]))
                elif kind == "poly" and index < len(self.annotation.polygons):
                    copied.append(("poly", self._copy_polygons([self.annotation.polygons[index]])[0]))
            if not copied:
                self.statusHint.emit("选中标注已不存在，无法复制")
                return
            self._clipboard = copied
            boxes = sum(1 for kind, _ in copied if kind == "box")
            polys = len(copied) - boxes
            message = f"已复制 {len(copied)} 个标注（{boxes} 个框、{polys} 个分割）"
        else:
            self._clipboard = [("box", item) for item in self._copy_boxes(self.annotation.boxes)]
            self._clipboard += [
                ("poly", item) for item in self._copy_polygons(self.annotation.polygons)
            ]
            if not self._clipboard:
                self.statusHint.emit("当前图片没有可复制的标注")
                return
            message = (
                f"已复制当前图片全部标注（{len(self.annotation.boxes)} 个框、"
                f"{len(self.annotation.polygons)} 个分割）"
            )
        self.statusHint.emit(message + "，切换到其他图片后按 Ctrl+V 粘贴")

    def paste(self) -> None:
        """把剪贴板中的标注追加到当前图片，可跨图片使用。"""
        if not self._clipboard:
            self.statusHint.emit("剪贴板为空，请先按 Ctrl+C 复制标注")
            return
        self.push_undo()
        pasted = []
        for kind, item in self._clipboard:
            if kind == "box":
                clone = Box(item.xmin, item.ymin, item.xmax, item.ymax, item.label, item.difficult)
                self.annotation.boxes.append(clone)
                index = len(self.annotation.boxes) - 1
            else:
                clone = Polygon(item.copy_points(), item.class_id)
                self.annotation.polygons.append(clone)
                index = len(self.annotation.polygons) - 1
            pasted.append((kind, index))
        self.multi_selection = pasted
        self.selected = pasted[0] if pasted else None
        self.selectionChanged.emit(self.selected)
        self.multiSelectionChanged.emit(list(self.multi_selection))
        self.annotationChanged.emit()
        self.statusHint.emit(f"已粘贴 {len(self._clipboard)} 个标注（按 Ctrl+Z 可撤销）")
        self.redraw()

    def set_annotation(self, annotation: Annotation) -> None:
        self.annotation = annotation
        self.selected = None
        self.multi_selection = []
        self._draft_box = None
        self._draft_points = []
        self._drag = None
        self._drag_items_snapshot = []
        self._undo_stack = []
        self.canUndoChanged.emit(False)
        self.multiSelectionChanged.emit([])
        if annotation.image_path and annotation.image_path.exists():
            self.image_item.setPixmap(QPixmap(str(annotation.image_path)))
        else:
            self.image_item.setPixmap(QPixmap())
        self.scene_.setSceneRect(self.image_item.boundingRect())
        self.selectionChanged.emit(None)
        self.redraw()
        self.fit_image()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._draft_box = None
        self._draft_points = []
        self._drag = None
        self._drag_items_snapshot = []
        self._clear_selection()
        self.statusHint.emit(
            "检测模式：拖拽鼠标画框，点击可选中并移动，四角可缩放"
            if mode == "detect"
            else "分割模式：依次点击添加顶点，双击/Enter 完成，Esc 取消"
        )
        self.redraw()

    def fit_image(self) -> None:
        if self.image_item.pixmap().isNull():
            return
        self.fitInView(self.image_item.boundingRect(), Qt.KeepAspectRatio)

    def zoom(self, factor: float) -> None:
        self.scale(factor, factor)

    def selected_items(self) -> List[Tuple[str, int]]:
        """当前选中的全部标注；支持 Ctrl 多选。"""
        if self.multi_selection:
            return list(self.multi_selection)
        return [self.selected] if self.selected else []

    def select(
        self, selection: Optional[Tuple[str, int]], additive: bool = False
    ) -> None:
        """选中标注；additive=True 时按 Ctrl 切换多选状态。"""
        changed = False
        if additive and selection:
            if selection in self.multi_selection:
                self.multi_selection = [s for s in self.multi_selection if s != selection]
                self.selected = self.multi_selection[-1] if self.multi_selection else None
            else:
                self.multi_selection.append(selection)
                self.selected = selection
            changed = True
        else:
            items = [selection] if selection else []
            if selection != self.selected or items != self.multi_selection:
                self.multi_selection = items
                self.selected = selection
                changed = True
        if changed:
            self.selectionChanged.emit(self.selected)
            self.multiSelectionChanged.emit(list(self.multi_selection))
            self.redraw()

    def _clear_selection(self) -> None:
        self.selected = None
        self.multi_selection = []
        self.selectionChanged.emit(None)
        self.multiSelectionChanged.emit([])

    def delete_selected(self) -> None:
        items = self.selected_items()
        if not items:
            return
        self.push_undo()
        for kind in ("box", "poly"):
            indices = sorted(
                {index for item_kind, index in items if item_kind == kind}, reverse=True
            )
            targets = self.annotation.boxes if kind == "box" else self.annotation.polygons
            for index in indices:
                if index < len(targets):
                    del targets[index]
        self._clear_selection()
        self.annotationChanged.emit()
        self.redraw()

    def clear_annotations(self) -> None:
        self.push_undo()
        self.annotation.clear()
        self._clear_selection()
        self._draft_points = []
        self._draft_box = None
        self.annotationChanged.emit()
        self.redraw()

    def finish_current_polygon(self) -> None:
        if len(self._draft_points) >= 3:
            self.push_undo()
            poly = Polygon(list(self._draft_points), self.seg_class)
            self.annotation.polygons.append(poly)
            self.select(("poly", len(self.annotation.polygons) - 1))
            self.annotationChanged.emit()
            name = (
                self.seg_class_names[self.seg_class]
                if self.seg_class < len(self.seg_class_names)
                else f"类别 {self.seg_class + 1}"
            )
            self.statusHint.emit(f"已添加分割区域：{name}")
        self._draft_points = []
        self.redraw()

    def _remove_vertex_at(self, point: Point) -> None:
        """右键删除正在绘制的点，或任意已标注多边形的顶点（至少保留 3 个点）。"""
        radius = self._pixel_radius(10)
        if self._draft_points:
            index = self._nearest_vertex(self._draft_points, point, radius)
            if index is not None:
                self._draft_points.pop(index)
                self.statusHint.emit(f"已删除顶点，剩余 {len(self._draft_points)} 个点")
                self.redraw()
                return

        for i in range(len(self.annotation.polygons) - 1, -1, -1):
            points = self.annotation.polygons[i].points
            if len(points) <= 3:
                continue
            index = self._nearest_vertex(points, point, radius)
            if index is not None:
                self.push_undo()
                del points[index]
                self.select(("poly", i))
                self.annotationChanged.emit()
                self.statusHint.emit(f"已删除顶点，剩余 {len(points)} 个点")
                self.redraw()
                return

    # ---------- 坐标与命中测试 ----------

    def _scene_point(self, screen_pos) -> Point:
        p = self.mapToScene(screen_pos)
        return p.x(), p.y()

    def _clamp(self, point: Point) -> Point:
        w, h = self.annotation.width, self.annotation.height
        return (
            min(max(point[0], 0.0), float(w)),
            min(max(point[1], 0.0), float(h)),
        )

    def _pixel_radius(self, size: float) -> float:
        scale = self.transform().m11() or 1.0
        return size / scale

    def _hit_box(self, point: Point) -> Optional[int]:
        for i in range(len(self.annotation.boxes) - 1, -1, -1):
            b = self.annotation.boxes[i].ordered()
            if b.xmin <= point[0] <= b.xmax and b.ymin <= point[1] <= b.ymax:
                return i
        return None

    def _hit_polygon(self, point: Point) -> Optional[int]:
        for i in range(len(self.annotation.polygons) - 1, -1, -1):
            if _point_in_polygon(point, self.annotation.polygons[i].points):
                return i
        return None

    def _hit_handle(self, point: Point) -> Optional[str]:
        if not self.selected or self.selected[0] != "box":
            return None
        if self.selected[1] >= len(self.annotation.boxes):
            return None
        b = self.annotation.boxes[self.selected[1]].ordered()
        handles = {
            "tl": (b.xmin, b.ymin),
            "tr": (b.xmax, b.ymin),
            "bl": (b.xmin, b.ymax),
            "br": (b.xmax, b.ymax),
        }
        radius = self._pixel_radius(HANDLE_SIZE)
        for name, (hx, hy) in handles.items():
            if abs(point[0] - hx) <= radius and abs(point[1] - hy) <= radius:
                return name
        return None

    def _nearest_vertex(self, points: List[Point], point: Point, radius: float) -> Optional[int]:
        """返回 radius 范围内距离 point 最近的顶点索引。"""
        best_index, best_distance = None, radius
        for i, (x, y) in enumerate(points):
            distance = hypot(point[0] - x, point[1] - y)
            if distance <= best_distance:
                best_index, best_distance = i, distance
        return best_index

    def _hit_polygon_vertex(self, point: Point) -> Optional[Tuple[int, int]]:
        """返回 (多边形索引, 顶点索引)，无需先选中多边形。"""
        radius = self._pixel_radius(HANDLE_SIZE)
        for i in range(len(self.annotation.polygons) - 1, -1, -1):
            index = self._nearest_vertex(self.annotation.polygons[i].points, point, radius)
            if index is not None:
                return i, index
        return None

    @staticmethod
    def _closest_point_on_segment(point: Point, start: Point, end: Point) -> Tuple[float, Point]:
        """返回点到线段的距离，以及线段上距离最近的点。"""
        dx, dy = end[0] - start[0], end[1] - start[1]
        length_sq = dx * dx + dy * dy
        if length_sq == 0:
            return hypot(point[0] - start[0], point[1] - start[1]), start
        t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_sq
        t = min(max(t, 0.0), 1.0)
        projected = (start[0] + t * dx, start[1] + t * dy)
        return hypot(point[0] - projected[0], point[1] - projected[1]), projected

    def _hit_polygon_edge(self, point: Point) -> Optional[Tuple[int, int, Point]]:
        """返回 (多边形索引, 边起始顶点索引, 边上的插入位置)。"""
        radius = self._pixel_radius(10)
        min_vertex_gap = self._pixel_radius(4)
        best = None
        for i in range(len(self.annotation.polygons) - 1, -1, -1):
            points = self.annotation.polygons[i].points
            if len(points) < 2:
                continue
            for j in range(len(points)):
                start, end = points[j], points[(j + 1) % len(points)]
                distance, projected = self._closest_point_on_segment(point, start, end)
                if distance > radius:
                    continue
                if (
                    hypot(projected[0] - start[0], projected[1] - start[1]) < min_vertex_gap
                    or hypot(projected[0] - end[0], projected[1] - end[1]) < min_vertex_gap
                ):
                    continue
                if best is None or distance < best[0]:
                    best = (distance, i, j, projected)
        if best is None:
            return None
        return best[1], best[2], best[3]

    def _insert_point_on_edge(self, point: Point) -> bool:
        """在最近的分割区域边上插入顶点，返回是否插入成功。"""
        hit = self._hit_polygon_edge(point)
        if hit is None:
            return False
        poly_index, edge_index, inserted = hit
        self.push_undo()
        poly = self.annotation.polygons[poly_index]
        poly.points.insert(edge_index + 1, inserted)
        self.select(("poly", poly_index))
        self._drag = None
        self._move_origin = None
        self._poly_before_drag = None
        self.annotationChanged.emit()
        self.statusHint.emit(f"已在边上插入顶点，共 {len(poly.points)} 个点")
        self.redraw()
        return True

    def _snapshot_drag_items(self) -> None:
        """记录本次拖拽涉及的全部选中项，支持多选整体移动。"""
        self._drag_items_snapshot = []
        for kind, index in self.selected_items():
            if kind == "box" and index < len(self.annotation.boxes):
                self._drag_items_snapshot.append(
                    (kind, index, Box(**vars(self.annotation.boxes[index])))
                )
            elif kind == "poly" and index < len(self.annotation.polygons):
                self._drag_items_snapshot.append(
                    (kind, index, self.annotation.polygons[index].copy_points())
                )

    # ---------- 鼠标事件 ----------

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton:
            self._drag = "pan"
            self._pan_last = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return
        if event.button() == Qt.RightButton:
            if self.mode == "segment":
                self._remove_vertex_at(self._clamp(self._scene_point(event.pos())))
            return
        if event.button() != Qt.LeftButton:
            return

        point = self._clamp(self._scene_point(event.pos()))
        self._cursor = point
        self._drag_undo_pushed = False
        additive = bool(event.modifiers() & Qt.ControlModifier)

        if self.mode == "detect":
            handle = self._hit_handle(point)
            if handle and not additive:
                self.push_undo()
                self._drag_undo_pushed = True
                self._drag = "resize"
                self._resize_handle = handle
                self._box_before_drag = self.annotation.boxes[self.selected[1]].ordered()
                return

            index = self._hit_box(point)
            if index is not None:
                self.select(("box", index), additive=additive)
                if ("box", index) not in self.selected_items():
                    return
                self.push_undo()
                self._drag_undo_pushed = True
                self._drag = "move"
                self._move_origin = point
                self._box_before_drag = Box(**vars(self.annotation.boxes[index]))
                self._snapshot_drag_items()
                return

            if not additive:
                self.select(None)
            self._start = point
            self._draft_box = Box(point[0], point[1], point[0], point[1], self.box_label)
            self._drag = "new_box"

        else:  # segment
            vertex = self._hit_polygon_vertex(point)
            if vertex is not None:
                self.select(("poly", vertex[0]), additive=additive)
                if ("poly", vertex[0]) not in self.selected_items():
                    return
                self.push_undo()
                self._drag_undo_pushed = True
                self._drag = "move_vertex"
                self._vertex_index = vertex[1]
                return

            if not self._draft_points:
                index = self._hit_polygon(point)
                if index is not None:
                    self.select(("poly", index), additive=additive)
                    if ("poly", index) not in self.selected_items():
                        return
                    self.push_undo()
                    self._drag_undo_pushed = True
                    self._drag = "move"
                    self._move_origin = point
                    self._poly_before_drag = self.annotation.polygons[index].copy_points()
                    self._snapshot_drag_items()
                    return

            # 避免双击产生的重复顶点
            if self._draft_points and hypot(
                point[0] - self._draft_points[-1][0],
                point[1] - self._draft_points[-1][1],
            ) < self._pixel_radius(4):
                return

            if self._draft_points and len(self._draft_points) >= 3:
                first = self._draft_points[0]
                if hypot(point[0] - first[0], point[1] - first[1]) < self._pixel_radius(10):
                    self.finish_current_polygon()
                    return

            if not additive:
                self.select(None)
            self._draft_points.append(point)
            self.statusHint.emit(
                f"已添加 {len(self._draft_points)} 个顶点；双击或 Enter 完成，Esc 取消"
            )
        self.redraw()

    def mouseMoveEvent(self, event) -> None:
        raw = self._scene_point(event.pos())
        self._cursor = raw
        self.cursorMoved.emit(raw[0], raw[1])

        if self._drag == "pan":
            delta = event.pos() - self._pan_last
            self._pan_last = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            return

        point = self._clamp(raw)
        if self._drag == "new_box" and self._draft_box is not None:
            self._draft_box.xmax, self._draft_box.ymax = point
        elif self._drag == "move":
            self._move_selected(point)
        elif self._drag == "resize":
            self._resize_selected(point)
        elif self._drag == "move_vertex":
            self._move_vertex(point)
        self.redraw()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag == "pan":
            self._drag = None
            self.unsetCursor()
            return
        if event.button() != Qt.LeftButton:
            return

        if self._drag == "new_box" and self._draft_box is not None:
            box = self._draft_box.ordered()
            if box.xmax - box.xmin >= 3 and box.ymax - box.ymin >= 3:
                self.push_undo()
                self.annotation.boxes.append(box)
                self.select(("box", len(self.annotation.boxes) - 1))
                self.annotationChanged.emit()
                self.statusHint.emit(f"已添加目标框：{box.label}")
            self._draft_box = None
        elif self._drag in ("move", "resize", "move_vertex"):
            self.annotationChanged.emit()

        if self._drag_undo_pushed and self._undo_stack and self._undo_stack[-1] == self._snapshot():
            self._undo_stack.pop()
            self.canUndoChanged.emit(bool(self._undo_stack))
        self._drag_undo_pushed = False
        self._drag = None
        self._vertex_index = None
        self._start = None
        self._box_before_drag = None
        self._poly_before_drag = None
        self._drag_items_snapshot = []
        self._resize_handle = None
        self.redraw()

    def mouseDoubleClickEvent(self, event) -> None:
        if self.mode == "segment" and event.button() == Qt.LeftButton:
            if len(self._draft_points) >= 3:
                self.finish_current_polygon()
                return
            point = self._clamp(self._scene_point(event.pos()))
            # 首次点击若恰落在边界上可能误加了一个草稿点，双击插入时将其丢弃
            if (
                len(self._draft_points) == 1
                and hypot(point[0] - self._draft_points[0][0], point[1] - self._draft_points[0][1])
                < self._pixel_radius(6)
            ):
                self._draft_points = []
            if (
                not self._draft_points
                and self.show_annotations
                and self._insert_point_on_edge(point)
            ):
                return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:
        old_pos = self.mapToScene(event.pos())
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)
        new_pos = self.mapToScene(event.pos())
        delta = new_pos - old_pos
        self.translate(delta.x(), delta.y())

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self._draft_points = []
            self._draft_box = None
            self._drag = None
            self._drag_items_snapshot = []
            self.select(None)
            self.statusHint.emit("已取消当前绘制")
            self.redraw()
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self.mode == "segment":
                self.finish_current_polygon()
        elif event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.delete_selected()
        elif event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key_Z:
            self.undo()
        elif event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key_C:
            self.copy_selected()
        elif event.modifiers() & Qt.ControlModifier and event.key() == Qt.Key_V:
            self.paste()
        elif event.key() == Qt.Key_Up:
            self.prevImageRequested.emit()
        elif event.key() == Qt.Key_Down:
            self.nextImageRequested.emit()
        elif event.key() == Qt.Key_L:
            self.toggleLabelsRequested.emit()
        elif event.key() == Qt.Key_A:
            self.toggleAnnotationsRequested.emit()
        else:
            super().keyPressEvent(event)

    # ---------- 编辑操作 ----------

    def _move_selected(self, point: Point) -> None:
        if not self._move_origin:
            return
        dx = point[0] - self._move_origin[0]
        dy = point[1] - self._move_origin[1]
        w, h = self.annotation.width, self.annotation.height
        snapshots = self._drag_items_snapshot

        for kind, index, snap in snapshots:
            if kind == "box":
                coords = (snap.xmin, snap.xmax)
                dx = min(max(dx, -min(coords)), w - max(coords))
                coords = (snap.ymin, snap.ymax)
                dy = min(max(dy, -min(coords)), h - max(coords))
            else:
                xs = [p[0] for p in snap]
                ys = [p[1] for p in snap]
                dx = min(max(dx, -min(xs)), w - max(xs))
                dy = min(max(dy, -min(ys)), h - max(ys))
        for kind, index, snap in snapshots:
            if kind == "box" and index < len(self.annotation.boxes):
                box = self.annotation.boxes[index]
                box.xmin, box.ymin = snap.xmin + dx, snap.ymin + dy
                box.xmax, box.ymax = snap.xmax + dx, snap.ymax + dy
            elif kind == "poly" and index < len(self.annotation.polygons):
                self.annotation.polygons[index].points = [
                    (x + dx, y + dy) for x, y in snap
                ]

    def _resize_selected(self, point: Point) -> None:
        if (
            not self.selected
            or self.selected[0] != "box"
            or self._box_before_drag is None
            or self._resize_handle is None
        ):
            return
        box = self.annotation.boxes[self.selected[1]]
        if "l" in self._resize_handle:
            box.xmin = point[0]
        if "r" in self._resize_handle:
            box.xmax = point[0]
        if "t" in self._resize_handle:
            box.ymin = point[1]
        if "b" in self._resize_handle:
            box.ymax = point[1]

    def _move_vertex(self, point: Point) -> None:
        if (
            not self.selected
            or self.selected[0] != "poly"
            or self._vertex_index is None
            or self.selected[1] >= len(self.annotation.polygons)
        ):
            return
        points = self.annotation.polygons[self.selected[1]].points
        if self._vertex_index < len(points):
            points[self._vertex_index] = point

    # ---------- 绘制 ----------

    def _cosmetic_pen(self, color: QColor, width: float, style=Qt.SolidLine) -> QPen:
        pen = QPen(color, width, style)
        pen.setCosmetic(True)
        return pen

    def redraw(self) -> None:
        for item in self.scene_.items():
            if item is not self.image_item:
                self.scene_.removeItem(item)

        if self.image_item.pixmap().isNull():
            return

        if self.show_annotations:
            self._draw_boxes()
            self._draw_polygons()
        # 绘制中的草稿始终显示，保证隐藏标注时仍能正常操作
        self._draw_draft()

    def _draw_boxes(self) -> None:
        selected_keys = set(self.selected_items())
        for i, box in enumerate(self.annotation.boxes):
            b = box.ordered()
            selected = ("box", i) in selected_keys
            color = color_for_label(box.label)
            if selected:
                offset = self._pixel_radius(4)
                outline = QGraphicsRectItem(
                    QRectF(
                        b.xmin - offset,
                        b.ymin - offset,
                        b.xmax - b.xmin + offset * 2,
                        b.ymax - b.ymin + offset * 2,
                    )
                )
                outline.setPen(self._cosmetic_pen(QColor("#ffffff"), 2, Qt.DashLine))
                self.scene_.addItem(outline)
            rect = QGraphicsRectItem(
                QRectF(b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin)
            )
            rect.setPen(self._cosmetic_pen(color, 3 if selected else 2))
            fill = QColor(color)
            fill.setAlpha(38 if selected else 26)
            rect.setBrush(QBrush(fill))
            self.scene_.addItem(rect)

            if self.show_labels:
                label = QGraphicsTextItem(box.label)
                label.setDefaultTextColor(QColor(contrast_text_hex(color)))
                font = QFont()
                font.setPointSize(9)
                font.setBold(True)
                label.setFont(font)
                label_y = b.ymin - 20 if b.ymin >= 20 else b.ymin
                label.setPos(b.xmin, label_y)
                width = label.boundingRect().width() + 8
                bg = QGraphicsRectItem(QRectF(b.xmin, label_y, width, 18))
                bg.setBrush(QBrush(color))
                bg.setPen(QPen(Qt.NoPen))
                self.scene_.addItem(bg)
                self.scene_.addItem(label)

            if selected:
                radius = self._pixel_radius(HANDLE_SIZE)
                for hx, hy in (
                    (b.xmin, b.ymin),
                    (b.xmax, b.ymin),
                    (b.xmin, b.ymax),
                    (b.xmax, b.ymax),
                ):
                    handle = QGraphicsEllipseItem(
                        QRectF(hx - radius / 2, hy - radius / 2, radius, radius)
                    )
                    handle.setBrush(QBrush(QColor("#ffffff")))
                    handle.setPen(self._cosmetic_pen(color, 2))
                    self.scene_.addItem(handle)

    def _draw_polygons(self) -> None:
        selected_keys = set(self.selected_items())
        for i, poly in enumerate(self.annotation.polygons):
            if len(poly.points) < 3:
                continue
            selected = ("poly", i) in selected_keys
            color = SEG_COLORS[poly.class_id] if poly.class_id < len(SEG_COLORS) else SEG_COLORS[0]
            item = QGraphicsPolygonItem(
                QPolygonF([QPointF(x, y) for x, y in poly.points])
            )
            item.setPen(self._cosmetic_pen(color, 3 if selected else 2))
            fill = QColor(color)
            fill.setAlpha(70 if selected else 40)
            item.setBrush(QBrush(fill))
            self.scene_.addItem(item)

            if self.show_labels:
                cx = sum(p[0] for p in poly.points) / len(poly.points)
                cy = sum(p[1] for p in poly.points) / len(poly.points)
                label = (
                    self.seg_class_names[poly.class_id]
                    if poly.class_id < len(self.seg_class_names)
                    else f"类别{poly.class_id + 1}"
                )
                text = QGraphicsTextItem(label)
                text.setDefaultTextColor(QColor("#ffffff"))
                font = QFont()
                font.setPointSize(9)
                font.setBold(True)
                text.setFont(font)
                tx = cx - text.boundingRect().width() / 2
                ty = cy - 9
                text.setPos(tx, ty)
                background = QGraphicsRectItem(
                    QRectF(tx - 4, ty - 2, text.boundingRect().width() + 8, 20)
                )
                background.setBrush(QBrush(color))
                background.setPen(QPen(Qt.NoPen))
                self.scene_.addItem(background)
                self.scene_.addItem(text)

            if selected:
                radius = self._pixel_radius(HANDLE_SIZE)
                for px, py in poly.points:
                    handle = QGraphicsEllipseItem(
                        QRectF(px - radius / 2, py - radius / 2, radius, radius)
                    )
                    handle.setBrush(QBrush(QColor("#ffffff")))
                    handle.setPen(self._cosmetic_pen(color, 2))
                    self.scene_.addItem(handle)

    def _draw_draft(self) -> None:
        if self._draft_box is not None:
            b = self._draft_box.ordered()
            rect = QGraphicsRectItem(
                QRectF(b.xmin, b.ymin, b.xmax - b.xmin, b.ymax - b.ymin)
            )
            rect.setPen(
                self._cosmetic_pen(color_for_label(self._draft_box.label), 2, Qt.DashLine)
            )
            self.scene_.addItem(rect)

        if not self._draft_points:
            return

        color = SEG_COLORS[self.seg_class] if self.seg_class < len(SEG_COLORS) else SEG_COLORS[0]
        for start, end in zip(self._draft_points, self._draft_points[1:]):
            line = QGraphicsLineItem(QLineF(start[0], start[1], end[0], end[1]))
            line.setPen(self._cosmetic_pen(color, 2))
            self.scene_.addItem(line)

        if len(self._draft_points) >= 2:
            last = self._draft_points[-1]
            line = QGraphicsLineItem(
                QLineF(last[0], last[1], self._cursor[0], self._cursor[1])
            )
            line.setPen(self._cosmetic_pen(color, 1, Qt.DashLine))
            self.scene_.addItem(line)

        radius = self._pixel_radius(5)
        for px, py in self._draft_points:
            dot = QGraphicsEllipseItem(QRectF(px - radius, py - radius, radius * 2, radius * 2))
            dot.setBrush(QBrush(color))
            dot.setPen(self._cosmetic_pen(QColor("#ffffff"), 1))
            self.scene_.addItem(dot)
