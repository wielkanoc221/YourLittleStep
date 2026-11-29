import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from yourlittlestep.plan_view import PlanView
from yourlittlestep.project import Scene


def test_plan_click_selects_scene(qapp):
    eye = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    scenes = [Scene(id="a", file="a", name="A", pose={"position": [0, 0, 1.3], "rotation": eye}),
              Scene(id="b", file="b", name="B", pose={"position": [3, 1, 1.3], "rotation": eye}),
              Scene(id="c", file="c", name="C")]
    v = PlanView()
    v.resize(400, 300)
    v.show()
    v.set_data(scenes, np.array([[1, 1, 1.0], [2, 0, 0.05]], np.float32))
    assert set(v.cams) == {"a", "b"} and len(v.points) == 1  # punkt podłogi odfiltrowany
    got = []
    v.scene_clicked.connect(got.append)
    p = v.to_px([3, 1])
    QTest.mouseClick(v, Qt.LeftButton, pos=p.toPoint())
    assert got == ["b"]
    v.grab()  # render bez błędów
