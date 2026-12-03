# as it turned out, import of sys.path.insert is not needed here

import copy
import logging

import matplotlib.pyplot as plt
import numpy as np

from tbp.monty.frameworks.models.object_model import (
  GridObjectModel,
  GridTooSmallError,
)
from tbp.monty.geometry import Rotation

logger = logging.getLogger(__name__)

def dataset ():
  # locations — массив 3D-координат точек, которые "посетил" сенсор на поверхности объекта (в реальном пайплайне это выход DepthTo3DLocations + сенсорного модуля — позиция патча в системе отсчёта объекта). По ним строится воксельная сетка (якорение на locations[0], масштаб/офсет).  # noqa: E501, RUF003
  # features — словарь непространственных признаков, привязанных к этим же точкам
  # (здесь — произвольный ключ "fdots" со случайными числами;
  # в реальном пайплайне это то, что сенсорный модуль извлёк в этой точке
  # — например, кривизна, цвет и т.п.).
  # Каждой строке locations[i] соответствует запись features[key][i]  # noqa: E501, RUF003

  dots = [
    # {"size": 1, "points": np.array([[0,0,0], [0,1,0], [1,0,0], [1,1,0]])},
    # {"size": 2, "points": np.array([[0,0,0], [0,1,0], [1,0,0], [1,1,0]])},
    # {"size": 2.5, "points": np.array([[0,0,0], [0,1,0], [1,0,0], [1,1,0]])},
    # {"size": 2, "points": np.array([[1,1,0], [0,0,0], [0,1,0], [1,0,0]])},
    # - 10 points -
    # {"size": 1, "points": np.array([
    #   [0,0,0], [-0.5,0,0], [-0.4,0,0], [-0.3,0,0], [-0.2,0,0],
    #   [-0.1,0,0], [0.1,0,0], [0.2,0,0], [0.3,0,0], [0.5,0,0]
    # ])},
    # {"size": 1, "points": np.array([
    #   [0,0,0], [-0.5,0,0], [-0.4,0,0], [-0.3,0,0], [-0.2,0,0],
    #   [-0.1,0,0], [0.1,0,0], [0.2,0,0], [0.6,0,0], [0.5,0,0]
    # ])},
    {"size": 1, "points": np.array([
      [0,0,0], [-0.5,0,0], [-0.4,0,0], [-0.3,0,0], [-0.2,0,0],
      [-0.1,0,0], [0.1,0,0], [0.2,0,0], [0.3,0,0], [0.4,0,0]
    ])},
  ]

  dots_update = [
    { "points": np.array([
      [0,0.2,0], [-0.5,0.2,0], [-0.4,0.2,0], [-0.3,0.2,0], [-0.2,0.2,0],
      [-0.1,0.2,0], [0.1,0.2,0], [0.2,0.2,0], [0.3,0.2,0], [0.4,0.2,0]
    ])},
    { "points": np.array([
      [0,0.2,0], [-0.5,0.2,0], [-0.4,0.2,0], [-0.3,0.2,0], [-0.2,0.2,0],
      [-0.1,0.2,0], [0.1,0.2,0], [0.2,0.2,0], [0.3,0.2,0], [0.5,0.2,0]
    ])},
    { "points": np.array([
      [0,0.2,0], [-0.5,0.2,0], [-0.4,0.2,0], [-0.3,0.2,0], [-0.2,0.2,0],
      [-0.1,0.2,0], [0.1,0.2,0], [0.2,0.2,0], [0.6,0.2,0], [0.5,0.2,0]
    ])},
  ]

  for case in dots:
    model = GridObjectModel(
      "test_model",
      # the maximum number of nodes that will remain in the graph
      # The cells containing the highest number of observations are the ones that remain
      max_nodes=35,
      max_size=case["size"],  # in meters
      num_voxels_per_dim=10  # number of cells of the grid
    )
    pv = np.tile(np.eye(3).flatten(), (len(case["points"]), 1))
    try:
      model.build_model(
        # locations,
        case["points"],
        # на самом деле значения не используются, этот код нужен для создания формально необходимого параметра features  # noqa: E501
        {
          "fdots": np.random.rand(len(case["points"]), 3) * 0.3,
          "pose_vectors": pv,
          "pose_fully_defined": np.ones(len(case["points"]), dtype=bool),
        },
      )
      print(f"Model built. Nodes: {model.num_nodes}")
    except GridTooSmallError:
      logger.warning("Grid too small for given locations. Not building a model ")

    for case_update in dots_update:
      pv = np.tile(np.eye(3).flatten(), (len(case_update["points"]), 1))
      features = {
        "fdots": np.random.rand(len(case_update["points"]), 3) * 0.3,
        "pose_vectors": pv,
        "pose_fully_defined": np.ones(len(case_update["points"]), dtype=bool),
      }
      m = copy.deepcopy(model)
      try:
        m.update_model(
            locations=case_update["points"],
            features=features,
            location_rel_model=np.zeros(3),
            object_location_rel_body=np.zeros(3),
            object_rotation=Rotation.identity(),
        )
        print(f"Model updated. Nodes: {m.num_nodes}")
      except GridTooSmallError:
        logger.warning(
            "Grid too small for given locations. Not UPDATING a model. "
            f"Nodes: {m.num_nodes}"
        )
      plot_points_and_grid(
        case["points"],  # locations
        m,
        update=case_update["points"]
      )
  plt.show()

def plot_points_and_grid(locations, model, update=None):
  fig = plt.figure()  # canvas
  ax = fig.add_subplot(projection="3d")  # 3D-axes on the canvas
  ax.set_xlim(-1.5, 2)
  ax.set_ylim(-1.5, 2)
  ax.set_zlim(-1.5, 2)
  ax.view_init(elev=90, azim=-90)
  # create labels for points
  for i, p in enumerate(locations):
    ax.text(p[0], p[1], p[2], f" {i+1}: x={p[0]}, y={p[1]}, z={p[2]}")
  # mplot3d is untyped in matplotlib 3.7, so Pylance infers zs: int from the default zs=0  # noqa: E501
  ax.scatter(locations[:, 0], locations[:, 1], locations[:, 2])  # pyright: ignore[reportArgumentType]
  if update is not None:
    ax.scatter(update[:, 0], update[:, 1], update[:, 2], color="orange")
  # ----------------------------------------
  # Borders of 50 cells on each axis considering location of the model's grid
  n = model._num_voxels_per_dim  # 10
  scale = model._location_scale_factor
  offset = model._location_offset  # attached to the first observed dot on the graph
  # границы листа модели
  edges = [
    (np.arange(n + 1) - 0.5 - offset[i]) / scale
    for i in range(3)
  ]
  x, y, z = edges

  # Drow lines on three surfaces of the cube
  grid_style = {"color": "gray", "linewidth": 0.35}
  for yi in y:
    ax.plot([x[0], x[-1]], [yi, yi], [z[0], z[0]], **grid_style)
  for zi in z:
    ax.plot([x[0], x[-1]], [y[0], y[0]], [zi, zi], **grid_style)
  for xi in x:
    ax.plot([xi, xi], [y[0], y[-1]], [z[0], z[0]], **grid_style)
  for zi in z:
    ax.plot([x[0], x[0]], [y[0], y[-1]], [zi, zi], **grid_style)
  for xi in x:
    ax.plot([xi, xi], [y[0], y[0]], [z[0], z[-1]], **grid_style)
  for yi in y:
    ax.plot([x[0], x[0]], [yi, yi], [z[0], z[-1]], **grid_style)
  # axes labels
  ax.set_xlabel("x")
  ax.set_ylabel("y")
  ax.set_zlabel("z")

dataset()
