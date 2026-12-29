from core.physics_engine import PhysicsEngine
from core.settings import update_settings
from utils.project_manager import preset
from time import perf_counter as clock
import numpy as np

obs = preset(4) + preset(7) + preset(0)[:1]
x = np.linspace(-7.5, 7.5, 76)
results = []
for on in [False, True]:
    update_settings(performance=dict(field_cache=on))
    e = PhysicsEngine()
    times = []
    for j in range(9):
        obs[-1].x0 = -3 + j * 0.1
        t = clock()
        s = e.snapshot([(o, 0.15) for o in obs], True, obs[-1])
        v = e.calculate_potential(s, x, x)
        times.append((clock() - t) * 1000)
    print("Кэш включён" if on else "Кэш выключен", round(np.median(times[2:]), 3), "мс")
    results.append(v)
np.testing.assert_allclose(*results)
