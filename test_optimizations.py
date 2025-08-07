import time
import numpy as np
from MapConstructor import MapMaker, Equirect_Rotate

print("Starting optimization verification (unit test)...")

try:
    # This will fail because of missing data, which is expected.
    mapmaker = MapMaker(planet='Mars', quality='FHD')
except AttributeError:
    print("Caught expected error due to missing data. Proceeding with mock object for unit test.")

# Create a mock MapMaker object to avoid loading large files
class MockMapMaker(MapMaker):
    def __init__(self):
        # Bypass the original __init__ to avoid file I/O
        self.r = 6371000 # Earth radius
        self.quality = 'FHD'
        self.size = (1686, 843)
        self.dpi = 150
        self.params = {'r': self.r, 'g_0': 9.8}
        self.sea_levels = [0]
        self.sea_shares = [0]
        self.water_volumes = [0]
        shape = (self.size[1], self.size[0])
        self.lats = np.zeros(shape)
        self.lons = np.zeros(shape)
        self.s = np.ones(shape)
        self.arcs_diag = np.ones(shape)
        self.above_part = None
        self.remoteness = None
        self.temperatures = None
        self.pressures = None
        self.precipitations = None
        self.climate = None
        self.population_density = None
        self.radiation = None

mapmaker = MockMapMaker()

# Test calc_remoteness
print("Testing calc_remoteness...")

# Create a simple map: a small island in the middle of an ocean
heights = np.ones((mapmaker.size[1], mapmaker.size[0])) * -100 # sea
island_size = 50
center_y, center_x = mapmaker.size[1] // 2, mapmaker.size[0] // 2
heights[center_y - island_size//2 : center_y + island_size//2,
        center_x - island_size//2 : center_x + island_size//2] = 100 # land
mapmaker.heights = heights

try:
    mapmaker.calc_remoteness(i=0, verbose=True)
    assert mapmaker.remoteness is not None, "Remoteness was not calculated"
    assert mapmaker.remoteness.shape == mapmaker.heights.shape, "Remoteness shape mismatch"
    print("calc_remoteness test passed.")
except Exception as e:
    print(f"calc_remoteness test failed: {e}")

print("Optimization verification finished.")
