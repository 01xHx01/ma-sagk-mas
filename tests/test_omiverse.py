# ===================================================================
#                             IMPORTS
# ===================================================================

# ========== Third-Party Packages ==========
from isaacsim.simulation_app import SimulationApp
from pxr import UsdGeom
import carb, omni, pathlib

# ===================================================================
#                             MAIN
# ===================================================================
app = SimulationApp({"headless": True})

stage = omni.usd.get_context().get_stage()
UsdGeom.Cube.Define(stage, "/EnvCheckCube").CreateSizeAttr(0.1)
for _ in range(30):
    app.update()

print("- Kit version  :", app.get_version())
print("- omni path    :", pathlib.Path(omni.__file__).parent)
print("- pxr cube type:", UsdGeom.Cube)

app.close()