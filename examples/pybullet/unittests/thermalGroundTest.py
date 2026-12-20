"""Check seeded ground heat in the thermal ray caster."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from daylightTest import RAYCAST, write_obj
from thermalTest import CLOSE, COLOUR, NIGHT, SUN_45, THERMAL, Scene

import pybullet as p

GROUND = getattr(p, "THERMAL_FIELD_GROUND", 0)
MIN_PIXELS = 50
# One third of the variation comes from rows spaced 0.6 m apart.
GRASS = [3.0, 0.2, 1.0, 0.04, 1.0 / 3.0, 0.6, 90.0, 7]
OFF = [0.0, 0.2, 1.0, 0.04, 1.0 / 3.0, 0.6, 90.0, 7]


def ground_spread(
    scene: Scene,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, ...]],
    x: tuple[float, float],
    y: tuple[float, float],
) -> float:
    """Measure grey variation on a rectangular ground patch."""
    rgb, depth, seg, view = frame
    points = scene.world(depth, view)
    mask = (
        (seg == scene.ground)
        & (points[..., 0] > x[0])
        & (points[..., 0] < x[1])
        & (points[..., 1] > y[0])
        & (points[..., 1] < y[1])
    )
    if mask.sum() <= MIN_PIXELS:
        raise AssertionError("region holds too few pixels")
    return float(rgb[..., 0][mask].astype(float).std())


class ShortSequence:
    """A sequence that reports eight elements and yields seven."""

    def __len__(self) -> int:
        """Says eight."""
        return 8

    def __getitem__(self, index: int) -> float:
        """Gives seven numbers, then ends."""
        if index >= len(GRASS) - 1:
            raise IndexError(index)
        return float(GRASS[index])


@unittest.skipUnless(RAYCAST and THERMAL and GROUND, "wheel without the thermal ground structure")
class TestThermalGround(unittest.TestCase):
    """Keep the thermal range fixed with a hot box and a cold box."""

    def setUp(self) -> None:
        """Create the ground and reference boxes."""
        self.scene = Scene()
        p.changeVisualShape(
            self.scene.box((0.9, 0.9, 0.05), (0.08, 0.08, 0.05)), -1, temperature=45.0
        )
        p.changeVisualShape(
            self.scene.box((-0.9, 0.9, 0.05), (0.08, 0.08, 0.05)), -1, temperature=-5.0
        )

    def tearDown(self) -> None:
        """Drops the client."""
        p.disconnect()

    def spread(
        self,
        sun: list[float],
        x: tuple[float, float] = (-0.8, 0.8),
        y: tuple[float, float] = (-0.8, 0.5),
        seed: int = 1,
    ) -> float:
        """The ground's grey spread in a close view from above, under the given sun."""
        frame = self.scene.render(eye=CLOSE, sun=sun, seed=seed)
        return ground_spread(self.scene, frame, x, y)

    def test_a_zero_amplitude_draws_the_ground_as_one_never_set(self) -> None:
        """Check zero amplitude restores the original frame by day and night."""
        for sun in (SUN_45, NIGHT):
            with self.subTest(sun=sun):
                before = self.scene.render(eye=CLOSE, sun=sun)[0]
                p.changeVisualShape(self.scene.ground, -1, thermalGround=OFF)
                self.assertTrue(np.array_equal(self.scene.render(eye=CLOSE, sun=sun)[0], before))
                p.changeVisualShape(self.scene.ground, -1, thermalGround=GRASS)
                self.assertFalse(np.array_equal(self.scene.render(eye=CLOSE, sun=sun)[0], before))
                p.changeVisualShape(self.scene.ground, -1, thermalGround=OFF)
                self.assertTrue(np.array_equal(self.scene.render(eye=CLOSE, sun=sun)[0], before))

    def test_the_structure_shows_in_the_sun_and_grows_with_its_amplitude(self) -> None:
        """Check that ground detail grows with amplitude in sunlight."""
        flat = self.spread(SUN_45)
        spreads = []
        for amplitude in (2.0, 4.0):
            p.changeVisualShape(self.scene.ground, -1, thermalGround=[amplitude, *GRASS[1:]])
            spreads.append(self.spread(SUN_45))
        self.assertGreater(spreads[0], flat + 3.0)
        self.assertGreater(spreads[1], spreads[0] * 1.4)

    def test_at_night_only_the_shade_share_is_drawn(self) -> None:
        """Check that only the shade contribution remains at night."""
        before = self.scene.render(eye=CLOSE, sun=NIGHT)[0]
        flat = self.spread(NIGHT)
        p.changeVisualShape(self.scene.ground, -1, thermalGround=[GRASS[0], 0.0, *GRASS[2:]])
        self.assertTrue(np.array_equal(self.scene.render(eye=CLOSE, sun=NIGHT)[0], before))
        p.changeVisualShape(self.scene.ground, -1, thermalGround=[GRASS[0], 1.0, *GRASS[2:]])
        self.assertGreater(self.spread(NIGHT), flat + 3.0)

    def test_shade_keeps_only_the_shade_share(self) -> None:
        """Check that a roof blocks the sun-dependent part of the pattern."""
        self.scene.box((0, 0, 3), (0.6, 0.6, 0.02))
        p.changeVisualShape(self.scene.ground, -1, thermalGround=[GRASS[0], 0.0, *GRASS[2:]])
        # See both the roof shadow and sunlit ground in the same frame.

        frame = self.scene.render(sun=SUN_45, eye=((-1.0, -1.5, 2.2), (-1.0, 0.5, 0.0)))
        shade = ground_spread(self.scene, frame, (-3.45, -2.55), (-0.45, 0.45))
        sunlit = ground_spread(self.scene, frame, (-0.45, 0.45), (-0.45, 0.45))
        self.assertGreater(sunlit, shade + 2.0)

    def test_the_structure_runs_on_across_two_tiles(self) -> None:
        """Compare the step at a tile seam with the steps inside each tile."""
        folder = Path(self.scene.folder)
        path = str(folder / "tile.obj")
        write_obj(path, 1.0)
        tiles = []
        for cx in (-1.0, 1.0):
            vis = p.createVisualShape(
                p.GEOM_MESH, fileName=path, rgbaColor=[0.3, 0.3, 0.3, 1], specularColor=[0, 0, 0]
            )
            tiles.append(p.createMultiBody(0, -1, vis, basePosition=[cx, 0, 0.001]))
        for tile in tiles:
            p.changeVisualShape(tile, -1, thermalGround=[6.0, 0.2, 1.0, 0.04, 0.0, 0.6, 90.0, 7])
        rgb, _, seg, _ = self.scene.render(eye=((0, 0, 2.5), (0, 0, 0)), sun=SUN_45)
        grey = rgb[..., 0].astype(float)
        rows = (seg[:, 47] == tiles[0]) | (seg[:, 47] == tiles[1])
        steps = np.abs(np.diff(grey[rows][:, 40:56], axis=1)).mean(axis=0)
        seam = int(
            np.argmax(
                np.abs(np.diff((seg[rows][:, 40:57] == tiles[1]).astype(int), axis=1)).sum(axis=0)
            )
        )
        others = np.delete(steps, seam)
        self.assertLessEqual(steps[seam], others.mean() + 3.0 * others.std() + 1.0)

    def test_the_seed_picks_the_pattern_and_repeats_it(self) -> None:
        """Check repeatability and strength across seeds."""
        p.changeVisualShape(self.scene.ground, -1, thermalGround=GRASS)
        first = self.scene.render(eye=CLOSE, sun=SUN_45)[0]
        again = self.scene.render(eye=CLOSE, sun=SUN_45)[0]
        first_spread = self.spread(SUN_45)
        p.changeVisualShape(self.scene.ground, -1, thermalGround=[*GRASS[:7], 8])
        other = self.scene.render(eye=CLOSE, sun=SUN_45)[0]
        self.assertTrue(np.array_equal(first, again))
        self.assertFalse(np.array_equal(first, other))
        self.assertAlmostEqual(self.spread(SUN_45), first_spread, delta=0.35 * first_spread)

    def test_every_seed_up_to_the_largest_is_its_own_pattern(self) -> None:
        """Distinguish neighbouring seeds at the upper end of the exact float range."""
        frames = []
        for seed in (16777213, 16777214, 16777215):
            p.changeVisualShape(self.scene.ground, -1, thermalGround=[*GRASS[:7], seed])
            frames.append(self.scene.render(eye=CLOSE, sun=SUN_45)[0])
        self.assertFalse(np.array_equal(frames[0], frames[1]))
        self.assertFalse(np.array_equal(frames[1], frames[2]))

    def test_colour_frames_ignore_the_structure(self) -> None:
        """A colour frame is byte-identical before and after a ground structure is set."""
        before = self.scene.render(flags=COLOUR, sun=SUN_45, eye=CLOSE)[0]
        p.changeVisualShape(self.scene.ground, -1, thermalGround=GRASS)
        self.assertTrue(
            np.array_equal(self.scene.render(flags=COLOUR, sun=SUN_45, eye=CLOSE)[0], before)
        )

    def test_numbers_that_are_refused_fail_and_change_nothing(self) -> None:
        """Reject invalid values and lengths without changing the rendered frame."""
        before = self.scene.render(eye=CLOSE, sun=SUN_45)[0]
        nan = float("nan")
        refused = (
            [nan, *GRASS[1:]],
            [*GRASS[:6], float("inf"), 7],
            [-1.0, *GRASS[1:]],
            [51.0, *GRASS[1:]],
            [*GRASS[:1], 1.5, *GRASS[2:]],
            [*GRASS[:2], 2.5, *GRASS[3:]],
            [*GRASS[:3], 0.001, *GRASS[4:]],
            [*GRASS[:3], 2.0, *GRASS[4:]],
            [*GRASS[:4], 1.5, *GRASS[5:]],
            [*GRASS[:5], 0.01, *GRASS[6:]],
            [*GRASS[:7], -1],
            [*GRASS[:7], 2**24],
            [*GRASS[:7], 2.0**32],
            [*GRASS[:7], 7.5],
            [*GRASS[:7], "seven"],
            GRASS[:7],
            3.0,
            ShortSequence(),
        )
        for bad in refused:
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(p.error):
                    p.changeVisualShape(self.scene.ground, -1, thermalGround=bad)
                self.assertTrue(np.array_equal(self.scene.render(eye=CLOSE, sun=SUN_45)[0], before))

    def test_threads_give_the_same_bytes(self) -> None:
        """Compare output from one, two and four threads in fresh processes."""
        frames = []
        for threads in ("1", "2", "4"):
            out = Path(self.scene.folder) / f"ground_{threads}.npy"
            env = dict(os.environ, SWARM_RENDER_THREADS=threads)
            subprocess.check_call(
                [sys.executable, Path(__file__).resolve(), "--frame", out],
                env=env,
                cwd=Path(__file__).resolve().parent,
            )
            frames.append(np.load(out))
        self.assertTrue(np.array_equal(frames[0], frames[1]))
        self.assertTrue(np.array_equal(frames[0], frames[2]))


def save_frame(path: str) -> None:
    """Save the same oblique view for each render thread count."""
    scene = Scene()
    p.changeVisualShape(scene.ground, -1, thermalGround=GRASS)
    rgb, _, _, _ = scene.render(eye=((0, -6, 1.5), (0, 0, 0)), sun=SUN_45)
    np.save(path, rgb)
    p.disconnect()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--frame"]:
        save_frame(sys.argv[2])
    else:
        unittest.main()
