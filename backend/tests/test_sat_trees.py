import numpy as np

from app.pipeline.sat_trees import canopy_mask


def _img(base, rough, seed=0, size=80):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, rough, (size, size, 1))
    # leaf clumps: rough at the 2-3 px scale, like crowns at ~0.9 m/px
    noise = np.repeat(np.repeat(noise[::2, ::2], 2, 0), 2, 1)[:size, :size]
    return np.clip(np.array(base, float)[None, None, :] + noise, 0, 255)


def test_lawn_is_not_canopy():
    can, core = canopy_mask(_img((95, 130, 70), 3))  # bright smooth green: mown grass
    assert not core.any()


def test_dark_rough_green_is_canopy():
    can, core = canopy_mask(_img((40, 75, 35), 22))  # dark, rough green: summer woods
    assert core.mean() > 0.5


def test_orange_roof_is_not_canopy_but_autumn_crowns_are():
    roof = canopy_mask(_img((190, 110, 60), 3))[1]  # smooth warm colour: a roof
    leaves = canopy_mask(_img((200, 120, 40), 28))[1]  # rough saturated orange: autumn trees
    assert not roof.any() and leaves.mean() > 0.4


def test_bare_winter_woods_and_fields_are_left_alone():
    bare = canopy_mask(_img((130, 115, 95), 25))[1]  # brown-grey texture: can't be sure
    assert not bare.any()
