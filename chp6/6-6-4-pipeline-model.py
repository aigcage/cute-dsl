"""Two-stage ownership reference followed by a real SM90+ TMA GPU check.

The host model checks invalid ownership schedules without issuing unsafe GPU work.
The GPU example checks a valid five-tile pipeline and its numerical output.
"""
from dataclasses import dataclass
from pathlib import Path
import runpy


@dataclass
class Slot:
    generation: int = 0
    status: str = "empty"
    payload: int | None = None


class Ring:
    def __init__(self, stages):
        self.stages = stages
        self.slots = [Slot() for _ in range(stages)]

    def publish(self, count, payload):
        slot = self.slots[count % self.stages]
        assert slot.status == "empty", "overwrite before consumer release"
        assert slot.generation == count // self.stages, "wrong generation"
        slot.status, slot.payload = "full", payload

    def consume(self, count):
        slot = self.slots[count % self.stages]
        assert slot.status == "full", "read before producer completion"
        assert slot.generation == count // self.stages, "stale generation"
        result = slot.payload
        slot.status, slot.payload = "empty", None
        slot.generation += 1
        return result


def expect_failure(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError("invalid schedule was accepted")


def check_two_stage_tma():
    rows, columns, tile_k, stages = 64, 320, 64, 2
    tiles = columns // tile_k
    source = list(range(rows * columns))
    output = [None] * len(source)
    writes = [0] * len(source)
    shared = [[None] * (rows * tile_k) for _ in range(stages)]
    ring = Ring(stages)
    issued, phases = [], []

    def publish(tile):
        slot = tile % stages
        ring.publish(tile, tile)
        for row in range(rows):
            for col in range(tile_k):
                shared[slot][row * tile_k + col] = source[row * columns + tile * tile_k + col]
        issued.append(tile)

    publish(0)
    publish(1)
    for tile in range(tiles):
        slot = tile % stages
        phase = (tile // stages) % 2
        phases.append(phase)
        # Successful wait: the tile is ready and belongs to this generation.
        assert ring.slots[slot].status == "full"
        assert ring.slots[slot].generation == tile // stages
        assert ring.slots[slot].payload == tile
        for tid in range(128):
            for v in range(32):
                linear = tid + 128 * v
                row, col = divmod(linear, tile_k)
                destination = row * columns + tile * tile_k + col
                output[destination] = shared[slot][linear]
                writes[destination] += 1
        # Model completion of all consumer reads at the CTA barrier.
        assert ring.consume(tile) == tile
        print("TMA tile", tile, "slot", slot, "phase", phase,
              "K", (tile * tile_k, (tile + 1) * tile_k - 1))
        if tile + stages < tiles:
            publish(tile + stages)

    assert phases == [0, 0, 1, 1, 0]
    assert issued == list(range(5))
    assert output == source and all(count == 1 for count in writes)
    assert all(slot.status == "empty" for slot in ring.slots)
    assert len(source) * 4 == 81920
    assert sum(len(slot) for slot in shared) * 4 == 32768
    assert rows * tile_k * 4 == 16384
    print("PASS: 64x320, five tiles, two slots, phases and exact output coverage")


def main():
    stages, tasks = 2, 5
    ring = Ring(stages)
    for count in range(stages):
        ring.publish(count, count * 10)
    for count in range(tasks):
        assert ring.consume(count) == count * 10
        print(count, "slot", count % stages, "generation", count // stages,
              "parity", (count // stages) % 2)
        future = count + stages
        if future < tasks:
            ring.publish(future, future * 10)
    assert all(slot.status == "empty" for slot in ring.slots)
    ring = Ring(2)
    expect_failure(lambda: ring.consume(0))
    ring.publish(0, 0)
    expect_failure(lambda: ring.publish(2, 2))
    assert ring.consume(0) == 0
    expect_failure(lambda: ring.publish(0, 0))
    print("PASS: buffer wrap, ownership, stale generation and early reuse rejection")
    check_two_stage_tma()
    print("Running the corresponding two-stage TMA GPU example", flush=True)
    runpy.run_path(str(Path(__file__).with_name("6-6-4-tma-two-stage.py")),
                   run_name="__main__")


if __name__ == "__main__":
    main()
