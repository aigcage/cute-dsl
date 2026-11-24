"""CPU planning reference followed by a real SM90+ persistent TMA transpose."""
import ast
from pathlib import Path


def load_host_functions():
    path = Path(__file__).with_name("6-7-10-tma-persistent-transpose.py")
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in {"storage_bytes", "choose_stages"}]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["storage_bytes"], namespace["choose_stages"]


def check_coverage(m, n, bm, bn, workers, stages):
    gm, gn = (m + bm - 1) // bm, (n + bn - 1) // bn
    workers = min(workers, gm * gn)
    seen_tiles = set()
    seen_values = bytearray(m * n)
    output = [-1] * (m * n)
    for worker in range(workers):
        for local_step, linear_tile in enumerate(range(worker, gm * gn, workers)):
            # Default CUTLASS scheduler: cluster=(1,1,1), swizzle_size=1, M-fast.
            tm, tn = linear_tile % gm, linear_tile // gm
            assert (tm, tn) not in seen_tiles
            seen_tiles.add((tm, tn))
            slot = local_step % stages
            assert 0 <= slot < stages
            for r in range(bm):
                for c in range(bn):
                    row, col = tm * bm + r, tn * bn + c
                    if row < m and col < n:
                        src = row * n + col
                        dst = (tn * bn + c) * m + (tm * bm + r)
                        assert seen_values[dst] == 0
                        seen_values[dst] = 1
                        output[dst] = src
    assert len(seen_tiles) == gm * gn
    assert all(seen_values)
    assert output == [r * n + c for c in range(n) for r in range(m)]


def main():
    storage_bytes, choose_stages = load_host_functions()
    assert [storage_bytes(64, 64, s) for s in range(1, 5)] == [32896, 65664, 98432, 131200]
    assert choose_stages(64, 64, 96 * 1024, 8) == 2
    assert choose_stages(64, 64, 128 * 1024, 8) == 3
    assert choose_stages(64, 64, 128 * 1024, 1) == 1
    for bm, bn in ((32, 32), (32, 64), (64, 64), (128, 64), (128, 128)):
        tile_bytes = bm * bn * 4
        for stages in range(1, 9):
            size = storage_bytes(bm, bn, stages)
            header = ((16 * stages + 127) // 128) * 128
            for slot in range(stages):
                assert (header + slot * tile_bytes) % 128 == 0
                assert (header + (stages + slot) * tile_bytes) % 128 == 0
            assert choose_stages(bm, bn, size, 8, stages) == stages
            try:
                choose_stages(bm, bn, size - 1, 8, stages)
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted a budget one byte below the required allocation")
    cases = 0
    for m, n in ((4, 4), (64, 64), (256, 384), (260, 388)):
        for bm, bn in ((32, 64), (64, 64)):
            for workers in (1, 3, 7):
                for stages in (1, 2, 3):
                    check_coverage(m, n, bm, bn, workers, stages)
                    cases += 1
    print("stages 1..4 bytes: [32896, 65664, 98432, 131200]")
    print("96KiB -> 2 stages; 128KiB -> 3 stages; one work/CTA -> 1 stage")
    print("260x388 / 64x64: grid 5x7; last tile has 4x4 valid elements")
    print(f"PASS {cases} coverage/transpose cases, aligned slots and exact budget boundaries")


def run_gpu():
    # Reuse the actual TMA/pipeline implementation that the planning model
    # reads above; its entry point compiles, launches and validates transpose.
    import importlib.util
    import sys
    path = Path(__file__).with_name("6-7-10-tma-persistent-transpose.py")
    spec = importlib.util.spec_from_file_location("tma_persistent_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print("GPU: launching the persistent TMA transpose with its default parameters")
    old_argv = sys.argv
    try:
        sys.argv = [str(path)]
        module.main()
    finally:
        sys.argv = old_argv
    print("GPU: one default TMA case; 72 coverage cases above are CPU references")


if __name__ == "__main__":
    main()
    run_gpu()
