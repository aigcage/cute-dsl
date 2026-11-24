"""Trace the two-CTA RMSNorm column mapping and compare with a direct CPU reference."""

from math import fsum, isclose, sqrt


def main():
    width = 32768
    ctas = 2
    cols_per_cta = width // ctas
    threads = 128
    warp_size = 32
    warps = threads // warp_size
    vector_elements = 8
    vector_rounds = cols_per_cta // (threads * vector_elements)
    eps = 1e-6

    row = [((col % 13) - 6) * (1 + col // cols_per_cta) for col in range(width)]
    weights = [1.0 + (col % 3) / 4 for col in range(width)]
    owners = [0] * width
    received = [[None] * (warps * ctas) for _ in range(ctas)]

    for cta in range(ctas):
        for warp in range(warps):
            partial = 0
            for lane in range(warp_size):
                thread = warp * warp_size + lane
                for step in range(vector_rounds):
                    first_col = cta * cols_per_cta + (step * threads + thread) * vector_elements
                    for col in range(first_col, first_col + vector_elements):
                        owners[col] += 1
                        partial += row[col] ** 2
            # Each destination receives the same partial at slot (warp, source CTA).
            for destination in range(ctas):
                received[destination][warp + warps * cta] = partial

    assert all(count == 1 for count in owners)
    expected_sum = fsum(value**2 for value in row)
    reference_scale = 1.0 / sqrt(expected_sum / width + eps)
    expected = [value * reference_scale * weight for value, weight in zip(row, weights)]
    result = []
    for cta, partials in enumerate(received):
        assert fsum(partials) == expected_sum
        scale = 1.0 / sqrt(fsum(partials) / width + eps)
        first_col = cta * cols_per_cta
        last_col = first_col + cols_per_cta
        result.extend(row[col] * scale * weights[col] for col in range(first_col, last_col))
        print(f"CTA {cta} cols=[{first_col},{last_col}) partials={partials} r={scale:.9f}")
    assert len(result) == len(expected)
    assert all(isclose(y, ref, rel_tol=1e-12) for y, ref in zip(result, expected))
    print(f"PASS covered {width} columns once, sumsq={expected_sum:.0f}, checked {len(result)} outputs")


if __name__ == "__main__":
    main()
