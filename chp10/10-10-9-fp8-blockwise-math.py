"""Compare the FP8 blockwise reduction using exactly representable payloads."""


def expand_k_blocks(values):
    return [value for value in values for _ in range(128)]


def main():
    # Two A rows and two selected B rows at the starts of distinct N blocks.
    a_payload = ((1, 2), (2, 1))
    b_payload = {0: (1, 1), 128: (2, -1)}
    sfa = ((1, 2), (3, 1))
    sfb = ((1, 3), (2, 1))

    output = []
    for m, a_blocks in enumerate(a_payload):
        row = []
        for n, b_blocks in b_payload.items():
            a = expand_k_blocks(a_blocks)
            b = expand_k_blocks(b_blocks)
            a_scales = expand_k_blocks(sfa[m])
            b_scales = expand_k_blocks(sfb[n // 128])
            reference = sum((qa * sa) * (qb * sb)
                            for qa, qb, sa, sb in zip(a, b, a_scales, b_scales))

            partials = [sum(a[k] * b[k] for k in range(start, start + 128))
                        for start in (0, 128)]
            scale_products = [sa * sb for sa, sb in zip(sfa[m], sfb[n // 128])]
            actual = sum(partial * scale for partial, scale in zip(partials, scale_products))
            assert actual == reference
            if (m, n) == (0, 0):
                assert partials == [128, 256] and scale_products == [1, 6]
                assert sum(partials) * scale_products[0] != reference
            row.append(actual)
            print(f"C[{m}, {n}] = {actual}: partials={partials}, scales={scale_products}")
        output.append(row)

    assert output == [[1664, 0], [1152, 2944]]
    print("PASS: scaled K-block partials match per-element dequantization")


if __name__ == "__main__":
    main()
