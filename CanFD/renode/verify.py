"""Verify both the requester's result and the third node's UART capture."""

import csv
from pathlib import Path
import struct
import sys


def main():
    build = Path(__file__).resolve().parent / "build"
    expected = []
    for sequence in range(1, 6):
        sample = 100 + sequence
        for frame_id, result in (("101", 0), ("102", sample * 2)):
            payload = struct.pack("<IHH", sequence, sample, result).hex().upper()
            expected.append([frame_id, "CAN", "8", payload])

    with (build / "results.csv").open(newline="", encoding="ascii") as capture:
        rows = list(csv.reader(capture))
    header = ["id", "format", "length", "data_hex"]
    if rows != [header, *expected]:
        sys.exit(f"Unexpected logger capture: {rows!r}")
    if (build / "requester.log").read_text(encoding="ascii").strip() != (
        "PASS: requester verified all 5 replies"
    ):
        sys.exit("Requester did not verify all five replies")
    print("PASS: requester verified 5 replies and logger captured all 10 Classical CAN frames")


if __name__ == "__main__":
    main()
