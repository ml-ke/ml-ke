#!/usr/bin/env python3
"""Sample one interface's throughput and attribute it to sockets.

Usage: bandwidth-snapshot.py [iface] [seconds]

Prints rx/tx in KB/s and Mbit/s for the interface, plus the sockets whose
bytes_acked moved most during the window. Needs `ss` (iproute2) and
/sys/class/net, i.e. Linux with no extra packages — nethogs/iftop optional.

Why: when the network "feels slow", the first question is which process on
*this* host is moving the bytes. Interface totals alone do not name it, and
ss's per-socket counters give attribution from standard tooling.
"""

import os
import re
import subprocess
import sys
import time

BYTES_ACKED = re.compile(r"bytes_acked:(\d+)")
OWNER = re.compile(r'users:\(\("([^"]+)",pid=(\d+)')
PEER = re.compile(r"\s(\d+\.\d+\.\d+\.\d+|[0-9a-fA-F:]+):(\d+)\s")


def counters(iface):
    base = "/sys/class/net/%s/statistics" % iface
    with open(os.path.join(base, "rx_bytes")) as fh:
        rx = int(fh.read().strip())
    with open(os.path.join(base, "tx_bytes")) as fh:
        tx = int(fh.read().strip())
    return rx, tx


def socket_counters():
    """Return {(pid, process, peer): bytes_acked} for every socket ss knows."""
    out = subprocess.run(
        ["ss", "-tinpH"], capture_output=True, text=True, check=False
    ).stdout
    rows, current = {}, None
    for line in out.splitlines():
        owner = OWNER.search(line)
        if owner:
            peer = PEER.search(line)
            current = (
                owner.group(2),
                owner.group(1),
                peer.group(1) + ":" + peer.group(2) if peer else line.split()[0],
            )
            rows.setdefault(current, 0)
            continue
        if current and "bytes_acked" in line:
            moved = BYTES_ACKED.search(line)
            if moved:
                # one socket can carry several info lines; max() avoids double counting
                rows[current] = max(rows.get(current, 0), int(moved.group(1)))
    return rows


def main():
    iface = sys.argv[1] if len(sys.argv) > 1 else "wlo1"
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0

    rx1, tx1 = counters(iface)
    s1 = socket_counters()
    time.sleep(seconds)
    rx2, tx2 = counters(iface)
    s2 = socket_counters()

    rx_rate = (rx2 - rx1) / seconds
    tx_rate = (tx2 - tx1) / seconds
    print(
        "%s over %.0fs: rx %.0f KB/s (%.2f Mbit/s) | tx %.0f KB/s (%.2f Mbit/s)"
        % (iface, seconds, rx_rate / 1024, rx_rate * 8 / 1e6, tx_rate / 1024, tx_rate * 8 / 1e6)
    )

    deltas = []
    for key, value in s2.items():
        if key in s1 and value > s1[key]:
            deltas.append((value - s1[key], key))
    deltas.sort(reverse=True)

    if not deltas:
        print("no socket moved more than 0 bytes in the window")
        return
    print("top sockets by bytes_acked delta:")
    for moved, key in deltas[:10]:
        print("  %8.1f KB/s  pid=%s %s peer=%s" % (moved / seconds / 1024, key[0], key[1], key[2]))


if __name__ == "__main__":
    main()
