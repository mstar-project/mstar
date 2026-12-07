"""Write scripts/ci/shard_durations.json, each CPU Core test file's seconds, from CI's JUnit reports.

shard_plugin.py balances the CPU Core shards on these seconds. Refresh them when the shards drift apart: download
a green run's reports (`gh run download <run id> -p 'cpu-tests-*-results'`) and run
    python scripts/ci/shard_durations.py cpu-tests-*-results/*.xml
"""

import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("shard_durations.json")


def test_file(classname):
    """The repository path of a JUnit classname's module ("test.modular.test_x.TestY" -> "test/modular/test_x.py")."""
    parts = classname.split(".")
    for end in range(len(parts), 0, -1):
        path = "/".join(parts[:end]) + ".py"
        if (REPO_ROOT / path).is_file():
            return path
    return None


def main(reports):
    seconds = defaultdict(float)
    for report in reports:
        for case in ET.parse(report).getroot().iter("testcase"):
            path = test_file(case.get("classname", ""))
            if path:
                seconds[path] += float(case.get("time", 0))
    OUT.write_text(json.dumps({path: round(s, 1) for path, s in sorted(seconds.items())}, indent=0) + "\n")
    print(f"{OUT.relative_to(REPO_ROOT)}: {len(seconds)} files, {sum(seconds.values()):.0f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
