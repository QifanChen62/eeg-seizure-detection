from pathlib import Path
import re


PROJECT_ROOT = Path("/Users/qifan/Documents/eeg-seizure-detection")
SUMMARY_FILE = PROJECT_ROOT / "data/raw/chbmit/chb01/chb01-summary.txt"


def parse_summary(summary_path: Path = SUMMARY_FILE) -> dict[str, dict]:
    """Parse a CHB-MIT summary file into a dictionary keyed by EDF filename."""
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    results: dict[str, dict] = {}
    current_file = None
    current_starts: list[int] = []
    current_ends: list[int] = []

    with summary_path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("File Name:"):
                current_file = line.split(":", 1)[1].strip()
                current_starts = []
                current_ends = []
                results[current_file] = {
                    "num_seizures": 0,
                    "seizures": [],
                }
                continue

            if current_file is None:
                continue

            if line.startswith("Number of Seizures in File:"):
                count = int(line.split(":", 1)[1].strip())
                results[current_file]["num_seizures"] = count
                continue

            start_match = re.match(r"Seizure(?: \d+)? Start Time: (\d+) seconds", line)
            if start_match:
                current_starts.append(int(start_match.group(1)))
                continue

            end_match = re.match(r"Seizure(?: \d+)? End Time: (\d+) seconds", line)
            if end_match:
                current_ends.append(int(end_match.group(1)))

                if len(current_ends) <= len(current_starts):
                    results[current_file]["seizures"].append(
                        {
                            "start": current_starts[len(current_ends) - 1],
                            "end": current_ends[-1],
                        }
                    )

    return results


def main() -> None:
    try:
        parsed = parse_summary()
    except FileNotFoundError as error:
        print(f"Error: {error}")
        print("Download chb01-summary.txt first, then run this script again.")
        return

    for file_name, info in parsed.items():
        if info["num_seizures"] > 0:
            print(file_name)
            print(f"  Number of seizures: {info['num_seizures']}")
            for seizure in info["seizures"]:
                print(f"  Start: {seizure['start']} s, End: {seizure['end']} s")


if __name__ == "__main__":
    main()
