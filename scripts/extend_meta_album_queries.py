"""Extend the saved Meta-Album episodes while retaining every support and query."""
import argparse
import json
from pathlib import Path

from benchmark_episode_runner import FolderEpisodeDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.reference.read_text(encoding="utf-8"))
    if manifest["benchmark"] != "meta-album-micro":
        raise ValueError("Expected a Meta-Album Micro manifest")
    for target, settings in manifest["targets"].items():
        dataset = FolderEpisodeDataset((args.data_root / target).resolve())
        manifest["target_roots"][target] = str(dataset.path)
        paths = {dataset.class_names[label]: {p.relative_to(dataset.path).as_posix()
                                              for p in images}
                 for label, images in dataset.class_to_paths.items()}
        full = settings["30"]
        if len(full) != manifest["episodes_per_setting"]:
            raise ValueError(f"Incomplete reference episodes for {target}")
        extensions = []
        for episode in full:
            queries = {}
            for item in episode["classes"]:
                name = item["class"]
                support, original = set(item["support"]), set(item["query"])
                if (len(support) != 30 or len(original) != 5 or support & original
                        or not (support | original) <= paths[name]):
                    raise ValueError(f"Invalid reference partition for {target}/{name}")
                remaining = sorted(paths[name] - support - original)
                if len(remaining) != 5:
                    raise ValueError(f"Expected 40 images per class for {target}/{name}")
                queries[name] = item["query"] + remaining
            extensions.append(queries)
        for shot, episodes in settings.items():
            for original, largest, queries in zip(episodes, full, extensions, strict=True):
                expected = [{**item, "support": item["support"][:int(shot)]}
                            for item in largest["classes"]]
                if original != {**largest, "shots": int(shot), "classes": expected}:
                    raise ValueError(f"Non-matching reference episode for {target}, K={shot}")
        for episodes in settings.values():
            for episode, queries in zip(episodes, extensions, strict=True):
                episode["queries_per_class"] = 10
                for item in episode["classes"]:
                    item["query"] = queries[item["class"]]
    manifest["run_config"]["queries_per_class"] = 10
    content = json.dumps(manifest, ensure_ascii=False, indent=2)
    if args.output.exists() and args.output.read_text(encoding="utf-8") != content:
        raise ValueError(f"Existing manifest differs: {args.output}")
    if not args.output.exists():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(args.output)
    print(f"Verified 10-query manifest: {args.output}")


if __name__ == "__main__":
    main()
