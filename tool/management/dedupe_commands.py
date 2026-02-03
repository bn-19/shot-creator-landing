"""Management commands for video deduplication."""

import json
from pathlib import Path

from storage.s3_storage import ShotLabS3Storage


CACHE_FILE = Path('tool/video_hashes.json')


def list_processed_videos():
    if not CACHE_FILE.exists():
        print("No processed videos yet.")
        return

    with open(CACHE_FILE, 'r') as handle:
        hashes = json.load(handle)

    print(f"\nProcessed Videos ({len(hashes)} unique):\n")
    print(f"{'Video Name':<40} {'Times Processed':<15} {'First Processed'}")
    print("-" * 80)

    def sort_key(item):
        return item[1].get('first_processed', '')

    for hash_val, info in sorted(hashes.items(), key=sort_key, reverse=True):
        name = info.get('video_name', '')[:38]
        count = info.get('process_count', 1)
        first = info.get('first_processed', '')[:19]
        print(f"{name:<40} {count:<15} {first}")
    print()


def reset_hash_cache():
    if not CACHE_FILE.exists():
        print("No cache to clear.")
        return

    backup_file = CACHE_FILE.with_suffix('.json.backup')
    backup_file.write_text(CACHE_FILE.read_text())
    CACHE_FILE.unlink()
    print(f"Backed up to: {backup_file}")
    print("Cleared video hash cache.")


def remove_video_hash(video_path):
    if not CACHE_FILE.exists():
        print("No cache file exists.")
        return

    storage = ShotLabS3Storage('dummy')
    video_hash = storage.compute_video_hash(video_path)

    with open(CACHE_FILE, 'r') as handle:
        hashes = json.load(handle)

    if video_hash in hashes:
        video_name = hashes[video_hash].get('video_name')
        del hashes[video_hash]
        with open(CACHE_FILE, 'w') as handle:
            json.dump(hashes, handle, indent=2)
        print(f"Removed {video_name} from cache")
        print(f"Hash: {video_hash[:16]}...")
    else:
        print("Video not found in cache")
        print(f"Hash: {video_hash[:16]}...")


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python tool/management/dedupe_commands.py list")
        print("  python tool/management/dedupe_commands.py reset")
        print("  python tool/management/dedupe_commands.py remove <video_path>")
        raise SystemExit(1)

    command = sys.argv[1]
    if command == 'list':
        list_processed_videos()
    elif command == 'reset':
        confirm = input("Are you sure you want to clear the cache? (yes/no): ")
        if confirm.lower() == 'yes':
            reset_hash_cache()
    elif command == 'remove' and len(sys.argv) > 2:
        remove_video_hash(sys.argv[2])
    else:
        print("Unknown command")
        raise SystemExit(1)
